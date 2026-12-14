"""Audit independent one-click runs, without fitting a building to its reference."""
import argparse
from collections import Counter
from html import escape
from itertools import combinations
import json
from pathlib import Path
import re
import struct

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from tools.compare_industrial import read_model
from tools.v9_roof_check import iou, measure


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def camera_map(path):
    result = {}
    for cam in read(path):
        if "center_aligned" not in cam:
            raise ValueError("Missing aligned camera coordinates")
        result[cam["name"]] = np.asarray(cam["center_aligned"])[[0, 2]]
    return result


def alignment(source, target):
    """World-up preserving rigid transform in metres. No scale or reflection."""
    names = sorted(source.keys() & target.keys())
    if len(names) < 3:
        raise ValueError("Need at least three common photo positions")
    a, b = [np.array([mapping[k] for k in names], float) for mapping in (source, target)]
    mask = np.ones(len(a), dtype=bool)
    for _ in range(5):
        x, y = a[mask].mean(0), b[mask].mean(0)
        if np.linalg.norm(a[mask]-x, axis=1).max() < 1.:
            raise ValueError("Insufficient camera baseline")
        u, _, vt = np.linalg.svd((a[mask]-x).T @ (b[mask]-y))
        rot = u @ np.diag([1., np.sign(np.linalg.det(u@vt))]) @ vt
        offset = y-x@rot
        errors = np.linalg.norm(a@rot+offset-b, axis=1)
        med = np.median(errors)
        keep = errors <= med + max(.05, 4.5*np.median(abs(errors-med)))
        if np.array_equal(keep,mask) or keep.sum() < max(3,.7*len(a)):
            break
        mask = keep
    return [*rot.T.ravel(), *offset], dict(common=len(a), inliers=int(mask.sum()),
        rms_m=float(np.mean(errors[mask]**2)**.5), max_m=float(errors.max()))


def match_footprints(a, b, cameras_a, cameras_b):
    transform, stats = alignment(cameras_a, cameras_b)
    aligned = [affinity.affine_transform(p, transform) for p in a]
    matrix = np.array([[iou(x,y) for y in b] for x in aligned])
    left, right = linear_sum_assignment(-matrix)
    values = [float(matrix[i,j]) for i,j in zip(left,right)]
    return dict(camera_fit=stats, transform=transform, iou=values,
                pairs=[[int(i),int(j)] for i,j in zip(left,right)],
                minimum=min(values) if len(a)==len(b) else 0.,
                count_equal=len(a)==len(b))


def outlines(groups, meta, gaps=None, conflicts=None):
    """Use only main buildings. Keep sheds and roof structures in the inventory."""
    owners = [i for i,d in enumerate(meta['buildings_detail']) if d['kind']=='building']
    if not owners:
        raise ValueError("No primary building")
    polys = []
    for i in owners:
        tag = 'wall' if not i else f'wall_b{i}'
        g = groups.get(tag)
        if g is None:
            raise ValueError(f"Missing separately labelled walls for {tag}")
        base = g[:,:,1].min()
        lines = [LineString([a[[0,2]], b[[0,2]]]) for tri in g
                 for a,b in zip(tri, np.roll(tri,-1,axis=0))
                 if max(a[1],b[1]) < base+.001 and np.linalg.norm(a-b) > .001]
        loops = [p for p in polygonize(unary_union(lines)) if p.area>1]
        if not loops and gaps is not None:
            # A short omitted wall makes the export fail. Only bridge a single
            # uniquely determined gap for a separate diagnostic IoU.
            ends = Counter(pt for line in lines for pt in line.coords)
            odd = [pt for pt,n in ends.items() if n==1]
            if len(odd)==2 and max(ends.values())<=2:
                gap = LineString(odd)
                if gap.length<=.10:
                    loops = [p for p in polygonize(unary_union(lines+[gap])) if p.area>1]
                    gaps.append(dict(material=tag,length_m=gap.length,ends=odd))
        if len(loops)>1 and conflicts is not None and not meta['buildings_detail'][i].get('holes'):
            merged = unary_union(loops)
            if merged.geom_type=='Polygon':
                conflicts.append(dict(material=tag,areas_m2=[p.area for p in loops]))
                loops = [merged]
        if len(loops) != 1:
            raise ValueError(f"{tag} has {len(loops)} distinct ground loops")
        polys.append(loops[0])
    return polys


def verify_exports(run, meta):
    import open3d as o3d
    folder = run/'odm_texturing'
    for f in ['model.obj','model_detailed.obj','model_detailed.mtl','model_mesh.ply']:
        if (folder/f).stat().st_size < 16:
            raise ValueError(f"Empty export {f}")
    mesh = o3d.io.read_triangle_mesh(str(folder/'model_mesh.ply'))
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    colors = np.rint(np.asarray(mesh.vertex_colors)*255).astype(np.uint8)
    if (not len(faces) or len(faces)!=meta['faces'] or len(vertices)!=meta['vertices']
            or not np.isfinite(vertices).all() or faces.min()<0 or faces.max()>=len(vertices)):
        raise ValueError("Invalid PLY geometry")
    with np.load(run/'viewer_data.npz', allow_pickle=False) as viewer:
        np.testing.assert_allclose(vertices,viewer['mesh_vertices'],rtol=0,atol=.0001)
        np.testing.assert_array_equal(faces,viewer['mesh_triangles'])
        np.testing.assert_array_equal(colors,viewer['mesh_colors'])
    groups, palette = read_model(run)
    # Grouped OBJ reorders faces by material. Check the triangle multiset and
    # compare each referenced diffuse colour with the PLY vertex colours.
    coords, obj_faces = [], []
    current = None
    for line in (folder/'model_detailed.obj').read_text(encoding='utf8').splitlines():
        parts = line.split()
        if line.startswith('v '):
            coords.append(list(map(float,parts[1:4])))
        elif line.startswith('usemtl '):
            current = np.rint(palette[parts[1]]).astype(np.uint8)
        elif line.startswith('f '):
            ids = tuple(int(k)-1 for k in parts[1:])
            if current is None or not (colors[list(ids)]==current).all():
                raise ValueError("OBJ material / PLY colour mismatch")
            obj_faces.append(ids)
    np.testing.assert_allclose(vertices,coords,rtol=0,atol=.00001)
    if Counter(obj_faces)!=Counter(map(tuple,faces)):
        raise ValueError("OBJ and PLY triangles differ")
    return groups


def check_tiles(run):
    root = run/'3dtiles'
    paths = set()
    def visit(node):
        content = node.get('content',{})
        uri = content.get('uri',content.get('url'))
        if uri:
            path = (root/uri).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Invalid tile path")
            with path.open('rb') as stream:
                magic, version, length = struct.unpack('<4sII',stream.read(12))
            if magic!=b'b3dm' or version!=1 or length!=path.stat().st_size:
                raise ValueError("Invalid B3DM header")
            paths.add(path)
        for child in node.get('children',[]):
            visit(child)
    visit(read(root/'tileset.json')['root'])
    if not paths:
        raise ValueError("Missing tiles")
    return len(paths)


def inspect(run, case, expected, reference, reference_cameras):
    report = read(run/'report.json')
    meta = read(run/'odm_texturing/mesh_meta.json')
    sfm, dense = report['sfm'], report['dense']
    log = (run/'pipeline.log').read_text(encoding='utf-8',errors='replace')
    diagnostics = [line for line in log.splitlines() if any(
        k in line for k in ('初始像对','建图尝试','RTK 复核','整樘宽门','照片检门：','立面门窗：多视角'))]
    if meta.get('mesh_style')!='lod2' or meta.get('textured') or not meta.get('buildings_detail'):
        raise ValueError('No regularized LOD2 model')
    groups = verify_exports(run, meta)
    gaps, conflicts = [], []
    bodies = outlines(groups,meta,gaps,conflicts)
    cameras = camera_map(run/'openmvs/dense_cameras.json')
    doors = sum(len(g) for k,g in groups.items() if k=='door' or k.startswith('door_b'))//2
    windows = sum(len(g) for k,g in groups.items() if k=='glass' or k.startswith('glass_b'))//2
    results = dict(run=str(run),registered=sfm['registered'],images=sfm['total'],
                   dense_points=dense['points'],rtk_camera_rmse=sfm.get('camera_rmse_m'),
                   elapsed_s=round(report['elapsed_sec'],1),triangles=meta['faces'],
                   inventory=dict(Counter(b['kind'] for b in meta['buildings_detail'])),
                   main_buildings=len(bodies),areas_m2=[p.area for p in bodies],wall_gaps=gaps,wall_conflicts=conflicts,
                   polygons=[list(p.exterior.coords) for p in bodies],windows=windows,
                   doors=doors,diagnostics=diagnostics,tiles=check_tiles(run),
                   photo_groups=sum(v['source']=='photos' for v in meta.get('materials',{}).values()))
    checks = dict(walls_closed=not gaps,simple_walls=not conflicts,
                  full_selection=sfm['total']==expected, dense=dense['points']>0 and not dense.get('error'),
                  mesh=not report['mesh'].get('error'), registration=sfm['registered']==expected,
                  orthophoto=(run/'odm_orthophoto/odm_orthophoto.tif').is_file(),
                  dsm=(run/'odm_dem/dsm.tif').is_file(),report=(run/'odm_report/report.html').is_file())
    if case=='night':
        checks['rtk']='夜景空三 RTK 复核通过' in log
        matched = re.search(r'夜景空三 RTK 复核通过，RMSE=([\d.]+)m',log)
        if matched:
            results['rtk_review_m']=float(matched.group(1))
    if case=='clinic':
        results['door_panels'] = [
            dict(material=k, center=panel.mean(0).tolist(),
                 width_m=float(np.linalg.norm(np.ptp(panel[:,[0,2]],axis=0))))
            for k, group in groups.items() if k=='door' or k.startswith('door_b')
            for panel in group.reshape(-1,6,3)]
        results['roof_range_m']=float(np.ptp(groups['roof'][:,:,1]))
        checks['flat']=results['roof_range_m']<.001 and meta['buildings_detail'][0]['roof_style']=='flat'
        checks['shed']=any(b['kind']=='shed' and b['roof_style']=='gable' for b in meta['buildings_detail'])
        primary = [d for d in results['door_panels'] if d['material']=='door']
        checks['two_main_doors']=len(primary)==2 and '整樘宽门' in log
    if case=='factory':
        from tools.v9_awnings_check import verify
        aligned = match_footprints(bodies,reference,cameras,reference_cameras)
        roof = measure(run)[0] if 'industrial_roof' in meta else {}
        results.update(roof=roof,v8=aligned)
        checks['roof']=(roof.get('slopes')==8 and roof['ridges']==4 and roof['valleys']==3 and
                         roof['raised']==3 and roof['neighbors']==1 and
                         max(roof[k] for k in ('gap_m2','outside_m2','overlap_m2','profile_error_m'))<.01)
        checks['v8_outline']=aligned['minimum']>=.95
        try:
            caps = verify(run)
            results.update(canopies=len(caps),paired=sum(c['paired'] for c in caps))
        except (ValueError, KeyError, FileNotFoundError) as exc:
            results.update(canopies=0,paired=0,awning_error=str(exc))
        checks['awning_geometry']='awning_error' not in results
    results['checks']=checks
    return results,bodies,cameras


def summarize(root):
    plan = read(root/'plan.json')
    ref = measure(root.parent/'factory_v8')
    ref_cams = camera_map(next((root.parent/'factory_v7_source').rglob('dense_cameras.json')))
    summary = {}
    for case, (name, quality) in plan['cases'].items():
        trials, observed, pairs = [], {}, []
        settings = []
        for n in range(1,plan['repeats']+1):
            directory = root/f'{case}_{n}'
            record = dict(number=n,state='pending')
            trials.append(record)
            if not (directory/'exit.json').exists():
                continue
            try:
                cfg = read(directory/'settings.json')
                cfg.pop('output_root',None)
                settings.append(cfg)
                status = read(directory/'status.json')
                if read(directory/'exit.json')['code'] or not status.get('history_reloaded'):
                    raise ValueError(status.get('error','GUI did not reload the result'))
                run = directory/status['run']
                data,bodies,cameras = inspect(run,case,plan['inputs']['datasets'][name]['images'],
                                             [ref[1],*ref[3]],ref_cams)
                record.update(data,state='pass' if all(data['checks'].values()) else 'failed')
                observed[n]=(bodies,cameras)
            except Exception as exc:
                record.update(state='failed',error=str(exc)[:1000])
        for i,j in combinations(observed,2):
            a,ca = observed[i]
            b,cb = observed[j]
            pairs.append(dict(runs=[i,j],**match_footprints(a,b,ca,cb)))
        worst = min((p['minimum'] for p in pairs),default=None)
        same = bool(settings) and all(s==settings[0] for s in settings)
        complete = all(r['state']!='pending' for r in trials)
        passed = (complete and same and all(r['state']=='pass' for r in trials)
                  and worst is not None and worst>=plan['iou'])
        summary[case]=dict(trials=trials,pairs=pairs,settings_consistent=same,
                           failures=sum(r['state']=='failed' for r in trials),
                           worst_iou=worst,complete=complete,passed=passed)
    return summary


def overlay(case):
    """Draw every footprint in the first available camera frame."""
    shapes = []
    colors = ['#007a71','#e95d21','#4e53d6']
    for t in case['trials']:
        if 'polygons' not in t:
            continue
        n = t['number']
        if not shapes:
            first = n
            matrix = [1,0,0,1,0,0]
        else:
            m = next(p['transform'] for p in case['pairs'] if p['runs']==[first,n])
            rot = np.asarray(m[:4]).reshape(2,2).T
            matrix = [*rot.ravel(), *(-rot@np.array(m[4:]))]
        for ring in t['polygons']:
            shapes.append((n,affinity.affine_transform(Polygon(ring),matrix)))
    if not shapes:
        return ''
    a,b,c,d = unary_union([p for _,p in shapes]).bounds
    svg = [f'<svg viewBox="{a-2} {-d-2} {c-a+4} {d-b+4}" role="img" aria-label="足迹叠合图">']
    for n,p in shapes:
        points = ' '.join(f'{x:.4f},{-y:.4f}' for x,y in p.exterior.coords)
        svg.append(f'<polygon points="{points}" stroke="{colors[n-1]}" stroke-width="{5-n}" '
                   f'vector-effect="non-scaling-stroke" fill="none"><title>第 {n} 轮</title></polygon>')
    svg.append('</svg>')
    return ''.join(svg)


def review(root, data):
    names = {'factory':'工厂','clinic':'校医院','night':'夜景'}
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>V9 重复建模复核</title>
    <style>body{margin:40px auto;padding:0 16px;max-width:1120px;background:#eff3f6;color:#203642;
    font:16px/1.7 "Microsoft YaHei",sans-serif}article{padding:18px 28px;margin:24px 0;background:white;
    border-radius:12px;overflow:auto}svg{height:340px;width:100%}table{width:100%;border-collapse:collapse}
    td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}a{color:#006c82}small{color:#526885}
    b{margin-right:18px}</style><h1>V9 · 原图重复建模</h1>
    <p>按同名相机位置整场刚体配准，足迹不缩放。主要楼体数量须一致，每栋两两交并比 ≥ 95%。
    工厂另与 V8 比较。导出检查包括历史数据重载、详细 OBJ 与 PLY、预览数据和瓦片头。
    门窗数字为模型构件数，不能据此认定召回率。</p>
    <a href="summary.json">逐项数据</a> · <a href="plan.json">输入和版本</a>
    <p><b style="color:#007a71">第一轮</b><b style="color:#e95d21">第二轮</b><b style="color:#4e53d6">第三轮</b></p>''']
    for case, row in data.items():
        state = '通过' if row['passed'] else ('未通过' if row['complete'] else '进行中')
        html.append(f'<article><h2>{names[case]} · {state}</h2>'+overlay(row))
        html.append('<table><tr><th>轮次</th><th>注册</th><th>楼体</th><th>窗 / 门</th><th>耗时</th><th>专项检查</th><th>证据</th></tr>')
        for t in row['trials']:
            n=t['number']
            if 'run' not in t:
                html.append(f'<tr><td>{n}</td><td colspan="6">{escape(t.get("error",t["state"]))}</td></tr>')
                continue
            path=escape(f"{case}_{n}/"+Path(t['run']).name)
            if case=='factory':
                extra='V8 '+' / '.join(f'{v:.2%}' for v in t['v8']['iou'])
                extra+=f"<br>雨棚 {t['canopies']} · 配对 {t['paired']}"
            elif case=='clinic':
                extra=f"主屋面高差 {t['roof_range_m']:.3f} m<br>门宽 "+' / '.join(
                    f"{d['width_m']:.2f}" for d in t['door_panels'])+' m'
            else:
                extra='RTK '+('通过' if t['checks']['rtk'] else '失败')
                if 'rtk_review_m' in t:
                    extra+=f" {t['rtk_review_m']:.3f} m"
            failed=', '.join(k for k,v in t['checks'].items() if not v)
            html.append(f"""<tr><td>{n}</td><td>{t['registered']}/{t['images']}</td>
            <td>{t['main_buildings']}</td><td>{t['windows']} / {t['doors']}</td>
            <td>{t['elapsed_s']/60:.1f} 分</td><td>{extra}<br>{failed}</td>
            <td><a href="{path}/odm_texturing/model_detailed.obj">OBJ</a> ·
            <a href="{path}/pipeline.log">日志</a> · <a href="{path}/report.json">报告</a></td></tr>""")
        html.append('</table>')
        if not row['settings_consistent'] and row['complete']:
            html.append('<p>设置不一致或缺失</p>')
        for t in row['trials']:
            if t.get('wall_conflicts'):
                html.append(f"<p>第 {t['number']} 轮同栋墙线分出多个区域，与无孔元数据不符，判失败。"
                            "叠图和诊断交并比采用区域并集。</p>")
            for gap in t.get('wall_gaps',[]):
                html.append(f"<p>第 {t['number']} 轮墙线断缝 {gap['length_m']*100:.1f} cm，判失败。"
                            "涉及该轮的足迹仅为连接断点后的诊断值，原模型未改动。</p>")
        for p in row['pairs']:
            values=' / '.join(f'{v:.3%}' for v in p['iou'])
            if not p['count_equal']:
                values+=' · 楼体数量不一致，最低按 0 计'
            html.append(f"<p>第 {p['runs'][0]}、{p['runs'][1]} 轮　{values}　"
                        f"<small>相机配准 RMS {p['camera_fit']['rms_m']:.3f} m</small></p>")
        html.append('</article>')
    if (root/'replay_report.json').is_file():
        html.append('<article><h2>工厂 · 调整后单独复核</h2><p>下列结果不计入前面的原图三轮成绩。</p>')
        for t in read(root/'replay_report.json')['trials']:
            html.append(f"""<p>第 {t['n']} 份点云复跑　{t['roof']['slopes']} 坡面 ·
            {t['roof']['bands']} 色带 · {t['windows']} 窗 · {t['doors']} 门 · {t['awnings']} 雨棚　
            <a href="checked{t['n']}/odm_texturing/model_detailed.obj">OBJ</a></p>""")
        if (root/'post.json').is_file():
            t=read(root/'post.json')
            path=escape('post/'+Path(t['run']).name)
            html.append(f"""<p>追加原图一轮　{t['registered']}/{t['images']} 张 ·
            {t['roof'].get('slopes',0)} 坡面 · {t['windows']} 窗 · {t['doors']} 门 · {t['canopies']} 雨棚　
            {t['roof'].get('raised',0)} 处凸起 · 相机 RMSE {t['rtk_camera_rmse']:.3f} m　
            未通过项 {escape(', '.join(k for k,v in t['checks'].items() if not v) or '无')}　
            <a href="{path}/odm_texturing/model_detailed.obj">OBJ</a> · <a href="post.json">检查数据</a></p>""")
        html.append('</article>')
    (root/'review.html').write_text(''.join(html)+'</html>',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    data=summarize(args.root)
    review(args.root,data)
    (args.root/'summary.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
    for name,item in data.items():
        print(name,item['worst_iou'],item['passed'])
        for t in item['trials']:
            print(t['state'],t.get('error',t.get('checks','')))
