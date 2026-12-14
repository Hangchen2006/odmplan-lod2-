"""Build the reviewed 228-camera factory model. Run python -m tools.factory_v8."""
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from shapely.geometry import box, Polygon
from shapely.ops import unary_union

from recon import lod2_ortho_tex as ortho
from recon.industrial_roof import refine
from recon.large_roof import detect_industrial_buildings
from recon.lod_buildings import build_mesh_from_buildings
from recon.lod_detail import _DetailMesh, write_grouped_obj
from recon.meshing import _write_obj
from tools.compare_industrial import read_model, view
from tools.preview_mesh import render

OLD = Path('output/factory_v7_228')
OUT = Path('output/factory_v8')
MESH = OUT/'odm_texturing'
EVIDENCE = MESH/'facade_evidence'
ROT = np.array([[1,0,0],[0,0,1],[0,-1,0]])
# Survey coordinates measured inward from the old east edge, metres.
EAST, WEST = .375, 157.8


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf8')


def rectify(cameras, folder, roof, base):
    """East and west evidence share the same increasing horizontal axis."""
    xx, yy = np.meshgrid((np.arange(2680)+.5)/20, 13-(np.arange(260)+.5)/20)
    images = {}
    for side, ids in [('east',[211,212,213]), ('west',[189,190,191])]:
        # Small linear correction of the image sampling plane from the
        # observed sill trend. This is not an extra skew on the building.
        depth = .012*xx-.95 if side=='east' else np.full_like(xx,WEST)
        horizontal = np.c_[xx.ravel(),depth.ravel()]@roof.axes+roof.origin
        world = np.insert(horizontal,1,base+yy.ravel(),axis=1)@ROT
        for i in ids:
            cam = cameras[i]
            expected = {211:'0039',212:'0040',213:'0041',189:'0001',190:'0003',191:'0004'}
            assert cam['name'].endswith('_'+expected[i]+'_V.jpeg')
            u,v,_,ok = ortho.project_points(world,cam)
            raw = ortho._imread_rgb(folder/cam['name'])
            im = cv2.remap(raw,u.reshape(xx.shape).astype('f'),v.reshape(xx.shape).astype('f'),
                           cv2.INTER_LINEAR)
            im[~ok.reshape(xx.shape)] = 0
            tile = f'{side}_{i}'
            cv2.imwrite(str(EVIDENCE/'views'/(tile+'.jpg')), im[:,:,::-1],
                        [cv2.IMWRITE_JPEG_QUALITY,96])
            images[i] = (tile,cam['name'],cv2.cvtColor(im,cv2.COLOR_RGB2GRAY))
    return images


def reviewed(images):
    def source(i, x, y, w=34, h=60):
        tile,name,_ = images[i]
        return dict(image=name,tile=tile,box_px=[int(x-w/2),int(y-h/2),int(x+w/2),int(y+h/2)])
    east, west = [], []
    def window(rows, center, sill, views, method):
        rows.append(dict(kind='window',bounds=[center-.83,sill,center+.83,sill+2.92],
                         views=views,method=method))
    peaks = []
    for i in [211,212,213]:
        profile = gaussian_filter1d(images[i][2][81:118].mean(0),6)
        peaks.append(find_peaks(-profile,distance=60,prominence=38)[0])
    if any(len(p)!=27 for p in peaks) or np.max(np.ptp(peaks,axis=0))>42:
        raise ValueError('East survey changed. Review upper window correspondences.')
    # Lower panes are partly hidden. Use visible jambs only, not a full copied row.
    lower = {2,3,7,9,13,16,17,18,20,21,22,23,25,26}
    for j, col in enumerate(np.array(peaks).T):
        x = float(np.median(col)/20)
        window(east,x,6.58,[source(211+k,p,99+5*k) for k,p in enumerate(col)],'row_peaks')
        if j in lower:
            window(east,x,2.92,[source(211+k,col[k],180) for k in (0,1)],'reviewed_jambs')
    # Observations in the three west rectifications. Trees hide the lower row.
    for p,q,r in [(1127,1130,None),(1206,1209,None),(1283,1284,None),(1381,1381,None),
                  (1592,1590,1585),(1678,1678,1671),(1780,1777,1768),(1870,1868,1864),
                  (1960,1957,1947),(2068,2069,2059),(2257,2250,2240)]:
        views = [source(189,p,66),source(190,q,61)]
        if r:
            views.append(source(191,r,47))
        window(west,134-(p+q)/40,6.58,views,'reviewed_jambs')
    # Rear edge of each canopy, independently of its projected front lip.
    # Door width and sill are regularized estimates where the canopy masks jambs.
    for p,q in [(408,391),(774,763),(1139,1132),(1402,1395),(1812,1808),(2291,2293)]:
        x = (p+q)/40
        east.append(dict(kind='door',bounds=[x-2.12,.06,x+2.12,4.55],
                         method='reviewed_canopy_axis',canopy_center=x,
                         views=[source(211,p,184,116,100),source(212,q,187,116,100)]))
    for rows in [east,west]:
        rects = [box(*row['bounds']) for row in rows]
        assert all(box(0,0,134,12).contains(rect) for rect in rects)
        assert abs(unary_union(rects).area-sum(p.area for p in rects)) < 1e-6
    return east,west


def details(mesh, hall, edge, rows):
    a,b = hall.footprint_xz[[edge,edge+1]]
    axis = (b-a)/np.linalg.norm(b-a)
    ex,ey,ez = np.insert(axis,1,0.),np.array([0.,1.,0.]),np.array([axis[1],0.,-axis[0]])
    origin = np.insert(a,1,hall.ground_y)

    def part(x,y,z,w,h,d,kind,tilt=0):
        up = ey*np.cos(tilt)+ez*np.sin(tilt)
        out = ez*np.cos(tilt)-ey*np.sin(tilt)
        mesh.box(origin+x*ex+y*ey+z*ez,ex,up,out,w,h,d,kind)

    for y,h in [(6.25,.47),(10.65,.21)]:
        part(63.85,y,.035,125.86,h,.07,'fascia')
    for x in [.8,126.9]:
        part(x,5.55,.035,.24,9.98,.07,'fascia')
    for row in rows:
        l,b,r,t = row['bounds']
        x = (l+r)/2
        if row['kind']=='window':
            part(x,b+1.64,.04,r-l-.1,.075,.17,'trim')
            continue
        # Shallow pitched slab, outer fascia, twin side rails and diagonal struts.
        part(x,5.36,1.25,5.6,.17,2.52,'canopy',.08)
        part(x,5.19,2.55,5.7,.30,.12,'fascia')
        for sign in (-1,1):
            part(x+sign*2.75,5.51,1.25,.1,.18,2.52,'trim',.08)
            part(x+sign*2.47,4.52,.89,.11,.12,2.15,'fascia',-.59)
            part(x+sign*2.21,2.31,.08,.18,4.62,.16,'trim')
        part(x,4.66,.08,4.6,.22,.16,'trim')


def export(tris, tags, palette):
    vertices = tris.reshape(-1,3)
    faces = np.arange(len(vertices),dtype=np.int32).reshape(-1,3)
    colors = np.repeat([palette[k] for k in tags],3,axis=0).round().astype(np.uint8)
    normals = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    lengths = np.linalg.norm(normals,axis=1)
    assert np.isfinite(vertices).all() and lengths.min()>1e-8
    normals = np.repeat(normals/lengths[:,None],3,axis=0)
    write_grouped_obj(MESH/'model_detailed.obj',vertices,faces,tags,palette=palette)
    _write_obj(MESH/'model.obj',vertices,faces,colors)
    with np.load(OLD/'viewer_data.npz') as data:
        viewer = {k:data[k] for k in data if not k.startswith('mesh_')}
    viewer.update(mesh_vertices=vertices.astype('f'),mesh_triangles=faces,
                  mesh_colors=colors,mesh_normals=normals.astype('f'))
    np.savez_compressed(OUT/'viewer_data.npz',**viewer)
    import open3d as o3d
    ply = o3d.geometry.TriangleMesh()
    ply.vertices = o3d.utility.Vector3dVector(vertices)
    ply.triangles = o3d.utility.Vector3iVector(faces)
    ply.vertex_colors = o3d.utility.Vector3dVector(colors.astype(float)/255)
    ply.vertex_normals = o3d.utility.Vector3dVector(normals)
    assert o3d.io.write_triangle_mesh(str(MESH/'model_mesh.ply'),ply)
    return len(vertices),len(faces)


def main():
    report = json.loads((OLD/'report.json').read_text(encoding='utf8'))
    src = Path(report['source'])
    cameras = json.loads((src/'dense_cameras.json').read_text())
    folder = Path('三维建模/工厂图')
    points = np.load(src/'dense.npz')['points']
    initial = detect_industrial_buildings(points)
    buildings = refine(initial,points.astype(float),[],None,ROT)
    hall = buildings[0]
    roof = hall.span_roof
    assert len(buildings)==5 and np.allclose([roof.width,roof.knots[-1]],[161,134])
    old, palette = read_model(OLD)
    previous = OLD/'odm_texturing/facade_evidence'
    payload = [row for row in json.loads((previous/'openings.json').read_text()) if row['building']==4]
    (EVIDENCE/'views').mkdir(parents=True,exist_ok=True)
    for wall in payload:
        for op in wall['openings']:
            for v in op['views']:
                name = v['tile']+'.jpg'
                shutil.copyfile(previous/'views'/name,EVIDENCE/'views'/name)
    east,west = reviewed(rectify(cameras,folder,roof,hall.ground_y))
    meta = report['mesh']
    profile = meta['industrial_roof']
    np.testing.assert_allclose(roof.levels-hall.ground_y,np.array(profile['profile_m'])[:,1],atol=.005)
    # Keep deck features in world coordinates while trimming the side edges.
    roof.width = WEST-EAST
    roof.origin = roof.origin+EAST*roof.axes[1]
    roof.boxes = [(a,l-EAST,b,r-EAST) for a,l,b,r in roof.boxes]
    roof.bands = [(l-EAST,r-EAST,s) for l,r,s in profile['bands']]
    profile.update(width_m=roof.width,bands=roof.bands)
    hall.footprint_xz = np.array([[0,0],[134,0],[134,roof.width],[0,roof.width]])@roof.axes+roof.origin
    extra = _DetailMesh()
    for edge, rows in [(0,east),(2,west)]:
        details(extra,hall,edge,rows)
        payload.append(dict(building=0,edge=edge,ground_y=hall.ground_y,
                            start_xz=hall.footprint_xz[edge].tolist(),
                            end_xz=hall.footprint_xz[edge+1].tolist(),openings=rows))
    save(EVIDENCE/'openings.json',payload)
    openings = {(w['building'],w['edge']):w['openings'] for w in payload}
    owners = []
    v,f,_,types = build_mesh_from_buildings(buildings,wall_openings=openings,
                            window_frames=extra,face_owners=owners,use_default_envelope=False)
    tags = [str(k) if i==0 else f'{k}_b{i}' for i,k in zip(owners,types)]
    tags.extend(extra.types)
    tris = [v[f],np.asarray(extra.verts)[extra.faces]]
    for key in ['grass','pavement']:
        tags.extend([key]*len(old[key]))
        tris.append(old[key])
    palette.update(canopy=np.array([107,117,125]),fascia=np.array([80,96,111]))
    nv,nf = export(np.vstack(tris),tags,palette)
    meta.pop('elapsed_sec',None)
    meta.update(backend='Factory V8 reviewed',vertices=nv,faces=nf,face_types=dict(Counter(tags)))
    for k in ('canopy','fascia'):
        meta['materials'][k]=dict(rgb=palette[k].tolist(),source='standard',sources=[],views=0)
    report.update(baseline=str(OLD),reviewed_edges=[0,2])
    save(MESH/'mesh_meta.json',meta)
    save(OUT/'report.json',report)
    model, colors = read_model(OUT)
    for k in ['glass_b4','wall_b4','roof_b4','grass','pavement']:
        np.testing.assert_allclose(model[k],old[k],atol=1e-5)
    assert len(model['glass'])==2*(len(east)+len(west)-6) and len(model['door'])==12
    polys = [Polygon(t[:,[0,2]]) for k,group in model.items()
             if k.startswith('roof') and k!='roof_b4' for t in group]
    union = unary_union(polys)
    gap = union.convex_hull.area-union.area
    overlap = sum(p.area for p in polys)-union.area
    assert max(gap,overlap,abs(union.area-(roof.width-.4)*133.6))<.01
    checks = dict(east_windows=len(east)-6,west_windows=len(west),neighbor_windows=len(model['glass_b4'])//2,
                  doors=6,canopies=len(model['canopy'])//12,roof_area=union.area,
                  gap=gap,overlap=overlap,triangles=nf)
    save(OUT/'checks.json',checks)
    print(checks)
    frame = np.vstack([model['wall'],model['wall_b4']]).reshape(-1,3)
    panels = []
    for name,group,pal in [('before',old,palette),('after',model,colors)]:
        img = view(group,pal,frame)
        cv2.imwrite(str(OUT/(name+'.png')),img)
        panels.append(cv2.resize(img,(630,467),interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(OUT/'comparison.jpg'),np.hstack(panels))
    for edge,name,az in [(0,'east',-13.77),(2,'west',166.23)]:
        verts, rgb = [], []
        for key, group in model.items():
            if key in ['pavement','grass'] or key.endswith('_b4'):
                continue
            if key=='trim':
                # Trim has no owner suffix. Exclude the detached neighbor's frames.
                along = (group.mean(axis=1)[:,[0,2]]-roof.origin)@roof.axes[0]
                group = group[(along>=0)&(along<=134)]
            verts.extend(group.reshape(-1,3))
            rgb.extend(np.tile(colors[key],(len(group)*3,1)))
        side = hall.footprint_xz[[edge,edge+1]]
        focus = np.insert(side,1,[hall.ground_y,hall.eaves_y],axis=1)
        img = render(verts,np.arange(len(verts)).reshape(-1,3),rgb,az=az,el=3,size=3800,
                     frame_from=focus,perspective_depth=True)
        cv2.imwrite(str(OUT/(name+'.png')),cv2.resize(img[1580:2220],(1900,320),
                                                     interpolation=cv2.INTER_AREA))


if __name__=='__main__':
    main()
