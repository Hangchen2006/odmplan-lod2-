"""Compare two identical-geometry colour runs, and measure held-out photo residuals."""
import argparse
import json
from pathlib import Path

import numpy as np

from recon import lod2_ortho_tex as ortho
from recon.lod_materials import _cloud_visibility
from recon.mvs import _rot_align_up
from tools.compare_industrial import read_model


def compare_geometry(before, after):
    old, old_colors = read_model(before)
    new, new_colors = read_model(after)
    if set(old) != set(new):
        raise ValueError("Material groups changed")
    for tag in old:
        if not np.array_equal(old[tag], new[tag]):
            raise ValueError(f"Exported geometry changed in {tag}")
    changes = {}
    for key in old:
        rgb = np.rint(new_colors[key]).astype(int)
        changes[key] = dict(before=np.rint(old_colors[key]).astype(int).tolist(),
                            after=rgb.tolist(), triangles=len(old[key]))
    return changes


def validate(before, after, source, images):
    changes = compare_geometry(before, after)
    meta = []
    for run in (before, after):
        meta.append(json.loads((run/'odm_texturing/mesh_meta.json').read_text(encoding='utf8')))
    cameras = json.loads((source/'dense_cameras.json').read_text(encoding='utf8'))
    rot = _rot_align_up(np.array([0.,0.,1.]))
    with np.load(source/'dense.npz') as data:
        pts = data['points']
        cloud = pts[::max(1, len(pts)//160000)] @ rot
    groups, _ = read_model(after)
    shell = np.vstack([g for k,g in groups.items() if k not in ('grass','ground','trim','pavement')])
    vertices = shell.reshape(-1,3) @ rot
    faces = np.arange(len(vertices)).reshape(-1,3)
    rng = np.random.default_rng(1729)
    targets = ['wall','roof','roof_band']
    targets.extend(k for k in groups if k.startswith('wall_b')
                   and meta[0]['materials'].get(k,{}).get('source') == 'standard')
    for tag in targets:
        if tag not in groups:
            continue
        exclude = set()
        for info in meta:
            entry = info['materials'][tag]
            exclude.update(entry['sources'])
            exclude.update(entry.get('view_rgb',{}))
        triangles = groups[tag] @ rot
        normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        area = np.linalg.norm(normals,axis=1)
        ids = rng.choice(len(area), 1600, p=area/area.sum())
        normal = normals[ids]/area[ids,None]
        if not tag.startswith('wall'):
            normal[normal[:,2]<0] *= -1
        xyz = np.einsum('ij,ijk->ik', .08+.76*rng.dirichlet([1.,1.,1.], len(ids)), triangles[ids])
        ranked = []
        for cam in cameras:
            if cam['name'] in exclude:
                continue
            center = -np.array(cam['R']).reshape(3,3).T @ cam['t']
            d = center-xyz
            incidence = (d*normal).sum(1)/np.maximum(.01,np.linalg.norm(d,axis=1))
            u,v,z,ok = ortho.project_points(xyz,cam)
            ok &= (incidence>.32)&(u>=10)&(u<cam['width']-10)&(v>=10)&(v<cam['height']-10)
            if ok.sum() >= 80:
                ranked.append((float((incidence[ok]/z[ok]).sum()),cam,center,(u,v,z,ok)))
        refs, positions = {}, []
        for _, cam, center, projection in sorted(ranked,key=lambda x:-x[0]):
            if any(np.linalg.norm(center-p)<3 for p in positions):
                continue
            depth, scale = ortho._render_depth(cam,vertices,faces,720,perspective=True)
            _, visible = ortho._visible_projection(projection,cam,depth,scale)
            u,v,z,_ = projection
            _cloud_visibility(cloud,cam,u,v,z,visible)
            if visible.sum()<60:
                continue
            path = ortho.resolve_image_path(images,cam['name'])
            image = ortho._imread_rgb(path) if path else None
            if image is None:
                continue
            x = (u[visible]*image.shape[1]/cam['width']).astype(int)
            y = (v[visible]*image.shape[0]/cam['height']).astype(int)
            rgb = image[y,x].astype(float)
            r,g,b = rgb.T
            keep = (rgb.max(1)<254)&(rgb.mean(1)>18)&~((g>1.08*r)&(g>1.06*b))
            if keep.sum()<50:
                continue
            refs[cam['name']] = np.median(rgb[keep],axis=0).tolist()
            positions.append(center)
            if len(refs)>=8:
                break
        if len(refs)>=2:
            record = changes[tag]
            record['other_views'] = refs
            for key in ('before','after'):
                diff = abs(np.array(list(refs.values()))-record[key]).mean(1)
                record[key+'_median_mae'] = round(float(np.median(diff)),2)
    return changes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('before','after','source','images','output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = validate(args.before, args.after, args.source, args.images)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
    for name, entry in result.items():
        print(name,entry['before'],entry['after'],entry.get('before_median_mae'),entry.get('after_median_mae'))
