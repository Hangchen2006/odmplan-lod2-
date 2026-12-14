"""Measure exported geometry and render two industrial OBJ runs at the same scale."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

from tools.preview_mesh import render


def read_model(folder):
    folder = folder / 'odm_texturing'
    colors, faces, vertices = {}, {}, []
    for line in (folder / 'model_detailed.mtl').read_text().splitlines():
        if line.startswith('newmtl '):
            key = line.split()[1]
        if line.startswith('Kd '):
            colors[key] = np.array(line.split()[1:],float)*255
    for line in (folder / 'model_detailed.obj').read_text().splitlines():
        if line.startswith('v '):
            vertices.append(list(map(float,line.split()[1:])))
        elif line.startswith('usemtl '):
            key = line.split()[1]
        elif line.startswith('f '):
            faces.setdefault(key,[]).append([int(i)-1 for i in line.split()[1:]])
    return {k:np.asarray(vertices)[f] for k,f in faces.items()}, colors


def compare(old, new):
    report = {}
    for prefix in ['door','glass','glass_b4']:
        previous = old.get(prefix, np.empty((0,3,3))).reshape(-1,6,3).mean(axis=1)
        current = new.get(prefix, np.empty((0,3,3))).reshape(-1,6,3).mean(axis=1)
        distance, match = cKDTree(current).query(previous, distance_upper_bound=.1)
        close = np.isfinite(distance)
        report[prefix] = dict(previous=len(previous), current=len(current),
                              matched_10cm=len(np.unique(match[close])),
                              max_delta_m=float(distance[close].max()) if close.any() else None)
    deck = np.concatenate([faces for k,faces in new.items()
                           if k.startswith('roof') and k!='roof_b4'])
    polygons = [Polygon(tri[:,[0,2]]) for tri in deck]
    area = unary_union(polygons)
    report['roof_union_m2'] = area.area
    report['overlap_m2'] = sum(p.area for p in polygons)-area.area
    report['envelope_gap_m2'] = area.convex_hull.area-area.area
    report['adjacent_unchanged'] = bool(np.array_equal(old['roof_b4'],new['roof_b4']))
    return report


def view(model, colors, frame):
    vertices, rgb = [], []
    for key, triangles in model.items():
        if key in ('grass','pavement','ground'):
            continue
        normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normals /= np.maximum(1e-9,np.linalg.norm(normals,axis=1)[:,None])
        light = .79+.48*(normals@[.3,.38,-.89])
        vertices.extend(triangles.reshape(-1,3))
        rgb.extend(np.repeat(light[:,None]*colors[key],3,axis=0))
    img = render(vertices, np.arange(len(vertices)).reshape(-1,3), np.clip(rgb,0,255),
                 az=-37,el=37,size=1600,frame_from=frame,perspective_depth=True)
    return img[290:1380,65:1535]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    old,a = read_model(args.baseline)
    new,b = read_model(args.output)
    report = compare(old,new)
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    vertices = np.vstack([new['wall'],new['wall_b4']]).reshape(-1,3)
    center = (vertices.min(axis=0)+vertices.max(axis=0))/2
    frame = (vertices-center)*1.09+center
    panels = []
    for label,model,c in [('before',old,a),('after',new,b)]:
        img = view(model,c,frame)
        cv2.imwrite(str(args.output/(label+'.png')),img)
        panels.append(cv2.resize(img,(630,467),interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(args.output/'comparison.jpg'),np.hstack(panels))


if __name__=='__main__':
    main()
