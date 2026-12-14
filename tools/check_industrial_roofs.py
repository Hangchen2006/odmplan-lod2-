"""Compare frozen industrial surveys, including closed and cut mesh coverage."""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from recon.industrial_roof import refine
from recon.large_roof import detect_industrial_buildings
from recon.lod_buildings import build_mesh_from_buildings, _rot_align_up


def check_mesh(buildings, openings):
    owners = []
    vertices, faces, _, types = build_mesh_from_buildings(
        buildings, use_default_envelope=False, face_owners=owners, wall_openings=openings)
    roof = buildings[0].span_roof
    selected = np.isin(types, ['roof', 'roof_band']) & (np.asarray(owners) < len(buildings)-1)
    panels = vertices[faces[selected]]
    normals = np.cross(panels[:, 1]-panels[:, 0], panels[:, 2]-panels[:, 0])
    total = normals[:, 1].sum()/2
    area = unary_union([Polygon(panel[:, [0, 2]]) for panel in panels]).area
    target = (roof.width-.4)*(np.ptp(roof.knots)-.4)
    if (normals[:, 1] <= 0).any() or max(abs(total-target), abs(area-target)) > .01:
        raise ValueError(f'Roof area mismatch: {total}, {area}, expected {target}')
    return round(float(area), 3)


def compare(src, photos):
    with np.load(src/'dense.npz') as data:
        points = data['points']
    initial = detect_industrial_buildings(points)
    row = dict(name=src.parent.name, industrial=initial is not None)
    if initial is None:
        return row
    cameras = json.loads((src/'dense_cameras.json').read_text(encoding='utf8'))
    logs = []
    result = refine(initial, points, cameras, photos, _rot_align_up(np.array([0., 0., 1.])), logs.append)
    row['logs'] = logs
    for key, buildings in [('old', initial), ('new', result)]:
        sides = np.diff(buildings[0].footprint_xz[:3], axis=0)
        row[key] = np.linalg.norm(sides, axis=1).round(3).tolist()
    roof = result[0].span_roof
    if roof is not None:
        row['profile'] = np.c_[roof.knots, roof.levels-result[0].ground_y].round(3).tolist()
        row['closed_area'] = check_mesh(result, None)
        row['opened_area'] = check_mesh(result, {(0, 0): [dict(kind='window', bounds=[5,4,7,6])]})
        row['boxes'] = np.asarray(roof.boxes).round(3).tolist()
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('images', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('surveys', type=Path, nargs='+')
    args = parser.parse_args()
    rows = []
    for folder in args.surveys:
        row = compare(folder, args.images)
        rows.append(row)
        print(row['name'], row.get('new'), row.get('closed_area'), flush=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf8')
