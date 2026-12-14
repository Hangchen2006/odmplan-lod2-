"""Geometric checks on aligned, rectangular multispan factory OBJ exports."""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

from tools.compare_industrial import read_model


def footprint(triangles):
    vertices = triangles.reshape(-1, 3)
    low = vertices[:, 1].min()
    base = vertices[vertices[:, 1] < low+.001]
    polygon = MultiPoint(base[:, [0, 2]]).convex_hull
    if polygon.area == 0 or polygon.area < .999 * polygon.minimum_rotated_rectangle.area:
        raise ValueError("Expected a rectangular building base")
    return polygon


def iou(a, b):
    return a.intersection(b).area / a.union(b).area


def measure(run):
    mesh, _ = read_model(run)
    meta = json.loads((run/'odm_texturing/mesh_meta.json').read_text(encoding='utf-8'))
    roof = meta['industrial_roof']
    owners = meta['buildings_detail']
    structures = [i for i, b in enumerate(owners) if b['kind'] == 'roof_structure']
    others = [i for i, b in enumerate(owners) if i and b['kind'] == 'building']
    main = footprint(mesh['wall'])
    raised = [mesh[f'roof_b{i}'] for i in structures]
    neighbor = [footprint(mesh[f'wall_b{i}']) for i in others]
    deck = np.vstack([mesh['roof'], *raised, *([mesh['roof_band']] if 'roof_band' in mesh else [])])
    polygons = [Polygon(t[:, [0, 2]]) for t in deck]
    union = unary_union(polygons)
    target = main.buffer(-.2, join_style=2)
    profile = np.asarray(roof['profile_m'])
    slope = np.diff(profile[:, 1])/np.diff(profile[:, 0])
    # Check the exported inclined faces against the profile, independent of band cuts.
    ring = np.asarray(main.exterior.coords)
    edges = np.diff(ring, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    idx = np.argmin(abs(lengths-roof['depth_m']))
    direction = edges[idx]/lengths[idx]
    ground = mesh['wall'][:, :, 1].min()
    surface = np.vstack([mesh[k] for k in ('roof', 'roof_band') if k in mesh]).reshape(-1, 3)
    x = surface[:, [0, 2]] @ direction
    x -= (ring @ direction).min()
    residual = min(float(np.max(abs(surface[:, 1]-ground-np.interp(t,*profile.T))))
                   for t in (x, lengths[idx]-x))
    metrics = dict(footprint_m2=main.area, sides_m=sorted(lengths[:2].round(5).tolist()),
                   deck_m2=union.area, gap_m2=target.difference(union).area,
                   outside_m2=union.difference(target).area,
                   overlap_m2=sum(p.area for p in polygons)-union.area,
                   slopes=len(slope), ridges=int(((slope[:-1]>0)&(slope[1:]<0)).sum()),
                   valleys=int(((slope[:-1]<0)&(slope[1:]>0)).sum()),
                   profile_error_m=residual, bands=len(roof['bands']),
                   raised=len(raised), neighbors=len(others))
    return metrics, main, raised, neighbor


def compare(reference, run):
    ref, base, raised, other = measure(reference)
    result, hall, tops, buildings = measure(run)
    result['footprint_iou'] = iou(base, hall)
    result['max_outline_error_m'] = base.boundary.hausdorff_distance(hall.boundary)
    result['raised_unchanged'] = len(raised) == len(tops) and all(
        a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-4) for a,b in zip(raised,tops))
    result['neighbor_iou'] = [iou(a,b) for a,b in zip(other,buildings)]
    result['geometry_pass'] = bool(
        result['footprint_iou'] >= .95 and result['raised_unchanged']
        and len(buildings) == len(other) and all(x >= .95 for x in result['neighbor_iou'])
        and all(result[k] == ref[k] for k in ('slopes','ridges','valleys'))
        and max(result[k] for k in ('gap_m2','outside_m2','overlap_m2','profile_error_m')) < .01)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--same-frame", action="store_true", required=True)
    args = parser.parse_args()
    results = {str(p): compare(args.reference, p) for p in args.runs}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, ensure_ascii=False)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if not all(r['geometry_pass'] for r in results.values()):
        raise SystemExit(1)
