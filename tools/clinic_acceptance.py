"""Audit three independent clinic exports, using camera alignment only."""
from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from tools.check_v9_inputs import digest, inventory, MANIFEST
from tools.v9_trials_report import camera_map, match_footprints, outlines, read, verify_exports


def projection(triangles):
    return unary_union([Polygon(tri[:, [0, 2]]) for tri in triangles])


def inspect(raw, model):
    report = read(raw / "report.json")
    meta = read(model / "odm_texturing/mesh_meta.json")
    cameras = camera_map(raw / "openmvs/dense_cameras.json")
    groups = verify_exports(model, meta)
    main, = outlines(groups, meta)
    roof = projection(groups["roof"])
    shed = projection(groups["shed_roof_b1"])
    # The building has two long facades. In viewer coordinates the
    # north-facing wall in the acceptance reference is the larger Z edge.
    mid = main.centroid.y
    glass = groups["glass"].reshape(-1, 6, 3)
    north = [panel for panel in glass if np.ptp(panel[:, 2]) < .001
             and panel[:, 2].mean() > mid]
    doors = [dict(x=round(float(p[:, 0].mean()), 3), z=round(float(p[:, 2].mean()), 3),
                  width=round(float(np.linalg.norm(np.ptp(p[:, [0, 2]], axis=0))), 3))
             for p in groups.get("door", np.empty((0, 3, 3))).reshape(-1, 6, 3)]
    widths = sorted(round(float(np.ptp(p[:, 0])), 3) for p in north)
    relief = float(np.ptp(groups["roof"][:, :, 1]))
    info = meta["buildings_detail"]
    shared = main.boundary.intersection(shed.boundary).length
    eye = (groups["wall"][:, :, 1].min()+groups["wall"][:, :, 1].max())/2
    panels = [dict(x=round(float(p[:, 0].mean()), 3), z=round(float(p[:, 2].mean()), 3),
                   width=round(float(np.ptp(p[:, 0])), 3),
                   floor=1 if p[:, 1].mean() < eye else 2) for p in north]
    central = [p for p in panels if p['width'] > 2.4]
    log = (model.parent/'gui.log').read_text(encoding='utf8')
    cloud = raw/'openmvs/dense.npz'
    source = read(raw.parent/'settings.json')
    photo_dir = Path(source['image_dir'])
    expected = read(MANIFEST)['datasets']['校医院']
    evidence = read(model.parent/'doors/summary.json')['walls']
    poses = read(model.parent/'doors/ortho/walls.json')['walls']
    west = [p['file'] for p in poses if max(p['a'][0],p['b'][0]) < main.bounds[0]+.2]
    west_confirmed = any(d['wall'] in west and d['auto_kept'] for d in evidence)
    registered = {Path(k).name for k in cameras}
    checks = dict(
        independent=not report['settings']['reuse_mvs'] and report['sfm']['registered']==len(cameras)==70
                    and inventory(photo_dir)==expected and registered=={p.name for p in photo_dir.glob('*.JPG')}
                    and str(cloud.resolve()) in log and not source['lod_manual_cuts']
                    and not source['lod_manual_footprint'],
        split=info[1]['kind']=='shed' and info[1]['roof_style']=='gable' and
              main.intersection(shed).area < .001 and shared > 2,
        level=relief < .001 and info[0]['roof_style']=='flat',
        closed=main.is_valid and main.difference(roof).area < .001,
        north=len(widths)==18 and sorted(p['floor'] for p in central)==[1,2]
              and sum(p['floor']==1 for p in panels)==9 and log.count('立面多视复核') >= 3,
        entrances=len(doors)==2 and any(d['width']>3.5 and d['z']<mid for d in doors)
                  and any(.8<d['width']<1.5 and d['x']<main.bounds[0]+.2 for d in doors)
                  and west_confirmed and '整樘宽门' in log)
    row = dict(raw=str(raw), model=str(model), points=report['dense']['points'],
               cloud_sha256=digest(cloud), cameras=len(cameras), images_sha256=expected['sha256'],
               rtk_camera_rmse_m=report['sfm']['camera_rmse_m'],
               main_m2=main.area, shed_m2=shed.area, shared_m=shared, roof_range_m=relief,
               doors=doors, north=panels, checks=checks,
               main_ring=list(main.exterior.coords), shed_ring=list(shed.exterior.coords))
    return row, main, shed, cameras


def run(root, folders, output=None):
    records, data, comparisons = [], [], []
    for n in range(1, 4):
        raw, = (root/f"raw{n}").glob("*/report.json")
        model, = (root/folders[n-1]).glob("*/report.json")
        row, main, shed, cameras = inspect(raw.parent, model.parent)
        records.append(row)
        data.append((main, shed, cameras))
    for i,j in combinations(range(3), 2):
        a,b,c = data[i]
        d,e,f = data[j]
        match = match_footprints([a],[d],c,f)
        comparisons.append(dict(pair=[i+1,j+1],main=match["minimum"],
                                shed=match_footprints([b],[e],c,f)["minimum"],
                                fit=match["camera_fit"], transform=match["transform"]))
    passed = (len({r['cloud_sha256'] for r in records})==3
              and all(all(r['checks'].values()) for r in records)
              and min(min(p['main'], p['shed']) for p in comparisons)>=.95)
    result = dict(passed=passed, trials=records, comparisons=comparisons)
    with (output or root/"acceptance.json").open("x", encoding="utf8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(passed,comparisons)
    return passed


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folders", nargs=3, default=["mesh1","mesh2","mesh3"])
    args = parser.parse_args()
    raise SystemExit(0 if run(args.root, args.folders, args.output) else 1)
