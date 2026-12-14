"""Compare wall openings separately from recessed panels, without changing V9 scores."""
import argparse
from pathlib import Path

import numpy as np

from tools.v9_review import MAX_DEPTH, evaluate, match, overlaps, panels, read, save


def wall_boxes(folder):
    path = folder / "odm_texturing/facade_evidence/openings.json"
    result = []
    for wall in read(path):
        a = np.array(wall["start_xz"])
        axis = np.array(wall["end_xz"]) - a
        axis /= np.linalg.norm(axis)
        for i, opening in enumerate(wall["openings"]):
            l, b, r, t = opening["bounds"]
            pt = a + axis*((l+r)/2)
            result.append(dict(id=f"b{wall['building']}_e{wall['edge']}_{i:03}",
                               kind=opening["kind"], axis=axis.tolist(),
                               center=[pt[0], wall["ground_y"]+(b+t)/2, pt[1]],
                               width=r-l, height=t-b))
    return result


def diagnose(rows, run):
    exported = panels(run / "odm_texturing/model_detailed.obj")
    boxes = wall_boxes(run)
    # Establish a one-to-one link to actual exported panels before comparing wall data.
    targets = []
    for box in boxes:
        x, y, z = box["center"]
        w, h = box["width"]/2, box["height"]/2
        targets.append(dict(origin=[x,y,z], axis=box["axis"], bounds=[-w,-h,w,h]))
    scores = overlaps(targets, exported)
    for i, box in enumerate(boxes):
        for j, panel in enumerate(exported):
            if box["kind"] != panel["kind"] or scores[i,j] < .99:
                scores[i,j] = 0
    pairs = match(scores)
    if len(pairs) != len(boxes) or len(exported) != len(boxes):
        raise ValueError("导出面板与开口记录未一一对应")
    result = evaluate(rows, boxes, proxy=True)
    result["mode"] = "wall_to_wall_diagnostic_only"
    result["max_depth_m"] = MAX_DEPTH
    result["panels"] = []
    for i, j in pairs.items():
        box, panel = boxes[i], exported[j]
        u, v = box["axis"]
        normal = np.array([v, 0., -u])
        inset = float((np.array(box["center"])-panel["center"]) @ normal)
        result["panels"].append(dict(opening=box["id"], exported=panel["id"], inset_m=inset))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--same-frame", action="store_true", required=True)
    args = parser.parse_args()
    report = diagnose(read(args.seed)["rows"], args.run)
    save(args.out, report)
    print(report["by_wall"])
