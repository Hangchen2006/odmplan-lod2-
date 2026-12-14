"""Check that each stereo awning survives footprint clipping in OBJ and PLY."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tools.compare_industrial import read_model


def corners(wall, cap):
    a = np.asarray(wall["start_xz"])
    u = np.asarray(wall["end_xz"])-a
    u = u / np.linalg.norm(u)
    out = np.array([u[1], -u[0]])
    l, bottom, r, top = cap["bounds"]
    pts = []
    for x, y, depth in product((l, r), (bottom, top), (0, cap["depth_m"])):
        p = a+x*u+depth*out
        pts.append([p[0], wall["ground_y"]+y, p[1]])
    return np.array(pts)


def check_slab(triangles, expected):
    """A box must have two triangles on each face and no open boundary."""
    distances, indices = cKDTree(expected).query(triangles)
    local = indices[(distances < .001).all(axis=1)]
    if len(local) != 12:
        raise ValueError(f"Expected 12 awning triangles, found {len(local)}")
    edges = Counter()
    sides = Counter()
    for tri in local:
        if len(set(tri)) != 3:
            raise ValueError("Degenerate awning triangle")
        for x, y in zip(tri, np.roll(tri, -1)):
            edges[x, y] += 1
        for bit in (1, 2, 4):
            if np.all((tri & bit) == (tri[0] & bit)):
                sides[bit, tri[0] & bit] += 1
    if len(sides) != 6 or set(sides.values()) != {2} or any(
            count != 1 or edges[b, a] != 1 for (a, b), count in edges.items()):
        raise ValueError("Open or inconsistent awning faces")


def verify(run):
    import open3d as o3d
    folder = run/"odm_texturing"
    walls = json.loads((folder/"facade_evidence/openings.json").read_text(encoding="utf8"))
    model, _ = read_model(run)
    mesh = o3d.io.read_triangle_mesh(str(folder/"model_mesh.ply"))
    ply = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    report = []
    for wall in walls:
        for cap in wall.get("canopies", []):
            if len({v["image"] for v in cap["views"]}) < 2:
                raise ValueError("Missing independent observations")
            expected = corners(wall, cap)
            check_slab(model.get("canopy", np.empty((0, 3, 3))), expected)
            check_slab(ply, expected)
            paired = "door_bounds" in cap
            if paired:
                doors = [o for o in wall["openings"] if o["kind"] == "door"
                         and o["bounds"] == cap["door_bounds"] and o.get("canopy_bounds") == cap["bounds"]]
                if len(doors) != 1 or doors[0]["bounds"][3] >= cap["bounds"][1]:
                    raise ValueError("Door is missing or crosses the awning")
            report.append(dict(building=wall["building"], edge=wall["edge"], paired=paired,
                               bounds=cap["bounds"], depth_m=cap["depth_m"]))
    if not report:
        raise ValueError("No stereo awnings to verify")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run), indent=2))
