"""Build an isolated factory candidate from the audited roof and detailed OBJ."""
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from tools.preview_mesh import render

BASE = Path("output/materials/factory/odm_texturing")
AUDIT = Path("output/factory_audit")
OUT = Path("output/factory_roof_v2")


def read_obj(path):
    vertices, groups = [], {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if line.startswith("v "):
            vertices.append(list(map(float, fields[1:])))
        elif line.startswith("usemtl "):
            faces = groups.setdefault(fields[1], [])
        elif line.startswith("f "):
            faces.append([int(i) - 1 for i in fields[1:]])
    v = np.asarray(vertices)
    return {name: v[faces] for name, faces in groups.items()}


def north_edge():
    # Longest line per registered view in the visually verified eave band.
    lines = {}
    with (AUDIT / "north.csv").open() as stream:
        for row in csv.DictReader(stream):
            offset = float(row["north_of_model_m"])
            width = int(row["right_px"]) - int(row["left_px"])
            if 46 < offset < 48:
                key = row["image"]
                lines[key] = max(lines.get(key, (0, 0)), (width, offset))
    offsets = [value for width, value in lines.values()]
    if len(offsets) < 2 or np.ptp(offsets) > 0.8:
        raise ValueError("North edge lacks consistent independent views")
    return -round(float(np.median(offsets)), 1)


def fit_deck(points, north):
    # Survey-specific ridge and valley seeds from the 1 m cross section.
    s, w, h = points.T
    bare = (w > 5) & (w < 151) & ((s < -10) | (w < 53) | (w > 105)) & (h > 10) & (h < 14)
    samples = []
    for k in range(-42, 85):
        heights = h[bare & (s >= k) & (s < k + 1)]
        if len(heights) >= 20:
            samples.append((k + .5, np.median(heights)))
    x, y = np.array(samples).T
    seeds = np.array([-36., -18., 1., 19., 37., 54., 71.])
    init = np.r_[seeds, 12.4, 13.3, 11.6, 13.3, 11.6, 13.3, 11.6, 13.1, 11.5]

    def residual(params):
        return np.interp(x, np.r_[north, params[:7], 87], params[7:]) - y

    delta = np.r_[np.full(7, 3.), np.full(9, .65)]
    fit = least_squares(residual, init, bounds=(init-delta, init+delta),
                        loss="soft_l1", f_scale=.08)
    knots = np.r_[north, fit.x[:7], 87]
    levels = fit.x[7:]
    return knots, levels, len(x), np.median(abs(fit.fun)), np.median(abs(y - 13.03))


def build(original, origin, axes, base, cloud, north):
    def local(v):
        return np.c_[(v[:, [0, 2]] - origin) @ axes.T, v[:, 1] - base]

    def world(p):
        xz = p[:, :2] @ axes + origin
        return np.c_[xz[:, 0], p[:, 2] + base, xz[:, 1]]

    points = local(cloud)
    knots, levels, count, mad, old = fit_deck(points, north)
    s, w, h = points.T
    strips = []
    for center in knots[[3, 5, 7]]:
        mask = (abs(s-center) < 8) & (w > 50) & (w < 106) & (h > 14.3) & (h < 17)
        bounds = np.percentile(points[mask], [1, 99], axis=0)
        lo, hi = np.round(bounds[:, :2], 1)
        top = round(float(np.percentile(h[mask], 90)), 2)
        strips.append([*lo, *hi, top])

    skip = {"roof", "wall"} | {f"{m}_b{i}" for i in range(1, 4) for m in ("roof", "wall")}
    groups = {k: list(f) for k, f in original.items() if k not in skip}
    wall = local(original["wall"].reshape(-1, 3)).reshape(-1, 3, 3)
    wall = wall[np.max(abs(wall[:, :, 0]), axis=1) > .01]
    cap = round(float(max(levels)) + .25, 2)
    bottom = float(original["pavement"][0, 0, 1] - base)
    wall[:, :, 2][wall[:, :, 2] > 13] = cap
    wall[:, :, 2][abs(wall[:, :, 2]) < .001] = bottom
    groups["wall"] = list(world(wall.reshape(-1, 3)).reshape(-1, 3, 3))

    def quad(name, corners, outward):
        v = world(np.asarray(corners))
        direction = world(np.array([outward]))[0] - world(np.zeros((1, 3)))[0]
        if np.cross(v[1]-v[0], v[2]-v[0]) @ direction < 0:
            v = v[::-1]
        groups.setdefault(name, []).extend(v[[[0, 1, 2], [0, 2, 3]]])

    def side(name, a, b, low_a, low_b, top, normal):
        quad(name, [(*a, low_a), (*b, low_b), (*b, top), (*a, top)], normal)

    side("wall", (north, 0), (north, 156), bottom, bottom, cap, (-1, 0, 0))
    for j, sign in [(0, -1), (156, 1)]:
        side("wall", (north, j), (0, j), bottom, bottom, cap, (0, sign, 0))

    def deck(u):
        return float(np.interp(u, knots, levels))

    def panel(name, u, v, l, r, f):
        quad(name, [(u, l, f(u)), (v, l, f(v)), (v, r, f(v)), (u, r, f(u))], (0, 0, 1))

    # Partition at every slope break and raised strip. No deck beneath the strips.
    lip = .2
    cuts = sorted([north+lip, 87-lip, *knots[1:-1], *[p[i] for p in strips for i in (0, 2)]])
    for u, v in zip(cuts, cuts[1:]):
        active = next((p for p in strips if p[0] <= u and v <= p[2]), None)
        if active:
            _, left, _, right, top = active
            idx = strips.index(active) + 1
            panel("roof", u, v, lip, left, deck)
            panel("roof", u, v, right, 156-lip, deck)
            panel(f"roof_b{idx}", u, v, left, right, lambda _: top)
            for j, sign in [(left, -1), (right, 1)]:
                side(f"wall_b{idx}", (u, j), (v, j), deck(u), deck(v), top, (0, sign, 0))
        else:
            panel("roof", u, v, lip, 156-lip, deck)
        for j, sign in [(lip, 1), (156-lip, -1)]:
            side("wall", (u, j), (v, j), deck(u), deck(v), cap, (0, sign, 0))
    for i, (u, l, v, r, top) in enumerate(strips, 1):
        for k, sign in [(u, -1), (v, 1)]:
            side(f"wall_b{i}", (k, l), (k, r), deck(k), deck(k), top, (sign, 0, 0))
    for k, sign in [(north+lip, 1), (87-lip, -1)]:
        side("wall", (k, lip), (k, 156-lip), deck(k), deck(k), cap, (sign, 0, 0))
        panel("wall", k-sign*lip, k, 0, 156, lambda _: cap)
    for l in (0, 156-lip):
        panel("wall", north+lip, 87-lip, l, l+lip, lambda _: cap)
    report = dict(north_m=north, depth_m=87-north, width_m=156, profile_bins=count,
                  median_abs_residual_m=mad, old_residual_m=old, cap_m=cap,
                  profile=np.c_[knots, levels].round(3).tolist(), strips=strips)
    return {k: np.asarray(v) for k, v in groups.items()}, report


def export(groups, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE / "model_detailed.mtl", out / "model_detailed.mtl")
    path = out / "model_detailed.obj"
    with path.open("w") as stream:
        stream.write(f"mtllib model_detailed.mtl\no {out.name}\n")
        n = 1
        for name, triangles in groups.items():
            stream.write(f"usemtl {name}\n")
            for x, y, z in triangles.reshape(-1, 3):
                stream.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for _ in triangles:
                stream.write(f"f {n} {n+1} {n+2}\n")
                n += 3
    return read_obj(path)


def materials():
    palette = {}
    for line in (BASE / "model_detailed.mtl").read_text().splitlines():
        if line.startswith("newmtl "):
            key = line.split()[1]
        if line.startswith("Kd "):
            palette[key] = np.array(line.split()[1:], float) * 255
    return palette


def viewer(groups, out=OUT, *, palette=None):
    if palette is None:
        palette = materials()
    triangles = np.concatenate(list(groups.values()))
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    assert np.all(lengths > 1e-9)
    normals /= lengths[:, None]
    colors = np.vstack([np.tile(palette[key], (3*len(f), 1)) for key, f in groups.items()])
    with np.load(BASE.parent / "viewer_data.npz") as source:
        data = {k: source[k] for k in source.files if not k.startswith("mesh_")}
    data.update(mesh_vertices=triangles.reshape(-1, 3).astype("f"),
                mesh_triangles=np.arange(3*len(triangles), dtype=np.int32).reshape(-1, 3),
                mesh_colors=colors.round().astype(np.uint8),
                mesh_normals=np.repeat(normals, 3, axis=0).astype("f"))
    np.savez_compressed(out / "viewer_data.npz", **data)
    mesh = dict(vertices=3*len(triangles), faces=len(triangles), buildings=5,
                textured=False, mesh_style="lod2", has_ground_plane=True,
                backend="Factory roof candidate", texture_backend="photo_colors")
    (out / "report.json").write_text(json.dumps(dict(mesh=mesh, source=str(BASE)), indent=2))


def preview(groups, name, frame, out=OUT):
    palette = materials()
    vertices, colors = [], []
    for key, faces in groups.items():
        if key in ("pavement", "grass"):
            continue
        normal = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        light = .77 + .43 * (normal @ [.15, .5, -.84])
        vertices.extend(faces.reshape(-1, 3))
        colors.extend(np.repeat(light[:, None] * palette[key], 3, axis=0))
    img = render(vertices, np.arange(len(vertices)).reshape(-1, 3),
                 np.clip(colors, 0, 255), az=-37, el=37, size=1600, frame_from=frame)
    cv2.imwrite(str(out / name), img[285:1315, 75:1525])


def main():
    original = read_obj(BASE / "model_detailed.obj")
    sources = json.loads((BASE / "facade_evidence/openings.json").read_text())
    wall = next(w for w in sources if w["building"] == 0 and w["edge"] == 0)
    origin = np.array(wall["start_xz"])
    axis = (np.array(wall["end_xz"]) - origin) / 87
    axes = np.array([axis, [-axis[1], axis[0]]])
    source, = Path("output").glob("_gui_factory_shutter_20261211_003012/factory/*_20261211_003029/openmvs/dense.npz")
    cloud = np.load(source)["points"]
    groups, report = build(original, origin, axes, wall["ground_y"], cloud, north_edge())
    result = export(groups)
    for name in ("glass", "glass_b4", "trim", "door", "reveal", "reveal_b4", "wall_b4", "roof_b4"):
        np.testing.assert_array_equal(original[name], result[name])
    roof = np.concatenate([result[name] for name in ("roof", "roof_b1", "roof_b2", "roof_b3")])
    normals = np.cross(roof[:, 1]-roof[:, 0], roof[:, 2]-roof[:, 0])
    assert np.all(normals[:, 1] > 0)
    area = float(normals[:, 1].sum()/2)
    np.testing.assert_allclose(area, (report["depth_m"]-.4)*155.6, atol=.002)
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    surface = unary_union([Polygon(f[:, [0, 2]]) for f in roof])
    assert abs(area-surface.area) < .002
    distances = (result["wall"][:, :, [0, 2]] - origin) @ axis
    assert not np.any(np.max(abs(distances), axis=1) < .001)
    assert report["median_abs_residual_m"] < report["old_residual_m"]
    viewer(result)
    report.update(roof_projected_m2=area, triangles=sum(map(len, result.values())),
                  openings_unchanged=True, old_north_wall_removed=True)
    summary = json.dumps(report, indent=2)
    (OUT / "checks.json").write_text(summary)
    print(summary)
    frame = np.concatenate([result["wall"], result["wall_b4"]]).reshape(-1, 3)
    preview(result, "after.png", frame)
    preview(original, "before.png", frame)
    for name in ("before", "after"):
        im = cv2.imread(str(OUT / (name+".png")))
        cv2.imwrite(str(OUT / (name+".jpg")), cv2.resize(im, (725, 515), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
