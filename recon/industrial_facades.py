"""Measure industrial openings on independent, visibility-checked photographs."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from . import lod2_ortho_tex as ortho
from .lod_detail import _ccw
from .photo_doors import _door_env, _run, find_door_python

REPO = Path(__file__).resolve().parents[1]
PPM = 24


def _tiles(length: float, extent: float) -> list[tuple[float, float]]:
    if length <= extent:
        return [(0, length)]
    n = int(np.ceil((length - extent) / (0.72 * extent))) + 1
    return [(float(start), float(start + extent)) for start in np.linspace(0, length - extent, n)]


def _camera_center(cam: dict) -> np.ndarray:
    center = cam.get("center")
    if center is not None:
        return np.asarray(center, dtype=float)
    return -np.asarray(cam["R"]).reshape(3, 3).T @ np.asarray(cam["t"])


def _wall_offset(points, a, unit, length, base, height, *, allow_inset=False):
    normal = np.array([unit[1], -unit[0]])
    delta = points[:, [0, 2]] - a
    u, depth = delta @ unit, delta @ normal
    y = points[:, 1] - base
    section = (u > 2) & (u < length - 2) & (y > 2.5) & (y < height - 2)
    counts, edges = np.histogram(depth[section], bins=np.arange(-3.5, 3.51, .25))
    peak = int(counts.argmax())
    offset = float((edges[peak] + edges[peak + 1]) * .5)
    support = section & (np.abs(depth - offset) < .30)
    if (abs(offset) if allow_inset else offset) < .5 or counts[peak] < max(80, 2.8 * counts.mean()):
        return None
    if np.ptp(np.percentile(u[support], [5, 95])) < .32 * length:
        return None
    if np.ptp(np.percentile(y[support], [5, 95])) < 3:
        return None
    return offset


def _wall_gradient(points, a, unit, length, base, height):
    """Fit a small angular correction for rectification only, in wall coordinates."""
    if length < 36 or height < 6:
        return None
    y = points[:,1]-base
    delta = points[(y>2.5)&(y<height-2)][:,[0,2]]-a
    u,depth = delta@unit,delta@np.array([unit[1],-unit[0]])
    near = abs(depth)<1.5
    u,depth = u[near],depth[near]
    anchors = []
    for station in np.arange(4,length-3,6):
        samples = depth[abs(u-station)<3]
        counts,edges = np.histogram(samples,np.linspace(-1.5,1.5,31))
        peak = counts.argmax()
        if counts[peak] >= max(40,2.8*counts.mean()):
            anchors.append((station,edges[peak]+.05))
    if len(anchors)<6:
        return None
    t,d = np.array(anchors).T
    slope,offset = np.polyfit(t,d,1)
    ok = abs(d-t*slope-offset)<.15
    if ok.sum()<max(6,.8*len(d)) or np.ptp(t[ok])<.32*length:
        return None
    slope,offset = np.polyfit(t[ok],d[ok],1)
    if (abs(slope)*np.ptp(t[ok])<.40 or abs(slope)>.025
            or max(abs(offset),abs(offset+slope*length))>2):
        return None
    return float(offset),float(slope)


def _wall_segments(previous, current):
    """Map old tiles to the same world positions. Never transfer a displaced wall."""
    shifts, extra = {}, {}
    for bi, (old, new) in enumerate(zip(previous, current)):
        if new.kind != "building":
            continue
        before, after = _ccw(old.footprint_xz), _ccw(new.footprint_xz)
        for ei, (a, b) in enumerate(zip(after, np.roll(after, -1, axis=0))):
            key = (bi, ei)
            length = np.linalg.norm(b - a)
            axis = (b - a) / length
            ends = before[[ei, (ei + 1) % len(before)]] - a
            start, stop = ends @ axis
            if (np.max(abs(ends @ [axis[1], -axis[0]])) > .01
                    or start < -.01 or stop > length + .01 or stop <= start):
                extra[key] = [(0., length)]
                continue
            shifts[key] = max(0., start)
            extra[key] = [(l, r) for l, r in [(0., start), (stop, length)] if r-l > .5]
    return shifts, extra


def _views(vertices, faces, buildings, rotation, cameras, image_dir, directory, cancel=None,
           *, measured=None, segments=None, retained=None):
    centers = np.asarray([_camera_center(camera) for camera in cameras])
    depths = {}
    records = {}

    @lru_cache(maxsize=3)
    def image_for(index):
        path = ortho.resolve_image_path(image_dir, str(cameras[index].get("name", "")))
        return ortho._imread_rgb(path) if path is not None else None

    for bi, building in enumerate(buildings):
        if building.kind != "building":
            continue
        poly = _ccw(np.asarray(building.footprint_xz))
        height = building.eaves_y - building.ground_y
        midpoint = poly.mean(axis=0)
        for ei, (a, b) in enumerate(zip(poly, np.roll(poly, -1, axis=0))):
            if retained is not None and (bi, ei) not in retained:
                continue
            length = float(np.linalg.norm(b - a))
            unit = (b - a) / length
            along = np.array([unit[0], 0, unit[1]]) @ rotation
            up = np.array([0., 1., 0.]) @ rotation
            origin = np.array([a[0], building.ground_y, a[1]]) @ rotation
            outward = (a + b) / 2 - midpoint
            normal = np.array([outward[0], 0., outward[1]]) @ rotation
            normal /= np.linalg.norm(normal)
            if measured is not None:
                offset = measured.get((bi, ei))
                if offset is None:
                    continue
                origin += normal * offset
            spans = [(0., length)] if segments is None else segments.get((bi, ei), [])
            for u0, u1 in ((l+x, l+y) for l,r in spans for x,y in _tiles(r-l, 22.0)):
                for y0, y1 in _tiles(height, 10.0):
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError("用户取消")
                    # Estimate thresholds from photos with some context below
                    # the fitted ground plane, which can differ from the curb.
                    if measured is not None and y0 != 0:
                        continue
                    if y0 == 0:
                        y0 = -4.0 if measured is not None else -1.5
                    xx, yy = np.meshgrid(np.linspace(u0, u1, 9), np.linspace(y0, y1, 5))
                    samples = origin + xx.ravel()[:, None] * along + yy.ravel()[:, None] * up
                    delta = centers - samples.mean(axis=0)
                    distance = np.maximum(np.linalg.norm(delta, axis=1), 0.01)
                    frontal = (delta @ normal) / distance
                    eligible = np.flatnonzero(frontal >= 0.37)
                    if len(eligible) < 2:
                        continue
                    ranked = []
                    for index in eligible:
                        index = int(index)
                        camera = cameras[index]
                        if index not in depths:
                            depths[index] = ortho._render_depth(camera, vertices, faces, max_side=720)
                        d, scale = depths[index]
                        _, visible = ortho._visible_samples(samples, camera, d, scale)
                        fraction = visible.mean()
                        if fraction >= 0.45:
                            ranked.append((float(fraction * frontal[index] / np.sqrt(distance[index])), index))
                    if len(ranked) < 2:
                        continue
                    width = max(1, round((u1 - u0) * PPM))
                    rows = max(1, round((y1 - y0) * PPM))
                    du, dy = (u1 - u0) / width, (y1 - y0) / rows
                    x, y = np.meshgrid(u0 + (np.arange(width) + .5) * du,
                                       y1 - (np.arange(rows) + .5) * dy)
                    world = origin + x.ravel()[:, None] * along + y.ravel()[:, None] * up
                    chosen = []
                    for _, index in sorted(ranked, reverse=True):
                        if any(np.linalg.norm(centers[index] - centers[j]) < 2.0 for j in chosen):
                            continue
                        camera = cameras[index]
                        projection = ortho.project_points(world, camera)
                        d, scale = depths[index]
                        _, visible = ortho._visible_projection(projection, camera, d, scale)
                        if visible.mean() < 0.45:
                            continue
                        image = image_for(index)
                        if image is None:
                            continue
                        uv = [np.where(visible, dim, -1).reshape(rows, width).astype(np.float32)
                              for dim in projection[:2]]
                        rgb = cv2.remap(image, *uv, cv2.INTER_LINEAR, borderValue=(155, 155, 155))
                        prefix = "shutter" if measured is not None else "view"
                        name = f"{prefix}_{'extra_' if segments is not None else ''}{len(records):04}"
                        encoded, jpeg = cv2.imencode(".jpg", rgb[..., ::-1],
                                                      [cv2.IMWRITE_JPEG_QUALITY, 94])
                        if not encoded:
                            continue
                        jpeg.tofile(directory / f"{name}.jpg")
                        records[name] = ((bi, ei), index, u0, y1, du, dy, visible.reshape(rows, width))
                        chosen.append(index)
                        if len(chosen) == (7 if measured is not None else 3):
                            break
    return records


def _iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(hi - lo, 0))
    return intersection / max(1e-6, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection)


def _window_planes(buildings, rotation, cameras, offsets):
    """Express each camera in wall-local coordinates for ray/plane intersection."""
    centers = np.asarray([_camera_center(cam) for cam in cameras]) @ rotation.T
    planes = {}
    for edge, offset in offsets.items():
        bi, ei = edge
        building = buildings[bi]
        ring = _ccw(np.asarray(building.footprint_xz))
        unit = ring[(ei + 1) % len(ring)] - ring[ei]
        unit = unit / np.linalg.norm(unit)
        delta = centers[:, [0, 2]] - ring[ei]
        normal = np.array([unit[1], 0., -unit[0]]) @ rotation
        depth = delta @ [unit[1], -unit[0]]
        # Opposite image margins of nadir photos can imitate a second row.
        for j, camera in enumerate(cameras):
            if -np.asarray(camera["R"]).reshape(3, 3)[2] @ normal < .25:
                depth[j] = 0.
        local = np.column_stack((delta @ unit, centers[:, 1] - building.ground_y))
        planes[edge] = (offset, depth, local)
    return planes


def _on_plane(bounds, camera, plane):
    offset, depth, local = plane
    if depth[camera] <= abs(offset) + 1:
        return None
    rect = np.asarray(bounds).reshape(2, 2)
    return (rect + (local[camera] - rect) * (offset / depth[camera])).ravel()


def _recover_windows(items, cameras, plane, existing):
    # Only compare detections, never extend a row into unobserved space.
    anchors = np.asarray([row["bounds"] for row in existing if row["kind"] == "window"])
    if len(anchors) < 2:
        return
    sizes = anchors[:, 2:] - anchors[:, :2]
    proposals = []
    for kind, bounds, score, camera, name, box in items:
        if kind != "window" or score < .40:
            continue
        adjusted = _on_plane(bounds, camera, plane)
        if adjusted is not None:
            proposals.append((bounds, adjusted, camera, dict(
                image=cameras[camera]["name"], score=score, tile=name, box_px=box)))
    pairs = []
    for i, (a, aa, j, first) in enumerate(proposals):
        for b, bb, k, second in proposals[:i]:
            if j == k or first["image"] == second["image"]:
                continue
            if np.linalg.norm(_camera_center(cameras[j]) - _camera_center(cameras[k])) < 2:
                continue
            overlap = _iou(aa, bb)
            if overlap >= .65 and .25 <= _iou(a, b) < .44:
                pairs.append((overlap, (a + b) / 2, [first, second]))
    for overlap, merged, views in sorted(pairs, key=lambda pair: -pair[0]):
        # A partially hidden pane can look like a narrow window from both
        # cameras. Require comparable complete frames on the same floor.
        size = merged[2:] - merged[:2]
        similar = np.all(np.abs(sizes / size - 1) <= .25, axis=1)
        level = np.abs(anchors[:, 1] - merged[1]) <= .25 * size[1]
        if np.count_nonzero(similar & level) < 2:
            continue
        if any(np.all(np.minimum(merged[2:], row["bounds"][2:])
                      > np.maximum(merged[:2], row["bounds"][:2]) - .025) for row in existing):
            continue
        # Keep geometry on the original envelope, like the primary detections.
        existing.append(dict(kind="window", bounds=merged.tolist(), observed_bounds=merged.tolist(),
                             views=views, plane_offset_m=plane[0], plane_iou=float(overlap)))


def _confirm(views, raw, cameras, *, planes=None):
    candidates = defaultdict(list)
    for name, types in raw.items():
        edge, camera, u0, y1, du, dy, valid = views[name]
        height, width = valid.shape
        for kind, boxes in types.items():
            for box, score, _ in boxes:
                l, t, r, b = box
                if not (3 < l < r < width - 3 and 3 < t < b < height - 3):
                    continue
                if valid[int(t):int(np.ceil(b)), int(l):int(np.ceil(r))].mean() < 0.92:
                    continue
                bounds = np.array([u0 + l * du, y1 - b * dy, u0 + r * du, y1 - t * dy])
                w, h = bounds[2:] - bounds[:2]
                if kind == "door":
                    if (not 0.65 <= w <= 7.0 or not 1.6 <= h <= 6.0
                            or not -1.15 <= bounds[1] <= 1.35 or w / h > 1.9):
                        continue
                elif not (0.5 <= w <= 5.0 and 0.55 <= h <= 3.5 and bounds[1] >= 0.75):
                    continue
                candidates[edge].append((kind, bounds, score, camera, name, box))

    confirmed = defaultdict(list)
    centers = [_camera_center(cam) for cam in cameras]
    for edge, items in candidates.items():
        for kind, bounds, score, camera, name, box in sorted(items, key=lambda item: -item[2]):
            if any(_iou(bounds, prev["bounds"]) > 0.22 for prev in confirmed[edge]):
                continue
            measured = name.startswith("shutter_")
            matches = {camera: (bounds, score, name, box)}
            for other_kind, other, other_score, j, other_name, other_box in items:
                if (kind == other_kind and j not in matches
                        and measured == other_name.startswith("shutter_")
                        and np.linalg.norm(centers[camera] - centers[j]) >= 2
                        and _iou(bounds, other) >= (0.80 if measured else 0.44)):
                    matches[j] = (other, other_score, other_name, other_box)
            if len(matches) < 2:
                continue
            merged = np.median([value[0] for value in matches.values()], axis=0)
            observed = merged.tolist()
            if kind == "door":
                if score < (0.27 if measured else 0.40) or sorted(
                        (row[1] for row in matches.values()), reverse=True)[1] < (0.27 if measured else 0.28):
                    continue
                merged[1] = max(0.03, merged[1])
                if merged[3] - merged[1] < 1.6:
                    continue
            if any(np.all(np.minimum(merged[2:], p["bounds"][2:])
                          > np.maximum(merged[:2], p["bounds"][:2]) - 0.025)
                   for p in confirmed[edge]):
                continue
            confirmed[edge].append({"kind": kind, "bounds": merged.tolist(),
                                    "observed_bounds": observed, "views": [
                {"image": cameras[j]["name"], "score": val[1], "tile": val[2], "box_px": val[3]}
                for j, val in matches.items()]})
        if planes and edge in planes:
            _recover_windows(items, cameras, planes[edge], confirmed[edge])
    return dict(confirmed), candidates


def detect_openings(vertices, faces, buildings, rotation, cameras, image_dir, output,
                    log=None, cancel=None, *, keep_views=False, points=None, original_mesh=None):
    """Return confirmed wall-local rectangles indexed by building and edge."""
    notify = log or (lambda _message: None)
    python = find_door_python()
    if not python or image_dir is None or not cameras:
        notify("工厂立面门窗跳过：缺少检测环境、照片目录或相机")
        return {}
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix="views_") as staging:
        directory = output if keep_views else Path(staging)
        source_v, source_f, source = (vertices, faces, buildings) if original_mesh is None else original_mesh
        shifts, extra = _wall_segments(source, buildings) if original_mesh is not None else ({}, {})
        def collect(measured=None):
            base = _views(source_v, source_f, source, rotation, cameras, image_dir,
                          directory, cancel, measured=measured,
                          retained=shifts if original_mesh is not None else None)
            if original_mesh is None:
                return base
            remapped = {name: (edge, camera, start+shifts[edge], *rest)
                        for name, (edge, camera, start, *rest) in base.items() if edge in shifts}
            remapped.update(_views(vertices, faces, buildings, rotation, cameras, image_dir,
                                   directory, cancel, measured=measured, segments=extra))
            return remapped
        views = collect()
        measured = {}
        window_offsets = {}
        if points is not None:
            for bi, building in enumerate(source):
                if building.kind != "building":
                    continue
                ring = _ccw(np.asarray(building.footprint_xz))
                for ei, (a, b) in enumerate(zip(ring, np.roll(ring, -1, axis=0))):
                    if original_mesh is not None and (bi, ei) not in shifts:
                        continue
                    length = np.linalg.norm(b - a)
                    offset = _wall_offset(points, a, (b - a) / length, length,
                                          building.ground_y, building.eaves_y - building.ground_y,
                                          allow_inset=True)
                    if offset is not None:
                        window_offsets[bi, ei] = offset
                        if offset > 0:
                            measured[bi, ei] = offset
        if measured:
            views.update(collect(measured))
            notify(f"工厂卷帘门：按点云实测墙面复核 {len(measured)} 面墙")
        notify(f"工厂立面门窗：{len(views)} 张独立视角整流分块")
        if not views:
            return {}
        ground_tiles = [name for name, (_, _, _, y1, _, dy, valid) in views.items()
                        if not name.startswith("shutter_") and y1 - dy * valid.shape[0] <= 1.35]
        (directory / "ground_tiles.json").write_text(json.dumps(ground_tiles), encoding="utf-8")
        result = _run([python, str(REPO / "tools" / "detect_facade_openings.py"), str(directory)],
                      cwd=REPO, env=_door_env(), timeout=max(900, 4 * len(views)))
        if result.returncode:
            raise RuntimeError(result.stderr[-1200:] or f"检测器退出码 {result.returncode}")
        raw = json.loads((directory / "detections.json").read_text(encoding="utf-8"))
        planes = _window_planes(buildings, rotation, cameras, window_offsets)
        openings, candidates = _confirm(views, raw, cameras, planes=planes)
        recovered = sum("plane_iou" in row for rows in openings.values() for row in rows)
        notify(f"工厂立面：实测墙面复核新增 {recovered} 扇双视角窗")
        canopies = {}
        rejected = []
        if buildings and getattr(buildings[0], "span_roof", None) is not None:
            from .industrial_frames import recover
            from .industrial_awnings import separate
            try:
                gradients = {}
                if points is not None:
                    hall = buildings[0]
                    ring = _ccw(hall.footprint_xz)
                    for ei,(a,b) in enumerate(zip(ring,np.roll(ring,-1,axis=0))):
                        length = np.linalg.norm(b-a)
                        unit = (b-a)/length
                        if abs(unit@hall.span_roof.axes[0])<.999:
                            continue
                        fit = _wall_gradient(points,a,unit,length,hall.ground_y,
                                             hall.eaves_y-hall.ground_y)
                        if fit:
                            gradients[0,ei] = fit
                            notify(f"厂房实测墙线：整流沿墙纠偏 {fit[1]*length:.2f} m")
                counts = recover(buildings[0], cameras, rotation, image_dir,
                                 directory, window_offsets, openings, cancel, canopies=canopies,
                                 gradients=gradients)
                notify(f"厂房连续窗列：独立视角复核新增 {sum(n for _,n in counts.values())} 扇窗")
            except Exception as exc:
                if cancel is not None and cancel.is_set():
                    raise
                notify(f"厂房连续窗列复核跳过：{exc}")
            rejected = separate(openings, canopies, views, directory)
            roofs = [cap for group in canopies.values() for cap in group]
            notify(f"厂房雨棚：双视角测得 {len(roofs)} 处，关联可见门洞 "
                   f"{sum('door_bounds' in c for c in roofs)} 处，门框证据不足排除 {len(rejected)} 处")
            (output / "rejected_doors.json").write_text(json.dumps(rejected, indent=2), encoding="utf8")
        payload = []
        for (bi, ei), rows in openings.items():
            if not rows and not canopies.get((bi, ei)):
                continue
            building = buildings[bi]
            ring = _ccw(np.asarray(building.footprint_xz))
            payload.append({"building": bi, "edge": ei, "ground_y": building.ground_y,
                            "shutter_wall_offset_m": measured.get((bi, ei)),
                            "canopies": canopies.get((bi, ei), []), "start_xz": ring[ei].tolist(),
                            "end_xz": ring[(ei + 1) % len(ring)].tolist(), "openings": rows})
        if payload and not keep_views:
            evidence = output / "views"
            evidence.mkdir(exist_ok=True)
            saved = [row for wall in payload for row in wall["openings"]+wall["canopies"]]
            saved.extend(item["detection"] for item in rejected)
            for name in {view["tile"] for row in saved for view in row["views"]}:
                shutil.copy2(directory / f"{name}.jpg", evidence / f"{name}.jpg")
        (output / "openings.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
        if keep_views:
            raw_candidates = [{"edge": edge, "kind": kind, "bounds": b.tolist(),
                               "score": s, "camera": cameras[cam]["name"], "tile": name,
                               "box": box}
                              for edge, items in candidates.items()
                              for kind, b, s, cam, name, box in items]
            (output / "candidates.json").write_text(json.dumps(raw_candidates, indent=2), encoding="utf-8")
    counts = [p["kind"] for rows in openings.values() for p in rows]
    for key, roofs in canopies.items():
        openings.setdefault(key, []).extend(roofs)
    notify(f"工厂立面门窗：多视角确认 {counts.count('door')} 扇门、{counts.count('window')} 扇窗")
    return openings
