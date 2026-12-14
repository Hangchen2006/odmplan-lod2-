"""Estimate flat LOD2 materials from independent calibrated views, without UVs."""
from collections import defaultdict

import numpy as np

from . import lod2_ortho_tex as ortho

_SURFACES = {"wall", "roof", "roof_band", "shed_roof", "canopy", "door", "glass",
             "pavement", "grass", "ground"}
_GROUND = {"grass", "ground", "pavement"}
_BUDGET = 800


def _samples(vertices, faces, types, owners):
    normals, areas, _ = ortho.face_geometry(vertices, faces)
    groups = defaultdict(list)
    for i, (typ, owner) in enumerate(zip(types, owners)):
        if typ in _SURFACES and areas[i] > 1e-8:
            groups[(str(typ), int(owner))].append(i)
    rng = np.random.default_rng(42)
    points, directions, indices, triangles = [], [], [], []
    for key, ids in groups.items():
        # Uniform area sampling, slightly inset from triangle edges.
        weights = areas[ids]
        tri = rng.choice(ids, _BUDGET, p=weights / weights.sum())
        triangles.append(tri)
        bary = .05 + .85 * rng.dirichlet([1., 1., 1.], len(tri))
        points.append(np.einsum("ij,ijk->ik", bary, vertices[faces[tri]]))
        n = normals[tri].copy()
        if key[0] in _GROUND | {"roof", "roof_band", "shed_roof", "canopy"}:
            n[n[:, 2] < 0] *= -1
        directions.append(n)
        indices.append(key)
    return np.vstack(points), np.vstack(directions), indices, np.concatenate(triangles)


def _view_color(rgb, kind):
    """Reject clipped pixels, vegetation on hard surfaces and isolated color casts."""
    rgb = np.asarray(rgb, float)
    r, g, b = rgb.T
    light = rgb @ [.299, .587, .114]
    green = (g > r * 1.06) & (g > b * 1.07) & (g - r > 5)
    keep = (light > 18) & (light < 244) & (rgb.max(axis=1) < 254)
    if kind == "grass":
        keep &= green
    elif kind in {"ground", "pavement"}:
        keep &= ~green & (np.ptp(rgb, axis=1) < 42)
    else:
        # Dark yellow-green foliage is common in front of facades.
        keep &= ~(green & (r > b) & (light < 135))
    # Find the dominant colour neighbourhood. A brighter quantile within
    # that neighbourhood reduces shadow bias without taking highlights.
    values = rgb[keep]
    if len(values) < max(14, len(rgb) * .16):
        return None
    candidates = values[::max(1, len(values) // 48)]
    distances = np.max(np.abs(candidates[:, None] - values), axis=2)
    mask = distances < 32
    votes = mask.sum(axis=1)
    cluster = values[mask[votes.argmax()]]
    if len(cluster) < len(values) * .38:
        return None
    return np.percentile(cluster, 50 if kind in {"glass", "door"} else 62, axis=0)


def _consensus(views):
    independent = []
    for view in views:
        if all(np.linalg.norm(view[1] - other[1]) >= .25 for other in independent):
            independent.append(view)
    views = independent
    if len(views) < 2:
        return None, []
    colors = np.array([v[2] for v in views])
    close = np.abs(colors[:, None] - colors).max(axis=2) <= 35
    support = close.sum(axis=1)
    ids = np.flatnonzero(close[support.argmax()])
    if len(ids) <= len(views) / 2:
        return None, []
    return np.rint(np.median(colors[ids], axis=0)).astype(np.uint8), [views[i][0] for i in ids]


def _rank_views(points, directions, cameras, image_dir, cancel):
    ranked = defaultdict(list)
    seen = set()
    for cam in cameras:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        try:
            path = ortho.resolve_image_path(image_dir, cam.get("name", ""))
            if path is None or path in seen:
                continue
            center = -np.asarray(cam["R"], float).reshape(3, 3).T @ np.asarray(cam["t"], float).reshape(3)
            delta = center - points
            cosine = (directions * delta).sum(axis=1) / np.maximum(np.linalg.norm(delta, axis=1), 1e-6)
            u, v, z, ok = ortho.project_points(points, cam)
            fx, _, _, _, w, h = ortho._intrinsics(cam)
            valid = ok & (cosine > .32) & (u >= 8) & (u < w-8) & (v >= 8) & (v < h-8)
            score = np.where(valid, cosine * fx / np.maximum(z, .01), 0)
            seen.add(path)
            for i, row in enumerate(score.reshape(-1, _BUDGET)):
                if np.count_nonzero(row) >= 24:
                    ranked[i].append((float(row.sum()), path, cam, center))
        except (ValueError, TypeError, KeyError, OSError, AttributeError):
            continue
    selected = {}
    for i, rows in ranked.items():
        for _, path, cam, center in sorted(rows, key=lambda row: -row[0])[:8]:
            selected.setdefault(path, (cam, center, []))[2].append(i)
    return selected


def _cloud_visibility(cloud, cam, u, v, z, visible):
    """Exclude foreground objects absent from the extruded shell."""
    import cv2
    w, h = cam["width"], cam["height"]
    scale = min(1., 480 / max(w, h))
    depth = np.full((int(h * scale) + 1, int(w * scale) + 1), np.inf, np.float32)
    x, y, d, ok = ortho.project_points(cloud, cam)
    ok &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    np.minimum.at(depth, ((y[ok]*scale).astype(int), (x[ok]*scale).astype(int)), d[ok])
    depth = cv2.erode(depth, np.ones((3, 3), np.uint8))
    nearest = depth[(v[visible]*scale).astype(int), (u[visible]*scale).astype(int)]
    visible[visible] = z[visible] <= nearest + np.maximum(.65, .025 * z[visible])


def _paving_zones(faces, areas, pavement_views):
    """Keep broad, connected dark/light paving only when both have support."""
    zones = {}
    for i, views in pavement_views.items():
        rgb, sources = _consensus(views)
        if sources:
            zones[i] = (rgb, sources)
    if not zones:
        return {}
    groups = {}
    for name, low, high in (("pavement_dark", 48, 116), ("pavement_light", 155, 225)):
        ids = [i for i, (rgb, _) in zones.items() if low <= rgb.mean() <= high]
        # A single large triangle may straddle two surfaces or a shadow edge.
        ids = [i for i in ids if any(i != j and len(set(faces[i]) & set(faces[j])) >= 2
                                     for j in ids)]
        if not ids or areas[ids].sum() < 25:
            return {}
        rgb = np.rint(np.median([zones[i][0] for i in ids], axis=0)).astype(np.uint8)
        sources = sorted({s for i in ids for s in zones[i][1]})
        groups[name] = ids, rgb, sources
    return groups


def estimate(vertices, faces, types, owners, cameras, image_dir, palette, cancel=None,
             cloud=None, industrial=None):
    """Input in ENU. Return material labels separate from semantic face types."""
    from PIL import Image

    points, normals, keys, triangles = _samples(vertices, faces, types, owners)
    views = defaultdict(list)
    paving = defaultdict(list)
    selected = _rank_views(points, normals, cameras, image_dir, cancel)
    # Only building envelopes occlude. Small trim and schematic glazing must
    # not cast fake shadows on the samples.
    shell = faces[np.isin(types, ["wall", "roof", "roof_band", "shed_roof", "canopy", "parapet", "door", "glass"])]
    for path, (cam, center, groups) in selected.items():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        try:
            with Image.open(path) as im:
                im.draft("RGB", (900, 650))
                image = np.asarray(im.convert("RGB"))
        except (ValueError, OSError):
            continue
        w, h = cam["width"], cam["height"]
        depth, scale = ortho._render_depth(cam, vertices, shell, max_side=720, perspective=True)
        projection = ortho.project_points(points, cam)
        u, v, z, _ = projection
        _, vis = ortho._visible_projection(projection, cam, depth, scale)
        delta = center - points
        vis &= (normals * delta).sum(axis=1) > .32 * np.linalg.norm(delta, axis=1)
        if cloud is not None and len(cloud):
            _cloud_visibility(cloud, cam, u, v, z, vis)
        native = None
        for i in groups:
            start = i * _BUDGET
            ids = np.flatnonzero(vis[start:start+_BUDGET]) + start
            if len(ids) < 24:
                continue
            if industrial is not None and keys[i][0] in {"wall", "roof", "roof_band"}:
                if native is None:
                    native = ortho._imread_rgb(path)
                if native is not None:
                    ix = (u[ids]*native.shape[1]/w).astype(int)
                    iy = (v[ids]*native.shape[0]/h).astype(int)
                    unique = np.unique(iy*native.shape[1]+ix)
                    industrial.observe(keys[i], cam, native.reshape(-1, 3)[unique])
            x = (u[ids] * image.shape[1] / w).astype(int)
            y = (v[ids] * image.shape[0] / h).astype(int)
            pixels, first = np.unique(y * image.shape[1] + x, return_index=True)
            samples = image.reshape(-1, 3)[pixels]
            if keys[i][0] == "pavement":
                local = triangles[ids[first]]
                for j in np.unique(local):
                    part = samples[local == j]
                    if len(part) >= 18:
                        color = _view_color(part, "pavement")
                        if color is not None:
                            paving[j].append((path.name, center, color))
            rgb = _view_color(samples, keys[i][0])
            if rgb is not None:
                views[keys[i]].append((path.name, center, rgb))

    labels = np.asarray(types, object).copy()
    colors = dict(palette)
    report = {}
    for kind, owner in sorted(keys, key=lambda item: item[0] == "glass"):
        key = kind, owner
        rgb, sources = _consensus(views[key])
        name = kind if owner <= 0 else f"{kind}_b{owner}"
        if kind == "glass" and sources:
            # Schematic window positions can project to the wall next to a pane.
            wall = colors.get(name.replace("glass", "wall"), palette["wall"])
            if np.max(np.abs(rgb.astype(float) - wall)) < 28:
                rgb, sources = None, []
        report[name] = dict(rgb=(rgb if rgb is not None else palette[kind]).tolist(),
                            views=len(views[key]), sources=sources,
                            source="photos" if sources else "standard")
        if rgb is None:
            rgb = palette[kind]
        labels[(types == kind) & (owners == owner)] = name
        colors[name] = rgb
        if kind == "wall":
            reveal = (types == "reveal") & (owners == owner)
            if reveal.any():
                tag = name.replace("wall", "reveal")
                labels[reveal] = tag
                colors[tag] = rgb
    if paving:
        _, areas, _ = ortho.face_geometry(vertices, faces)
        for name, (ids, rgb, sources) in _paving_zones(faces, areas, paving).items():
            labels[ids] = name
            colors[name] = rgb
            report[name] = dict(rgb=rgb.tolist(), views=len(sources), sources=sources,
                                source="photos")
    return labels, colors, report
