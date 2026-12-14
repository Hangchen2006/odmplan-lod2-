"""Locate the two gable ends of a fitted span roof in its local frame."""
import cv2
import numpy as np

from . import lod2_ortho_tex as ortho


def _transition(rgb, offsets):
    """Positive offset is inward. Require a sustained change across the edge."""
    ref = np.median(rgb[:, -19:], axis=1)
    diff = np.linalg.norm(rgb - ref[:, None, :], axis=2)
    gradient = np.linalg.norm(rgb[:, 2:] - rgb[:, :-2], axis=2)
    scores = []
    for j in range(20, len(offsets)-20):
        inside = np.median(diff[:, j+5:j+20], axis=1)
        outside = np.median(diff[:, j-20:j-5], axis=1)
        hit = (inside < 65) & (outside > inside+25) & (gradient[:, j-1] > 40)
        scores.append((float(hit.mean()), float(offsets[j])))
    return max(scores)


def _consensus(votes):
    if len(votes) < 2:
        return None
    groups = []
    for _, distance, _, _ in votes:
        group = [v for v in votes if abs(v[1]-distance) <= .6]
        if len(group)*2 <= len(votes):
            continue
        if not any(a[0] != b[0] and np.linalg.norm(a[3]-b[3]) > 3
                   for a in group for b in group):
            continue
        groups.append(group)
    if not groups:
        return None
    best = max(groups, key=lambda g: sum(v[2] for v in g))
    return float(np.median([v[1] for v in best])), sorted(v[0] for v in best)


def _image_edge(roof, side, cameras, folder, rotation, cancel):
    offsets = np.arange(-70, 71) * .1
    along = np.arange(roof.knots[0]+3, roof.knots[-1]-3, .6)
    across = offsets if side == 0 else roof.width-offsets
    xz = roof.origin + along[:, None, None]*roof.axes[0] + across[None, :, None]*roof.axes[1]
    world = np.insert(xz.reshape(-1, 2), 1, max(roof.levels)+.25, axis=1) @ rotation
    votes = []
    for cam in cameras:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        matrix = np.asarray(cam['R']).reshape(3, 3)
        if (matrix[2] @ rotation.T)[1] > -.94:
            continue
        u, v, _, valid = ortho.project_points(world, cam)
        w, h = cam['width'], cam['height']
        valid &= (u > 8) & (v > 8) & (u < w-8) & (v < h-8)
        rows = valid.reshape(len(along), -1).all(1)
        if rows.sum() < max(24, .1*len(along)):
            continue
        path = ortho.resolve_image_path(folder, cam['name'])
        img = ortho._imread_rgb(path) if path else None
        if img is None:
            continue
        maps = np.stack([u, v], 1).reshape(len(along), -1, 2)[rows].astype('f')
        maps *= [img.shape[1]/w, img.shape[0]/h]
        rgb = cv2.remap(img, maps, None, cv2.INTER_LINEAR).astype(float)
        score, offset = _transition(rgb, offsets)
        if score >= .4:
            center = -matrix.T @ np.asarray(cam['t']).reshape(3)
            votes.append((cam['name'], offset, score, center))
    return _consensus(votes)


def _measure(x, t, y, roof, ground, edge):
    """Distinguish a persistent wall peak from scattered canopy returns."""
    deck = np.interp(x, roof.knots, roof.levels)
    on_roof = abs(y-deck) < .4
    inside = on_roof & (t > edge+.4) & (t < edge+2.4)
    outside = on_roof & (t < edge-.4) & (t > edge-2.4)
    length = np.ptp(roof.knots)
    if (inside.sum() < max(60, 2*outside.sum())
            or len(np.unique(x[inside]//2))*2 < .25*length):
        return None
    wall = (y > ground+2.5) & (y < min(roof.levels)-1.)
    hist, bins = np.histogram(t[wall], np.arange(-6., 6.01, .25))
    peak = hist.argmax()
    pos = float(bins[peak]+.125)
    support = wall & (abs(t-pos) < .25)
    if (hist[peak] >= max(60, 3*hist.mean())
            and len(np.unique(x[support]//3))*3 >= .2*length
            and np.ptp(np.percentile(y[support], [5, 95])) >= 2.5):
        if abs(pos-edge) > .85:
            return None
        return pos, "wall_peak"
    # Without a wall peak only trim excess; never extend through vegetation.
    if edge > .5 and inside.sum() >= 3*outside.sum():
        return edge, "deck_boundary"
    return None


def adjust_sides(roof, x, w, y, ground, cameras, folder, rotation, cancel):
    """Adjust the local origin and boxes together. Return inward offsets."""
    offsets = [0., 0.]
    if not cameras or folder is None:
        return offsets
    section = (x > roof.knots[0]+2) & (x < roof.knots[-1]-2)
    for side in (0, 1):
        t = w if side == 0 else roof.width-w
        mask = section & (abs(t) < 8)
        if mask.sum() < 100:
            continue
        result = _image_edge(roof, side, cameras, folder, rotation, cancel)
        if not result:
            continue
        edge, names = result
        measure = _measure(x[mask], t[mask], y[mask], roof, ground, edge)
        record = dict(side=side, image_offset_m=edge, views=names, applied_m=0.)
        roof.side_evidence.append(record)
        if measure is None:
            record["reason"] = "insufficient_or_conflicting_cloud"
            continue
        distance, reason = measure
        clearance = min(l if not side else roof.width-r for _, l, _, r in roof.boxes)
        if distance >= clearance-.25 or abs(distance) > .08*roof.width:
            record["reason"] = "clearance_or_scale"
            continue
        offsets[side] = distance
        record.update(reason=reason, applied_m=distance)
    left, right = offsets
    roof.origin = roof.origin + left*roof.axes[1]
    roof.width -= left+right
    roof.boxes = [(a, l-left, b, r-left) for a, l, b, r in roof.boxes]
    return offsets
