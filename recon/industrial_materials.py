"""Flat industrial finishes measured from calibrated photographs. No geometry edits."""
from collections import defaultdict

import cv2
import numpy as np

from .industrial_facades import _camera_center


def dominant(samples):
    """Find one supported colour mode, excluding foreground leaves and clipping."""
    pixels = np.asarray(samples, float).reshape(-1, 3)
    if len(pixels) < 16:
        return None
    r, g, b = pixels.T
    y = pixels @ [.299, .587, .114]
    leaves = (g > 1.07*r) & (g > 1.06*b) & (g-r > 5) & (y < 145)
    clean = pixels[(y > 14) & (y < 246) & (pixels.max(1) < 254) & ~leaves]
    if len(clean) < max(14, .55*len(pixels)):
        return None
    centers = clean[::max(1, len(clean)//40)]
    near = abs(centers[:, None]-clean).max(2) <= 29
    group = clean[near[near.sum(1).argmax()]]
    if len(group) < .45*len(clean):
        return None
    return np.median(group, axis=0)


def consensus(votes, centers, *, shaded_wall=False):
    """One vote per camera, with a minimum baseline and a strict majority."""
    distinct = []
    for name in sorted(votes, key=lambda n: (-len(votes[n]), n)):
        if name not in centers or not votes[name]:
            continue
        if any(np.linalg.norm(centers[name]-centers[n]) < 2 for n, _ in distinct):
            continue
        distinct.append((name, np.median(votes[name], axis=0)))
    if len(distinct) < 2:
        return None
    colors = np.array([v for _, v in distinct])
    distance = abs(colors[:, None]-colors).max(2)
    # Choose an observed medoid, not a midpoint between two unrelated finishes.
    i = np.minimum(distance, 36).sum(1).argmin()
    ids = np.flatnonzero(distance[i] <= 32)
    if shaded_wall and 2*len(ids) <= len(colors) and len(colors) >= 6:
        # Sunlit and shaded sides can form separate brightness modes. Allow
        # the split only if colour offsets agree and neither mode is isolated.
        chroma = colors-colors.mean(1, keepdims=True)
        if (np.ptp(chroma, axis=0).max() <= 13 and np.ptp(colors.mean(1)) <= 65
                and (distance <= 20).sum(1).min() >= 2):
            ids = np.arange(len(colors))
    if 2*len(ids) <= len(colors):
        return None
    rgb = np.rint(np.median(colors[ids], axis=0)).astype(int)
    return dict(rgb=rgb.tolist(), source="photos", views=len(colors),
                sources=[distinct[j][0] for j in ids],
                view_rgb={n: np.rint(v).astype(int).tolist() for n, v in distinct})


def regions(image, kind, box):
    """Inspect only the visible part of an opening in its own rectified image."""
    l, t, r, b = map(round, box)
    h, w = b-t, r-l
    if not (0 <= l < r <= image.shape[1] and 0 <= t < b <= image.shape[0]) or w < 12:
        return
    if kind == "canopy":
        # The observed box encloses the lip. Sample inboard, above the fascia.
        y = (t+b)//2
        inset = max(5, round(.05*w))
        if y >= 3*inset:
            yield kind, image[y-3*inset:y-inset, l+w//4:r-w//4]
    elif kind == "door" and h >= 20:
        # Exclude the bright access road and the sides, often behind trees.
        yield kind, image[t+h//8:t+h//2, l+w//5:r-w//5]
    elif kind == "window" and h >= 16:
        yield "glass", image[t+h//5:b-h//5, l+w//5:r-w//5]
        # Narrow frame highlights are retained only when both sides are bright.
        if l >= 4 and r+4 <= image.shape[1]:
            strips = [image[t+h//5:b-h//5, x-4:x+4] for x in (l, r)]
            sides = [np.percentile(s, 90, axis=1) for s in strips]
            if abs(np.median(sides[0],0)-np.median(sides[1],0)).max() < 25:
                yield "trim", np.vstack(sides)


def facade_votes(openings, directory):
    tiles = defaultdict(list)
    for (owner, _), rows in openings.items():
        for item in rows:
            for view in item.get("views", []):
                tiles[view["tile"]].append((owner, item["kind"], view))
    votes = defaultdict(lambda: defaultdict(list))
    for tile, observations in tiles.items():
        path = directory/(tile+".jpg")
        if not path.is_file():
            continue
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        for owner, kind, view in observations:
            for label, region in regions(image[:,:,::-1], kind, view["box_px"]):
                vote = dominant(region)
                if vote is None:
                    continue
                if label == "trim" and vote.mean() < 155:
                    continue
                key = label if owner == 0 or label == "trim" else f"{label}_b{owner}"
                votes[key][view["image"]].append(vote)
    return votes


class Finishes:
    def __init__(self, cameras):
        self.centers = {cam["name"]: _camera_center(cam) for cam in cameras}
        self.votes = defaultdict(lambda: defaultdict(list))

    def observe(self, key, camera, samples):
        kind, owner = key
        vote = dominant(samples)
        if vote is not None:
            tag = kind if owner <= 0 else f"{kind}_b{owner}"
            self.votes[tag][camera["name"]].append(vote)

    def apply(self, palette, report, openings, directory):
        evidence = facade_votes(openings, directory)
        updates = {}
        for tag, values in {**self.votes, **evidence}.items():
            if tag not in palette:
                continue
            result = consensus(values, self.centers, shaded_wall=tag.startswith("wall"))
            if not result:
                continue
            if tag.startswith("glass"):
                wall = palette.get(tag.replace("glass", "wall"), palette["wall"])
                if abs(np.asarray(result["rgb"])-wall).max() < 28:
                    continue
            result["method"] = "rectified_component" if tag in evidence else "native_surface"
            # Retain a supported surface finish when raw and downsampled
            # estimates agree within the rounding and resampling deadband.
            prior = report.get(tag, {})
            if (tag not in evidence and prior.get("source") == "photos"
                    and abs(np.asarray(result["rgb"])-prior["rgb"]).max() <= 3):
                result["native_rgb"] = result["rgb"]
                result["rgb"] = prior["rgb"]
                result["native_sources"] = result["sources"]
                result["sources"] = prior["sources"]
                result["method"] = "native_verified"
            updates[tag] = result
        for tag, result in updates.items():
            palette[tag] = np.asarray(result["rgb"], np.uint8)
            report[tag] = result
            if tag.startswith("wall") and tag.replace("wall", "reveal") in palette:
                palette[tag.replace("wall", "reveal")] = palette[tag]
        return len(updates)
