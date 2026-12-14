"""Multi-view, floor-constrained observations on repeated industrial facades."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Row:
    center: float
    width: float
    height: float
    anchors: np.ndarray


def dominant_row(existing):
    """Infer a reference storey only from a long series of complete panes."""
    boxes = np.array([o["bounds"] for o in existing if o["kind"] == "window"])
    if len(boxes) < 4:
        return None
    size = boxes[:, 2:] - boxes[:, :2]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    valid = (size[:, 1] > 1.8) & (size[:, 0] < size[:, 1])
    best = []
    for i in np.flatnonzero(valid):
        mask = (valid & (abs(centers[:, 1]-centers[i, 1]) < .24*size[i, 1])
                & (abs(size/size[i]-1) < .22).all(axis=1))
        if mask.sum() > len(best):
            best = np.flatnonzero(mask)
    if len(best) < 4:
        return None
    w, h = np.median(size[best], axis=0)
    if np.ptp(centers[best, 0]) < 5*w:
        return None
    return Row(float(np.median(centers[best, 1])), float(w), float(h), centers[best, 0])


def project_center(bounds, station, row):
    """Intersect the camera ray through the frame centre with the storey mid-height."""
    l, b, r, t = bounds
    x, y = (l+r)/2, (b+t)/2
    cx, cy, depth = station
    if (depth <= 2 or cy-y < 2*row.height or abs(row.center-y) > .8*row.height
            or not .58 < (r-l)/row.width < 1.32 or not .77 < (t-b)/row.height < 1.23):
        return None
    fraction = (row.center-y)/(cy-y)
    if abs(depth*fraction) > row.width*1.4:
        return None
    return float(x + (cx-x)*fraction)


def lower_jambs(image, visible, box, ppm):
    """Look for a separate dark pane below a lintel with light jambs on both sides."""
    l, top, r, b = box
    width, height = r-l, b-top
    pad = max(round(.2*ppm), round(.2*width))
    if l-pad < 0 or r+pad >= image.shape[1]:
        return None
    end = min(image.shape[0], b+round(1.55*height))
    if end-b < height*.5:
        return None
    rgb = image[b:end, l-pad:r+pad].astype(float)
    gray = rgb @ [.299, .587, .114]
    center = gray[:, pad+3:-pad-3]
    inner = np.median(center, axis=1)
    left = np.median(gray[:, :pad], axis=1)
    right = np.median(gray[:, -pad:], axis=1)
    contrast = np.minimum(left, right) - inner
    red, green, blue = rgb[:, pad+3:-pad-3].transpose(2, 0, 1)
    leaves = ((green > red*1.09) & (green > blue*1.06)).mean(axis=1)
    hit = ((contrast > 35) & (inner < 120) & (leaves < .16)
           & visible[b:end, l-pad:r+pad].all(axis=1))
    ids = np.flatnonzero(hit)
    if not len(ids):
        return None
    runs = np.split(ids, np.flatnonzero(np.diff(ids) > 4)+1)
    for run in runs:
        start = int(run[0])
        if not .09*height <= start <= .55*height or len(run) < .28*height:
            continue
        if np.median(inner[max(0,start-6):start]) < np.median(inner[run])+20:
            continue
        return [l, b+start, r, b+int(run[-1])+1], float(np.median(contrast[run]))
    return None


def _overlap(bounds, other):
    return bool(np.all(np.minimum(bounds[2:], other[2:]) >
                       np.maximum(bounds[:2], other[:2])-.05))


def _lower_top(row, existing):
    tops = {}
    for item in existing:
        if item["kind"] != "window":
            continue
        l, b, r, t = item["bounds"]
        x = (l+r)/2
        i = int(np.argmin(abs(row.anchors-x)))
        if (abs(row.anchors[i]-x) < .35*row.width and .5*row.width < r-l < 1.3*row.width
                and .58*row.height < row.center-t < 1.05*row.height):
            tops[i] = t
    if len(tops) >= 3:
        median = float(np.median(list(tops.values())))
        if sum(abs(t-median) < .12*row.height for t in tops.values()) >= 3:
            return median


def recover_row(row, records, existing, length, ppm):
    """Accept each opening independently. Never extrapolate a missing column."""
    by_view = defaultdict(list)
    for bounds, station, view in records:
        x = project_center(bounds, station, row)
        if x is not None and row.width/2 < x < length-row.width/2:
            by_view[view["image"]].append((x, station, view))
    eligible = []
    for group in by_view.values():
        hits = {int(np.argmin(abs(row.anchors-x))) for x, _, _ in group
                if min(abs(row.anchors-x)) < .33*row.width}
        if len(hits) >= 3:
            # A second threshold from the same image is never another vote.
            kept = []
            for item in sorted(group, key=lambda v: ("lower" in v[2], v[2]["contrast"]),
                               reverse=True):
                if all(abs(item[0]-other[0]) > .4*row.width for other in kept):
                    kept.append(item)
            eligible.extend(kept)
    lower_top = _lower_top(row, existing)
    result = []
    used = []
    for x, station, view in sorted(eligible, key=lambda v: -v[2]["contrast"]):
        if any(abs(x-old) < row.width for old in used):
            continue
        matches = {view["image"]: (x, station, view)}
        for xx, other, source in eligible:
            if (abs(x-xx) < .24*row.width and source["image"] not in matches
                    and np.linalg.norm(other-station) > 2):
                matches[source["image"]] = (xx, other, source)
        if len(matches) < 2:
            continue
        mid = float(np.median([item[0] for item in matches.values()]))
        used.append(mid)
        for lower in (False, True):
            samples = [item for item in matches.values() if not lower or "lower" in item[2]]
            if not any(np.linalg.norm(a[1]-b[1]) > 2 for a in samples for b in samples):
                continue
            top = row.center + .5*row.height
            if lower:
                gaps = [(s["lower"][0][1]-s["box_px"][3])/ppm for _, _, s in samples]
                if np.ptp(gaps) > .3*row.height:
                    continue
                top = float(row.center-.5*row.height-np.median(gaps))
                if lower_top is not None and abs(top-lower_top) < .2*row.height:
                    top = lower_top
            box = [mid-row.width/2, top-row.height, mid+row.width/2, top]
            if box[1] <= .3 or any(_overlap(box, o["bounds"]) for o in existing+result):
                continue
            sources = []
            for xx, _, s in samples:
                source = {k:v for k,v in s.items() if k != "lower"}
                source["projected_x"] = xx
                if lower:
                    source["box_px"], source["contrast"] = s["lower"]
                    source.pop("pane_rgb", None)
                sources.append(source)
            result.append(dict(kind="window", bounds=box, views=sources,
                               method="paired_jambs" if lower else "storey_ray",
                               size_source="row_median", partial=lower))
    return result
