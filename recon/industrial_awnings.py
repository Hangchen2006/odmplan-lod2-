"""Separate projecting industrial awnings from independently observed openings."""
from itertools import combinations

import cv2
import numpy as np


def front_edges(image, visible, height, ppm, station, name, tile):
    """Find a horizontal bright lip below a darker roof surface."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f")
    gray = cv2.GaussianBlur(gray, (5, 3), 0)
    rise = gray - np.roll(gray, round(.2*ppm), axis=0)
    ridge = (rise > 19) & (gray > 76) & visible
    mask = cv2.dilate(ridge.astype("uint8"), np.ones((4, 1), "uint8"))
    for op, width in [(cv2.MORPH_CLOSE, .42), (cv2.MORPH_OPEN, 2.5)]:
        mask = cv2.morphologyEx(mask, op, np.ones((1, round(width*ppm)), "uint8"))
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (3.2*ppm < w < 9*ppm and h < .85*ppm and 1.1 < height-y/ppm < 6):
            continue
        roi = rise[y:y+h, x:x+w]
        pos = y+np.argmax(roi, axis=0)
        top = int(np.median(pos))
        if top < ppm or not visible[top-ppm:top+3, x:x+w].all():
            continue
        if np.percentile(abs(pos-top), 70) > 2.5 or np.median(roi.max(0)) < 28:
            continue
        if np.median(gray[top-ppm:top-4, x:x+w]) > 137:
            continue
        # A bright wall immediately below the line is usually a cladding joint.
        if (top+ppm >= len(gray) or not visible[top:top+ppm, x:x+w].all()
                or np.median(gray[top+8:top+ppm, x:x+w]) > 130):
            continue
        view = dict(image=name, tile=tile, box_px=[int(x), top-3, int(x+w), top+3])
        yield np.array([x/ppm, height-top/ppm, (x+w)/ppm]), station, view


def stereo_canopies(records, row, length):
    """Intersect endpoint rays. Reject unstable depth and ambiguous wall stripes."""
    candidates = []
    sill = row.center - row.height/2
    for (a, c, va), (b, d, vb) in combinations(records, 2):
        if va["image"] == vb["image"] or min(c[2], d[2]) <= 3:
            continue
        m, n = (c[[0, 1, 0]]-a)/c[2], (d[[0, 1, 0]]-b)/d[2]
        if abs(m[1]-n[1]) < .32 or abs(a[1]-b[1]) < .35:
            continue
        depth = (b[1]-a[1])/(m[1]-n[1])
        if not .65 < depth < min(4, .3*min(c[2], d[2])):
            continue
        p, q = a+m*depth, b+n*depth
        l, top, r = (p+q)/2
        err = np.max(abs(p-q))
        if (err > .46 or not 0 < l < r < length or not sill-1.6 < top < sill
                or not 3.2 < r-l < 8 or max(a[1], b[1]) > top-.5):
            continue
        candidates.append((err, dict(kind="canopy", bounds=[l, top-.16, r, top],
                                      depth_m=depth, endpoint_error_m=err,
                                      method="stereo_lip", views=[va, vb])))
    result = []
    for _, canopy in sorted(candidates, key=lambda pair: pair[0]):
        l, _, r, _ = canopy["bounds"]
        if all(r < p["bounds"][0] or l > p["bounds"][2] for p in result):
            result.append(canopy)
    return result


def jambs(gray, box, valid, ppm):
    """Measure a visible aperture under the lip, without estimating the hidden lintel."""
    l, t, r, b = map(round, box)
    w, h = r-l, b-t
    if min(w, h) < 2*ppm or min(l, t) < 3 or r+3 >= gray.shape[1] or b+3 >= len(gray):
        return None
    if not valid[t:b+3, l:r].all():
        return None
    g = gray.astype(float)
    y0, y1 = t+round(.42*h), b-round(.14*h)
    profile = np.median(g[y0:y1], axis=0)
    grad = profile[4:]-profile[:-4]
    left = l+int(np.argmin(grad[l-2:l+int(.4*w)-2]))
    right = r-int(.4*w)+int(np.argmax(grad[r-int(.4*w)-2:r-2]))
    if not .45*w < right-left < .95*w:
        return None
    for x, sign in [(left, -1), (right, 1)]:
        edge = sign*(g[y0:y1, x+2]-g[y0:y1, x-2])
        if np.mean(edge > 22) < .58:
            return None
    # A bright fascia above the dark opening, with a visible approach at grade.
    stripe = np.median(g[:, left+4:right-4], axis=1)
    i, j = t+int(.12*h), t+int(.48*h)
    head = i+int(np.argmax(stripe[i-2:j-2]-stripe[i+2:j+2]))
    if (stripe[head-2]-stripe[head+2] < 27 or b-head < 1.65*ppm
            or np.median(stripe[head+3:head+12]) > 95
            or np.median(stripe[b:b+3])-np.median(stripe[head+3:head+12]) < 22):
        return None
    return [left, head, right, b]


def separate(openings, canopies, views, directory):
    """Keep independent awnings, and require multiple jamb observations for a door."""
    rejected = []
    for key, roofs in canopies.items():
        rows = openings.get(key, [])
        for door in rows.copy():
            if door["kind"] != "door" or door.get("method") == "partial_jambs":
                continue
            x, _, end, y = door["bounds"]
            matches = [roof for roof in roofs if roof["bounds"][0] < (x+end)/2 < roof["bounds"][2]
                       and y > roof["bounds"][1]-.8]
            if not matches:
                continue
            cap = matches[0]
            l, bottom, r, _ = cap["bounds"]
            evidence = {}
            for view in door["views"]:
                tile = view["tile"]
                _, _, start, top, du, dy, valid = views[tile]
                path = directory / (tile+".jpg")
                gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
                aperture = jambs(gray, view["box_px"], valid, 1/dy) if gray is not None else None
                if aperture is None:
                    continue
                a, t, c, b = aperture
                bounds = np.array([start+a*du, top-b*dy, start+c*du, top-t*dy])
                if (bounds[0] < l-.25 or bounds[2] > r+.25 or abs(bounds[1]) > .32
                        or bounds[3] >= bottom or bounds[0] < x or bounds[2] > end):
                    continue
                evidence[view["image"]] = (bounds, dict(view, detector_px=view["box_px"],
                                                         box_px=aperture))
            boxes = [box for box, _ in evidence.values()]
            if len(boxes) < 2 or np.max(np.ptp(boxes, axis=0)) > .32:
                rows.remove(door)
                rejected.append(dict(edge=key, reason="insufficient_jambs", detection=door))
                continue
            bounds = np.median(boxes, axis=0)
            bounds[1] = max(.03, bounds[1])
            door.update(bounds=bounds.tolist(), method="visible_aperture", partial=True,
                        height_source="visible_clearance", canopy_bounds=cap["bounds"],
                        views=[v for _, v in evidence.values()])
            cap["door_bounds"] = door["bounds"]
    return rejected
