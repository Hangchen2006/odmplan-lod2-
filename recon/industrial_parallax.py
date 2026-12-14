"""Perspective compensation for long, obliquely viewed industrial walls."""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


@dataclass
class Plane:
    station: np.ndarray
    intercept: float
    slope: float
    residual: float
    span: tuple

    def rays(self, lip):
        """Endpoints at wall depth zero and derivative per metre of projection."""
        c = self.station
        m = (c[[0, 1, 0]]-lip)/c[2]

        def at(depth):
            x = (lip[::2]+m[::2]*(self.intercept+depth))/(1-m[::2]*self.slope)
            y = lip[1]+m[1]*(self.intercept+self.slope*x.mean()+depth)
            return np.array([x[0], y, x[1]])

        base = at(0)
        return base, at(1)-base

    def project(self, lip, depth):
        l, _, r = lip
        distances = self.intercept + self.slope*np.array([l, (l+r)/2, r])+depth
        ratio = distances/self.station[2]
        return (lip-self.station[[0, 1, 0]]*ratio)/(1-ratio)


def estimate_plane(boxes, station, row, length):
    """A repeated row observed at y=k*x+b gives virtual wall depth D(X)=d+s*X."""
    samples = [((l+r)/2, (b+t)/2) for (l,b,r,t), _, _ in boxes
               if .65*row.height < t-b < 1.3*row.height and .5*row.width < r-l < 1.4*row.width]
    if len(samples) < 7 or station[2] < 5:
        return None
    x, y = np.asarray(samples).T
    if np.ptp(x) < .55*length:
        return None
    k, b = np.polyfit(x, y, 1)
    residual = float(np.percentile(abs(y-k*x-b), 90))
    cx, cy, cz = station
    denom = cy-k*cx-b
    if residual > .13 or denom < 3*row.height or abs(k) > .1:
        return None
    d, s = cz*(row.center-b)/denom, -cz*k/denom
    if max(abs(d), abs(d+s*length)) > min(.16*cz, 2*row.width):
        return None
    return Plane(station, d, s, residual, (float(min(x)), float(max(x))))


def verify_lip(image, valid, projection, height, ppm):
    """Check the predicted bright edge in a held-out view, including below the wall image."""
    l, t, r = projection
    x, y, end = round(l*ppm), round((height-t)*ppm), round(r*ppm)
    lo, hi = max(0, x), min(end, image.shape[1])
    d, gap = round(.36*ppm), round(.4*ppm)
    if (hi-lo < .75*(end-x) or hi-lo < 2*ppm or y < d+gap
            or y+d+gap >= len(image) or not valid[y-d-gap:y+d+gap+1, lo:hi].all()):
        return None
    gray = cv2.cvtColor(image[y-d-gap:y+d+gap+1, lo:hi], cv2.COLOR_RGB2GRAY).astype(float)
    band = gray[gap:-gap]
    gradient = band-gray[:-2*gap]
    i = int(np.argmax(np.median(gradient, axis=1)))
    visible = (gradient[i] > 16) & (band[i] > 75)
    if visible.mean() < .62 or np.median(gradient[i]) < 25:
        return None
    if np.median(gray[i+2*gap]) > 145:
        return None
    return dict(box_px=[lo, y+i-d-3, hi, y+i-d+3], residual_px=i-d,
                support=float(visible.mean()))


def recover_lips(records, planes, checks, row, length, height, ppm, existing):
    """Use two complete bright edges and a third independent projection."""
    result = []
    sill = row.center-row.height/2
    for (first, _, a), (second, _, b) in combinations(records, 2):
        if a["image"] == b["image"] or not {a["image"], b["image"]} <= planes.keys():
            continue
        pa, pb = planes[a["image"]], planes[b["image"]]
        p, m = pa.rays(first)
        q, n = pb.rays(second)
        if abs(m[1]-n[1]) < .32 or np.linalg.norm(pa.station-pb.station) < 2:
            continue
        depth = (q[1]-p[1])/(m[1]-n[1])
        if not .65 < depth < min(4, .3*min(pa.station[2], pb.station[2])):
            continue
        p, q = p+m*depth, q+n*depth
        l, top, r = max(p[0], q[0]), p[1], min(p[2], q[2])
        # Only retain the shared portion of a blurred lip. Check both the centre
        # and the proportion of shared width before seeking a third observation.
        err = float(max(abs(p-q)))
        if (not 0 < l < r < length or not sill-1.6 < top < sill or not 3.2 < r-l < 8
                or (r-l) < .85*(max(p[2], q[2])-min(p[0], q[0]))
                or abs(sum(p[::2]-q[::2])) > 1 or err > .8
                or max(first[1], second[1]) > top-.5):
            continue
        if any(l < cap["bounds"][2] and r > cap["bounds"][0] for cap in existing):
            continue
        for name, (image, valid, tile) in checks.items():
            if name in (a["image"], b["image"]):
                continue
            plane = planes[name]
            if min(np.linalg.norm(plane.station-w.station) for w in (pa, pb)) < 2:
                continue
            if abs(plane.station[2]-min(pa.station[2],pb.station[2])) < 2:
                continue
            projection = plane.project(np.array([l, top, r]), depth)
            proof = verify_lip(image, valid, projection, height, ppm)
            if proof is None:
                continue
            views = [a, b, dict(image=name, tile=tile, **proof)]
            fits = [dict(slope=w.slope, intercept=w.intercept, residual_m=w.residual,
                         observed_span=w.span) for w in (pa, pb, plane)]
            cap = dict(kind="canopy", method="stereo_lip", bounds=[l, top-.16, r, top],
                       depth_m=depth, endpoint_error_m=err, views=views, row_planes=fits)
            result.append((abs(proof["residual_px"])/ppm+err, cap))
    accepted = []
    for _, cap in sorted(result, key=lambda pair: pair[0]):
        l, _, r, _ = cap["bounds"]
        if all(r < c["bounds"][0] or l > c["bounds"][2] for c in accepted):
            accepted.append(cap)
    return accepted


def aperture(image, valid, bounds, height, ppm):
    """Require a lintel transition, both upper jambs and a clear path across grade."""
    l, _, r, top = bounds
    x, end = round(l*ppm), round(r*ppm)
    y, ground = round((height-top)*ppm), round(height*ppm)
    w, h = end-x, ground-y
    pad = round(.45*ppm)
    if (x < 4 or end+4 >= image.shape[1] or y < 4 or ground+pad >= len(image)
            or h < 3*ppm or not valid[y:ground+pad,x:end].all()):
        return None, "outside_view"
    crop = image[y:ground+pad,x:end]
    g = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(float)
    mid = np.median(g[:, w//3:2*w//3], axis=1)
    start, stop = int(.14*h), min(round(.56*h), h-2*ppm)
    head = start+int(np.argmax(mid[start-2:stop-2]-mid[start+2:stop+2]))
    if mid[head-2]-mid[head+2] < 35 or np.median(mid[head+3:head+10]) > 90:
        return None, "unclear_head"
    # Look directly below the fascia. Trees may obscure the lower side jambs.
    stripe = g[head+4:head+4+ppm]
    grad = stripe[:,4:]-stripe[:,:-4]
    side = round(.32*w)
    left = 2+int(np.argmin(np.median(grad[:,:side],axis=0)))
    right = w-2-side+int(np.argmax(np.median(grad[:,-side:],axis=0)))
    if not .45*w < right-left < .94*w:
        return None, "width"
    strengths = []
    for pos, sign in ((left,-1),(right,1)):
        outside = stripe[:,pos+2*sign]
        hit = (outside > 105) & (sign*grad[:,pos-2] > 28)
        strengths.append(float(hit.mean()))
        if hit.mean() < .75:
            return None, "jamb_occluded"
    edge = (right-left)//4
    path = crop[head+5:,left+edge:right-edge].astype(float)
    red, green, blue = path.transpose(2,0,1)
    leaves = ((green > red*1.07) & (green > blue*1.04)).mean(axis=1)
    light = np.median(path @ [.299, .587, .114],axis=1)
    if (np.percentile(leaves,90) > .12 or np.median(light[-pad:]) < 80
            or np.median(light[-pad:])-np.median(light[:10]) < 30
            or np.max(abs(np.diff(light[-2*pad:]))) > 35):
        return None, "approach_obstructed"
    return dict(box_px=[x+left,y+head,x+right,ground], jamb_support=strengths,
                approach_light=float(np.median(light[-pad:]))), "observed"


def check_apertures(roofs, openings, approaches, height, ppm, directory):
    """A canopy supplies only the search area. Never use its width as door width."""
    for cap in roofs:
        l, _, r, _ = cap["bounds"]
        if any(o["kind"] == "door" and l < (o["bounds"][0]+o["bounds"][2])/2 < r
               for o in openings):
            continue
        observations = []
        checks = []
        cap["aperture_checks"] = checks
        for image, valid, camera, name, tile in approaches:
            proof, reason = aperture(image, valid, cap["bounds"], height, ppm)
            if reason == "outside_view":
                continue
            checks.append(dict(image=name, reason=reason))
            if proof is not None:
                a,t,b,_ = proof["box_px"]
                observations.append((np.array([a/ppm,.03,b/ppm,height-t/ppm]),camera,
                                     dict(proof,image=name,tile=tile+"_grade"),image))
        # For partially visible frames require three views spanning two baselines.
        if len(observations) < 3:
            continue
        boxes = np.array([o[0] for o in observations])
        if np.ptp(boxes[:,[0,2]],axis=0).max() > .32 or np.ptp(boxes[:,3]) > .45:
            continue
        if not any(len({o[2]["image"] for o in group}) == 3 and all(
                np.linalg.norm(a[1]-b[1]) > 2 for a,b in combinations(group,2))
                for group in combinations(observations,3)):
            continue
        box = np.median(boxes,axis=0)
        if any(np.all(np.minimum(box[2:], o["bounds"][2:]) >
                      np.maximum(box[:2], o["bounds"][:2])-.05) for o in openings):
            continue
        views = []
        for _, _, proof, image in observations:
            cv2.imencode(".jpg",image[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])[1].tofile(
                directory/(proof["tile"]+".jpg"))
            views.append(proof)
        cap["door_bounds"] = box.tolist()
        openings.append(dict(kind="door", method="partial_jambs", bounds=box.tolist(),
                             partial=True, views=views, height_source="visible_clearance",
                             sill_source="regularized_grade", canopy_bounds=cap["bounds"]))
