"""Identify repeated contrasting roof strips using independent nadir views."""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from . import lod2_ortho_tex as ortho


def band_candidates(rgb, valid, step=.125):
    # Look for a sustained colour change perpendicular to the gutters.
    # Compare red-blue contrast locally so exposure differences cancel.
    profile = rgb[..., 0].astype(float) - rgb[..., 2]
    support = valid.sum(0)
    signal = np.ma.median(np.ma.array(profile, mask=~valid), axis=0).filled(0)
    baseline = median_filter(signal, size=int(5/step) | 1, mode="nearest")
    delta = signal - baseline
    good = (delta >= 17) & (support >= 16)
    runs = np.flatnonzero(np.diff(np.r_[0, good, 0])).reshape(-1, 2)
    for a, b in runs:
        if not .35 <= (b-a)*step <= 2 or a < 5 or b+5 >= len(delta):
            continue
        if min(support[a-4], support[b+4]) < 14:
            continue
        if np.median(delta[a:b]) < 23:
            continue
        yield a*step, b*step


def consensus(observed):
    groups = []
    for l, r, center, name in sorted(observed, key=lambda item:item[0]+item[1]):
        mid = (l+r)/2
        if not groups or abs(mid-np.median([(a+b)/2 for a,b,*_ in groups[-1]])) > .48:
            groups.append([])
        groups[-1].append((l,r,center,name))
    picks = []
    for group in groups:
        if not any(a[3]!=b[3] and np.linalg.norm(a[2]-b[2])>=3
                   for a in group for b in group):
            continue
        left,right = np.median([item[:2] for item in group], axis=0)
        picks.append((float(left),float(right),sorted({item[3] for item in group})))
    if len(picks)<4:
        return []
    mids = np.array([(a+b)/2 for a,b,_ in picks])
    gaps = np.diff(mids)
    typical = np.median(gaps)
    if typical < 2:
        return []
    # Only measured intervals survive. Never fill a missing member of the series.
    good = abs(gaps-typical) <= .22*typical
    return [item for item, keep in zip(picks,np.r_[good,False]|np.r_[False,good]) if keep]


def detect(roof, cameras, image_dir, rotation, cancel=None):
    if image_dir is None or len(cameras)<2:
        return []
    step = .125
    u,w = np.meshgrid(np.arange(roof.knots[0]+2,roof.knots[-1]-2,1.),
                      np.arange(step/2,roof.width,step),indexing='ij')
    valid = (w>1)&(w<roof.width-1)
    for l,a,r,b in roof.boxes:
        valid &= ~((u>l-2)&(u<r+2)&(w>a-2)&(w<b+2))
    coords = np.c_[u.ravel(),w.ravel()]@roof.axes+roof.origin
    h = np.interp(u.ravel(),roof.knots,roof.levels)
    xyz = np.insert(coords,1,h,axis=1)@rotation
    observed = []
    for cam in cameras:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        R = np.array(cam['R']).reshape(3,3)
        if (R[2]@rotation.T)[1] > -.94:
            continue
        px,py,_,mask = ortho.project_points(xyz,cam)
        mask &= (px>10)&(px<cam['width']-10)&(py>10)&(py<cam['height']-10)
        usable = valid & mask.reshape(u.shape)
        if usable.sum()<1200:
            continue
        path = ortho.resolve_image_path(image_dir,cam['name'])
        rgb = ortho._imread_rgb(path) if path else None
        if rgb is None:
            continue
        sample = cv2.remap(rgb,px.reshape(u.shape).astype('f'),py.reshape(u.shape).astype('f'),
                           cv2.INTER_LINEAR)
        center = -R.T@np.asarray(cam['t']).reshape(3)
        for l,r in band_candidates(sample,usable,step):
            observed.append((l,r,center,cam['name']))
    return consensus(observed)
