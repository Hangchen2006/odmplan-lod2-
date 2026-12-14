"""Conservative refinement of rectangular industrial halls with repeated roof spans."""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from . import lod2_ortho_tex as ortho


@dataclass
class SpanRoof:
    origin: np.ndarray
    axes: np.ndarray
    width: float
    knots: np.ndarray
    levels: np.ndarray
    boxes: list[tuple[float, float, float, float]]
    bands: list[tuple[float, float, list[str]]] = field(default_factory=list)
    side_evidence: list[dict] = field(default_factory=list)

    def xyz(self, x, z, height):
        a, b = np.array([x,z]) @ self.axes + self.origin
        return [a, height, b]


def _support(x, w, width):
    """Require a continuous succession of occupied 2 m strips outside the fit."""
    bins = np.floor(x/2).astype(int)
    across = np.floor(w/2).astype(int)
    reach = 0
    for j in range(1, int(min(width*.5, 100)/2)+1):
        cells = across[bins == -j]
        if len(cells) < 30 or len(np.unique(cells))*2 < width*.13:
            break
        reach = j*2
    return reach


def _edge(origin, axes, width, y, reach, cameras, image_dir, rotation, cancel):
    if reach < 8 or not cameras or image_dir is None:
        return None
    dist = np.arange(reach-6,reach+14,.125)
    along = np.arange(2,width-2,.5)
    xz = origin - dist[:,None,None]*axes[0]+along[None,:,None]*axes[1]
    xyz = np.insert(xz.reshape(-1,2),1,y,axis=1) @ rotation
    votes = {}
    for cam in cameras:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        direction = np.asarray(cam['R']).reshape(3, 3)[2] @ rotation.T
        if direction[1] > -.94:
            continue
        u,v,_,valid = ortho.project_points(xyz,cam)
        valid &= (u>8)&(v>8)&(u<cam['width']-8)&(v<cam['height']-8)
        columns = valid.reshape(len(dist),-1).all(0)
        if columns.sum() < max(28,len(along)*.14):
            continue
        name = cam['name']
        path = ortho.resolve_image_path(image_dir,name)
        img = ortho._imread_rgb(path) if path is not None else None
        if img is None:
            continue
        maps = np.stack([u,v],1).reshape(len(dist),-1,2)[:,columns].astype('f')
        maps *= [img.shape[1]/cam['width'], img.shape[0]/cam['height']]
        rgb = cv2.remap(img,maps,None,cv2.INTER_LINEAR).astype(float)
        # The inside must still resemble the roof. Reject internal seams by
        # requiring a persistent change of colour across the candidate line.
        ref = np.median(rgb[:24],axis=0)
        delta = np.linalg.norm(rgb-ref,axis=2)
        grad = np.linalg.norm(rgb[2:]-rgb[:-2],axis=2)
        scores = []
        for j in range(28,len(dist)-24):
            inside = np.median(delta[j-24:j-6],axis=0)
            outside = np.median(delta[j+6:j+24],axis=0)
            hit = (inside < 45)&(outside > inside+32)&(grad[j-1]>35)
            scores.append((hit.mean(),dist[j]))
        score, offset = max(scores)
        if score >= .25:
            center = -np.asarray(cam['R']).reshape(3, 3).T @ np.asarray(cam['t']).reshape(3)
            votes[name] = (offset,score,center)
    clusters = []
    for d,_,_ in votes.values():
        group = [(name,v) for name,v in votes.items() if abs(v[0]-d)<=.8]
        if not any(np.linalg.norm(a[2]-b[2])>3 for _,a in group for _,b in group):
            continue
        clusters.append((sum(v[1] for _,v in group),float(np.median([v[0] for _,v in group])),
                         [name for name,_ in group]))
    return max(clusters) if clusters else None


def _profile_samples(x, y, lo, hi):
    bins = np.floor(x).astype(int)
    keys,counts = np.unique(bins,return_counts=True)
    keys = keys[counts>=20]
    if len(keys)<max(35,.72*(hi-lo)):
        return None
    pos = keys+.5
    med = np.array([np.median(y[bins==k]) for k in keys])
    return pos, med


def fit_profile(x, y, lo, hi):
    """Regularize 1 m deck medians only when multiple alternating slopes agree."""
    samples = _profile_samples(x, y, lo, hi)
    if samples is None:
        return None
    pos, med = samples
    smooth = gaussian_filter1d(med,1.4)
    peaks = find_peaks(smooth,prominence=.55,distance=9)[0]
    valleys = find_peaks(-smooth,prominence=.55,distance=9)[0]
    # The first and last ridge may have very little support on the outer side.
    if len(peaks) and len(valleys):
        weak = find_peaks(smooth,prominence=.12,distance=9)[0]
        for i in weak:
            if ((i < valleys[0] < peaks[0] and smooth[i]-smooth[valleys[0]]>.8)
                    or (i > valleys[-1] > peaks[-1] and smooth[i]-smooth[valleys[-1]]>.8)):
                peaks = np.sort(np.r_[peaks,i])
    ids = np.sort(np.r_[peaks,valleys])
    if len(peaks)<2 or len(valleys)<1 or np.min(np.diff(pos[ids]))<5:
        return None
    n = len(ids)
    breaks = pos[ids]
    if min(breaks[0]-lo,hi-breaks[-1])<3:
        return None
    start = np.r_[breaks,smooth[0],smooth[ids],smooth[-1]]
    delta = np.r_[np.full(n,2.3),np.full(n+2,1.25)]
    def residual(params):
        return np.interp(pos,np.r_[lo,params[:n],hi],params[n:])-med
    fit = least_squares(residual,start,bounds=(start-delta,start+delta),
                        loss='soft_l1',f_scale=.08)
    knots = np.r_[lo,fit.x[:n],hi]
    levels = fit.x[n:]
    slope = np.diff(levels)/np.diff(knots)
    err = np.median(abs(fit.fun))
    if (not fit.success or err>.18 or err>.45*np.median(abs(med-np.median(med)))
            or np.max(abs(slope))>.3 or np.any(slope[1:]*slope[:-1]>=0)):
        return None
    return knots,levels


def _recover_clipped_profile(x, w, y, width, eaves, lo, hi):
    """Recover valleys truncated by the nominal eaves band, with transverse support."""
    cutoff = eaves-2
    use = ((x>lo+1)&(x<hi-1.8)&(w>3)&(w<width-3)&(y>cutoff-1)&(y<eaves+1))
    if not np.any(use & (y<=cutoff)):
        return None
    u, v, h = x[use], w[use], y[use]
    candidate = fit_profile(u,h,lo,hi)
    if candidate is None:
        return None
    knots, levels = candidate
    valleys = knots[1:-1][(levels[1:-1]<cutoff)&(levels[1:-1]<levels[:-2])
                          &(levels[1:-1]<levels[2:])]
    if not len(valleys):
        return None
    residual = abs(h-np.interp(u,knots,levels))
    original = h>cutoff
    # Use the same metre-wise medians as fit_profile so dense patches and
    # vertical faces cannot dominate the agreement with the original band.
    samples = _profile_samples(u[original],h[original],lo,hi)
    if samples is None:
        return None
    pos, med = samples
    if np.median(abs(med-np.interp(pos,knots,levels)))>.18:
        return None
    for valley in valleys:
        near = (abs(u-valley)<2)&(h<=cutoff)&(residual<.18)
        counts = np.histogram(v[near],bins=4,range=(0,width))[0]
        if np.count_nonzero(counts>=10)<3:
            return None
    return candidate


def refine(buildings, points, cameras, image_dir, rotation, log=None, cancel=None):
    """Return a new building list only for a supported train of parallel spans."""
    if (len(buildings)<3 or buildings[0].kind!='building' or buildings[-1].kind!='building'
            or any(b.kind!='roof_structure' for b in buildings[1:-1])):
        return buildings
    hall = buildings[0]
    ring = np.asarray(hall.footprint_xz)
    if ring.shape!=(4,2) or hall.holes_xz or hall.span_roof is not None:
        return buildings
    edges = np.roll(ring,-1,axis=0)-ring
    lengths = np.linalg.norm(edges,axis=1)
    if min(lengths)<35 or np.linalg.norm(edges[:2]+edges[2:])>.01:
        return buildings
    unit = edges/lengths[:,None]
    if abs(unit[0]@unit[1])>.001:
        return buildings
    # Strips run along the ridges. Their short dimension selects the profile axis.
    sides = [np.ptp((b.footprint_xz-ring[0])@unit[:2].T,axis=0) for b in buildings[1:-1]]
    i = int(np.argmin(sides[0]))
    if any(s[1-i]<2*s[i] for s in sides):
        return buildings
    origin = ring[0]
    axes = unit[[i,1-i]]
    depth,width = lengths[[i,1-i]]
    x,w = ((points[:,[0,2]]-origin)@axes.T).T
    y = points[:,1]
    deck = (abs(y-hall.eaves_y)<2)&(w>3)&(w<width-3)
    neighbor = (buildings[-1].footprint_xz-origin)@axes.T
    lo,hi = 0.,depth
    evidence = []
    for sign,base in ((1,0),(-1,depth)):
        outward = (neighbor[:,0]-base)*(-sign)
        if outward.max()>0 and neighbor[:,1].max()>0 and neighbor[:,1].min()<width:
            continue
        reach = _support((x[deck]-base)*sign,w[deck],width)
        edge = _edge(origin+base*axes[0],axes * np.array([[sign], [1]]),width,
                     float(np.median(y[deck])) if deck.any() else hall.eaves_y,
                     reach,cameras,image_dir,rotation,cancel)
        if edge:
            _,offset,names = edge
            if sign==1:
                lo = -offset
            else:
                hi += offset
            evidence.append((offset,names))
    inside = deck & (x>lo+1)&(x<hi-1.8)&(y<hall.eaves_y+1)
    profile = fit_profile(x[inside],y[inside],lo,hi)
    if profile is None and evidence:
        # A strong image edge may belong to an adjacent roof beyond the deck.
        lo, hi = 0., depth
        evidence.clear()
        inside = deck & (x>lo+1)&(x<hi-1.8)&(y<hall.eaves_y+1)
        profile = fit_profile(x[inside],y[inside],lo,hi)
    if profile is None:
        profile = _recover_clipped_profile(x,w,y,width,hall.eaves_y,lo,hi)
        if profile is None:
            return buildings
        if log:
            log("厂房屋顶：原高度带截断谷底，扩展下界后通过横向分区复核")
    knots,levels = profile
    boxes = []
    updated = list(buildings)
    for index,b in enumerate(buildings[1:-1],1):
        local = (b.footprint_xz-origin)@axes.T
        u,l = local.min(0)
        v,r = local.max(0)
        # Refit the full raised strip when a previous edge cut through it.
        if (lo<0 and u<3) or (hi>depth and v>depth-3):
            margin = max(v-u,5.)
            high = ((x>u-margin)&(x<v+margin)&(w>l-(r-l))&(w<r+(r-l))
                    &(y>hall.eaves_y+1.3)&(y<hall.eaves_y+4))
            if high.sum()>100:
                (a,c),(d,f) = np.percentile(np.c_[x[high],w[high]],[1,99],axis=0)
                if a<v and d>u and c<r and f>l and f-c>2*(d-a):
                    u,l,v,r = a,c,d,f
        if not (lo+.25<u<v<hi-.25 and .25<l<r<width-.25 and b.eaves_y>max(levels)+.15):
            return buildings
        if any(min(v,q[2])>max(u,q[0]) for q in boxes):
            return buildings
        boxes.append((u,l,v,r))
        new_ring = np.where(local < local.mean(0),[u,l],[v,r])@axes+origin
        updated[index] = replace(b,footprint_xz=new_ring,ground_y=float(min(levels)))
    roof = SpanRoof(origin,axes,width,knots,levels,boxes)
    from .industrial_sides import adjust_sides
    try:
        left, right = adjust_sides(roof, x, w, y, hall.ground_y, cameras,
                                   image_dir, rotation, cancel)
    except Exception as exc:
        if cancel is not None and cancel.is_set():
            raise
        if log:
            log(f"厂房横向边界复核异常，保留原宽度：{exc}")
        roof = SpanRoof(origin,axes,width,knots,levels,boxes)
        left = right = 0.
    for index in range(1,len(updated)-1):
        updated[index] = replace(updated[index],span_roof=roof,span_index=index-1)
    local = (ring-origin)@axes.T
    local[:,0] = np.where(local[:,0]<depth/2,lo,hi)
    local[:,1] = np.where(local[:,1]<width/2,left,width-right)
    cap = float(max(levels)+.25)
    updated[0] = replace(hall,footprint_xz=local@axes+origin,eaves_y=cap,roof_y_max=cap,
                         roof_style="multispan",
                         roof_planes=[(np.array([0.,1.,0.]),-cap)],span_roof=roof)
    if log:
        for offset,names in evidence:
            log(f"厂房屋面外缘扩展 {offset:.2f} 米，影像依据 " + ", ".join(names))
        log(f"厂房横向边界向内调整 {left:.3f} / {right:.3f} 米")
        log(f"厂房屋顶拟合 {len(knots)-1} 个坡面，范围 {roof.width:.2f} × {hi-lo:.2f} 米")
    return updated


def emit_span(b, quad):
    """Emit a partitioned deck or a raised strip with its base on that deck."""
    roof = b.span_roof
    x = roof.knots
    w = roof.width
    top = b.eaves_y
    p = roof.xyz
    def y(u):
        return float(np.interp(u,x,roof.levels))

    def panel(u,v,l,r,h0,h1,kind='roof'):
        quad(p(u,l,h0),p(v,l,h1),p(v,r,h1),p(u,r,h0),kind,outward=[0,1,0])

    def side(u,l,v,r,normal):
        nx,nz = normal@roof.axes
        quad(p(u,l,y(u)),p(v,r,y(v)),p(v,r,top),p(u,l,top),'wall',outward=[nx,0,nz])

    if b.span_index>=0:
        u,l,v,r = roof.boxes[b.span_index]
        cuts = [u,*x[(x>u)&(x<v)],v]
        panel(u,v,l,r,top,top)
        for a,d in zip(cuts,cuts[1:]):
            side(a,l,d,l,[0,-1])
            side(a,r,d,r,[0,1])
        side(u,l,u,r,[-1,0])
        side(v,l,v,r,[1,0])
        return
    lip = .2
    left,right = x[0]+lip,x[-1]-lip
    cuts = sorted({left,right,*x[1:-1],*[v for box in roof.boxes for v in box[::2]]})
    for a,d in zip(cuts,cuts[1:]):
        active = next((box for box in roof.boxes if box[0]<=a and d<=box[2]),None)
        intervals = [(lip,w-lip)] if active is None else [(lip,active[1]),(active[3],w-lip)]
        for l,r in intervals:
            stops = sorted({l, r, *(s for band in roof.bands for s in band[:2]
                                   if l+.01 < s < r-.01)})
            for low,high in zip(stops,stops[1:]):
                center = (low+high)/2
                striped = any(start < center < end for start,end,_ in roof.bands)
                panel(a,d,low,high,y(a),y(d),'roof_band' if striped else 'roof')
        side(a,lip,d,lip,[0,1])
        side(a,w-lip,d,w-lip,[0,-1])
    side(left,lip,left,w-lip,[1,0])
    side(right,lip,right,w-lip,[-1,0])
    for u,v in [(x[0],left),(right,x[-1])]:
        panel(u,v,0,w,top,top,'wall')
    for l,r in [(0,lip),(w-lip,w)]:
        panel(left,right,l,r,top,top,'wall')

