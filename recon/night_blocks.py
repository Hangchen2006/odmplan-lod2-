"""Separate sparse night roof surveys across observed open ground."""
import cv2
import numpy as np


def _alignment(points):
    y = points[:,1]
    low, high = np.percentile(y,[3,20])
    edges = np.arange(low-.5,high+.51,.25)
    hist,_ = np.histogram(y,edges)
    ground = edges[hist.argmax()]+.125
    elevated = points[y>ground+4][:,[0,2]]
    if len(elevated)<2000:
        return None
    xy = elevated[::max(1,len(elevated)//50000)]
    best = None
    for angle in np.deg2rad(np.arange(-45,45,.5)):
        c,s = np.cos(angle),np.sin(angle)
        axes = np.array([[c,-s],[s,c]])
        uv = np.rint((xy@axes)*2).astype(int)
        score = sum(np.sum(np.bincount(t-t.min())**2) for t in uv.T)
        if best is None or score>best[0]:
            best = score,axes
    return ground,best[1]


def _bounds(profile):
    strong = np.flatnonzero(profile>.35*np.percentile(profile[profile>0],75))
    return strong[0],strong[-1]+1


def separate(points, log=None, *, min_area=15, min_height=1.5):
    """Return supported blocks only for a broad, two-direction ground break."""
    from .large_roof import _block, _ring
    pts = np.asarray(points,float)
    if (len(pts)<5000 or not np.isfinite(pts).all()
            or np.max(np.ptp(pts,axis=0))>1500):
        return []
    alignment = _alignment(pts)
    if alignment is None:
        return []
    ground,axes = alignment
    uv = pts[:,[0,2]]@axes
    y = pts[:,1]-ground
    origin = np.floor(uv.min(0))
    ij = np.floor(uv-origin).astype(int)
    nx,nz = ij.max(0)+1
    k = ij[:,1]*nx+ij[:,0]
    def raster(mask):
        return np.bincount(k[mask],minlength=nx*nz).reshape(nz,nx)
    road = (raster(abs(y)<1)>5)&(raster(y>3)<4)
    if road.sum()<100:
        return []
    # Choose the main corridor from observed ground, never from missing cells.
    def corridor_score(profile):
        return np.convolve(profile, np.ones(5), mode="same").max()
    if corridor_score(road.sum(0))>corridor_score(road.sum(1)):
        road = road.T
        uv,origin,axes = uv[:,::-1],origin[::-1],axes[:,::-1]
        nx,nz = nz,nx
        k = ij[:,0]*nx+ij[:,1]
    row = road.sum(1).argmax()
    if row<10 or row+10>=nz or road[row].sum()<25 or road[row-2:row+3].sum()<80:
        return []
    sectors = []
    u,v = (uv-origin).T
    for side,strip in [(v<row,road[:row-4]),(v>=row,road[row+4:])]:
        column = strip.sum(0).argmax()
        if (strip[:,column].sum()>=8 and column>=10 and column+10<nx
                and strip[:,column-2:column+3].sum()>=20
                and np.ptp(np.flatnonzero(strip[:,column]))>=12):
            sectors.extend([side&(u<column),side&(u>=column)])
        else:
            sectors.append(side)
    if len(sectors)<3:
        return []
    blocks = []
    for sector in sectors:
        heights = y[sector&(y>5)]
        if len(heights)<1000:
            continue
        hist,edges = np.histogram(heights,np.arange(5,heights.max()+.51,.25))
        level = edges[hist.argmax()]+.125
        counts = raster(sector&(abs(y-level)<1.5))
        support = (counts>=4).astype('uint8')
        filled = cv2.morphologyEx(support,cv2.MORPH_CLOSE,np.ones((8,8),'uint8'))
        filled[road] = 0
        opened = cv2.morphologyEx(filled,cv2.MORPH_OPEN,np.ones((6,6),'uint8'))
        n,labels,stats,_ = cv2.connectedComponentsWithStats(opened)
        if n<2:
            continue
        masses = np.bincount(labels.ravel(),weights=counts.ravel(),minlength=n)
        for label in range(1,n):
            if stats[label,cv2.CC_STAT_AREA]<120 or masses[label]<max(1000,.15*masses[1:].max()):
                continue
            cells = (labels==label)&(support>0)
            if cells.sum()<90:
                continue
            selected = cells.ravel()[k]&(y>4)&sector
            deviation = abs(y[selected]-level)
            if np.median(deviation)>1 or np.mean(deviation<1.5)<2/3:
                continue
            i,j = _bounds(cells.sum(0))
            a,b = _bounds(cells.sum(1))
            # Do not let a few returns on the other side of the road expand
            # a rectangle over a continuous strip of measured ground.
            for axis in (0,1):
                occupied = road[a:b,i:j].mean(axis=axis)
                if not occupied.size:
                    break
                clear = np.r_[False, occupied <= .25, False]
                runs = np.flatnonzero(np.diff(clear)).reshape(-1, 2)
                if not len(runs):
                    i = j
                    break
                start, end = runs[np.argmax(runs[:, 1] - runs[:, 0])]
                if axis == 0:
                    i, j = i + start, i + end
                else:
                    a, b = a + start, a + end
            if min(j-i,b-a)<8 or max(j-i,b-a)<16:
                continue
            if road[a:b,i:j].mean()>.05 or cells[a:b,i:j].mean()<.25:
                continue
            # No extrapolation across the corridor or outside measured extents.
            outline = _ring([(i,j),(a,b)],axes,origin@axes.T)
            if np.linalg.det(axes)<0:
                outline = outline[::-1].copy()
            h = np.median(y[selected&(abs(y-level)<1.5)])
            if h >= min_height and (j-i)*(b-a) >= min_area:
                blocks.append(_block(outline,ground,ground+h))
    if len(blocks)<2:
        return []
    from shapely.geometry import Polygon
    polygons = [Polygon(b.footprint_xz) for b in blocks]
    if any(p.distance(q)<1 for i,p in enumerate(polygons) for q in polygons[:i]):
        return []
    if log:
        log(f"夜景分栋：按实测地面通道与屋面高度分离 {len(blocks)} 栋，地面 {ground:.2f} m")
    return sorted(blocks,key=lambda b:-Polygon(b.footprint_xz).area)
