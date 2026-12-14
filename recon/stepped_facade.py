"""Measured wall profiles for stepped, level buildings adjoining a lower gable."""
import cv2
import numpy as np


def _peak(values, step=.05):
    if len(values) < 50:
        return None
    bins, counts = np.unique(np.rint(values / step), return_counts=True)
    center = bins[counts.argmax()] * step
    return float(np.median(values[np.abs(values - center) < .13]))


def _profile(x, z, left, right, mid, side):
    # Give each strip one vote regardless of the number of camera observations.
    edges = np.linspace(left, right, round((right-left)/.25)+1)
    outer = (z-mid)*side > 1.
    if not outer.any():
        return []
    depth = (z[outer]-mid)*side
    h = np.histogram2d(x[outer], depth, bins=(edges, np.arange(0, depth.max()+.2, .08)))[0]
    valid = h.max(1) >= 12
    if valid.mean() < .60:
        return []
    d = mid + side*(h.argmax(1)+.5)*.08
    d[~valid] = np.nan
    # Robust piecewise-constant fit. A return must justify the cost of a
    # new segment even after clipping outliers from plants and awnings.
    values = np.unique(d[valid])
    costs = np.minimum(.52, abs(values[:, None]-d))
    sums = np.pad(np.nancumsum(costs, axis=1), ((0, 0), (1, 0)))
    score = np.full(len(d)+1, np.inf)
    score[0] = 0
    previous = np.zeros(len(d)+1, int)
    for end in range(9, len(d)+1):
        options = (sums[:, end, None]-sums[:, :end-8]).min(0)+score[:end-8]+2.7
        previous[end] = options.argmin()
        score[end] = options.min()
    cuts = [len(d)]
    while cuts[-1]:
        cuts.append(previous[cuts[-1]])
    cuts.reverse()
    result = []
    for start, end in zip(cuts, cuts[1:]):
        vals = d[start:end]
        if np.isfinite(vals).sum() < 5:
            return []
        center = values[(sums[:, end]-sums[:, start]).argmin()]
        y = float(np.median(vals[abs(vals-center)<.32]))
        if np.count_nonzero(abs(vals-y)<.38) < .45*np.isfinite(vals).sum():
            return []
        result.extend([(edges[start], y), (edges[end], y)])
    return result


def fit_pair(points, footprint, ground, eaves, min_area, log=None):
    """Require a measured high deck, two stepped sides and an adjacent pitched roof."""
    from . import lod_buildings as lod
    if eaves-ground < 4.8 or len(points)<50000:
        return None
    lo, hi = footprint.min(0), footprint.max(0)
    if not (12 < hi[0]-lo[0] < 100 and 5 < hi[1]-lo[1] < 50):
        return None
    p = points[::max(1,len(points)//1300000)]
    x,y,z = p.T
    p = p[(x>=lo[0]-1)&(x<=hi[0]+1)&(z>=lo[1]-1)&(z<=hi[1]+1)]
    x,y,z = p.T
    high = (y>eaves-.6)&(y<eaves+1.)
    if high.sum()<2000:
        return None
    (xl,zl),(xr,zr) = np.percentile(p[high][:,[0,2]], [.2,99.8],axis=0)
    if xr-xl < 1.5*(zr-zl) or hi[0]-xr < 2:
        return None
    # Find the low roof independently of holes in the main roof mask.
    step=.20
    grid=np.full(tuple(np.ceil((hi-lo+2)/step).astype(int)+1), -np.inf)
    idx=((p[:,[0,2]]-lo+1)/step).astype(int)
    np.maximum.at(grid, tuple(idx.T), y)
    low=((grid>ground+1.9)&(grid<eaves-1.8)).astype('uint8')
    low=cv2.morphologyEx(low,cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
    _,labels,stats,_=cv2.connectedComponentsWithStats(low)
    for label in 1+np.argsort(-stats[1:,4]):
        iz,ix,nz,nx,count=stats[label]
        if not (min_area <= count*step**2 <= .4*lod._poly_area(footprint)):
            continue
        ax,az=lo-1+np.array([ix,iz])*step
        bx,bz=ax+nx*step,az+nz*step
        if abs(ax-xr)>1.2 or count<.65*nx*nz or bx-xr<2:
            continue
        roof_y=np.median(grid[labels==label])
        wall=(y>roof_y+.35)&(y<eaves-.55)&(z>az)&(z<bz)
        right=_peak(x[wall&(abs(x-xr)<1.2)])
        left=_peak(x[wall&(abs(x-xl)<1.2)])
        if right is None or left is None or abs(right-ax)>1.25:
            continue
        cover=np.histogram(z[wall&(abs(x-right)<.2)],bins=16,range=(az,bz))[0]
        if (cover>=8).mean()<.6:
            continue
        lower=(y>ground+.5)&(y<roof_y-.6)&(z>az)&(z<bz)
        end=_peak(x[lower&(abs(x-bx)<1.35)])
        if end is not None and end-right>2:
            bx=end
        shed=np.array([[right,az],[bx,az],[bx,bz],[right,bz]])
        sel=p[(x>right+.25)&(x<bx)&(z>az)&(z<bz)&(abs(y-roof_y)<.8)]
        planes=lod._fit_shed_roof_planes(sel[::max(1,len(sel)//15000)],shed,[],roof_y)
        if not lod._is_opposite_pitch_pair(planes,2.):
            continue
        band=(y>ground+.65)&(y<eaves-.9)
        sides=[_profile(x[band],z[band],left,right,(zl+zr)/2,s) for s in (-1,1)]
        if any(len(side)<6 for side in sides):
            continue
        ring=np.array(sides[0]+sides[1][::-1])
        if lod._poly_self_intersects(ring) or not .5<lod._poly_area(ring)/lod._poly_area(footprint)<1.1:
            continue
        # Check level support across the interior, excluding parapets.
        deck=p[high & (x>left+1)&(x<right-1)&(z>max(q[1] for q in sides[0])+1)
               &(z<min(q[1] for q in sides[1])-1)]
        if len(deck)<100:
            continue
        level=_peak(deck[:,1])
        support=deck[abs(deck[:,1]-level)<.18]
        if len(support)<.65*len(deck) or np.ptp(support[:,0])<.32*(right-left):
            continue
        if log:
            log(f"分层墙线：主楼 {lod._poly_area(ring):.2f}m²，水平屋面 {level:.2f}m，双坡棚 {lod._poly_area(shed):.2f}m²")
        return ring,level,shed,planes,roof_y
    return None

