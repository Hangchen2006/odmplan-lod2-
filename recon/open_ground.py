"""Separate large merged footprints only across measured, exterior-connected ground."""
import cv2
import numpy as np


def _open_ground(points, outer, holes, ground):
    """Return half-metre cell centres on paths from a ground hole to the exterior."""
    from shapely import contains_xy

    lo = np.floor(outer.bounds[:2]) - 4
    hi = np.ceil(outer.bounds[2:]) + 4
    nx, nz = ((hi - lo) * 2).astype(int)
    if nx * nz > 4_000_000:
        return None
    x, z = np.floor((points[:, [0, 2]] - lo) * 2).astype(int).T
    valid = (x >= 0) & (x < nx) & (z >= 0) & (z < nz)
    y = points[valid, 1] - ground
    index = z[valid] * nx + x[valid]

    def counts(mask):
        return np.bincount(index[mask], minlength=nx*nz).reshape(nz, nx)

    # Empty cells and points below an overhang cannot establish a passage.
    clear = (counts(abs(y) < .8) >= 5) & (counts(y > 3) == 0)
    _, labels = cv2.connectedComponents(clear.astype('uint8'), connectivity=4)
    j, i = np.nonzero(clear)
    xy = (np.column_stack([i, j]) + .5) / 2 + lo
    ids = labels[j, i]
    exterior = ~contains_xy(outer.buffer(1), *xy.T)
    paths = []
    for hole in holes:
        inside = contains_xy(hole, *xy.T)
        if inside.sum() < 4 * hole.area * .6:
            continue
        label = np.bincount(ids[inside]).argmax()
        path = ids == label
        if (inside & path).sum() < 4 * hole.area * .6 or (exterior & path).sum() < 16:
            # A second enclosed courtyard would be lost by a rectangular split.
            return None
        paths.append(label)
    if paths:
        return xy[np.isin(ids, paths)]
    return None


def _clear_edges(ring, road):
    """Remove up to two metres of raster spill at road-facing edges."""
    ring = ring.copy()
    for i in range(4):
        j = (i + 1) % 4
        edge = ring[j] - ring[i]
        length = np.linalg.norm(edge)
        unit = edge / length
        inward = np.array([-unit[1], unit[0]])
        if (ring[i-1] - ring[i]) @ inward < 0:
            inward *= -1
        s, d = ((road - ring[i]) @ np.array([unit, inward]).T).T
        near = d[(s > 0) & (s < length) & (d > -1) & (d < 2)]
        if len(near) >= length and (near > 0).sum() >= .25 * length:
            shift = np.clip(np.percentile(near, 99) + .35, 0, 2)
            ring[[i, j]] += shift * inward
    return ring


def _supported_wing(ring, roof):
    """Measure an L-shaped deck from a dense core and two parallel roof runs."""
    # Work in each of the four local frames, from the core towards the wing.
    options = []
    for side in range(4):
        origin, end, _, corner = np.roll(ring, -side, axis=0)
        edges = np.array([end-origin, corner-origin])
        length, width = np.linalg.norm(edges, axis=1)
        if min(length, width) < 20:
            continue
        axes = edges / np.array([length, width])[:, None]
        u, v = ((roof-origin) @ axes.T).T
        nx = int(min(2*length, length+80))
        ny = int(width)
        mask = (u >= 0) & (u < nx) & (v >= 0) & (v < ny)
        ids = u[mask].astype(int)*ny + v[mask].astype(int)
        grid = np.bincount(ids, minlength=nx*ny).reshape(nx, ny)
        density = (grid >= 6).mean(axis=1)
        for cut in range(max(12, int(.35*length)), int(length)+1):
            # Require a persistent step in the span of the measured roof.
            if (np.mean(density[cut-8:cut]) < .70 or density[cut] > .55
                    or np.mean(density[cut:cut+8]) > .55):
                continue
            runs = grid[cut:] >= 20
            # Each metre after the step needs two widely spaced edge returns.
            supported = runs[:10].mean(axis=0) >= .8
            line = np.flatnonzero(supported)
            if len(line) < 2 or line[-1]-line[0] < 8:
                continue
            low, high = line[0], line[-1]+1
            if high >= ny-2 and low >= 5:
                high = width
            elif low <= 2 and high <= ny-5:
                low = 0
            else:
                continue
            both = (runs[:, line[0]:line[0]+2].any(axis=1)
                    & runs[:, line[-1]-1:line[-1]+1].any(axis=1))
            gaps = np.flatnonzero(~both)
            reach = int(gaps[0]) if len(gaps) else len(both)
            if reach < 10 or cut+reach < length-4:
                continue
            if high == width:
                coords = [(0,0),(cut,0),(cut,low),(cut+reach,low),(cut+reach,width),(0,width)]
            else:
                coords = [(0,0),(cut+reach,0),(cut+reach,high),(cut,high),(cut,width),(0,width)]
            options.append((reach, np.asarray(coords) @ axes + origin))
            break
    return max(options, key=lambda x:x[0])[1] if options else ring



def split_open_component(points, ring, holes, min_area, min_height, log=None):
    from shapely import contains_xy
    from shapely.geometry import Polygon
    from .night_blocks import separate

    outer = Polygon(ring)
    if not outer.is_valid or outer.area < 500:
        return []
    # Independent roof clusters separated by a measured T or cross junction.
    blocks = separate(points, min_area=min_area, min_height=min_height)
    if not blocks:
        return []
    voids = [Polygon(h) for h in holes]
    if any(not h.is_valid or not outer.contains(h) for h in voids):
        return []
    road = _open_ground(points, outer, voids, blocks[0].ground_y)
    if road is None or contains_xy(outer, *road.T).sum() < 400:
        return []
    accepted = []
    area = 0.
    for block in blocks:
        ring = _clear_edges(block.footprint_xz, road)
        roof = points[abs(points[:, 1] - block.eaves_y) < 1.5][:, [0, 2]]
        ring = _supported_wing(ring, roof)
        poly = Polygon(ring)
        if (not poly.is_valid or poly.area < min_area
                or poly.intersection(outer).area < .7 * poly.area
                or contains_xy(poly, *road.T).sum() > .01 * poly.area * 4
                or any(poly.intersection(h).area > .05 * h.area for h in voids
                       if contains_xy(h, *road.T).sum() > 2 * h.area)):
            return []
        if any(poly.distance(other) < 1 for other in accepted):
            return []
        accepted.append(poly)
        area += poly.intersection(outer).area
        block.footprint_xz = ring
    if area < .35 * outer.area:
        return []
    if log:
        log(f"实测通道分栋：内孔经连续地面连通外部，通道 {len(road)*.25:.1f} m²，"
            f"独立屋面 {len(blocks)} 栋")
    return blocks
