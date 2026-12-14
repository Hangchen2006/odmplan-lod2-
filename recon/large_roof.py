"""Extract a dominant industrial roof from a wide-area survey."""
from __future__ import annotations

import cv2
import numpy as np

from .lod_buildings import Building, _log, _raster_heights


class InsufficientRoofEvidence(ValueError):
    """The survey does not support a dominant rectangular roof."""


def detect_industrial_buildings(points: np.ndarray, log=None) -> list[Building] | None:
    """Route wide surveys with a hall, raised roofs and a distinct neighbor."""
    sample = points[::max(1, len(points) // 20_000), :][:, [0, 2]]
    if len(sample) < 500 or np.min(np.ptp(np.percentile(sample, [2, 98], axis=0), axis=0)) < 40:
        _log(log, "LOD2 大跨度工业建筑：场景宽度不足，使用常规建筑路径")
        return None
    try:
        buildings = extract_primary_roof(points, log=log, include_adjacent=True)
    except InsufficientRoofEvidence as exc:
        _log(log, f"LOD2 大跨度工业建筑：{exc}，使用常规建筑路径")
        return None
    main = buildings[0].footprint_xz
    sides = np.linalg.norm(main[[1, 3]] - main[0], axis=1)
    if sides.prod() < 2500 or len(buildings) < 3 or buildings[-1].kind != "building":
        _log(log, "LOD2 大跨度工业建筑：主屋面、屋面凸起或独立邻楼证据不足，使用常规建筑路径")
        return None
    _log(log, f"LOD2 大跨度工业建筑：采用主厂房、{len(buildings) - 2} 处屋面凸起和独立邻楼")
    return buildings


def _supported_bounds(local: np.ndarray, fraction: float = 0.25) -> list[tuple[int, int]]:
    bounds = []
    for coordinate in local.T:
        indices = np.floor(coordinate).astype(np.int64)
        start = indices.min()
        frequency = np.bincount(indices - start)
        strong = np.flatnonzero(
            frequency >= fraction * np.percentile(frequency[frequency > 0], 75))
        bounds.append((int(strong.min() + start), int(strong.max() + start + 1)))
    return bounds


def _ring(bounds, axes, center) -> np.ndarray:
    (x0, x1), (z0, z1) = bounds
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]) @ axes.T + center


def _block(ring: np.ndarray, base: float, roof: float,
           kind: str = "building") -> Building:
    return Building(
        footprint_xz=ring, ground_y=base, eaves_y=roof,
        roof_planes=[(np.array([0.0, 1.0, 0.0]), -roof)],
        roof_y_max=roof + 0.5, kind=kind,
    )


def _adjacent_roof(top: np.ndarray, bottom: np.ndarray, observed: np.ndarray,
                   uv: np.ndarray, bounds: list[tuple[int, int]],
                   axes: np.ndarray, center: np.ndarray, ground: float,
                   edges: np.ndarray) -> Building | None:
    """Find one separate, elongated roof aligned with the hall."""
    lo, hi = np.asarray(bounds).T
    delta = np.maximum(np.maximum(lo - uv, uv - hi), 0)
    gap = np.linalg.norm(delta, axis=-1)
    nearby = observed & (gap >= 2.0) & (gap <= 35.0)
    heights = top[nearby]
    histogram, _ = np.histogram(heights, bins=edges)
    kernel = np.ones((3, 3), np.uint8)

    def components(mask):
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
        return cv2.connectedComponentsWithStats(opened, connectivity=8)

    best = None
    for peak in np.flatnonzero(histogram >= 35):
        level = edges[peak] + 0.25
        if level < ground + 4.0:
            continue
        band = nearby & (np.abs(top - level) <= 1.2)
        _, labels, stats, _ = components(band)
        for index in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 120) + 1:
            support = band & (labels == index)
            cells = int(support.sum())
            if cells < 120:
                continue
            core_lo, core_hi = np.asarray(_supported_bounds(uv[support])).T
            width, length = sorted(core_hi - core_lo)
            if width < 5 or length < max(25, 3 * width) or cells < 0.55 * width * length:
                continue
            # Rank by supported volume so an extensive low shed does not
            # displace a prominent narrow building in a wider survey.
            score = cells * (float(np.median(top[support])) - ground)
            if best is not None and score <= best[0]:
                continue
            best = score, level, support

    if best is None:
        return None
    _, level, core = best
    # Recover connected roof edges and changes in level beyond the dense core.
    wider_band = nearby & (np.abs(top - level) <= 4.5)
    _, labels, _, _ = components(wider_band)
    overlaps = np.bincount(labels[core])
    overlaps[0] = 0
    index = int(overlaps.argmax())
    if overlaps[index] < 0.85 * core.sum():
        return None
    support = wider_band & (labels == index)
    roof_bounds = _supported_bounds(uv[support])
    roof_lo, roof_hi = np.asarray(roof_bounds).T
    width, length = sorted(roof_hi - roof_lo)
    clearance = np.max(np.maximum(roof_lo - hi, lo - roof_hi))
    if clearance < 1.0 or width < 5 or length < 3 * width:
        return None
    within = np.all((uv >= roof_lo) & (uv < roof_hi), axis=-1)
    support &= within
    if support.sum() < 0.60 * width * length:
        return None

    shell = np.all((uv >= roof_lo - 8) & (uv <= roof_hi + 8), axis=-1)
    adjacent_ground = bottom[shell & ~within & observed & (gap >= 1.0)]
    if len(adjacent_ground) < 50:
        return None
    base = float(np.percentile(adjacent_ground, 20))
    roof = float(np.median(top[support]))
    if roof - base < 4.0:
        return None
    return _block(_ring(roof_bounds, axes, center), base, roof)


def _strip_outline(points, building, hall):
    """Refine a raster enclosure using opposed facade peaks in transverse slices."""
    ring = building.footprint_xz
    edges = np.roll(ring,-1,axis=0)-ring
    lengths = np.linalg.norm(edges,axis=1)
    j = int(np.argmin(lengths))
    axes = np.roll(edges/lengths[:,None],-j,axis=0)[:2]
    width, length = np.roll(lengths,-j)[:2]
    height = building.eaves_y-building.ground_y
    if height < 8 or width < 8 or length < 35:
        return ring
    y = points[:,1]-building.eaves_y
    inside = (y>-height)&(y<4)
    x,s = ((points[inside][:,[0,2]]-ring[j])@axes.T).T
    local = (x>-5)&(x<width+5)&(s>-5)&(s<length+5)
    x,s,y = x[local],s[local],y[inside][local]
    wall = (y>3-height)&(y<-2)
    rows = []
    for station in np.arange(5,length-4,4):
        section = x[wall & (abs(s-station)<2)]
        offsets = []
        for d in (section, width-section):
            counts, bins = np.histogram(d,np.arange(-1,min(4.,width*.35)+.01,.1))
            peak = counts.argmax()
            if counts[peak] < 30:
                break
            offsets.append(bins[peak]+.05)
        if len(offsets)==2:
            rows.append((station,(width+offsets[0]-offsets[1])/2))
    if len(rows)<max(6,.5*length/4):
        return ring
    v,t = np.array(rows).T
    k,b = np.polyfit(v,t,1)
    keep = abs(t-k*v-b)<.35
    if keep.sum()<max(5,.7*len(v)) or np.ptp(v[keep])<.6*length:
        return ring
    k,b = np.polyfit(v[keep],t[keep],1)
    if abs(k) > np.tan(np.deg2rad(2)):
        return ring
    center = np.array([b+k*length/2,length/2])
    rotation = np.array([[1.,-k],[k,1.]])/np.hypot(1,k)
    roof = abs(y)<4.5
    if roof.sum()<width*length:
        return ring
    u,v = ((np.c_[x[roof],s[roof]]-center)@rotation.T).T
    # Keep the outer envelope, not the inset wall plane. The coarse survey
    # cells are one metre wide, with a half diagonal of sqrt(0.5) metres.
    half = np.percentile(abs(u),99.5)+np.sqrt(.5)
    ends = np.percentile(v,[.5,99.5])
    if abs(2*half-width)>1 or abs(ends.mean())>1 or np.ptp(ends)<.85*length:
        return ring
    rect = np.array([[-half,0],[half,0],[half,length],[-half,length]])
    rect[:,1] += ends.mean()-length/2
    result = (rect@rotation+center)@axes+ring[j]
    result = np.roll(result,j,axis=0)
    if np.linalg.norm(result-ring,axis=1).max()>2:
        return ring
    from shapely.geometry import Polygon
    if Polygon(result).distance(Polygon(hall.footprint_xz))<1:
        return ring
    return result


def _roof_edge_angle(region: np.ndarray) -> float | None:
    outline = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_GRADIENT,
                               np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(outline, 1.0, np.pi / 360, 25,
                            minLineLength=35, maxLineGap=8)
    if lines is None:
        return None
    vectors = lines[:, 0, 2:] - lines[:, 0, :2]
    dx, dz = vectors[np.argmax(np.linalg.norm(vectors, axis=1))]
    return float(np.rad2deg(np.arctan2(dz, dx)) % 90)


def _main_roof_candidate(top, observed, ground, edges, histogram, *,
                         use_roof_edges=False, opening=None):
    kernel = np.ones((5, 5), np.uint8)
    best = None
    for peak in np.argsort(histogram)[-15:][::-1]:
        level = edges[peak] + 0.25
        if level < ground + 4.0 or histogram[peak] < 100:
            continue
        band = observed & (np.abs(top - level) <= 1.20)
        closed = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        if opening is not None:
            closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, opening)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        if count < 2:
            continue
        index = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        region = labels == index
        supported = region & band
        score = int(supported.sum())
        if score < 1200 or (best is not None and score <= best[0]):
            continue
        if use_roof_edges:
            angle = _roof_edge_angle(region)
            if angle is None:
                continue
            xy = np.argwhere(supported)[:, ::-1]
            center = xy.mean(axis=0)
            radians = np.deg2rad(angle)
            axes = np.array([[np.cos(radians), -np.sin(radians)],
                             [np.sin(radians), np.cos(radians)]])
            uv = (xy - center) @ axes
            bounds = _supported_bounds(uv, fraction=0.45)
            lo, hi = np.asarray(bounds).T
            inside = np.all((uv >= lo) & (uv < hi), axis=-1)
            score_inside = int(inside.sum())
            if (min(hi - lo) < 20 or score_inside < max(1200, 0.70 * score)
                    or score_inside < 0.65 * np.prod(hi - lo)):
                continue
            score = score_inside
            supported[supported] = inside
        else:
            xy = np.argwhere(region)[:, ::-1].astype(np.float32)
            center, (width, depth), angle = cv2.minAreaRect(xy)
            if min(width, depth) < 12.0 or score < 0.58 * (width + 1.0) * (depth + 1.0):
                continue
            bounds = None
        if best is None or score > best[0]:
            best = score, supported, np.asarray(center), angle, bounds
    return best


def extract_primary_roof(points: np.ndarray, log=None, *,
                         include_adjacent: bool = False) -> list[Building]:
    """Fit a main hall, its roof projections, and optionally a separate roof."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 500 or np.min(np.ptp(points[:, [0, 2]], axis=0)) < 25.0:
        raise InsufficientRoofEvidence("主厂房模式需要覆盖大型屋面的点云")

    top, bottom, counts, ox, oz = _raster_heights(points, 1.0)
    observed = counts >= 3
    heights = top[observed]
    if len(heights) < 100:
        raise InsufficientRoofEvidence("屋面有效栅格不足")
    ground = float(np.percentile(bottom[observed], 10))
    lower = np.floor(float(heights.min()))
    upper = np.ceil(float(heights.max())) + 0.5
    edges = np.arange(lower, upper, 0.5)
    histogram, _ = np.histogram(heights, bins=edges)
    best = _main_roof_candidate(top, observed, ground, edges, histogram)
    roof_margin = 3
    if best is None:
        # A repaired footprint is already trimmed to dense roof support. One
        # interior raster cell keeps narrow projections that run near its edge.
        roof_margin = 1
        best = _main_roof_candidate(top, observed, ground, edges, histogram,
                                    use_roof_edges=True)
        if best is not None:
            _log(log, "LOD2 主厂房：沿长直屋面边重新拟合，排除同高度的外围连接")
    if best is None:
        # Thin connections can attach non-roof surfaces at the same elevation.
        opening = np.ones((17, 17), np.uint8)
        best = _main_roof_candidate(top, observed, ground, edges, histogram, opening=opening)
        if best is not None:
            _log(log, "LOD2 主厂房：清除同高度的狭窄连接后恢复矩形屋面")
    if best is None:
        raise InsufficientRoofEvidence("未找到覆盖充分的矩形主屋面")
    supports, supported, center, angle, bounds = best
    xy = np.argwhere(supported)[:, ::-1].astype(np.float64)
    radians = np.deg2rad(angle)
    axes = np.array([[np.cos(radians), -np.sin(radians)],
                     [np.sin(radians), np.cos(radians)]])
    local = (xy - center) @ axes
    if bounds is None:
        bounds = _supported_bounds(local)
    (x0, x1), (z0, z1) = bounds
    world_center = center + np.array([ox + 0.5, oz + 0.5])
    roof_heights = top[supported]
    roof_y = float(np.median(roof_heights))
    _log(log, f"LOD2 主厂房：屋面支撑 {supports:,} 格，"
              f"长宽 {max(x1-x0,z1-z0):.1f} × {min(x1-x0,z1-z0):.1f}m，"
              f"屋面距地 {roof_y-ground:.2f}m")
    buildings = [_block(_ring(bounds, axes, world_center), ground, roof_y)]

    # Use the measured deck trend to distinguish roof projections from
    # a gradual change in roof height across a large building.
    coeff, *_ = np.linalg.lstsq(
        np.column_stack([local, np.ones(len(local))]), roof_heights, rcond=None)
    rz, rx = np.indices(top.shape)
    uv = (np.stack([rx, rz], axis=-1) - center) @ axes
    interior = ((uv[..., 0] >= x0 + roof_margin) & (uv[..., 0] <= x1 - roof_margin)
                & (uv[..., 1] >= z0 + roof_margin) & (uv[..., 1] <= z1 - roof_margin))
    rise = top - (uv @ coeff[:2] + coeff[2])
    raised = (interior & observed & (rise >= 1.25) & (rise <= 4.0)).astype(np.uint8)
    cleanup = np.ones((3, 3), np.uint8)
    raised = cv2.morphologyEx(raised, cv2.MORPH_OPEN, cleanup)
    raised = cv2.morphologyEx(raised, cv2.MORPH_CLOSE, cleanup)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raised, connectivity=8)
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 50:
            continue
        region = labels == index
        up_bounds = _supported_bounds(uv[region])
        sides = sorted(end - start for start, end in up_bounds)
        if area < 0.55 * sides[0] * sides[1]:
            # Trim sparse protrusions, then count only measured cells in the fit.
            up_bounds = _supported_bounds(uv[region], fraction=0.50)
            lo, hi = np.asarray(up_bounds).T
            region &= np.all((uv >= lo) & (uv < hi), axis=-1)
            sides = sorted(hi - lo)
            area = int(np.count_nonzero(region & observed & (rise >= 1.25) & (rise <= 4.0)))
        if sides[0] < 3 or sides[1] < 2.5 * sides[0] or area < 0.55 * sides[0] * sides[1]:
            continue
        height = float(np.median(top[region & observed]))
        if height - roof_y < 1.4:
            continue
        buildings.append(_block(_ring(up_bounds, axes, world_center),
                                roof_y, height, "roof_structure"))
    _log(log, f"LOD2 主厂房：保留 {len(buildings) - 1} 处有高度支撑的条形屋面凸起")
    if include_adjacent:
        adjacent = _adjacent_roof(top, bottom, observed, uv, bounds, axes,
                                  world_center, ground, edges)
        if adjacent is None:
            _log(log, "LOD2 邻近建筑：未找到屋面覆盖、间隙和周边地面均有支撑的长条建筑")
        else:
            refined = _strip_outline(points, adjacent, buildings[0])
            if refined is not adjacent.footprint_xz:
                adjacent.footprint_xz = refined
                _log(log, "LOD2 邻近建筑：按双侧实测墙线和屋面点细化长条楼轮廓")
            sides = sorted(np.linalg.norm(np.diff(adjacent.footprint_xz[:3], axis=0), axis=1))
            _log(log, f"LOD2 邻近建筑：提取独立屋面 {sides[1]:.1f} × {sides[0]:.1f}m，"
                      f"屋面距周边地面 {adjacent.eaves_y - adjacent.ground_y:.2f}m")
            buildings.append(adjacent)
    return buildings
