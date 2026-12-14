# -*- coding: utf-8 -*-
"""规则化建筑网格（LOD2）：从稠密点云提取足迹、拟合屋顶、挤出墙体。

失败时由 pipeline 回退到 OpenMVS/COLMAP/Open3D 真实表面路径。
输出与 openmvs_mvs.run_mesh 一致，返回 MeshResult。
LOD2 默认按面类型写标准顶点色（浅墙、深灰屋顶、铺装/绿地），含分翼屋面、闭合挑檐与双坡雨棚；不自动生成/加载照片图集。
若 settings.lod_color_mode="photo"，再走按墙/屋面正射图集，失败回退 COLMAP mesh_texturer。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:  # 轻量拓扑/三角化依赖；缺失时保留旧路径
    import mapbox_earcut as _earcut
    _HAS_EARCUT = True
except Exception:  # pragma: no cover - 依赖缺失时按运行环境降级
    _earcut = None
    _HAS_EARCUT = False

try:
    from shapely.geometry import Polygon as _ShapelyPolygon
    from shapely.prepared import prep as _shapely_prep
    from shapely.ops import unary_union as _shapely_union
    _HAS_SHAPELY = True
except Exception:  # pragma: no cover
    _ShapelyPolygon = None
    _shapely_prep = None
    _shapely_union = None
    _HAS_SHAPELY = False

from .config import DenseResult, MeshResult, Settings
from .mvs import _rot_align_up


@dataclass
class Building:
    """单栋规则化建筑中间结果（水平面为 view 空间 XZ，高度为 Y）。"""
    footprint_xz: np.ndarray          # (N, 2) 闭合前顶点，外环，CCW
    ground_y: float
    eaves_y: float
    holes_xz: list[np.ndarray] = field(default_factory=list)  # 院落内孔，CW
    roof_planes: list[tuple[np.ndarray, float]] = field(default_factory=list)
    # plane: n·p + d = 0, n unit, n[1] >= 0 preferred
    # 屋顶采样高度上界，禁止陡平面外推成几十/上百米尖刺
    roof_y_max: float = 0.0
    point_idx: np.ndarray | None = None
    kind: str = "building"            # building | canopy | shed
    roof_style: str = "flat"          # flat | shed | gable
    has_eaves: bool = False
    has_parapet: bool = False
    eaves_overhang_m: float = 0.0
    parapet_height_m: float = 0.0
    parapet_thickness_m: float = 0.0
    parapet_source: str = ""          # cloud | config
    canopy_basis: str = ""
    entrance_edge_index: int | None = None
    open_edge_indices: list[int] = field(default_factory=list)
    skip_wall_edges: list[int] = field(default_factory=list)
    span_roof: object | None = None
    span_index: int = -1
    measured_steps: bool = False


def _log(log, msg: str) -> None:
    if log:
        log(msg)


def _poly_bbox_str(poly) -> str:
    """足迹包围盒短标记，只用于日志。"""
    p = np.asarray(poly, np.float64)
    if p.ndim != 2 or len(p) == 0:
        return "x--..-- z--..--"
    return (f"x{p[:, 0].min():.2f}..{p[:, 0].max():.2f} "
            f"z{p[:, 1].min():.2f}..{p[:, 1].max():.2f}")


def _poly_trace_str(tag: str, poly) -> str:
    """顶点数 + 面积 + 包围盒，足迹收口各阶段前后对比用。"""
    p = np.asarray(poly, np.float64)
    if p.ndim != 2 or len(p) < 3:
        return f"{tag} verts={0 if p.ndim != 2 else len(p)}"
    return (f"{tag} verts={len(_loop_ring(p))} area={_poly_area(p):.1f} "
            f"{_poly_bbox_str(p)}")


def _cell_size_m(points_xz: np.ndarray, target_cells: int = 250,
                 preferred_m: float = 0.35) -> float:
    """足迹栅格边长（米）。小场地优先 0.25–0.40 m，避免 1–2 m 像素台阶墙。"""
    span = np.ptp(points_xz, axis=0)
    diag = float(np.linalg.norm(span))
    preferred = float(preferred_m) if preferred_m and preferred_m > 0 else 0.35
    if not np.isfinite(diag) or diag < 1e-3:
        return float(preferred)
    # 对角线用 preferred 能铺多少格：少则锁在细栅格，超大场地才放粗
    cells_along = diag / max(preferred, 1e-3)
    if cells_along <= 200.0:
        return float(max(0.25, min(0.40, preferred)))
    by_target = diag / max(120.0, float(target_cells) / 2.0)
    return float(max(0.25, min(2.0, by_target)))


def _raster_heights(points: np.ndarray, cell: float
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """points: (N,3) view-space Y-up. Returns max_h, min_h, count, origin_x, origin_z."""
    xz = points[:, [0, 2]]
    y = points[:, 1]
    origin = xz.min(axis=0) - cell
    ij = np.floor((xz - origin) / cell).astype(np.int32)
    h = int(ij[:, 1].max()) + 3
    w = int(ij[:, 0].max()) + 3
    max_h = np.full((h, w), -np.inf, np.float64)
    min_h = np.full((h, w), np.inf, np.float64)
    cnt = np.zeros((h, w), np.int32)
    for (i, j), yi in zip(ij, y):
        if 0 <= j < h and 0 <= i < w:
            if yi > max_h[j, i]:
                max_h[j, i] = yi
            if yi < min_h[j, i]:
                min_h[j, i] = yi
            cnt[j, i] += 1
    return max_h, min_h, cnt, float(origin[0]), float(origin[1])


def _estimate_ground(min_h: np.ndarray, cnt: np.ndarray, cell: float) -> np.ndarray:
    """局部低分位地面：有效格用 min，再做大核最小值滤波近似 opening。"""
    valid = cnt > 0
    ground = min_h.copy()
    ground[~valid] = np.nan
    # 用忽略 NaN 的邻域最小值
    k = max(3, int(round(8.0 / max(cell, 1e-3))) | 1)
    k = min(k, 31)
    pad = k // 2
    # OpenCV 需要有限值：先用全局低分位填空洞
    finite = ground[np.isfinite(ground)]
    if finite.size == 0:
        return np.zeros_like(min_h)
    fill = float(np.percentile(finite, 10))
    g = np.where(np.isfinite(ground), ground, fill).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(g, cv2.MORPH_OPEN, kernel)
    # 再轻度模糊，避免斑块噪声
    opened = cv2.GaussianBlur(opened, (0, 0), sigmaX=max(1.0, k / 4.0))
    return opened.astype(np.float64)


def _cluster_1d(vals: np.ndarray, tol: float) -> list[float]:
    vals = np.asarray(sorted(float(v) for v in vals), np.float64)
    if len(vals) == 0:
        return []
    groups: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        if abs(v - groups[-1][-1]) <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def _axis_regularize_local(local: np.ndarray, tol: float) -> np.ndarray:
    """在已对齐的局部坐标中做轴线吸附 + 正交折线，保留凹角。"""
    eps = max(float(tol), 0.15)
    approx = cv2.approxPolyDP(
        local.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = np.asarray(local, np.float64)
    snap_tol = max(eps, 0.2)
    x_lv = _cluster_1d(approx[:, 0], snap_tol)
    z_lv = _cluster_1d(approx[:, 1], snap_tol)
    if len(x_lv) < 1 or len(z_lv) < 1:
        lo, hi = local.min(axis=0), local.max(axis=0)
        return np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                         [hi[0], hi[1]], [lo[0], hi[1]]], np.float64)

    def snap_pt(pt):
        return np.array([
            min(x_lv, key=lambda u: abs(u - pt[0])),
            min(z_lv, key=lambda u: abs(u - pt[1])),
        ], np.float64)

    snapped = np.asarray([snap_pt(pt) for pt in approx], np.float64)
    ortho: list[np.ndarray] = [snapped[0].copy()]
    n = len(snapped)
    for i in range(1, n + 1):
        p0 = ortho[-1]
        p1 = snapped[i % n]
        dx, dz = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        if abs(dx) < 1e-6 and abs(dz) < 1e-6:
            continue
        if abs(dx) < 1e-6 or abs(dz) < 1e-6:
            ortho.append(p1.copy())
            continue
        mid = (np.array([p1[0], p0[1]]) if abs(dx) >= abs(dz)
               else np.array([p0[0], p1[1]]))
        if np.linalg.norm(mid - p0) > 1e-6:
            ortho.append(mid.astype(np.float64))
        if np.linalg.norm(p1 - mid) > 1e-6:
            ortho.append(p1.copy())
    cleaned: list[np.ndarray] = []
    for q in ortho:
        if not cleaned or np.linalg.norm(q - cleaned[-1]) > 1e-4:
            cleaned.append(np.asarray(q, np.float64))
    if len(cleaned) >= 2 and np.linalg.norm(cleaned[0] - cleaned[-1]) < 1e-4:
        cleaned = cleaned[:-1]
    # 删共线中点
    guard = 0
    while len(cleaned) > 3 and guard < 8:
        guard += 1
        m = len(cleaned)
        keep = [True] * m
        for i in range(m):
            a, b, cpt = cleaned[(i - 1) % m], cleaned[i], cleaned[(i + 1) % m]
            ab, bc = b - a, cpt - b
            if abs(ab[0] * bc[1] - ab[1] * bc[0]) < 1e-6 and np.dot(ab, bc) > 0:
                keep[i] = False
        nxt = [cleaned[i] for i in range(m) if keep[i]]
        if len(nxt) < 3 or len(nxt) == m:
            break
        cleaned = nxt
    out = np.asarray(cleaned, np.float64)
    if len(out) < 3:
        lo, hi = local.min(axis=0), local.max(axis=0)
        out = np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                        [hi[0], hi[1]], [lo[0], hi[1]]], np.float64)
    out = _collapse_axis_stairs(out, min_step=max(float(tol), 0.2))
    return _remove_spikes_and_backtracks(out)


def _facade_support(pts: np.ndarray, a, b,
                    ground_y: float | None, eaves_y: float | None,
                    band: float = 0.45, bin_m: float = 0.50,
                    min_bin: int = 2) -> tuple[float, float]:
    """边上的立面支撑证据：(沿向占用率, 去趋势后的纵向跨度/层高)。

    只看沿向占用会被坡地地形骗过：坡地上一条线附近的点沿向可以铺满，
    竖向上却只有薄薄一层。先沿这条线把高程趋势（地形坡度）去掉，再看
    残差的纵向跨度：到檐口的真墙（含带门洞的山墙，门上方仍有墙面）残差
    接近层高；坡地、低屋面板、顺坡的挡土墙残差很小。
    """
    if pts is None or ground_y is None or eaves_y is None:
        return 0.0, 0.0
    pts = np.asarray(pts, np.float64)
    if len(pts) < 10:
        return 0.0, 0.0
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    t = b - a
    ln = float(np.linalg.norm(t))
    h = float(eaves_y) - float(ground_y)
    if ln < 0.4 or h <= 0.3:
        return 0.0, 0.0
    u = t / ln
    # 预筛：只有落在这条段外接框 ±(band+0.25) 里的点才可能满足 dd<=band。
    # 对 4 M 级点云，先把 6~7 次全量运算压成 2 次比较，结果完全等价。
    pad = float(band) + 0.25
    keep = ((pts[:, 0] >= min(a[0], b[0]) - pad)
            & (pts[:, 0] <= max(a[0], b[0]) + pad)
            & (pts[:, 2] >= min(a[1], b[1]) - pad)
            & (pts[:, 2] <= max(a[1], b[1]) + pad))
    sub = pts[keep]
    if len(sub) < max(6, int(min_bin)):
        return 0.0, 0.0
    rel = sub[:, [0, 2]] - a
    s = rel @ u
    perp = rel - s[:, None] * u
    dd = np.linalg.norm(perp, axis=1)
    on = (s >= -0.15) & (s <= ln + 0.15) & (dd <= float(band))
    n_on = int(on.sum())
    if n_on < max(6, int(min_bin)):
        return 0.0, 0.0
    nb = max(3, int(np.ceil(ln / float(bin_m))))
    hit = 0
    for k in range(nb):
        lo, hi = (k / nb) * ln, ((k + 1) / nb) * ln
        if int((on & (s >= lo) & (s < hi + 1e-6)).sum()) >= int(min_bin):
            hit += 1
    occ = float(hit) / nb
    yy = sub[on, 1]
    ss = s[on]
    # 去掉沿这条线的高程趋势（坡地等高线/挡土墙），只看残差的纵向跨度
    resid = yy
    if float(np.ptp(ss)) > 0.5:
        try:
            slope, icpt = np.polyfit(ss, yy, 1)
            resid = yy - (slope * ss + icpt)
        except Exception:
            resid = yy
    spread = float((np.percentile(resid, 92) - np.percentile(resid, 8))
                   / max(h, 1e-6))
    return occ, spread


def _is_facade(pts: np.ndarray, a, b,
               ground_y: float | None, eaves_y: float | None,
               occ_thr: float = 0.75, spread_thr: float = 0.55) -> bool:
    """这段边是否有到檐口的立面（沿向占用 + 去趋势纵向跨度双门限）。"""
    occ, spread = _facade_support(pts, a, b, ground_y, eaves_y)
    return bool(occ >= float(occ_thr) and spread >= float(spread_thr))


def _wall_reaches_eaves(pts: np.ndarray, a, b,
                        ground_y: float | None, eaves_y: float | None,
                        occ_thr: float = 0.75) -> bool:
    """这段墙是否在中段高度有成片、且到层顶的立面点。

    用于“有立面依据的台阶保留”：只有真外墙（两层到檐口）才算支撑；
    只有低屋面板、没有上层墙面的贴墙门廊/雨棚、以及坡地地形都不算。
    """
    if pts is None or len(pts) < 20:
        return False
    if ground_y is None or eaves_y is None:
        return False
    return _is_facade(pts, a, b, ground_y, eaves_y, occ_thr=occ_thr)


def _collapse_axis_stairs(poly: np.ndarray, min_step: float = 0.25,
                          wall_pts: np.ndarray | None = None,
                          ground_y: float | None = None,
                          eaves_y: float | None = None) -> np.ndarray:
    """合并短正交台阶与约 1 m 级锯齿；面积变化大的凹角（L）保留。

    关键：两段共线长墙之间的短错位（jog）即使短边长于旧的 0.9 m 阈值，
    只要错位深度 <= min_step，也把较短一侧吸附到主墙线上，保持正交。

    传入 wall_pts 时，被吸附掉的那段墙若在中段高度有到层顶的立面支撑，
    就不做吸附：真的 1.1–1.3 m 台阶是建筑轮廓，不是栅格毛刺。
    没有 wall_pts（栅格阶段）或无支撑时维持原来的合并行为。
    """
    pts = np.asarray(poly, np.float64)
    if len(pts) < 4:
        return pts
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 4:
        return pts
    thr = max(float(min_step), 0.15)
    area_ref = max(_poly_area(pts), 1e-6)
    ratio_ref = _aabb_ratio(pts)
    use_wall = wall_pts is not None and len(np.asarray(wall_pts)) >= 20

    def _ax(e, eps=1e-6) -> int:
        if abs(float(e[1])) < eps and abs(float(e[0])) >= eps:
            return 0  # along X
        if abs(float(e[0])) < eps and abs(float(e[1])) >= eps:
            return 1  # along Z
        return -1

    def _accept(trial: np.ndarray, area0: float, ratio0: float) -> bool:
        if len(trial) < 4:
            return False
        if _poly_self_intersects(trial):
            return False
        area1 = _poly_area(trial)
        if area1 < 1e-6:
            return False
        rel = abs(area1 - area0) / max(area0, 1e-6)
        r1 = _aabb_ratio(trial)
        # 填满 L / 院落会让面积比冲向 1.0，禁止
        if ratio0 < 0.85 and r1 > 0.90:
            return False
        if r1 > 0.92 and ratio0 < 0.80:
            return False
        if rel > 0.18:
            return False
        # 较大面积变化只允许在比值几乎不变时（墙错位平移，不是填缺口）
        if rel > 0.10 and (r1 - ratio0) > 0.12:
            return False
        return True

    def _dedup_colinear(arr: np.ndarray) -> np.ndarray:
        arr = _remove_spikes_and_backtracks(arr)
        if len(arr) < 3:
            return arr
        guard = 0
        while len(arr) > 3 and guard < 8:
            guard += 1
            m = len(arr)
            keep = [True] * m
            for i in range(m):
                a, b, cpt = arr[(i - 1) % m], arr[i], arr[(i + 1) % m]
                ab, bc = b - a, cpt - b
                if abs(ab[0] * bc[1] - ab[1] * bc[0]) < 1e-6 and np.dot(ab, bc) > 0:
                    keep[i] = False
            nxt = [arr[i] for i in range(m) if keep[i]]
            if len(nxt) < 3 or len(nxt) == m:
                break
            arr = np.asarray(nxt, np.float64)
        return arr

    # 四顶点台阶：A-B-C-D，AB // CD，BC 垂直，错位深度 <= thr
    guard = 0
    while len(pts) > 4 and guard < 48:
        guard += 1
        n = len(pts)
        best = None
        for i in range(n):
            a = pts[i]
            b = pts[(i + 1) % n]
            c = pts[(i + 2) % n]
            d = pts[(i + 3) % n]
            ab, bc, cd = b - a, c - b, d - c
            ax_ab, ax_bc, ax_cd = _ax(ab), _ax(bc), _ax(cd)
            if ax_ab < 0 or ax_cd < 0 or ax_bc < 0:
                continue
            if ax_ab != ax_cd or ax_bc == ax_ab:
                continue
            jog = abs(float(a[1] - c[1])) if ax_ab == 0 else abs(float(a[0] - c[0]))
            if jog < 1e-6 or jog > thr + 1e-9:
                continue
            lab = float(np.linalg.norm(ab))
            lcd = float(np.linalg.norm(cd))
            # 两侧平行墙都有到檐口立面 → 这是真台阶（例如主墙 + 中段凸出），
            # 整级保留，任何一侧都不要被吸走。
            w_ab = w_cd = False
            if use_wall:
                w_ab = _wall_reaches_eaves(wall_pts, a, b, ground_y, eaves_y)
                w_cd = _wall_reaches_eaves(wall_pts, c, d, ground_y, eaves_y)
                if w_ab and w_cd:
                    continue
            # 先吸附较短一侧到较长墙线（面积变化通常更小）
            order = (True, False) if lab >= lcd else (False, True)
            local = None
            for keep_ab in order:
                if use_wall:
                    # 被吸附的一侧：有立面 → 不许吸；没立面而保留侧有 → 方向反了
                    _w_abs = w_cd if keep_ab else w_ab
                    _w_keep = w_ab if keep_ab else w_cd
                    if _w_abs:
                        continue
                    # 禁止把更长的墙线吸到较短的凸出线上（会把凸出拉长成主墙）
                    if _w_keep and ((lcd > lab + 1e-6) if keep_ab
                                    else (lab > lcd + 1e-6)):
                        continue
                trial = pts.copy()
                if keep_ab:
                    i_c, i_d = (i + 2) % n, (i + 3) % n
                    if ax_ab == 0:
                        trial[i_c] = np.array([c[0], a[1]], np.float64)
                        trial[i_d] = np.array([d[0], a[1]], np.float64)
                    else:
                        trial[i_c] = np.array([a[0], c[1]], np.float64)
                        trial[i_d] = np.array([a[0], d[1]], np.float64)
                else:
                    i_a, i_b = i, (i + 1) % n
                    if ax_cd == 0:
                        trial[i_a] = np.array([a[0], c[1]], np.float64)
                        trial[i_b] = np.array([b[0], c[1]], np.float64)
                    else:
                        trial[i_a] = np.array([c[0], a[1]], np.float64)
                        trial[i_b] = np.array([c[0], b[1]], np.float64)
                trial = _dedup_colinear(trial)
                if not _accept(trial, area_ref, ratio_ref):
                    continue
                area1 = _poly_area(trial)
                score = (abs(area1 - area_ref), len(trial))
                if local is None or score < local[0]:
                    local = (score, trial)
            if local is None:
                continue
            if best is None or local[0] < best[0]:
                best = local
        if best is None:
            break
        pts = best[1]
        area_ref = max(_poly_area(pts), 1e-6)
        ratio_ref = _aabb_ratio(pts)

    # 再删共线中点
    pts = _dedup_colinear(pts)
    if len(pts) < 3:
        return np.asarray(poly, np.float64)
    return pts



def _regularize_polygon(poly_xz: np.ndarray, tol: float
                        ) -> np.ndarray:
    """按主成分或世界轴正交化足迹；保留凹形（L），不强行 AABB。"""
    pts = np.asarray(poly_xz, np.float64)
    if len(pts) < 3:
        return pts
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return pts
    area0 = max(_poly_area(pts), 1e-6)

    def score(poly: np.ndarray) -> float:
        a = _poly_area(poly)
        if a < area0 * 0.35 or a > area0 * 1.8:
            return 1e9
        return abs(a - area0) - 0.01 * len(poly)

    candidates: list[np.ndarray] = []
    # 1) 世界轴（航拍建筑常已近似正交）
    candidates.append(_axis_regularize_local(pts, tol))
    # 2) PCA 主方向
    c = pts.mean(axis=0)
    X = pts - c
    cov = X.T @ X / max(len(X), 1)
    _, eigvecs = np.linalg.eigh(cov)
    R = eigvecs[:, ::-1]
    local = X @ R
    cand_local = _axis_regularize_local(local, tol)
    candidates.append(cand_local @ R.T + c)

    best = min(candidates, key=score)
    if score(best) >= 1e9:
        # 最后退回原多边形的 DP 简化
        approx = cv2.approxPolyDP(
            pts.astype(np.float32).reshape(-1, 1, 2),
            max(float(tol), 0.15), True).reshape(-1, 2)
        return approx.astype(np.float64) if len(approx) >= 3 else pts
    return best


def _poly_area(poly: np.ndarray) -> float:
    x, z = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))


def _poly_signed_area(poly: np.ndarray) -> float:
    x, z = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


def _aabb_ratio(poly: np.ndarray) -> float:
    """足迹面积 / 轴对齐外接矩形面积。接近 1 表示已被收成假盒子。"""
    pts = np.asarray(poly, np.float64)
    if len(pts) < 3:
        return 1.0
    area = _poly_area(pts)
    aabb = float((pts[:, 0].max() - pts[:, 0].min()) *
                 (pts[:, 1].max() - pts[:, 1].min()))
    if aabb <= 1e-9:
        return 1.0
    return float(area / aabb)


def _poly_min_width(poly: np.ndarray) -> float:
    """正交/近正交多边形的最小投影厚度。"""
    pts = np.asarray(poly, np.float64)
    if len(pts) < 3:
        return 0.0
    min_w = 1e18
    n = len(pts)
    for i in range(n):
        e = pts[(i + 1) % n] - pts[i]
        ln = float(np.linalg.norm(e))
        if ln < 1e-9:
            continue
        nn = np.array([-e[1], e[0]], np.float64) / ln
        pr = pts @ nn
        min_w = min(min_w, float(pr.max() - pr.min()))
    return float(min_w if min_w < 1e17 else 0.0)


def _remove_spikes_and_backtracks(poly: np.ndarray) -> np.ndarray:
    """删 A-B-A 尖刺、共线折返，以及相邻重复点。"""
    pts = np.asarray(poly, np.float64)
    if len(pts) < 3:
        return pts
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    guard = 0
    while len(pts) >= 3 and guard < 64:
        guard += 1
        n = len(pts)
        cleaned: list[np.ndarray] = []
        removed = False
        i = 0
        while i < n:
            a = pts[(i - 1) % n]
            b = pts[i]
            c = pts[(i + 1) % n]
            if np.linalg.norm(b - a) < 1e-6:
                removed = True
                i += 1
                continue
            # A-B-A：尖端 b 应去掉
            if np.linalg.norm(c - a) < 1e-4:
                removed = True
                i += 1
                continue
            ab, bc = b - a, c - b
            lab, lbc = float(np.linalg.norm(ab)), float(np.linalg.norm(bc))
            if lab > 1e-9 and lbc > 1e-9:
                cross = abs(ab[0] * bc[1] - ab[1] * bc[0])
                # 共线且折返
                if cross < 1e-6 * (lab * lbc) and float(np.dot(ab, bc)) < 0:
                    removed = True
                    i += 1
                    continue
            cleaned.append(b.copy())
            i += 1
        if len(cleaned) < 3:
            break
        pts = np.asarray(cleaned, np.float64)
        if not removed:
            # 共线中点
            m = len(pts)
            keep = [True] * m
            for j in range(m):
                a, b, c = pts[(j - 1) % m], pts[j], pts[(j + 1) % m]
                ab, bc = b - a, c - b
                if abs(ab[0] * bc[1] - ab[1] * bc[0]) < 1e-6 and np.dot(ab, bc) > 0:
                    keep[j] = False
            nxt = [pts[j] for j in range(m) if keep[j]]
            if len(nxt) >= 3 and len(nxt) < m:
                pts = np.asarray(nxt, np.float64)
                continue
            break
    return pts


def _segments_intersect(a, b, c, d, eps: float = 1e-9) -> bool:
    """开区间相交（共享端点不算）。"""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    if (o1 * o2 < -eps) and (o3 * o4 < -eps):
        return True
    return False


def _poly_self_intersects(poly: np.ndarray) -> bool:
    pts = np.asarray(poly, np.float64)
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) % n <= 1 or (i == 0 and j == n - 1):
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return True
    return False


def _repair_polygon_by_raster(poly: np.ndarray, cell: float = 0.25) -> np.ndarray:
    """栅格填充后再取外轮廓，修自交/碎缝。"""
    pts = np.asarray(poly, np.float64)
    if len(pts) < 3:
        return pts
    cell = float(max(cell, 0.15))
    lo = pts.min(axis=0) - 2.0 * cell
    hi = pts.max(axis=0) + 2.0 * cell
    span = np.maximum(hi - lo, cell)
    w = int(min(4000, max(8, np.ceil(span[0] / cell) + 3)))
    h = int(min(4000, max(8, np.ceil(span[1] / cell) + 3)))
    res_x, res_z = span[0] / max(w - 1, 1), span[1] / max(h - 1, 1)
    pix = np.stack([(pts[:, 0] - lo[0]) / res_x,
                    (pts[:, 1] - lo[1]) / res_z], axis=1).astype(np.int32)
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillPoly(canvas, [pix.reshape(-1, 1, 2)], 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pts
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(cnt) < 3:
        return pts
    return np.stack([lo[0] + (cnt[:, 0] + 0.5) * res_x,
                     lo[1] + (cnt[:, 1] + 0.5) * res_z], axis=1)


def _drop_skinny_bumps(poly: np.ndarray, min_width: float = 1.15,
                       max_area: float = 8.0, max_area_frac: float = 0.08,
                       wall_pts: np.ndarray | None = None,
                       ground_y: float | None = None,
                       eaves_y: float | None = None
                       ) -> np.ndarray:
    """去掉正交足迹上细长矩形凸出/凹口，保留较宽的翼和 L 凹角。

    传入 wall_pts 时，凸出/凹口的正面（e1）若有到层顶的中段立面，
    就是真台阶，保留不删（1.1 m 级凸出常与 min_width 同量级）。
    """
    pts = np.asarray(poly, np.float64)
    if len(pts) < 6:
        return pts
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    area0 = max(_poly_area(pts), 1e-6)
    area_cap = min(float(max_area), area0 * float(max_area_frac))
    use_wall = wall_pts is not None and len(np.asarray(wall_pts)) >= 20
    guard = 0
    while len(pts) > 4 and guard < 32:
        guard += 1
        n = len(pts)
        removed = False
        for i in range(n):
            p0, p1, p2, p3 = (pts[i], pts[(i + 1) % n],
                              pts[(i + 2) % n], pts[(i + 3) % n])
            e0, e1, e2 = p1 - p0, p2 - p1, p3 - p2
            if not ((abs(e0[0]) < 1e-6 or abs(e0[1]) < 1e-6) and
                    (abs(e1[0]) < 1e-6 or abs(e1[1]) < 1e-6) and
                    (abs(e2[0]) < 1e-6 or abs(e2[1]) < 1e-6)):
                continue
            # e0 与 e2 应平行且反向（U 形凸出或凹口）
            if abs(float(np.dot(e0, e2))) < 1e-8:
                continue
            if float(np.dot(e0, e2)) > 0:
                continue
            w = float(np.linalg.norm(e1))
            d = min(float(np.linalg.norm(e0)), float(np.linalg.norm(e2)))
            bump_area = w * d
            if w > min_width and not (min(w, d) <= min_width * 1.05 and bump_area <= area_cap):
                continue
            if bump_area > area_cap and min(w, d) > 0.55:
                # 较宽但面积仍大的翼（L）保留
                if w >= min_width and d >= min_width:
                    continue
            # 正面有到层顶的中段立面：真台阶，不是细凸出
            if use_wall and _wall_reaches_eaves(
                    wall_pts, p1, p2, ground_y, eaves_y):
                continue
            trial = np.asarray([pts[j] for j in range(n)
                                if j not in ((i + 1) % n, (i + 2) % n)], np.float64)
            if len(trial) < 4:
                continue
            area1 = _poly_area(trial)
            if abs(area1 - area0) / area0 > 0.12 and bump_area > area_cap:
                continue
            # 删掉 L 的整条臂会大幅改面积，上面已经挡住
            pts = _remove_spikes_and_backtracks(trial)
            area0 = max(_poly_area(pts), 1e-6)
            removed = True
            break
        if not removed:
            break
    return pts


def _pull_edges_to_wall(poly: np.ndarray, wall_pts: np.ndarray,
                        ground_y: float, eaves_y: float, log=None,
                        min_shift: float = 0.35, max_shift: float = 0.95,
                        step: float = 0.10, band: float = 0.20,
                        floor: float = 12.0, cov_min: float = 0.80,
                        keep: float = 0.60,
                        area_min: float = 0.82) -> np.ndarray:
    """把每条正交边从屋面板外沿整边收到托住它的墙线（只做整边平移）。

    窄带断崖定出来的是屋面板外沿（含挑檐），比墙皮外约 0.3–0.8 m。这一步逐边量
    「往里多远才到上层墙」，量到多少收多少（不写死挑檐厚度）：
      * 只平移整条边 → 正交性天然保持，不会长出斜边或梳齿；
      * 上限 max_shift 小于有支撑凸出/退台的进深，凸出正面不会被收到内侧主墙；
      * 判据是「墙沿这条边成片铺开」（沿向 0.5 m 分箱覆盖率 ≥ cov_min），不是
        「线附近有几个点」：整边内收只有在整边都有墙时才成立。否则墙角那一小
        段泄漏过来的十几个点就会把没有墙的边（敞廊、挡土墙侧）也往里收；
      * 位置按「最外一处密度达到该边峰值 keep 倍」取：实心体量点云往里越走越密，
        覆盖率永远到不了 cov_min，所以不会被白白收小；
      * 量到的距离小于 min_shift 的边（本来就贴在墙上）不动；
      * 必须在台阶合并之后调用：收完不要再跑会并级的 `_drop_unsupported_u_jogs`
        / `_collapse_axis_stairs`。
    """
    p = _loop_ring(np.asarray(poly, np.float64))
    n = len(p)
    if n < 4 or wall_pts is None or len(wall_pts) < 60:
        return p
    if not _is_ortho_polygon(p):
        return p
    w = np.asarray(wall_pts, np.float64)
    h = max(float(eaves_y) - float(ground_y), 1.0)
    w = w[(w[:, 1] >= float(ground_y) + 0.45 * h)
          & (w[:, 1] <= float(eaves_y) - 0.15)]
    lo = p.min(axis=0) - 2.5
    hi = p.max(axis=0) + 2.5
    w = w[(w[:, 0] >= lo[0]) & (w[:, 0] <= hi[0])
          & (w[:, 2] >= lo[1]) & (w[:, 2] <= hi[1])]
    if len(w) < 60:
        return p
    if len(w) > 90_000:
        w = w[:: int(np.ceil(len(w) / 90_000.0))]
    wxz = w[:, [0, 2]]

    def _line_stats(a, b) -> tuple[float, float]:
        """这条线与上层墙点的贴合程度：(点的个数, 沿向覆盖率)。

        覆盖率=沿边每 0.5 m 一箱、箱内至少 2 点的箱占比。只有覆盖率高的位置才算
        「墙沿着这条边铺开」，几个墙角泄漏点不能算。
        """
        t = b - a
        ln = float(np.linalg.norm(t))
        if ln < 1.0:
            return 0.0, 0.0
        u = t / ln
        rel = wxz - a
        s = rel @ u
        perp = np.linalg.norm(rel - s[:, None] * u, axis=1)
        on = (s >= -0.15) & (s <= ln + 0.15) & (perp <= float(band))
        n_on = int(on.sum())
        if n_on < 3:
            return float(n_on), 0.0
        nb = max(3, int(np.ceil(ln / 0.50)))
        ss = s[on]
        hit = 0
        for k in range(nb):
            lo, hi = (k / nb) * ln, ((k + 1) / nb) * ln
            if int(((ss >= lo) & (ss < hi + 1e-6)).sum()) >= 2:
                hit += 1
        return float(n_on), float(hit) / float(nb)

    cen = p.mean(axis=0)
    shift: dict[int, tuple[int, float, float]] = {}
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        if abs(a[0] - b[0]) < 1e-6:
            ax = 0
        elif abs(a[1] - b[1]) < 1e-6:
            ax = 1
        else:
            continue
        if abs(b[1 - ax] - a[1 - ax]) < 1.5:
            continue
        p_edge = float(a[ax])
        sgn = 1.0 if p_edge > cen[ax] else -1.0      # 外法向（远离重心）
        n_scan = int(round(float(max_shift) / float(step)))
        stats = []
        for k in range(n_scan + 1):
            q = p_edge - sgn * float(step) * k
            aa = a.copy()
            bb = b.copy()
            aa[ax] = q
            bb[ax] = q
            stats.append(_line_stats(aa, bb))
        if not stats or max(s[0] for s in stats) < float(floor):
            continue
        # 从外沿往里走，第一处「密度到位且整条边都有墙」的位置就是墙线
        best = max(s[0] for s in stats)
        got = None
        for k, (cnt, cov) in enumerate(stats):
            if cnt >= float(keep) * best and cov >= float(cov_min):
                got = float(step) * k
                break
        if got is None or got < float(min_shift):
            continue
        shift[i] = (ax, got, sgn)
    if not shift:
        return p
    q_poly = p.copy()
    for i, (ax, d, sgn) in shift.items():
        val = float(p[i, ax]) - float(sgn) * float(d)
        q_poly[i, ax] = val
        q_poly[(i + 1) % n, ax] = val
    q_poly = _loop_ring(q_poly)
    if (len(q_poly) < 4 or _poly_self_intersects(q_poly)
            or not _is_ortho_polygon(q_poly)
            or _poly_area(q_poly) >= _poly_area(p) - 0.5
            or _poly_area(q_poly) < float(area_min) * _poly_area(p)):
        return p
    if log is not None:
        _log(log, "LOD2：" + _poly_trace_str(
            f"整边收到墙皮（{len(shift)} 条边）", q_poly))
    return q_poly


def _bay_return_strength(pts_xz: np.ndarray, coord: float, axis: int,
                         span: tuple[float, float], half: float = 0.12) -> int:
    """「axis 固定为 coord、另一轴落在 span 内」这条短墙线 ±half 带内的点数。"""
    lo, hi = float(span[0]), float(span[1])
    if axis == 0:
        m = ((np.abs(pts_xz[:, 0] - float(coord)) <= half)
             & (pts_xz[:, 1] >= lo) & (pts_xz[:, 1] <= hi))
    else:
        m = ((np.abs(pts_xz[:, 1] - float(coord)) <= half)
             & (pts_xz[:, 0] >= lo) & (pts_xz[:, 0] <= hi))
    return int(m.sum())


def _align_opposing_bay_returns(poly: np.ndarray, wall_pts: np.ndarray,
                                ground_y: float, eaves_y: float, log=None,
                                short_max: float = 2.2, pair_max: float = 2.0,
                                search: float = 1.2, min_shift: float = 0.25,
                                min_abs: int = 2000) -> np.ndarray:
    """南北相对开间的短回墙：共用同一个 x/z，以墙证据更强的一处为准。

    凸出/凹进的短回墙（≤short_max）在整边内收那一步被跳过（太短、量不准），
    位置常来自板/台阶外沿。这里只在**成对**的回墙之间对齐：同一条轴、分居建筑
    两侧、跨度也分居两侧、位置相差 ≤pair_max。对每一对，在「两处当前位置 + 各自
    ±search 内墙线最密处」里挑墙证据最强的一个坐标，两侧回墙都用它。

    只有正交足迹、移动后仍正交且不自交、面积不明显缩小才采纳；找不到明显强于
    背景的墙线（<min_abs）就不动。不写死朝向/坐标/边号。
    """
    p = _loop_ring(np.asarray(poly, np.float64))
    n = len(p)
    if n < 8 or wall_pts is None or len(wall_pts) < 300:
        return p
    if not _is_ortho_polygon(p):
        return p
    w = np.asarray(wall_pts, np.float64)
    h = max(float(eaves_y) - float(ground_y), 1.0)
    w = w[(w[:, 1] >= float(ground_y) + 0.45 * h)
          & (w[:, 1] <= float(eaves_y) - 0.15)]
    if len(w) < 300:
        return p
    wxz = w[:, [0, 2]]
    cen = p.mean(axis=0)

    heads: list[dict] = []
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        if abs(a[0] - b[0]) < 1e-6:
            ax = 0
        elif abs(a[1] - b[1]) < 1e-6:
            ax = 1
        else:
            continue
        ln = abs(float(b[1 - ax]) - float(a[1 - ax]))
        if not (0.4 <= ln <= float(short_max)):
            continue
        pa, nb_ = p[(i - 1) % n], p[(i + 2) % n]
        if (abs(float(pa[ax]) - float(a[ax])) < 1e-6
                or abs(float(nb_[ax]) - float(b[ax])) < 1e-6):
            continue                       # 邻边不是垂直的长墙 → 不是回墙
        coord = float(a[ax])
        span = (min(float(a[1 - ax]), float(b[1 - ax])),
                max(float(a[1 - ax]), float(b[1 - ax])))
        mid_other = 0.5 * (span[0] + span[1])
        heads.append({
            "i": i, "ax": ax, "coord": coord, "span": span, "len": ln,
            "side": 1.0 if coord >= float(cen[ax]) else -1.0,
            "other": 1.0 if mid_other >= float(cen[1 - ax]) else -1.0,
        })
    if len(heads) < 2:
        return p

    pairs: list[tuple[dict, dict]] = []
    used: set[int] = set()
    for ia, A in enumerate(heads):
        if ia in used:
            continue
        for ib in range(ia + 1, len(heads)):
            if ib in used:
                continue
            B = heads[ib]
            # 同一条轴、跨度分居建筑两侧（南北相对）；朝向在这条轴上本来相同，不据此排除
            if int(B["ax"]) != int(A["ax"]) or B["other"] == A["other"]:
                continue
            if abs(float(B["coord"]) - float(A["coord"])) > float(pair_max):
                continue
            if abs(float(B["len"]) - float(A["len"])) > 1.2:
                continue
            pairs.append((A, B))
            used.add(ia)
            used.add(ib)
            break
    if not pairs:
        return p

    moves: dict[int, float] = {}
    for A, B in pairs:
        ax = int(A["ax"])
        cands = {round(float(A["coord"]), 2), round(float(B["coord"]), 2)}
        for hd in (A, B):
            best_c, best_s = float(hd["coord"]), 0
            for k in np.arange(-float(search), float(search) + 1e-9, 0.05):
                c = round(float(hd["coord"]) + float(k), 2)
                sv = _bay_return_strength(wxz, c, ax, hd["span"])
                if sv > best_s:
                    best_c, best_s = c, sv
            cands.add(best_c)
        best = (None, -1)
        for c in cands:
            sA = _bay_return_strength(wxz, c, ax, A["span"])
            sB = _bay_return_strength(wxz, c, ax, B["span"])
            score = max(sA, sB)          # 至少一侧得是真墙
            if score > best[1]:
                best = (c, score)
        c, score = best
        if c is None or score < int(min_abs):
            continue
        for hd in (A, B):
            if abs(float(c) - float(hd["coord"])) >= float(min_shift):
                moves[int(hd["i"])] = float(c)

    if not moves:
        return p
    q = p.copy()
    for i, c in moves.items():
        ax = 0 if abs(p[i, 0] - p[(i + 1) % n, 0]) < 1e-6 else 1
        q[i, ax] = c
        q[(i + 1) % n, ax] = c
    q = _loop_ring(q)
    if len(q) < 4 or not _is_ortho_polygon(q):
        return p
    if _poly_self_intersects(q) or _poly_area(q) < _poly_area(p) * 0.80:
        return p
    if log is not None:
        _log(log, "LOD2：" + _poly_trace_str(
            f"南北回墙共用墙线（{len(moves)} 条）", q))
    return q


def _band_vertical_spread(pts: np.ndarray, coord: float, axis: int,
                          span: tuple[float, float], ground_y: float,
                          eaves_y: float, half: float = 0.12,
                          nband: int = 10) -> tuple[int, float]:
    """一条候选墙线的点数与「竖向铺开程度」。

    真墙的点沿高度铺开；挑板/线脚/女儿墙压顶的点挤在一条高度带里。
    spread = 1 - 最密一档占比（0.9 以上是墙，0.2 以下基本是水平板）。
    """
    lo, hi = float(span[0]), float(span[1])
    pts = np.asarray(pts, np.float64)
    if pts.shape[1] < 3:
        return 0, 0.0
    # pts 是 (x, y, z)：平面内两个坐标是第 0/2 列，高度是第 1 列
    if axis == 0:                      # 墙线 x=coord，沿 z 展开
        m = ((np.abs(pts[:, 0] - float(coord)) <= half)
             & (pts[:, 2] >= lo) & (pts[:, 2] <= hi))
    else:                              # 墙线 z=coord，沿 x 展开
        m = ((np.abs(pts[:, 2] - float(coord)) <= half)
             & (pts[:, 0] >= lo) & (pts[:, 0] <= hi))
    sel = pts[m]
    if len(sel) < 20:
        return int(len(sel)), 0.0
    h = max(float(eaves_y) - float(ground_y), 1.0)
    rel = (sel[:, 1] - float(ground_y)) / h
    hist, _ = np.histogram(rel, bins=np.linspace(0.0, 1.0, int(nband) + 1))
    top = float(hist.max()) / float(max(len(sel), 1))
    # 中段高度（0.45h..h-0.15）的点数：竖向墙面才有，挑板/檐口/地面不算
    mid = (rel >= 0.45) & (rel <= 0.85)
    return int(mid.sum()), float(1.0 - top)


def _align_facade_mirrors(poly: np.ndarray, wall_pts: np.ndarray,
                          ground_y: float, eaves_y: float, log=None,
                          short_max: float = 2.4, search: float = 3.0,
                          min_abs: int = 2000, mirror_tol: float = 0.35,
                          depth_tol: float = 0.15,
                          depth_win: float = 0.35,
                          min_shift: float = 0.20) -> np.ndarray:
    """同一立面上成对的短回墙/退台前墙：按镜像与墙证据对齐。

    只处理同一立面（跨度在同侧）、分居中线两侧、镜像可对上的成对边：
      · 短回墙：两侧 ±search 内都要有强竖墙线（≥min_abs 且竖向铺开），
        且两条线互为镜像（|mirror(c1)-c2| ≤ mirror_tol）才一起落边 ——
        缺一侧证据就不动（北凸出这种只有单侧有点的情况不会被拖走）。
      · 退台前墙：一对镜像前墙深度差 >depth_tol 时，把「点挤在一条高度带里」
        （挑板/线脚）或点明显更稀的那一侧，收到强侧的最佳深度（±depth_win 内取
        竖向铺开最好的一档），两侧共用，左右深度一致。
    不写死坐标/边号/朝向。
    """
    p = _loop_ring(np.asarray(poly, np.float64))
    n = len(p)
    if n < 8 or wall_pts is None or len(wall_pts) < 300:
        return p
    if not _is_ortho_polygon(p):
        return p
    w = np.asarray(wall_pts, np.float64)
    w = w[(w[:, 1] >= float(ground_y) + 0.04)
          & (w[:, 1] <= float(eaves_y) - 0.05)]
    if len(w) < 300:
        return p
    # 对称中线用包围盒中心：顶点密度不均（凹角处顶点成对）会把顶点均值带偏
    cen = (p.min(axis=0) + p.max(axis=0)) * 0.5

    def _mirror(v: float, axis: int) -> float:
        return 2.0 * float(cen[axis]) - float(v)

    for coord_axis in (0, 1):
        span_axis = 1 - coord_axis
        # --- a) 短回墙（coord_axis 固定、跨度在 span_axis） ---
        heads = []
        for i in range(n):
            a, b = p[i], p[(i + 1) % n]
            if abs(a[coord_axis] - b[coord_axis]) > 1e-6:
                continue
            if abs(a[span_axis] - b[span_axis]) < 1e-6:
                continue
            ln = abs(float(b[span_axis]) - float(a[span_axis]))
            if not (0.4 <= ln <= float(short_max)):
                continue
            pa, nb_ = p[(i - 1) % n], p[(i + 2) % n]
            if (abs(float(pa[coord_axis]) - float(a[coord_axis])) < 1e-6
                    or abs(float(nb_[coord_axis]) - float(b[coord_axis])) < 1e-6):
                continue
            span = (min(float(a[span_axis]), float(b[span_axis])),
                    max(float(a[span_axis]), float(b[span_axis])))
            heads.append({"i": i, "coord": float(a[coord_axis]), "span": span,
                          "len": ln,
                          "side": 1.0 if 0.5 * (span[0] + span[1]) >= float(cen[span_axis])
                          else -1.0})
        used: set[int] = set()
        moves_r: dict[int, float] = {}
        for ia, A in enumerate(heads):
            if ia in used:
                continue
            # 候选：同一立面（跨度同侧）、在 coord 轴的另一侧、长度相近；
            # 位置不要求已经镜像（那正是要修的），由找到的两条墙线互相镜像来验收
            cands_b = []
            for ib, B in enumerate(heads):
                if ib == ia:
                    continue
                if B["side"] != A["side"]:
                    continue
                if (float(A["coord"]) - float(cen[coord_axis])) * \
                   (float(B["coord"]) - float(cen[coord_axis])) >= 0:
                    continue                       # 必须分居中线两侧
                dlen = abs(float(B["len"]) - float(A["len"]))
                if dlen > 1.2:
                    continue
                cands_b.append((dlen, ib))
            cands_b.sort()
            for _dlen, ib in cands_b:
                if ib in used:
                    continue
                B = heads[ib]
                best = []
                for hd in (A, B):
                    bc, bs = float(hd["coord"]), 0
                    for k in np.arange(-float(search), float(search) + 1e-9, 0.05):
                        c = round(float(hd["coord"]) + float(k), 2)
                        cnt, sp = _band_vertical_spread(
                            w, c, coord_axis, hd["span"], ground_y, eaves_y)
                        if sp >= 0.45 and cnt > bs:
                            bc, bs = c, cnt
                    if bs < int(min_abs):
                        best = []
                        break
                    best.append(bc)
                if len(best) != 2:
                    continue
                cA, cB = best
                if abs(_mirror(cA, coord_axis) - cB) > float(mirror_tol):
                    continue                       # 两条线互不镜像 → 这对不采纳
                used.add(ia)
                used.add(ib)
                for hd, c in ((A, cA), (B, cB)):
                    if abs(c - float(hd["coord"])) >= float(min_shift):
                        moves_r[int(hd["i"])] = c
                break
        if moves_r:
            q = p.copy()
            for i, c in moves_r.items():
                q[i, coord_axis] = c
                q[(i + 1) % n, coord_axis] = c
            q = _loop_ring(q)
            if (len(q) >= 4 and _is_ortho_polygon(q)
                    and not _poly_self_intersects(q)
                    and _poly_area(q) >= _poly_area(p) * 0.80):
                p = q
                if log is not None:
                    _log(log, "LOD2：" + _poly_trace_str(
                        f"同立面回墙镜像落边（{len(moves_r)} 条）", p))

        # --- b) 退台前墙深度（span_axis 固定、跨度在 coord_axis） ---
        heads2 = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            if abs(a[span_axis] - b[span_axis]) > 1e-6:
                continue
            if abs(a[coord_axis] - b[coord_axis]) < 1e-6:
                continue
            ln = abs(float(b[coord_axis]) - float(a[coord_axis]))
            if ln < 2.0:
                continue
            span = (min(float(a[coord_axis]), float(b[coord_axis])),
                    max(float(a[coord_axis]), float(b[coord_axis])))
            heads2.append({"i": i, "depth": float(a[span_axis]), "span": span,
                           "len": ln,
                           "mid": 0.5 * (span[0] + span[1]),
                           # 前后（南/北）由进深决定，不是由横向中心决定
                           "side": 1.0 if float(a[span_axis]) >= float(cen[span_axis])
                           else -1.0})
        used2: set[int] = set()
        moves_d: dict[int, float] = {}
        for ia, A in enumerate(heads2):
            if ia in used2:
                continue
            cands_b = []
            for ib, B in enumerate(heads2):
                if ib == ia:
                    continue
                if B["side"] != A["side"]:
                    continue
                if (float(A["mid"]) - float(cen[coord_axis])) * \
                   (float(B["mid"]) - float(cen[coord_axis])) >= 0:
                    continue                       # 必须分居中线两侧
                if abs(float(B["len"]) - float(A["len"])) > 1.0:
                    continue
                if abs(float(B["depth"]) - float(A["depth"])) > 1.2:
                    continue                       # 退台进深应相近（差太多不是一对）
                cands_b.append((abs(_mirror(float(A["mid"]), coord_axis) - float(B["mid"])), ib))
            if not cands_b:
                continue
            cands_b.sort()
            _md, ib = cands_b[0]
            B = heads2[ib]
            used2.add(ia)
            used2.add(ib)
            if abs(float(B["depth"]) - float(A["depth"])) < float(depth_tol):
                continue
            sA = _band_vertical_spread(w, A["depth"], span_axis, A["span"],
                                       ground_y, eaves_y)
            sB = _band_vertical_spread(w, B["depth"], span_axis, B["span"],
                                       ground_y, eaves_y)
            strong, weak = (A, B) if (sA[1], sA[0]) >= (sB[1], sB[0]) else (B, A)
            sw = sA if weak is A else sB
            ss = sA if strong is A else sB
            weak_ok = (sw[1] < 0.45) or (sw[0] < 0.25 * max(ss[0], 1))
            if not weak_ok or ss[1] < 0.45:
                continue
            # 目标深度取「两侧加起来证据最强」的一档：只按强侧单边挑，
            # 会把弱侧拖过它自己的墙线（弱侧本来就在真墙附近时也会被拖）。
            # 两侧都要立得住（铺开 ≥0.45），再比合并点数。
            target, bscore = float(strong["depth"]), -1.0
            for k in np.arange(-float(depth_win), float(depth_win) + 1e-9, 0.05):
                c = round(float(strong["depth"]) + float(k), 2)
                cA, spA = _band_vertical_spread(w, c, span_axis, A["span"],
                                                ground_y, eaves_y)
                cB, spB = _band_vertical_spread(w, c, span_axis, B["span"],
                                                ground_y, eaves_y)
                if spA < 0.45 or spB < 0.45:
                    continue
                sc_ = float(cA + cB) * min(spA, spB)
                if sc_ > bscore + 1e-6:
                    bscore, target = sc_, c
            if bscore < 0:
                continue
            for hd in (A, B):
                if abs(target - float(hd["depth"])) >= float(depth_tol):
                    moves_d[int(hd["i"])] = target
        if moves_d:
            q = p.copy()
            for i, c in moves_d.items():
                q[i, span_axis] = c
                q[(i + 1) % len(q)] [span_axis] = c
            q = _loop_ring(q)
            if (len(q) >= 4 and _is_ortho_polygon(q)
                    and not _poly_self_intersects(q)
                    and _poly_area(q) >= _poly_area(p) * 0.80):
                p = q
                if log is not None:
                    _log(log, "LOD2：" + _poly_trace_str(
                        f"同立面退台前墙共深度（{len(moves_d)} 条）", p))
    return p


def _line_support_map(pts: np.ndarray, axis: int, d_lo: float, d_hi: float,
                      u_lo: float, u_hi: float,
                      ground_y: float, eaves_y: float,
                      d_step: float = 0.05, u_step: float = 0.25,
                      half: float = 0.22, min_cnt: int = 16,
                      max_sd: float = 0.13, min_bands: int = 3,
                      mid_lo: float = 0.22, mid_hi: float = 0.92):
    """立面外侧「深度 × 沿面」的墙面支撑图。

    一个位置算有墙，要同时满足三条，单看点数会被树/台地/铺装骗过去：
      · 中段高度（0.22h..0.92h）里有足够的点；
      · 这些点沿**深度**很薄（标准差 ≤ max_sd）—— 墙面是竖直薄片，
        树冠/台阶/铺地是立体的；
      · 高度方向上分段铺开（4 段里至少 min_bands 段有点）—— 挑板/线脚
        挤在一条高度带里，不算墙面。
    返回 (u 边界, 深度中心, ok[深度, 沿面])。
    """
    pts = np.asarray(pts, np.float64)
    ci = 0 if int(axis) == 0 else 2
    si = 2 if int(axis) == 0 else 0
    h = max(float(eaves_y) - float(ground_y), 1.0)
    rel = (pts[:, 1] - float(ground_y)) / h
    lo, hi = min(float(d_lo), float(d_hi)), max(float(d_lo), float(d_hi))
    ulo, uhi = min(float(u_lo), float(u_hi)), max(float(u_lo), float(u_hi))
    m = ((rel >= mid_lo) & (rel <= mid_hi + 1e-9)
         & (pts[:, ci] >= lo - half) & (pts[:, ci] <= hi + half)
         & (pts[:, si] >= ulo) & (pts[:, si] <= uhi))
    s = pts[m]
    rel = rel[m]
    nd = max(1, int(round((hi - lo) / float(d_step))))
    nu = max(1, int(round((uhi - ulo) / float(u_step))))
    us = np.linspace(ulo, uhi, nu + 1)
    dep = 0.5 * (np.linspace(lo, hi, nd + 1)[:-1] + np.linspace(lo, hi, nd + 1)[1:])
    if len(s) < 40:
        return us, dep, np.zeros((nd, nu), bool)
    di = np.clip(((s[:, ci] - lo) / (hi - lo + 1e-9) * nd).astype(int), 0, nd - 1)
    ui = np.clip(((s[:, si] - ulo) / (uhi - ulo + 1e-9) * nu).astype(int), 0, nu - 1)
    bi = np.clip(((rel - mid_lo) / max(mid_hi - mid_lo, 1e-9) * 4).astype(int), 0, 3)
    flat = (di * nu + ui) * 4 + bi
    tot = nd * nu * 4
    cnt = np.bincount(flat, minlength=tot).reshape(nd, nu, 4).astype(np.float64)
    sumd = np.bincount(flat, weights=s[:, ci], minlength=tot).reshape(nd, nu, 4)
    sumd2 = np.bincount(flat, weights=s[:, ci] ** 2, minlength=tot).reshape(nd, nu, 4)
    n_tot = cnt.sum(axis=2)
    safe = np.maximum(n_tot, 1.0)
    mean = sumd.sum(axis=2) / safe
    var = np.maximum(sumd2.sum(axis=2) / safe - mean ** 2, 0.0)
    sd = np.sqrt(var)
    bands = (cnt > 1).sum(axis=2)
    ok = (n_tot >= float(min_cnt)) & (sd <= float(max_sd)) & (bands >= int(min_bands))
    return us, dep, ok


def _drop_collinear_vertices(poly: np.ndarray) -> np.ndarray:
    """去掉共线的中间顶点（插入退台后相邻同深的两段前墙并成一条）。"""
    p = _loop_ring(np.asarray(poly, np.float64))
    if len(p) < 4:
        return p
    out = []
    n = len(p)
    for i in range(n):
        a, b, c = p[(i - 1) % n], p[i], p[(i + 1) % n]
        ab, bc = b - a, c - b
        if abs(ab[0] * bc[1] - ab[1] * bc[0]) < 1e-6 and float(np.dot(ab, bc)) > 0:
            continue
        out.append(b)
    arr = np.asarray(out, np.float64)
    return arr if len(arr) >= 3 else p


def _profile_segments(ucen: np.ndarray, prof: np.ndarray,
                      tol: float = 0.20, run_min: float = 1.4,
                      u_step: float = 0.25) -> list:
    """把「每个位置的外墙深度」压成若干段：深度相近且位置连续。"""
    if len(ucen) == 0:
        return []
    idx = [k for k in range(len(ucen)) if np.isfinite(prof[k])]
    if not idx:
        return []
    raw = []
    cur = [idx[0], idx[0], [float(prof[idx[0]])]]
    for k in idx[1:]:
        if k != cur[1] + 1:
            raw.append(cur)
            cur = [k, k, [float(prof[k])]]
            continue
        med = float(np.median(cur[2]))
        if abs(float(prof[k]) - med) <= float(tol):
            cur[1] = k
            cur[2].append(float(prof[k]))
        else:
            raw.append(cur)
            cur = [k, k, [float(prof[k])]]
    raw.append(cur)
    segs = []
    for sg in raw:
        if (sg[1] - sg[0] + 1) * float(u_step) < float(run_min):
            continue                   # 太短的一段是噪声/窗间墙，不据此改轮廓
        segs.append([float(ucen[sg[0]] - 0.5 * u_step),
                     float(ucen[sg[1]] + 0.5 * u_step),
                     float(np.median(sg[2]))])
    if not segs:
        return []
    for k in range(len(segs) - 1):      # 空洞按中点分给两侧
        bnd = 0.5 * (segs[k][1] + segs[k + 1][0])
        segs[k][1] = bnd
        segs[k + 1][0] = bnd
    return segs


def _facade_profile(wall_pts: np.ndarray, axis: int, u0: float, u1: float,
                    d0: float, bay_max: float, ground_y: float,
                    eaves_y: float, u_step: float = 0.25):
    """沿一条外墙边逐位置取「离现位置最近、且确实有墙面支撑」的深度。"""
    ulo, uhi = min(float(u0), float(u1)), max(float(u0), float(u1))
    us, dep, ok = _line_support_map(
        wall_pts, axis, d0 - float(bay_max), d0 + float(bay_max),
        ulo - u_step, uhi + u_step, ground_y, eaves_y, u_step=u_step)
    if len(dep) == 0 or ok.size == 0:
        return None, None
    ucen = 0.5 * (us[:-1] + us[1:])
    prof = np.full(len(ucen), np.nan)
    for k in range(len(ucen)):
        col = np.flatnonzero(ok[:, k])
        if len(col) == 0:
            continue
        j = col[int(np.argmin(np.abs(dep[col] - d0)))]
        prof[k] = float(dep[j])
    return ucen, prof


def _dedup_ring(poly: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """去掉环上相邻的重复点（重建台阶时两段深度相同会插出零长边）。"""
    p = _loop_ring(np.asarray(poly, np.float64))
    out = []
    for pt in p:
        if out and float(np.linalg.norm(pt - out[-1])) <= float(eps):
            continue
        out.append(pt)
    if len(out) > 1 and float(np.linalg.norm(out[0] - out[-1])) <= float(eps):
        out.pop()
    arr = np.asarray(out, np.float64)
    if len(arr) < 4:
        return arr
    return _drop_collinear_vertices(arr)


def _merge_shallow_front_steps(poly: np.ndarray, tol: float = 0.15
                               ) -> np.ndarray:
    """相邻同轴前墙差 ≤ tol 时并成一段：不留 3–5 cm 的假缝/假回墙。"""
    p = _loop_ring(np.asarray(poly, np.float64))
    guard = 0
    while len(p) > 4 and guard < 12:
        guard += 1
        n = len(p)
        hit = None
        for i in range(n):
            a, b = p[i], p[(i + 1) % n]
            ln = float(np.linalg.norm(b - a))
            if ln > float(tol) or ln < 0.02:
                continue
            size = np.abs(b - a)
            if min(float(size[0]), float(size[1])) > 1e-6:
                continue               # 不是正交的短边
            ax = 0 if abs(size[0]) > 1e-6 else 1
            if abs(float(a[ax]) - float(b[ax])) > float(tol):
                continue               # 真的台阶/回墙，不是假缝
            hit = (i, ax)
            break
        if hit is None:
            break
        i, ax = hit
        j = (i + 1) % n
        prev_d = float(p[i][ax])
        next_d = float(p[j][ax])
        target = prev_d if abs(prev_d) >= abs(next_d) else next_d
        q = p.copy()
        q[i, ax] = target
        q[j, ax] = target
        q = _drop_collinear_vertices(q)
        if len(q) < 4 or _poly_self_intersects(q):
            break
        p = q
    return p


def _front_depth_beyond(p: np.ndarray, idx: int, axis: int) -> float | None:
    """跨过 idx 处的短回墙，那条**平行**前墙的深度（用来两端取齐）。"""
    n = len(p)
    for a_i, b_i in (((idx - 2) % n, (idx - 1) % n),
                     ((idx + 1) % n, (idx + 2) % n)):
        a, b = p[a_i], p[b_i]
        if abs(float(a[axis]) - float(b[axis])) <= 1e-6:
            return float(a[axis])
    return None


def _snap_shallow_front_steps(poly: np.ndarray, wall_pts: np.ndarray,
                              ground_y: float, eaves_y: float, log=None,
                              near_pts: np.ndarray | None = None,
                              d_lo: float = 0.15, d_hi: float = 0.60,
                              jog_max: float = 0.70, min_cover: float = 0.75,
                              u_step: float = 0.25,
                              max_apply: int = 3) -> np.ndarray:
    """相邻两段前墙只差一点点（d_lo..d_hi，中间夹一小段回墙）时，按点云收齐。

    粗轮廓和逐边内收都会留下这种「浅台阶」：同一堵墙上出现 3–5 dm 的错台，
    实际是一段假退台。两段前墙各取自己的深度时谁也说不准哪段对，这里在
    **两段合起来的跨度**上量实测墙线，覆盖最好的那一档即两段共用（多出来的
    那几厘米回墙随之消失）。差得更多（真的台阶/深层退台）不动。
    """
    p = _loop_ring(np.asarray(poly, np.float64))
    if len(p) < 4 or wall_pts is None or len(wall_pts) < 300:
        return p
    if not _is_ortho_polygon(p):
        return p
    src = np.asarray(wall_pts if near_pts is None else near_pts, np.float64)
    w = src[(src[:, 1] >= float(ground_y) + 0.05)
            & (src[:, 1] <= float(eaves_y) - 0.05)]
    if len(w) < 300:
        return p

    for _ in range(int(max_apply)):
        n = len(p)
        best = None
        for j in range(n):
            a, b = p[j], p[(j + 1) % n]
            jog = float(np.linalg.norm(b - a))
            if jog < float(d_lo) or jog > float(jog_max):
                continue
            size = np.abs(b - a)
            if min(float(size[0]), float(size[1])) > 1e-6:
                continue                       # 斜边，不管
            axis = 0 if abs(size[0]) > 1e-6 else 1
            span_axis = 1 - axis
            e1a, e1b = p[(j - 1) % n], p[j]
            e2a, e2b = p[(j + 1) % n], p[(j + 2) % n]
            if (abs(float(e1a[axis]) - float(e1b[axis])) > 1e-6
                    or abs(float(e2a[axis]) - float(e2b[axis])) > 1e-6):
                continue
            d1, d2 = float(e1a[axis]), float(e2a[axis])
            dd = abs(d1 - d2)
            if dd < float(d_lo) or dd > float(d_hi):
                continue
            a1, b1 = sorted((float(e1a[span_axis]), float(e1b[span_axis])))
            a2, b2 = sorted((float(e2a[span_axis]), float(e2b[span_axis])))
            # 必须是**首尾相接**的两段前墙；一块窄凸出的两侧（跨度重叠）不算
            if not (abs(b1 - a2) <= 0.25 or abs(b2 - a1) <= 0.25):
                continue
            s_lo = min(a1, a2)
            s_hi = max(b1, b2)
            if s_hi - s_lo < 1.2:
                continue
            us, dep, ok = _line_support_map(
                w, axis, min(d1, d2) - 0.30, max(d1, d2) + 0.30,
                s_lo - u_step, s_hi + u_step, ground_y, eaves_y,
                u_step=u_step)
            if len(dep) == 0:
                continue
            cover = ok.mean(axis=1) if ok.size else np.zeros(0)
            if cover.size == 0:
                continue
            k = int(np.argmax(cover))
            if float(cover[k]) < float(min_cover):
                continue
            target = float(dep[k])
            if abs(target - d1) < 0.05 and abs(target - d2) < 0.05:
                continue
            score = (s_hi - s_lo) * dd
            if best is None or score > best[0] + 1e-9:
                best = (score, j, (j - 1) % n, j, (j + 1) % n,
                        (j + 2) % n, axis, target, d1, d2)
        if best is None:
            break
        _sc, _j, i1, i2, i3, i4, axis, target, d1, d2 = best
        q = p.copy()
        for idx in (i1, i2, i3, i4):
            q[idx, axis] = target
        q = _dedup_ring(_drop_collinear_vertices(q))
        if (len(q) < 4 or _poly_self_intersects(q)
                or not _is_ortho_polygon(q)
                or len(_remove_spikes_and_backtracks(q)) != len(q)
                or _poly_area(q) < _poly_area(p) * 0.90):
            break
        if log is not None:
            _log(log, "LOD2：" + _poly_trace_str(
                f"假退台收到实测深度（{d1:.2f}/{d2:.2f} → {target:.2f}）", q))
        p = q
    return p


def _snap_facade_profile(poly: np.ndarray, wall_pts: np.ndarray,
                         ground_y: float, eaves_y: float, log=None,
                         near_pts: np.ndarray | None = None,
                         bay_max: float = 1.2, run_min: float = 1.4,
                         step_min: float = 0.30, edge_min: float = 3.2,
                         short_max: float = 4.0, u_step: float = 0.25,
                         max_apply: int = 4) -> np.ndarray:
    """按点云剖面重排外墙台阶：把被压平的中层前墙/退台放回去。

    粗轮廓常把「外墙—两侧同深的中层前墙—中间更深的凸出」压成一条直线，
    或压成一个折中的深度；之后再怎么对齐回墙也找不回来（前墙不在多边形里）。
    这里对每条较长的外墙边，沿边逐位置取「离现位置最近、且确有墙面支撑」的
    深度并压成若干段：
      · 出现两段以上、相邻深度差 ≥step_min、各自连续 ≥run_min 才重建；
        台阶位置 = 前墙在点云里实际终止处，深度 = 实测墙线；
      · 整条边一起偏内/偏外（单段）不动 —— 那是另一类问题；
      · 短边（≤short_max，明显是一段回墙/假退台前墙）允许单段整条收到实测
        深度（差 ≥step_min），把假退台的深度收回点云。
    不写死坐标/边号/朝向。
    """
    p = _loop_ring(np.asarray(poly, np.float64))
    if len(p) < 4 or wall_pts is None or len(wall_pts) < 300:
        return p
    if not _is_ortho_polygon(p):
        return p
    # 足迹内的点（wall_pts）只覆盖粗轮廓以内；中层前墙被裁掉时正好落在它
    # 外面，所以这一步允许用「足迹外一圈」的点做证据（调用方给 near_pts）。
    src = np.asarray(wall_pts if near_pts is None else near_pts, np.float64)
    w = src[(src[:, 1] >= float(ground_y) + 0.05)
            & (src[:, 1] <= float(eaves_y) - 0.05)]
    if len(w) < 300:
        return p

    for _ in range(int(max_apply)):
        best = None
        n = len(p)
        for axis in (0, 1):
            span_axis = 1 - axis
            for i in range(n):
                a, b = p[i], p[(i + 1) % n]
                if abs(float(a[axis]) - float(b[axis])) > 1e-6:
                    continue
                u_a, u_b = float(a[span_axis]), float(b[span_axis])
                ln = abs(u_b - u_a)
                if ln < 1.6:
                    continue
                d0 = float(a[axis])
                ulo, uhi = min(u_a, u_b), max(u_a, u_b)
                ucen, prof = _facade_profile(
                    w, axis, ulo, uhi, d0, bay_max, ground_y, eaves_y,
                    u_step=u_step)
                if ucen is None:
                    continue
                segs = _profile_segments(ucen, prof, run_min=run_min,
                                         u_step=u_step)
                if not segs:
                    continue
                segs = [[max(sg[0], ulo), min(sg[1], uhi), sg[2]] for sg in segs]
                segs = [sg for sg in segs if sg[1] - sg[0] >= 0.5 * run_min]
                cover = sum(max(0.0, sg[1] - sg[0]) for sg in segs)
                if not segs or cover < 0.60 * ln:
                    # 逐位置"最近的一档"容易被中间一小块（台阶/挑檐）带偏，
                    # 导致这条边上没有一段足够长。退回看"哪一档在这条边上
                    # 最连续"：只用于短边（下面单段分支会再卡一次长度）。
                    us2, dep2, ok2 = _line_support_map(
                        w, axis, d0 - float(bay_max), d0 + float(bay_max),
                        ulo - u_step, uhi + u_step, ground_y, eaves_y,
                        u_step=u_step)
                    if ok2.size == 0:
                        continue
                    cov = ok2.mean(axis=1)
                    k2 = int(np.argmax(cov))
                    if float(cov[k2]) < 0.70:
                        continue
                    segs = [[ulo, uhi, float(dep2[k2])]]
                    cover = ln
                if len(segs) < 2:
                    # 只有一档：整条边一起偏内/偏外。长边不动（那是另一类问题），
                    # 短边（一段回墙/假退台前墙）收到实测深度
                    d_only = float(segs[0][2])
                    if (ln <= float(short_max) and ln >= float(edge_min) * 0.5
                            and abs(d_only - d0) >= float(step_min)):
                        score = ln * abs(d_only - d0)
                        if best is None or score > best[0] + 1e-9:
                            best = (score, i, axis, span_axis, d0,
                                    [[ulo, uhi, d_only]])
                    continue
                if ln < float(edge_min):
                    continue               # 多段重建只对较长的外墙边做
                merged = [list(segs[0])]
                for sg in segs[1:]:
                    if abs(float(sg[2]) - float(merged[-1][2])) < float(step_min):
                        merged[-1][1] = sg[1]
                    else:
                        merged.append(list(sg))
                if len(merged) < 2:
                    continue
                if max(abs(float(sg[2]) - d0) for sg in merged) < float(step_min):
                    continue               # 台阶都在误差以内，等于没改
                score = sum((sg[1] - sg[0]) * abs(float(sg[2]) - d0)
                            for sg in merged)
                if best is None or score > best[0] + 1e-9:
                    best = (score, i, axis, span_axis, d0, merged)
        if best is None:
            break
        _sc, i, axis, span_axis, d0, segs = best
        # 两端若与已有前墙接上，深度取已有那条：同一立面两侧同深，不留假缝
        n_i = len(p)
        j_i = (i + 1) % n_i
        u_left, u_right = (float(p[i][span_axis]), float(p[j_i][span_axis]))
        v_lo = i if u_left <= u_right else j_i          # 最小 u 那一端的顶点
        v_hi = j_i if u_left <= u_right else i
        ends = ((0, v_lo), (len(segs) - 1, v_hi))
        for si, vi in ends:
            d_adj = _front_depth_beyond(p, vi, axis)
            if d_adj is not None and abs(d_adj - float(segs[si][2])) <= 0.20:
                segs[si][2] = d_adj
        q = _apply_profile_steps(p, i, axis, span_axis, segs)
        if q is None:
            break
        q = _dedup_ring(_drop_collinear_vertices(q))
        if (len(q) < 4 or _poly_self_intersects(q)
                or not _is_ortho_polygon(q)
                or len(_remove_spikes_and_backtracks(q)) != len(q)
                or _poly_area(q) < _poly_area(p) * 0.85
                or _poly_area(q) > _poly_area(p) * 1.20):
            break
        if log is not None:
            _log(log, "LOD2：" + _poly_trace_str(
                "外墙台阶按点云剖面重排（" + "、".join(
                    f"{sg[0]:.2f}..{sg[1]:.2f}@{sg[2]:.2f}" for sg in segs)
                + f"，原 {d0:.2f}）", q))
        if len(segs) == 2:
            q = _snap_opposite_return(q, axis, segs, w, ground_y, eaves_y,
                                      bay_max, step_min, u_step, log)
        p = q
    return p


def _snap_opposite_return(poly, axis, segs, points, ground, eaves,
                          radius, step_min, u_step, log):
    """Check the reverse step joining the same two facade depths."""
    along = 1 - axis
    lo, hi = sorted(s[2] for s in segs)
    span_lo, span_hi = segs[0][0], segs[-1][1]
    neighbors = np.roll(poly, -1, axis=0)
    for i, (a, b) in enumerate(zip(poly, neighbors)):
        pos = a[along]
        if span_lo - u_step <= pos <= span_hi + u_step or abs(b[along] - pos) > 1e-6:
            continue
        lower, upper = sorted((a[axis], b[axis]))
        if max(abs(lower - lo), abs(upper - hi)) > step_min:
            continue
        # Both neighboring front edges must run in the same direction.
        prev = poly[i - 1][along]
        nxt = poly[(i + 2) % len(poly)][along]
        if (pos - prev) * (nxt - pos) <= 0:
            continue
        if (b[axis] - a[axis]) * (pos - prev) * (segs[1][2] - segs[0][2]) >= 0:
            continue
        # Exclude the two corners, where crossing front walls also supply points.
        if upper - lower < 3 * u_step:
            continue
        _, depth, supported = _line_support_map(
            points, along, pos - radius, pos + radius, lower + u_step / 2,
            upper - u_step / 2, ground, eaves, u_step=u_step)
        hits = np.flatnonzero(supported.all(axis=1))
        if not len(hits) or np.any(np.diff(hits) > 1):
            continue
        target = float(np.median(depth[hits]))
        if abs(target - pos) < step_min or not min(prev, nxt) < target < max(prev, nxt):
            continue
        candidate = poly.copy()
        candidate[[i, (i + 1) % len(poly)], along] = target
        if _poly_self_intersects(candidate):
            continue
        _log(log, f"LOD2：对侧回墙收到连续竖墙线 {pos:.2f} → {target:.2f}")
        return candidate
    return poly


def _locate_short_returns(poly, points, ground, eaves, log=None):
    """Locate existing stair risers from continuous vertical wall samples."""
    if points is None or not _is_ortho_polygon(poly) or eaves <= ground:
        return poly
    low, high = ground + (eaves - ground) * np.array([0.23, 0.88])
    wall = points[(points[:, 1] > low) & (points[:, 1] < high)]
    ring = poly.copy()
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        a, b = ring[i], ring[j]
        along = int(np.argmin(np.abs(b - a)))
        depth = 1 - along
        lo, hi = sorted((a[depth], b[depth]))
        if abs(a[along] - b[along]) > 1e-6 or not 0.75 <= hi - lo <= 2.0:
            continue
        pos = a[along]
        prev, following = ring[i - 1, along], ring[(j + 1) % len(ring), along]
        if (pos - prev) * (following - pos) <= 0:
            continue
        left = max(pos - 3.2, min(prev, following) + 0.20)
        right = min(pos + 3.2, max(prev, following) - 0.20)
        if not left < pos < right:
            continue
        # Exclude front-wall intersections at the ends of the return.
        lo += 0.15
        hi -= 0.15
        u, v = wall[:, 2 * along], wall[:, 2 * depth]
        mask = (u > left) & (u < right) & (v > lo) & (v < hi)
        counts, bins = np.histogramdd(
            (u[mask], v[mask], wall[mask, 1]),
            bins=(max(1, round((right - left) / 0.10)), 3, 4),
            range=((left, right), (lo, hi), (low, high)))
        # A line is only as strong as its least supported depth/height cell.
        score = counts.min(axis=(1, 2))
        centers = (bins[0][1:] + bins[0][:-1]) / 2
        k = int(score.argmax())
        target = centers[k]
        if abs(target - pos) < 0.30 or score[k] < 4:
            continue
        current = score[np.abs(centers - pos) <= 0.20].max()
        rivals = score[np.abs(centers - target) > 0.25]
        if score[k] <= 2 * current or score[k] <= 2 * rivals.max(initial=0):
            continue
        candidate = ring.copy()
        candidate[[i, j], along] = target
        if _is_ortho_polygon(candidate) and not _poly_self_intersects(candidate):
            ring = candidate
            _log(log, f"LOD2：已有短回墙沿墙定位 {pos:.3f} → {target:.3f}")
    return ring


def _apply_profile_steps(p: np.ndarray, i: int, axis: int, span_axis: int,
                         segs: list):
    """把边 p[i]→p[i+1] 换成 segs 描述的阶梯（相邻段之间插一段回墙）。"""
    n = len(p)
    j = (i + 1) % n
    a, b = p[i], p[j]
    u_a, u_b = float(a[span_axis]), float(b[span_axis])
    order = list(segs) if u_b > u_a else list(reversed(segs))
    if len(order) < 1:
        return None

    def P(u, d):
        q = np.zeros(2)
        q[span_axis] = float(u)
        q[axis] = float(d)
        return q

    asc = u_b > u_a
    pts = [P(u_a, order[0][2])]
    prev = float(order[0][2])
    for k in range(1, len(order)):
        # 两段的交界：升序取后一段的起点，降序取前一段的起点
        bnd = float(order[k][0] if asc else order[k - 1][0])
        if abs(float(order[k][2]) - prev) < 1e-6:
            continue
        pts.append(P(bnd, prev))
        pts.append(P(bnd, order[k][2]))
        prev = float(order[k][2])
    pts.append(P(u_b, prev))
    ring = []
    for k, pt in enumerate(p):
        if k == i:
            ring.extend(pts)
        elif k == j:
            continue
        else:
            ring.append(pt)
    arr = np.asarray(ring, np.float64)
    return arr if len(arr) >= 4 else None


def _clean_ortho_footprint(poly: np.ndarray, min_step: float = 1.0,
                           min_width: float = 1.15,
                           wall_pts: np.ndarray | None = None,
                           ground_y: float | None = None,
                           eaves_y: float | None = None,
                           log=None,
                           near_pts: np.ndarray | None = None) -> np.ndarray:
    """足迹后处理：尖刺、台阶、细凸出、自交修复。

    无立面点时仍保留 L 形凹角（兼容旧几何用例）。传入 wall_pts 后，
    仅当凹口/凸出有墙体点支撑时才保留；外墙大致成矩形且凹口无立面
    支撑的，收成矩形或只留很浅的真拐角。
    """
    pts = np.asarray(poly, np.float64)
    if len(pts) < 3:
        return pts
    area0 = max(_poly_area(pts), 1e-6)
    ratio0 = _aabb_ratio(pts)
    pts = _remove_spikes_and_backtracks(pts)
    if _poly_self_intersects(pts) or len(pts) > 24:
        repaired = _repair_polygon_by_raster(pts, cell=max(0.2, min_step * 0.25))
        repaired = _remove_spikes_and_backtracks(repaired)
        if _poly_area(repaired) >= area0 * 0.55:
            pts = repaired
            # 修复后再做一次轻量正交化
            pts = _axis_regularize_local(pts, tol=max(0.25, min_step * 0.35))
            pts = _remove_spikes_and_backtracks(pts)
    step = float(min_step)
    # 即使已收到 16 顶也继续合并约 1 m 锯齿，直到不再变化或顶点数很少
    cap = max(float(min_step), 1.6)
    _log(log, "LOD2：" + _poly_trace_str(
        f"足迹 clean 入口(min_step={min_step:.2f})", pts))
    for _ in range(6):
        nxt = _collapse_axis_stairs(
            pts, min_step=step, wall_pts=wall_pts,
            ground_y=ground_y, eaves_y=eaves_y)
        nxt = _drop_skinny_bumps(
            nxt, min_width=min_width, wall_pts=wall_pts,
            ground_y=ground_y, eaves_y=eaves_y)
        nxt = _remove_spikes_and_backtracks(nxt)
        if len(nxt) < 3 or _poly_area(nxt) < area0 * 0.45:
            break
        r1 = _aabb_ratio(nxt)
        if ratio0 < 0.85 and r1 > 0.90:
            break
        changed = len(nxt) != len(pts) or abs(_poly_area(nxt) - _poly_area(pts)) > 1e-6
        pts = nxt
        if not changed:
            if step >= cap - 1e-9:
                break
            step = min(step * 1.15, cap)
            continue
        _log(log, "LOD2：" + _poly_trace_str(f"  台阶合并 step={step:.2f}", pts))
        if len(pts) <= 6:
            break
        step = min(max(step, step * 1.15), cap)
    area1 = _poly_area(pts)
    if area1 < area0 * 0.45 or len(pts) < 3:
        out = np.asarray(poly, np.float64)
    elif ratio0 < 0.85 and _aabb_ratio(pts) > 0.90:
        out = np.asarray(poly, np.float64)
    else:
        out = pts
    if wall_pts is not None:
        _log(log, "LOD2：" + _poly_trace_str("  收口前（去无支撑凸出/墙线矩形）", out))
        out = _rectify_unsupported_jogs(
            out, wall_pts, ground_y=ground_y, eaves_y=eaves_y, log=log,
            near_pts=near_pts)
        # 最后一步：屋面板外沿 → 托住这块板的墙线（整边内收，之后不再并级）
        if ground_y is not None and eaves_y is not None:
            out = _pull_edges_to_wall(out, wall_pts, ground_y, eaves_y, log=log)
            # 凸出/凹进的短回墙：按前墙在点云里实际终止的位置落边，
            # 南北相对开间的两侧回墙允许共用同一个坐标（证据更强的一侧为准）
            out = _align_opposing_bay_returns(
                out, wall_pts, ground_y, eaves_y, log=log)
            # 同一立面成对的短回墙按镜像落边；退台两侧前墙深度收到共用的
            # 墙线（只在明显有一侧缺支撑时动，两侧都立得住就不动）
            out = _align_facade_mirrors(
                out, wall_pts, ground_y, eaves_y, log=log)
            # 轮廓被压平的退台：点云里那段中层前墙还在，就把它插回来
            # （前墙不在多边形里时，上面几步对齐回墙无从下手）
            out = _snap_facade_profile(
                out, wall_pts, ground_y, eaves_y, log=log,
                near_pts=near_pts)
            # 同一立面上 3–5 dm 的浅错台（假退台）：按实测墙线收齐
            out = _locate_short_returns(out, wall_pts if near_pts is None else near_pts,
                                        ground_y, eaves_y, log)
            out = _snap_shallow_front_steps(
                out, wall_pts, ground_y, eaves_y, log=log, near_pts=near_pts)
        _log(log, "LOD2：" + _poly_trace_str("  收口后", out))
    return out




def _aabb_ring(poly: np.ndarray) -> np.ndarray:
    p = np.asarray(poly, np.float64)
    x0, z0 = float(p[:, 0].min()), float(p[:, 1].min())
    x1, z1 = float(p[:, 0].max()), float(p[:, 1].max())
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], np.float64)


def _dominant_edge_angle(poly: np.ndarray) -> float:
    """最长边的方向角，折到 [0, π)。"""
    ring = _loop_ring(np.asarray(poly, np.float64))
    best, ang = -1.0, 0.0
    for i in range(len(ring)):
        d = ring[(i + 1) % len(ring)] - ring[i]
        ln = float(np.linalg.norm(d))
        if ln > best:
            best = ln
            ang = float(np.arctan2(d[1], d[0]))
    if ang < 0.0:
        ang += np.pi
    if ang >= np.pi:
        ang -= np.pi
    return float(ang)



def _principal_angle(poly: np.ndarray) -> float:
    """足迹主轴角（PCA）；顶点呈世界轴阶梯时仍指向建筑长轴。"""
    pts = _loop_ring(np.asarray(poly, np.float64))
    if len(pts) >= 4:
        c = pts.mean(axis=0)
        X = pts - c
        cov = X.T @ X / max(len(X), 1)
        vals, vecs = np.linalg.eigh(cov)
        if float(np.max(vals)) > 1e-8:
            v = vecs[:, int(np.argmax(vals))]
            ang = float(np.arctan2(v[1], v[0]))
            if ang < 0.0:
                ang += np.pi
            if ang >= np.pi:
                ang -= np.pi
            return ang
    return _dominant_edge_angle(pts)

def _world_to_local(xz: np.ndarray, theta: float, origin: np.ndarray) -> np.ndarray:
    xz = np.asarray(xz, np.float64)
    origin = np.asarray(origin, np.float64).reshape(2)
    c, s = np.cos(theta), np.sin(theta)
    d = xz - origin
    return np.column_stack([d[:, 0] * c + d[:, 1] * s,
                            -d[:, 0] * s + d[:, 1] * c])


def _local_to_world(xz: np.ndarray, theta: float, origin: np.ndarray) -> np.ndarray:
    return _world_to_local(xz, -float(theta), np.zeros(2)) + np.asarray(origin, np.float64).reshape(2)


def _core_width_rectangle(poly: np.ndarray, min_len: float = 2.0
                          ) -> np.ndarray | None:
    """主向框里若两条对边短墙长度一致，用它们围成矩形，不要吞掉外侧无支撑凸出。"""
    ring = _loop_ring(np.asarray(poly, np.float64))
    n = len(ring)
    if n < 4:
        return None
    edges = []
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < min_len:
            continue
        axis = 0 if abs(d[1]) < abs(d[0]) else 1
        if axis == 0 and abs(d[1]) > 0.20 * max(abs(d[0]), 1e-6):
            continue
        if axis == 1 and abs(d[0]) > 0.20 * max(abs(d[1]), 1e-6):
            continue
        mid = 0.5 * (a + b)
        pos = float(mid[1] if axis == 0 else mid[0])
        edges.append((axis, ln, pos, a, b))
    horiz = [e for e in edges if e[0] == 0]
    vert = [e for e in edges if e[0] == 1]
    if not horiz or not vert:
        return None
    mh = float(np.median([e[1] for e in horiz]))
    mv = float(np.median([e[1] for e in vert]))
    shorts = vert if mv <= mh else horiz
    L = max(e[1] for e in shorts)
    cand = [e for e in shorts if e[1] >= 0.85 * L]
    if len(cand) < 2:
        return None
    best = None
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            if abs(cand[i][1] - cand[j][1]) / max(L, 1e-6) > 0.15:
                continue
            sep = abs(cand[i][2] - cand[j][2])
            if best is None or sep > best[0]:
                best = (sep, cand[i], cand[j])
    if best is None or best[0] < 3.0:
        return None
    e0, e1 = best[1], best[2]
    if e0[0] == 1:
        x0, x1 = sorted((e0[2], e1[2]))
        zs = [e0[3][1], e0[4][1], e1[3][1], e1[4][1]]
        z0, z1 = min(zs), max(zs)
    else:
        z0, z1 = sorted((e0[2], e1[2]))
        xs = [e0[3][0], e0[4][0], e1[3][0], e1[4][0]]
        x0, x1 = min(xs), max(xs)
    if (x1 - x0) < 2.5 or (z1 - z0) < 2.5:
        return None
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], np.float64)


def _core_width_in_frame(poly: np.ndarray, theta: float,
                         origin: np.ndarray | None = None
                         ) -> np.ndarray | None:
    """把足迹转到主立面坐标系再取短边等宽矩形，避免在世界轴上丢掉斜长边。"""
    pts = np.asarray(poly, np.float64)
    if len(pts) < 4:
        return None
    if origin is None:
        origin = pts.mean(axis=0)
    loc = _world_to_local(pts, float(theta), origin)
    rect = _core_width_rectangle(loc)
    if rect is None:
        return None
    return _remove_spikes_and_backtracks(_local_to_world(rect, float(theta), origin))


def _infer_storey_band(pts: np.ndarray, poly: np.ndarray,
                       ground_y: float | None = None,
                       eaves_y: float | None = None
                       ) -> tuple[float, float]:
    pts = np.asarray(pts, np.float64)
    if ground_y is not None and eaves_y is not None and np.isfinite(ground_y) and np.isfinite(eaves_y):
        if float(eaves_y) - float(ground_y) >= 1.2:
            return float(ground_y), float(eaves_y)
    sel = pts
    if len(poly) >= 3 and len(pts) >= 8:
        try:
            inside = _point_in_poly(pts[:, [0, 2]], poly)
            if int(inside.sum()) >= 8:
                sel = pts[inside]
        except Exception:
            sel = pts
    if len(sel) < 8:
        sel = pts
    gy = float(np.percentile(sel[:, 1], 8))
    ey = float(np.percentile(sel[:, 1], 88))
    if ey < gy + 1.2:
        ey = gy + 1.2
    return gy, ey


def _interior_jog_segments(poly: np.ndarray, tol: float = 0.40
                           ) -> list[tuple[np.ndarray, np.ndarray]]:
    """不落在外接矩形边界上的边（L/U 的内墙）。"""
    p = _loop_ring(np.asarray(poly, np.float64))
    if len(p) < 5:
        return []
    x0, z0 = float(p[:, 0].min()), float(p[:, 1].min())
    x1, z1 = float(p[:, 0].max()), float(p[:, 1].max())
    segs = []
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        mid = 0.5 * (a + b)
        on = (abs(float(mid[0]) - x0) <= tol or abs(float(mid[0]) - x1) <= tol
              or abs(float(mid[1]) - z0) <= tol or abs(float(mid[1]) - z1) <= tol)
        if not on and float(np.linalg.norm(b - a)) >= 1.0:
            segs.append((a, b))
    return segs


def _drop_unsupported_u_jogs(poly: np.ndarray, wall_pts: np.ndarray,
                             ground_y: float, eaves_y: float,
                             min_keep_occ: float = 0.22,
                             log=None) -> np.ndarray:
    """去掉没有立面支撑的正交 U 形凸出/凹口；有墙体点的翼或凹廊保留。"""
    pts = _remove_spikes_and_backtracks(np.asarray(poly, np.float64))
    if len(pts) <= 4 or wall_pts is None or len(wall_pts) < 20:
        return pts
    guard = 0
    while len(pts) > 4 and guard < 24:
        guard += 1
        n = len(pts)
        removed = False
        for i in range(n):
            p0, p1, p2, p3 = (pts[i], pts[(i + 1) % n],
                              pts[(i + 2) % n], pts[(i + 3) % n])
            e0, e1, e2 = p1 - p0, p2 - p1, p3 - p2
            if not ((abs(e0[0]) < 1e-6 or abs(e0[1]) < 1e-6) and
                    (abs(e1[0]) < 1e-6 or abs(e1[1]) < 1e-6) and
                    (abs(e2[0]) < 1e-6 or abs(e2[1]) < 1e-6)):
                continue
            if float(np.dot(e0, e2)) >= -1e-8:
                continue
            w = float(np.linalg.norm(e1))
            l0 = float(np.linalg.norm(e0))
            l2 = float(np.linalg.norm(e2))
            d = min(l0, l2)
            if w < 0.8 or d < 0.6:
                continue
            occ_e0, sp_e0 = _facade_support(wall_pts, p0, p1, ground_y, eaves_y)
            occ_e1, sp_e1 = _facade_support(wall_pts, p1, p2, ground_y, eaves_y)
            occ_e2, sp_e2 = _facade_support(wall_pts, p2, p3, ground_y, eaves_y)
            # 只沿向占用不够：坡地等高线、低屋面板在竖向上只有薄薄一层。
            # 到檐口的墙（含短边山墙上的门洞，门上方仍有墙面）跨度接近层高，
            # 不会因为门头/稀疏点被整段当成单层雨棚删掉。
            full = 0.45
            if sp_e0 < full:
                occ_e0 = 0.0
            if sp_e1 < full:
                occ_e1 = 0.0
            if sp_e2 < full:
                occ_e2 = 0.0
            # 凸出/凹口的“底边”e1 有立面，说明是真翼或真凹廊，必须保留
            if occ_e1 >= min_keep_occ:
                continue
            # 从长墙伸出的非对称凸出：不要把整条长墙的占用率算进支撑
            if min(l0, l2) < 0.65 * max(l0, l2):
                occs = [occ_e1, occ_e0 if l0 <= l2 else occ_e2]
            else:
                occs = [occ_e0, occ_e1, occ_e2]
            supported = sum(1 for o in occs if o >= min_keep_occ)
            # 浅凸（进深 ≤2.6 m）且正面没有到层顶的墙：这是贴墙单层门廊/
            # 雨棚，两侧短边只是主墙擦过条带，不能当翼墙的证据。真 L 的内墙
            # 会到层顶，正面占用不会被上一条清零。
            shallow_porch = (d <= 2.6 and occ_e1 <= 1e-9)
            if supported >= 2 and not shallow_porch:
                continue
            # 正面（e1）不是到层顶的立面时，先试着把这条正面墙整体收到最近的、
            # 同一跨度上有立面的平行墙线上（挡土墙/坡地包络常在真墙外侧），
            # 有墙的翼就能保住，不至于整段剪掉。
            if occ_e1 < min_keep_occ and w >= 1.6:
                inward = -(e0 / max(l0, 1e-9))
                slid = None
                lim = max(0.0, min(6.0, d - 0.30))
                for t in np.arange(0.30, lim + 1e-9, 0.20):
                    q1 = p1 + inward * float(t)
                    q2 = p2 + inward * float(t)
                    if _is_facade(wall_pts, q1, q2, ground_y, eaves_y,
                                  occ_thr=0.62):
                        slid = (q1, q2)
                        break
                if slid is not None:
                    trial_s = pts.copy()
                    trial_s[(i + 1) % n] = slid[0]
                    trial_s[(i + 2) % n] = slid[1]
                    trial_s = _remove_spikes_and_backtracks(trial_s)
                    if (len(trial_s) >= 4
                            and not _poly_self_intersects(trial_s)
                            and _poly_area(trial_s) < _poly_area(pts) - 0.5):
                        _log(log, f"LOD2：无支撑正面收到墙线 w={w:.2f} "
                             f"d={d:.2f} 内收={float(np.linalg.norm(slid[0] - p1)):.2f}")
                        pts = trial_s
                        removed = True
                        break
            keep_idx = [j for j in range(n) if j not in ((i + 1) % n, (i + 2) % n)]
            trial = np.asarray([pts[j] for j in keep_idx], np.float64)
            if shallow_porch:
                # 浅门廊：把“凸出角 + 两条短边”换成主立面线与山墙线的交点，
                # 正面成一条直墙，不留 1 m 级斜切或退化共线点。
                u1 = e1 / max(w, 1e-9)
                u2 = e2 / max(float(np.linalg.norm(e2)), 1e-9)
                try:
                    ab = np.linalg.solve(np.array([u1, -u2]).T, p2 - p0)
                    x_cut = p0 + float(ab[0]) * u1
                except np.linalg.LinAlgError:
                    continue
                trial[keep_idx.index(i)] = x_cut
            if len(trial) < 4:
                continue
            trial = _remove_spikes_and_backtracks(trial)
            if len(trial) < 4 or _poly_area(trial) < 8.0:
                continue
            _log(log, f"LOD2：去无支撑 U 凸出 w={w:.2f} d={d:.2f} "
                 f"occ={occ_e0:.2f}/{occ_e1:.2f}/{occ_e2:.2f} "
                 f"spread={sp_e0:.2f}/{sp_e1:.2f}/{sp_e2:.2f} "
                 f"face=({0.5 * (p1[0] + p2[0]):.2f},{0.5 * (p1[1] + p2[1]):.2f}) "
                 f"shallow={bool(shallow_porch)}")
            pts = trial
            removed = True
            break
        if not removed:
            break
    return pts


def _midheight_near_poly(wall_pts: np.ndarray, poly: np.ndarray,
                         ground_y: float, eaves_y: float,
                         band: float = 0.70) -> np.ndarray:
    """主体中段高度、落在足迹内或紧贴外墙的点（避开一层附属棚）。"""
    w = np.asarray(wall_pts, np.float64)
    if len(w) < 10 or len(poly) < 3:
        return w[:0].reshape(0, 3)
    gy, ey = float(ground_y), float(eaves_y)
    h = max(ey - gy, 1.0)
    # 两层楼取二层中段，避免一层棚屋点把短边推到附楼外皮
    y0 = gy + min(3.2, 0.45 * h)
    y1 = ey - 0.50
    if y1 <= y0 + 0.6:
        y0, y1 = gy + 0.40, ey - 0.30
    mid = w[(w[:, 1] >= y0) & (w[:, 1] <= y1)]
    if len(mid) < 10:
        mid = w[(w[:, 1] >= gy + 0.40) & (w[:, 1] <= ey - 0.30)]
    if len(mid) < 10:
        return w[:0].reshape(0, 3)
    xz = mid[:, [0, 2]]
    inside = _point_in_poly(xz, poly)
    # 足迹邻域 = 到边界距离 ≤ band（内外一圈），不是世界 AABB。
    # 斜向楼的外接盒会把整场中段点灌进拟合（geomv20 mid≈1.3e6，
    # 26° 立面包络被 105° 场地盒盖掉）。膨胀足迹内部的深处场地点也不要。
    try:
        near = _dist_to_ring(xz, poly) <= float(band)
    except Exception:
        near = inside
    if int(near.sum()) >= 20:
        mid = mid[near]
    else:
        keep = inside | near
        if int(keep.sum()) >= 10:
            mid = mid[keep]
    return mid


def _rect_from_point_envelope(local_xz: np.ndarray, inset: float = 0.0,
                              lo_p: float = 1.0, hi_p: float = 99.0
                              ) -> np.ndarray | None:
    if local_xz is None or len(local_xz) < 10:
        return None
    x0, z0 = np.percentile(local_xz[:, 0], lo_p), np.percentile(local_xz[:, 1], lo_p)
    x1, z1 = np.percentile(local_xz[:, 0], hi_p), np.percentile(local_xz[:, 1], hi_p)
    # 体量点几乎贴边时不再内收；只有跨度太短才退回 min/max
    if x1 - x0 < 2.5 or z1 - z0 < 2.5:
        x0, z0 = float(local_xz[:, 0].min()), float(local_xz[:, 1].min())
        x1, z1 = float(local_xz[:, 0].max()), float(local_xz[:, 1].max())
    elif inset:
        x0 += inset
        z0 += inset
        x1 -= inset
        z1 -= inset
    if x1 - x0 < 2.5 or z1 - z0 < 2.5:
        return None
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], np.float64)


def _angle_diff_pi(a: float, b: float) -> float:
    """无向角差，折到 [0, π/2]（矩形 180° 周期且 90° 等价于换轴）。"""
    d = abs(float(a) - float(b)) % np.pi
    d = min(d, np.pi - d)
    return float(min(d, abs(d - 0.5 * np.pi)))


def _axis_abs_delta(a: float, b: float) -> float:
    """方向角差，折到 [0, π/2]；0° 与 90° 视为正交，不当成同一方向。"""
    d = abs(float(a) - float(b)) % np.pi
    return float(min(d, np.pi - d))


def _is_axis_aligned(th: float, anchor: float, deg: float = 8.0) -> bool:
    return _axis_abs_delta(th, anchor) <= np.deg2rad(float(deg))


def _along_seed_axis(th: float, seed_th: float, deg: float = 8.0) -> bool:
    """是否沿种子主边或其法向（膨胀世界轴 AABB 的 0/90° 切片）。"""
    return (_is_axis_aligned(th, seed_th, deg)
            or _is_axis_aligned(th, float(seed_th) + 0.5 * np.pi, deg))


def _snap_rect_theta(th: float, anchors=()) -> float:
    """靠近世界轴或给定主方向时贴齐，避免把本已正交的楼旋出 2–3°。"""
    th = float(th) % np.pi
    cands = [0.0, 0.5 * np.pi]
    for a in anchors:
        try:
            aa = float(a) % np.pi
        except Exception:
            continue
        cands.append(aa)
        cands.append((aa + 0.5 * np.pi) % np.pi)
    best, best_d = th, 1e9
    lim = np.deg2rad(5.0)
    for a in cands:
        d = abs(th - a) % np.pi
        d = min(d, np.pi - d)
        if d < best_d:
            best, best_d = a, d
    if best_d <= lim:
        return float(best % np.pi)
    return th


def _expand_rect_to_facade(wall_l: np.ndarray, rect: np.ndarray,
                           ground_y: float, eaves_y: float,
                           max_out: float = 2.2, step: float = 0.10
                           ) -> np.ndarray | None:
    """从内缩矩形四边推到立面：内侧条带密、外侧空的最外位置。

    若用对称带宽占用，占用会在墙外约一个带宽处才下降，矩形会被向外撑开。
    屋面凸出没有中段点，推不过真实立面。
    """
    if rect is None or len(rect) < 4 or wall_l is None or len(wall_l) < 10:
        return rect
    x0, z0 = float(rect[:, 0].min()), float(rect[:, 1].min())
    x1, z1 = float(rect[:, 0].max()), float(rect[:, 1].max())

    def _pair(a, b, inward):
        inn = _edge_sided_occupancy(
            wall_l, a, b, ground_y, eaves_y, inward, lo=0.08, hi=0.50)
        out = _edge_sided_occupancy(
            wall_l, a, b, ground_y, eaves_y, -np.asarray(inward, np.float64),
            lo=0.08, hi=0.50)
        return inn, out

    def _snap(sample_pos, make_edge, inward_of, outward_positive, start):
        rows = []
        for p in sample_pos:
            a, b = make_edge(float(p))
            inn, out = _pair(a, b, inward_of(float(p)))
            rows.append((float(p), inn, out))
        # 立面：内侧扎实且外侧明显更空
        good = [r for r in rows if r[1] >= 0.50 and r[2] <= 0.35 and r[1] >= r[2] + 0.15]
        if not good:
            good = [r for r in rows if r[1] >= 0.45 and r[2] <= 0.45 and r[1] >= r[2]]
        if not good:
            return start
        # 在合格位置里取最外侧
        return max(good, key=lambda r: r[0])[0] if outward_positive else min(good, key=lambda r: r[0])[0]

    for _ in range(2):
        # 竖边：x 变化，向内指向矩形内部
        x0 = _snap(
            np.arange(x0 - max_out, x0 + 1.0 + 0.5 * step, step),
            lambda x: ((x, z0), (x, z1)),
            lambda x: (1.0, 0.0),
            False, x0)
        x1 = _snap(
            np.arange(x1 - 1.0, x1 + max_out + 0.5 * step, step),
            lambda x: ((x, z0), (x, z1)),
            lambda x: (-1.0, 0.0),
            True, x1)
        z0 = _snap(
            np.arange(z0 - max_out, z0 + 1.0 + 0.5 * step, step),
            lambda z: ((x0, z), (x1, z)),
            lambda z: (0.0, 1.0),
            False, z0)
        z1 = _snap(
            np.arange(z1 - 1.0, z1 + max_out + 0.5 * step, step),
            lambda z: ((x0, z), (x1, z)),
            lambda z: (0.0, -1.0),
            True, z1)
        if x1 - x0 < 2.5 or z1 - z0 < 2.5:
            return None
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], np.float64)


def _rect_empty_quadrants(wall_l: np.ndarray, rect: np.ndarray,
                          ground_y: float, eaves_y: float
                          ) -> int:
    """候选矩形中完全没有中段点的象限数。

    空心矩形楼（点只在立面）四个象限都有外墙点；真 L 的外接矩形会空出一个象限。
    不要用内部栅格填充率做硬门限：真实立面点云内部是空的，0.78 会把正确矩形打死。
    """
    if wall_l is None or len(wall_l) < 10 or rect is None or len(rect) < 4:
        return 4
    x0, z0 = float(rect[:, 0].min()), float(rect[:, 1].min())
    x1, z1 = float(rect[:, 0].max()), float(rect[:, 1].max())
    if x1 - x0 < 2.0 or z1 - z0 < 2.0:
        return 4
    y0 = float(ground_y) + 0.35
    y1 = float(eaves_y) - 0.35
    mid = wall_l[(wall_l[:, 1] >= y0) & (wall_l[:, 1] <= y1)]
    if len(mid) < 8:
        return 4
    xz = mid[:, [0, 2]]
    xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    quads = [
        (xz[:, 0] >= x0 - 0.05) & (xz[:, 0] < xm) & (xz[:, 1] >= z0 - 0.05) & (xz[:, 1] < zm),
        (xz[:, 0] >= xm) & (xz[:, 0] <= x1 + 0.05) & (xz[:, 1] >= z0 - 0.05) & (xz[:, 1] < zm),
        (xz[:, 0] >= x0 - 0.05) & (xz[:, 0] < xm) & (xz[:, 1] >= zm) & (xz[:, 1] <= z1 + 0.05),
        (xz[:, 0] >= xm) & (xz[:, 0] <= x1 + 0.05) & (xz[:, 1] >= zm) & (xz[:, 1] <= z1 + 0.05),
    ]
    n = max(int(np.sum(
        (xz[:, 0] >= x0 - 0.05) & (xz[:, 0] <= x1 + 0.05)
        & (xz[:, 1] >= z0 - 0.05) & (xz[:, 1] <= z1 + 0.05)
    )), 1)
    empty = 0
    for q in quads:
        if int(np.sum(q)) < max(6, int(0.03 * n)):
            empty += 1
    return int(empty)


def _rect_midheight_fill(wall_l: np.ndarray, rect: np.ndarray,
                         ground_y: float, eaves_y: float,
                         cell: float = 1.00) -> float:
    """矩形内部中段点的栅格填充率（仅诊断；空心立面楼会偏低）。"""
    if wall_l is None or len(wall_l) < 10 or rect is None or len(rect) < 4:
        return 0.0
    x0, z0 = float(rect[:, 0].min()), float(rect[:, 1].min())
    x1, z1 = float(rect[:, 0].max()), float(rect[:, 1].max())
    if x1 - x0 < 2.0 or z1 - z0 < 2.0:
        return 0.0
    y0 = float(ground_y) + 0.35
    y1 = float(eaves_y) - 0.35
    mid = wall_l[(wall_l[:, 1] >= y0) & (wall_l[:, 1] <= y1)]
    if len(mid) < 8:
        return 0.0
    xz = mid[:, [0, 2]]
    inside = ((xz[:, 0] >= x0 - 0.05) & (xz[:, 0] <= x1 + 0.05)
              & (xz[:, 1] >= z0 - 0.05) & (xz[:, 1] <= z1 + 0.05))
    xz = xz[inside]
    nx = max(4, int(np.ceil((x1 - x0) / cell)))
    nz = max(4, int(np.ceil((z1 - z0) / cell)))
    occ = np.zeros((nz, nx), np.uint8)
    if len(xz):
        ix = np.clip(((xz[:, 0] - x0) / (x1 - x0) * nx).astype(int), 0, nx - 1)
        iz = np.clip(((xz[:, 1] - z0) / (z1 - z0) * nz).astype(int), 0, nz - 1)
        occ[iz, ix] = 1
    return float(occ.mean())


def _longest_supported_edge_angle(poly: np.ndarray, wall_pts: np.ndarray,
                                  ground_y: float, eaves_y: float
                                  ) -> float | None:
    """最长且中段占用足够的边的方向，作为主立面角。"""
    ring = _loop_ring(np.asarray(poly, np.float64))
    if len(ring) < 2 or wall_pts is None or len(wall_pts) < 20:
        return None
    best_ln, best_occ, best_ang = -1.0, 0.0, None
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 4.0:
            continue
        occ = _edge_midheight_occupancy(wall_pts, a, b, ground_y, eaves_y)
        if occ < 0.40:
            continue
        # 宁取占用更高的立面，不要让膨胀外轮廓上一条更长、占用刚过线的边抢先。
        better = False
        if best_ang is None:
            better = True
        else:
            old_key = (1 if best_occ >= 0.55 else 0, best_ln, best_occ)
            new_key = (1 if occ >= 0.55 else 0, ln, occ)
            better = new_key > old_key
        if better:
            best_ln, best_occ = ln, occ
            ang = float(np.arctan2(d[1], d[0]))
            if ang < 0.0:
                ang += np.pi
            if ang >= np.pi:
                ang -= np.pi
            best_ang = ang
    return best_ang


def _midheight_y_mask(wall_pts: np.ndarray, ground_y: float, eaves_y: float
                      ) -> np.ndarray:
    """与 _midheight_near_poly 相同的中段高度窗。"""
    w = np.asarray(wall_pts, np.float64)
    if len(w) < 10:
        return w[:0].reshape(0, 3)
    gy, ey = float(ground_y), float(eaves_y)
    h = max(ey - gy, 1.0)
    y0 = gy + min(3.2, 0.45 * h)
    y1 = ey - 0.50
    if y1 <= y0 + 0.6:
        y0, y1 = gy + 0.40, ey - 0.30
    mid = w[(w[:, 1] >= y0) & (w[:, 1] <= y1)]
    if len(mid) < 10:
        mid = w[(w[:, 1] >= gy + 0.40) & (w[:, 1] <= ey - 0.30)]
    return mid


def _longest_supported_edge(poly: np.ndarray, wall_pts: np.ndarray,
                            ground_y: float, eaves_y: float
                            ) -> tuple | None:
    """最长且中段占用足够的边（点、长、方向）。"""
    ring = _loop_ring(np.asarray(poly, np.float64))
    if len(ring) < 2 or wall_pts is None or len(wall_pts) < 20:
        return None
    best = None
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 4.0:
            continue
        occ = _edge_midheight_occupancy(wall_pts, a, b, ground_y, eaves_y)
        if occ < 0.40:
            continue
        if best is None:
            best = (ln, a, b, d, occ)
        else:
            old_key = (1 if best[4] >= 0.55 else 0, best[0], best[4])
            new_key = (1 if occ >= 0.55 else 0, ln, occ)
            if new_key > old_key:
                best = (ln, a, b, d, occ)
    return best


def _detect_longest_midheight_facade(
        mid: np.ndarray, poly: np.ndarray,
        bin_w: float = 0.70, min_len: float = 8.0
        ) -> tuple | None:
    """在足迹附近的中段点里找最长的一条立面墙，不靠膨胀多边形的边。

    足迹只圈搜索区（形内或距环 2 m）。按朝向把点法向分条，只保留相对
    邻条更高的脊（不要穿过场地填充的平台内条），再取沿向跨度最大的一条。
    返回 (length, count, theta, z_center, x_lo, x_hi, origin)。
    """
    mid = np.asarray(mid, np.float64)
    ring = _loop_ring(np.asarray(poly, np.float64))
    if len(mid) < 40 or len(ring) < 3:
        return None
    xz = mid[:, [0, 2]]
    try:
        inside = _point_in_poly(xz, ring)
    except Exception:
        inside = np.zeros(len(xz), dtype=bool)
    try:
        near = _dist_to_ring(xz, ring) <= 2.0
    except Exception:
        near = inside
    pool = mid[inside | near]
    if len(pool) < 40:
        return None
    if len(pool) > 120000:
        step = int(np.ceil(len(pool) / 120000.0))
        pool = pool[::step]
    origin = np.asarray(poly, np.float64).mean(axis=0)
    thetas: set[float] = {round(float(np.deg2rad(k)), 6) for k in range(0, 180, 2)}
    try:
        seed_th = float(_dominant_edge_angle(ring))
    except Exception:
        seed_th = 0.0
    try:
        thetas.add(round(float(_principal_angle(pool[:, [0, 2]])) % np.pi, 6))
        thetas.add(round(float(_dominant_edge_angle(ring)) % np.pi, 6))
        thetas.add(round(float(_principal_angle(ring)) % np.pi, 6))
    except Exception:
        pass
    for i in range(len(ring)):
        d = ring[(i + 1) % len(ring)] - ring[i]
        if float(np.linalg.norm(d)) < 4.0:
            continue
        ang = float(np.arctan2(d[1], d[0]))
        if ang < 0.0:
            ang += np.pi
        if ang >= np.pi:
            ang -= np.pi
        thetas.add(round(ang, 6))
    pxz = pool[:, [0, 2]]
    best = None
    for th in thetas:
        loc = _world_to_local(pxz, float(th), origin)
        walls = _ridge_walls_in_frame(
            loc[:, 0], loc[:, 1], bin_w=bin_w, min_len=min_len)
        if not walls:
            continue
        off_seed = 0 if _along_seed_axis(float(th), seed_th) else 1
        for zc, length, n_run, thin, x_lo, x_hi in walls:
            is_thin = float(thin) >= 0.36
            # 与墙对搜索共用埋脊薄度峰；长的斜向薄立面优先于短的 10 m 级脊。
            rec = (1 if is_thin else 0,
                   off_seed if is_thin else 0,
                   float(length), float(thin), int(n_run),
                   float(th), float(zc), float(x_lo), float(x_hi))
            if best is None or rec[:4] > best[:4]:
                best = rec
    if best is None:
        return None
    _thin_flag, _off, length, _thin, n, th, zc, lo, hi = best
    return (length, n, th, zc, lo, hi, origin)


def _opposite_wall_offset(along: np.ndarray, across: np.ndarray,
                          facade_length: float, facade_count: int,
                          min_w: float = 3.5, max_w: float = 16.0
                          ) -> tuple | None:
    """沿立面法向找对侧立面。楼宽取 3.5–16 m 的通用范围，不用外轮廓扩张。

    优先取又薄又长的立面脊（场地团块是厚的 2D 填充）。没有薄脊时，
    再用靠近主立面的第一段高占用台地远沿（实心体量合成楼）。
    返回 (offset, peak_count)。
    """
    along = np.asarray(along, np.float64)
    across = np.asarray(across, np.float64)
    if len(across) < 20:
        return None
    bin_w = 0.50
    edges = np.arange(min_w, max_w + bin_w + 1e-9, bin_w)
    if len(edges) < 2:
        return None
    hist, edges = np.histogram(across, bins=edges)
    # facade_count 必须是窄墙带点数；若误把厚填面当立面，阈值会高到把对侧墙滤掉
    thresh = max(20, int(0.08 * max(int(facade_count), 1)))
    def _span_ok(lo_e, hi_e, thin=None):
        in_bin = (across >= lo_e) & (across < hi_e)
        al = along[in_bin]
        run = _longest_contiguous_run(al)
        if run is None:
            return False
        span = float(run[1] - run[0])
        # 默认要求对侧接近主立面长度，以免把 L 的短内墙配成 12 m 翼。
        # 又薄又密的对侧脊允许略短（实心/空心楼的紧立面），但不低于 7.5 m。
        ms = max(7.5, 0.60 * max(float(facade_length), 1.0))
        if thin is not None and float(thin) >= 0.45:
            ms = max(7.5, 0.30 * max(float(facade_length), 1.0))
        return span >= ms

    def _thinness(center):
        narrow = int(np.sum((across >= center - 0.45) & (across < center + 0.45)))
        wide = int(np.sum((across >= center - 2.00) & (across < center + 2.00)))
        return narrow / max(wide, 1)

    cands = []
    for i, h in enumerate(hist):
        if int(h) < thresh:
            continue
        left = int(hist[i - 1]) if i > 0 else 0
        right = int(hist[i + 1]) if i + 1 < len(hist) else 0
        if int(h) < left or int(h) < right or int(h) <= min(left, right):
            continue
        lo_e, hi_e = float(edges[i]), float(edges[i + 1])
        center = 0.5 * (lo_e + hi_e)
        thin = _thinness(center)
        if thin < 0.36:
            continue
        if not _span_ok(lo_e, hi_e, thin=thin):
            continue
        cands.append((int(h), center))
    if cands:
        best_n = max(c[0] for c in cands)
        # 最密的薄脊优先；条数非常接近时才取更远的外墙
        h, center = max(cands, key=lambda t: (t[0], t[1]))
        close = [c for c in cands if c[0] >= 0.90 * best_n]
        if len(close) > 1:
            h, center = max(close, key=lambda t: (t[1], t[0]))
        return (float(center), int(h))

    # 实心体量：没有薄脊，取第一段高占用台地的远沿。
    # 阈值跟占用条的中位数走，避免误立面的巨大 facade_count 把整段台地掐断。
    occupied = hist[hist > 0]
    med = float(np.median(occupied)) if len(occupied) else 0.0
    fill_thr = max(15, int(0.50 * med) if med > 0 else int(0.08 * max(int(facade_count), 1)))
    run_start = None
    run_end = None
    gap = 0
    for i, h in enumerate(hist):
        if int(h) >= fill_thr:
            if run_start is None:
                run_start = i
            run_end = i
            gap = 0
            continue
        if run_start is None:
            continue
        gap += 1
        if gap >= 2:
            break
    if run_start is None or run_end is None:
        return None
    lo_e = float(edges[run_end])
    hi_e = float(edges[run_end + 1])
    if not _span_ok(lo_e, hi_e):
        # 台地远沿这一格可能点数略少，放宽到合并最后两格
        lo2 = float(edges[max(run_start, run_end - 1)])
        if not _span_ok(lo2, hi_e):
            return None
        center = 0.5 * (lo2 + hi_e)
        return (float(center), int(hist[run_end]))
    center = 0.5 * (lo_e + hi_e)
    return (float(center), int(hist[run_end]))


def _keep_facade_wall_bands(mid: np.ndarray, a: np.ndarray, t: np.ndarray,
                            n: np.ndarray, length: float, opp: float,
                            along_pad: float = 2.5, outward: float = 1.2,
                            band: float = 0.90) -> np.ndarray:
    """只留主立面、对侧立面和两条山墙附近的中段点，不要走廊里的场地填充。"""
    xz = mid[:, [0, 2]]
    rel = xz - np.asarray(a, np.float64).reshape(2)
    along = rel @ np.asarray(t, np.float64)
    across = rel @ np.asarray(n, np.float64)
    ln = float(length)
    in_span = (along >= -float(along_pad)) & (along <= ln + float(along_pad))
    near_facade = in_span & (across >= -float(outward)) & (across <= float(band))
    near_opp = in_span & (np.abs(across - float(opp)) <= float(band))
    near_s0 = ((np.abs(along - 0.0) <= float(band))
               & (across >= -float(outward))
               & (across <= float(opp) + float(band)))
    near_s1 = ((np.abs(along - ln) <= float(band))
               & (across >= -float(outward))
               & (across <= float(opp) + float(band)))
    return mid[near_facade | near_opp | near_s0 | near_s1]


def _core_along_line(bin_c: np.ndarray, core_c: np.ndarray, center: float,
                     lo: float, hi: float, band: float, core: float,
                     cell: float) -> np.ndarray:
    """沿墙分格，只留该格里最靠近墙线的密度核。"""
    keep = np.zeros(len(bin_c), dtype=bool)
    near = ((bin_c >= float(lo)) & (bin_c <= float(hi))
            & (np.abs(core_c - float(center)) <= float(band)))
    if not np.any(near):
        return keep
    edges = np.arange(float(lo), float(hi) + float(cell) + 1e-9, float(cell))
    if len(edges) < 2:
        return near
    for i in range(len(edges) - 1):
        in_cell = near & (bin_c >= edges[i]) & (bin_c < edges[i + 1])
        n = int(in_cell.sum())
        if n <= 0:
            continue
        if n < 6:
            keep |= in_cell
            continue
        ac = core_c[in_cell]
        be = np.arange(float(center) - float(band),
                       float(center) + float(band) + 0.11, 0.10)
        if len(be) < 3:
            keep |= in_cell
            continue
        hist, be = np.histogram(ac, bins=be)
        mx = int(hist.max()) if len(hist) else 0
        if mx <= 0:
            continue
        cands = [j for j, hv in enumerate(hist) if int(hv) >= 0.60 * mx]
        k = min(cands, key=lambda j: abs(0.5 * (be[j] + be[j + 1]) - float(center)))
        peak = 0.5 * (be[k] + be[k + 1])
        idx = np.flatnonzero(in_cell)
        keep[idx] = np.abs(ac - peak) <= float(core)
    return keep


def _modal_ridge_peak(values: np.ndarray, center: float, band: float,
                      bin_w: float = 0.10
                      ) -> tuple[float, float] | None:
    """沿墙法向（带内符号距离）做直方图，只在有尖峰时返回 (peak, fwhm)。

    按格游走取峰会在平坦填面里把峰漂到各处，并集几乎还原整条 0.90 m 带
    （25.6×7.75 上 ±0.20 核只少约 10%）。改为整条墙一条直方图。

    尖锐判定必须把「台地沿 + 带内厚填」判成平坦：0.50–0.70 m 厚皮在
    ±0.25 m 内就可占满 0.90 m 带的大半，旧的 thin_band>=0.45 或
    FWHM<=0.50 且 1.6×中位 会把这种皮当作尖峰，再以 ±0.35 窗留下约 86%。
    真墙是窄核（FWHM 约 0.20 m、峰显著高于中位、两侧肩密度低）。
    """
    v = np.asarray(values, np.float64).reshape(-1)
    v = v[np.abs(v - float(center)) <= float(band)]
    if len(v) < 20:
        return None
    lo = float(center) - float(band)
    hi = float(center) + float(band)
    edges = np.arange(lo, hi + float(bin_w) + 1e-9, float(bin_w))
    if len(edges) < 3:
        return None
    hist, edges = np.histogram(v, bins=edges)
    mx = int(hist.max()) if len(hist) else 0
    if mx <= 0:
        return None
    cands = [j for j, hv in enumerate(hist) if int(hv) >= 0.90 * mx]
    k = min(cands, key=lambda j: abs(0.5 * (edges[j] + edges[j + 1]) - float(center)))
    peak = 0.5 * (edges[k] + edges[k + 1])
    half = 0.50 * mx
    left = k
    while left > 0 and int(hist[left - 1]) >= half:
        left -= 1
    right = k
    while right + 1 < len(hist) and int(hist[right + 1]) >= half:
        right += 1
    fwhm = float(edges[min(right + 1, len(edges) - 1)] - edges[left])
    occupied = hist[hist > 0]
    med = float(np.median(occupied)) if len(occupied) else 0.0
    # 不再用 thin_band>=0.45：0.50 m 厚皮也能轻易达到。
    # 台地沿（窄峰 + 内侧密填）的 FWHM 可能看起来窄，但一侧肩密度接近核。
    core_w = 0.15
    sh_lo, sh_hi = 0.25, 0.80
    core_n = int(np.sum(np.abs(v - peak) <= core_w))
    core_d = core_n / (2.0 * core_w)
    left_n = int(np.sum((v - peak >= -sh_hi) & (v - peak < -sh_lo)))
    right_n = int(np.sum((v - peak > sh_lo) & (v - peak <= sh_hi)))
    sh_w = sh_hi - sh_lo
    shelf = max(left_n / sh_w, right_n / sh_w) / max(core_d, 1e-9)
    contrast = mx / max(med, 1.0)
    sharp = (fwhm <= 0.30 and contrast >= 2.5 and shelf <= 0.55)
    if not sharp:
        return None
    return (float(peak), float(fwhm))


def _thin_wall_core(mid: np.ndarray, a: np.ndarray, t: np.ndarray,
                    n: np.ndarray, length: float, opp: float,
                    along_pad: float = 2.5, outward: float = 0.90,
                    band: float = 0.90, core: float = 0.20,
                    cell: float = 1.0) -> tuple[np.ndarray, bool]:
    """整墙法向尖峰核。返回 (kept, sharp)。两条长墙都要有尖峰，否则视为填面。

    仅在中段点数很大时调用；合成小样仍走满带宽。
    """
    del cell  # 不再按格游走取峰
    empty = mid[:0].reshape(0, 3) if mid is not None else np.zeros((0, 3), np.float64)
    if mid is None or len(mid) < 20:
        return mid if mid is not None else empty, False
    xz = mid[:, [0, 2]]
    rel = xz - np.asarray(a, np.float64).reshape(2)
    along = rel @ np.asarray(t, np.float64)
    across = rel @ np.asarray(n, np.float64)
    ln = float(length)
    keep = np.zeros(len(mid), dtype=bool)
    for center in (0.0, float(opp)):
        near = ((along >= -float(along_pad)) & (along <= ln + float(along_pad))
                & (np.abs(across - float(center)) <= float(band)))
        rec = _modal_ridge_peak(across[near], float(center), float(band))
        if rec is None:
            return empty, False
        peak, fwhm = rec
        # 只留峰附近窄核（约 ±0.12–0.18 m），不要扩到 ±0.35 把台地内侧一起收进来。
        half = min(max(0.12, 0.5 * float(fwhm)), 0.18)
        keep |= near & (np.abs(across - peak) <= half)
    for center in (0.0, ln):
        near = ((np.abs(along - float(center)) <= float(band))
                & (across >= -float(outward))
                & (across <= float(opp) + float(band)))
        rec = _modal_ridge_peak(along[near], float(center), float(band))
        if rec is None:
            continue
        peak, fwhm = rec
        half = min(max(0.12, 0.5 * float(fwhm)), 0.18)
        keep |= near & (np.abs(along - peak) <= half)
    if int(keep.sum()) < 20:
        return empty, False
    return mid[keep], True


def _longest_contiguous_run(xs: np.ndarray, min_gap: float = 2.0
                            ) -> tuple | None:
    """沿向最长连续段（空隙 > min_gap 处断开），不要让孤立外围点把跨度撑长。"""
    xs = np.sort(np.asarray(xs, np.float64).reshape(-1))
    if len(xs) < 20:
        return None
    segs: list[tuple[int, int]] = []
    a = 0
    for i in range(1, len(xs)):
        if xs[i] - xs[i - 1] > min_gap:
            segs.append((a, i - 1))
            a = i
    segs.append((a, len(xs) - 1))
    lo, hi = max(segs, key=lambda s: xs[s[1]] - xs[s[0]])
    n = hi - lo + 1
    if n < 20:
        return None
    return (float(xs[lo]), float(xs[hi]), int(n))


def _bridged_facade_span(xs: np.ndarray, min_gap: float = 2.0,
                         bridge: float = 6.0, sat_frac: float = 0.15
                         ) -> tuple | None:
    """最长连续段，并把附近高占用的共线短段拼成一条立面。

    仍按 min_gap 切开：孤立外围点不会并进跨度。只有点数达到主段
    一定比例（且不少于 40）的短段才桥接，L 的短内墙不会被远处
    孤立点撑到 12 m。对侧墙是否配得上仍用未桥接的
    _longest_contiguous_run，真 L 保护不动。
    """
    xs = np.sort(np.asarray(xs, np.float64).reshape(-1))
    if len(xs) < 20:
        return None
    segs: list[tuple[int, int]] = []
    a = 0
    for i in range(1, len(xs)):
        if xs[i] - xs[i - 1] > min_gap:
            segs.append((a, i - 1))
            a = i
    segs.append((a, len(xs) - 1))
    kept = [s for s in segs if (s[1] - s[0] + 1) >= 20]
    if not kept:
        return None

    def _slen(s):
        return float(xs[s[1]] - xs[s[0]])

    def _sn(s):
        return int(s[1] - s[0] + 1)

    main = max(kept, key=lambda s: (_slen(s), _sn(s)))
    min_sat = max(40, int(float(sat_frac) * _sn(main)))
    lo_i, hi_i = main
    absorbed = {main}
    changed = True
    while changed:
        changed = False
        ulo, uhi = float(xs[lo_i]), float(xs[hi_i])
        for s in kept:
            if s in absorbed or _sn(s) < min_sat:
                continue
            s_lo, s_hi = float(xs[s[0]]), float(xs[s[1]])
            if s_hi < ulo:
                gap = ulo - s_hi
            elif s_lo > uhi:
                gap = s_lo - uhi
            else:
                gap = 0.0
            if gap <= float(bridge):
                absorbed.add(s)
                if s[0] < lo_i:
                    lo_i = s[0]
                if s[1] > hi_i:
                    hi_i = s[1]
                changed = True
    n = int(np.sum((xs >= xs[lo_i]) & (xs <= xs[hi_i])))
    if n < 20:
        return None
    return (float(xs[lo_i]), float(xs[hi_i]), int(n))


def _ridge_walls_in_frame(x: np.ndarray, z: np.ndarray,
                          bin_w: float = 0.50, min_len: float = 8.0
                          ) -> list[tuple]:
    """在已旋转的局部坐标里收集沿向够长的法向脊/台地外沿。

    每条返回 (z_center, length, count, thinness, x_lo, x_hi)。
    除计数峰和台地外沿外，也收薄度峰：膨胀种子里的真立面常埋在填面平台内部，
    不是直方图外沿，但 ±0.45 / ±2.0 薄度仍能成峰。
    """
    x = np.asarray(x, np.float64)
    z = np.asarray(z, np.float64)
    if len(z) < 40:
        return []
    zmin = float(np.min(z))
    zmax = float(np.max(z))
    if zmax - zmin < 2.0:
        return []
    edges = np.arange(zmin, zmax + bin_w + 1e-9, bin_w)
    if len(edges) < 3:
        return []
    hist, edges = np.histogram(z, bins=edges)
    min_pts = 20
    recs: list[tuple | None] = []
    for i, h in enumerate(hist):
        n = int(h)
        if n < min_pts:
            recs.append(None)
            continue
        left = int(hist[i - 1]) if i > 0 else 0
        right = int(hist[i + 1]) if i + 1 < len(hist) else 0
        lo_e, hi_e = float(edges[i]), float(edges[i + 1])
        zc = 0.5 * (lo_e + hi_e)
        # 2° 角度栅格在 22 m 长墙上会偏 ~0.8 m，单格 0.5 m 只能切到
        # ~14 m 连续段。沿向跨度改在 ±0.80 m 法向带里量。
        in_run = np.abs(z - zc) <= 0.80
        xs = x[in_run]
        run = _bridged_facade_span(xs)
        if run is None:
            recs.append(None)
            continue
        x_lo, x_hi, n_run = run
        length = x_hi - x_lo
        # 桥接后 length 含门洞空隙，占用门槛按跨度略放宽
        if length < min_len or n_run < max(min_pts, 1.2 * length):
            recs.append(None)
            continue
        # 薄度沿该墙自己的沿向跨度计，避免被整条场地条带稀释
        along = (x >= (x_lo - 2.5)) & (x <= (x_hi + 2.5))
        narrow = int(np.sum(along & (np.abs(z - zc) <= 0.45)))
        wide = int(np.sum(along & (np.abs(z - zc) <= 2.00)))
        thin = float(narrow) / max(wide, 1)
        one_sided = (left < 0.50 * n) or (right < 0.50 * n)
        recs.append((zc, length, n_run, thin, x_lo, x_hi, n, left, right, one_sided))
    thins = [r[3] if r is not None else 0.0 for r in recs]
    walls = []
    for i, r in enumerate(recs):
        if r is None:
            continue
        zc, length, n_run, thin, x_lo, x_hi, n, left, right, one_sided = r
        if one_sided:
            ok = True
        elif n >= left and n >= right and min(left, right) <= 0.60 * n:
            ok = True
        else:
            t_l = thins[i - 1] if i > 0 else 0.0
            t_r = thins[i + 1] if i + 1 < len(thins) else 0.0
            ok = (thin >= 0.36 and thin >= t_l and thin >= t_r)
        if not ok:
            continue
        walls.append((zc, length, n_run, thin, x_lo, x_hi))
    return walls


_LAST_ACCEPTED_WALL_PAIR = None


def _full_mid_ridge_thinness(mid: np.ndarray, th: float, origin: np.ndarray,
                             zc: float, x_lo: float, x_hi: float,
                             along_pad: float = 2.5
                             ) -> tuple[float, int]:
    """用全量中段点量一条脊的薄度，不要用下采样 ROI 上虚高的薄度。"""
    if mid is None or len(mid) < 20:
        return 0.0, 0
    loc = _world_to_local(mid[:, [0, 2]], float(th), np.asarray(origin, np.float64))
    in_span = ((loc[:, 0] >= float(x_lo) - float(along_pad))
               & (loc[:, 0] <= float(x_hi) + float(along_pad)))
    z = loc[in_span, 1]
    if len(z) < 20:
        return 0.0, 0
    narrow = int(np.sum(np.abs(z - float(zc)) <= 0.45))
    wide = int(np.sum(np.abs(z - float(zc)) <= 2.00))
    return float(narrow) / max(wide, 1), int(narrow)


def _iter_supported_wall_pairs(
        mid: np.ndarray, poly: np.ndarray,
        bin_w: float = 0.50, min_len: float = 8.0
        ):
    """按全量薄度与对比度排序的平行墙对，先紧而密的立面，后宽填面切片。"""
    mid = np.asarray(mid, np.float64)
    ring = _loop_ring(np.asarray(poly, np.float64))
    if len(mid) < 40 or len(ring) < 3:
        return
    xz = mid[:, [0, 2]]
    try:
        inside = _point_in_poly(xz, ring)
    except Exception:
        inside = np.zeros(len(xz), dtype=bool)
    try:
        near = _dist_to_ring(xz, ring) <= 2.0
    except Exception:
        near = inside
    pool = mid[inside | near]
    if len(pool) < 40:
        return
    # 不用 12 万点下采样：填面主导时会把埋在平台里的真立面脊削没。
    origin = np.asarray(poly, np.float64).mean(axis=0)
    thetas: set[float] = {round(float(np.deg2rad(k)), 6) for k in range(0, 180, 2)}
    try:
        thetas.add(round(float(_principal_angle(pool[:, [0, 2]])) % np.pi, 6))
        thetas.add(round(float(_dominant_edge_angle(ring)) % np.pi, 6))
        thetas.add(round(float(_principal_angle(ring)) % np.pi, 6))
    except Exception:
        pass
    for i in range(len(ring)):
        d = ring[(i + 1) % len(ring)] - ring[i]
        if float(np.linalg.norm(d)) < 4.0:
            continue
        ang = float(np.arctan2(d[1], d[0]))
        if ang < 0.0:
            ang += np.pi
        if ang >= np.pi:
            ang -= np.pi
        thetas.add(round(ang, 6))
    pxz = pool[:, [0, 2]]
    raw: list[tuple] = []
    seen: set[tuple] = set()
    for th in thetas:
        loc = _world_to_local(pxz, float(th), origin)
        walls = _ridge_walls_in_frame(loc[:, 0], loc[:, 1], bin_w=bin_w, min_len=min_len)
        if len(walls) < 2:
            continue
        walls = sorted(walls, key=lambda w: w[0])
        z = loc[:, 1]
        zmin = float(np.min(z))
        zmax = float(np.max(z))
        edges = np.arange(zmin, zmax + bin_w + 1e-9, bin_w)
        hist, edges = np.histogram(z, bins=edges) if len(edges) >= 2 else (np.array([]), edges)
        for i in range(len(walls)):
            zc1, len1, n1, thin1, lo1, hi1 = walls[i]
            for j in range(i + 1, len(walls)):
                zc2, len2, n2, thin2, lo2, hi2 = walls[j]
                width = abs(float(zc2) - float(zc1))
                if width < 3.5 or width > 16.0:
                    continue
                ov_lo = max(lo1, lo2)
                ov_hi = min(hi1, hi2)
                overlap = float(ov_hi - ov_lo)
                max_span = max(float(len1), float(len2))
                # 与 _opposite_wall_offset 一致：薄而密的对侧脊允许略短，
                # 但最短仍 7.5 m，以免 L 的短内墙配成长翼。
                min_ov = max(7.5, 0.60 * max_span)
                thin_long = 0.0
                # 薄度用全量中段的同一口径判：池内（形内/距环 2 m）会把
                # 近旁共墙与填面算进 ±2 m 基线，把真长立面压到门槛以下。
                if (max(float(len1), float(len2)) >= 16.0
                        and float(width) <= 10.0):
                    try:
                        tf1, _tn1 = _full_mid_ridge_thinness(
                            mid, float(th), origin, zc1, lo1, hi1)
                        tf2, _tn2 = _full_mid_ridge_thinness(
                            mid, float(th), origin, zc2, lo2, hi2)
                        thin_long = float(max(tf1, tf2))
                    except Exception:
                        thin_long = 0.0
                if min(float(thin1), float(thin2)) >= 0.45:
                    min_ov = max(7.5, 0.30 * max_span)
                elif (max(float(len1), float(len2)) >= 16.0
                      and max(float(thin1), float(thin2), thin_long) >= 0.36
                      and float(width) <= 10.0):
                    # 一条够长薄脊的对侧常因门洞/遮挡只量到部分占用。
                    # 0.60×长跨会把 8 m 级紧距的真立面对挡在池外；
                    # 后续 _refine_wall_pair_span 仍按长立面取跨。
                    min_ov = max(7.5, 0.40 * max_span)
                if overlap < min_ov:
                    continue
                contrast = 1.0
                if len(hist) > 0:
                    between = (edges[:-1] >= min(zc1, zc2) + 0.6) & (
                        edges[:-1] < max(zc1, zc2) - 0.6)
                    if np.any(between):
                        valley = float(np.median(hist[between]))
                        contrast = min(float(n1), float(n2)) / max(valley, 1.0)
                key = (round(float(th), 3), round(float(zc1), 2), round(float(zc2), 2))
                if key in seen:
                    continue
                seen.add(key)
                raw.append((float(overlap) * float(min(n1, n2)), contrast,
                            float(th), zc1, zc2, ov_lo, ov_hi, origin,
                            overlap, width, n1, n2, thin1, thin2))
    if not raw:
        return
    # 不要只按 overlap*min(n) 取前 24：场地填面切片点数极大，会把紧而密
    # 的真立面挤出复评名单。薄/高对比/偏窄的对必须进复评，再补一批点数头名。
    thinish = [r for r in raw
               if min(float(r[12]), float(r[13])) >= 0.36
               and (float(r[1]) >= 1.2 or float(r[9]) <= 10.0)]
    thinish.sort(key=lambda r: (float(r[1]), min(float(r[12]), float(r[13])),
                                -float(r[9]), float(r[0])),
                 reverse=True)
    by_n = sorted(raw, key=lambda r: float(r[0]), reverse=True)
    picked: list[tuple] = []
    seen_pick: set[tuple] = set()
    for rec in thinish[:32] + by_n[:16]:
        key = (round(float(rec[2]), 3), round(float(rec[3]), 2),
               round(float(rec[4]), 2))
        if key in seen_pick:
            continue
        seen_pick.add(key)
        picked.append(rec)
    rescored: list[tuple] = []
    for rec in picked:
        _s, contrast, th, zc1, zc2, ov_lo, ov_hi, origin, overlap, width, n1, n2, thin1, thin2 = rec
        refined = _refine_wall_pair_span(mid, float(th), origin, float(zc1), float(zc2))
        if refined is not None:
            ov_lo, ov_hi, n1, n2 = refined
            overlap = float(ov_hi) - float(ov_lo)
            if overlap < 7.5:
                continue
        t1, n1f = _full_mid_ridge_thinness(mid, th, origin, zc1, ov_lo, ov_hi)
        t2, n2f = _full_mid_ridge_thinness(mid, th, origin, zc2, ov_lo, ov_hi)
        thin_ok = (t1 >= 0.36 and t2 >= 0.36)
        is_hi = contrast >= 1.35
        # 全量薄脊优先于宽而厚的填面切片；同薄度时先更窄的立面距。
        # 实心体量没有薄对时再取更宽台地外沿。
        # 膨胀世界轴种子上的 0/90° 填面长条不要压过斜向紧立面：先记下薄度，
        # 若存在够长的非种子轴向紧对，再给它们排序加分。
        score = (1 if thin_ok else 0,
                 1 if is_hi else 0,
                 float(min(t1, t2)),
                 -float(width),
                 float(overlap) * float(min(n1f, n2f)) if thin_ok or is_hi else float(width),
                 float(overlap))
        pair = (float(th), float(zc1), float(zc2), float(ov_lo), float(ov_hi),
                origin, float(overlap), float(width), int(n1), int(n2))
        rescored.append((score, pair, (t1, t2)))
    try:
        seed_th = float(_dominant_edge_angle(ring))
    except Exception:
        seed_th = 0.0
    max_seed_tight = 0.0
    max_off_len = 0.0
    for _sc, pr, thins in rescored:
        _th, _z1, _z2, _lo, _hi, _or, ln, wd, _n1, _n2 = pr
        thin_ok = min(float(thins[0]), float(thins[1])) >= 0.36
        if not (thin_ok and float(wd) <= 10.0):
            continue
        if _along_seed_axis(float(_th), seed_th):
            if float(ln) > max_seed_tight:
                max_seed_tight = float(ln)
        elif float(ln) > max_off_len:
            max_off_len = float(ln)
    off_bar = max(18.0, 0.80 * max(max_seed_tight, 1.0))
    has_strong_off = max_off_len >= off_bar
    if has_strong_off:
        reranked = []
        for _sc, pr, thins in rescored:
            _th, _z1, _z2, _lo, _hi, _or, ln, wd, _n1, _n2 = pr
            thin_ok = min(float(thins[0]), float(thins[1])) >= 0.36
            off_pref = 1 if (thin_ok and float(wd) <= 10.0
                             and (not _along_seed_axis(float(_th), seed_th))
                             and float(ln) >= off_bar) else 0
            # thin_ok 仍第一；斜向够长紧对优先于种子轴向填面长条
            score = (int(_sc[0]), off_pref) + tuple(_sc[1:])
            reranked.append((score, pr, thins))
        rescored = reranked
    rescored.sort(key=lambda r: r[0], reverse=True)
    for _score, pair, _thins in rescored:
        yield pair


def _detect_supported_wall_pair(
        mid: np.ndarray, poly: np.ndarray,
        bin_w: float = 0.50, min_len: float = 8.0
        ) -> tuple | None:
    """在足迹附近的中段点里找一对平行、对向的立面墙，而不是单条最长场地边。

    一对墙必须：间距 3.5–16 m、沿向重叠足够（相对较长的那条，避免 25 m
    场地边配一条 8 m 团块）、并且全量薄度/对比度优先于膨胀填面切片。
    返回 (theta, zc_a, zc_b, x_lo, x_hi, origin, length, width, n_a, n_b)。
    """
    for pair in _iter_supported_wall_pairs(mid, poly, bin_w=bin_w, min_len=min_len):
        return pair
    return None


def _refine_wall_pair_span(mid: np.ndarray, th: float, origin: np.ndarray,
                           zc1: float, zc2: float, band: float = 0.70
                           ) -> tuple | None:
    """在全量中段点上重测两条平行墙的沿向连续段，取并集。"""
    if mid is None or len(mid) < 40:
        return None
    loc = _world_to_local(mid[:, [0, 2]], float(th), np.asarray(origin, np.float64))
    runs = []
    for zc in (float(zc1), float(zc2)):
        m = np.abs(loc[:, 1] - zc) <= float(band)
        run = _bridged_facade_span(loc[m, 0])
        if run is None:
            return None
        runs.append(run)
    # 短侧墙只要在长立面上有足够重叠，拟合用长立面长度，不要把
    # 22 m 立面裁成与短配 10 m 的重叠。并集仍不用：单侧场地边会撑出真山墙。
    len1 = float(runs[0][1] - runs[0][0])
    len2 = float(runs[1][1] - runs[1][0])
    ov_lo = max(runs[0][0], runs[1][0])
    ov_hi = min(runs[0][1], runs[1][1])
    overlap = float(ov_hi - ov_lo)
    max_span = max(len1, len2)
    if overlap < 7.5:
        return None
    # 薄而密的对侧脊允许只覆盖长立面的一部分；重叠仍须达到 0.30×长边或 7.5 m
    # 只在对侧明显更短时用长立面（约 22 m 对 10 m）。
    # 若较短墙仍接近长墙（30 m 对 38 m 场地外延），仍用重叠，以免把
    # 薄度算进外延填点、让短碎片墙对排到真立面前面。
    if (max_span > overlap + 4.0
            and min(len1, len2) <= 0.70 * max_span
            and overlap >= max(7.5, 0.30 * max_span)):
        if len1 >= len2:
            lo, hi = float(runs[0][0]), float(runs[0][1])
        else:
            lo, hi = float(runs[1][0]), float(runs[1][1])
        return (lo, hi, int(runs[0][2]), int(runs[1][2]))
    return (float(ov_lo), float(ov_hi), int(runs[0][2]), int(runs[1][2]))



def _isolate_midheight_wall_support(mid: np.ndarray,
                                    wall_pts: np.ndarray | None = None,
                                    ground_y: float | None = None,
                                    eaves_y: float | None = None,
                                    cell: float = 0.30,
                                    min_points: int = 8000
                                    ) -> np.ndarray:
    """从场地级中段点里只留立面/竖直墙证据，去掉填面圆盘。

    `_midheight_y_mask` 只做高度窗，墙点若是整场点云，种子可达百万级；
    再按膨胀足迹内+2 m 取池，0.90 m 墙带仍是填实厚板。本函数在切墙带和
    法向尖峰核之前按格筛选：
    - 有全高度墙点时，竖直延续是必要条件，但不够：实景点云几乎处处有
      高度，整场填实会连成一块 >6 m 的连通域。必须再留平面薄脊/局部
      过密核，并丢掉包围盒填充高的胖连通域。
    - 点云本身只有中段高度（合成小样）时，只留平面薄脊。
    mid<8000 原样返回。
    """
    mid = np.asarray(mid, np.float64)
    if mid is None or len(mid) < int(min_points):
        return mid if mid is not None else np.zeros((0, 3), np.float64)
    gy = float(ground_y) if ground_y is not None else float(np.min(mid[:, 1]))
    ey = float(eaves_y) if eaves_y is not None else float(np.max(mid[:, 1]))
    h = max(ey - gy, 1.0)
    y0 = gy + min(3.2, 0.45 * h)
    y1 = ey - 0.50
    if y1 <= y0 + 0.6:
        y0, y1 = gy + 0.40, ey - 0.30
    cs = float(cell)
    xz = mid[:, [0, 2]]
    lo = xz.min(axis=0) - cs
    hi = xz.max(axis=0) + cs
    nx = int(min(1600, max(8, np.ceil((hi[0] - lo[0]) / cs) + 1)))
    nz = int(min(1600, max(8, np.ceil((hi[1] - lo[1]) / cs) + 1)))
    ix = np.clip(np.floor((xz[:, 0] - lo[0]) / cs).astype(np.int32), 0, nx - 1)
    iz = np.clip(np.floor((xz[:, 1] - lo[1]) / cs).astype(np.int32), 0, nz - 1)
    mid_cnt = np.zeros((nz, nx), np.int32)
    np.add.at(mid_cnt, (iz, ix), 1)
    mid_f = mid_cnt.astype(np.float32)
    k = int(round(1.8 / cs)) | 1
    k = max(5, min(k, 21))
    yy, xx = np.ogrid[:k, :k]
    cy = cx = k // 2
    disk = (((yy - cy) ** 2 + (xx - cx) ** 2) <= (k * 0.5) ** 2).astype(np.float32)
    disk_n = float(disk.sum())
    disk_sum = cv2.filter2D(mid_f, -1, disk, borderType=cv2.BORDER_CONSTANT)
    disk_area = max(disk_n * cs * cs, 1e-6)
    occ = (mid_cnt > 0).astype(np.float32)
    fillf = cv2.filter2D(occ, -1, disk, borderType=cv2.BORDER_CONSTANT) / max(disk_n, 1.0)
    excess = mid_f / np.maximum(disk_sum / max(disk_n, 1.0), 1.0)
    best = np.zeros((nz, nx), np.float32)
    sw = max(1, int(round(0.30 / cs)))
    sl = max(3, int(round(1.80 / cs)))
    ks = 2 * sl + 1
    for ang in (0, 30, 45, 60, 90, 120, 135, 150):
        kern = np.zeros((ks, ks), np.float32)
        yy, xx = np.ogrid[-sl:sl + 1, -sl:sl + 1]
        rad = np.deg2rad(ang)
        along = xx * np.cos(rad) + yy * np.sin(rad)
        across = -xx * np.sin(rad) + yy * np.cos(rad)
        kern[(np.abs(across) <= sw + 0.25) & (np.abs(along) <= sl + 0.25)] = 1.0
        kn = float(kern.sum())
        if kn < 2:
            continue
        thin_sum = cv2.filter2D(mid_f, -1, kern, borderType=cv2.BORDER_CONSTANT)
        contrast = (thin_sum / max(kn * cs * cs, 1e-6)) / np.maximum(
            disk_sum / disk_area, 1e-3)
        best = np.maximum(best, contrast)
    use_vertical = False
    vert_ok = np.ones((nz, nx), dtype=bool)
    if wall_pts is not None and len(wall_pts) >= 100:
        w = np.asarray(wall_pts, np.float64)
        wy = w[:, 1]
        n_out = int(np.sum((wy < (y0 - 0.25)) | (wy > (y1 + 0.25))))
        # 用绝对点数触发：中段填面会把 n_out/N 稀释掉
        if n_out >= 500:
            use_vertical = True
            below = np.zeros((nz, nx), np.int32)
            above = np.zeros((nz, nx), np.int32)
            wix = np.floor((w[:, 0] - lo[0]) / cs).astype(np.int32)
            wiz = np.floor((w[:, 2] - lo[1]) / cs).astype(np.int32)
            inb = (wix >= 0) & (wix < nx) & (wiz >= 0) & (wiz < nz)
            blo = inb & (wy < (y0 - 0.25))
            ahi = inb & (wy > (y1 + 0.25))
            if np.any(blo):
                np.add.at(below, (wiz[blo], wix[blo]), 1)
            if np.any(ahi):
                np.add.at(above, (wiz[ahi], wix[ahi]), 1)
            vert_raw = ((below + above) >= 3).astype(np.uint8)
            vert_ok = cv2.dilate(
                vert_raw, np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    occupied = mid_cnt > 0
    thin = best >= 1.45
    peak = excess >= 1.35
    if use_vertical:
        # 竖直 +（薄脊/局部过密/非填面），再在连通域上丢掉胖填块
        keep_cell = occupied & vert_ok & (thin | peak | (fillf <= 0.40))
    else:
        keep_cell = occupied & thin
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(
        keep_cell.astype(np.uint8), connectivity=8)
    keep_cc = np.zeros_like(keep_cell)
    min_run = 6.0
    max_fill = 0.28
    max_thick = 2.5
    for i in range(1, nlab):
        ww = float(stats[i, cv2.CC_STAT_WIDTH]) * cs
        hh = float(stats[i, cv2.CC_STAT_HEIGHT]) * cs
        area = float(stats[i, cv2.CC_STAT_AREA]) * cs * cs
        bbox = max(ww * hh, 1e-6)
        if max(ww, hh) >= min_run and (
                (area / bbox) <= max_fill or min(ww, hh) <= max_thick):
            keep_cc[lab == i] = True
    kept = mid[keep_cc[iz, ix]]
    if len(kept) < 20:
        return mid[:0].reshape(0, 3)
    return kept

def _midheight_wall_tubes(wall_pts: np.ndarray, ground_y: float, eaves_y: float,
                          a: np.ndarray, t: np.ndarray, n: np.ndarray,
                          length: float, opp: float,
                          along_pad: float = 2.5, radius: float = 0.22
                          ) -> np.ndarray:
    """沿已找到的墙线采细管中段点，不要 0.90 m 填实带里的 70%。

    先在全高度点上按到主立面/对侧/山墙线的平面距离收细管，再套中段
    高度窗。若点云在中段窗外仍有竖直延续，只留这些格子里的中段点，
    以丢掉贴墙的中段填皮。合成小样 mid<50000 不走这里，仍用满 0.90 m 带。
    """
    w = np.asarray(wall_pts, np.float64)
    if len(w) < 20:
        return w[:0].reshape(0, 3)
    a = np.asarray(a, np.float64).reshape(2)
    t = np.asarray(t, np.float64)
    nvec = np.asarray(n, np.float64)
    ln = float(length)
    r = float(radius)

    def _in_tube(pts: np.ndarray) -> np.ndarray:
        rel = pts[:, [0, 2]] - a
        along = rel @ t
        across = rel @ nvec
        in_span = ((along >= -float(along_pad))
                   & (along <= ln + float(along_pad)))
        longs = in_span & ((np.abs(across) <= r)
                           | (np.abs(across - float(opp)) <= r))
        gables = (((np.abs(along) <= r) | (np.abs(along - ln) <= r))
                  & (across >= -r) & (across <= float(opp) + r))
        return longs | gables

    mid = _midheight_y_mask(w, ground_y, eaves_y)
    if len(mid) < 20:
        return mid[:0].reshape(0, 3)
    tube_mid = mid[_in_tube(mid)]
    if len(tube_mid) < 20:
        return mid[:0].reshape(0, 3)
    gy, ey = float(ground_y), float(eaves_y)
    h = max(ey - gy, 1.0)
    y0 = gy + min(3.2, 0.45 * h)
    y1 = ey - 0.50
    if y1 <= y0 + 0.6:
        y0, y1 = gy + 0.40, ey - 0.30
    wy = w[:, 1]
    n_out = int(np.sum((wy < (y0 - 0.25)) | (wy > (y1 + 0.25))))
    if n_out >= 500 and len(tube_mid) >= 8000:
        cell = 0.30
        xz = tube_mid[:, [0, 2]]
        lo = xz.min(axis=0) - cell
        hi = xz.max(axis=0) + cell
        nx = int(min(800, max(4, np.ceil((hi[0] - lo[0]) / cell) + 1)))
        nz = int(min(800, max(4, np.ceil((hi[1] - lo[1]) / cell) + 1)))
        ix = np.clip(np.floor((xz[:, 0] - lo[0]) / cell).astype(np.int32), 0, nx - 1)
        iz = np.clip(np.floor((xz[:, 1] - lo[1]) / cell).astype(np.int32), 0, nz - 1)
        below = np.zeros((nz, nx), np.int32)
        above = np.zeros((nz, nx), np.int32)
        tube_all = w[_in_tube(w)]
        if len(tube_all) >= 20:
            wix = np.floor((tube_all[:, 0] - lo[0]) / cell).astype(np.int32)
            wiz = np.floor((tube_all[:, 2] - lo[1]) / cell).astype(np.int32)
            inb = (wix >= 0) & (wix < nx) & (wiz >= 0) & (wiz < nz)
            blo = inb & (tube_all[:, 1] < (y0 - 0.25))
            ahi = inb & (tube_all[:, 1] > (y1 + 0.25))
            if np.any(blo):
                np.add.at(below, (wiz[blo], wix[blo]), 1)
            if np.any(ahi):
                np.add.at(above, (wiz[ahi], wix[ahi]), 1)
            vert = ((below + above) >= 3).astype(np.uint8)
            vert = cv2.dilate(vert, np.ones((3, 3), np.uint8), iterations=1)
            tube_mid = tube_mid[vert[iz, ix].astype(bool)]
    if len(tube_mid) < 20:
        return mid[:0].reshape(0, 3)
    # 贴墙的竖直填皮可以在 0.22 m 细管里仍堆到数十万点；按格限额
    # 收到数万级墙点，不要把 70 万填皮交给拟合。
    tube_mid = _cap_points_per_cell(tube_mid, cell=0.30, max_per_cell=32,
                                    max_total=40000)
    if len(tube_mid) < 20:
        return mid[:0].reshape(0, 3)
    return tube_mid


def _cap_points_per_cell(pts: np.ndarray, cell: float = 0.30,
                         max_per_cell: int = 32, max_total: int = 40000
                         ) -> np.ndarray:
    """细管中段按平面格限额，保留沿墙分布，限制场地规模点数。"""
    p = np.asarray(pts, np.float64)
    if len(p) <= int(max_total):
        return p
    cell = max(float(cell), 1e-3)
    xz = p[:, [0, 2]]
    lo = xz.min(axis=0)
    ix = np.floor((xz[:, 0] - lo[0]) / cell).astype(np.int64)
    iz = np.floor((xz[:, 1] - lo[1]) / cell).astype(np.int64)
    key = (ix << 32) ^ (iz & np.int64(0xffffffff))
    order = np.argsort(key, kind="mergesort")
    key_s = key[order]
    breaks = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    kept = []
    n = len(order)
    cap_c = max(int(max_per_cell), 1)
    for i, b in enumerate(breaks):
        e = breaks[i + 1] if i + 1 < len(breaks) else n
        grp = order[b:e]
        if len(grp) <= cap_c:
            kept.append(grp)
        else:
            sel = np.linspace(0, len(grp) - 1, cap_c).astype(np.int32)
            kept.append(grp[sel])
    out = p[np.concatenate(kept)] if kept else p[:0].reshape(0, 3)
    cap_t = max(int(max_total), 1)
    if len(out) > cap_t:
        sel = np.linspace(0, len(out) - 1, cap_t).astype(np.int32)
        out = out[sel]
    return out


def _iter_supported_corridor_mids(wall_pts: np.ndarray, poly: np.ndarray,
                                     ground_y: float, eaves_y: float,
                                     along_pad: float = 2.5,
                                     inward: float = 14.0,
                                     outward: float = 1.2,
                                     log=None
                                     ) -> np.ndarray:
    """用最长中段立面墙和对侧峰值采四条墙带，不要膨胀足迹走廊。

    inward 参数保留是为了兼容旧调用，宽度改由对侧立面峰值决定，不再用
    足迹法向跨度或固定 6–16 m 走廊去灌场地中段点。一层附属棚仍被高度窗滤掉。
    """
    del inward  # width comes from the opposite-wall peak, not a dilation
    mid = _midheight_y_mask(wall_pts, ground_y, eaves_y)
    if len(mid) < 20:
        return
    _log(log, f"LOD2：中段体量 mid={len(mid)}")
    # 不在走廊里自动隔离：该栋体量中段仍可达约百万（膨胀足迹内填实），
    # 隔离会把 21–25 m 真立面脊抹掉，却几乎不减点。隔离函数仍留给合成回归。
    # 薄墙核由墙对搜索 + 尖峰核承担。
    a = t = n = None
    ln = None
    opp = None
    src = None
    global _LAST_ACCEPTED_WALL_PAIR
    _LAST_ACCEPTED_WALL_PAIR = None
    site_scale = 200000
    pair_list = list(_iter_supported_wall_pairs(mid, poly))
    # 不要先收下 10 m 短紧对，挡住后面 21–25 m 同宽长立面或 detect 退路。
    # 紧对长度只在相近朝向里比：世界轴 25.9 m 填面长条不得把斜向立面判成偏短。
    tight_refs: list[tuple[float, float]] = []
    for pr in pair_list:
        _th, _ln, _wd = float(pr[0]), float(pr[6]), float(pr[7])
        _log(log, f"LOD2：墙对池 theta={np.degrees(_th):.1f}° "
             f"len={_ln:.1f} opp={_wd:.2f}")
        if _wd <= 10.0:
            tight_refs.append((_th, _ln))
    for pair in pair_list:
        th, zc1, zc2, x_lo, x_hi, origin, length, width, _n1, _n2 = pair
        a_try = _local_to_world(
            np.array([[float(x_lo), float(zc1)]], np.float64),
            float(th), np.asarray(origin, np.float64))[0]
        t_try = np.array([np.cos(th), np.sin(th)], np.float64)
        n_try = np.array([-t_try[1], t_try[0]], np.float64)
        if float(zc2) < float(zc1):
            n_try = -n_try
        pad = 0.25
        a_try = np.asarray(a_try, np.float64) - pad * t_try
        ln_try = float(length) + 2.0 * pad
        opp_try = abs(float(zc2) - float(zc1)) + 2.0 * pad
        # 已有更长紧对时，宽而短的 13×12 填面对也不能抢先被细管收下。
        max_tight_len = 0.0
        for tth, tln in tight_refs:
            if _axis_abs_delta(float(th), float(tth)) <= np.deg2rad(12.0):
                if tln > max_tight_len:
                    max_tight_len = tln
        if (max_tight_len >= ln_try + 6.0
                and ln_try < 0.75 * max_tight_len):
            _log(log, f"LOD2：立面墙带偏短 mid 待定 theta={np.degrees(float(th)):.1f}° "
                 f"len={ln_try:.1f} opp={opp_try:.2f} "
                 f"已有紧对 {max_tight_len:.1f} m，试下一对")
            continue
        # 已找到墙对后，大中段改走墙线细管，不要对 0.90 m 填实带做 70% 核。
        # 合成小样 mid<50000 仍用满 0.90 m 带（9000 级邻域回归也走这条）。
        band_try = _keep_facade_wall_bands(
            mid, a_try, t_try, n_try, ln_try, float(opp_try),
            along_pad, outward=0.90, band=0.90)
        t1, _n1f = _full_mid_ridge_thinness(mid, th, origin, zc1, x_lo, x_hi)
        t2, _n2f = _full_mid_ridge_thinness(mid, th, origin, zc2, x_lo, x_hi)
        keep_frac = 1.0
        if len(mid) >= 50000:
            kept_try = _midheight_wall_tubes(
                wall_pts, ground_y, eaves_y,
                a_try, t_try, n_try, ln_try, float(opp_try), along_pad)
            n_band = max(len(band_try), 1)
            keep_frac = len(kept_try) / n_band
            if len(kept_try) < 20:
                _log(log, f"LOD2：立面细管过稀 mid={len(kept_try)} "
                     f"band={len(band_try)} theta={np.degrees(float(th)):.1f}° "
                     f"len={ln_try:.1f} opp={opp_try:.2f} "
                     f"thin={min(t1, t2):.2f}，试下一对")
                continue
            _log(log, f"LOD2：立面细管 mid={len(kept_try)} band={len(band_try)} "
                 f"keep={keep_frac:.2f} theta={np.degrees(float(th)):.1f}° "
                 f"len={ln_try:.1f} opp={opp_try:.2f} "
                 f"thin={min(t1, t2):.2f}")
        else:
            kept_try = band_try
        fat = len(kept_try) > site_scale
        if len(mid) < 50000:
            fat = fat or (min(t1, t2) < 0.36 and len(kept_try) > 30000)
        if fat:
            _log(log, f"LOD2：立面墙带过厚 mid={len(kept_try)} "
                 f"keep={keep_frac:.2f} theta={np.degrees(float(th)):.1f}° "
                 f"len={ln_try:.1f} opp={opp_try:.2f} "
                 f"thin={min(t1, t2):.2f}，试下一对")
            continue
        # 墙带之间若仍是场地级填充，说明这是填面切片而不是薄墙立面。
        # 合成小样点数远低于阈值，不会走这条。
        # 细管路径不要再用整段中段的夹心密度把 21–26 m 真立面否掉：
        # 膨胀体量内部本来就是填实的，夹心计数会虚高。
        if len(mid) < 50000 and len(kept_try) >= 80000:
            z0b = min(float(zc1), float(zc2)) + 0.80
            z1b = max(float(zc1), float(zc2)) - 0.80
            if z1b - z0b >= 2.0:
                locb = _world_to_local(mid[:, [0, 2]], float(th), origin)
                along_b = ((locb[:, 0] >= float(x_lo) - along_pad)
                           & (locb[:, 0] <= float(x_hi) + along_pad))
                n_bet = int(np.sum(along_b & (locb[:, 1] >= z0b) & (locb[:, 1] < z1b)))
                if n_bet >= 50000:
                    area_b = (z1b - z0b) * max(float(ln_try), 1.0)
                    area_w = max(4.0 * 0.90 * max(float(ln_try), 1.0), 1.0)
                    if (n_bet / area_b) >= 0.65 * (len(kept_try) / area_w):
                        _log(log, f"LOD2：立面墙带夹心过密 mid={len(kept_try)} between={n_bet} "
                             f"len={ln_try:.1f} opp={opp_try:.2f}，试下一对")
                        continue
        if len(kept_try) >= 20:
            _LAST_ACCEPTED_WALL_PAIR = pair
            a, t, n, ln, opp, src = a_try, t_try, n_try, ln_try, opp_try, "pair"
            kept = kept_try
            _log(log, f"LOD2：立面墙带 mid={len(kept)} "
                 f"theta={np.degrees(float(th)):.1f}° facade_len={ln:.1f} "
                 f"opp={float(opp):.2f} src=pair keep={keep_frac:.2f} "
                 f"thin={min(t1, t2):.2f}")
            yield kept
            continue
    # 前面的墙对只是候选；即使已经 yield 过，也要再试 detect（如 25.6×7.75），
    # 供拟合在真 L / 未通过之后改用后续中段。
    a = t = n = None
    ln = None
    opp = None
    src = None
    zc_opp = None
    if True:
        # 次选：单条检测立面 + 对侧峰值（实心体量/只有一条清晰墙时）
        det = _detect_longest_midheight_facade(mid, poly)
        edge_used = False
        if det is not None:
            _length, _cnt, th, zc, x_lo, x_hi, origin = det
            _log(log, f"LOD2：detect 立面 theta={np.degrees(float(th)):.1f}° "
                 f"len={float(_length):.1f} n={int(_cnt)}")
            a = _local_to_world(
                np.array([[float(x_lo), float(zc)]], np.float64),
                float(th), np.asarray(origin, np.float64))[0]
            t = np.array([np.cos(th), np.sin(th)], np.float64)
            n = np.array([t[1], -t[0]], np.float64)
            ln = float(x_hi) - float(x_lo)
        else:
            edge = _longest_supported_edge(poly, wall_pts, ground_y, eaves_y)
            if edge is None:
                return
            _eln, a, b, d, _occ = edge
            ln = float(np.linalg.norm(d))
            if ln < 1e-6:
                return
            t = d / ln
            n = np.array([t[1], -t[0]], np.float64)
            a = np.asarray(a, np.float64)
            edge_used = True
            th = float(np.arctan2(float(t[1]), float(t[0])))
            if th < 0.0:
                th += np.pi
        xz = mid[:, [0, 2]]
        rel = xz - np.asarray(a, np.float64).reshape(2)
        along = rel @ t
        across = rel @ n
        in_span = ((along >= -float(along_pad)) & (along <= ln + float(along_pad)))
        interior = in_span & (along >= 2.0) & (along <= ln - 2.0)
        if int(interior.sum()) < 20:
            interior = in_span
        facade_count = int(np.sum(in_span & (np.abs(across) <= 0.45)))
        acc = across[interior]
        aln = along[interior]
        pos = _opposite_wall_offset(aln, acc, ln, max(facade_count, 1))
        neg = _opposite_wall_offset(aln, -acc, ln, max(facade_count, 1))
        chosen = None
        if pos is not None and neg is not None:
            chosen = ("pos", pos) if pos[1] >= neg[1] else ("neg", neg)
        elif pos is not None:
            chosen = ("pos", pos)
        elif neg is not None:
            chosen = ("neg", neg)
        zc_opp = None
        if chosen is not None:
            side, (opp, _pc) = chosen
            if side == "neg":
                n = -n
                if not edge_used:
                    zc_opp = float(zc) + float(opp)
            elif not edge_used:
                zc_opp = float(zc) - float(opp)
            src = "edge" if edge_used else "detect"
    if opp is None or a is None or ln is None:
        # 对侧没找到时不要退回膨胀外环晕圈或一条被场地填满的 ±1.2 m 带
        _log(log, "LOD2：立面墙带无平行墙对，放弃中段走廊")
        return
    band = _keep_facade_wall_bands(
        mid, a, t, n, ln, float(opp), along_pad, outward=0.90, band=0.90)
    tdet = None
    if src == "detect" and zc_opp is not None:
        t1, _ = _full_mid_ridge_thinness(mid, th, origin, zc, x_lo, x_hi)
        t2, _ = _full_mid_ridge_thinness(mid, th, origin, zc_opp, x_lo, x_hi)
        tdet = min(t1, t2)
    keep_frac = 1.0
    if len(mid) >= 50000:
        kept = _midheight_wall_tubes(
            wall_pts, ground_y, eaves_y, a, t, n, ln, float(opp), along_pad)
        n_band = max(len(band), 1)
        keep_frac = len(kept) / n_band
        extra = f" thin={tdet:.2f}" if tdet is not None else ""
        _log(log, f"LOD2：立面细管 mid={len(kept)} band={len(band)} "
             f"keep={keep_frac:.2f} theta={np.degrees(float(th)):.1f}° "
             f"facade_len={ln:.1f} "
             f"opp={float(opp):.2f} src={src}{extra}")
        if len(kept) < 20:
            _log(log, f"LOD2：立面细管过稀 mid={len(kept)} src={src}，放弃")
            return
    else:
        kept = band
    # 细管后仍场地规模则放弃该对，不要用短 10×8 / 8×4 顶替。
    fat = len(kept) > 200000
    if len(mid) < 50000:
        if (not fat) and src != "pair" and len(kept) > 30000:
            if src == "detect" and tdet is not None and tdet >= 0.36:
                fat = False
            else:
                fat = True
    kf = f" keep={keep_frac:.2f}"
    if fat:
        extra = f" thin={tdet:.2f}" if tdet is not None else ""
        _log(log, f"LOD2：立面墙带过厚 mid={len(kept)} "
             f"theta={np.degrees(float(th)):.1f}° facade_len={ln:.1f} "
             f"opp={float(opp):.2f} src={src}{kf}{extra}，放弃")
        return
    if len(kept) >= 20:
        if src == "detect" and zc_opp is not None:
            _LAST_ACCEPTED_WALL_PAIR = (
                float(th), float(zc), float(zc_opp), float(x_lo), float(x_hi),
                origin, float(ln), float(opp), 0, 0)
        extra = f" thin={tdet:.2f}" if tdet is not None else ""
        _thdeg = ""
        try:
            _thdeg = f" theta={np.degrees(float(th)):.1f}°"
        except Exception:
            pass
        _log(log, f"LOD2：立面墙带 mid={len(kept)}{_thdeg} facade_len={ln:.1f} "
             f"opp={float(opp):.2f} src={src or 'pair'}{kf}{extra}")
        yield kept
        return
    _log(log, "LOD2：立面墙带过稀，放弃中段走廊")
    return


def _midheight_in_supported_corridor(wall_pts: np.ndarray, poly: np.ndarray,
                                     ground_y: float, eaves_y: float,
                                     along_pad: float = 2.5,
                                     inward: float = 14.0,
                                     outward: float = 1.2,
                                     log=None
                                     ) -> np.ndarray:
    """兼容入口：取第一条可接受的立面细管/墙带。拟合走迭代器以便真 L 后试下一对。"""
    del inward, outward
    for kept in _iter_supported_corridor_mids(
            wall_pts, poly, ground_y, eaves_y, along_pad=along_pad, log=log):
        return kept
    w = np.asarray(wall_pts, np.float64)
    return w[:0].reshape(0, 3)


def _fit_wall_supported_rectangle(poly: np.ndarray, wall_pts: np.ndarray,
                                  ground_y: float, eaves_y: float,
                                  log=None
                                  ) -> np.ndarray | None:
    """在若干候选主方向上，用中段立面点包络拟合有支撑的矩形。

    世界轴阶梯足迹本身的最小外接矩形往往仍是世界 AABB，必须靠立面点找回斜向主体。
    无支撑的外侧凸出（只有屋面点）不会把矩形撑开。
    山墙有门洞时其中一条短边占用会偏低，故平均占用门限略宽于四边最小值。
    """
    # 用立面墙带采中段点，不要用膨胀足迹走廊把整场灌进来。
    # 一对的拟合若因真 L / 占用未通过，必须试后续墙对和 detect，不能就此停住。
    area0 = max(_poly_area(poly), 1e-6)
    origin = np.asarray(poly, np.float64).mean(axis=0)
    def _occ_stats(rect, wall_l):
        occs = [
            _edge_midheight_occupancy(wall_l, rect[i], rect[(i + 1) % 4],
                                      ground_y, eaves_y,
                                      band=0.80, min_bin_pts=1)
            for i in range(4)
        ]
        return min(occs), float(np.mean(occs)), occs

    def _passes(mn, mean, ra, empty_q):
        if ra > 1.35 * area0:
            return False
        # 膨胀足迹可比真实立面矩形大很多；四边占用高且不空象限时允许收到核心。
        # 真 L 仍由 empty_q 与有支撑内墙守卫拦下。
        if ra < 0.50 * area0:
            if not (ra >= 0.28 * area0 and mn >= 0.62 and mean >= 0.72):
                return False
        if empty_q >= 1:
            return False
        if mn >= 0.50 and mean >= 0.62:
            return True
        return False

    def _fit_one(mid):
        anchors = []
        thetas = set()
        try:
            anchors.append(_principal_angle(mid[:, [0, 2]]))
            anchors.append(_principal_angle(poly))
            anchors.append(_dominant_edge_angle(poly))
            facade = _longest_supported_edge_angle(poly, wall_pts, ground_y, eaves_y)
            if facade is not None:
                anchors.append(facade)
            for a in anchors:
                thetas.add(round(float(a) % np.pi, 6))
        except Exception:
            pass
        for k in range(0, 180, 5):
            thetas.add(round(np.deg2rad(k), 6))
        thetas = {round(_snap_rect_theta(th, anchors), 6) for th in thetas}

        best = None
        near = None

        def _consider(th, rect, wall_l, src=""):
            nonlocal best, near
            if rect is None:
                return
            ra = _poly_area(rect)
            mn, mean, _occs = _occ_stats(rect, wall_l)
            empty_q = _rect_empty_quadrants(wall_l, rect, ground_y, eaves_y)
            fill = _rect_midheight_fill(wall_l, rect, ground_y, eaves_y)
            if not _passes(mn, mean, ra, empty_q):
                rec = (mn, mean, -abs(ra - area0), th, ra, empty_q, fill)
                if near is None or rec[:3] > near[:3]:
                    near = rec
                return
            ortho = 1.0 if _angle_diff_pi(th, 0.0) <= np.deg2rad(1.0) else 0.0
            score = (mn, mean, ortho, -ra)
            if best is None or score > best[0]:
                best = (score, th, rect, mn, mean, ra, empty_q, fill)

        def _pair_rect_passes(rect, mn, mean, ra, empty_q, occs) -> bool:
            """已缓存墙对矩形：两条长立面必须有支撑；山墙允许门洞拉低四边 min。

            不要把 0.50 的全局 min 门限降下去迁就世界轴外包。
            """
            if empty_q >= 1:
                return False
            if ra > 1.35 * area0 or ra < 0.28 * area0:
                return False
            # 收缩到 0.50×area0 以下时不再把四边最小值额外抬到 0.62：
            # 该矩形已由两条薄长脊给出，山墙门洞/共墙会合法拉低短边占用。
            # 仍要求平均 ≥0.62、两条长边 ≥0.50，真 L 由 empty_q 与
            # _supported_inner_jog 拦。
            if mean < 0.62:
                return False
            rr = np.asarray(rect, np.float64)
            lens = [float(np.linalg.norm(rr[(i + 1) % 4] - rr[i])) for i in range(4)]
            long_i = sorted(range(4), key=lambda i: -lens[i])[:2]
            if min(float(occs[i]) for i in long_i) < 0.50:
                return False
            return True

        # 平行墙对已经给出矩形，先评这条，避免被脏中段点的 1–99 包络撑歪。
        # 优先用走廊刚接受的那一对，不要在已裁过的 mid 上重新排序。
        pair = _LAST_ACCEPTED_WALL_PAIR or _detect_supported_wall_pair(mid, poly)
        if pair is not None:
            pth, zc1, zc2, x_lo, x_hi, porigin, pln, pwid, _n1, _n2 = pair
            z0, z1 = (min(zc1, zc2), max(zc1, zc2))
            pad = 0.25
            prect_p = np.array([[x_lo - pad, z0 - pad], [x_hi + pad, z0 - pad],
                                [x_hi + pad, z1 + pad], [x_lo - pad, z1 + pad]], np.float64)
            world = _local_to_world(prect_p, float(pth), np.asarray(porigin, np.float64))
            prect = _world_to_local(world, float(pth), origin)
            wall_p = mid.copy()
            wall_p[:, [0, 2]] = _world_to_local(mid[:, [0, 2]], float(pth), origin)
            ra = _poly_area(prect)
            mn, mean, occs = _occ_stats(prect, wall_p)
            empty_q = _rect_empty_quadrants(wall_p, prect, ground_y, eaves_y)
            fill = _rect_midheight_fill(wall_p, prect, ground_y, eaves_y)
            occ_s = ",".join(f"{v:.2f}" for v in occs)
            _log(log, f"LOD2：墙对矩形 theta={np.degrees(float(pth)):.1f}° "
                 f"area={ra:.1f} occ min={mn:.2f} mean={mean:.2f} "
                 f"empty_q={empty_q} fill={fill:.2f} occs={occ_s}")
            if _pair_rect_passes(prect, mn, mean, ra, empty_q, occs):
                world_out = _remove_spikes_and_backtracks(
                    _local_to_world(prect, float(pth), origin))
                return ((world_out, float(pth), mn, mean, ra, empty_q, fill), near)
            rec = (mn, mean, -abs(ra - area0), float(pth), ra, empty_q, fill)
            if near is None or rec[:3] > near[:3]:
                near = rec

        for th in thetas:
            loc = _world_to_local(mid[:, [0, 2]], th, origin)
            wall_l = mid.copy()
            wall_l[:, [0, 2]] = loc
            # 中段点不含无立面屋面凸出，1–99 分位即主体立面包络。
            # 占用外推容易越过真实外墙（带宽/空外点），这里不再外推。
            rect = _rect_from_point_envelope(loc, inset=0.0, lo_p=1.0, hi_p=99.0)
            if rect is None:
                continue
            ra = _poly_area(rect)
            mn, mean, _occs = _occ_stats(rect, wall_l)
            empty_q = _rect_empty_quadrants(wall_l, rect, ground_y, eaves_y)
            fill = _rect_midheight_fill(wall_l, rect, ground_y, eaves_y)
            if not _passes(mn, mean, ra, empty_q):
                rec = (mn, mean, -abs(ra - area0), th, ra, empty_q, fill)
                if near is None or rec[:3] > near[:3]:
                    near = rec
                continue
            # 高占用优先；接近世界轴略加分，避免 2° 误旋；再选更小矩形（不要吞凸出）
            ortho = 1.0 if _angle_diff_pi(th, 0.0) <= np.deg2rad(1.0) else 0.0
            score = (mn, mean, ortho, -ra)
            if best is None or score > best[0]:
                best = (score, th, rect, mn, mean, ra, empty_q, fill)
        if best is None:
            return None, near
        _score, th, rect, mn, mean, ra, empty_q, fill = best
        world = _remove_spikes_and_backtracks(_local_to_world(rect, th, origin))
        return (world, th, mn, mean, ra, empty_q, fill), near

    def _fail_extra(near):
        if near is None:
            return ""
        _mn, _mean, _da, _th, _ra, _eq, _fill = near
        return (f" 近失败 theta={np.degrees(_th):.1f}° area={_ra:.1f} "
                f"occ min={_mn:.2f} mean={_mean:.2f} empty_q={_eq} fill={_fill:.2f}")

    last_near = None
    last_n = 0
    any_mid = False
    for mid in _iter_supported_corridor_mids(
            wall_pts, poly, ground_y, eaves_y, log=log):
        any_mid = True
        last_n = len(mid)
        result, near = _fit_one(mid)
        if near is not None:
            last_near = near
        if result is None:
            _log(log, f"LOD2：立面矩形拟合未通过（mid={len(mid)} area0={area0:.1f}）"
                 f"{_fail_extra(near)}，试下一对")
            continue
        world, th, mn, mean, ra, empty_q, fill = result
        if _supported_inner_jog(poly, world, wall_pts, ground_y, eaves_y):
            # 真 L 守卫不放宽。仅当被拒的是低填充近世界轴外包（膨胀足迹
            # 被当成 AABB）时才试下一对；真 L 被高占用矩形切开则停止，保留 L。
            lim = np.deg2rad(8.0)
            near_axis = (_angle_diff_pi(th, 0.0) <= lim
                         or _angle_diff_pi(th, 0.5 * np.pi) <= lim)
            if near_axis and fill < 0.40:
                _log(log, "LOD2：立面矩形因有支撑内墙（真 L）放弃，试下一对")
                continue
            _log(log, "LOD2：立面矩形因有支撑内墙（真 L）放弃")
            break
        _log(log, f"LOD2：立面矩形拟合 theta={np.degrees(th):.1f}° "
             f"area={ra:.1f} (/{area0:.1f}) occ min={mn:.2f} mean={mean:.2f} "
             f"empty_q={empty_q} fill={fill:.2f} mid={len(mid)}")
        return world

    if not any_mid:
        near = _midheight_near_poly(wall_pts, poly, ground_y, eaves_y, band=1.5)
        if 20 <= len(near) <= 50000:
            result, nearinfo = _fit_one(near)
            if result is not None:
                world, th, mn, mean, ra, empty_q, fill = result
                if not _supported_inner_jog(poly, world, wall_pts, ground_y, eaves_y):
                    _log(log, f"LOD2：立面矩形拟合 theta={np.degrees(th):.1f}° "
                         f"area={ra:.1f} (/{area0:.1f}) occ min={mn:.2f} mean={mean:.2f} "
                         f"empty_q={empty_q} fill={fill:.2f} mid={len(near)}")
                    return world
            last_near = nearinfo
            last_n = len(near)
        elif len(near) > 50000:
            _log(log, f"LOD2：中段近邻 {len(near)} 过大，放弃晕圈退路")
            return None
        else:
            return None

    _log(log, f"LOD2：立面矩形拟合未通过（mid={last_n} area0={area0:.1f}）"
         f"{_fail_extra(last_near)}")
    return None


def _supported_inner_jog(poly: np.ndarray, fitted: np.ndarray,
                         wall: np.ndarray, gy: float, ey: float) -> bool:
    """原足迹是否有真 L 的支撑翼/内墙，而不是无立面支撑的外侧凸出。

    到拟合矩形边界的距离是无符号的：外侧无支撑凸出的中点也会 ≥0.80 m，
    不能据此当成内墙。真 L 的判据是：
    1) 原足迹的内折边有中段占用，且中点落在拟合矩形内部并离边 ≥0.80 m
       （外接矩形吞掉 L 缺口）；或
    2) 原足迹至少两条边明显落在拟合矩形外且有中段占用（主体矩形切掉了有墙的翼）。
    只有屋面点的外侧凸出两条短边通常没有中段占用，不会走 2)。
    """
    if fitted is None or len(fitted) < 4:
        return False
    ring = _loop_ring(np.asarray(fitted, np.float64))
    area_p = _poly_area(poly)
    area_f = max(_poly_area(fitted), 1e-6)
    inner = _interior_jog_segments(poly)
    # 拟合矩形只比原足迹大一点点时，里面的短折边多半是栅格台阶，不是真 L 翼
    substantial_notch = area_p <= 0.88 * area_f
    for a, b in inner:
        if not substantial_notch:
            break
        if float(np.linalg.norm(np.asarray(b, np.float64) - np.asarray(a, np.float64))) < 2.4:
            continue
        if _edge_midheight_occupancy(wall, a, b, gy, ey) < 0.22:
            continue
        mid = 0.5 * (np.asarray(a, np.float64) + np.asarray(b, np.float64))
        try:
            inside = bool(_point_in_poly(mid.reshape(1, 2), ring)[0])
        except Exception:
            inside = False
        if not inside:
            continue
        if float(_dist_to_ring(np.asarray(mid, np.float64).reshape(1, 2), ring)[0]) >= 0.80:
            return True
    # 有支撑的翼墙：至少两条原边明显在拟合矩形外且有中段点
    ring_p = _loop_ring(np.asarray(poly, np.float64))
    n_out = 0
    for i in range(len(ring_p)):
        a, b = ring_p[i], ring_p[(i + 1) % len(ring_p)]
        ln = float(np.linalg.norm(b - a))
        if ln < 1.8:
            continue
        mid = 0.5 * (np.asarray(a, np.float64) + np.asarray(b, np.float64))
        try:
            inside = bool(_point_in_poly(mid.reshape(1, 2), ring)[0])
        except Exception:
            inside = False
        if inside:
            continue
        if float(_dist_to_ring(np.asarray(mid, np.float64).reshape(1, 2), ring)[0]) < 0.80:
            continue
        if _edge_midheight_occupancy(wall, a, b, gy, ey) >= 0.28:
            n_out += 1
    return n_out >= 2


def _rect_candidate_ok(rect, wall, gy, ey, area0: float) -> bool:
    if rect is None or len(rect) < 4:
        return False
    ra = _poly_area(rect)
    if ra < 0.50 * area0 or ra > 1.35 * area0:
        return False
    mid = _midheight_near_poly(wall, rect, gy, ey, band=1.5)
    if len(mid) < 20:
        mid = _midheight_in_supported_corridor(wall, rect, gy, ey)
    if len(mid) < 20:
        mid = wall
    # occupancy in the rect's own frame
    th = _dominant_edge_angle(rect)
    origin = np.asarray(rect, np.float64).mean(axis=0)
    loc = _world_to_local(np.asarray(rect, np.float64), th, origin)
    wall_l = mid.copy()
    wall_l[:, [0, 2]] = _world_to_local(mid[:, [0, 2]], th, origin)
    occs = [
        _edge_midheight_occupancy(wall_l, loc[i], loc[(i + 1) % 4],
                                  gy, ey, band=0.80, min_bin_pts=1)
        for i in range(4)
    ]
    if min(occs) < 0.50 or float(np.mean(occs)) < 0.62:
        return False
    if _rect_empty_quadrants(wall_l, loc, gy, ey) >= 1:
        return False
    return True


def _wall_rect_search(poly: np.ndarray, wall: np.ndarray, gy: float,
                      ey: float, area0: float, log=None) -> np.ndarray | None:
    """在足迹边线里穷举轴对齐矩形，取四边全高且占用最高的一个。

    足迹被多体量粘连拉大成不规则块时，外接 AABB 一定超界；但真实墙线
    仍留在足迹边上。按线配对成矩形再验四边支撑，比“整块外接”稳。
    """
    # 只在足迹本身近似轴对齐时搜；斜向体量交给按立面方向的拟合，别硬掰成世界轴
    try:
        _th = float(_dominant_edge_angle(np.asarray(poly, np.float64))) % (0.5 * np.pi)
        if min(_th, 0.5 * np.pi - _th) > np.deg2rad(8.0):
            return None
    except Exception:
        return None
    # 只在足迹已明显不规则（≥10 顶点）时搜：简单足迹交给 AABB / 立面方向拟合
    if len(_loop_ring(np.asarray(poly, np.float64))) < 10:
        return None
    mid = _midheight_y_mask(wall, gy, ey)
    if len(mid) < 500:
        return None
    xs: list[float] = []
    zs: list[float] = []
    ring = _loop_ring(np.asarray(poly, np.float64))
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        if float(np.linalg.norm(b - a)) < 2.0:
            continue
        if abs(a[0] - b[0]) < 0.4:
            xs.append(float(a[0]))
        elif abs(a[1] - b[1]) < 0.4:
            zs.append(float(a[1]))

    def _dedup(v, tol=0.6):
        out: list[float] = []
        for x in sorted(v):
            if not out or x - out[-1] > tol:
                out.append(x)
        return out

    def _keep(vals, axis):
        res = []
        thr = 0.003 * len(mid)
        for v in vals:
            if int((np.abs(mid[:, axis] - v) <= 0.5).sum()) >= thr:
                res.append(v)
        return res

    xs = _keep(_dedup(xs), 0)[:8]
    zs = _keep(_dedup(zs), 2)[:8]
    if len(xs) < 2 or len(zs) < 2:
        return None
    best = None
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            x0, x1 = xs[i], xs[j]
            for k in range(len(zs)):
                for m in range(k + 1, len(zs)):
                    z0, z1 = zs[k], zs[m]
                    a = (x1 - x0) * (z1 - z0)
                    if a < 0.50 * area0 or a > 1.20 * area0:
                        continue
                    rect = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]])
                    occ = [_edge_midheight_occupancy(
                        wall, rect[q], rect[(q + 1) % 4], gy, ey, band=0.80)
                        for q in range(4)]
                    if min(occ) < 0.35 or float(np.mean(occ)) < 0.62:
                        continue
                    hfs = [_edge_height_frac(wall, rect[q], rect[(q + 1) % 4],
                                             gy, ey) for q in range(4)]
                    if min(hfs) < 0.75:
                        continue
                    # 每条边必须像薄墙：±0.45 m 内的点占 ±2.0 m 的比例
                    thins = []
                    for q in range(4):
                        a_ = rect[q]
                        b_ = rect[(q + 1) % 4]
                        t_ = b_ - a_
                        ln_ = float(np.linalg.norm(t_))
                        u_ = t_ / max(ln_, 1e-9)
                        rel_ = mid[:, [0, 2]] - a_
                        s_ = rel_ @ u_
                        d_ = np.linalg.norm(rel_ - s_[:, None] * u_, axis=1)
                        on_ = (s_ >= 0.0) & (s_ <= ln_)
                        n45 = int(((d_ <= 0.45) & on_).sum())
                        n20 = int(((d_ <= 2.0) & on_).sum())
                        thins.append(n45 / max(n20, 1))
                    if min(thins) < 0.50:
                        continue
                    # 支撑相同（0.01 内）时取更小的矩形：不吞旁边同高的体量
                    score = (round(float(np.mean(occ)), 2),
                             -float(a), float(min(occ)))
                    if best is None or score > best[0]:
                        best = (score, rect, float(a))
    if best is None:
        return None
    # 真 L：矩形若把有支撑的内折边吞进来，不能用（与既有守卫一致）。
    # 只对简单足迹（≤8 顶点）生效——粘连块的碎折边不是真 L 的内墙。
    if (len(_loop_ring(np.asarray(poly, np.float64))) <= 8
            and _supported_inner_jog(poly, best[1], wall, gy, ey)):
        _log(log, "LOD2：墙线矩形搜索命中有支撑内墙（真 L），放弃")
        return None
    _log(log, f"LOD2：墙线矩形搜索 area={best[2]:.1f} "
         f"occ mean={best[0][0]:.2f} min={best[0][1]:.2f}")
    return _loop_ring(_remove_spikes_and_backtracks(best[1]))


def _manual_step_footprint(poly: np.ndarray, wall: np.ndarray, gy: float,
                          ey: float, log=None) -> np.ndarray | None:
    """人工切分后保留正交台阶外形（照片上有凸起的那一侧）。

    与 _manual_wall_rect 的区别：不强收矩形，只把栅格小锯齿合并，
    保留 ≥1.2 m 的真实台阶；每条边都要有中段墙点（occ ≥0.45）。
    """
    q = _remove_spikes_and_backtracks(np.asarray(poly, np.float64))
    if len(q) < 4:
        return None
    q = _collapse_axis_stairs(q, min_step=1.2)
    q = _drop_skinny_bumps(q, min_width=1.15)
    q = _remove_spikes_and_backtracks(q)
    q = _loop_ring(q)
    if len(q) < 4 or len(q) > 12:
        return None
    area_q = _poly_area(q)
    if area_q < 0.55 * max(_poly_area(np.asarray(poly, np.float64)), 1e-6):
        return None
    ok = 0
    tot = 0
    for i in range(len(q)):
        a, b = q[i], q[(i + 1) % len(q)]
        if float(np.linalg.norm(b - a)) < 1.0:
            continue
        tot += 1
        if _edge_midheight_occupancy(wall, a, b, gy, ey, band=0.80) >= 0.45:
            ok += 1
    if tot < 4 or ok < tot - 1:
        return None
    _log(log, f"LOD2：人工切分后保留台阶外形 verts={len(q)} area={area_q:.1f} "
         f"边支撑 {ok}/{tot}")
    return q


def _manual_wall_rect(poly: np.ndarray, wall: np.ndarray, gy: float, ey: float,
                      log=None) -> np.ndarray | None:
    """人工切分后直接定墙线矩形：不做立面方向自由拟合。

    人工切的这块体量已经是单栋，四条墙线就在足迹边上；这里只按四边
    全高 + 中段占用挑最优轴对齐矩形，避免再被自由拟合转成斜向。
    """
    poly = np.asarray(poly, np.float64)
    area_p = max(_poly_area(poly), 1e-6)
    mid = _midheight_y_mask(wall, gy, ey)
    if len(mid) < 500:
        return None
    xs: list[float] = []
    zs: list[float] = []
    ring = _loop_ring(poly)
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        if float(np.linalg.norm(b - a)) < 2.0:
            continue
        if abs(a[0] - b[0]) < 0.4:
            xs.append(float(a[0]))
        elif abs(a[1] - b[1]) < 0.4:
            zs.append(float(a[1]))

    def _dedup(v, tol=0.6):
        out: list[float] = []
        for x in sorted(v):
            if not out or x - out[-1] > tol:
                out.append(x)
        return out

    def _keep(vals, axis):
        thr = 0.003 * len(mid)
        return [v for v in vals
                if int((np.abs(mid[:, axis] - v) <= 0.5).sum()) >= thr]

    xs = _keep(_dedup(xs), 0)[:8]
    zs = _keep(_dedup(zs), 2)[:8]
    if len(xs) < 2 or len(zs) < 2:
        return None
    best = None
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            x0, x1 = xs[i], xs[j]
            for k in range(len(zs)):
                for m in range(k + 1, len(zs)):
                    z0, z1 = zs[k], zs[m]
                    a = (x1 - x0) * (z1 - z0)
                    if a < 0.45 * area_p or a > 1.05 * area_p:
                        continue
                    rect = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]])
                    occ = [_edge_midheight_occupancy(
                        wall, rect[q], rect[(q + 1) % 4], gy, ey, band=0.80)
                        for q in range(4)]
                    if min(occ) < 0.35 or float(np.mean(occ)) < 0.62:
                        continue
                    hfs = [_edge_height_frac(wall, rect[q], rect[(q + 1) % 4],
                                             gy, ey) for q in range(4)]
                    if min(hfs) < 0.75:
                        continue
                    score = (float(np.mean(occ)), float(min(occ)), float(a))
                    if best is None or score > best[0]:
                        best = (score, rect, float(a))
    if best is None:
        return None
    _log(log, f"LOD2：人工切分后按墙线定矩形 area={best[2]:.1f} "
         f"occ mean={best[0][0]:.2f} min={best[0][1]:.2f}")
    return _loop_ring(_remove_spikes_and_backtracks(best[1]))


def _wall_line_rect(poly: np.ndarray, wall: np.ndarray, gy: float, ey: float,
                    area0: float, log=None) -> np.ndarray | None:
    """足迹外接轴矩形若四边都是到层顶的墙，按墙线收成矩形。

    屋面点稀疏时栅格掩膜会沿檐口切出斜边（那条 26° “长立面”即此），足迹
    因此收成梯形/楔形；此时只有墙线矩形同时满足规则矩形与四面全高墙。
    允许比当前足迹大（最多约 2×，即掩膜切掉一半角），但不超过原面积；
    真 L 仍由 _supported_inner_jog 拦下。
    """
    poly = np.asarray(poly, np.float64)
    cur = max(_poly_area(poly), 1e-6)
    aabb = _aabb_ring(poly)
    a_aabb = _poly_area(aabb)
    if not (1.02 * cur <= a_aabb <= 1.95 * cur and a_aabb <= 1.35 * area0):
        # 外接框被粘连体量撑爆时，改在足迹边线里搜四边全高的矩形
        return _wall_rect_search(poly, wall, gy, ey, area0, log)
    occs = [
        _edge_midheight_occupancy(wall, aabb[i], aabb[(i + 1) % 4],
                                  gy, ey, band=0.80, min_bin_pts=1)
        for i in range(4)
    ]
    hfs = [_edge_height_frac(wall, aabb[i], aabb[(i + 1) % 4], gy, ey)
           for i in range(4)]
    mean = float(np.mean(occs))
    if min(hfs) < 0.75 or min(occs) < 0.30 or mean < 0.62:
        return None
    if _supported_inner_jog(poly, aabb, wall, gy, ey):
        return None
    _log(log, f"LOD2：按墙线收成矩形 area={a_aabb:.1f} (足迹 {cur:.1f}) "
         f"occ min={min(occs):.2f} mean={mean:.2f} h={min(hfs):.2f}")
    return _loop_ring(_remove_spikes_and_backtracks(aabb))


def _deck_y_for(u: float, start: float, sign: float, axis: int, other: int,
                half: float, xz: np.ndarray, ys: np.ndarray, eaves_y: float,
                supported_p=None,
                in_lo: float = 1.0, in_hi: float = 8.0,
                y_span: float = 1.2, bin_m: float = 0.20,
                min_share: float = 0.15) -> float | None:
    """这条边（沿向位置 u）上，主体屋面板的高度。

    只看「更靠里 in_lo–in_hi m」的点（落在主体里的那截），在檐口附近取 y 分布的
    主峰。同一栋楼的不同段屋面高度可以不同（分段屋面/附属屋面），所以按 u 估，
    不整栋一刀切；也正因为按 u 取，才不会把更外侧那块更高的附属屋面当成托住
    这堵墙的板。点太少或没有明显主峰时返回 None（调用方退回原判据）。
    """
    if xz is None or len(xz) < 60 or ys is None or len(ys) != len(xz):
        return None
    col_p = xz[:, axis]
    col_u = xz[:, other]
    m = ((col_u >= float(u) - float(half)) & (col_u <= float(u) + float(half)))
    if int(m.sum()) < 30:
        return None
    if supported_p is not None and len(supported_p):
        # 只取「有上层墙托住」的那几格：外扩那一圈的同高台地没有墙，它的板
        # 点数再多也不是主体屋面板，会把主峰带偏。
        keep = np.zeros(int(m.sum()), bool)
        sub_p = col_p[m]
        for p0 in supported_p:
            keep |= (np.abs(sub_p - float(p0)) <= 0.30)
        if int(keep.sum()) >= 30:
            m = np.flatnonzero(m)[keep]
    if int(m.sum()) < 30:
        return None
    y = ys[m]
    y = y[(y >= float(eaves_y) - float(y_span))
          & (y <= float(eaves_y) + float(y_span))]
    if len(y) < 30:
        return None
    edges = np.arange(float(eaves_y) - float(y_span),
                      float(eaves_y) + float(y_span) + 1e-9, float(bin_m))
    if len(edges) < 3:
        return None
    h, e = np.histogram(y, bins=edges)
    j = int(np.argmax(h))
    if h[j] < float(min_share) * len(y):
        return None
    # 主体屋面板是这一截里「够厚实、且最高」的那一层：同高台地/露台的板更低
    # （在外扩那一圈往往点数更多），附属/分段屋面更高的板点数不成比例。
    strong = np.flatnonzero(h >= 0.35 * float(h[j]))
    j2 = int(strong[-1]) if len(strong) else j
    return float(e[j2] + 0.5 * float(bin_m))


def _main_deck_y(roof_y: np.ndarray, eaves_y: float,
                 y_span: float = 0.6, bin_m: float = 0.10,
                 strong_frac: float = 0.35, min_share: float = 0.10
                 ) -> float | None:
    """整栋主体屋面板的高度：屋面带里点数够厚实、且最高的那一层。

    同一栋里常有高度不同的几层屋面：外扩那一圈的同高台地更低、女儿墙压顶更高。
    主体屋面板是「点数够厚实（≥ strong_frac×主峰）里最高」的那层；按 0.1 m 分档
    是因为真实屋面板有 0.3–0.5 m 的起伏，±0.25 m 的容差正好能把它整层包住。
    """
    if roof_y is None or len(roof_y) < 60:
        return None
    y = np.asarray(roof_y, np.float64)
    y = y[(y >= float(eaves_y) - float(y_span))
          & (y <= float(eaves_y) + float(y_span))]
    if len(y) < 60:
        return None
    edges = np.arange(float(eaves_y) - float(y_span),
                      float(eaves_y) + float(y_span) + 1e-9, float(bin_m))
    h, e = np.histogram(y, bins=edges)
    j = int(np.argmax(h))
    if h[j] < float(min_share) * len(y):
        return None
    strong = np.flatnonzero(h >= float(strong_frac) * float(h[j]))
    j2 = int(strong[-1]) if len(strong) else j
    return float(e[j2] + 0.5 * float(bin_m))


def _side_deck_y(occ_wall, axis: int, other: int, span_lo: float, span_hi: float,
                start: float, sign: float, half: float, u_step: float,
                xz: np.ndarray, ys: np.ndarray, eaves_y: float,
                in_lo: float = 1.0, in_hi: float = 8.0,
                y_span: float = 1.2, bin_m: float = 0.20,
                min_share: float = 0.15) -> float | None:
    """整条边共用的主体屋面板高度。

    逐位置估主峰会被外扩那一圈的台地板、女儿墙压顶带偏（相邻位置会跳档），
    所以这一档按「整条边上有上层墙托住的里侧位置」一起统计：点最厚且最高的
    那一层就是主体屋面板；更低的同高台地、更高的女儿墙压顶都不取。
    """
    if xz is None or ys is None or len(xz) < 60 or len(ys) != len(xz):
        return None
    us = np.arange(float(span_lo), float(span_hi) + 1e-9, float(u_step))
    n = int((in_hi - in_lo) / 0.30) + 1
    ps = [start + sign * (in_lo + 0.30 * k) for k in range(n)]
    keep = np.zeros(len(xz), bool)
    for u in us:
        sup = _supported_inner_p(occ_wall, axis, other, float(u), start, sign,
                                 half, in_hi)
        if not sup:
            continue
        col_p = xz[:, axis]
        col_u = xz[:, other]
        m = ((col_u >= float(u) - float(half)) & (col_u <= float(u) + float(half)))
        sub = np.flatnonzero(m)
        if not len(sub):
            continue
        sub_p = col_p[sub]
        for p0 in sup:
            keep[sub[np.abs(sub_p - float(p0)) <= 0.30]] = True
    y = ys[keep]
    y = y[(y >= float(eaves_y) - float(y_span))
          & (y <= float(eaves_y) + float(y_span))]
    if len(y) < 60:
        return None
    edges = np.arange(float(eaves_y) - float(y_span),
                      float(eaves_y) + float(y_span) + 1e-9, float(bin_m))
    h, e = np.histogram(y, bins=edges)
    j = int(np.argmax(h))
    if h[j] < float(min_share) * len(y):
        return None
    strong = np.flatnonzero(h >= 0.35 * float(h[j]))
    j2 = int(strong[-1]) if len(strong) else j
    return float(e[j2] + 0.5 * float(bin_m))


def _supported_inner_p(occ_wall, axis: int, other: int, u: float, start: float,
                       sign: float, half: float, max_in: float,
                       in_lo: float = 1.0, in_hi: float = 8.0,
                       step: float = 0.30, min_occ: float = 0.5) -> list[float]:
    """这条边上往里 1–8 m 之内、有上层墙托住的位置（法向坐标）。"""
    out: list[float] = []
    n = int((in_hi - in_lo) / step) + 1
    for k in range(n):
        p = start + sign * (in_lo + step * k)
        a = np.zeros(2)
        b = np.zeros(2)
        a[axis] = p
        b[axis] = p
        a[other] = u - half
        b[other] = u + half
        try:
            if float(occ_wall(a, b)) >= float(min_occ):
                out.append(p)
        except Exception:
            continue
    return out


def _side_profile_to_wall(occ_wall, occ_roof, axis: int, hi_side: bool,
                          span_lo: float, span_hi: float, start: float,
                          u_step: float, p_step: float, max_in: float,
                          half: float, wall_thr: float, roof_thr: float,
                          roof_only_thr: float, occ_mid=None,
                          mid_thr: float = 0.30, mid_inset: float = 0.90,
                          keep_start: bool = True,
                          cnt_deck=None, deck_frac: float = 0.45,
                          deck_drop: float = 2.5, deck_min: float = 200.0,
                          deck_min_tier: float = 12.0,
                          deck_y_fn=None, cnt_deck_tier=None,
                          deck_tier_tol: float = 0.25, log=None):
    """一条外侧边逐位置的墙线：最外侧「有到檐口立面且有屋面」的位置。

    当前位置（k=0，即这条边现在的线）已经有上层墙面支撑时直接保住它：
    没有上层墙面的只是外扩，有墙面的就是真墙，向内收会删掉有支撑的凸出/退台。

    局部没有立面/屋面证据的位置用最近邻补（外扩本来就没有依据），
    返回 (u 数组, 目标法向坐标数组)。
    """
    us = np.arange(float(span_lo), float(span_hi) + 1e-9, float(u_step))
    if len(us) < 2:
        return us, np.zeros(0)
    sign = -1.0 if hi_side else 1.0
    prof = np.full(len(us), np.nan)
    n_steps = int(float(max_in) / float(p_step)) + 1

    def _seg(u: float, p: float):
        a = np.zeros(2)
        b = np.zeros(2)
        a[axis] = p
        b[axis] = p
        a[1 - axis] = float(u) - float(half)
        b[1 - axis] = float(u) + float(half)
        return a, b

    # 第一遍：屋面板边沿（檐口带窄带宽 0.2 m）沿法向的点数分布。
    # 屋面板/女儿墙压在线上时点数高，越过屋面板边沿会掉下来；台地/挡土墙虽然
    # 上层墙很密，但没有屋面板压线，这里就是 0 —— 用它把「外皮/挡土墙」和
    # 「屋面板边沿」分开，正好是判「这条边该不该留在外面」的直接证据。
    D = np.zeros((len(us), n_steps), np.float64)      # 主屋面板这一档
    DR = np.zeros((len(us), n_steps), np.float64)     # 不分层的檐口带（回退用）
    deck_ys: list[float | None] = [None] * len(us)
    n_tier = 0
    if cnt_deck is not None:
        for i, u in enumerate(us):
            # 主体屋面板高度：整栋一次估好（点数够厚实里最高的那层）。不在这一档的
            # 屋面板（更低的同高台地、更高的附属屋面/压顶）不算托住这堵墙。
            dy = None
            if deck_y_fn is not None:
                try:
                    dy = deck_y_fn(float(u), float(start), float(sign))
                except Exception:
                    dy = None
            deck_ys[i] = dy
            use_tier = (dy is not None and cnt_deck_tier is not None)
            for k in range(n_steps):
                a, b = _seg(u, float(start) + sign * float(p_step) * k)
                DR[i, k] = float(cnt_deck(a, b))
                if use_tier:
                    D[i, k] = float(cnt_deck_tier(a, b, dy - float(deck_tier_tol),
                                                  dy + float(deck_tier_tol)))
                else:
                    D[i, k] = DR[i, k]
            if use_tier:
                n_tier += 1
    if cnt_deck is not None and log is not None:
        _log(log, f"LOD2：    屋面板档定线 {n_tier}/{len(us)} 个位置"
             f"（其余退回占用率）")

    # 屋面板边沿：最外侧「本位置点数够密，且外侧两格都掉到 1/deck_drop 以下」。
    deck_ps: list[float | None] = [None] * len(us)
    raw_ps: list[float | None] = [None] * len(us)
    if cnt_deck is not None:

        def _first_cliff(arr_i, dmin: float):
            dmax = float(arr_i.max())
            if dmax < float(dmin):
                return None
            for k in range(n_steps):
                if arr_i[k] < float(deck_frac) * dmax:
                    continue
                out_d = float(max(arr_i[max(0, k - 2): k])) if k > 0 else 0.0
                if arr_i[k] >= float(deck_drop) * out_d:
                    return float(start) + sign * float(p_step) * k
            return None

        wall_shift: list[float] = [0.0] * len(us)
        for i, u in enumerate(us):
            # (a) 主屋面板这一档：断崖 + 「托得住」（往里 0.9 m 有墙或楼层中段
            # 材料；同高台地/露台下面是空的，撑不住这条边）
            if deck_ys[i] is not None:
                p = _first_cliff(D[i], float(deck_min_tier))
                if p is None:
                    continue
                a2, b2 = _seg(u, p - sign * float(mid_inset))
                ok = True
                try:
                    if (float(occ_wall(a2, b2)) < 0.5
                            and (occ_mid is None
                                 or float(occ_mid(a2, b2)) < float(mid_thr))):
                        ok = False
                except Exception:
                    ok = False
                if ok:
                    deck_ps[i] = p
                    continue
            # (b) 退回不分层的檐口带断崖（上一轮行为）
            raw_ps[i] = _first_cliff(DR[i], float(deck_min))
        # 这条边上有相当一部分位置已经由主屋面板边沿定了线，剩下那些（局部屋面板
        # 渐变/被遮挡）跟邻近位置保持一致，避免同一堵墙在 6.3 与 7.4 之间来回跳。
        n_ok = sum(1 for v in deck_ps if v is not None)
        if n_ok >= max(3, int(0.30 * len(us))):
            idx = [i for i, v in enumerate(deck_ps) if v is not None]
            for i, v in enumerate(deck_ps):
                if v is None:
                    j = min(idx, key=lambda q: abs(q - i))
                    deck_ps[i] = deck_ps[j]

    for i, u in enumerate(us):
        if deck_ps[i] is not None:
            prof[i] = deck_ps[i]
            continue
        if raw_ps[i] is not None:
            # 主屋面板这一档没给出边沿：退回不分层的檐口带断崖（上一轮行为）
            prof[i] = raw_ps[i]
            continue
        a0, b0 = _seg(u, float(start))
        # 这条边现在就压在上层墙面上：保住它，别往里收。没有上层墙面的只是
        # 外扩（台地/灌木/坡地），才让位给里面的真墙。只判当前位置，是因为
        # 室内是填实的——往里的位置永远「有点」，那样一条边都收不动。
        if keep_start and float(occ_wall(a0, b0)) >= float(wall_thr):
            prof[i] = float(start)
            continue
        for k in range(n_steps):
            p = float(start) + sign * float(p_step) * k
            a, b = _seg(u, p)
            wv = occ_wall(a, b)
            rv = occ_roof(a, b)
            if wv >= float(wall_thr) and rv >= float(roof_thr):
                prof[i] = p
                break
            if rv >= float(roof_only_thr):
                # 只有屋面不够：与檐口同高的台地/露台下方是空的，撑不住这条边。
                # 屋面边缘往里 0.9 m 应该有楼层中段材料（房间/内墙/填充）。
                if occ_mid is None:
                    prof[i] = p
                    break
                a2, b2 = _seg(u, p - sign * float(mid_inset))
                if occ_mid(a2, b2) >= float(mid_thr):
                    prof[i] = p
                    break
    ok = np.isfinite(prof)
    if ok.any() and not ok.all():
        idx = np.flatnonzero(ok)
        for i in np.flatnonzero(~ok):
            j = idx[int(np.argmin(np.abs(idx - i)))]
            prof[i] = prof[j]
    prof[~np.isfinite(prof)] = float(start)
    return us, prof


def _world_ortho_ok(poly: np.ndarray, tol: float = 0.06) -> bool:
    """足迹在世界坐标里是否仍是正交的（每条边至少一个方向近似不变）。"""
    p = _loop_ring(np.asarray(poly, np.float64))
    if len(p) < 4:
        return False
    q = np.vstack([p, p[:1]])
    d = np.abs(np.diff(q, axis=0))
    return bool(np.all(d.min(axis=1) <= float(tol)))


def _profile_to_levels(us: np.ndarray, prof: np.ndarray, u_step: float,
                       hi_side: bool, q_step: float = 0.30,
                       min_run: float = 1.5):
    """把逐位置墙线量化成台阶 [(u0, u1, level)]，并合并过短台阶。"""
    if len(us) < 2:
        return []
    pv = np.round(np.asarray(prof, np.float64) / float(q_step)) * float(q_step)
    seg = [(float(us[i]), float(us[i] + u_step), float(pv[i]))
           for i in range(len(us))]
    merged: list[tuple[float, float, float]] = []
    for s0, s1, lv in seg:
        if merged and (s1 - merged[-1][0]) < float(min_run):
            p0, _p1, prev = merged[-1]
            merged[-1] = (p0, s1, min(prev, lv) if hi_side else max(prev, lv))
        else:
            merged.append((s0, s1, lv))
    while len(merged) > 1 and (merged[-1][1] - merged[-1][0]) < float(min_run):
        p0, _p1, prev = merged[-2]
        lv = merged[-1][2]
        merged[-2] = (p0, merged[-1][1],
                      min(prev, lv) if hi_side else max(prev, lv))
        merged.pop()
    return merged


def _trim_expansion_to_wall_staircase(poly: np.ndarray, wall_pts: np.ndarray,
                                      ground_y: float, eaves_y: float,
                                      log=None,
                                      u_step: float = 0.75,
                                      p_step: float = 0.30,
                                      max_in: float = 11.0,
                                      half: float = 1.15,
                                      wall_thr: float = 0.70,
                                      roof_thr: float = 0.55,
                                      roof_only_thr: float = 0.70,
                                      min_run: float = 1.5,
                                      area_min_frac: float = 0.45,
                                      keep_start: bool = True
                                      ) -> np.ndarray:
    """把无支撑外扩按边（逐位置）收到墙线，重建成台阶再与足迹求交。

    只在墙对矩形 / 墙线矩形都严格失败之后用。
    - 立面具：只用边附近 ±0.45 m 窄带、二层偏上高度窗的占用，避免把室内填实
      和檐口台地当立面；
    - 屋面具：边附近 ±0.40 m 带宽的檐口/女儿墙点，只有与檐口同高的台地或没有
      屋面板的灌木/坡地撑不住这条边；
    - 只在主方向坐标里逐边向内收，不外扩，不退回世界轴 AABB；
    - 逐位置收 => 有支撑的约 1.1–1.3 m 凸出/退台在它自己的位置就是最外侧证据，
      不会被抹掉；无支撑的外扩整条收掉。
    - 每条边最多往里搜 11 m：外扩常常是 8 m 级的台地/灌木条带，搜浅了就找不到
      里面的真墙，只会退回原位置。
    """
    pts = _loop_ring(np.asarray(poly, np.float64))
    if len(pts) < 4 or wall_pts is None or len(wall_pts) < 40:
        return pts
    if not _HAS_SHAPELY:
        return pts
    area0 = max(_poly_area(pts), 1e-6)
    h = max(float(eaves_y) - float(ground_y), 1.0)
    try:
        theta = _snap_rect_theta(_dominant_edge_angle(pts),
                                 [0.0, _principal_angle(pts)])
    except Exception:
        theta = 0.0
    origin = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    loc = _world_to_local(pts, theta, origin)
    wl = np.asarray(wall_pts, np.float64).copy()
    wl[:, [0, 2]] = _world_to_local(wl[:, [0, 2]], theta, origin)
    xz = wl[:, [0, 2]]
    # 只看足迹邻域的点：用外接框外扩（而不是「到轮廓的距离」），否则凹口外侧
    # 那一截真墙会被当成远处噪声剔掉，逐位置搜到深处就收过头。
    lo = loc.min(axis=0) - 2.5
    hi = loc.max(axis=0) + 2.5
    nb = ((xz[:, 0] >= lo[0]) & (xz[:, 0] <= hi[0])
          & (xz[:, 1] >= lo[1]) & (xz[:, 1] <= hi[1]))
    wl = wl[nb]
    if len(wl) < 40:
        return pts
    if len(wl) > 110_000:
        wl = wl[:: int(np.ceil(len(wl) / 110_000.0))]
    y_lo, y_hi = float(ground_y) + 0.45 * h, float(eaves_y) - 0.15
    up = wl[(wl[:, 1] >= y_lo) & (wl[:, 1] <= y_hi)]
    roof = wl[(wl[:, 1] >= float(eaves_y) - 0.50)
              & (wl[:, 1] <= float(eaves_y) + 0.30)]
    mid = wl[(wl[:, 1] >= float(ground_y) + 0.30 * h)
             & (wl[:, 1] <= float(eaves_y) - 0.30 * h)]

    def _mk(sel):
        pxz = np.asarray(sel[:, [0, 2]], np.float64)
        pxyz = np.asarray(sel, np.float64)
        if len(pxz) >= 5:
            by_x = pxz[np.argsort(pxz[:, 0])]
            by_z = pxz[np.argsort(pxz[:, 1])]
            pxyz_x = pxyz[np.argsort(pxz[:, 0])]
            pxyz_z = pxyz[np.argsort(pxz[:, 1])]
        else:
            by_x = by_z = pxz
            pxyz_x = pxyz_z = pxyz

        def _occ(a, b, band: float = 0.45, bin_m: float = 0.45,
                 min_bin: int = 2) -> float:
            a = np.asarray(a, np.float64)
            b = np.asarray(b, np.float64)
            t = b - a
            ln = float(np.linalg.norm(t))
            if ln < 0.5 or len(pxz) < 5:
                return 0.0
            u = t / ln
            # 预筛：线段是正交的，只需在它沿向的窗口里找点。窗口取 bbox ±(band+0.25)，
            # 一定包住后面 dd<=band 的判定，结果与全量点云一致，但每次只看几十分之一的点。
            pad = float(band) + 0.25
            if abs(u[0]) >= 0.5:
                sub, key = by_x, by_x[:, 0]
                lo, hi = min(a[0], b[0]) - pad, max(a[0], b[0]) + pad
            else:
                sub, key = by_z, by_z[:, 1]
                lo, hi = min(a[1], b[1]) - pad, max(a[1], b[1]) + pad
            i0, i1 = np.searchsorted(key, (lo, hi))
            sub = sub[i0:i1]
            if len(sub) < max(2, int(min_bin)):
                return 0.0
            rel = sub - a
            s = rel @ u
            perp = rel - s[:, None] * u
            dd = np.linalg.norm(perp, axis=1)
            on = (s >= -0.15) & (s <= ln + 0.15) & (dd <= float(band))
            if int(on.sum()) < max(2, int(min_bin)):
                return 0.0
            nb = max(3, int(np.ceil(ln / float(bin_m))))
            hit = 0
            for k in range(nb):
                lo_k, hi_k = (k / nb) * ln, ((k + 1) / nb) * ln
                if int((on & (s >= lo_k) & (s < hi_k + 1e-6)).sum()) >= int(min_bin):
                    hit += 1
            return hit / nb

        def _cnt(a, b, band: float = 0.45) -> float:
            """带宽里的点数（不含沿向占比），用来量「这条线有多密」。"""
            return _cnt_tier(a, b, band, None, None)

        def _cnt_tier(a, b, band: float, y_lo, y_hi) -> float:
            """带宽里、且高度落在 [y_lo, y_hi] 的点数（同一位置按屋面高度分层）。"""
            a = np.asarray(a, np.float64)
            b = np.asarray(b, np.float64)
            t = b - a
            ln = float(np.linalg.norm(t))
            if ln < 0.5 or len(pxz) < 5:
                return 0.0
            u = t / ln
            pad = float(band) + 0.25
            if abs(u[0]) >= 0.5:
                src, key = pxyz_x, pxyz_x[:, 0]
                lo, hi = min(a[0], b[0]) - pad, max(a[0], b[0]) + pad
            else:
                src, key = pxyz_z, pxyz_z[:, 1]
                lo, hi = min(a[1], b[1]) - pad, max(a[1], b[1]) + pad
            i0, i1 = np.searchsorted(key, (lo, hi))
            sub = src[i0:i1]
            if len(sub) < 2:
                return 0.0
            if y_lo is not None:
                sub = sub[(sub[:, 1] >= float(y_lo)) & (sub[:, 1] <= float(y_hi))]
                if len(sub) < 2:
                    return 0.0
            rel = sub[:, [0, 2]] - a
            s = rel @ u
            perp = rel - s[:, None] * u
            dd = np.linalg.norm(perp, axis=1)
            on = (s >= -0.15) & (s <= ln + 0.15) & (dd <= float(band))
            return float(on.sum())

        return _occ, _cnt, _cnt_tier

    o_wall = _mk(up)[0]
    o_roof, c_roof, c_roof_tier = _mk(roof)
    o_mid = _mk(mid)[0]
    wl_xz = np.asarray(wl[:, [0, 2]], np.float64)
    wl_y = np.asarray(wl[:, 1], np.float64)
    _deck_y_main = _main_deck_y(wl_y[(wl_y >= float(eaves_y) - 0.50)
                                     & (wl_y <= float(eaves_y) + 0.30)],
                                float(eaves_y))

    def _occ_roof(a, b) -> float:
        return o_roof(a, b, band=0.40)

    def _occ_mid(a, b) -> float:
        return o_mid(a, b, band=0.60)

    lo_b = loc.min(axis=0)
    hi_b = loc.max(axis=0)
    cur = _ShapelyPolygon(np.asarray(loc, np.float64))
    if not cur.is_valid:
        cur = cur.buffer(0)
    n_side = 0
    moved: list[str] = []
    for axis in (0, 1):
        other = 1 - axis
        s_lo, s_hi = float(lo_b[other]), float(hi_b[other])
        for hi_side in (True, False):
            start = float(hi_b[axis]) if hi_side else float(lo_b[axis])
            us, prof = _side_profile_to_wall(
                o_wall, _occ_roof, axis, hi_side, s_lo, s_hi, start,
                u_step=u_step, p_step=p_step, max_in=max_in, half=half,
                wall_thr=wall_thr, roof_thr=roof_thr,
                roof_only_thr=roof_only_thr, occ_mid=_occ_mid,
                keep_start=keep_start,
                cnt_deck=lambda a, b: c_roof(a, b, band=0.20),
                cnt_deck_tier=lambda a, b, y0, y1: c_roof_tier(
                    a, b, 0.20, y0, y1),
                deck_y_fn=(lambda u0, st, sg, _dy=_deck_y_main: _dy),
                log=log)
            if len(us) < 2:
                continue
            segs = _profile_to_levels(us, prof, u_step, hi_side, min_run=min_run)
            pieces = []
            for u0, u1, lvl in segs:
                if u1 - u0 < 1e-6:
                    continue
                far = lvl + (-400.0 if hi_side else 400.0)
                quad = np.zeros((4, 2), np.float64)
                if axis == 0:
                    quad[0] = [lvl, u0]
                    quad[1] = [far, u0]
                    quad[2] = [far, u1]
                    quad[3] = [lvl, u1]
                else:
                    quad[0] = [u0, lvl]
                    quad[1] = [u1, lvl]
                    quad[2] = [u1, far]
                    quad[3] = [u0, far]
                piece = _ShapelyPolygon(quad)
                if not piece.is_valid:
                    piece = piece.buffer(0)
                if not piece.is_empty:
                    pieces.append(piece)
            if not pieces:
                continue
            region = pieces[0] if len(pieces) == 1 else _shapely_union(pieces)
            nxt = cur.intersection(region)
            if nxt.is_empty:
                continue
            if getattr(nxt, "geom_type", "") == "MultiPolygon":
                nxt = max(nxt.geoms, key=lambda g: g.area)
            if getattr(nxt, "geom_type", "") != "Polygon":
                continue
            delta = float(cur.area) - float(nxt.area)
            cur = nxt
            n_side += 1
            if delta > 0.5:
                moved.append(f"{'u' if axis == 0 else 'v'}{'+' if hi_side else '-'}"
                             f"{-delta:.1f}m²")
            if float(cur.area) < area0 * float(area_min_frac):
                _log(log, "LOD2：收口会切掉过多面积，放弃这次收口")
                return pts
    if n_side == 0 or not moved:
        return pts
    coords = np.asarray(cur.exterior.coords, np.float64)[:-1]
    loc2 = _axis_regularize_local(coords, tol=0.35)
    loc2 = _remove_spikes_and_backtracks(loc2)
    if len(loc2) < 4:
        return pts
    out = _remove_spikes_and_backtracks(_local_to_world(loc2, theta, origin))
    if (len(out) < 4 or _poly_self_intersects(out)
            or _poly_area(out) < area0 * float(area_min_frac)
            or _poly_area(out) >= _poly_area(pts) - 1.0):
        return pts

    _log(log, "LOD2：" + _poly_trace_str(
        f"按边收到墙线 theta={np.degrees(theta):.1f}° 收={','.join(moved)}", out))
    return out


def _roof_band_span(pts: np.ndarray | None, eaves_y: float):
    """檐口高度附近的点（屋面板/女儿墙）在平面上的铺开范围。

    屋面板是楼在平面上的真实投影；树冠/台地/铺装都没有这一层，所以拿它当
    "足迹不该小于哪里"的基准，比面积和包围盒都稳。
    """
    if pts is None:
        return None
    a = np.asarray(pts, np.float64)
    if len(a) < 200:
        return None
    y = a[:, 1]
    band = (y >= float(eaves_y) - 0.55) & (y <= float(eaves_y) + 0.25)
    s = a[band]
    if len(s) < 200:
        return None
    return ((float(np.percentile(s[:, 0], 5)), float(np.percentile(s[:, 0], 95))),
            (float(np.percentile(s[:, 2], 5)), float(np.percentile(s[:, 2], 95))))


def _roof_fit(q: np.ndarray, roof):
    """候选足迹/屋面铺开范围在每个轴上的比例，(最小, 最大)；无屋面点返回 None。

    不夹到 1：比屋面大出一大截同样是错的（保留台地/树丛），和比屋面小一样要否决。
    """
    if roof is None:
        return None
    b = np.asarray(q, np.float64)
    ratios = []
    for ax in (0, 1):
        r0, r1 = roof[ax]
        s0 = float(r1 - r0)
        s1 = float(b[:, ax].max() - b[:, ax].min())
        ratios.append(1.0 if s0 <= 1e-6 else s1 / s0)
    return float(min(ratios)), float(max(ratios))


def _axis_span_keep(pts: np.ndarray, q: np.ndarray) -> float:
    """q 相对 pts 在两个轴向跨度上的最小保留比例（转正/旋转足迹都适用）。"""
    a = np.asarray(pts, np.float64)
    b = np.asarray(q, np.float64)
    keeps = []
    for ax in (0, 1):
        s0 = float(a[:, ax].max() - a[:, ax].min())
        s1 = float(b[:, ax].max() - b[:, ax].min())
        keeps.append(1.0 if s0 <= 1e-6 else max(0.0, min(1.0, s1 / s0)))
    return float(min(keeps))


def _trim_with_retry(pts: np.ndarray, wall: np.ndarray, gy: float, ey: float,
                     log=None, near_in: float = 3.2,
                     min_keep_frac: float = 0.70,
                     span_keep_frac: float = 0.80,
                     near_keep_frac: float = 0.55,
                     near_span_keep: float = 0.70,
                     near_pts: np.ndarray | None = None,
                     roof_fit_min: float = 0.85,
                     roof_fit_max: float = 1.25) -> np.ndarray:
    """按边收口；远距结果"砍过半或砍掉一截跨度"时改在近处重收。

    逐位置找墙时允许往里搜 11 m（外扩可能是 8 m 级的台地/灌木条带）。但室内
    是填实的，"墙+屋面"在深处同样成立，于是一条没有支撑的边会一路搜到室内，
    把整栋砍掉一大半 —— 面积守卫随即把**四条边**的收口一起作废，足迹退回
    未收口的大轮廓，南北凹凸在后面的去凸出/并台阶里被抹平。

    只看"面积还留 55%"不够：楼被砍掉两条短边时面积常常还剩 55%～65%（例如
    27 m 宽被砍成 15 m、只留 57%），于是接受下来南面三段全丢。这里同时看
    **两个轴向的跨度**：远距必须面积 ≥min_keep_frac 且每个跨度 ≥span_keep_frac
    才算数，否则改在 near_in 内重收一次（走不到室内），近距要求面积
    ≥near_keep_frac、跨度 ≥near_span_keep、不自交。两条都不合格时保持远距结果
    （不退化成更差的），远距什么都没动时也走近距。
    """
    a_in = max(_poly_area(pts), 1e-6)
    roof = _roof_band_span(near_pts, ey)

    def _usable(cand, keep_frac, span_frac):
        if cand is None or len(cand) < 4:
            return False
        if _poly_self_intersects(cand) or not _is_ortho_polygon(cand):
            return False
        if _poly_area(cand) > a_in - 1.0:
            return False
        if _poly_area(cand) < float(keep_frac) * a_in:
            return False
        fit = _roof_fit(cand, roof)
        if fit is not None:
            # 足迹必须落在屋面板的铺开范围里：比它小（被砍半）或大出一截
            # （把台地/树丛保留下来）都不算收口成功。
            if not (float(roof_fit_min) <= fit[0] <= fit[1] <= float(roof_fit_max)):
                return False
        elif _axis_span_keep(pts, cand) < float(span_frac):
            return False      # 没有屋面板点可参考时，退回按跨度守恒
        return True

    q = _trim_expansion_to_wall_staircase(pts, wall, gy, ey, log=log)
    if _usable(q, min_keep_frac, span_keep_frac):
        return q
    q_near = _trim_expansion_to_wall_staircase(
        pts, wall, gy, ey, max_in=float(near_in), log=log)
    if _usable(q_near, near_keep_frac, near_span_keep):
        _log(log, "LOD2：" + _poly_trace_str(
            f"远距收口被否，改近距收口（≤{float(near_in):.1f} m，"
            f"远距仅留{_poly_area(q) / a_in:.0%}/跨度{_axis_span_keep(pts, q):.0%}）",
            q_near))
        return q_near
    return q


def _rectify_unsupported_jogs(poly: np.ndarray, wall_pts: np.ndarray,
                              ground_y: float | None = None,
                              eaves_y: float | None = None,
                              log=None,
                              near_pts: np.ndarray | None = None) -> np.ndarray:
    """用立面支撑在主方向上收成矩形；无支撑凸出/凹口丢掉；真 L 保留。

    必须在主立面坐标系里收口，不能因为部分边碰巧沿世界轴就当作已正交。
    两条短边宽度已经一致时，用短边围成的矩形，不要用吞掉外侧凸出的 OBB。
    """
    pts = np.asarray(poly, np.float64)
    if wall_pts is None or len(wall_pts) < 30 or len(pts) < 4:
        return pts
    gy, ey = _infer_storey_band(np.asarray(wall_pts, np.float64), pts,
                                ground_y, eaves_y)
    wall = np.asarray(wall_pts, np.float64)
    area0 = max(_poly_area(pts), 1e-6)
    origin = pts.mean(axis=0)
    _log(log, "LOD2：" + _poly_trace_str(
        f"收口入口 band y={gy:.2f}..{ey:.2f} wall={len(wall)}", pts))

    rect_w = _wall_line_rect(pts, wall, gy, ey, area0, log)
    if rect_w is not None:
        _log(log, "LOD2：" + _poly_trace_str("收口出口=墙线矩形", rect_w))
        return rect_w

    thetas = []
    try:
        facade = _longest_supported_edge_angle(pts, wall, gy, ey)
        if facade is not None:
            thetas.append(float(facade))
        thetas.append(_dominant_edge_angle(pts))
        thetas.append(_principal_angle(pts))
    except Exception:
        pass

    fitted = _fit_wall_supported_rectangle(pts, wall, gy, ey, log=log)
    cores = []
    for th in thetas:
        core = _core_width_in_frame(pts, th, origin)
        if core is not None and _rect_candidate_ok(core, wall, gy, ey, area0):
            cores.append(core)
    # 在拟合矩形与短边等宽矩形里，取有支撑且更小的（不要吞无支撑凸出）
    cands = []
    if fitted is not None and len(fitted) >= 4:
        cands.append(fitted)
    cands.extend(cores)
    chosen = None
    for c in cands:
        if _supported_inner_jog(pts, c, wall, gy, ey):
            _log(log, "LOD2：立面矩形因有支撑内墙（真 L）放弃")
            continue
        if chosen is None or _poly_area(c) < _poly_area(chosen) - 0.4:
            # 同等面积时保留先出现的（拟合矩形优先）
            if chosen is not None and abs(_poly_area(c) - _poly_area(chosen)) < 0.4:
                continue
            chosen = c
    if chosen is not None:
        return _loop_ring(chosen)

    # 回退：先用中段墙带 + 屋面把无墙支撑的外扩/长斜边按边收回墙线（仍
    # 在主方向里），再在主立面坐标系里去无支撑 U 凸出；墙对矩形的严格门限
    # 不放宽。
    q = _trim_with_retry(pts, wall, gy, ey, log=log, near_pts=near_pts)
    if _poly_area(q) < _poly_area(pts) - 1.0:
        origin = np.asarray(q, np.float64).mean(axis=0)
        try:
            _facade0 = _longest_supported_edge_angle(q, wall, gy, ey)
        except Exception:
            _facade0 = None
        _thetas2: list[float] = []
        if _facade0 is not None:
            _thetas2.append(float(_facade0))
        try:
            _thetas2.append(_dominant_edge_angle(q))
            _thetas2.append(_principal_angle(q))
        except Exception:
            pass
        if _thetas2:
            thetas = _thetas2
    for th in thetas:
        loc = _world_to_local(q, th, origin)
        # 墙点也转到同一系，占用判断才正确
        wall_l = wall.copy()
        wall_l[:, [0, 2]] = _world_to_local(wall[:, [0, 2]], th, origin)
        # 先在这个坐标系里把斜边拆成台阶，U 凸出判定才逐段生效
        loc = _axis_regularize_local(loc, tol=0.35)
        dropped = _drop_unsupported_u_jogs(loc, wall_l, gy, ey, log=log)
        dropped = _collapse_axis_stairs(
            dropped, min_step=1.6, wall_pts=wall_l, ground_y=gy, eaves_y=ey)
        dropped = _remove_spikes_and_backtracks(dropped)
        # 只接受“收掉无支撑凸出”，不接受把整栋砍掉一大半的伪主方向；
        # 也不接受在这个（可能带了小角度）主方向里转过一圈、已经不是正交的足迹。
        cand_world = _local_to_world(dropped, th, origin)
        if (len(dropped) >= 4
                and not _poly_self_intersects(dropped)
                and _poly_area(dropped) < _poly_area(q) - 1.0
                and _poly_area(dropped) >= 0.60 * _poly_area(q)
                and _world_ortho_ok(cand_world)):
            q = cand_world
            _log(log, f"LOD2：主立面框去无支撑凸出 theta={np.degrees(th):.1f}° "
                 f"verts={len(q)} area={_poly_area(q):.1f}")
            break
    q = _drop_unsupported_u_jogs(q, wall, gy, ey, log=log)
    q = _collapse_axis_stairs(q, min_step=1.6, wall_pts=wall,
                              ground_y=gy, eaves_y=ey)
    q = _remove_spikes_and_backtracks(q)
    _log(log, "LOD2：" + _poly_trace_str("回退：去无支撑凸出+台阶合并后", q))
    rect_q = _wall_line_rect(q, wall, gy, ey, area0, log)
    if rect_q is not None:
        _log(log, "LOD2：" + _poly_trace_str("收口出口=回退墙线矩形", rect_q))
        return rect_q
    # 若主立面方向上已经接近矩形，不要再收成世界 AABB（会吞掉斜向或留下世界轴台阶）
    if thetas:
        th = thetas[0]
        loc = _world_to_local(q, th, origin)
        loc_aabb = _aabb_ring(loc)
        loc_fill = _poly_area(loc) / max(_poly_area(loc_aabb), 1e-6)
        if loc_fill >= 0.90 and _rect_candidate_ok(
                _local_to_world(loc_aabb, th, origin), wall, gy, ey, area0):
            out = _local_to_world(loc_aabb, th, origin)
            if not _supported_inner_jog(pts, out, wall, gy, ey):
                return _remove_spikes_and_backtracks(out)
    area = _poly_area(q)
    aabb = _aabb_ring(q)
    aabb_area = _poly_area(aabb)
    if aabb_area <= 1e-6:
        return q
    # 仅当足迹本身已是世界正交且填充很高时，才保持/收成世界矩形
    if (len(q) <= 4 and _is_ortho_polygon(q) and area / aabb_area >= 0.92):
        return q
    if area / aabb_area >= 0.92 and _is_ortho_polygon(q):
        return q
    occs = [
        _edge_midheight_occupancy(wall, aabb[i], aabb[(i + 1) % 4], gy, ey)
        for i in range(4)
    ]
    if min(occs) < 0.55 or float(np.mean(occs)) < 0.70:
        return q
    if _supported_inner_jog(q, aabb, wall, gy, ey):
        return q
    if area < 0.50 * aabb_area:
        return q
    return _remove_spikes_and_backtracks(aabb)


def _edge_axis(e, eps: float = 1e-6) -> int:
    """0 = 沿 X，1 = 沿 Z，-1 = 斜边。"""
    if abs(float(e[1])) < eps and abs(float(e[0])) >= eps:
        return 0
    if abs(float(e[0])) < eps and abs(float(e[1])) >= eps:
        return 1
    return -1


def _is_ortho_polygon(poly: np.ndarray, eps: float = 1e-6) -> bool:
    """每条边都严格沿 x 或 z 轴，才是可用的正交足迹。"""
    pts = np.asarray(poly, np.float64)
    if len(pts) < 4:
        return False
    for i in range(len(pts)):
        d = pts[(i + 1) % len(pts)] - pts[i]
        if abs(d[0]) > eps and abs(d[1]) > eps:
            return False
    return True


def _segments_collinear_overlap(a, b, c, d, eps: float = 1e-6) -> bool:
    """共线且重叠长度大于 eps（共享端点/相切不算）。"""
    ab, cd = b - a, d - c
    nab, ncd = float(np.linalg.norm(ab)), float(np.linalg.norm(cd))
    if nab < eps or ncd < eps:
        return False
    if abs(ab[0] * cd[1] - ab[1] * cd[0]) > eps * max(nab, ncd):
        return False
    if abs(ab[0] * (c[1] - a[1]) - ab[1] * (c[0] - a[0])) > eps * nab:
        return False
    if abs(ab[0]) >= abs(ab[1]):
        lo1, hi1 = sorted((a[0], b[0]))
        lo2, hi2 = sorted((c[0], d[0]))
    else:
        lo1, hi1 = sorted((a[1], b[1]))
        lo2, hi2 = sorted((c[1], d[1]))
    return min(hi1, hi2) - max(lo1, lo2) > eps


def _poly_edges_clear(poly: np.ndarray) -> bool:
    """整圈检查：无严格相交、无共线重叠。O(n^2)，n 小（<100）时用。"""
    pts = np.asarray(poly, np.float64)
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) % n <= 1 or (i == 0 and j == n - 1):
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return False
            if _segments_collinear_overlap(a, b, c, d):
                return False
    return True


def _local_poly_ok(poly: np.ndarray, edge_ids) -> bool:
    """只检查被改动的边与其它边是否冲突（未动的边原本不冲突）。"""
    pts = np.asarray(poly, np.float64)
    n = len(pts)
    for i in edge_ids:
        i %= n
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(n):
            if abs(i - j) % n <= 1 or (i == 0 and j == n - 1):
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return False
            if _segments_collinear_overlap(a, b, c, d):
                return False
    return True


def _mask_boundary_loops(comp: np.ndarray, ox: float, oz: float,
                         cell: float) -> list[np.ndarray]:
    """沿栅格单元边界追踪外轮廓：结果是严格正交、简单（无自交）的环。

    对每个建筑格，内点在行进方向左侧：上边从右往左、下边从左往右、
    左边从上往下、右边从下往上。世界坐标 = (ox + i*cell, oz + j*cell)。
    """
    m = np.asarray(comp) > 0
    h, w = m.shape
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def add(a, b) -> None:
        edges.setdefault(a, []).append(b)

    for j in range(h):
        for i in range(w):
            if not m[j, i]:
                continue
            if j == h - 1 or not m[j + 1, i]:
                add((i + 1, j + 1), (i, j + 1))
            if j == 0 or not m[j - 1, i]:
                add((i, j), (i + 1, j))
            if i == 0 or not m[j, i - 1]:
                add((i, j + 1), (i, j))
            if i == w - 1 or not m[j, i + 1]:
                add((i + 1, j), (i + 1, j + 1))

    loops: list[np.ndarray] = []
    while edges:
        start = next(iter(edges))
        cur = start
        pts = [start]
        closed = False
        while True:
            nxts = edges.get(cur)
            if not nxts:
                break
            nxt = nxts.pop()
            if not nxts:
                del edges[cur]
            cur = nxt
            if cur == start:
                closed = True
                break
            pts.append(cur)
        if closed and len(pts) >= 4:
            arr = np.asarray(pts, np.float64)
            arr[:, 0] = ox + arr[:, 0] * cell
            arr[:, 1] = oz + arr[:, 1] * cell
            loops.append(arr)
    return loops


def _fill_mask_pinches(comp: np.ndarray) -> tuple[np.ndarray, int]:
    """填对角相接的 2 格“捏点”，把两个只碰角的环并成一个简单外环。"""
    m = (np.asarray(comp) > 0).astype(np.uint8)
    h, w = m.shape
    total_added = 0
    for _ in range(4):
        loops = _mask_boundary_loops(m, 0.0, 0.0, 1.0)
        seen: dict[tuple[int, int], int] = {}
        for loop in loops:
            for x, z in loop:
                key = (int(round(float(x))), int(round(float(z))))
                seen[key] = seen.get(key, 0) + 1
        added = 0
        for (ii, jj), count in seen.items():
            if count < 2:
                continue
            cells = [(jj - 1, ii - 1), (jj - 1, ii), (jj, ii - 1), (jj, ii)]
            inner = [(j, i) for j, i in cells
                     if 0 <= j < h and 0 <= i < w and m[j, i]]
            outer = [(j, i) for j, i in cells
                     if 0 <= j < h and 0 <= i < w and not m[j, i]]
            if len(inner) == 2 and len(outer) == 2:
                for j, i in outer:
                    m[j, i] = 1
                    added += 1
        total_added += added
        if added == 0:
            break
    return m, total_added


def _collapse_ortho_loop(poly: np.ndarray, min_step: float = 1.0,
                         max_area_frac: float = 0.12) -> np.ndarray:
    """合并 <=min_step 的正交台阶，只保留“更简单且仍简单”的解。

    四顶点 A-B-C-D：AB // CD，BC 垂直；把较短墙吸到较长墙线上。
    改动只涉及 3 条边，所以只做局部相交检查；接受后从头扫描。
    """
    pts = _remove_spikes_and_backtracks(np.asarray(poly, np.float64))
    n0 = len(pts)
    if n0 < 5:
        return pts
    area0 = max(_poly_area(pts), 1e-9)
    area_ref = area0
    guard = 0
    while len(pts) > 4 and guard < 4000:
        guard += 1
        n = len(pts)
        best = None
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            c, d = pts[(i + 2) % n], pts[(i + 3) % n]
            ab, bc, cd = b - a, c - b, d - c
            ax_ab, ax_bc, ax_cd = _edge_axis(ab), _edge_axis(bc), _edge_axis(cd)
            if ax_ab < 0 or ax_cd < 0 or ax_bc < 0:
                continue
            if ax_ab != ax_cd or ax_bc == ax_ab:
                continue
            jog = abs(float(a[1] - c[1])) if ax_ab == 0 else abs(float(a[0] - c[0]))
            if jog < 1e-6 or jog > min_step + 1e-9:
                continue
            lab = float(np.linalg.norm(ab))
            lcd = float(np.linalg.norm(cd))
            order = (True, False) if lab >= lcd else (False, True)
            for keep_ab in order:
                trial = pts.copy()
                if keep_ab:
                    i_c, i_d = (i + 2) % n, (i + 3) % n
                    if ax_ab == 0:
                        trial[i_c] = [c[0], a[1]]
                        trial[i_d] = [d[0], a[1]]
                    else:
                        trial[i_c] = [a[0], c[1]]
                        trial[i_d] = [a[0], d[1]]
                    edge_ids = (i + 1, i + 2, i + 3)
                else:
                    i_a, i_b = i, (i + 1) % n
                    if ax_cd == 0:
                        trial[i_a] = [a[0], c[1]]
                        trial[i_b] = [b[0], c[1]]
                    else:
                        trial[i_a] = [c[0], a[1]]
                        trial[i_b] = [c[0], b[1]]
                    edge_ids = (i - 1, i, i + 1)
                if not _local_poly_ok(trial, edge_ids):
                    continue
                trial = _remove_spikes_and_backtracks(trial)
                if len(trial) >= n or len(trial) < 3:
                    continue
                area1 = _poly_area(trial)
                if abs(area1 - area_ref) > max_area_frac * max(area_ref, 1e-6):
                    continue
                if area1 < area0 * 0.7 or area1 > area0 * 1.12:
                    continue
                score = (abs(area1 - area_ref), len(trial))
                if best is None or score < best[0]:
                    best = (score, trial, area1)
            if best is not None:
                break
        if best is None:
            break
        pts = best[1]
        area_ref = best[2]
        # 从改动处附近重新扫描，避免每次从头 O(n)
    pts = _remove_spikes_and_backtracks(pts)
    return pts


def _footprint_from_component(comp: np.ndarray, ox: float, oz: float,
                              cell: float, min_step: float) -> np.ndarray | None:
    """兼容旧调用：只返回最大的外环（附属地孔请用 _footprint_parts_from_component）。"""
    parts = _footprint_parts_from_component(comp, ox, oz, cell, min_step)
    if not parts:
        return None
    return max(parts, key=lambda pp: _poly_area(pp[0]))[0]


def _loop_ring(poly: np.ndarray) -> np.ndarray:
    pts = np.asarray(poly, np.float64)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    return pts


def _simplify_loop(poly: np.ndarray, min_step: float) -> np.ndarray:
    """不改变环方向的台阶合并（外环保持 CCW，内孔保持 CW）。

    这一阶段还没有立面点，只用来清栅格毛刺：第二遍不能用 1.55 倍阈值
    提前吃掉 ≥1 m 的正交台阶（真 1.1–1.3 m 凸出就是楼体轮廓）。
    """
    pts = _remove_spikes_and_backtracks(_loop_ring(poly))
    if len(pts) < 4:
        return pts
    pts = _collapse_ortho_loop(pts, min_step=min_step)
    pts = _collapse_ortho_loop(pts, min_step=min_step * 1.55)
    return _remove_spikes_and_backtracks(pts)


def _loop_within(hole: np.ndarray, outer: np.ndarray) -> bool:
    if _HAS_SHAPELY:
        try:
            return bool(_ShapelyPolygon(outer).covers(_ShapelyPolygon(hole)))
        except Exception:
            return False
    return bool(np.all(_point_in_poly(np.asarray(hole, np.float64),
                                      np.asarray(outer, np.float64))))


def _footprint_parts_from_component(comp: np.ndarray, ox: float, oz: float,
                                    cell: float, min_step: float
                                    ) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """栅格单元边界 -> 外环 + 内孔 + 多部件，按包含关系配对。

    外环 CCW（正面积），内孔 CW（负面积）。只保留正交、简单、面积变化
    在容差内的环；含孔洞的部件用 Shapely 再验一次有效性。
    """
    m, _ = _fill_mask_pinches(comp)
    loops = _mask_boundary_loops(m, ox, oz, cell)
    outers: list[np.ndarray] = []
    holes: list[np.ndarray] = []
    for p in loops:
        a0 = _poly_signed_area(p)
        if abs(a0) < 1e-6:
            continue
        q = _simplify_loop(p, min_step)
        a1 = _poly_signed_area(q)
        area0, area1 = abs(a0), abs(a1)
        if (len(q) < 4 or not _is_ortho_polygon(q) or not _poly_edges_clear(q)
                or not (area0 * 0.55 <= area1 <= area0 * 1.12)
                or (_HAS_SHAPELY and not _ShapelyPolygon(q).is_valid)):
            # A narrow connection can collapse during simplification.
            # Keep the valid raster outline so the low roof can be split
            # from the main footprint before facade fitting.
            q = _remove_spikes_and_backtracks(_loop_ring(p))
            if len(q) < 4 or not _is_ortho_polygon(q) or not _poly_edges_clear(q):
                continue
            a1 = _poly_signed_area(q)
        if a1 > 0:
            outers.append(q)
        else:
            holes.append(q)
    if not outers:
        return []
    outers.sort(key=lambda p: _poly_area(p), reverse=True)
    used: set[int] = set()
    parts: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for outer in outers:
        my_holes = []
        for hi, h in enumerate(holes):
            if hi in used:
                continue
            if _loop_within(h, outer):
                my_holes.append(h)
                used.add(hi)
        if _HAS_SHAPELY:
            valid: list[np.ndarray] = []
            try:
                for h in my_holes:
                    if _ShapelyPolygon(outer, valid + [h]).is_valid:
                        valid.append(h)
                my_holes = valid
                if not _ShapelyPolygon(outer, my_holes).is_valid:
                    continue
            except Exception:
                continue
        parts.append((outer, my_holes))
    return parts


def _mask_holes(mask: np.ndarray, min_cells: int = 4) -> list[np.ndarray]:
    """返回不接触图像边界的背景连通块（真正的封闭内孔）。"""
    m = np.asarray(mask, bool)
    h, w = m.shape
    inv = (~m).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    holes: list[np.ndarray] = []
    for k in range(1, n):
        x, y, ww, hh, area = (int(v) for v in stats[k])
        if area < min_cells:
            continue
        if x <= 0 or y <= 0 or x + ww >= w or y + hh >= h:
            continue  # 与外界连通，是凹口不是内孔
        holes.append(lab == k)
    return holes


def _fill_unsupported_mask_holes(comp: np.ndarray, max_h: np.ndarray,
                                 cnt: np.ndarray, ground: np.ndarray,
                                 cell: float, log=None,
                                 min_ground_density: float = 150.0,
                                 max_fill_m2: float = 500.0
                                 ) -> tuple[np.ndarray, float]:
    """封闭薄缝，并按地面点密度决定大孔是否补成连续屋面。

    白平屋面常出现成片丢点；院子/天井同样没有屋面点，单看“低点支撑”
    无法区分。这里改成看孔内**地面点密度**：有密集地面/铺装点
    （>= min_ground_density 点/m²）的保留为真实院落；地面点稀疏
    （照片里看到的是一整块屋顶，只是 MVS 没重建出来）的，补为连续屋面，
    不再按面积一刀切。
    """
    base = np.asarray(comp) > 0
    cnt = np.asarray(cnt, np.float64)
    agl = np.asarray(max_h, np.float64) - np.asarray(ground, np.float64)
    for k in (3, 5, 7, 9, 11):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(base.astype(np.uint8), cv2.MORPH_CLOSE,
                                  ker) > 0
        holes = _mask_holes(closed)
        if not holes:
            continue
        out = closed.copy()
        filled: list[float] = []
        kept: list[float] = []
        for hm in holes:
            area = float(hm.sum()) * cell * cell
            if area < 2.0:
                continue
            sel = hm & (cnt > 0) & np.isfinite(agl)
            low = sel & (agl < 2.0)
            low_pts = float(cnt[low].sum()) if bool(low.any()) else 0.0
            density = low_pts / max(area, 1e-9)
            support = (float(np.mean(agl[sel] < 2.0))
                       if int(sel.sum()) else 0.0)
            if density >= min_ground_density and support > 0.02:
                kept.append(area)  # 地面点密：真实院落/天井
                continue
            if area > max_fill_m2:
                kept.append(area)  # 超大孔仍保守保留
                continue
            out[hm] = True
            filled.append(area)
        if not filled and not kept:
            continue
        if filled:
            _log(log, f"LOD2：按稀疏地面点填补屋面数据洞 "
                 f"{sum(filled):.1f}m²（闭运算核 {k}）")
        if kept:
            _log(log, f"LOD2：保留有地面支撑的内孔 {len(kept)} 个，"
                 f"最大 {max(kept):.1f}m²")
        return out, float(sum(filled))
    return base, 0.0



def _split_low_mass(b: Building, pts: np.ndarray, max_h: np.ndarray,
                    ground: np.ndarray, ox: float, oz: float, cell: float,
                    min_area: float, log=None) -> list[Building]:
    """把与 2F 主体相连、屋面明显更低的一块拆成独立体量（如东侧 1F 附楼）。

    只在主楼（eaves-ground > 4.5 m）上做；低屋面块必须 >= min_area，
    且面积不超过主体的 45%，避免把主楼屋面误拆。
    """
    if not _HAS_SHAPELY or b.eaves_y - b.ground_y <= 4.5:
        return [b]
    try:
        from shapely.geometry import MultiPolygon as _MultiPolygon
    except Exception:
        return [b]
    h = np.asarray(max_h, np.float64) - np.asarray(ground, np.float64)
    hh, ww = h.shape
    xs = ox + (np.arange(ww) + 0.5) * cell
    zs = oz + (np.arange(hh) + 0.5) * cell
    gx, gz = np.meshgrid(xs, zs)
    inside = _point_in_poly(np.column_stack([gx.ravel(), gz.ravel()]),
                            b.footprint_xz).reshape(hh, ww)
    for hole in b.holes_xz:
        inside &= ~_point_in_poly(
            np.column_stack([gx.ravel(), gz.ravel()]), hole).reshape(hh, ww)
    roof = np.isfinite(h) & inside
    # 低屋面：在明显低于主檐的高度直方图里找下一层峰值，
    # 不要把屋面缺点/楼腰点整块标成低体量，更不要把内部空洞挖成天井。
    wall_h = b.eaves_y - b.ground_y
    samples = h[roof & np.isfinite(h) & (h >= 2.0) & (h <= wall_h - 1.6)]
    if samples.size < 8:
        return [b]
    bin_w = 0.25
    bins = np.arange(2.0, (wall_h - 1.5) + bin_w, bin_w)
    if len(bins) < 3:
        return [b]
    hist, edges = np.histogram(samples, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = hist.copy()
    hist[centers >= (wall_h - 1.6)] = 0
    if int(hist.max()) < 8:
        return [b]
    peak_h = float(centers[int(np.argmax(hist))])
    if peak_h > wall_h - 1.8:
        return [b]
    low = roof & np.isfinite(h) & (np.abs(h - peak_h) <= 0.50)
    if int(low.sum()) >= 8:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        # 先闭后开：补上附楼栅格缝，再去掉散点；若开运算把整块吃掉则退回闭运算/原掩膜
        closed = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_CLOSE, k)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k)
        if int(opened.sum()) >= 8:
            low = opened.astype(bool)
        elif int(closed.sum()) >= 8:
            low = closed.astype(bool)
    if int(low.sum()) < 8:
        return [b]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        low.astype(np.uint8), connectivity=8)
    cand = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n)
            if int(stats[i, cv2.CC_STAT_AREA]) * cell * cell >= min_area]
    if not cand:
        return [b]
    cand.sort(reverse=True)
    solid = _footprint_solid_area(b.footprint_xz, b.holes_xz)
    holes0 = len(b.holes_xz or [])
    try:
        main_s = _ShapelyPolygon(b.footprint_xz, b.holes_xz)
        if not main_s.is_valid:
            main_s = main_s.buffer(0)
    except Exception:
        return [b]

    chosen = None  # (low_outer, diff, low_area)
    for area_cells, li in cand:
        low_area = float(area_cells) * cell * cell
        if low_area > solid * 0.45:
            continue
        sub = lab == li
        parts = _footprint_from_component(sub, ox, oz, cell,
                                          min_step=max(0.55, cell * 2.0))
        if parts is None:
            continue
        low_outer = _loop_ring(np.asarray(parts, np.float64))
        if len(low_outer) < 4 or not _poly_edges_clear(low_outer):
            continue
        try:
            low_poly = _ShapelyPolygon(low_outer)
            if not low_poly.is_valid:
                low_poly = low_poly.buffer(0)
            if low_poly.is_empty or low_poly.area < min_area:
                continue
            # 必须咬在外轮廓上（附楼），而不是足迹内部的屋面空洞
            share = float(main_s.exterior.intersection(low_poly.buffer(0.40)).length)
            if share < 2.0:
                continue
            diff = main_s.difference(low_poly)
            if isinstance(diff, _MultiPolygon):
                diff = max(diff.geoms, key=lambda p: p.area)
            if diff.geom_type != "Polygon" or diff.area < solid * 0.55:
                continue
            if len(diff.interiors) > holes0:
                continue
            chosen = (low_outer, diff, low_area)
            break
        except Exception:
            continue
    if chosen is None:
        return [b]
    low_outer, diff, low_area = chosen
    try:
        main = main_s
        main_outer = np.asarray(diff.exterior.coords[:-1], np.float64)
        main_holes = [np.asarray(r.coords[:-1], np.float64)
                      for r in diff.interiors]
    except Exception as exc:
        _log(log, f"LOD2：低体量拆分跳过（{exc}）")
        return [b]

    # 主体：保持原屋顶平面，檐口按新外环/内孔重算
    main_pts = pts[_point_in_poly(pts[:, [0, 2]], main_outer)]
    for hole in main_holes:
        main_pts = main_pts[~_point_in_poly(main_pts[:, [0, 2]], hole)]
    rim_y: list[float] = []
    for nrm, dd in b.roof_planes:
        for ring in [main_outer] + main_holes:
            for x, z in ring:
                yy = _plane_y_at(nrm, dd, float(x), float(z))
                if np.isfinite(yy):
                    rim_y.append(float(yy))
    if rim_y:
        eaves = float(np.percentile(rim_y, 5)) - 0.02
    else:
        eaves = b.eaves_y
    if len(main_pts) >= 30:
        my = main_pts[:, 1]
        mroof = main_pts[my >= float(np.percentile(my, 85))]
        if len(mroof) >= 20:
            eaves = min(eaves, float(np.percentile(mroof[:, 1], 20)))
    eaves = max(eaves, b.ground_y + 0.9)
    main = Building(footprint_xz=main_outer, ground_y=b.ground_y,
                    eaves_y=eaves, holes_xz=main_holes,
                    roof_planes=b.roof_planes, roof_y_max=b.roof_y_max,
                    point_idx=np.flatnonzero(_point_in_poly(
                        pts[:, [0, 2]], main_outer)))

    # 附楼：低屋面点重新拟合平面
    apts = pts[_point_in_poly(pts[:, [0, 2]], low_outer)]
    if len(apts) < 30:
        return [b]
    y_all = apts[:, 1]
    thr = float(np.percentile(y_all, 85))
    rpts = apts[y_all >= thr]
    if len(rpts) < 20:
        rpts = apts[y_all >= float(np.percentile(y_all, 70))]
    planes = _supported_roof_planes(
        _merge_roof_planes(_fit_roof_planes(rpts, max_planes=2), rpts),
        rpts, [low_outer])
    rim = []
    for nrm, dd in planes:
        for x, z in low_outer:
            yy = _plane_y_at(nrm, dd, float(x), float(z))
            if np.isfinite(yy):
                rim.append(float(yy))
    eaves_a = (float(np.percentile(rim, 5)) - 0.02) if rim else float(
        np.percentile(rpts[:, 1], 20))
    eaves_a = min(eaves_a, float(np.percentile(rpts[:, 1], 20)))
    eaves_a = max(eaves_a, b.ground_y + 0.6)
    # 附楼檐口必须明显低于主楼，否则是误拆
    if eaves_a >= float(b.eaves_y) - 1.2:
        _log(log, "LOD2：低体量拆分放弃（檐口未明显低于主楼）")
        return [b]
    roof_ymax = min(max(eaves_a + 0.4, float(np.percentile(rpts[:, 1], 99)) + 0.8),
                    b.ground_y + max(12.0, (eaves_a - b.ground_y) * 1.5 + 1.0))
    annex = Building(footprint_xz=low_outer, ground_y=b.ground_y,
                     eaves_y=eaves_a, holes_xz=[],
                     roof_planes=planes, roof_y_max=roof_ymax,
                     point_idx=np.flatnonzero(_point_in_poly(
                         pts[:, [0, 2]], low_outer)))
    _log(log, f"LOD2：拆分低体量 area={low_area:.1f}m² "
         f"eaves={eaves_a:.2f}（主楼 {solid:.1f}m²）")
    return [main, annex]


def _is_thin_fragment(poly: np.ndarray, min_area: float, min_width: float = 1.2
                      ) -> bool:
    area = _poly_area(poly)
    if area < min_area * 0.5:
        return True
    width = _poly_min_width(poly)
    if width < min_width and area < max(25.0, min_area * 1.5):
        return True
    aabb = float((poly[:, 0].max() - poly[:, 0].min()) *
                 (poly[:, 1].max() - poly[:, 1].min()))
    if aabb > 1e-6 and area / aabb < 0.18 and width < 2.0:
        return True
    return False


def _midheight_interior_fill(points: np.ndarray, poly: np.ndarray,
                             ground_y: float, eaves_y: float) -> float:
    """足迹内部、中段高度的点密度。树木/灌丛高，空心楼体低。"""
    if len(points) < 30:
        return 0.0
    y0 = ground_y + 0.35 * max(eaves_y - ground_y, 0.5)
    y1 = ground_y + 0.80 * max(eaves_y - ground_y, 0.5)
    mid = points[(points[:, 1] >= y0) & (points[:, 1] <= y1)]
    if len(mid) < 10:
        return 0.0
    cell = 0.4
    lo = poly.min(axis=0) - cell
    hi = poly.max(axis=0) + cell
    span = np.maximum(hi - lo, cell)
    w = int(min(400, max(8, np.ceil(span[0] / cell) + 2)))
    h = int(min(400, max(8, np.ceil(span[1] / cell) + 2)))
    res_x, res_z = span[0] / max(w - 1, 1), span[1] / max(h - 1, 1)
    pix = np.stack([(poly[:, 0] - lo[0]) / res_x,
                    (poly[:, 1] - lo[1]) / res_z], axis=1).astype(np.int32)
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillPoly(canvas, [pix.reshape(-1, 1, 2)], 1)
    # 收缩，只看内部
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(canvas, k, iterations=2)
    if int(inner.sum()) < 4:
        inner = canvas
    occ = np.zeros_like(inner)
    ii = np.clip(((mid[:, 0] - lo[0]) / res_x).astype(np.int32), 0, w - 1)
    jj = np.clip(((mid[:, 2] - lo[1]) / res_z).astype(np.int32), 0, h - 1)
    occ[jj, ii] = 1
    denom = int(inner.sum())
    if denom <= 0:
        return 0.0
    return float((occ & inner).sum() / denom)


def _merge_roof_planes(planes: list[tuple[np.ndarray, float]],
                       pts: np.ndarray | None = None,
                       ang_deg: float = 10.0, y_tol: float = 0.4
                       ) -> list[tuple[np.ndarray, float]]:
    """合并近平行且高度接近的屋顶平面；近水平的多块往往是噪声。

    不把真正的人字/坡屋顶压成水平盒子：若两平面夹角或落差明显，则保留。
    """
    if not planes:
        return planes
    items = [(np.asarray(n, np.float64), float(d)) for n, d in planes]
    cos_th = float(np.cos(np.deg2rad(ang_deg)))
    changed = True
    guard = 0
    while changed and len(items) > 1 and guard < 8:
        guard += 1
        changed = False
        used = [False] * len(items)
        merged: list[tuple[np.ndarray, float]] = []
        for i, (n0, d0) in enumerate(items):
            if used[i]:
                continue
            acc_n, acc_d, cnt = n0.copy(), d0, 1
            used[i] = True
            for j, (n1, d1) in enumerate(items):
                if used[j]:
                    continue
                if abs(float(np.dot(n0, n1))) < cos_th:
                    continue
                # 反向浅坡是双坡脊，不要合成一块
                g0, g1 = _horiz_grad(n0), _horiz_grad(n1)
                if (float(np.linalg.norm(g0)) >= 0.5 and float(np.linalg.norm(g1)) >= 0.5
                        and float(np.dot(g0, g1)) < 0.15
                        and min(_plane_tilt_deg(n0), _plane_tilt_deg(n1)) >= 2.0):
                    continue
                # 在屋顶点中心比较落差（勿用世界原点，房屋可能离原点很远）
                if pts is not None and len(pts) > 0:
                    c = pts.mean(axis=0)
                    rx, rz = float(c[0]), float(c[2])
                else:
                    rx, rz = 0.0, 0.0
                y0 = _plane_y_at(n0, d0, rx, rz)
                y1 = _plane_y_at(n1, d1, rx, rz)
                if np.isfinite(y0) and np.isfinite(y1) and abs(y0 - y1) > y_tol:
                    continue
                sign = 1.0 if float(np.dot(n0, n1)) >= 0 else -1.0
                acc_n = acc_n + sign * n1
                acc_d += sign * d1
                cnt += 1
                used[j] = True
                changed = True
            ln = float(np.linalg.norm(acc_n))
            if ln < 1e-12:
                merged.append((n0, d0))
            else:
                nn = acc_n / ln
                if nn[1] < 0:
                    nn = -nn
                    acc_d = -acc_d
                merged.append((nn, float(acc_d / max(cnt, 1))))
        items = merged
    # 若全部近水平且高度接近，收成一块（保留拟合坡度，不强制水平）
    if len(items) >= 2:
        tilts = [abs(float(np.degrees(np.arccos(np.clip(abs(n[1]), 0.0, 1.0)))))
                 for n, _ in items]
        if max(tilts) <= 8.0 and pts is not None and len(pts) >= 20:
            if _is_opposite_pitch_pair(items, min_tilt=2.0):
                return items
            fit = _ransac_plane(np.asarray(pts, np.float64), thresh=0.35, iters=200,
                                min_inliers=max(20, len(pts) // 10),
                                min_abs_ny=_ROOF_MIN_ABS_NY)
            if fit is not None:
                return [(fit[0].astype(np.float64), float(fit[1]))]
            y = float(np.median(pts[:, 1]))
            return [(np.array([0.0, 1.0, 0.0]), -y)]
    return items


def _point_in_tri(p, a, b, c, eps: float = 1e-9) -> bool:
    v0, v1, v2 = c - a, b - a, p - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-18:
        return False
    u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
    v = (v0[0] * v2[1] - v2[0] * v0[1]) / den
    return (u >= -eps) and (v >= -eps) and (u + v <= 1.0 + eps)


def _triangulate_earclip(poly: np.ndarray) -> list[tuple[int, int, int]]:
    pts = np.asarray(poly, np.float64)
    n0 = len(pts)
    if n0 < 3:
        return []
    if n0 == 3:
        return [(0, 1, 2)]
    idx = list(range(n0))
    if _poly_signed_area(pts) < 0:
        idx.reverse()
    faces: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < n0 * n0 + 8:
        guard += 1
        m = len(idx)
        clipped = False
        for i in range(m):
            i0, i1, i2 = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue  # 非凸耳（保持 CCW）
            ear = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if _point_in_tri(pts[j], a, b, c):
                    ear = False
                    break
            if not ear:
                continue
            faces.append((i0, i1, i2))
            del idx[i]
            clipped = True
            break
        if not clipped:
            break
    if len(idx) == 3:
        faces.append((idx[0], idx[1], idx[2]))
    return faces


def _triangulate_ortho_polygon(poly: np.ndarray) -> list[tuple[int, int, int]]:
    """轴对齐简单多边形扫成矩形再拆三角。失败则耳切。"""
    pts = np.asarray(poly, np.float64)
    n = len(pts)
    if n < 3:
        return []
    # 近正交？
    ortho = True
    for i in range(n):
        e = pts[(i + 1) % n] - pts[i]
        if abs(e[0]) > 1e-4 and abs(e[1]) > 1e-4:
            ortho = False
            break
    if not ortho:
        return _triangulate_earclip(pts)

    zs = np.unique(np.round(pts[:, 1], 6))
    if len(zs) < 2:
        return _triangulate_earclip(pts)
    # 把顶点按坐标哈希，便于矩形四角找回索引；新角点用最近顶点或放弃
    def find_or_none(x, z, tol=1e-3):
        d = np.abs(pts[:, 0] - x) + np.abs(pts[:, 1] - z)
        j = int(np.argmin(d))
        if d[j] <= tol:
            return j
        return None

    faces: list[tuple[int, int, int]] = []
    ok = True
    for zi in range(len(zs) - 1):
        z0, z1 = float(zs[zi]), float(zs[zi + 1])
        if z1 - z0 < 1e-6:
            continue
        mid = 0.5 * (z0 + z1)
        xs: list[float] = []
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            if abs(a[0] - b[0]) > 1e-6:
                continue  # 只要竖边
            za, zb = float(a[1]), float(b[1])
            lo, hi = (za, zb) if za <= zb else (zb, za)
            if lo <= mid <= hi:
                xs.append(float(a[0]))
        xs = sorted(xs)
        # 去重紧邻
        uniq: list[float] = []
        for x in xs:
            if not uniq or abs(x - uniq[-1]) > 1e-4:
                uniq.append(x)
        if len(uniq) < 2 or len(uniq) % 2 != 0:
            ok = False
            break
        for k in range(0, len(uniq), 2):
            x0, x1 = uniq[k], uniq[k + 1]
            if x1 - x0 < 1e-4:
                continue
            i00, i10 = find_or_none(x0, z0), find_or_none(x1, z0)
            i11, i01 = find_or_none(x1, z1), find_or_none(x0, z1)
            if None in (i00, i10, i11, i01):
                ok = False
                break
            faces.append((i00, i10, i11))
            faces.append((i00, i11, i01))
        if not ok:
            break
    if not ok or not faces:
        return _triangulate_earclip(pts)
    return faces


def triangulate_footprint(poly: np.ndarray) -> list[tuple[int, int, int]]:
    """足迹三角剖分（正交扫掠优先，失败回退耳切）。"""
    pts = np.asarray(poly, np.float64)
    if np.allclose(pts[0], pts[-1]) and len(pts) > 1:
        pts = pts[:-1]
    faces = _triangulate_ortho_polygon(pts)
    if len(faces) < max(1, len(pts) - 2):
        alt = _triangulate_earclip(pts)
        if len(alt) > len(faces):
            faces = alt
    return faces


def _footprint_solid_area(outer: np.ndarray, holes: list[np.ndarray] | None) -> float:
    area = _poly_area(outer)
    for h in (holes or []):
        area -= _poly_area(h)
    return float(area)


def _polygon_domain(outer: np.ndarray, holes: list[np.ndarray]):
    if not _HAS_SHAPELY:
        return None
    try:
        p = _ShapelyPolygon(np.asarray(outer, np.float64),
                            [np.asarray(h, np.float64) for h in (holes or [])])
        return p if p.is_valid else None
    except Exception:
        return None


def _validate_polygon_triangles(coords: np.ndarray,
                                tris: np.ndarray,
                                outer: np.ndarray,
                                holes: list[np.ndarray],
                                tol_rel: float = 1e-3,
                                tol_abs: float = 0.01
                                ) -> list[tuple[int, int, int]]:
    """独立验收 earcut：索引/有限/面积/整三角在域内/覆盖对称差/重复覆盖。"""
    if tris is None or len(tris) == 0:
        return []
    arr = np.asarray(tris, np.int64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return []
    n = len(coords)
    if (arr < 0).any() or (arr >= n).any():
        return []
    if not np.isfinite(coords).all():
        return []
    if ((arr[:, 0] == arr[:, 1]) | (arr[:, 1] == arr[:, 2]) |
            (arr[:, 0] == arr[:, 2])).any():
        return []
    a = coords[arr[:, 0]]
    b = coords[arr[:, 1]]
    c = coords[arr[:, 2]]
    tri_area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) -
                            (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    if (tri_area <= 1e-9).any():
        return []
    domain = _polygon_domain(outer, holes)
    if domain is None:
        # 无 Shapely 时至少保证索引与面积合法；调用方可再验
        return [tuple(int(v) for v in t) for t in arr]
    tol = max(float(tol_abs), float(tol_rel) * float(domain.area))
    try:
        from shapely.geometry import Polygon
        prep = _shapely_prep(domain)
        polys = []
        for t in arr:
            tp = Polygon(coords[t])
            if tp.area <= 1e-12:
                return []
            # 整个三角（不是质心）都必须落在合法域内
            if not prep.covers(tp):
                return []
            polys.append(tp)
        union = _shapely_union(polys)
        if union.is_empty:
            return []
        area_sum = float(sum(p.area for p in polys))
        if abs(area_sum - float(union.area)) > tol:
            return []  # 重复覆盖
        if abs(float(union.area) - float(domain.area)) > tol:
            return []  # 漏覆盖
        if float(domain.symmetric_difference(union).area) > tol:
            return []
        if len(domain.interiors) != len(holes or []):
            return []
    except Exception:
        return []
    return [(int(t[0]), int(t[1]), int(t[2])) for t in arr]


def triangulate_polygon(outer: np.ndarray,
                        holes: list[np.ndarray] | None = None
                        ) -> list[tuple[int, int, int]]:
    """外环 + 内孔的三角化（mapbox_earcut），带独立几何验收。

    返回的索引指向 [outer, *holes] 拼接后的顶点数组；调用方按同一顺序
    建屋顶环。没有 earcut 时退化为无孔路径。
    """
    outer_ring = _loop_ring(outer)
    if len(outer_ring) < 3:
        return []
    if _poly_signed_area(outer_ring) < 0:
        outer_ring = outer_ring[::-1]
    hole_rings: list[np.ndarray] = []
    for h in (holes or []):
        hr = _loop_ring(h)
        if len(hr) < 3:
            continue
        if _poly_signed_area(hr) > 0:
            hr = hr[::-1]  # 孔必须 CW
        hole_rings.append(hr)
    if _HAS_EARCUT:
        coords = np.vstack([outer_ring] + hole_rings).astype(np.float64)
        ends: list[int] = []
        acc = 0
        for ring in [outer_ring] + hole_rings:
            acc += len(ring)
            ends.append(acc)
        try:
            raw = _earcut.triangulate_float64(
                coords, np.asarray(ends, dtype=np.uint32))
            tris = np.asarray(raw, np.int64).reshape(-1, 3)
            good = _validate_polygon_triangles(
                coords, tris, outer_ring, hole_rings)
            if good:
                return good
        except Exception:
            pass
    if not hole_rings:
        coords = np.asarray(outer_ring, np.float64)
        tris = np.asarray(triangulate_footprint(outer_ring), np.int64)
        if len(tris):
            good = _validate_polygon_triangles(coords, tris, outer_ring, [])
            if good:
                return good
    return []



def _face_areas_aspects(V: np.ndarray, F: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    e1 = np.linalg.norm(b - a, axis=1)
    e2 = np.linalg.norm(c - b, axis=1)
    e3 = np.linalg.norm(a - c, axis=1)
    emax = np.maximum(np.maximum(e1, e2), e3)
    emin = np.minimum(np.minimum(e1, e2), e3)
    aspect = emax / np.maximum(emin, 1e-9)
    return area, aspect


def _drop_sliver_faces(V: np.ndarray, F: np.ndarray,
                       min_area: float = 0.025, max_aspect: float = 40.0
                       ) -> np.ndarray:
    if len(F) == 0:
        return F
    area, aspect = _face_areas_aspects(V, F)
    keep = (area >= min_area) & (aspect <= max_aspect)
    if int(keep.sum()) < max(2, int(len(F) * 0.5)):
        # 太狠则只按面积过滤
        keep = area >= min(min_area, 0.008)
    return F[keep]


def _cam_nadir_score(cam: dict, up: np.ndarray) -> float:
    """相机朝下程度，1 为正下视。"""
    up = np.asarray(up, np.float64)
    up = up / (np.linalg.norm(up) + 1e-12)
    fwd = cam.get("forward") or cam.get("forward_aligned")
    if fwd is not None:
        f = np.asarray(fwd, np.float64)
    else:
        R = np.asarray(cam.get("R"), np.float64).reshape(3, 3)
        f = R.T @ np.array([0.0, 0.0, 1.0])
    n = float(np.linalg.norm(f))
    if n < 1e-9:
        return 0.0
    f = f / n
    return float(np.dot(f, -up))


def render_planar_ortho(cameras: list[dict], image_dir: Path,
                        bounds_xz: tuple[float, float, float, float],
                        ground_y: float, r_up: np.ndarray,
                        resolution_m: float = 0.08, max_side: int = 2048,
                        log=None) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """把已有照片投到水平地面（view 空间 Y=ground_y），生成简单正射。

    bounds_xz: (x0, x1, z0, z1) 于 view 空间。返回 (rgb, bounds)。
    """
    from .lod2_ortho_tex import (
        project_points, resolve_image_path, _imread_rgb, _bilinear_rgb,
    )
    x0, x1, z0, z1 = [float(v) for v in bounds_xz]
    if x1 - x0 < 1e-3 or z1 - z0 < 1e-3:
        return None
    res = float(max(resolution_m, 0.03))
    w = int(np.ceil((x1 - x0) / res)) + 1
    h = int(np.ceil((z1 - z0) / res)) + 1
    cap = int(max_side)
    if max(w, h) > cap:
        s = cap / float(max(w, h))
        w = max(8, int(w * s))
        h = max(8, int(h * s))
        res = max((x1 - x0) / max(w - 1, 1), (z1 - z0) / max(h - 1, 1))
        w = int(np.ceil((x1 - x0) / res)) + 1
        h = int(np.ceil((z1 - z0) / res)) + 1
    xs = x0 + (np.arange(w) + 0.5) * res
    zs = z0 + (np.arange(h) + 0.5) * res
    xx, zz = np.meshgrid(xs, zs)
    # view Y-up -> ENU
    pts_view = np.stack([xx.reshape(-1), np.full(xx.size, ground_y), zz.reshape(-1)], axis=1)
    pts_enu = pts_view @ np.asarray(r_up, np.float64)
    up_enu = np.array([0.0, 0.0, 1.0], np.float64)
    # 选朝下更多的相机
    scored = []
    for cam in cameras:
        sc = _cam_nadir_score(cam, up_enu)
        scored.append((sc, cam))
    scored.sort(key=lambda t: -t[0])
    # 正下视优先，但也留一些斜视补洞
    picked = [c for s, c in scored if s >= 0.15][:28]
    if len(picked) < 8:
        picked = [c for _, c in scored[:24]]
    acc = np.zeros((h * w, 3), np.float64)
    wsum = np.zeros((h * w,), np.float64)
    used = 0
    image_dir = Path(image_dir)
    for cam in picked:
        name = str(cam.get("name") or cam.get("file") or "")
        path = resolve_image_path(image_dir, name)
        if path is None:
            continue
        img = _imread_rgb(path)
        if img is None:
            continue
        # 降到最长边 1600，加快采样
        ih, iw = img.shape[:2]
        if max(ih, iw) > 1600:
            sc = 1600.0 / max(ih, iw)
            try:
                img = cv2.resize(img, (int(iw * sc), int(ih * sc)), interpolation=cv2.INTER_AREA)
            except Exception:
                pass
            # 内参按缩放修正：复制相机
            cam = dict(cam)
            fx, fy, cx, cy, cw, ch = None, None, None, None, cam.get("width"), cam.get("height")
            try:
                from .lod2_ortho_tex import _intrinsics
                fx, fy, cx, cy, cw, ch = _intrinsics(cam)
                cam["K"] = [[fx * sc, 0, cx * sc], [0, fy * sc, cy * sc], [0, 0, 1]]
                cam["width"] = int(img.shape[1])
                cam["height"] = int(img.shape[0])
                # params 也按比例不好改模型；有 K 即可
            except Exception:
                pass
        u, v, zc, valid = project_points(pts_enu, cam)
        hh, ww = img.shape[:2]
        valid = valid & (u >= 0) & (v >= 0) & (u < ww - 1) & (v < hh - 1)
        if int(valid.sum()) < 20:
            continue
        rgb = _bilinear_rgb(img, u, v, valid)
        nadir = max(_cam_nadir_score(cam, up_enu), 0.05)
        # 略偏中心的像素权重更高
        wt = np.zeros((h * w,), np.float64)
        wt[valid] = nadir
        acc += rgb.astype(np.float64) * wt[:, None]
        wsum += wt
        used += 1
    if used == 0 or not np.any(wsum > 0):
        _log(log, "地面正射：没有可用照片投影")
        return None
    rgb = np.zeros((h * w, 3), np.uint8)
    m = wsum > 0
    rgb[m] = np.clip(acc[m] / wsum[m, None], 0, 255).astype(np.uint8)
    rgb = rgb.reshape(h, w, 3)
    valid_img = (wsum.reshape(h, w) > 0).astype(np.uint8) * 255
    # 填小洞
    if int((valid_img == 0).sum()) > 0:
        try:
            mask = (valid_img == 0).astype(np.uint8)
            rgb = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)
        except Exception:
            try:
                from scipy.ndimage import distance_transform_edt
                inv = valid_img == 0
                _, (iy, ix) = distance_transform_edt(inv, return_indices=True)
                rgb[inv] = rgb[iy[inv], ix[inv]]
            except Exception:
                pass
    _log(log, f"地面正射：{w}×{h} @ {res * 100:.1f}cm/px，{used} 张照片")
    # 图像行 0 对应 z0（南/小 z），与 view 一致；OpenGL UV 原点在下，后面再映射
    return rgb, (x0, x1, z0, z1)


def build_ground_plane(points: np.ndarray, buildings: list,
                       r_up: np.ndarray, cameras: list | None,
                       image_dir: Path | None, tex_dir: Path,
                       resolution_m: float = 0.08, log=None
                       ) -> dict | None:
    """简单水平地面四边形 + 正射贴图（view 空间）。"""
    pts = np.asarray(points, np.float64)
    if len(pts) < 10:
        return None
    x0, x1 = np.percentile(pts[:, 0], [2.0, 98.0])
    z0, z1 = np.percentile(pts[:, 2], [2.0, 98.0])
    pad = 1.5
    x0, x1, z0, z1 = float(x0 - pad), float(x1 + pad), float(z0 - pad), float(z1 + pad)
    if buildings:
        gy = min(float(b.ground_y) for b in buildings) - 0.04
    else:
        gy = float(np.percentile(pts[:, 1], 5)) - 0.04
    verts = np.array([
        [x0, gy, z0],
        [x1, gy, z0],
        [x1, gy, z1],
        [x0, gy, z1],
    ], np.float64)
    faces = np.array([[0, 2, 1], [0, 3, 2]], np.int32)
    rgb = None
    bounds = (x0, x1, z0, z1)
    if cameras and image_dir is not None and Path(image_dir).is_dir():
        try:
            out = render_planar_ortho(
                list(cameras), Path(image_dir), bounds, gy, r_up,
                resolution_m=resolution_m, max_side=2048, log=log)
        except Exception as exc:
            _log(log, f"地面正射失败：{exc}")
            out = None
        if out is not None:
            rgb, bounds = out
    if rgb is None:
        # 中性铺装色，保证仍有一张可加载纹理
        rgb = np.full((64, 64, 3), 150, np.uint8)
        rgb[:, :] = (148, 150, 146)
    tex_dir = Path(tex_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)
    gpath = tex_dir / "ground_ortho.png"
    try:
        from .lod2_ortho_tex import _save_png
        _save_png(gpath, rgb)
    except Exception:
        import cv2 as _cv
        _cv.imencode(".png", _cv.cvtColor(rgb, _cv.COLOR_RGB2BGR))[1].tofile(str(gpath))
    # UV：v=0 在 z0 边（与图像行 0 一致；flip 由 choose_uv_flip 决定）
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float32)
    return {
        "vertices": verts, "faces": faces, "uvs": uvs,
        "texture": gpath, "ground_y": gy, "bounds": bounds,
        "rgb_size": (int(rgb.shape[1]), int(rgb.shape[0])),
    }


def append_ground_to_atlas(V: np.ndarray, F: np.ndarray, UV: np.ndarray,
                           atlas_path: Path, ground: dict, max_side: int = 4096,
                           log=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, Path]:
    """把地面正射拼进现有图集下方/右侧，追加 4 顶 2 面，重映射 UV。"""
    from PIL import Image
    atlas_path = Path(atlas_path)
    gpath = Path(ground["texture"])
    with Image.open(atlas_path) as im:
        atlas = np.asarray(im.convert("RGB"))
    with Image.open(gpath) as im:
        gimg = np.asarray(im.convert("RGB"))
    ah, aw = atlas.shape[:2]
    gh, gw = gimg.shape[:2]
    pad = 8
    # 优先上下拼接
    new_w = max(aw, gw)
    new_h = ah + pad + gh
    # 若太高则左右拼
    side_w = aw + pad + gw
    side_h = max(ah, gh)
    if new_h <= max_side or new_h <= side_w:
        canvas = np.zeros((new_h, new_w, 3), np.uint8)
        canvas[:ah, :aw] = atlas
        canvas[ah + pad:ah + pad + gh, :gw] = gimg
        bx, by, bw, bh = 0, 0, aw, ah
        gx, gy, gww, ghh = 0, ah + pad, gw, gh
        cw, ch = new_w, new_h
    else:
        canvas = np.zeros((side_h, side_w, 3), np.uint8)
        canvas[:ah, :aw] = atlas
        canvas[:gh, aw + pad:aw + pad + gw] = gimg
        bx, by, bw, bh = 0, 0, aw, ah
        gx, gy, gww, ghh = aw + pad, 0, gw, gh
        cw, ch = side_w, side_h
    if max(cw, ch) > max_side:
        sc = max_side / float(max(cw, ch))
        nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
        canvas = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA)
        bx, by, bw, bh = [int(round(v * sc)) for v in (bx, by, bw, bh)]
        gx, gy, gww, ghh = [int(round(v * sc)) for v in (gx, gy, gww, ghh)]
        cw, ch = nw, nh
    # 建筑 UV：原 [0,1] 对应整张旧图集
    UV2 = np.asarray(UV, np.float64).copy()
    UV2[:, 0] = (bx + UV2[:, 0] * bw) / max(cw, 1)
    UV2[:, 1] = (by + UV2[:, 1] * bh) / max(ch, 1)
    guv = np.asarray(ground["uvs"], np.float64).copy()
    guv[:, 0] = (gx + guv[:, 0] * gww) / max(cw, 1)
    guv[:, 1] = (gy + guv[:, 1] * ghh) / max(ch, 1)
    V2 = np.vstack([np.asarray(V, np.float64), np.asarray(ground["vertices"], np.float64)])
    F2 = np.vstack([np.asarray(F, np.int32),
                    np.asarray(ground["faces"], np.int32) + len(V)])
    UV3 = np.vstack([UV2, guv]).astype(np.float32)
    out_path = atlas_path
    from .lod2_ortho_tex import _save_png
    _save_png(out_path, canvas)
    _log(log, f"地面已拼入图集：{cw}×{ch}（建筑 {bw}×{bh} + 地面 {gww}×{ghh}）")
    return V2, F2, UV3, out_path


def _point_in_poly(xz: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """xz (N,2), poly (M,2) -> bool mask via raster fill (fast)."""
    if len(xz) == 0 or len(poly) < 3:
        return np.zeros(len(xz), bool)
    lo = np.minimum(xz.min(axis=0), poly.min(axis=0)) - 1.0
    hi = np.maximum(xz.max(axis=0), poly.max(axis=0)) + 1.0
    span = np.maximum(hi - lo, 1e-6)
    res = 0.35
    w = int(np.ceil(span[0] / res)) + 3
    h = int(np.ceil(span[1] / res)) + 3
    w = min(max(w, 8), 4000)
    h = min(max(h, 8), 4000)
    res_x = span[0] / max(w - 1, 1)
    res_z = span[1] / max(h - 1, 1)
    pix = np.stack([(poly[:, 0] - lo[0]) / res_x,
                    (poly[:, 1] - lo[1]) / res_z], axis=1).astype(np.int32)
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillPoly(canvas, [pix.reshape(-1, 1, 2)], 1)
    ii = np.clip(((xz[:, 0] - lo[0]) / res_x).astype(np.int32), 0, w - 1)
    jj = np.clip(((xz[:, 1] - lo[1]) / res_z).astype(np.int32), 0, h - 1)
    return canvas[jj, ii].astype(bool)


def _ransac_plane(pts: np.ndarray, thresh: float = 0.25, iters: int = 200,
                  min_inliers: int = 40, min_abs_ny: float = 0.5
                  ) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Fit plane n·x + d = 0 with n unit. Returns (n, d, inlier_mask) or None.

    ``min_abs_ny``：屋顶平面法线与竖直 Y 的 |n_y| 下限。
    约 cos(60°)=0.5，更陡的近竖直平面（墙面）一律拒绝，避免立面点把屋顶撑飞。
    """
    n = len(pts)
    if n < 3:
        return None
    rng = np.random.default_rng(0)
    best_inl = None
    best_count = 0
    best_nd = None
    for _ in range(iters):
        idx = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(normal)
        if nn < 1e-8:
            continue
        normal = normal / nn
        if abs(normal[1]) < min_abs_ny:
            continue
        if normal[1] < 0:
            normal = -normal
        d = -float(np.dot(normal, p0))
        dist = np.abs(pts @ normal + d)
        inl = dist < thresh
        c = int(inl.sum())
        if c > best_count:
            best_count = c
            best_inl = inl
            best_nd = (normal, d)
    if best_nd is None or best_count < min_inliers:
        return None
    # refine with SVD on inliers
    pin = pts[best_inl]
    c = pin.mean(axis=0)
    _, _, vh = np.linalg.svd(pin - c, full_matrices=False)
    normal = vh[-1]
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    if normal[1] < 0:
        normal = -normal
    if abs(normal[1]) < min_abs_ny:
        return None
    d = -float(np.dot(normal, c))
    dist = np.abs(pts @ normal + d)
    inl = dist < thresh * 1.25
    if inl.sum() < min_inliers:
        return None
    return normal, d, inl


# 屋顶最大坡度：法线与竖直夹角不超过该值（度）
_ROOF_MAX_TILT_DEG = 60.0
_ROOF_MIN_ABS_NY = float(np.cos(np.deg2rad(_ROOF_MAX_TILT_DEG)))


def _fit_roof_planes(pts: np.ndarray, max_planes: int = 4
                     ) -> list[tuple[np.ndarray, float]]:
    remaining = np.ones(len(pts), bool)
    planes: list[tuple[np.ndarray, float]] = []
    min_ny = _ROOF_MIN_ABS_NY
    for _ in range(max_planes):
        sub = pts[remaining]
        if len(sub) < 50:
            break
        fit = _ransac_plane(sub, thresh=0.3, iters=250,
                            min_inliers=max(40, len(sub) // 12),
                            min_abs_ny=min_ny)
        if fit is None:
            break
        n, d, inl_sub = fit
        # map inliers back
        idx = np.flatnonzero(remaining)
        remaining[idx[inl_sub]] = False
        planes.append((n.astype(np.float64), float(d)))
        if remaining.sum() < 50:
            break
    if not planes:
        # flat fallback at median height
        y = float(np.median(pts[:, 1]))
        planes = [(np.array([0.0, 1.0, 0.0]), -y)]
    return planes


# --- v15 helpers: wings, supported roofs, eaves, parapet, canopy, site blocks ---

def _unique_sorted(vals: np.ndarray, tol: float = 0.05) -> np.ndarray:
    v = np.sort(np.asarray(vals, np.float64).ravel())
    if len(v) == 0:
        return v
    out = [float(v[0])]
    for x in v[1:]:
        if float(x) - out[-1] >= tol:
            out.append(float(x))
    return np.asarray(out, np.float64)


def _decompose_rect_wings(poly: np.ndarray, min_area: float = 6.0,
                          min_width: float = 1.15, snap: float = 0.06
                          ) -> list[np.ndarray]:
    """把正交足迹拆成矩形楼翼。失败或已是单矩形时返回原多边形。"""
    poly = _loop_ring(np.asarray(poly, np.float64))
    if len(poly) < 6:
        return [poly]
    if not _is_ortho_polygon(poly, eps=0.08):
        return [poly]
    xs = _unique_sorted(poly[:, 0], snap)
    zs = _unique_sorted(poly[:, 1], snap)
    if len(xs) < 3 or len(zs) < 3:
        return [poly]
    W, H = len(xs) - 1, len(zs) - 1
    if W * H > 400:
        return [poly]
    occ = np.zeros((H, W), bool)
    for j in range(H):
        for i in range(W):
            if xs[i + 1] - xs[i] < 1e-6 or zs[j + 1] - zs[j] < 1e-6:
                continue
            cx = 0.5 * (xs[i] + xs[i + 1])
            cz = 0.5 * (zs[j] + zs[j + 1])
            occ[j, i] = bool(_point_in_poly(np.array([[cx, cz]]), poly)[0])
    if int(occ.sum()) == 0:
        return [poly]

    def _metric_area(i0, i1, j0, j1) -> float:
        return float((xs[i1] - xs[i0]) * (zs[j1] - zs[j0]))

    def _largest(mask: np.ndarray):
        best = None
        hh, ww = mask.shape
        for j0 in range(hh):
            for i0 in range(ww):
                if not mask[j0, i0]:
                    continue
                max_i = ww
                for j1 in range(j0 + 1, hh + 1):
                    row_end = i0
                    while row_end < max_i and mask[j1 - 1, row_end]:
                        row_end += 1
                    max_i = row_end
                    if max_i <= i0:
                        break
                    area = _metric_area(i0, max_i, j0, j1)
                    cand = (area, i0, max_i, j0, j1)
                    if best is None or cand[0] > best[0]:
                        best = cand
        return best

    remain = occ.copy()
    rects: list[np.ndarray] = []
    guard = 0
    while remain.any() and guard < 24:
        guard += 1
        found = _largest(remain)
        if found is None or found[0] < min_area * 0.45:
            break
        area, i0, i1, j0, j1 = found
        w = float(xs[i1] - xs[i0])
        h = float(zs[j1] - zs[j0])
        remain[j0:j1, i0:i1] = False
        if min(w, h) < min_width and area < max(12.0, min_area):
            continue
        rects.append(np.array([
            [xs[i0], zs[j0]], [xs[i1], zs[j0]],
            [xs[i1], zs[j1]], [xs[i0], zs[j1]],
        ], np.float64))
    if not rects:
        return [poly]
    cov = sum(_poly_area(r) for r in rects)
    solid = _poly_area(poly)
    if solid > 1e-6 and cov < 0.72 * solid:
        return [poly]
    return rects


def _plane_tilt_deg(n: np.ndarray) -> float:
    n = np.asarray(n, np.float64)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return 90.0
    ny = min(1.0, max(0.0, abs(float(n[1] / ln))))
    return float(np.degrees(np.arccos(ny)))


def _plane_height_at_poly(planes, poly: np.ndarray) -> float:
    ys = []
    for n, d in planes or []:
        for x, z in _loop_ring(poly):
            y = _plane_y_at(n, d, float(x), float(z))
            if np.isfinite(y):
                ys.append(float(y))
    return float(np.median(ys)) if ys else float("nan")


def _supported_roof_planes(planes: list[tuple[np.ndarray, float]],
                           pts: np.ndarray,
                           rings: list[np.ndarray] | None = None
                           ) -> list[tuple[np.ndarray, float]]:
    """丢掉没有点云支撑的屋脊，避免在平屋面上拟合出虚高坡脊。"""
    pts = np.asarray(pts, np.float64)
    if len(pts) < 8:
        if len(pts):
            y = float(np.median(pts[:, 1]))
            return [(np.array([0.0, 1.0, 0.0]), -y)]
        return list(planes or [])
    y = pts[:, 1]
    y10, y90, y50, y99 = [float(v) for v in np.percentile(y, [10, 90, 50, 99])]
    span = y90 - y10
    rings = rings or []

    def _flat() -> list[tuple[np.ndarray, float]]:
        c = pts.mean(axis=0)
        try:
            _, _, vh = np.linalg.svd(pts - c, full_matrices=False)
            n = vh[-1].astype(np.float64)
            n = n / (np.linalg.norm(n) + 1e-12)
            if n[1] < 0:
                n = -n
            tilt0 = _plane_tilt_deg(n)
            if tilt0 <= 8.0:
                # 缓坡保留，但禁止外推超过点云上界
                d = -float(np.dot(n, c))
                hi = []
                for ring in rings:
                    for x, z in _loop_ring(ring):
                        yy = _plane_y_at(n, d, float(x), float(z))
                        if np.isfinite(yy):
                            hi.append(yy)
                drop = (max(hi) - min(hi)) if hi else 0.0
                if hi and max(hi) > y99 + 0.45:
                    return [(np.array([0.0, 1.0, 0.0]), -y50)]
                # 几乎无落差的噪声缓坡仍可收成水平；有落差则保留
                if tilt0 > 5.0 and drop < 0.10:
                    return [(np.array([0.0, 1.0, 0.0]), -y50)]
                return [(n, d)]
        except Exception:
            pass
        return [(np.array([0.0, 1.0, 0.0]), -y50)]

    if span < 0.45:
        # 浅双坡/单坡的屋面落差常小于 0.45 m，不能一律压平
        if _is_opposite_pitch_pair(planes, min_tilt=2.0):
            return list(planes)
        if planes and max(_plane_tilt_deg(n) for n, _ in planes) >= 3.0:
            if rings and _plane_ring_drop(planes, rings[0]) >= 0.10:
                return list(planes)
        return _flat()

    kept: list[tuple[np.ndarray, float]] = []
    for n, d in planes or []:
        n = np.asarray(n, np.float64)
        tilt = _plane_tilt_deg(n)
        rim = []
        for ring in rings:
            for x, z in _loop_ring(ring):
                yy = _plane_y_at(n, d, float(x), float(z))
                if np.isfinite(yy):
                    rim.append(float(yy))
        if rim and (max(rim) > y99 + 0.50 or min(rim) < y10 - 1.25):
            continue
        if tilt > 8.0:
            # 高处（接近预测屋脊）必须有点
            pred = []
            if rings:
                # 在足迹内均匀采样
                ring0 = _loop_ring(rings[0])
                xs = np.linspace(float(ring0[:, 0].min()), float(ring0[:, 0].max()), 7)
                zs = np.linspace(float(ring0[:, 1].min()), float(ring0[:, 1].max()), 7)
                for x in xs:
                    for z in zs:
                        if bool(_point_in_poly(np.array([[x, z]]), ring0)[0]):
                            yy = _plane_y_at(n, d, x, z)
                            if np.isfinite(yy):
                                pred.append(yy)
            if pred:
                thr = float(np.percentile(pred, 70))
                near = int(np.sum(np.abs(pts[:, 1] - thr) < 0.35)
                           if thr > y50 + 0.25 else 1)
                if near < max(8, len(pts) // 25) and (max(pred) - min(pred)) > 0.8:
                    continue
            if span < 0.70 and tilt > 12.0:
                continue
        kept.append((n, float(d)))
    if not kept:
        return _flat()
    return kept


def _fit_wing_roofs(poly: np.ndarray, holes: list[np.ndarray],
                    roof_pts: np.ndarray, bpts: np.ndarray
                    ) -> list[tuple[np.ndarray, float]]:
    """分翼拟合屋面，相邻同高近平屋面合并成一块完整屋顶。"""
    wings = _decompose_rect_wings(poly)
    if len(wings) <= 1:
        planes = _merge_roof_planes(_fit_roof_planes(roof_pts, max_planes=3), roof_pts)
        return _supported_roof_planes(planes, roof_pts, [poly] + list(holes or []))

    fitted: list[dict] = []
    for w in wings:
        sel = _point_in_poly(roof_pts[:, [0, 2]], w)
        wpts = roof_pts[sel]
        if len(wpts) < 20:
            sel2 = _point_in_poly(bpts[:, [0, 2]], w)
            sub = bpts[sel2]
            if len(sub) >= 20:
                y = sub[:, 1]
                wpts = sub[y >= float(np.percentile(y, 80))]
        if len(wpts) < 12:
            continue
        wp = _merge_roof_planes(_fit_roof_planes(wpts, max_planes=2), wpts)
        wp = _supported_roof_planes(wp, wpts, [w])
        h = _plane_height_at_poly(wp, w)
        tilt = max((_plane_tilt_deg(n) for n, _ in wp), default=0.0)
        fitted.append({"poly": w, "planes": wp, "height": h, "tilt": tilt, "pts": wpts})

    if not fitted:
        planes = _merge_roof_planes(_fit_roof_planes(roof_pts, max_planes=3), roof_pts)
        return _supported_roof_planes(planes, roof_pts, [poly] + list(holes or []))

    # 邻接 + 同高近平 → 并到同一组，再整体拟合
    parent = list(range(len(fitted)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _adjacent(a, b, min_share=0.8) -> bool:
        if not _HAS_SHAPELY:
            # AABB 贴近即可
            aa, bb = a["poly"], b["poly"]
            gap_x = max(0.0, max(aa[:, 0].min() - bb[:, 0].max(),
                                 bb[:, 0].min() - aa[:, 0].max()))
            gap_z = max(0.0, max(aa[:, 1].min() - bb[:, 1].max(),
                                 bb[:, 1].min() - aa[:, 1].max()))
            return gap_x <= 0.15 and gap_z <= 0.15
        try:
            pa, pb = _ShapelyPolygon(a["poly"]), _ShapelyPolygon(b["poly"])
            inter = pa.boundary.intersection(pb.buffer(0.12)).length
            return float(inter) >= min_share
        except Exception:
            return False

    for i in range(len(fitted)):
        for j in range(i + 1, len(fitted)):
            if not _adjacent(fitted[i], fitted[j]):
                continue
            if fitted[i]["tilt"] <= 8.5 and fitted[j]["tilt"] <= 8.5:
                hi, hj = fitted[i]["height"], fitted[j]["height"]
                if np.isfinite(hi) and np.isfinite(hj) and abs(hi - hj) <= 0.55:
                    parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(len(fitted)):
        groups.setdefault(find(i), []).append(i)

    merged: list[tuple[np.ndarray, float]] = []
    for ids in groups.values():
        pts_g = np.vstack([fitted[i]["pts"] for i in ids])
        if len(ids) == 1:
            merged.extend(fitted[ids[0]]["planes"])
            continue
        # 同高平屋面：用组合点重拟合一块，不要留假屋脊
        wp = _supported_roof_planes(
            _merge_roof_planes(_fit_roof_planes(pts_g, max_planes=2), pts_g),
            pts_g, [fitted[i]["poly"] for i in ids])
        merged.extend(wp)
    return _supported_roof_planes(merged, roof_pts, [poly] + list(holes or []))


def _offset_ring(poly: np.ndarray, dist: float) -> np.ndarray:
    """沿绕序右侧平移轮廓（外环 CCW / 内孔 CW 都是离开实体的一侧）。"""
    p = _loop_ring(np.asarray(poly, np.float64))
    n = len(p)
    if n < 3 or abs(dist) < 1e-9:
        return p.copy()

    def _out(a, b):
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-9:
            return np.zeros(2, np.float64)
        return np.array([d[1], -d[0]], np.float64) / ln

    offs = [_out(p[i], p[(i + 1) % n]) for i in range(n)]
    segs = []
    for i in range(n):
        o = offs[i] * dist
        segs.append((p[i] + o, p[(i + 1) % n] + o))
    q = np.zeros_like(p)
    for i in range(n):
        a, b = segs[(i - 1) % n]
        c, d = segs[i]
        ab, cd = b - a, d - c
        den = float(ab[0] * cd[1] - ab[1] * cd[0])
        if abs(den) < 1e-10:
            q[i] = p[i] + (offs[(i - 1) % n] + offs[i]) * dist
            continue
        t = ((c[0] - a[0]) * cd[1] - (c[1] - a[1]) * cd[0]) / den
        q[i] = a + t * ab
    return q


def _plane_point_weights(planes, pts: np.ndarray | None,
                         tol: float = 0.20) -> list[float] | None:
    """每片屋面被点云支撑的份额（同一次拟合里归一化到 1）。

    分翼拟合时，窄小的翼、女儿墙背侧、屋面与墙交界处会拟合出很陡的假坡；
    这些假坡的点支撑往往只有几个百分点。用份额判「这一对坡是不是真双坡」，
    不用去动反向坡判据本身的几何门限。
    """
    planes = list(planes or [])
    if not planes or pts is None:
        return None
    pts = np.asarray(pts, np.float64)
    if len(pts) < 8:
        return None
    w: list[float] = []
    for n, d in planes:
        nn = np.asarray(n, np.float64)
        ln = float(np.linalg.norm(nn))
        if ln < 1e-9:
            w.append(0.0)
            continue
        nn = nn / ln
        dist = np.abs(pts @ nn + float(d) / ln)
        w.append(float((dist <= float(tol)).sum()))
    tot = float(sum(w))
    if tot <= 0.0:
        return None
    return [x / tot for x in w]


def _pitch_pair(planes, min_tilt: float = 2.0):
    """找一对水平梯度相反的屋面片，返回 (i, j) 或 None。"""
    items = list(planes or [])
    if len(items) < 2:
        return None
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            n0, n1 = items[i][0], items[j][0]
            if _plane_tilt_deg(n0) < min_tilt or _plane_tilt_deg(n1) < min_tilt:
                continue
            g0, g1 = _horiz_grad(n0), _horiz_grad(n1)
            if float(np.linalg.norm(g0)) < 0.5 or float(np.linalg.norm(g1)) < 0.5:
                continue
            if float(np.dot(g0, g1)) < 0.15:
                return i, j
    return None


def _roof_style(planes, *, loose: bool = False,
                weights: list[float] | None = None,
                pair_share: float = 0.15, dominant_share: float = 0.50) -> str:
    """flat | shed | gable。

    weights（每片屋面被点支撑的份额）给出来时，双坡要两片都有实际份额：只有
    很浅的反向坡、且绝大部分屋面近水平时仍判 flat（走 flat 的檐口/女儿墙），
    不会因为窄翼上拟合出的一对假坡就把整栋判成 gable。没有 weights 的老调用
    保持原行为。
    """
    tilts = [_plane_tilt_deg(n) for n, _ in (planes or [])]
    if not tilts:
        return "flat"
    w = None
    if weights is not None and len(weights) == len(tilts):
        arr = np.asarray(weights, np.float64)
        if np.all(np.isfinite(arr)) and float(arr.sum()) > 0.0:
            w = arr
    # 棚屋浅铁皮坡可低于常规 8° 阈值；反向双坡即使较缓也视为 gable
    pair = _pitch_pair(planes, min_tilt=2.0 if loose else 2.5)
    if pair is not None:
        strong = True
        if w is not None:
            strong = float(min(w[pair[0]], w[pair[1]])) >= float(pair_share)
        if strong and (loose or max(tilts) >= 3.0):
            return "gable"
    flat_thr = 3.5 if loose else 8.0
    if max(tilts) <= flat_thr:
        return "flat"
    if w is not None:
        # 主屋面（份额最大那片）近水平且占绝大多数：平屋面，不要被边上浅坡带走
        i = int(np.argmax(w))
        if tilts[i] <= flat_thr and float(w[i]) >= float(dominant_share):
            return "flat"
    if len(tilts) >= 2 and max(tilts) >= (4.0 if loose else 10.0):
        return "gable"
    return "shed"


def _estimate_parapet_height(pts: np.ndarray, poly: np.ndarray,
                             holes: list[np.ndarray], roof_deck: float,
                             default_h: float, band: float = 0.85) -> tuple[float, str]:
    """用屋面边缘压顶带估计女儿墙高度；点不够则用配置值。

    屋面板高度优先取足迹内部点（避开压顶），压顶高度取边缘上带的高簇，
    避免大量略高于屋面的点把 p80 拉到明显低于压顶带。
    """
    pts = np.asarray(pts, np.float64)
    if len(pts) < 15 or not np.isfinite(roof_deck):
        return float(default_h), "config", float(roof_deck)
    xz = pts[:, [0, 2]]
    inside = _point_in_poly(xz, poly)
    for h in holes or []:
        inside &= ~_point_in_poly(xz, h)
    if int(inside.sum()) < 10:
        return float(default_h), "config", float(roof_deck)

    def _dist_to_rings(pxz, rings):
        dmin = np.full(len(pxz), 1e9, np.float64)
        for ring in rings:
            rr = _loop_ring(ring)
            for i in range(len(rr)):
                a, b = rr[i], rr[(i + 1) % len(rr)]
                ab = b - a
                L2 = float(np.dot(ab, ab))
                if L2 < 1e-12:
                    d = np.linalg.norm(pxz - a, axis=1)
                else:
                    t = np.clip(((pxz - a) @ ab) / L2, 0.0, 1.0)
                    d = np.linalg.norm(pxz - (a + t[:, None] * ab), axis=1)
                dmin = np.minimum(dmin, d)
        return dmin

    rings = [poly] + list(holes or [])
    dist = _dist_to_rings(xz[inside], rings)
    sel = pts[inside]
    # 内部点估计屋面板，避免把压顶算进 deck
    inner_band = max(0.45, float(band) * 0.55)
    inner = dist >= inner_band
    deck = float(roof_deck)
    if int(inner.sum()) >= 12:
        # 屋面板是内部点中最高的密簇，避免室内/体填充把中位拉到楼腰
        inner_h = sel[inner, 1]
        icent = _cluster_1d(inner_h, tol=0.08)
        if icent:
            def _icount(c):
                return int(np.sum(np.abs(inner_h - c) <= 0.10))
            scored_i = [(c, _icount(c)) for c in icent]
            dense = [s for s in scored_i if s[1] >= max(12, int(0.12 * len(inner_h)))]
            if dense:
                # 取最密簇为屋面板。若较低密簇上方 0.22–0.70 已有压顶带，
                # 优先用较低簇（降低屋面板，而不是把甲板抬向压顶）。
                maxn = max(s[1] for s in dense)
                mode = max(dense, key=lambda t: t[1])
                rim_h = sel[dist <= (float(band) + 0.25), 1]
                if len(rim_h) < 8:
                    rim_h = sel[:, 1]
                ok_decks = []
                for c, n in sorted(dense, key=lambda t: t[0]):
                    if n < max(12, int(0.50 * maxn)):
                        continue
                    rel_rim = rim_h - c
                    cope_n = int(np.sum((rel_rim >= 0.22) & (rel_rim <= 0.70)))
                    if cope_n >= max(8, int(0.08 * max(len(rel_rim), 1))):
                        ok_decks.append(c)
                if ok_decks:
                    deck = float(ok_decks[0])
                else:
                    high = max((s for s in dense if s[1] >= 0.60 * maxn),
                               key=lambda t: t[0])
                    if high[0] >= mode[0] + 0.18 and mode[1] >= 0.70 * maxn:
                        deck = float(mode[0])
                    else:
                        # 不要爬大约 0.12 m 到略高的次密簇
                        deck = float(mode[0])
            else:
                deck = float(np.percentile(inner_h, 85))
        else:
            deck = float(np.percentile(inner_h, 85))

    rel = sel[:, 1] - deck
    rim = (dist <= float(band)) & (rel >= 0.10) & (rel <= 1.35)
    if int(rim.sum()) < 10:
        # 放宽一点再试
        rim = (dist <= float(band) + 0.25) & (rel >= 0.08) & (rel <= 1.35)
    if int(rim.sum()) < 10:
        return float(default_h), "config", float(deck)

    heights = rel[rim]
    # 压顶带：紧贴屋面上方的密簇，不用单点极值/最高簇把高度拉高
    centers = _cluster_1d(heights, tol=0.10)

    def _count(c):
        return int(np.sum(np.abs(heights - c) <= 0.12))

    scored = [(c, _count(c)) for c in centers if 0.22 <= c <= 1.20]
    scored = [s for s in scored if s[1] >= max(6, int(0.10 * len(heights)))]
    h = float("nan")
    if scored:
        dense_n = max(s[1] for s in scored)
        dense = [s for s in scored if s[1] >= max(6, int(0.55 * dense_n))]
        # 紧贴屋面上方的最密压顶带，避免被略低的檐口棱或略高的离群点带走
        near = [s for s in dense if s[0] <= 0.70]
        if near:
            h = float(max(near, key=lambda t: t[1])[0])
        else:
            h = float(min(dense, key=lambda t: t[0])[0])
    if not np.isfinite(h):
        # 无清晰分簇时用中上分位，避免 p90/p95 被单个高点拉动
        h = float(np.percentile(heights, 70))
        if h < 0.22:
            h = float(np.percentile(heights, 80))
    if not np.isfinite(h) or h < 0.22 or h > 1.20:
        return float(default_h), "config", float(deck)
    return float(h), "cloud", float(deck)

def _recess_back_edges(poly: np.ndarray, min_len: float = 1.8) -> list[dict]:
    p = _loop_ring(np.asarray(poly, np.float64))
    if _poly_signed_area(p) < 0:
        p = p[::-1].copy()
    n = len(p)
    if n < 6:
        return []
    reflex = set()
    for i in range(n):
        a, b, c = p[(i - 1) % n], p[i], p[(i + 1) % n]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cr < -1e-8:
            reflex.add(i)
    edges = []
    for i in range(n):
        j = (i + 1) % n
        if i not in reflex or j not in reflex:
            continue
        a, b = p[i], p[j]
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < min_len:
            continue
        outward = np.array([d[1], -d[0]], np.float64) / ln
        tangent = d / ln
        depth_l = float(np.linalg.norm(p[i] - p[(i - 1) % n]))
        depth_r = float(np.linalg.norm(p[(j + 1) % n] - p[j]))
        recess_depth = float(min(depth_l, depth_r))
        edges.append({
            "index": i, "a": a, "b": b, "length": ln,
            "outward": outward, "tangent": tangent,
            "recess_depth": recess_depth, "ring": p,
        })
    return edges


def _gable_roof_y(planes, x: float, z: float, eaves_y: float,
                  ridge_max: float | None = None) -> float:
    """双坡：在已插入脊线顶点后取两平面的较低值（正确那一坡）。"""
    ys = []
    for n, d in (planes or []):
        y = _plane_y_at(n, d, float(x), float(z))
        if np.isfinite(y):
            ys.append(float(y))
    if not ys:
        return float(eaves_y)
    y = float(min(ys))
    y = max(y, float(eaves_y) - 0.05)
    if ridge_max is not None and np.isfinite(ridge_max):
        y = min(y, float(ridge_max))
    return y


def _ridge_hits_in_poly(planes, poly: np.ndarray) -> list[tuple[float, float, int, float]]:
    """两屋面交线与足迹边的交点，返回至少两个 (x, z, edge_i, t)。"""
    if not planes or len(planes) < 2:
        return []
    (n1, d1), (n2, d2) = planes[0], planes[1]
    if abs(float(n1[1])) < 1e-9 or abs(float(n2[1])) < 1e-9:
        return []
    a = float(n1[0] / n1[1] - n2[0] / n2[1])
    c = float(n1[2] / n1[1] - n2[2] / n2[1])
    b = float(d1 / n1[1] - d2 / n2[1])
    if abs(a) + abs(c) < 1e-10:
        return []
    r = _loop_ring(np.asarray(poly, np.float64))
    hits: list[tuple[float, float, int, float]] = []
    for i in range(len(r)):
        p, q = r[i], r[(i + 1) % len(r)]
        f0 = a * float(p[0]) + c * float(p[1]) + b
        f1 = a * float(q[0]) + c * float(q[1]) + b
        if abs(f0) <= 1e-7 and abs(f1) <= 1e-7:
            continue
        if abs(f0) <= 1e-7:
            hits.append((float(p[0]), float(p[1]), i, 0.0))
            continue
        if f0 * f1 < 0.0 or (abs(f1) <= 1e-7 and f0 * f1 <= 0.0):
            denom = f0 - f1
            t = float(f0 / denom) if abs(denom) > 1e-12 else 0.0
            t = min(1.0, max(0.0, t))
            x = float(p[0] + t * (q[0] - p[0]))
            z = float(p[1] + t * (q[1] - p[1]))
            hits.append((x, z, i, t))
    uniq: list[tuple[float, float, int, float]] = []
    for h in hits:
        if not any(abs(h[0] - u[0]) < 1e-4 and abs(h[1] - u[1]) < 1e-4 for u in uniq):
            uniq.append(h)
    if len(uniq) < 2:
        return []
    best_d, ia, ib = -1.0, 0, 1
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            d = (uniq[i][0] - uniq[j][0]) ** 2 + (uniq[i][1] - uniq[j][1]) ** 2
            if d > best_d:
                best_d, ia, ib = d, i, j
    if best_d < 0.04:
        return []
    return [uniq[ia], uniq[ib]]


def _insert_ridge_hits(ring: np.ndarray, hits) -> tuple[np.ndarray, list[int]]:
    """把脊线交点插入环，返回新环和两个交点下标。"""
    r = [np.asarray(p, np.float64).copy() for p in _loop_ring(ring)]
    # snap 到已有顶点
    idxs: list[int] = []
    pending: list[tuple[int, float, float, float]] = []  # (edge, t, x, z) to insert
    for x, z, ei, t in hits:
        snapped = None
        for k, p in enumerate(r):
            if float(np.hypot(p[0] - x, p[1] - z)) <= 0.04:
                snapped = k
                break
        if snapped is not None:
            idxs.append(snapped)
        else:
            pending.append((int(ei), float(t), float(x), float(z)))
    # 从大边下标、大 t 倒序插入，避免打乱未处理边
    pending.sort(key=lambda it: (it[0], it[1]), reverse=True)
    n0 = len(_loop_ring(ring))
    for ei, t, x, z in pending:
        # ei 是原环下标；若已插入更低边，之后的边下标会偏移
        # 因为从大到小插，当前 ei 只需加上「插在 ei 之前的点数」
        # 更稳妥：在当前 r 上找对应原边
        a = np.asarray(_loop_ring(ring)[ei], np.float64)
        b = np.asarray(_loop_ring(ring)[(ei + 1) % n0], np.float64)
        pos = None
        rr = r
        m = len(rr)
        for k in range(m):
            p, q = rr[k], rr[(k + 1) % m]
            # 点是否落在这段上
            ab = q - p
            L2 = float(np.dot(ab, ab))
            if L2 < 1e-16:
                continue
            w = np.array([x, z], np.float64) - p
            tt = float(np.dot(w, ab) / L2)
            if tt < -0.05 or tt > 1.05:
                continue
            proj = p + np.clip(tt, 0.0, 1.0) * ab
            if float(np.hypot(proj[0] - x, proj[1] - z)) <= 0.08:
                pos = k + 1
                break
        if pos is None:
            continue
        if pos >= len(r):
            r.append(np.array([x, z], np.float64))
            idxs.append(len(r) - 1)
        else:
            r.insert(pos, np.array([x, z], np.float64))
            idxs = [i + 1 if i >= pos else i for i in idxs]
            idxs.append(pos)
    if len(idxs) < 2:
        return _loop_ring(ring), []
    # 去重下标
    seen = []
    for i in idxs:
        if i not in seen:
            seen.append(i)
    if len(seen) < 2:
        return np.asarray(r, np.float64), []
    return np.asarray(r, np.float64), seen[:2]


def _ring_walk(ring: np.ndarray, i0: int, i1: int) -> np.ndarray:
    n = len(ring)
    out = [ring[i0]]
    k = i0
    guard = 0
    while k != i1 and guard < n + 2:
        k = (k + 1) % n
        out.append(ring[k])
        guard += 1
    return np.asarray(out, np.float64)


def _ensure_canopy_planes(b) -> list[tuple[np.ndarray, float]]:
    """保证雨棚有两片真正倾斜的屋面。"""
    poly = _loop_ring(np.asarray(b.footprint_xz, np.float64))
    eaves = float(b.eaves_y)
    planes = list(b.roof_planes or [])
    if len(planes) >= 2 and _roof_style(planes) == "gable":
        # 再确认倾斜够不像水平板
        tilts = [_plane_tilt_deg(n) for n, _ in planes]
        if min(tilts) >= 12.0:
            return planes
    # 屋脊：沿较长边（入口墙方向优先用已有 tangent：取最长边）
    best_t, best_ln = np.array([1.0, 0.0]), -1.0
    for i in range(len(poly)):
        t = poly[(i + 1) % len(poly)] - poly[i]
        ln = float(np.linalg.norm(t))
        if ln > best_ln:
            best_t, best_ln = t, ln
    try:
        th = _dominant_edge_angle(poly)
        loc = _world_to_local(poly, th, poly.mean(axis=0))
        depth = float(min(np.ptp(loc[:, 0]), np.ptp(loc[:, 1])))
    except Exception:
        xs, zs = float(np.ptp(poly[:, 0])), float(np.ptp(poly[:, 1]))
        depth = min(xs, zs) if min(xs, zs) > 0.3 else max(xs, zs) * 0.5
    if not np.isfinite(depth) or depth < 0.3:
        xs, zs = float(np.ptp(poly[:, 0])), float(np.ptp(poly[:, 1]))
        depth = min(xs, zs) if min(xs, zs) > 0.3 else max(xs, zs) * 0.5
    half = max(0.3, 0.5 * depth)
    rise = max(0.28, half * float(np.tan(np.deg2rad(22.0))))
    ridge = eaves + rise
    ymax = float(getattr(b, "roof_y_max", 0.0) or 0.0)
    if np.isfinite(ymax) and ymax > eaves + 0.2:
        ridge = min(ridge, ymax)
    planes = _double_pitch_planes(poly, best_t, eaves, ridge)
    b.roof_planes = planes
    b.roof_style = "gable"
    if getattr(b, "roof_y_max", 0.0) < ridge:
        b.roof_y_max = float(ridge + 0.15)
    return planes


def _emit_pitched_canopy(b, add_v, add_tri, add_quad, add_wall_quad) -> bool:
    """真正写出两坡屋面 + 山墙，而不是把四角都放到同一高度。"""
    poly = _loop_ring(np.asarray(b.footprint_xz, np.float64))
    if len(poly) < 3:
        return False
    if _poly_signed_area(poly) < 0:
        poly = poly[::-1].copy()
    planes = _ensure_canopy_planes(b)
    if len(planes) < 2:
        return False
    eaves = float(b.eaves_y)
    rmax = float(getattr(b, "roof_y_max", eaves + 2.0) or (eaves + 2.0))
    hits = _ridge_hits_in_poly(planes, poly)
    if len(hits) < 2:
        hits = _fallback_ridge_hits(planes, poly)
    if len(hits) < 2:
        return False
    ring, ids = _insert_ridge_hits(poly, hits)
    if len(ids) < 2 or len(ring) < 4:
        return False
    i0, i1 = int(ids[0]), int(ids[1])
    half_a = _ring_walk(ring, i0, i1)
    half_b = _ring_walk(ring, i1, i0)
    typ = "canopy" if str(getattr(b, "kind", "building")) == "canopy" else "roof"

    def _emit_half(half: np.ndarray) -> None:
        if len(half) < 3:
            return
        h = _loop_ring(half)
        if len(h) < 3:
            return
        if _poly_signed_area(h) < 0:
            h = h[::-1].copy()
        ids_v = []
        for x, z in h:
            y = _gable_roof_y(planes, float(x), float(z), eaves, rmax)
            ids_v.append(add_v([float(x), y, float(z)]))
        tris = triangulate_footprint(h)
        for a, b_, c in tris:
            add_tri(ids_v[a], ids_v[c], ids_v[b_], typ)

    _emit_half(half_a)
    _emit_half(half_b)

    # 墙：插入脊点后的环，屋面高度用正确的那一坡（山墙边从檐到脊）
    n = len(ring)
    bot, top = [], []
    for i in range(n):
        x, z = float(ring[i, 0]), float(ring[i, 1])
        y = _gable_roof_y(planes, x, z, eaves, rmax)
        bot.append(add_v([x, float(b.ground_y), z]))
        top.append(add_v([x, y, z]))
    for i in range(n):
        j = (i + 1) % n
        add_wall_quad(bot[i], top[i], bot[j], top[j], "wall")
    return True


def _unify_almost_flat_planes(planes, pts: np.ndarray | None,
                              poly: np.ndarray | None = None
                              ) -> list[tuple[np.ndarray, float]]:
    """同高近平屋面收成一块水平屋面，避免多平面在顶点取 max 后出现错台。

    高度只取上部屋面点，禁止把立面/室内点的中位当成檐口（否则会被压到楼腰）。
    有支撑的单片缓坡保留，不压成水平盒盖。
    """
    planes = list(planes or [])
    if not planes:
        return planes
    tilts = [_plane_tilt_deg(n) for n, _ in planes]
    # 单片有明显高差的缓坡：保留
    if len(planes) == 1 and 1.0 < tilts[0] <= 8.0 and poly is not None:
        ys_span = []
        n, d = planes[0]
        for x, z in _loop_ring(np.asarray(poly, np.float64)):
            yy = _plane_y_at(n, d, float(x), float(z))
            if np.isfinite(yy):
                ys_span.append(float(yy))
        if ys_span and (max(ys_span) - min(ys_span)) > 0.10:
            return planes
    if max(tilts) > 8.0:
        return planes
    ys: list[float] = []
    if pts is not None and len(np.asarray(pts)) >= 8:
        yarr = np.asarray(pts, np.float64)[:, 1]
        yarr = yarr[np.isfinite(yarr)]
        if len(yarr) >= 15:
            yarr = yarr[yarr >= float(np.percentile(yarr, 80))]
        ys.extend(float(v) for v in yarr)
    if (not ys) and poly is not None and len(np.asarray(poly)) >= 3:
        for n, d in planes:
            for x, z in _loop_ring(np.asarray(poly, np.float64)):
                y = _plane_y_at(n, d, float(x), float(z))
                if np.isfinite(y):
                    ys.append(float(y))
    if not ys:
        return planes
    y = float(np.median(ys))
    return [(np.array([0.0, 1.0, 0.0], np.float64), -y)]


def _poly_share_length(a: np.ndarray, b: np.ndarray, gap: float = 0.25) -> float:
    """两足迹的近似共用边界长度。"""
    if _HAS_SHAPELY:
        try:
            pa = _ShapelyPolygon(_loop_ring(a))
            pb = _ShapelyPolygon(_loop_ring(b))
            if not pa.is_valid:
                pa = pa.buffer(0)
            if not pb.is_valid:
                pb = pb.buffer(0)
            return float(pa.boundary.intersection(pb.buffer(gap)).length)
        except Exception:
            pass
    aa, bb = _loop_ring(a), _loop_ring(b)
    total = 0.0
    for i in range(len(aa)):
        p, q = aa[i], aa[(i + 1) % len(aa)]
        for j in range(len(bb)):
            r, s = bb[j], bb[(j + 1) % len(bb)]
            if _segments_collinear_overlap(p, q, r, s, eps=max(1e-6, gap)):
                # 重叠长度粗估
                t = q - p
                ln = float(np.linalg.norm(t))
                if ln < 1e-9:
                    continue
                u = t / ln
                s0, s1 = float(np.dot(p, u)), float(np.dot(q, u))
                s2, s3 = float(np.dot(r, u)), float(np.dot(s, u))
                lo, hi = max(min(s0, s1), min(s2, s3)), min(max(s0, s1), max(s2, s3))
                total += max(0.0, hi - lo)
    return float(total)


def _supported_level_roof(planes, roof: np.ndarray, poly: np.ndarray):
    """Confirm a level deck when wing fits disagree or a single fit is shallow."""
    tilts = [_plane_tilt_deg(n) for n, _ in planes]
    if not tilts or min(tilts) > 2.0 or len(roof) < 20:
        return None
    shallow_single = len(tilts) == 1 and tilts[0] > 1.0
    if not shallow_single and max(tilts) <= 8.0:
        return None
    # One vote per square metre avoids giving a densely sampled wall or
    # parapet the same influence as a surface spread across the deck.
    cells = np.floor(roof[:, [0, 2]]).astype(np.int64)
    centers, inverse, counts = np.unique(
        cells, axis=0, return_inverse=True, return_counts=True)
    centers = centers.astype(np.float64) + 0.5
    interior = (_point_in_poly(centers, poly)
                & (_dist_to_ring(centers, poly) >= 0.60)
                & (counts >= 12))
    if np.count_nonzero(interior) < max(12, 0.35 * _poly_area(poly)):
        return None
    order = np.argsort(inverse)
    y_groups = np.split(roof[order, 1], np.cumsum(counts)[:-1])
    heights = np.array([np.median(y_groups[i]) for i in np.flatnonzero(interior)])
    level = float(np.median(heights))
    support = np.abs(heights - level) <= 0.12
    xy = centers[interior][support]
    if float(support.mean()) < 0.80:
        return None
    required = .60 * np.ptp(poly, axis=0)
    if np.any(np.ptp(xy, axis=0) < required):
        # Cell centres discard up to one metre of measured span. Only count
        # the portion actually occupied by level observations in each cell.
        ids = np.flatnonzero(interior)[support]
        starts = np.r_[0, np.cumsum(counts)]
        extent = []
        for idx in ids:
            group = roof[order[starts[idx]:starts[idx+1]]]
            on_deck = group[np.abs(group[:,1]-level) <= .12]
            if len(on_deck) >= 12:
                extent.extend(np.percentile(on_deck[:,[0,2]], [10,90], axis=0))
        if not extent or np.any(np.ptp(extent, axis=0) < required):
            return None
    slope, *_ = np.linalg.lstsq(xy - xy.mean(axis=0),
                               heights[support] - heights[support].mean(),
                               rcond=None)
    if np.linalg.norm(slope) > np.tan(np.deg2rad(1.0)):
        return None
    return [(np.array([0.0, 1.0, 0.0]), float(-np.median(heights[support])))]


def _is_debris_mass(b, pts: np.ndarray, primary=None) -> bool:
    """孤立的树冠/杂物体块，不应成栋。相邻低附楼不算碎块。"""
    if str(getattr(b, "kind", "building") or "building") in ("canopy", "shed"):
        return False
    poly = _loop_ring(np.asarray(b.footprint_xz, np.float64))
    area = _footprint_solid_area(poly, b.holes_xz or [])
    width = _poly_min_width(poly)
    aabb = float((poly[:, 0].max() - poly[:, 0].min()) *
                 (poly[:, 1].max() - poly[:, 1].min()))
    fill = (area / aabb) if aabb > 1e-6 else 0.0
    nvert = len(poly)
    height = float(b.eaves_y) - float(b.ground_y)
    if getattr(b, "point_idx", None) is not None and len(b.point_idx):
        try:
            bpts = np.asarray(pts, np.float64)[np.asarray(b.point_idx, np.int64)]
        except Exception:
            bpts = pts[_point_in_poly(np.asarray(pts)[:, [0, 2]], poly)]
    else:
        bpts = pts[_point_in_poly(np.asarray(pts)[:, [0, 2]], poly)]
    mid = _midheight_interior_fill(bpts, poly, float(b.ground_y), float(b.eaves_y)) if len(bpts) else 0.0
    isolated = True
    share = 0.0
    if primary is not None and primary is not b:
        share = _poly_share_length(poly, primary.footprint_xz, gap=0.55)
        isolated = share < 1.2
        prim_h = float(primary.eaves_y) - float(primary.ground_y)
        # 贴着主楼的低附楼：保留
        if (not isolated) and height <= prim_h - 0.8 and width >= 1.5 and area >= 10.0 and fill >= 0.40:
            return False
        # 与主楼同高且共用长边：视为被拆开的主屋面，交给合并而不是当碎块删
        if (not isolated) and abs(float(b.eaves_y) - float(primary.eaves_y)) <= 0.6 and area >= 20.0:
            return False
    # 真正的第二栋：孤立但体量大、较规整、中段空心
    if isolated and area >= 80.0 and width >= 4.0 and mid < 0.40 and fill >= 0.45 and height >= 3.0:
        return False
    if isolated:
        if mid >= 0.45 and area < 150.0:
            return True
        if fill < 0.40 and nvert >= 8:
            return True
        if width < 3.0 and area < 70.0:
            return True
        if nvert >= 10 and area < 120.0 and mid >= 0.28:
            return True
        if area < 55.0 and mid >= 0.22:
            return True
        # 很矮的孤立小块
        if height < 3.5 and area < 80.0 and mid >= 0.20:
            return True
    return False


def _merge_touching_same_height(buildings: list, pts: np.ndarray, log=None) -> list:
    """把共用长边、檐口接近的平面块并回同一栋（主屋面被拆开时）。"""
    if not _HAS_SHAPELY or len(buildings) < 2:
        return buildings
    items = [b for b in buildings if str(getattr(b, "kind", "building")) != "canopy"]
    canopies = [b for b in buildings if str(getattr(b, "kind", "building")) == "canopy"]
    if len(items) < 2:
        return buildings
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if abs(float(a.eaves_y) - float(b.eaves_y)) > 0.60:
                continue
            if _roof_style(a.roof_planes) != "flat" or _roof_style(b.roof_planes) != "flat":
                continue
            if _poly_share_length(a.footprint_xz, b.footprint_xz, gap=0.30) < 1.5:
                continue
            parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for ids in groups.values():
        if len(ids) == 1:
            out.append(items[ids[0]])
            continue
        try:
            polys = []
            for i in ids:
                p = _ShapelyPolygon(_loop_ring(items[i].footprint_xz),
                                    [_loop_ring(h) for h in (items[i].holes_xz or []) if len(h) >= 3])
                if not p.is_valid:
                    p = p.buffer(0)
                polys.append(p)
            uni = _shapely_union(polys)
            if uni.geom_type == "MultiPolygon":
                uni = max(uni.geoms, key=lambda g: g.area)
            if uni.geom_type != "Polygon" or uni.area < 8.0:
                out.extend(items[i] for i in ids)
                continue
            outer = np.asarray(uni.exterior.coords[:-1], np.float64)
            holes = [np.asarray(r.coords[:-1], np.float64) for r in uni.interiors]
            wall_idx = []
            for i in ids:
                pi = getattr(items[i], "point_idx", None)
                if pi is not None and len(pi):
                    wall_idx.append(np.asarray(pi, np.int64))
                else:
                    wall_idx.append(np.flatnonzero(
                        _point_in_poly(pts[:, [0, 2]], items[i].footprint_xz)))
            if wall_idx:
                wall = pts[np.unique(np.concatenate(wall_idx))]
            else:
                wall = pts[_point_in_poly(pts[:, [0, 2]], outer)]
            # 足迹外一圈的点：中层前墙被粗轮廓裁掉时正好落在这圈里，
            # 只用于「按点云剖面重排外墙台阶」这种需要楼外证据的判据
            _pad = 2.5
            _bb = np.array([outer[:, 0].min(), outer[:, 1].min(),
                            outer[:, 0].max(), outer[:, 1].max()])
            _near = pts[((pts[:, 0] >= _bb[0] - _pad)
                         & (pts[:, 0] <= _bb[2] + _pad)
                         & (pts[:, 2] >= _bb[1] - _pad)
                         & (pts[:, 2] <= _bb[3] + _pad))]
            outer = _clean_ortho_footprint(
                outer, min_step=1.6, min_width=1.15, wall_pts=wall,
                ground_y=min(float(items[i].ground_y) for i in ids),
                eaves_y=max(float(items[i].eaves_y) for i in ids),
                log=log, near_pts=_near)
            # 选面积最大的当模板
            base = max((items[i] for i in ids),
                       key=lambda b: _footprint_solid_area(b.footprint_xz, b.holes_xz or []))
            inside = _point_in_poly(pts[:, [0, 2]], outer)
            for h in holes:
                inside &= ~_point_in_poly(pts[:, [0, 2]], h)
            sub = pts[inside] if inside.any() else pts
            y = sub[:, 1] if len(sub) else np.array([base.eaves_y])
            roof_pts = sub[y >= float(np.percentile(y, 80))] if len(sub) >= 20 else sub
            planes = _unify_almost_flat_planes(base.roof_planes, roof_pts, outer)
            eaves = float(base.eaves_y)
            if len(roof_pts):
                eaves = float(np.percentile(roof_pts[:, 1], 40))
            merged = Building(
                footprint_xz=_loop_ring(outer),
                ground_y=min(float(items[i].ground_y) for i in ids),
                eaves_y=eaves,
                holes_xz=holes,
                roof_planes=planes,
                roof_y_max=max(float(items[i].roof_y_max) for i in ids),
                point_idx=np.flatnonzero(inside) if inside is not None else None,
                kind="building",
                roof_style="flat",
            )
            out.append(merged)
            _log(log, f"LOD2：合并同高邻接屋面 {len(ids)} 块 → 1 栋 "
                 f"area={_footprint_solid_area(outer, holes):.1f}m²")
        except Exception as exc:
            _log(log, f"LOD2：同高屋面合并跳过（{exc}）")
            out.extend(items[i] for i in ids)
    return out + canopies


def _filter_debris_buildings(buildings: list, pts: np.ndarray, log=None) -> list:
    if not buildings:
        return buildings
    mains = [b for b in buildings if str(getattr(b, "kind", "building")) != "canopy"]
    canopies = [b for b in buildings if str(getattr(b, "kind", "building")) == "canopy"]
    if not mains:
        return buildings
    primary = max(mains, key=lambda b: _footprint_solid_area(b.footprint_xz, b.holes_xz or []))
    kept = []
    for b in mains:
        if b is primary:
            kept.append(b)
            continue
        if _is_debris_mass(b, pts, primary=primary):
            area = _footprint_solid_area(b.footprint_xz, b.holes_xz or [])
            _log(log, f"LOD2：丢弃疑似碎楼/树冠 area={area:.1f}m² "
                 f"verts={len(b.footprint_xz)} eaves={float(b.eaves_y):.2f}")
            continue
        kept.append(b)
    # 雨棚只保留挂在仍存在的主体上的
    kept_ids = set(id(b) for b in kept)
    # canopies are new objects; keep those whose centroid is near a kept building
    kept_can = []
    for c in canopies:
        cen = np.mean(_loop_ring(c.footprint_xz), axis=0)
        ok = False
        for b in kept:
            # 靠近主体外缘
            if bool(_point_in_poly(np.array([cen]), _loop_ring(b.footprint_xz))[0]):
                ok = True
                break
            if _poly_share_length(c.footprint_xz, b.footprint_xz, gap=0.6) >= 0.8:
                ok = True
                break
            # 中心到主体的距离不超过几米
            try:
                # 点到多边形最小距离粗估
                ring = _loop_ring(b.footprint_xz)
                dmin = 1e9
                for i in range(len(ring)):
                    a, d = ring[i], ring[(i + 1) % len(ring)]
                    ab = d - a
                    L2 = float(np.dot(ab, ab)) or 1.0
                    t = float(np.clip(np.dot(cen - a, ab) / L2, 0.0, 1.0))
                    dmin = min(dmin, float(np.linalg.norm(cen - (a + t * ab))))
                if dmin <= 4.0:
                    ok = True
                    break
            except Exception:
                ok = True
        if ok:
            kept_can.append(c)
        else:
            _log(log, "LOD2：丢弃无所依附的雨棚")
    return kept + kept_can


def _double_pitch_planes(rect: np.ndarray, ridge_dir: np.ndarray,
                         eaves_y: float, ridge_y: float
                         ) -> list[tuple[np.ndarray, float]]:
    """矩形雨棚：屋脊沿入口朝向（平行于所依墙），两坡向外。

    用垂直于屋脊的轴参数化，保证只要 ridge_y > eaves_y 且矩形有宽度，
    就一定返回两片斜面，而不是水平退回。
    """
    r = _loop_ring(np.asarray(rect, np.float64))
    if len(r) < 3:
        return [(np.array([0.0, 1.0, 0.0]), -float(eaves_y))]
    rd = np.asarray(ridge_dir, np.float64).reshape(-1)
    if rd.size < 2 or float(np.linalg.norm(rd[:2])) < 1e-9:
        # 缺方向时取较长边
        best, best_ln = None, -1.0
        for i in range(len(r)):
            t = r[(i + 1) % len(r)] - r[i]
            ln = float(np.linalg.norm(t))
            if ln > best_ln:
                best, best_ln = t, ln
        rd = best if best is not None else np.array([1.0, 0.0])
    rd = rd[:2] / (np.linalg.norm(rd[:2]) + 1e-12)
    perp = np.array([-rd[1], rd[0]], np.float64)
    s = r @ perp
    s0, s1 = float(np.min(s)), float(np.max(s))
    if abs(s1 - s0) < 0.15:
        # 沿当前 ridge 几乎没有宽度：改用较短轴
        s = r @ rd
        s0, s1 = float(np.min(s)), float(np.max(s))
        perp, rd = rd, perp
    mid_s = 0.5 * (s0 + s1)
    ey = float(eaves_y)
    ry = float(ridge_y)
    if not np.isfinite(ry) or ry < ey + 0.12:
        half = 0.5 * abs(s1 - s0)
        ry = ey + max(0.35, half * float(np.tan(np.deg2rad(22.0))))

    def _plane_at_eave(s_eave: float) -> tuple[np.ndarray, float] | None:
        denom = float(s_eave - mid_s)
        if abs(denom) < 1e-6:
            return None
        slope = (ey - ry) / denom  # dy/ds
        n = np.array([-slope * perp[0], 1.0, -slope * perp[1]], np.float64)
        ln = float(np.linalg.norm(n))
        if ln < 1e-12:
            return None
        n = n / ln
        if n[1] < 0:
            n = -n
        # 脊线中点附近的一点
        c = r.mean(axis=0)
        p = np.array([float(c[0]), ry, float(c[1])], np.float64)
        return (n, -float(np.dot(n, p)))

    p0, p1 = _plane_at_eave(s0), _plane_at_eave(s1)
    planes = [p for p in (p0, p1) if p is not None]
    if len(planes) < 2:
        return [(np.array([0.0, 1.0, 0.0]), -ey)]
    return planes

def _porch_rect(edge: dict, depth: float, inset: float = 0.15) -> np.ndarray:
    a = np.asarray(edge["a"], np.float64)
    b = np.asarray(edge["b"], np.float64)
    t = np.asarray(edge["tangent"], np.float64)
    o = np.asarray(edge["outward"], np.float64)
    a2 = a + t * inset
    b2 = b - t * inset
    if float(np.linalg.norm(b2 - a2)) < 1.2:
        a2, b2 = a, b
    return np.array([
        a2, b2,
        b2 + o * depth,
        a2 + o * depth,
    ], np.float64)


def _rect_overlap_ok(rect, buildings, host) -> bool:
    if not _HAS_SHAPELY:
        return True
    try:
        pr = _ShapelyPolygon(rect)
        if not pr.is_valid or pr.area < 2.0:
            return False
        for b in buildings:
            if b is host:
                # 允许与主体在凹口处少量相交，但不能吃掉大块主体
                pb = _ShapelyPolygon(b.footprint_xz, b.holes_xz or [])
                inter = pr.intersection(pb).area
                if inter > 0.35 * pr.area:
                    return False
                continue
            pb = _ShapelyPolygon(b.footprint_xz, b.holes_xz or [])
            if pr.intersection(pb).area > 0.15 * pr.area:
                return False
        return True
    except Exception:
        return True



def _door_gaps_on_edge(pts: np.ndarray, a, b, ground_y: float, eaves_y: float,
                       band: float = 0.55) -> list[dict]:
    """沿墙找出中段高度上两侧有墙、中间空缺的门洞窗口。"""
    pts = np.asarray(pts, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    t = b - a
    ln = float(np.linalg.norm(t))
    if ln < 2.4 or len(pts) < 8:
        return []
    u = t / ln
    # 只用门扇高度带，避免门头/山花点把门洞填满
    y0 = float(ground_y) + 0.40
    y1 = min(float(eaves_y) - 0.80, float(ground_y) + 2.15)
    if y1 <= y0 + 0.6:
        y1 = float(ground_y) + 2.05
    mid = pts[(pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
    if len(mid) < 4:
        return []
    rel = mid[:, [0, 2]] - a
    s = rel @ u
    dist = np.linalg.norm(rel - s[:, None] * u, axis=1)
    on = (s >= -0.15) & (s <= ln + 0.15) & (dist <= float(band))
    nbin = max(6, int(np.ceil(ln / 0.35)))
    occ = []
    for k in range(nbin):
        lo, hi = (k / nbin) * ln, ((k + 1) / nbin) * ln
        occ.append(int(np.sum(on & (s >= lo) & (s < hi + 1e-6))) >= 2)
    gaps = []
    k = 0
    while k < nbin:
        if occ[k]:
            k += 1
            continue
        k0 = k
        while k < nbin and not occ[k]:
            k += 1
        k1 = k
        # 两侧需要有墙
        left = occ[max(0, k0 - 2):k0]
        right = occ[k1:min(nbin, k1 + 2)]
        if not left or not right or not any(left) or not any(right):
            continue
        lo, hi = (k0 / nbin) * ln, (k1 / nbin) * ln
        width = hi - lo
        if 0.90 <= width <= 2.80:
            gaps.append({"s0": lo, "s1": hi, "width": width, "center": 0.5 * (lo + hi)})
    return gaps


def _pediment_cluster(pts: np.ndarray, a, b, outward, s0: float, s1: float,
                      ground_y: float, eaves_y: float) -> dict | None:
    """门洞上方、略伸出墙面的小门头/山花点簇。"""
    pts = np.asarray(pts, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    t = b - a
    ln = float(np.linalg.norm(t))
    if ln < 1.0 or len(pts) < 6:
        return None
    u = t / ln
    o = np.asarray(outward, np.float64)
    y0 = float(ground_y) + 2.00
    y1 = min(float(eaves_y) - 0.50, float(ground_y) + 3.80)
    if y1 <= y0 + 0.25:
        return None
    rel = pts[:, [0, 2]] - a
    s = rel @ u
    out_d = rel @ o
    mask = ((pts[:, 1] >= y0) & (pts[:, 1] <= y1)
            & (s >= s0 - 0.40) & (s <= s1 + 0.40)
            & (out_d >= 0.04) & (out_d <= 1.05))
    if int(mask.sum()) < 6:
        return None
    cl = pts[mask]
    depth = float(np.percentile(out_d[mask], 75))
    return {
        "depth": float(np.clip(depth, 0.30, 0.90)),
        "y_lo": float(np.percentile(cl[:, 1], 20)),
        "y_hi": float(np.percentile(cl[:, 1], 85)),
        "n": int(mask.sum()),
        "s0": float(np.percentile(s[mask], 10)),
        "s1": float(np.percentile(s[mask], 90)),
    }


def _make_door_head(host, edge: dict, gap: dict, ped: dict | None,
                    pts: np.ndarray, log=None):
    a = np.asarray(edge["a"], np.float64)
    t = np.asarray(edge["tangent"], np.float64)
    o = np.asarray(edge["outward"], np.float64)
    ln = float(edge["length"])
    width = float(gap["width"])
    if ped is not None:
        width = max(width, float(ped["s1"] - ped["s0"]))
    width = float(np.clip(width + 0.35, 1.40, 3.60))
    center = float(gap["center"])
    if ped is not None:
        center = 0.5 * (float(ped["s0"]) + float(ped["s1"]))
    depth = 0.45 if ped is None else float(ped["depth"])
    depth = float(np.clip(depth, 0.35, 0.85))
    # 小门头面积下限略放宽，避免 1.4×0.35 因 0.49<0.55 被丢掉后改挂到长墙
    if width * depth < 0.55:
        depth = min(0.85, max(depth, 0.55 / max(width, 1e-6)))
    if width * depth > 3.4:
        depth = max(0.35, 3.4 / max(width, 1e-6))
    s0 = float(np.clip(center - 0.5 * width, 0.05, max(0.10, ln - 0.10)))
    s1 = float(np.clip(center + 0.5 * width, s0 + 1.20, ln - 0.05))
    p0 = a + t * s0
    p1 = a + t * s1
    rect = np.array([p0, p1, p1 + o * depth, p0 + o * depth], np.float64)
    # 门头必须在山墙外侧；若大部分落在主体足迹内则翻转出法向
    try:
        host_poly = _loop_ring(np.asarray(host.footprint_xz, np.float64))
        if _HAS_SHAPELY:
            pr = _ShapelyPolygon(rect)
            ph = _ShapelyPolygon(host_poly)
            inside = float(pr.intersection(ph).area)
            if inside > 0.45 * max(_poly_area(rect), 1e-6):
                o = -o
                edge = dict(edge)
                edge["outward"] = o
                rect = np.array([p0, p1, p1 + o * depth, p0 + o * depth], np.float64)
    except Exception:
        pass
    if _poly_area(rect) < 0.40 or _poly_area(rect) > 3.6:
        return None
    gy = float(host.ground_y)
    ey = float(host.eaves_y)
    if ped is not None:
        eaves = min(float(ped["y_lo"]), ey - 0.8)
        ridge = min(max(float(ped["y_hi"]), eaves + 0.20), ey - 0.35)
    else:
        eaves = gy + 2.20
        ridge = min(eaves + 0.35, ey - 0.50)
    eaves = float(np.clip(eaves, gy + 1.90, ey - 0.70))
    ridge = float(np.clip(max(ridge, eaves + 0.18), eaves + 0.18, ey - 0.30))
    planes = _double_pitch_planes(rect, t, eaves, ridge)
    canopy = Building(
        footprint_xz=_loop_ring(rect),
        ground_y=gy,
        eaves_y=float(eaves),
        holes_xz=[],
        roof_planes=planes,
        roof_y_max=min(float(ridge) + 0.15, ey - 0.20),
        point_idx=np.flatnonzero(_point_in_poly(pts[:, [0, 2]], rect)),
        kind="canopy",
        roof_style="gable",
        canopy_basis="door_head",
        has_eaves=False,
        has_parapet=False,
    )
    host.entrance_edge_index = int(edge["index"])
    host.entrance_edge_mid = 0.5 * (np.asarray(edge["a"], np.float64)
                                    + np.asarray(edge["b"], np.float64))
    host.entrance_outward = np.asarray(edge["outward"], np.float64)
    _log(log, f"LOD2：山墙门头 { _poly_area(rect):.2f}m² "
         f"width={width:.2f} depth={depth:.2f}")
    return canopy


def _attach_door_heads(buildings: list, pts: np.ndarray, log=None) -> list:
    """在有门洞证据的短墙（山墙）上放小门头，不按最宽凹口去挖雨棚。"""
    if not buildings:
        return buildings
    pts = np.asarray(pts, np.float64)
    out = list(buildings)
    for host in list(buildings):
        kind = str(getattr(host, "kind", "building") or "building")
        if kind in ("canopy", "shed"):
            continue
        if host.eaves_y - host.ground_y < 4.0:
            continue
        ring = _loop_ring(np.asarray(host.footprint_xz, np.float64))
        if _poly_signed_area(ring) < 0:
            ring = ring[::-1].copy()
        n = len(ring)
        if n < 3:
            continue
        edge_len = [float(np.linalg.norm(ring[(i + 1) % n] - ring[i])) for i in range(n)]
        max_len = max(edge_len) if edge_len else 0.0
        cands = []
        for i in range(n):
            a, b = ring[i], ring[(i + 1) % n]
            ln = edge_len[i]
            if ln < 2.4:
                continue
            d = b - a
            outward = np.array([d[1], -d[0]], np.float64) / ln
            tangent = d / ln
            gaps = _door_gaps_on_edge(pts, a, b, host.ground_y, host.eaves_y)
            short = bool(max_len > 1e-6 and ln <= 0.72 * max_len)
            ped0 = _pediment_cluster(pts, a, b, outward, 0.3, ln - 0.3,
                                     host.ground_y, host.eaves_y)
            # 短墙上若门洞占用率不明显，仍可根据伸出的山花点放门头
            if not gaps and short:
                if ped0 is not None and int(ped0.get("n", 0)) >= 8:
                    gaps = [{
                        "s0": float(ped0["s0"]),
                        "s1": float(ped0["s1"]),
                        "width": max(1.2, float(ped0["s1"] - ped0["s0"])),
                        "center": 0.5 * (float(ped0["s0"]) + float(ped0["s1"])),
                    }]
            if not gaps:
                continue
            # 一条边上取最清楚的门洞
            gap = max(gaps, key=lambda g: min(g["width"], 2.2) - 0.15 * abs(g["width"] - 1.6))
            # 短墙上用整段山花跨度补全被切碎的门洞窗口
            if short and ped0 is not None and int(ped0.get("n", 0)) >= 6:
                gap = dict(gap)
                gap["s0"] = min(float(gap["s0"]), float(ped0["s0"]))
                gap["s1"] = max(float(gap["s1"]), float(ped0["s1"]))
                gap["width"] = max(float(gap["width"]), float(gap["s1"] - gap["s0"]))
                gap["center"] = 0.5 * (float(gap["s0"]) + float(gap["s1"]))
            ped = _pediment_cluster(pts, a, b, outward, gap["s0"], gap["s1"],
                                    host.ground_y, host.eaves_y)
            if ped is None and short and ped0 is not None:
                ped = ped0
            short_bonus = 1.15 if short else 0.0
            ped_bonus = 1.4 if ped is not None else 0.0
            score = short_bonus + ped_bonus + min(gap["width"], 2.2)
            cands.append((score, {
                "index": i, "a": a, "b": b, "length": ln,
                "outward": outward, "tangent": tangent, "ring": ring,
            }, gap, ped))
        if not cands:
            continue
        # 与已有邻栋共用的边（贴墙棚屋一侧）不作门头
        def _edge_shared(edge) -> bool:
            seg = np.array([edge["a"], edge["b"]], np.float64)
            for b in out:
                if b is host:
                    continue
                if _poly_share_length(seg, b.footprint_xz, gap=0.40) >= 1.0:
                    return True
            return False
        cands.sort(key=lambda t: t[0], reverse=True)
        short_cands = [t for t in cands if t[1]["length"] <= 0.72 * max_len]
        # 有棚屋时优先对面那条短山墙，不要放在共墙短边
        shed_mid = None
        for b in out:
            if b is host:
                continue
            if str(getattr(b, "kind", "")) == "shed":
                shed_mid = np.asarray(b.footprint_xz, np.float64).mean(axis=0)
                break
        if shed_mid is not None and short_cands:
            def _away(t):
                mid = 0.5 * (np.asarray(t[1]["a"]) + np.asarray(t[1]["b"]))
                return float(np.linalg.norm(mid - shed_mid))
            short_cands = sorted(short_cands, key=_away, reverse=True)
        # 短墙有证据则先只试短墙；斜长墙的假缺口不得抢走门头
        groups = [short_cands, [t for t in cands if t not in short_cands]] if short_cands else [cands]
        placed = False
        for group in groups:
            if placed:
                break
            for _score, edge, gap, ped in group:
                if _edge_shared(edge):
                    continue
                canopy = _make_door_head(host, edge, gap, ped, pts, log=log)
                if canopy is None:
                    continue
                # 不要和已有棚屋/建筑大面积重叠
                clash = False
                for b in out:
                    if b is host:
                        continue
                    try:
                        inter = 0.0
                        if _HAS_SHAPELY:
                            pr = _ShapelyPolygon(canopy.footprint_xz)
                            pb = _ShapelyPolygon(b.footprint_xz)
                            inter = float(pr.intersection(pb).area)
                        if inter > 0.20 * _poly_area(canopy.footprint_xz):
                            clash = True
                            break
                    except Exception:
                        pass
                if clash:
                    continue
                out.append(canopy)
                placed = True
                break
        if not placed:
            continue
    return out


def _attach_canopies(buildings: list, pts: np.ndarray, log=None
                     ) -> list:
    """入口改为小门头/山花，不再把最宽凹口自动当成双坡雨棚。"""
    return _attach_door_heads(buildings, pts, log=log)


def _make_canopy(b, rect, edge, pts, host, log, existing=False) -> None:
    depth = float(np.max(np.linalg.norm(
        rect - rect.mean(axis=0), axis=1)))  # rough
    # 用矩形在屋脊方向上的较短跨度作进深
    xs = float(np.ptp(rect[:, 0])); zs = float(np.ptp(rect[:, 1]))
    depth = min(xs, zs) if min(xs, zs) > 0.5 else max(xs, zs) * 0.5
    porch_pts = pts[_point_in_poly(pts[:, [0, 2]], b.footprint_xz)]
    basis = "low_mass_outline"
    if len(porch_pts) >= 25:
        y = porch_pts[:, 1]
        mid = porch_pts[(y >= b.ground_y + 1.2) & (y <= host.eaves_y - 1.0)]
        if len(mid) >= 12:
            basis = "point_cloud"
            eaves = float(np.percentile(mid[:, 1], 20))
            ridge = float(np.percentile(mid[:, 1], 90))
        else:
            basis = "low_mass_sparse_cloud"
            eaves = float(b.eaves_y)
            ridge = eaves + min(0.9, max(0.35, 0.22 * depth))
    else:
        eaves = float(b.eaves_y)
        ridge = eaves + min(0.9, max(0.35, 0.22 * depth))
        basis = "low_mass_sparse_cloud"
    eaves = min(max(eaves, b.ground_y + 1.6), host.eaves_y - 1.0)
    min_rise = max(0.35, 0.5 * depth * float(np.tan(np.deg2rad(22.0))))
    ridge = min(max(ridge, eaves + min_rise), max(eaves + min_rise, host.eaves_y - 0.35))
    b.kind = "canopy"
    b.roof_style = "gable"
    b.canopy_basis = basis
    b.has_eaves = False
    b.has_parapet = False
    b.eaves_y = float(eaves)
    b.roof_planes = _double_pitch_planes(
        b.footprint_xz, edge["tangent"], eaves, ridge)
    b.roof_y_max = min(float(ridge) + 0.35, host.eaves_y - 0.2)
    _log(log, f"LOD2：低体量改为双坡雨棚 basis={basis}")


def _apply_envelope_params(buildings: list, pts: np.ndarray, settings) -> None:
    oh = float(getattr(settings, "lod_eaves_overhang_m", 0.28) or 0.28)
    pt = float(getattr(settings, "lod_parapet_thickness_m", 0.25) or 0.25)
    ph_def = float(getattr(settings, "lod_parapet_height_m", 0.65) or 0.65)
    for b in buildings:
        # 分型要带点云份额：窄翼拟合出的浅假坡不能把主体判成 gable
        _rp = None
        try:
            _planes = list(getattr(b, "roof_planes", None) or [])
            if len(_planes) >= 2 and pts is not None and len(pts) >= 30:
                _idx = getattr(b, "point_idx", None)
                _sel = pts[np.asarray(_idx, np.int64)] if (
                    _idx is not None and len(_idx)) else None
                if _sel is None or len(_sel) < 30:
                    _ins = _point_in_poly(
                        pts[:, [0, 2]], np.asarray(b.footprint_xz, np.float64))
                    for _h in (getattr(b, "holes_xz", None) or []):
                        if _h is not None and len(_h) >= 3:
                            _ins &= ~_point_in_poly(pts[:, [0, 2]], _h)
                    _sel = pts[_ins]
                if _sel is not None and len(_sel) >= 30:
                    _y = _sel[:, 1]
                    _rp = _sel[_y >= float(np.percentile(_y, 85))]
        except Exception:
            _rp = None
        style = _roof_style(b.roof_planes,
                            weights=_plane_point_weights(b.roof_planes, _rp))
        b.roof_style = style
        if str(getattr(b, "kind", "building")) in ("canopy", "shed"):
            if str(getattr(b, "kind", "building")) == "shed":
                b.roof_style = _roof_style(b.roof_planes, loose=True)
                b.has_eaves = True
                if float(getattr(b, "eaves_overhang_m", 0.0) or 0.0) < 0.05:
                    b.eaves_overhang_m = 0.08
                b.has_parapet = False
                b.parapet_height_m = 0.0
                b.parapet_thickness_m = 0.0
                b.parapet_source = ""
            else:
                b.has_eaves = False
                b.has_parapet = False
                b.eaves_overhang_m = 0.0
                b.parapet_height_m = 0.0
                b.parapet_thickness_m = 0.0
            continue
        if style == "flat":
            b.eaves_overhang_m = oh
            b.has_eaves = oh >= 0.08
            # 屋面板高度取檐口附近
            deck = float(b.eaves_y)
            rim = []
            for n, d in b.roof_planes or []:
                for x, z in _loop_ring(b.footprint_xz):
                    y = _plane_y_at(n, d, float(x), float(z))
                    if np.isfinite(y):
                        rim.append(y)
            if rim:
                deck = float(np.median(rim))
            sel = pts
            if getattr(b, "point_idx", None) is not None and len(b.point_idx):
                try:
                    sel = pts[np.asarray(b.point_idx, np.int64)]
                except Exception:
                    sel = pts
            h, src, used_deck = _estimate_parapet_height(
                sel, b.footprint_xz, b.holes_xz or [], deck, ph_def)
            # 压顶带允许时，下调屋面板；压顶高度留在原压顶带，不要随屋面板一起下移
            if (src == "cloud" and np.isfinite(used_deck)
                    and 0.08 <= (float(b.eaves_y) - float(used_deck)) <= 0.55):
                shift = float(b.eaves_y) - float(used_deck)
                b.eaves_y = float(used_deck)
                new_planes = []
                for nrm, dd in (b.roof_planes or []):
                    nrm = np.asarray(nrm, np.float64)
                    new_planes.append((nrm, float(dd) + shift * float(nrm[1])))
                if new_planes:
                    b.roof_planes = new_planes
                h = float(np.clip(float(h) + shift, 0.22, 1.20))
            b.parapet_height_m = float(h)
            b.parapet_thickness_m = float(pt)
            b.parapet_source = src
            b.has_parapet = h >= 0.12 and pt >= 0.08
        else:
            b.eaves_overhang_m = 0.0
            b.has_eaves = False
            b.has_parapet = False
            b.parapet_height_m = 0.0
            b.parapet_thickness_m = 0.0


def _is_green_color(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, np.float64)
    if c.ndim == 1:
        c = c.reshape(1, 3)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    return (g > r + 10.0) & (g > b + 8.0) & (g >= 60.0)


def _iter_polygons(geom):
    if geom is None or geom.is_empty:
        return
    gt = geom.geom_type
    if gt == "Polygon":
        yield geom
    elif gt in ("MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            yield from _iter_polygons(g)


def _shapely_rings(geom, min_area: float = 8.0) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    out = []
    for g in _iter_polygons(geom):
        if g.is_empty:
            continue
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty or g.area < min_area:
            continue
        if g.geom_type != "Polygon":
            out.extend(_shapely_rings(g, min_area=min_area))
            continue
        outer = np.asarray(g.exterior.coords[:-1], np.float64)
        holes = [np.asarray(r.coords[:-1], np.float64) for r in g.interiors
                 if len(r.coords) >= 4]
        if len(outer) >= 3 and _poly_area(outer) >= min_area:
            out.append((outer, holes))
    return out


def _simplify_site_ring(poly: np.ndarray, min_step: float = 2.2) -> np.ndarray:
    p = _loop_ring(np.asarray(poly, np.float64))
    if len(p) < 3:
        return p
    # 先轻度抽稀，再正交清理，保证大块而不是贴边碎三角
    if _HAS_SHAPELY:
        try:
            g = _ShapelyPolygon(p)
            if not g.is_valid:
                g = g.buffer(0)
            g = g.simplify(max(0.8, min_step * 0.5), preserve_topology=True)
            if g.geom_type == "Polygon" and g.area > 1.0:
                p = np.asarray(g.exterior.coords[:-1], np.float64)
        except Exception:
            pass
    p = _clean_ortho_footprint(p, min_step=min_step, min_width=1.5)
    return _loop_ring(p)


def _rings_to_mesh(rings, typ: str, gy: float, min_area: float = 8.0):
    vv, ff, tt = [], [], []
    for outer, holes in rings:
        outer = _loop_ring(outer)
        if len(outer) < 3 or _poly_area(outer) < min_area:
            continue
        if _poly_signed_area(outer) < 0:
            outer = outer[::-1].copy()
        hs = []
        for h in holes or []:
            hr = _loop_ring(h)
            if len(hr) < 3:
                continue
            if _poly_signed_area(hr) > 0:
                hr = hr[::-1].copy()
            hs.append(hr)
        try:
            tris = triangulate_polygon(outer, hs)
        except Exception:
            tris = []
        if not tris and not hs:
            try:
                tris = triangulate_footprint(outer)
            except Exception:
                tris = []
        if not tris:
            continue
        coords = [outer] + hs
        pts = np.vstack(coords)
        base = len(vv)
        for x, z in pts:
            vv.append([float(x), float(gy), float(z)])
        for a, b, c in tris:
            ff.append([base + a, base + c, base + b])
            tt.append(typ)
    return vv, ff, tt


def build_ground_blocks(points: np.ndarray, buildings: list,
                        colors: np.ndarray | None = None,
                        pad: float = 2.0, buffer_m: float = 3.0,
                        cell: float = 0.9
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | tuple[None, None, None, None]:
    """建筑外缓冲为少数大块铺装，其余场地为绿地，避免贴边碎三角。"""
    pts = np.asarray(points, np.float64)
    if len(pts) < 10:
        return None, None, None, None
    x0, x1 = np.percentile(pts[:, 0], [2.0, 98.0])
    z0, z1 = np.percentile(pts[:, 2], [2.0, 98.0])
    x0, x1 = float(x0 - pad), float(x1 + pad)
    z0, z1 = float(z0 - pad), float(z1 + pad)
    if buildings:
        gy = min(float(b.ground_y) for b in buildings) - 0.04
    else:
        gy = float(np.percentile(pts[:, 1], 5)) - 0.04
    if x1 - x0 < 1.0 or z1 - z0 < 1.0:
        return None, None, None, None

    site_rect = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], np.float64)

    def _fallback_quad():
        gV, gF, ggy = build_ground_quad(points, buildings, pad=pad)
        if gV is None:
            return None, None, None, None
        types = np.array(["pavement"] * len(gF), dtype=object)
        return gV, gF, types, float(ggy)

    if not _HAS_SHAPELY:
        # 无 shapely 时用很粗的栅格，再收成少数大块
        return _build_ground_blocks_raster(
            pts, buildings, colors, x0, x1, z0, z1, gy, buffer_m, cell=max(2.2, cell * 2))

    try:
        site = _ShapelyPolygon(site_rect)
        bpolys = []
        for b in buildings or []:
            try:
                p = _ShapelyPolygon(_loop_ring(b.footprint_xz),
                                    [_loop_ring(h) for h in (b.holes_xz or []) if len(h) >= 3])
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty and p.area > 0.5:
                    bpolys.append(p)
            except Exception:
                continue
        if bpolys:
            bun = _shapely_union(bpolys)
            if not bun.is_valid:
                bun = bun.buffer(0)
        else:
            bun = _ShapelyPolygon()
        pav_raw = bun.buffer(float(buffer_m)) if not bun.is_empty else _ShapelyPolygon()
        if not pav_raw.is_empty:
            pav_raw = pav_raw.difference(bun) if not bun.is_empty else pav_raw
        grass_raw = site
        if not bun.is_empty:
            grass_raw = grass_raw.difference(bun.buffer(float(buffer_m)))
        else:
            grass_raw = site

        # 有颜色时：缓冲外的绿地按大块绿色区域切一刀，其余并入铺装
        if colors is not None and len(colors) == len(pts) and not grass_raw.is_empty:
            green_geom = _green_regions_as_polygon(
                pts, np.asarray(colors, np.uint8), gy, x0, x1, z0, z1)
            if green_geom is not None and not green_geom.is_empty:
                g_keep = grass_raw.intersection(green_geom).buffer(0)
                rest = grass_raw.difference(green_geom).buffer(0)
                grass_raw = g_keep
                if not rest.is_empty:
                    pav_raw = pav_raw.union(rest) if not pav_raw.is_empty else rest

        # 简化成少数大块
        if not pav_raw.is_empty:
            pav_raw = pav_raw.buffer(0.15).buffer(-0.15).simplify(1.4, preserve_topology=True)
        if not grass_raw.is_empty:
            grass_raw = grass_raw.buffer(0.15).buffer(-0.15).simplify(1.8, preserve_topology=True)

        pav_rings = _shapely_rings(pav_raw, min_area=6.0) if not pav_raw.is_empty else []
        grass_rings = _shapely_rings(grass_raw, min_area=8.0) if not grass_raw.is_empty else []
        # 外环再正交抽稀；孔（建筑轮廓）保持，避免铺装吃进楼体
        pav_rings2 = []
        for outer, holes in pav_rings:
            outer2 = _simplify_site_ring(outer, min_step=2.0)
            holes2 = []
            for h in holes:
                hh = _loop_ring(h)
                if _poly_area(hh) >= 2.0:
                    holes2.append(hh)
            if _poly_area(outer2) >= 6.0:
                pav_rings2.append((outer2, holes2))
        grass_rings2 = []
        for outer, holes in grass_rings:
            outer2 = _simplify_site_ring(outer, min_step=2.4)
            holes2 = []
            for h in holes:
                hh = _loop_ring(h)
                if _poly_area(hh) >= 4.0:
                    holes2.append(hh)
            if _poly_area(outer2) >= 8.0:
                grass_rings2.append((outer2, holes2))

        V, F, T = [], [], []
        for typ, rings in (("pavement", pav_rings2), ("grass", grass_rings2)):
            vv, ff, tt = _rings_to_mesh(rings, typ, gy)
            if not vv:
                continue
            off = len(V)
            V.extend(vv)
            F.extend([[a + off, b + off, c + off] for a, b, c in ff])
            T.extend(tt)
        if len(F) < 2:
            return _fallback_quad()
        return (np.asarray(V, np.float64), np.asarray(F, np.int32),
                np.asarray(T, dtype=object), float(gy))
    except Exception:
        return _build_ground_blocks_raster(
            pts, buildings, colors, x0, x1, z0, z1, gy, buffer_m, cell=max(2.2, cell * 2))


def _green_regions_as_polygon(pts, colors, gy, x0, x1, z0, z1, cell: float = 2.2):
    """把偏绿的低点收成少数大块多边形（粗栅格 + 闭运算）。"""
    if not _HAS_SHAPELY:
        return None
    low = pts[pts[:, 1] <= gy + 1.6]
    col = colors[pts[:, 1] <= gy + 1.6]
    if len(low) < 20:
        return None
    gmask = _is_green_color(col)
    if int(gmask.sum()) < 10:
        return None
    w = int(min(80, max(6, np.ceil((x1 - x0) / cell) + 2)))
    h = int(min(80, max(6, np.ceil((z1 - z0) / cell) + 2)))
    sx = (x1 - x0) / max(w - 1, 1)
    sz = (z1 - z0) / max(h - 1, 1)
    canvas = np.zeros((h, w), np.uint8)
    ii = np.clip(((low[gmask, 0] - x0) / max(sx, 1e-9)).astype(np.int32), 0, w - 1)
    jj = np.clip(((low[gmask, 2] - z0) / max(sz, 1e-9)).astype(np.int32), 0, h - 1)
    canvas[jj, ii] = 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, k, iterations=2)
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_OPEN, k, iterations=1)
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 4:
            continue
        c = cnt.reshape(-1, 2).astype(np.float64)
        poly = np.stack([x0 + c[:, 0] * sx, z0 + c[:, 1] * sz], axis=1)
        if _poly_area(poly) < 10.0:
            continue
        try:
            g = _ShapelyPolygon(_loop_ring(poly))
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty and g.area >= 10.0:
                polys.append(g)
        except Exception:
            continue
    if not polys:
        return None
    try:
        u = _shapely_union(polys).buffer(0.4).buffer(-0.2)
        return u
    except Exception:
        return None


def _build_ground_blocks_raster(pts, buildings, colors, x0, x1, z0, z1, gy,
                                buffer_m, cell: float = 2.2):
    """无 shapely / 失败时的粗栅格回退：大核闭运算 + 正交简化。"""
    w = int(min(90, max(8, np.ceil((x1 - x0) / cell) + 2)))
    h = int(min(90, max(8, np.ceil((z1 - z0) / cell) + 2)))
    sx = (x1 - x0) / max(w - 1, 1)
    sz = (z1 - z0) / max(h - 1, 1)
    building_mask = np.zeros((h, w), np.uint8)
    for b in buildings or []:
        poly = _loop_ring(b.footprint_xz)
        pix = np.stack([
            (poly[:, 0] - x0) / max(sx, 1e-9),
            (poly[:, 1] - z0) / max(sz, 1e-9),
        ], axis=1).astype(np.int32)
        cv2.fillPoly(building_mask, [pix.reshape(-1, 1, 2)], 1)
    buf_r = max(1, int(round(buffer_m / max(min(sx, sz), 1e-3))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buf_r * 2 + 1, buf_r * 2 + 1))
    pavement = cv2.dilate(building_mask, ker) > 0
    pavement[building_mask > 0] = False
    grass = np.ones((h, w), bool)
    if colors is not None and len(colors) == len(pts):
        low = pts[pts[:, 1] <= gy + 1.6]
        low_col = np.asarray(colors, np.uint8)[pts[:, 1] <= gy + 1.6]
        if len(low) >= 20:
            gmask = _is_green_color(low_col)
            g = np.zeros((h, w), bool)
            ii = np.clip(((low[gmask, 0] - x0) / max(sx, 1e-9)).astype(np.int32), 0, w - 1)
            jj = np.clip(((low[gmask, 2] - z0) / max(sz, 1e-9)).astype(np.int32), 0, h - 1)
            if len(ii):
                g[jj, ii] = True
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            g = cv2.morphologyEx(g.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k, iterations=2) > 0
            grass = g
            rest = (~pavement) & (building_mask == 0) & (~grass)
            pavement = pavement | rest
    grass &= ~pavement
    grass &= building_mask == 0

    def _mask_to_big(mask, typ, min_step=2.2, min_area=8.0):
        m = (mask.astype(np.uint8) * 255)
        if int((m > 0).sum()) < 3:
            return [], [], []
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(
            (m > 0).astype(np.uint8), connectivity=8)
        vv, ff, tt = [], [], []
        for i in range(1, nlab):
            if int(stats[i, cv2.CC_STAT_AREA]) < 3:
                continue
            part = (lab == i).astype(np.uint8)
            contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
            if len(cnt) < 3:
                continue
            poly = np.stack([x0 + cnt[:, 0] * sx, z0 + cnt[:, 1] * sz], axis=1)
            poly = _simplify_site_ring(poly, min_step=min_step)
            if len(poly) < 3 or _poly_area(poly) < min_area:
                continue
            if _poly_signed_area(poly) < 0:
                poly = poly[::-1].copy()
            try:
                tris = triangulate_footprint(poly)
            except Exception:
                tris = []
            if not tris:
                continue
            base = len(vv)
            for x, z in poly:
                vv.append([float(x), float(gy), float(z)])
            for a, b, c in tris:
                ff.append([base + a, base + c, base + b])
                tt.append(typ)
        return vv, ff, tt

    V, F, T = [], [], []
    for typ, mask, step, amin in (
            ("pavement", pavement, 2.0, 6.0),
            ("grass", grass, 2.4, 8.0)):
        vv, ff, tt = _mask_to_big(mask, typ, min_step=step, min_area=amin)
        if not vv:
            continue
        off = len(V)
        V.extend(vv)
        F.extend([[a + off, b + off, c + off] for a, b, c in ff])
        T.extend(tt)
    if len(F) < 2:
        gV, gF, ggy = build_ground_quad(pts, buildings, pad=2.0)
        if gV is None:
            return None, None, None, None
        types = np.array(["pavement"] * len(gF), dtype=object)
        return gV, gF, types, float(ggy)
    return (np.asarray(V, np.float64), np.asarray(F, np.int32),
            np.asarray(T, dtype=object), float(gy))

def append_ground_blocks(V, F, points, buildings, colors=None, face_types=None):
    gV, gF, gT, gy = build_ground_blocks(points, buildings, colors=colors)
    if gV is None:
        V2, F2, gy2 = append_ground_quad(V, F, points, buildings)
        if face_types is None:
            return V2, F2, gy2, None
        extra = len(F2) - len(F)
        t2 = np.concatenate([
            np.asarray(face_types, dtype=object),
            np.asarray(["ground"] * max(extra, 0), dtype=object)
        ]) if extra > 0 else np.asarray(face_types, dtype=object)
        return V2, F2, gy2, t2
    V2 = np.vstack([np.asarray(V, np.float64), gV])
    F2 = np.vstack([np.asarray(F, np.int32), np.asarray(gF, np.int32) + len(V)])
    if face_types is None:
        return V2, F2, gy, gT
    t2 = np.concatenate([np.asarray(face_types, dtype=object),
                         np.asarray(gT, dtype=object)])
    return V2, F2, gy, t2


def _horiz_grad(n) -> np.ndarray:
    n = np.asarray(n, np.float64)
    h = np.array([float(n[0]), float(n[2])], np.float64)
    ln = float(np.linalg.norm(h))
    if ln < 1e-10:
        return np.zeros(2, np.float64)
    return h / ln


def _is_opposite_pitch_pair(planes, min_tilt: float = 2.0) -> bool:
    """两片屋面水平梯度大致相反，视为双坡（含浅坡）。"""
    return _pitch_pair(planes, min_tilt=min_tilt) is not None


def _plane_ring_drop(planes, poly: np.ndarray) -> float:
    ys: list[float] = []
    for n, d in (planes or []):
        for x, z in _loop_ring(np.asarray(poly, np.float64)):
            yy = _plane_y_at(n, d, float(x), float(z))
            if np.isfinite(yy):
                ys.append(float(yy))
    if len(ys) < 3:
        return 0.0
    return float(max(ys) - min(ys))


def _mass_points(b, pts: np.ndarray) -> np.ndarray:
    """已拆分体量上的点，不退回整场点云。"""
    pts = np.asarray(pts, np.float64)
    if getattr(b, "point_idx", None) is not None and len(b.point_idx):
        try:
            sel = pts[np.asarray(b.point_idx, np.int64)]
            if len(sel) >= 20:
                return sel
        except Exception:
            pass
    poly = _loop_ring(np.asarray(b.footprint_xz, np.float64))
    if len(pts) < 10 or len(poly) < 3:
        return pts[:0].reshape(0, 3)
    inside = _point_in_poly(pts[:, [0, 2]], poly)
    for h in (getattr(b, "holes_xz", None) or []):
        if h is not None and len(h) >= 3:
            inside &= ~_point_in_poly(pts[:, [0, 2]], h)
    return pts[inside]


def _strip_coping_points(roof: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """去掉边缘压顶簇，保留内部脊线和檐口点。"""
    if roof is None or len(roof) < 12 or poly is None:
        return roof
    d = _dist_to_ring(roof[:, [0, 2]], poly)
    inner = roof[d >= 0.55]
    if len(inner) < 12:
        return roof
    inner_hi = float(np.percentile(inner[:, 1], 90))
    keep = (d >= 0.50) | (roof[:, 1] <= inner_hi + 0.12)
    out = roof[keep]
    return out if len(out) >= 12 else roof


def _roof_skin_points(sel: np.ndarray, cell: float = 0.40,
                      below: float = 0.12) -> np.ndarray:
    """只保留每格最高点附近的屋面皮，去掉楼体内填充。"""
    if sel is None or len(sel) < 8:
        return np.zeros((0, 3), np.float64)
    sel = np.asarray(sel, np.float64)
    xz = sel[:, [0, 2]]
    origin = xz.min(axis=0) - cell
    ij = np.floor((xz - origin) / max(cell, 1e-3)).astype(np.int32)
    if len(ij) == 0:
        return sel
    key = ij[:, 0] * (int(ij[:, 1].max()) + 2) + ij[:, 1]
    ymax = {}
    for k, yi in zip(key, sel[:, 1]):
        if k not in ymax or yi > ymax[k]:
            ymax[k] = float(yi)
    keep = np.array([float(y) >= ymax[int(k)] - below for k, y in zip(key, sel[:, 1])])
    out = sel[keep]
    return out if len(out) >= 8 else sel


def _roof_layer_points(sel: np.ndarray, eaves_y: float,
                       poly: np.ndarray | None = None) -> np.ndarray:
    if sel is None or len(sel) < 8:
        return np.zeros((0, 3), np.float64)
    skin = _roof_skin_points(sel)
    y = skin[:, 1]
    if np.isfinite(eaves_y):
        roof = skin[y >= float(eaves_y) - 0.45]
        if len(roof) < 15:
            roof = skin
    else:
        roof = skin[y >= float(np.percentile(y, 40))]
    if poly is not None and len(roof) >= 12:
        roof = _strip_coping_points(roof, poly)
    return roof if len(roof) >= 8 else skin


def _dist_to_ring(pxz: np.ndarray, ring: np.ndarray) -> np.ndarray:
    pxz = np.asarray(pxz, np.float64)
    rr = _loop_ring(np.asarray(ring, np.float64))
    dmin = np.full(len(pxz), 1e9, np.float64)
    for i in range(len(rr)):
        a, b = rr[i], rr[(i + 1) % len(rr)]
        ab = b - a
        L2 = float(np.dot(ab, ab))
        if L2 < 1e-12:
            d = np.linalg.norm(pxz - a, axis=1)
        else:
            t = np.clip(((pxz - a) @ ab) / L2, 0.0, 1.0)
            d = np.linalg.norm(pxz - (a + t[:, None] * ab), axis=1)
        dmin = np.minimum(dmin, d)
    return dmin


def _interior_roof_span(roof: np.ndarray, poly: np.ndarray,
                        band: float = 0.60) -> float:
    """足迹内部屋面高差；排除压顶带，避免把女儿墙当成坡屋面。"""
    if roof is None or len(roof) < 10:
        return 0.0
    d = _dist_to_ring(roof[:, [0, 2]], poly)
    inner = roof[d >= float(band)]
    if len(inner) < 12:
        inner = roof
    y = inner[:, 1]
    return float(np.percentile(y, 90) - np.percentile(y, 10))


def _roof_points_pitched(roof: np.ndarray, poly: np.ndarray,
                         planes=None) -> bool:
    """用屋面点高差或平面倾斜判断是否为（浅）坡屋面。"""
    # 压顶带会把整圈拟合平面抬斜；坡屋面必须以内部屋面点高差为准
    if roof is None or len(roof) < 20:
        span = 0.0
    else:
        span = _interior_roof_span(roof, poly)
    if _is_opposite_pitch_pair(planes, 2.0) and span >= 0.10:
        return True
    if span >= 0.16:
        return True
    if roof is None or len(roof) < 20:
        if planes:
            tilts = [_plane_tilt_deg(n) for n, _ in planes]
            return bool(tilts) and max(tilts) >= 3.5 and _plane_ring_drop(planes, poly) >= 0.16
        return False
    try:
        d = _dist_to_ring(roof[:, [0, 2]], poly)
        inner = roof[d >= 0.55] if int((d >= 0.55).sum()) >= 15 else roof
        c = inner.mean(axis=0)
        _, _, vh = np.linalg.svd(inner - c, full_matrices=False)
        n = vh[-1].astype(np.float64)
        n = n / (np.linalg.norm(n) + 1e-12)
        if n[1] < 0:
            n = -n
        if _plane_tilt_deg(n) >= 3.5 and span >= 0.10:
            return True
    except Exception:
        pass
    return False


def _eaves_y_from_layers(rim_y, roof_pts: np.ndarray, poly: np.ndarray,
                         planes=None) -> float:
    """檐口高度：拟合屋面在足迹轮廓上的外沿，且不高于实测屋顶点低分位。

    注：曾试过"平屋面一律用实测屋面板高度"来抵抗轮廓外扩把檐口拉低，
    在本工程的坏稠密上反而让逐位置收口收得更狠（足迹塌到 116 m²），
    因此保留原语义；外扩造成的檐口偏低改由收口阶段兜住（见
    _rectify_unsupported_jogs 的近距重试）。
    """
    roof_pts = np.asarray(roof_pts, np.float64)
    if len(roof_pts) < 10:
        return float(np.percentile(rim_y, 5)) - 0.02 if rim_y else float("nan")
    roof_p20 = float(np.percentile(roof_pts[:, 1], 20))
    if not rim_y:
        return roof_p20
    return min(float(np.percentile(rim_y, 5)) - 0.02, roof_p20)


def _has_coping_cluster(pts: np.ndarray, b, default_h: float = 0.65) -> bool:
    deck = float(b.eaves_y)
    rim = []
    for n, d in (b.roof_planes or []):
        for x, z in _loop_ring(np.asarray(b.footprint_xz, np.float64)):
            yy = _plane_y_at(n, d, float(x), float(z))
            if np.isfinite(yy):
                rim.append(float(yy))
    if rim:
        deck = float(np.median(rim))
    h, src, _deck = _estimate_parapet_height(
        pts, b.footprint_xz, b.holes_xz or [], deck, default_h)
    return src == "cloud" and float(h) >= 0.22


def _edge_midheight_occupancy(pts: np.ndarray, a, b,
                              ground_y: float, eaves_y: float,
                              band: float = 0.50, min_bin_pts: int = 2) -> float:
    """边的中段高度点沿边占用率（0–1）。无点则 0。"""
    pts = np.asarray(pts, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    t = b - a
    ln = float(np.linalg.norm(t))
    if ln < 0.4 or len(pts) < 3:
        return 0.0
    u = t / ln
    y0 = float(ground_y) + 0.35
    y1 = float(eaves_y) - 0.35
    if y1 <= y0 + 0.3:
        y0 = float(ground_y) + 0.20
        y1 = float(eaves_y) - 0.15
    mid = pts[(pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
    if len(mid) < 2:
        return 0.0
    # 外接框预筛（精确）：band 之外的点本来就不会进 on
    _pad = float(band) + 0.25
    mid = mid[((mid[:, 0] >= min(a[0], b[0]) - _pad)
               & (mid[:, 0] <= max(a[0], b[0]) + _pad)
               & (mid[:, 2] >= min(a[1], b[1]) - _pad)
               & (mid[:, 2] <= max(a[1], b[1]) + _pad))]
    if len(mid) < 2:
        return 0.0
    rel = mid[:, [0, 2]] - a
    s = rel @ u
    perp = rel - s[:, None] * u
    dist = np.linalg.norm(perp, axis=1)
    on = (s >= -0.15) & (s <= ln + 0.15) & (dist <= float(band))
    if int(on.sum()) < 2:
        return 0.0
    nbin = max(3, int(np.ceil(ln / 0.45)))
    occupied = 0
    for k in range(nbin):
        lo, hi = (k / nbin) * ln, ((k + 1) / nbin) * ln
        if int(np.sum(on & (s >= lo) & (s < hi + 1e-6))) >= max(1, int(min_bin_pts)):
            occupied += 1
    return float(occupied / nbin)


def _edge_height_frac(pts: np.ndarray, a, b, ground_y: float, eaves_y: float,
                      band: float = 0.80, q: float = 95.0) -> float:
    """沿边条带内点的高度分位，按层高归一（0–1+）。

    贴墙单层门廊/雨棚的外墙只到半层多高，层顶没有任何点；用高度分位而不是
    仅沿向占用，才能把“只有水平低屋面、没有两层高墙面”的边界排除。
    """
    pts = np.asarray(pts, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    t = b - a
    ln = float(np.linalg.norm(t))
    h = float(eaves_y) - float(ground_y)
    if ln < 0.4 or len(pts) < 5 or h <= 0.3:
        return 0.0
    u = t / ln
    rel = pts[:, [0, 2]] - a
    s = rel @ u
    perp = rel - s[:, None] * u
    dist = np.linalg.norm(perp, axis=1)
    on = (s >= -0.15) & (s <= ln + 0.15) & (dist <= float(band))
    if int(on.sum()) < 5:
        return 0.0
    yy = pts[on, 1]
    return float((np.percentile(yy, float(q)) - float(ground_y)) / h)


def _edge_sided_occupancy(pts: np.ndarray, a, b, ground_y: float, eaves_y: float,
                          inward, lo: float = 0.08, hi: float = 0.50,
                          min_bin_pts: int = 1) -> float:
    """沿边、落在内侧 [lo, hi] 条带内的中段占用率。"""
    pts = np.asarray(pts, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    inward = np.asarray(inward, np.float64).reshape(2)
    nrm = float(np.linalg.norm(inward))
    if nrm < 1e-9:
        return 0.0
    inward = inward / nrm
    t = b - a
    ln = float(np.linalg.norm(t))
    if ln < 0.4 or len(pts) < 3:
        return 0.0
    u = t / ln
    y0 = float(ground_y) + 0.35
    y1 = float(eaves_y) - 0.35
    if y1 <= y0 + 0.3:
        y0 = float(ground_y) + 0.20
        y1 = float(eaves_y) - 0.15
    mid = pts[(pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
    if len(mid) < 2:
        return 0.0
    rel = mid[:, [0, 2]] - a
    s = rel @ u
    side = rel @ inward
    on = (s >= -0.10) & (s <= ln + 0.10) & (side >= float(lo)) & (side <= float(hi))
    if int(on.sum()) < 1:
        return 0.0
    nbin = max(3, int(np.ceil(ln / 0.50)))
    occupied = 0
    for k in range(nbin):
        blo, bhi = (k / nbin) * ln, ((k + 1) / nbin) * ln
        if int(np.sum(on & (s >= blo) & (s < bhi + 1e-6))) >= max(1, int(min_bin_pts)):
            occupied += 1
    return float(occupied / nbin)


def _roof_extends_past_edge(roof: np.ndarray, wall_pts: np.ndarray,
                            a, b, band: float = 0.50) -> bool:
    """屋面点到边，而立面中段点明显退在边内侧。"""
    if roof is None or len(roof) < 8:
        return False
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    t = b - a
    ln = float(np.linalg.norm(t))
    if ln < 1.0:
        return False
    u = t / ln

    def _along_dist(pxz):
        rel = pxz - a
        s = rel @ u
        dist = np.linalg.norm(rel - s[:, None] * u, axis=1)
        on = (s >= -0.2) & (s <= ln + 0.2)
        return dist, on

    rd, ron = _along_dist(roof[:, [0, 2]])
    roof_near = int(np.sum(ron & (rd <= band)))
    if roof_near < 6:
        return False
    if wall_pts is None or len(wall_pts) < 4:
        return True
    wd, won = _along_dist(wall_pts[:, [0, 2]])
    wall_near = won & (wd <= band)
    if int(wall_near.sum()) < 3:
        return True
    # 墙点中位比屋面点更靠内
    return float(np.median(wd[wall_near])) > float(np.median(rd[ron & (rd <= band)])) + 0.35


_DRIVEWAY_OPEN = False


def _mark_shed_edges(b, pts: np.ndarray, host=None) -> None:
    """标记共墙边（不挤墙）和敞口边（屋面+柱，不封箱）。"""
    poly = _loop_ring(np.asarray(b.footprint_xz, np.float64))
    if _poly_signed_area(poly) < 0:
        poly = poly[::-1].copy()
        b.footprint_xz = poly
    n = len(poly)
    sel = _mass_points(b, pts)
    if host is not None and len(sel) >= 8:
        try:
            in_host = _point_in_poly(sel[:, [0, 2]],
                                     _loop_ring(np.asarray(host.footprint_xz, np.float64)))
            if int((~in_host).sum()) >= 8:
                sel = sel[~in_host]
        except Exception:
            pass
    roof = _roof_layer_points(sel, float(b.eaves_y), poly)
    y0 = float(b.ground_y) + 0.30
    y1 = float(b.eaves_y) - 0.20
    wall = sel[(sel[:, 1] >= y0) & (sel[:, 1] <= y1)] if len(sel) else sel
    shared: list[int] = []
    open_i: list[int] = []
    host_poly = None
    if host is not None:
        host_poly = _loop_ring(np.asarray(host.footprint_xz, np.float64))
    for i in range(n):
        a, c = poly[i], poly[(i + 1) % n]
        ln = float(np.linalg.norm(c - a))
        if ln < 0.5:
            continue
        is_shared = False
        mid = 0.5 * (a + c)
        if host_poly is not None:
            # 只把与主体真正共线贴合的边当共墙，避免把南北侧墙误标成共享
            share = _poly_share_length(
                np.array([a, c], np.float64), host_poly, gap=0.25)
            is_shared = share >= min(1.2, 0.40 * ln)
        if is_shared:
            shared.append(i)
            continue
        # 中点落在主体内部，视为重叠残留/共墙，不是敞口
        if (not is_shared) and host_poly is not None:
            try:
                if bool(_point_in_poly(np.array([mid]), host_poly)[0]):
                    is_shared = True
            except Exception:
                pass
        if is_shared:
            if i not in shared:
                shared.append(i)
            continue
        occ = _edge_midheight_occupancy(sel, a, c, b.ground_y, b.eaves_y)
        extends = _roof_extends_past_edge(roof, wall, a, c)
        # 先记下，后面用长短边相对占用决定车道路沿敞口
        # 敞口：立面稀疏，或屋面明显探出
        if ln >= 1.6 and ((occ < 0.22 and extends) or occ < 0.14):
            open_i.append(i)
        # stash for relative test
        if not hasattr(b, "_edge_occ_tmp"):
            b._edge_occ_tmp = {}
        b._edge_occ_tmp[i] = (ln, occ, extends, is_shared)
    # 相对占用：长边若明显疏于最密的封闭端墙，也记为敞口（不要只写下共墙下标就结束）
    occ_map = getattr(b, "_edge_occ_tmp", {}) or {}
    if occ_map:
        long_thr = 0.70 * max(v[0] for v in occ_map.values())
        closed = [v[1] for i, v in occ_map.items()
                  if (not v[3]) and v[0] < long_thr and v[1] >= 0.25]
        max_closed = max(closed) if closed else 0.0
        for i, (ln, occ, extends, is_shared) in occ_map.items():
            if is_shared or i in open_i or ln < 1.6:
                continue
            is_long = ln >= long_thr
            if is_long and max_closed >= 0.28 and occ <= 0.55 * max_closed and occ < 0.45:
                open_i.append(i)
            elif is_long and extends and occ < 0.40:
                open_i.append(i)
        try:
            delattr(b, "_edge_occ_tmp")
        except Exception:
            pass
    # 车道侧：贴主楼的棚屋，非共墙长边里离主体最远的一条就是车道立面，
    # 按照片口径必须是开敞仓口；短边不再因稀疏而敞口（一端应封闭带门）。
    if _DRIVEWAY_OPEN and host_poly is not None and occ_map:
        _mx = max(v[0] for v in occ_map.values())
        _longs = [i for i, v in occ_map.items() if (not v[3]) and v[0] >= 0.70 * _mx]
        if _longs:
            _hc = np.asarray(host_poly, np.float64).mean(axis=0)

            def _far_dist(_i):
                _a = poly[_i]
                _c = poly[(_i + 1) % len(poly)]
                return float(np.linalg.norm(0.5 * (_a + _c) - _hc))

            _far = max(_longs, key=_far_dist)
            open_i = [i for i in open_i
                      if occ_map.get(i, (0.0,))[0] >= 0.70 * _mx]
            if _far not in open_i:
                open_i.append(_far)
    b.open_edge_indices = sorted(set(open_i))
    b.skip_wall_edges = sorted(set(shared + open_i))


def _shapely_poly(b):
    p = _ShapelyPolygon(_loop_ring(np.asarray(b.footprint_xz, np.float64)),
                        [_loop_ring(h) for h in (b.holes_xz or [])])
    if not p.is_valid:
        p = p.buffer(0)
    return p


def _apply_polygon_to_building(b, geom, pts: np.ndarray) -> bool:
    try:
        if geom is None or geom.is_empty:
            return False
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        if geom.geom_type != "Polygon" or geom.area < 6.0:
            return False
        if not geom.is_valid:
            geom = geom.buffer(0)
        outer = np.asarray(geom.exterior.coords[:-1], np.float64)
        holes = [np.asarray(r.coords[:-1], np.float64) for r in geom.interiors]
        if len(outer) < 4:
            return False
        b.footprint_xz = _loop_ring(outer)
        b.holes_xz = holes
        b.point_idx = np.flatnonzero(
            _point_in_poly(np.asarray(pts)[:, [0, 2]], b.footprint_xz))
        return True
    except Exception:
        return False



def _clear_footprint_overlap(annex, host, pts: np.ndarray) -> float:
    """互减附属体与主体的剩余重叠到 0，不再做可能撑回重叠的收口。"""
    try:
        pa, ph = _shapely_poly(annex), _shapely_poly(host)
        if pa is None or ph is None or pa.is_empty or ph.is_empty:
            return 0.0
        if not pa.is_valid:
            pa = pa.buffer(0)
        if not ph.is_valid:
            ph = ph.buffer(0)
        left = float(pa.intersection(ph).area)
        if left < 0.02:
            return left
        try:
            new_a = pa.difference(ph)
            if (new_a is not None and (not new_a.is_empty)
                    and float(new_a.area) >= 6.0):
                _apply_polygon_to_building(annex, new_a, pts)
        except Exception:
            pass
        try:
            pa, ph = _shapely_poly(annex), _shapely_poly(host)
            if not pa.is_valid:
                pa = pa.buffer(0)
            if not ph.is_valid:
                ph = ph.buffer(0)
            left = float(pa.intersection(ph).area)
            if left >= 0.02:
                new_h = ph.difference(pa)
                if (new_h is not None and (not new_h.is_empty)
                        and float(new_h.area) >= 6.0):
                    _apply_polygon_to_building(host, new_h, pts)
        except Exception:
            pass
        try:
            return float(_shapely_poly(annex).intersection(_shapely_poly(host)).area)
        except Exception:
            return float("nan")
    except Exception:
        return float("nan")


def _clip_annex_to_host(annex, host, pts: np.ndarray, log=None) -> None:
    """按屋面高度跳变把附属棚从主体上剪开，禁止大块足迹重叠。"""
    if not _HAS_SHAPELY:
        return
    try:
        pa, ph = _shapely_poly(annex), _shapely_poly(host)
    except Exception:
        return
    try:
        inter = pa.intersection(ph)
        inter_area = float(inter.area) if (inter is not None and not inter.is_empty) else 0.0
    except Exception:
        inter_area = 0.0
    # 即使重叠不大，也按高度把“长在主屋面上的低块”还给主体
    try:
        band = ph.buffer(0.9).intersection(pa.buffer(0.9))
    except Exception:
        band = inter
    high_geom = None
    try:
        if band is not None and (not band.is_empty) and band.area >= 0.4:
            minx, miny, maxx, maxy = band.bounds
            cell = 0.30
            xs = np.arange(minx + 0.5 * cell, maxx + 1e-6, cell)
            zs = np.arange(miny + 0.5 * cell, maxy + 1e-6, cell)
            if len(xs) >= 2 and len(zs) >= 2:
                gx, gz = np.meshgrid(xs, zs)
                grid = np.column_stack([gx.ravel(), gz.ravel()])
                inside = []
                for x, z in grid:
                    try:
                        from shapely.geometry import Point
                        inside.append(band.contains(Point(float(x), float(z)))
                                      or band.touches(Point(float(x), float(z))))
                    except Exception:
                        inside.append(False)
                inside = np.asarray(inside, bool)
                mid = 0.5 * (float(host.eaves_y) + float(annex.eaves_y))
                # 格网最高点
                pxz = np.asarray(pts)[:, [0, 2]]
                py = np.asarray(pts)[:, 1]
                high_cells = []
                for i, ok in enumerate(inside):
                    if not ok:
                        continue
                    x, z = float(grid[i, 0]), float(grid[i, 1])
                    d2 = (pxz[:, 0] - x) ** 2 + (pxz[:, 1] - z) ** 2
                    near = d2 <= (cell * 0.85) ** 2
                    if int(near.sum()) < 3:
                        continue
                    ymax = float(np.percentile(py[near], 90))
                    if ymax >= mid + 0.35 and abs(ymax - float(host.eaves_y)) < abs(
                            ymax - float(annex.eaves_y)):
                        high_cells.append((x, z))
                if len(high_cells) >= 3:
                    from shapely.geometry import MultiPoint
                    high_geom = MultiPoint(high_cells).buffer(cell * 0.75)
                    if not high_geom.is_empty:
                        high_geom = high_geom.intersection(pa)
    except Exception:
        high_geom = None
    # 旋转足迹的相交可能被算成 0；顶点落入对方内部也要剪。
    # 0.80 m² 门槛会漏掉 0.5 m² 级残片（v19/v20 要求剩余 0.00）。
    if inter_area < 0.05:
        try:
            ha = np.asarray(host.footprint_xz, np.float64)
            aa = np.asarray(annex.footprint_xz, np.float64)
            if int(_point_in_poly(ha, aa).sum()) >= 1 or int(_point_in_poly(aa, ha).sum()) >= 1:
                try:
                    inter2 = pa.buffer(0.02).intersection(ph.buffer(0.02))
                    inter_area = max(inter_area, float(inter2.area))
                except Exception:
                    inter_area = max(inter_area, 0.05)
        except Exception:
            pass
    significant_high = (high_geom is not None and (not high_geom.is_empty)
                        and float(high_geom.area) >= 1.0)
    if inter_area < 0.05 and not significant_high:
        return
    try:
        new_a = pa
        new_h = ph
        # 高格只从附属体上剪掉，不要并进主体——并进去会把主屋面铺到棚顶上
        if significant_high:
            new_a = pa.difference(high_geom)
        if inter_area >= 0.05:
            # 双方互减到 0，不要用负缓冲在主体上留 5 cm 重叠带
            try:
                new_h = ph.difference(pa)
            except Exception:
                new_h = ph
            try:
                new_a = new_a.difference(ph)
            except Exception:
                pass
        if new_a is None or new_a.is_empty:
            return
        try:
            new_a = new_a.simplify(0.08, preserve_topology=True)
            new_h = new_h.simplify(0.08, preserve_topology=True)
        except Exception:
            pass
        # 若剪完后不再贴着主体，用很小的缓冲贴回去
        try:
            if float(new_a.distance(new_h)) > 0.15:
                touch = new_a.union(new_a.buffer(0.15).intersection(new_h.buffer(0.03)))
                if touch is not None and not touch.is_empty:
                    new_a = touch.difference(new_h.buffer(-0.01))
                    try:
                        new_a = new_a.simplify(0.08, preserve_topology=True)
                    except Exception:
                        pass
        except Exception:
            pass
        if _apply_polygon_to_building(annex, new_a, pts):
            try:
                annex.footprint_xz = _regularize_polygon(
                    annex.footprint_xz, tol=0.25)
                # 附属棚多为轴对齐，可做一次无立面的轻量正交清理
                annex.footprint_xz = _clean_ortho_footprint(annex.footprint_xz)
            except Exception:
                pass
        if (new_h is not None and (not new_h.is_empty)
                and abs(float(new_h.area) - float(ph.area)) >= 0.4):
            if _apply_polygon_to_building(host, new_h, pts):
                try:
                    # 主体可能是旋转矩形：用立面支撑在主方向上收口，禁止世界轴 clean 把边拉斜
                    host.footprint_xz = _rectify_unsupported_jogs(
                        host.footprint_xz, _mass_points(host, pts),
                        ground_y=host.ground_y, eaves_y=host.eaves_y, log=log)
                    host.footprint_xz = _loop_ring(host.footprint_xz)
                except Exception:
                    pass
        # 收口 / 正交清理 / 负缓冲贴边可能把重叠撑回，再互减一次且不再整流。
        left = _clear_footprint_overlap(annex, host, pts)
        _log(log, f"LOD2：附属体与主体足迹去重叠 "
             f"（原重叠 {inter_area:.1f}m²，剩余 {left:.2f}m²）")
    except Exception as exc:
        _log(log, f"LOD2：附属足迹裁剪跳过（{exc}）")


def _pitch_from_roof_profile(roof: np.ndarray, poly: np.ndarray):
    """沿足迹主轴看屋面高度剖面，拟合浅双坡或单坡。"""
    if roof is None or len(roof) < 20:
        return None
    poly = _loop_ring(np.asarray(poly, np.float64))
    # 候选轴向：最长边、及其法向、屋面点 PCA
    axes = []
    best_t, best_ln = np.array([1.0, 0.0]), -1.0
    for i in range(len(poly)):
        t = poly[(i + 1) % len(poly)] - poly[i]
        ln = float(np.linalg.norm(t))
        if ln > best_ln:
            best_t, best_ln = t, ln
    if best_ln > 0.5:
        t = best_t / best_ln
        axes.append(t)
        axes.append(np.array([-t[1], t[0]], np.float64))
    try:
        xz = roof[:, [0, 2]]
        c = xz.mean(axis=0)
        _, _, vh = np.linalg.svd(xz - c, full_matrices=False)
        axes.append(vh[0])
        axes.append(vh[1])
    except Exception:
        pass
    # 去重
    uniq = []
    for ax in axes:
        ax = np.asarray(ax, np.float64)
        ln = float(np.linalg.norm(ax))
        if ln < 1e-9:
            continue
        ax = ax / ln
        if any(abs(float(np.dot(ax, u))) > 0.95 for u in uniq):
            continue
        uniq.append(ax)
    best = None  # (score, kind, planes, along, eaves, ridge)
    xz = roof[:, [0, 2]]
    yy = roof[:, 1]
    for along in uniq:
        # 跨度方向（垂直于候选脊线）
        across = np.array([-along[1], along[0]], np.float64)
        u = xz @ across
        umin, umax = float(u.min()), float(u.max())
        if umax - umin < 1.2:
            continue
        nbin = 7
        med = []
        for k in range(nbin):
            lo = umin + (k / nbin) * (umax - umin)
            hi = umin + ((k + 1) / nbin) * (umax - umin)
            sel = (u >= lo) & (u <= hi + 1e-9)
            if int(sel.sum()) < 3:
                med.append(np.nan)
            else:
                med.append(float(np.median(yy[sel])))
        med = np.asarray(med, np.float64)
        if int(np.isfinite(med).sum()) < 5:
            continue
        # 插一下空洞
        idx = np.flatnonzero(np.isfinite(med))
        if len(idx) < 5:
            continue
        med = np.interp(np.arange(nbin), idx, med[idx])
        ends = 0.5 * (med[0] + med[1])
        ends2 = 0.5 * (med[-1] + med[-2])
        mid = float(np.max(med[2:5]))
        eave = float(min(ends, ends2, med[0], med[-1]))
        ridge = float(max(mid, med.max()))
        drop = ridge - eave
        # 双坡：中间明显高于两端
        gable_clear = (mid >= ends + 0.08) and (mid >= ends2 + 0.08) and drop >= 0.10
        # 单坡：近似单调
        slope = float(med[-1] - med[0])
        mono_clear = (abs(slope) >= 0.12) and (not gable_clear) and (
            (slope > 0 and med[-1] >= med.max() - 0.06) or
            (slope < 0 and med[0] >= med.max() - 0.06))
        if gable_clear:
            planes = _double_pitch_planes(poly, along, eave, ridge)
            if len(planes) >= 2:
                score = drop + 0.15
                if best is None or score > best[0]:
                    best = (score, "gable", planes, along, eave, ridge)
        elif mono_clear:
            # 单坡：沿 across 方向按实测高差构造平面
            s = slope / max(umax - umin, 1e-3)  # dy/du
            n = np.array([-s * across[0], 1.0, -s * across[1]], np.float64)
            n = n / (np.linalg.norm(n) + 1e-12)
            if n[1] < 0:
                n = -n
            c = np.array([float(np.mean(xz[:, 0])), float(np.median(yy)),
                          float(np.mean(xz[:, 1]))], np.float64)
            planes = [(n, -float(np.dot(n, c)))]
            if _plane_ring_drop(planes, poly) >= 0.10:
                score = abs(slope)
                if best is None or score > best[0]:
                    best = (score, "shed", planes, along, eave, ridge)
    if best is None:
        return None
    return best[2], best[4], best[5], best[1]


def _fit_shed_roof_planes(pts: np.ndarray, poly: np.ndarray, existing=None,
                          eaves_y: float | None = None):
    """为棚屋保留/重拟合单坡或双坡，不把浅坡压成水平盒盖。"""
    sel = np.asarray(pts, np.float64)
    poly = _loop_ring(np.asarray(poly, np.float64))
    if len(sel) >= 8:
        sel = sel[_point_in_poly(sel[:, [0, 2]], poly)]
    ev = float(eaves_y) if eaves_y is not None else (
        float(np.percentile(sel[:, 1], 70)) if len(sel) else 0.0)
    roof = _roof_layer_points(sel, ev, poly)
    # A preliminary single plane can cover a densely sampled part of one
    # slope. Keep it as a fallback while checking the full roof for a ridge.
    existing_single = False
    if existing and _roof_points_pitched(roof if len(roof) else sel, poly, existing):
        if _is_opposite_pitch_pair(existing, 2.0):
            return list(existing)
        existing_single = (len(existing) == 1
                           and _plane_tilt_deg(existing[0][0]) >= 3.0
                           and _plane_ring_drop(existing, poly) >= 0.10)
    planes: list = []
    if len(roof) >= 18:
        remaining = np.ones(len(roof), bool)
        for _ in range(2):
            sub = roof[remaining]
            if len(sub) < 14:
                break
            fit = _ransac_plane(sub, thresh=0.10, iters=400,
                                min_inliers=max(12, len(sub) // 8),
                                min_abs_ny=_ROOF_MIN_ABS_NY)
            if fit is None:
                break
            n, d, inl = fit
            idx = np.flatnonzero(remaining)
            remaining[idx[inl]] = False
            planes.append((np.asarray(n, np.float64), float(d)))
            if int(remaining.sum()) < 14:
                break
        if _is_opposite_pitch_pair(planes, 2.0):
            return planes
    prof = _pitch_from_roof_profile(roof if len(roof) >= 20 else sel, poly)
    if prof is not None and prof[3] == "gable":
        return prof[0]
    if existing_single:
        return list(existing)
    if (len(planes) == 1 and _plane_tilt_deg(planes[0][0]) >= 3.0
            and _plane_ring_drop(planes, poly) >= 0.10):
        return planes
    if prof is not None:
        return prof[0]
    if planes:
        return planes
    if existing:
        return list(existing)
    y = float(np.median(roof[:, 1])) if len(roof) else (
        float(np.median(sel[:, 1])) if len(sel) else 0.0)
    return [(np.array([0.0, 1.0, 0.0], np.float64), -y)]


def _prepare_shed(b, pts: np.ndarray, host=None, log=None) -> None:
    sel = _mass_points(b, pts)
    planes = _fit_shed_roof_planes(sel, b.footprint_xz, b.roof_planes,
                                   eaves_y=float(b.eaves_y))
    b.roof_planes = planes
    b.roof_style = _roof_style(planes, loose=True)
    rim: list[float] = []
    for n, d in planes:
        for x, z in _loop_ring(np.asarray(b.footprint_xz, np.float64)):
            yy = _plane_y_at(n, d, float(x), float(z))
            if np.isfinite(yy):
                rim.append(float(yy))
    if rim:
        eaves = float(np.percentile(rim, 8))
        ridge = float(max(rim))
        b.eaves_y = min(float(b.eaves_y), eaves) if np.isfinite(b.eaves_y) else eaves
        # 檐口不得抬到脊高
        if ridge > eaves + 0.08:
            b.eaves_y = min(b.eaves_y, eaves + 0.02)
        b.roof_y_max = max(float(getattr(b, "roof_y_max", 0.0) or 0.0),
                           ridge + 0.20)
    b.has_parapet = False
    b.parapet_height_m = 0.0
    b.parapet_thickness_m = 0.0
    b.parapet_source = ""
    b.has_eaves = True
    b.eaves_overhang_m = 0.08
    _mark_shed_edges(b, pts, host=host)
    _log(log, f"LOD2：低体量标为棚屋 style={b.roof_style} "
         f"open={b.open_edge_indices} skip_wall={b.skip_wall_edges}")


def _is_true_masonry_annex(b, pts: np.ndarray, pitched: bool) -> bool:
    """一层砖混附楼：平顶 + 四壁密实（压顶带为加分项）。"""
    if pitched:
        return False
    poly = _loop_ring(np.asarray(b.footprint_xz, np.float64))
    n = len(poly)
    if n < 4:
        return False
    sel = _mass_points(b, pts)
    solid = 0
    long_edges = 0
    for i in range(n):
        a, c = poly[i], poly[(i + 1) % n]
        ln = float(np.linalg.norm(c - a))
        if ln < 1.2:
            continue
        long_edges += 1
        occ = _edge_midheight_occupancy(sel, a, c, b.ground_y, b.eaves_y)
        if occ >= 0.28:
            solid += 1
    if long_edges < 3:
        return False
    if long_edges >= 4:
        return solid >= 4
    return solid >= 3
    # 平顶且四壁密实即可视为砖混；有压顶更明确
    return True


def _join_supported_shed(annex, host, pts, log=None):
    """仅在窄缝上方实测到连续低屋面时，将矩形棚边延伸到主墙。"""
    ring = _loop_ring(np.asarray(annex.footprint_xz, np.float64))
    if not _HAS_SHAPELY or len(ring) != 4 or not _is_ortho_polygon(ring) or annex.holes_xz:
        return
    main = _shapely_poly(host)
    if not (.1 < main.distance(_shapely_poly(annex)) <= 1.05):
        return
    walls = _loop_ring(np.asarray(host.footprint_xz, np.float64))
    for i, a in enumerate(ring):
        edge = ring[(i + 1) % 4] - a
        length = np.linalg.norm(edge)
        if length < 2.5:
            continue
        along = edge / length
        outward = a - ring[i - 1]
        outward /= np.linalg.norm(outward)
        for b, c in zip(walls, np.roll(walls, -1, axis=0)):
            gap = (b - a) @ outward
            if not (.1 < gap <= 1.05) or abs((c - b) @ outward) > 1e-5:
                continue
            lo, hi = sorted(((b - a) @ along, (c - a) @ along))
            if min(length, hi) - max(0, lo) < .65 * length:
                continue
            q = ring.copy()
            q[[i, (i + 1) % 4]] += gap * outward
            shape = _ShapelyPolygon(q)
            if not shape.is_valid or shape.intersection(main).area > 1e-5:
                continue
            # 避开墙面和原棚边，分条验证整段缝隙，避免跨过露天通道。
            roof = pts[abs(pts[:, 1] - annex.eaves_y) < .7][:, [0, 2]] - a
            counts, _, _ = np.histogram2d(
                roof @ outward, roof @ along, bins=(3, int(np.ceil(length / .5))),
                range=((gap * .15, gap * .85), (0, length)))
            if np.all(np.mean(counts >= 3, axis=1) >= .8):
                if _apply_polygon_to_building(annex, shape, pts):
                    _log(log, f"LOD2：连续棚顶接至主墙，延伸 {gap:.2f}m")
                return


def _classify_and_clip_sheds(buildings: list, pts: np.ndarray, log=None) -> list:
    """贴墙且明显更低的体量：坡屋面/无压顶/敞口/可透地 → kind=shed；真砖混一层保留 building。"""
    if not buildings:
        return buildings
    pts = np.asarray(pts, np.float64)
    items = [b for b in buildings if str(getattr(b, "kind", "building")) != "canopy"]
    if len(items) < 2:
        return buildings
    for annex in items:
        if str(getattr(annex, "kind", "building")) in ("canopy", "shed"):
            continue
        host = None
        best_share = 0.0
        near_host = None
        near_share = 0.0
        ah = float(annex.eaves_y) - float(annex.ground_y)
        for h in items:
            if h is annex:
                continue
            hh = float(h.eaves_y) - float(h.ground_y)
            if hh < max(4.0, ah + 1.2):
                continue
            if float(h.eaves_y) < float(annex.eaves_y) + 1.2:
                continue
            # 足迹走墙线后，相邻体量之间会留出各自的墙厚/窄缝（0.3–0.6 m），
            # 仍然算贴墙：不能因为这条缝把附楼当成孤立体量。
            share = _poly_share_length(annex.footprint_xz, h.footprint_xz, gap=0.80)
            # 也可能足迹已重叠而共用边偏短
            overlap = 0.0
            if _HAS_SHAPELY:
                try:
                    overlap = float(_shapely_poly(annex).intersection(_shapely_poly(h)).area)
                except Exception:
                    overlap = 0.0
            if share < 1.5 and overlap < 1.0:
                # A narrow gap after independent wall fitting can move a
                # pitched annex outside the ordinary shared-edge tolerance.
                close_share = _poly_share_length(
                    annex.footprint_xz, h.footprint_xz, gap=1.05)
                if close_share >= 1.5 and close_share > near_share:
                    near_host, near_share = h, close_share
                continue
            if share > best_share or host is None:
                host, best_share = h, share
        if host is None and near_host is None:
            continue
        sel = _mass_points(annex, pts)
        roof = _roof_layer_points(sel, float(annex.eaves_y), annex.footprint_xz)
        pitched = _roof_points_pitched(roof, annex.footprint_xz, annex.roof_planes)
        if host is None:
            if not pitched:
                continue
            if near_share < 2.5:
                # With only a short adjacent run, a measured ridge provides
                # the additional evidence for treating this as a pitched annex.
                fitted = _fit_shed_roof_planes(sel, annex.footprint_xz,
                                              annex.roof_planes, annex.eaves_y)
                if not _is_opposite_pitch_pair(fitted, 2.0):
                    continue
                annex.roof_planes = fitted
            host = near_host
            _log(log, f"LOD2：坡屋面低体量跨窄缝匹配主楼（近邻边 {near_share:.2f} m）")
        has_coping = _has_coping_cluster(sel if len(sel) else pts, annex)
        masonry = _is_true_masonry_annex(annex, pts, pitched)
        # 先看敞口/出挑信号（共墙边不算敞口）
        _mark_shed_edges(annex, pts, host=host)
        open_end = bool(annex.open_edge_indices)
        # 真砖混：平顶、四壁密实、无敞口。有压顶更明确，但不能用压顶压过敞口/浅坡。
        if (not pitched) and masonry and (not open_end):
            annex.kind = "building"
            annex.open_edge_indices = []
            annex.skip_wall_edges = []
            continue
        if pitched or open_end or (not masonry and not has_coping):
            annex.kind = "shed"
            _clip_annex_to_host(annex, host, pts, log=log)
            if pitched:
                _join_supported_shed(annex, host, pts, log=log)
            _prepare_shed(annex, pts, host=host, log=log)
    return buildings


def _segment_on_marked_edges(a, b, poly: np.ndarray, indices, tol: float = 0.30) -> bool:
    if not indices:
        return False
    ring = _loop_ring(np.asarray(poly, np.float64))
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    for i in indices:
        p, q = ring[i], ring[(i + 1) % len(ring)]
        pq = q - p
        ln = float(np.linalg.norm(pq))
        if ln < 1e-9:
            continue
        u = pq / ln

        def _dist(x):
            t = float(np.clip(np.dot(x - p, u), 0.0, ln))
            return float(np.linalg.norm(x - (p + t * u)))

        if _dist(a) <= tol and _dist(b) <= tol:
            return True
    return False


def _emit_post(add_quad, xz, y0: float, y1: float, size: float = 0.18) -> None:
    cx, cz = float(xz[0]), float(xz[1])
    s = size * 0.5
    corners = [
        (cx - s, cz - s), (cx + s, cz - s),
        (cx + s, cz + s), (cx - s, cz + s),
    ]
    ey = np.array([0.0, 1.0, 0.0], np.float64)
    for i in range(4):
        x0, z0 = corners[i]
        x1, z1 = corners[(i + 1) % 4]
        outward = np.array([x0 - cx, 0.0, z0 - cz], np.float64)
        add_quad([x0, y0, z0], [x1, y0, z1],
                 [x1, y1, z1], [x0, y1, z0],
                 "wall", outward=outward)
    # 柱顶
    add_quad([corners[0][0], y1, corners[0][1]],
             [corners[1][0], y1, corners[1][1]],
             [corners[2][0], y1, corners[2][1]],
             [corners[3][0], y1, corners[3][1]],
             "wall", outward=ey)


def _fallback_ridge_hits(planes, poly: np.ndarray):
    """浅双坡两平面交线若数值上没打中边，用梯度方向在轮廓上取两点当脊。"""
    if not planes or len(planes) < 2:
        return []
    g0 = _horiz_grad(planes[0][0])
    g1 = _horiz_grad(planes[1][0])
    across = g0 - g1
    ln = float(np.linalg.norm(across))
    if ln < 1e-8:
        across = g0
        ln = float(np.linalg.norm(across))
    if ln < 1e-8:
        return []
    across = across / ln
    ring = _loop_ring(np.asarray(poly, np.float64))
    u = ring @ across
    mid = 0.5 * (float(u.min()) + float(u.max()))
    hits = []
    for i in range(len(ring)):
        p, q = ring[i], ring[(i + 1) % len(ring)]
        u0, u1 = float(np.dot(p, across)), float(np.dot(q, across))
        if abs(u1 - u0) < 1e-9:
            continue
        if (u0 - mid) * (u1 - mid) > 0:
            continue
        t = (mid - u0) / (u1 - u0)
        if t < -1e-6 or t > 1 + 1e-6:
            continue
        t = min(1.0, max(0.0, t))
        x, z = p + t * (q - p)
        hits.append((float(x), float(z), i, float(t)))
    return hits


def _emit_shed_mass(b, add_v, add_tri, add_quad, add_wall_quad) -> None:
    """棚屋：浅单坡/双坡屋面、无女儿墙、轻薄檐口；敞口不封墙，只加柱。"""
    poly = _loop_ring(np.asarray(b.footprint_xz, np.float64))
    if len(poly) < 3:
        return
    if _poly_signed_area(poly) < 0:
        poly = poly[::-1].copy()
    planes = list(b.roof_planes or [])
    eaves = float(b.eaves_y)
    rmax = float(getattr(b, "roof_y_max", eaves + 2.0) or (eaves + 2.0))
    style = str(getattr(b, "roof_style", "") or _roof_style(planes, loose=True))
    open_i = list(getattr(b, "open_edge_indices", None) or [])
    skip_i = list(getattr(b, "skip_wall_edges", None) or [])
    typ = "shed_roof"
    oh = float(getattr(b, "eaves_overhang_m", 0.08) or 0.08)
    oh = min(max(oh, 0.05), 0.12)
    fascia_h = 0.08

    def roof_y(x, z) -> float:
        if style == "gable" and len(planes) >= 2:
            return float(_gable_roof_y(planes, float(x), float(z), eaves, rmax))
        return float(_roof_y(planes, float(x), float(z), eaves, rmax))

    # 屋面：双坡插入脊线，避免跨坡三角
    roof_rings = []
    used_gable = False
    if style == "gable" and len(planes) >= 2:
        hits = _ridge_hits_in_poly(planes, poly)
        if len(hits) < 2:
            hits = _fallback_ridge_hits(planes, poly)
        if len(hits) >= 2:
            ring, ids = _insert_ridge_hits(poly, hits)
            if len(ids) >= 2 and len(ring) >= 4:
                i0, i1 = int(ids[0]), int(ids[1])
                roof_rings = [_ring_walk(ring, i0, i1), _ring_walk(ring, i1, i0)]
                used_gable = True
                wall_ring = ring
            else:
                wall_ring = poly
        else:
            wall_ring = poly
    else:
        wall_ring = poly
    if not roof_rings:
        roof_rings = [poly]

    # 轻薄出挑
    try:
        eave_outer = _offset_ring(poly, oh)
    except Exception:
        eave_outer = poly.copy()

    # 墙：跳过共墙与敞口边
    n = len(wall_ring)
    bot, top = [], []
    for i in range(n):
        x, z = float(wall_ring[i, 0]), float(wall_ring[i, 1])
        bot.append(add_v([x, float(b.ground_y), z]))
        top.append(add_v([x, roof_y(x, z) - fascia_h, z]))
    for i in range(n):
        j = (i + 1) % n
        a, c = wall_ring[i], wall_ring[j]
        if _segment_on_marked_edges(a, c, poly, skip_i, tol=0.32):
            continue
        add_wall_quad(bot[i], top[i], bot[j], top[j], "wall")

    # 敞口柱：落在原足迹敞口边的端点，避免重复
    posted = []
    op = _loop_ring(poly)
    for i in open_i:
        a, c = op[i], op[(i + 1) % len(op)]
        for p in (a, c):
            key = (round(float(p[0]), 3), round(float(p[1]), 3))
            if key in posted:
                continue
            posted.append(key)
            _emit_post(add_quad, p, float(b.ground_y),
                       roof_y(float(p[0]), float(p[1])), size=0.18)
        # 长敞口加中柱
        mid = 0.5 * (a + c)
        if float(np.linalg.norm(c - a)) >= 3.6:
            key = (round(float(mid[0]), 3), round(float(mid[1]), 3))
            if key not in posted:
                posted.append(key)
                _emit_post(add_quad, mid, float(b.ground_y),
                           roof_y(float(mid[0]), float(mid[1])), size=0.16)

    # 屋面板（出挑外环；双坡仍按半片，半片顶点外推一点点）
    def _emit_half(half: np.ndarray, use_eave: bool) -> None:
        if len(half) < 3:
            return
        h = _loop_ring(half)
        if _poly_signed_area(h) < 0:
            h = h[::-1].copy()
        if use_eave and len(h) >= 3:
            try:
                # 只对外环做整体出挑；半片用原环，以免脊线被偏移毁掉
                pass
            except Exception:
                pass
        ids_v = []
        for x, z in h:
            ids_v.append(add_v([float(x), roof_y(x, z), float(z)]))
        tris = triangulate_footprint(h)
        for a, b_, c in tris:
            add_tri(ids_v[a], ids_v[c], ids_v[b_], typ)

    if used_gable:
        for half in roof_rings:
            _emit_half(half, False)
        # 出挑用外环再盖一圈薄檐会和半片重叠，改为只做法圈
    else:
        # 单坡/回退：出挑外环三角化
        h = _loop_ring(eave_outer)
        if _poly_signed_area(h) < 0:
            h = h[::-1].copy()
        _emit_half(h, False)

    # 轻薄檐口立板（沿出挑外沿，共墙边省略）
    eave = _loop_ring(eave_outer)
    base = _loop_ring(poly)
    m = min(len(eave), len(base))
    for i in range(m):
        j = (i + 1) % m
        if _segment_on_marked_edges(base[i], base[j], poly, skip_i, tol=0.32):
            # 共墙边不做出挑立板，避免伸进主楼
            if _segment_on_marked_edges(base[i], base[j], poly,
                                        list(set(skip_i) - set(open_i)), tol=0.32):
                continue
        x0, z0 = float(eave[i, 0]), float(eave[i, 1])
        x1, z1 = float(eave[j, 0]), float(eave[j, 1])
        y0, y1 = roof_y(x0, z0), roof_y(x1, z1)
        out_dir = np.array([eave[i, 0] - base[i, 0], 0.0,
                            eave[i, 1] - base[i, 1]], np.float64)
        add_quad([x0, y0 - fascia_h, z0], [x1, y1 - fascia_h, z1],
                 [x1, y1, z1], [x0, y0, z0],
                 "fascia", outward=out_dir)
        # 底板朝下（轻薄）
        u0, w0 = float(base[i, 0]), float(base[i, 1])
        u1, w1 = float(base[j, 0]), float(base[j, 1])
        yu0, yu1 = roof_y(u0, w0), roof_y(u1, w1)
        add_quad([u0, yu0 - fascia_h, w0], [x0, y0 - fascia_h, z0],
                 [x1, y1 - fascia_h, z1], [u1, yu1 - fascia_h, w1],
                 "soffit", outward=np.array([0.0, -1.0, 0.0], np.float64))


def _apply_manual_cuts(parts, cuts, pts=None, log=None):
    """按人工标定的轴对齐线切开足迹（如主楼与同高邻体的交界）。"""
    from shapely.geometry import Polygon as _ShpPoly, box as _box
    out = []
    for poly, holes in parts:
        poly = _loop_ring(np.asarray(poly, np.float64))
        geoms = [_ShpPoly(poly) if _ShpPoly(poly).is_valid else _ShpPoly(poly).buffer(0)]
        x0, x1 = float(poly[:, 0].min()) - 500, float(poly[:, 0].max()) + 500
        z0, z1 = float(poly[:, 1].min()) - 500, float(poly[:, 1].max()) + 500
        for axis, c in cuts:
            nxt = []
            c = float(c)
            for g in geoms:
                if g.is_empty:
                    continue
                cut = (_box(x0, z0, c, z1) if int(axis) == 0
                       else _box(x0, z0, x1, c))
                a = g.intersection(cut)
                b = g.difference(cut)
                for q in (a, b):
                    if not q.is_empty and q.geom_type == "Polygon" \
                            and _poly_area(np.asarray(q.exterior.coords)[:-1]) >= 6.0:
                        nxt.append(q)
            if nxt:
                geoms = nxt
        if len(geoms) <= 1:
            out.append((poly, holes))
            continue
        for g in geoms:
            q = np.asarray(g.exterior.coords, np.float64)[:-1]
            _log(log, f"LOD2：按人工切分线切出 area={_poly_area(q):.1f} m²")
            # 照片上南侧有台阶凸起：切分后立刻按台阶外形收口，
            # 免得后面 _rectify_unsupported_jogs 又把它收成矩形
            if pts is not None and len(pts) > 1000:
                try:
                    _ins = _point_in_poly(pts[:, [0, 2]], q)
                    _sub = pts[_ins]
                    if len(_sub) > 500:
                        _gy = float(np.percentile(_sub[:, 1], 5))
                        _ey = float(np.percentile(_sub[:, 1], 90))
                        _q2 = _manual_step_footprint(q, _sub, _gy, _ey, log)
                        if _q2 is not None:
                            q = _q2
                except Exception:
                    pass
            out.append((q, []))
    return out


def _split_parts_by_inner_wall(parts, pts, cell: float, min_area: float,
                               log=None):
    """沿内部全高薄墙把一个体量切成两块，各自独立拟合。

    只认轴对齐的薄墙线（窄/宽带比 ≥0.45、高度分位 ≥0.85），切口离体量
    边界至少 2.5 m、两侧面积都 ≥ min_area、短边 ≥ 3 m。候选按墙点数量取
    前 4 条，选「两侧墙线矩形支撑均值的最小值」最高的一条——两侧都得像
    一栋楼才切。找不到就原样返回。
    """
    out = []
    for poly, holes in parts:
        poly = _loop_ring(np.asarray(poly, np.float64))
        if len(poly) < 4:
            out.append((poly, holes))
            continue
        x0, x1 = float(poly[:, 0].min()), float(poly[:, 0].max())
        z0, z1 = float(poly[:, 1].min()), float(poly[:, 1].max())
        if (x1 - x0) < 6.0 or (z1 - z0) < 6.0:
            out.append((poly, holes))
            continue
        ins = _point_in_poly(pts[:, [0, 2]], poly)
        sub = pts[ins]
        if len(sub) < 500:
            out.append((poly, holes))
            continue
        sub = sub[::max(1, len(sub) // 200000)]
        y = sub[:, 1]
        gy = float(np.percentile(y, 5))
        ey = float(np.percentile(y, 90))
        if ey - gy < 3.0:
            out.append((poly, holes))
            continue
        mid_m = (y >= gy + 1.0) & (y <= ey - 0.3)
        if int(mid_m.sum()) < 200:
            out.append((poly, holes))
            continue
        mx, mz = sub[mid_m, 0], sub[mid_m, 2]
        n_mid = len(mx)
        cands: list[tuple] = []
        for axis, vals, lo, hi in ((0, mx, x0, x1), (2, mz, z0, z1)):
            for c in np.arange(lo + 2.5, hi - 2.5, 0.5):
                near = np.abs(vals - c) <= 0.5
                n = int(near.sum())
                if n < max(120, 0.004 * n_mid):
                    continue
                wide = int((np.abs(vals - c) <= 2.0).sum())
                if n / max(wide, 1) < 0.45:
                    continue
                seg = sub[mid_m][near]
                hf = (float(np.percentile(seg[:, 1], 95)) - gy) / max(ey - gy, 1e-6)
                if hf < 0.85:
                    continue
                cands.append((n, axis, float(c)))
        if not cands:
            out.append((poly, holes))
            continue
        cands.sort(reverse=True)
        best = None
        for _n, axis, c in cands[:4]:
            try:
                from shapely.geometry import Polygon as _ShpPoly, box
                shp = _ShpPoly(poly)
                if not shp.is_valid:
                    shp = shp.buffer(0)
                if shp.is_empty or shp.geom_type != "Polygon":
                    continue
                cut = (box(c - 1e4, z0 - 1e4, c, z1 + 1e4) if axis == 0
                       else box(x0 - 1e4, z0 - 1e4, x1 + 1e4, c))
                left = shp.intersection(cut)
                right = shp.difference(cut)
                if left.is_empty or right.is_empty:
                    continue
                if left.geom_type != "Polygon" or right.geom_type != "Polygon":
                    continue
                lp = np.asarray(left.exterior.coords, np.float64)[:-1]
                rp = np.asarray(right.exterior.coords, np.float64)[:-1]
            except Exception:
                continue
            if min(_poly_area(lp), _poly_area(rp)) < max(min_area, 8.0):
                continue
            if min(_poly_min_width(lp), _poly_min_width(rp)) < 3.0:
                continue
            scores = []
            for q in (lp, rp):
                qa = _aabb_ring(q)
                occ = [_edge_midheight_occupancy(pts, qa[i], qa[(i + 1) % 4],
                                                 gy, ey, band=0.80)
                       for i in range(4)]
                scores.append(float(np.mean(occ)))
            sc = min(scores)
            if best is None or sc > best[0]:
                best = (sc, lp, rp, c, axis, scores)
        if best is None or best[0] < 0.45:
            out.append((poly, holes))
            continue
        _sc, lp, rp, c, axis, scores = best
        _log(log, f"LOD2：按内部墙线切分 (axis={'x' if axis == 0 else 'z'} "
             f"={c:.2f}) 面积 {_poly_area(lp):.1f} + {_poly_area(rp):.1f} m²，"
             f"两侧支撑 {scores[0]:.2f}/{scores[1]:.2f}")
        out.append((lp, []))
        out.append((rp, []))
    return out


def _hole_mostly_inside(hole: np.ndarray, ring: np.ndarray,
                        keep_frac: float = 0.5) -> bool:
    """孔是否大半落在足迹内（Shapely 不在时逐点判）。"""
    hole = np.asarray(hole, np.float64)
    ring = _loop_ring(np.asarray(ring, np.float64))
    if _HAS_SHAPELY:
        try:
            hp = _ShapelyPolygon(hole)
            fp = _ShapelyPolygon(ring)
            if not hp.is_valid:
                hp = hp.buffer(0)
            if not fp.is_valid:
                fp = fp.buffer(0)
            if hp.is_empty or fp.is_empty:
                return False
            ha = float(hp.area)
            if ha <= 1e-9:
                return False
            return float(hp.intersection(fp).area) >= float(keep_frac) * ha
        except Exception:
            pass
    try:
        return bool(float(np.mean(_point_in_poly(hole, ring))) >= float(keep_frac))
    except Exception:
        return False


def _prune_holes_outside_footprint(buildings: list, log=None) -> None:
    """足迹定稿（收边/拆分/合并都结束）后筛内孔：孔必须落在最终足迹内部。

    内孔是连通域阶段按「有地面支撑」挑出来的，那时足迹还是较大的连通域外形；
    之后按墙线收边、低体量拆分，原来的孔可能整个落到屋面之外，变成残留元数据
    （报告 holes 多算一个），还会让带孔的屋面板三角化整块失败。
    只在最终足迹里保留孔：孔面积过半落在足迹外的丢掉，真天井（在足迹内）照旧保留。
    """
    for b in buildings:
        holes = list(getattr(b, "holes_xz", None) or [])
        if not holes:
            continue
        ring = _loop_ring(np.asarray(b.footprint_xz, np.float64))
        kept: list[np.ndarray] = []
        dropped: list[float] = []
        for h in holes:
            hr = _loop_ring(np.asarray(h, np.float64))
            if len(hr) < 3:
                continue
            if _hole_mostly_inside(hr, ring):
                kept.append(hr)
            else:
                dropped.append(float(_poly_area(hr)))
        if dropped:
            _log(log, f"LOD2：丢弃足迹外的残留内孔 {len(dropped)} 个"
                      f"（{sum(dropped):.1f}m²，足迹已按墙线收小）")
        b.holes_xz = kept


def _restore_recessed_end_wall(poly, points, ground_y, eaves_y, log=None):
    """窄檐残留在楼端时，用上层竖墙和两条檐线验证缺失的角。"""
    ring = np.asarray(poly, dtype=np.float64)
    height = eaves_y - ground_y
    if len(ring) < 6 or height <= 4.5 or not _is_ortho_polygon(ring):
        return ring

    def covered(coords, length):
        counts, _ = np.histogram(coords, bins=max(4, int(np.ceil(length / .5))),
                                 range=(0, length))
        return np.mean(counts >= 3)

    # 两个遍历方向均检查。A-B-C 为窄凸出，D-E 为疑似误退的墙。
    for order in (ring, ring[::-1]):
        for i in range(len(order)):
            a, b, c, d, e, f = np.roll(order, -i, axis=0)[:6]
            depth = np.linalg.norm(c - d)
            length = np.linalg.norm(e - d)
            lip = np.linalg.norm(c - b)
            if not (1.5 <= depth <= 5 and 3 <= length <= 18 and 0 < lip <= 1):
                continue
            u, v = (c - d) / depth, (e - d) / length
            if (abs(u @ v) > 1e-6 or (c - b) @ v < lip - 1e-6
                    or (b - a) @ u < depth - .1 or (f - e) @ u >= 0):
                continue
            # 局部坐标原点为 D，沿 u 向楼外搜索，v 沿墙。
            x = points[:, 0] - d[0]
            z = points[:, 2] - d[1]
            s = x * u[0] + z * u[1]
            t = x * v[0] + z * v[1]
            local = (s > -.25) & (s < depth + .8) & (t >= 0) & (t < length + .8)
            s, t, y = s[local], t[local], points[local, 1]
            # 低棚遮挡下层时，要求上层两个高度段都存在连续竖墙。
            h = (y - ground_y) / height
            upper = (h > .55) & (h < .90) & (t < length)
            if covered(t[upper & (abs(s) < .22)], length) > .2:
                continue
            hits = s[upper & (s > depth - 1) & (s <= depth + .1)]
            if len(hits) < 60:
                continue
            offset = float(np.median(hits))
            wall = upper & (abs(s - offset) < .18)
            if any(covered(t[wall & tier], length) < .7
                   for tier in (h < .73, h >= .73)):
                continue
            interior = (s > .25) & (s < offset - .25) & (t < length - .25)
            if np.count_nonzero(interior & (h < .15)) > 10 * length * offset:
                continue
            roof = abs(y - eaves_y) < .65
            if (covered(t[roof & (abs(s - offset) < .75)], length) < .7
                    or covered(s[roof & (abs(t - length) < .8)], offset) < .7):
                continue
            # 保持原顶点顺序，避免影响按边编号的立面数据。
            idx = np.arange(len(ring))
            if order is not ring:
                idx = idx[::-1]
            ib, ic, id_, ie = np.roll(idx, -i)[1:5]
            candidate = ring.copy()
            candidate[ib] = b + (offset - depth) * u
            candidate[ie] = e + offset * u
            candidate = np.delete(candidate, [ic, id_], axis=0)
            gain = _poly_area(candidate) - _poly_area(ring)
            if (0 < gain <= .2 * _poly_area(ring)
                    and not _poly_self_intersects(candidate)
                    and _is_ortho_polygon(candidate)):
                _log(log, f"LOD2：按上层外墙和檐线恢复楼角，外移 {offset:.2f}m，补回 {gain:.1f}m²")
                return candidate
    return ring


def _resolve_crossed_outline(ring, min_area, log=None):
    """Keep a sole dominant face only if the crossing produces subminimum scraps."""
    if not _HAS_SHAPELY or len(ring) < 4:
        return ring
    from shapely.geometry import Polygon, LineString
    from shapely.ops import polygonize, unary_union, orient

    original = Polygon(ring)
    if original.is_valid or not np.isfinite(ring).all():
        return ring
    noded = unary_union(LineString(original.exterior.coords))
    faces = sorted(polygonize(noded), key=lambda p: p.area, reverse=True)
    if len(faces) < 2 or faces[0].interiors or faces[0].area < min_area:
        return ring
    scraps = sum(p.area for p in faces[1:])
    if scraps >= min_area or scraps > .05 * faces[0].area:
        return ring
    main = orient(faces[0], sign=1 if original.exterior.is_ccw else -1)
    _log(log, f"LOD2：自交足迹保留主体 {main.area:.2f} m²，剔除小碎环 {scraps:.2f} m²")
    return np.array(main.exterior.coords[:-1], dtype=float)


def extract_buildings(points: np.ndarray, settings: Settings,
                      log=None) -> list[Building]:
    """从 view-space 点云提取并规则化建筑足迹 + 屋顶平面。"""
    pts = np.asarray(points, np.float64)
    if len(pts) < 500:
        return []
    if (getattr(settings, "night_mode", False)
            and not getattr(settings, "lod_manual_footprint", None)
            and not getattr(settings, "lod_manual_cuts", None)
            and not getattr(settings, "lod_split_inner_wall", False)):
        from .night_blocks import separate
        blocks = separate(pts, log, min_area=float(
            getattr(settings, "lod_min_building_area_m2", 15) or 15),
            min_height=float(getattr(settings, "lod_min_height_m", 1.5) or 1.5))
        if blocks:
            _apply_envelope_params(blocks, pts, settings)
            return blocks
        if log:
            log("夜景分栋：地面通道或屋面证据不足，继续常规提取")
    cell = _cell_size_m(pts[:, [0, 2]])
    max_h, min_h, cnt, ox, oz = _raster_heights(pts, cell)
    ground = _estimate_ground(min_h, cnt, cell)
    agl = max_h - ground
    min_h_m = float(getattr(settings, "lod_min_height_m", 1.5) or 1.5)
    min_area = float(getattr(settings, "lod_min_building_area_m2", 15.0) or 15.0)
    tol = float(getattr(settings, "lod_simplify_tol_m", 0.4) or 0.4)
    # 细栅格时简化容差不要远大于格子，否则台阶被“糊”成乱折线
    tol = float(max(cell, min(tol, max(0.25, cell * 1.35))))
    mask = (cnt > 0) & np.isfinite(agl) & (agl >= min_h_m)
    # 去掉过小噪声
    mask_u8 = (mask.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)
    # 再按约 0.85 m 开运算，去掉细篱笆/树干/碎条，不拆较宽的 L 翼。
    # 掩膜本身很稀疏时（合成点云）开运算会把整栋掏空，此时跳过。
    k_drop = max(3, int(round(0.85 / max(cell, 1e-3))) | 1)
    k_drop = min(k_drop, 11)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_drop, k_drop))
    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k2)
    area_before = int((mask_u8 > 0).sum())
    area_open = int((opened > 0).sum())
    if area_before > 0 and area_open >= int(0.45 * area_before):
        mask_u8 = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k2)
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask_u8 > 0).astype(np.uint8), connectivity=8)
    buildings: list[Building] = []
    for lab in range(1, nlab):
        area_cells = int(stats[lab, cv2.CC_STAT_AREA])
        area_m2 = area_cells * cell * cell
        if area_m2 < min_area:
            continue
        comp = (labels == lab) > 0
        # 白色平屋面常出现成片丢点；按孔内地面点密度判定：
        # 稀疏 -> 补成连续屋面；密集地面点 -> 真实院落/天井，保留为内孔。
        comp_fill, filled_m2 = _fill_unsupported_mask_holes(
            comp, max_h, cnt, ground, cell, log,
            min_ground_density=float(getattr(
                settings, "lod_roof_hole_min_ground_density", 150.0)))
        try:
            parts = _footprint_parts_from_component(
                comp_fill, ox, oz, cell, min_step=max(0.55, cell * 2.0))
        except Exception:
            parts = []
        if parts:
            _log(log, f"LOD2：连通域 {area_m2:.1f}m² -> {len(parts)} 个部件 "
                 f"(cell={cell:.2f} min_step={max(0.55, cell * 2.0):.2f})")
            for _p, _h in parts:
                _log(log, "LOD2：  " + _poly_trace_str("部件", _p)
                     + f" holes={len(_h)}")
        if not parts:
            # 回退：老轮廓 + 规则化（相邻环捏点等极少数情况），无内孔
            contours, _ = cv2.findContours(
                (comp_fill > 0).astype(np.uint8) * 255,
                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt_px = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
            poly = np.stack([ox + (cnt_px[:, 0] + 0.5) * cell,
                             oz + (cnt_px[:, 1] + 0.5) * cell], axis=1)
            poly = _regularize_polygon(poly, tol=tol)
            poly = _clean_ortho_footprint(
                poly, min_step=max(1.6, cell * 2.5), min_width=1.15)
            parts = [(np.asarray(poly, np.float64), [])]
        global _DRIVEWAY_OPEN
        _DRIVEWAY_OPEN = bool(getattr(settings, "lod_shed_driveway_open", False))
        _cuts = list(getattr(settings, "lod_manual_cuts", None) or [])
        _cuts_active = bool(_cuts)
        if _cuts:
            parts = _apply_manual_cuts(parts, _cuts, np.asarray(pts, np.float64), log)
        if bool(getattr(settings, "lod_split_inner_wall", False)):
            parts = _split_parts_by_inner_wall(
                parts, np.asarray(points, np.float64), cell, min_area, log)
        for poly, holes in parts:
            poly = _loop_ring(poly)
            if len(poly) < 3:
                continue
            holes = [_loop_ring(h) for h in holes if len(h) >= 3]
            # 1–2 m² 的“孔”多为栅格毛刺/内部落地点，不足以构成院落/天井
            min_hole_area = max(2.0, 16.0 * cell * cell)
            holes = [h for h in holes if _poly_area(h) >= min_hole_area]
            # Only replace a single merged component. Keep distinct neighbours,
            # manual edits and closed courtyards on the normal path.
            if (holes and _HAS_SHAPELY and len(parts) == 1 and not _cuts_active
                    and not getattr(settings, "lod_manual_footprint", None)
                    and not getattr(settings, "lod_split_inner_wall", False)
                    and not getattr(settings, "night_mode", False)
                    and np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] * cell**2 >= min_area) == 1):
                from .open_ground import split_open_component
                blocks = split_open_component(pts, poly, holes, min_area, min_h_m, log)
                if blocks:
                    _apply_envelope_params(blocks, pts, settings)
                    return blocks
            solid_area = _footprint_solid_area(poly, holes)
            if solid_area < min_area * 0.5:
                continue
            # 细长碎片：面积/宽度都按实体面积判断，避免带院落的楼被误杀
            if (_poly_min_width(poly) < 1.2
                    and solid_area < max(25.0, min_area * 1.5)):
                continue
            # points inside 外环且不在任何内孔
            inside = _point_in_poly(pts[:, [0, 2]], poly)
            for h in holes:
                inside &= ~_point_in_poly(pts[:, [0, 2]], h)
            if inside.sum() < 80:
                continue
            bpts = pts[inside]
            g_off = float(getattr(settings, "lod_ground_offset_m", 0.05) or 0.0)
            ground_y = float(np.percentile(bpts[:, 1], 5)) - g_off
            # 屋顶点：先取最高一段，避免立面/室内点把檐口压到楼腰
            y_all = bpts[:, 1]
            roof_thr = float(np.percentile(y_all, 85))
            roof_pts = bpts[y_all >= roof_thr]
            if len(roof_pts) < 30:
                roof_pts = bpts[y_all >= float(np.percentile(y_all, 70))]
            planes = _unify_almost_flat_planes(
                _fit_wing_roofs(poly, holes, roof_pts, bpts), roof_pts, poly)
            # 细长且屋面以陡斜面为主：多为树冠/绿篱，不是楼体
            if (solid_area < 40.0 and _poly_min_width(poly) < 3.2
                    and len(planes) >= 2):
                tilts = []
                for _n, _d in planes:
                    _ln = float(np.linalg.norm(_n))
                    if _ln > 1e-9:
                        _ny = min(1.0, max(0.0, abs(float(_n[1]) / _ln)))
                        tilts.append(float(np.degrees(np.arccos(_ny))))
                if tilts and float(np.median(tilts)) > 45.0:
                    _log(log, f"LOD2：跳过陡屋面细长块 area={solid_area:.1f} "
                         f"width={_poly_min_width(poly):.2f} "
                         f"tilt={float(np.median(tilts)):.0f}°")
                    continue
            # 檐口 = 拟合屋面在足迹轮廓（外环+内孔）上的高度
            rim_y: list[float] = []
            for nrm, dd in planes:
                for ring in [poly] + holes:
                    for x, z in ring:
                        yy = _plane_y_at(nrm, dd, float(x), float(z))
                        if np.isfinite(yy):
                            rim_y.append(float(yy))
            roof_p20 = float(np.percentile(roof_pts[:, 1], 20))
            eaves_y = _eaves_y_from_layers(rim_y, roof_pts, poly, planes)
            eaves_y = max(eaves_y, ground_y + min_h_m * 0.6)
            # 树木：足迹内部中段高度被点云填满（楼体中空）
            mid_fill = _midheight_interior_fill(bpts, poly, ground_y, eaves_y)
            # mid_fill 不作硬删除：填实体素点云/室内点会把真建筑误杀掉。
            if (mid_fill >= 0.75 and _poly_min_width(poly) < 1.6
                    and solid_area < 40.0):
                _log(log, f"LOD2：跳过疑似植被块 area={solid_area:.1f} "
                     f"width={_poly_min_width(poly):.2f} mid_fill={mid_fill:.2f}")
                continue
            # 屋顶高度上界：屋顶点高分位 + 有限余量，禁止陡平面外推尖刺
            roof_p99 = float(np.percentile(roof_pts[:, 1], 99))
            roof_ymax = max(eaves_y + 0.5, roof_p99 + 1.0)
            # 相对地面也不允许离谱（常见楼宇尺度）
            roof_ymax = min(roof_ymax, ground_y + max(25.0, (roof_p99 - ground_y) * 1.35 + 1.5))
            b = Building(
                footprint_xz=poly, ground_y=ground_y, eaves_y=eaves_y,
                holes_xz=holes, roof_planes=planes, roof_y_max=roof_ymax,
                point_idx=np.flatnonzero(inside))
            if (not _cuts_active and not getattr(settings, "night_mode", False)
                    and not getattr(settings, "lod_manual_footprint", None)
                    and not getattr(settings, "lod_split_inner_wall", False)):
                from .stepped_facade import fit_pair
                pair = fit_pair(pts, poly, ground_y, eaves_y, min_area, log)
                if pair is not None:
                    outline, level, annex, slopes, low = pair
                    # Do not fill supported courtyards or absorb a separate block.
                    if all(not _point_in_poly(h, outline).any() for h in holes):
                        b.footprint_xz = outline
                        b.holes_xz = []
                        b.eaves_y = float(level)
                        b.roof_planes = [(np.array([0., 1., 0.]), -float(level))]
                        b.point_idx = np.flatnonzero(_point_in_poly(pts[:, [0, 2]], outline))
                        b.measured_steps = True
                        shed = Building(annex, ground_y, float(low), kind="shed",
                                        roof_planes=slopes, roof_style="gable",
                                        point_idx=np.flatnonzero(_point_in_poly(pts[:, [0, 2]], annex)))
                        _prepare_shed(shed, pts, host=b, log=log)
                        buildings.extend([b, shed])
                        continue
            for bb in _split_low_mass(b, pts, max_h, ground, ox, oz, cell,
                                      min_area, log):
                buildings.append(bb)
            if holes:
                _log(log, f"LOD2：部件 area={solid_area:.1f}m²，内孔 {len(holes)} 个")
    # 低体量拆分后再按立面支撑收口：避免把贴墙棚屋并进主楼外接矩形
    for b in buildings:
        if getattr(b, "measured_steps", False):
            continue
        if str(getattr(b, "kind", "building")) in ("canopy", "shed"):
            continue
        # 已拆出的低附楼不要重拟合屋面，否则平顶附楼会被收成 shed
        if float(b.eaves_y) - float(b.ground_y) <= 4.5:
            continue
        # 只用该栋已拆分体量点做立面收口，不要把整场点云灌进中段走廊。
        wall = _mass_points(b, pts)
        if len(wall) < 30:
            continue
        # 人工切分已锁定这块是单栋：先在切分后的足迹上按墙线定矩形，
        # 定了就不再走立面方向自由拟合（否则会被转成斜向、面积跑偏）
        _mr = None
        if _cuts_active:
            # 照片上南侧有凸起：先按台阶外形收口，失败才退回纯墙线矩形
            _mr = _manual_step_footprint(np.asarray(b.footprint_xz, np.float64),
                                         wall, b.ground_y, b.eaves_y, log)
            if _mr is None:
                _mr = _manual_wall_rect(np.asarray(b.footprint_xz, np.float64),
                                        wall, b.ground_y, b.eaves_y, log)
        if _mr is not None:
            _log(log, "LOD2：" + _poly_trace_str("人工切分收口", _mr))
            b.footprint_xz = _mr
        else:
            _log(log, "LOD2：" + _poly_trace_str(
                f"主楼按墙线收口前(墙点={len(wall)} "
                f"y={b.ground_y:.2f}..{b.eaves_y:.2f})", b.footprint_xz))
            # 足迹外一圈的点：粗轮廓把中层前墙裁掉时，那段墙正好落在这圈里。
            # 只给「按点云剖面重排外墙台阶」这类需要楼外证据的判据用。
            _pad = 2.5
            _fp = np.asarray(b.footprint_xz, np.float64)
            _near = pts[((pts[:, 0] >= _fp[:, 0].min() - _pad)
                         & (pts[:, 0] <= _fp[:, 0].max() + _pad)
                         & (pts[:, 2] >= _fp[:, 1].min() - _pad)
                         & (pts[:, 2] <= _fp[:, 1].max() + _pad))]
            b.footprint_xz = _clean_ortho_footprint(
                b.footprint_xz, min_step=1.6, min_width=1.15,
                wall_pts=wall, ground_y=b.ground_y, eaves_y=b.eaves_y, log=log,
                near_pts=_near)
            if not _cuts_active and not b.holes_xz:
                b.footprint_xz = _restore_recessed_end_wall(
                    b.footprint_xz, _near, b.ground_y, b.eaves_y, log)
            _log(log, "LOD2：" + _poly_trace_str("主楼按墙线收口后", b.footprint_xz))
        b.footprint_xz = _loop_ring(b.footprint_xz)
        if (not b.holes_xz and not _cuts_active
                and not getattr(settings, "lod_manual_footprint", None)
                and not getattr(settings, "lod_split_inner_wall", False)):
            b.footprint_xz = _resolve_crossed_outline(b.footprint_xz, min_area, log)
        if len(b.footprint_xz) < 3:
            continue
        inside = _point_in_poly(pts[:, [0, 2]], b.footprint_xz)
        for h in (b.holes_xz or []):
            if len(h) >= 3:
                inside &= ~_point_in_poly(pts[:, [0, 2]], h)
        b.point_idx = np.flatnonzero(inside)
        sel = pts[inside] if int(inside.sum()) else pts
        if len(sel) >= 30:
            y = sel[:, 1]
            roof_pts = sel[y >= float(np.percentile(y, 85))]
            if len(roof_pts) < 20:
                roof_pts = sel[y >= float(np.percentile(y, 70))]
            planes = _unify_almost_flat_planes(
                _fit_wing_roofs(b.footprint_xz, b.holes_xz or [], roof_pts, sel),
                roof_pts, b.footprint_xz)
            if planes:
                b.roof_planes = planes
                b.roof_style = _roof_style(
                    planes, weights=_plane_point_weights(planes, roof_pts))
                rim_y = []
                for nrm, dd in planes:
                    for x, z in _loop_ring(b.footprint_xz):
                        yy = _plane_y_at(nrm, dd, float(x), float(z))
                        if np.isfinite(yy):
                            rim_y.append(float(yy))
                if rim_y and b.roof_style == "flat":
                    new_eaves = float(np.median(rim_y))
                    if new_eaves >= float(b.eaves_y) - 0.8:
                        b.eaves_y = new_eaves
    # 人工足迹（照片上的台阶凸起）：只替换面积最大那一栋，避免逐组件重复套用
    _mfp = list(getattr(settings, "lod_manual_footprint", None) or [])
    if _mfp and buildings:
        try:
            _mp = np.asarray(_mfp, np.float64)
            if _mp.ndim == 2 and _mp.shape[1] == 2 and len(_mp) >= 4:
                _k = max(range(len(buildings)),
                         key=lambda i2: _poly_area(
                             np.asarray(buildings[i2].footprint_xz, np.float64)))
                buildings[_k].footprint_xz = _loop_ring(_mp)
                _log(log, f"LOD2：采用人工足迹 verts={len(_mp)} "
                     f"area={_poly_area(_mp):.1f}（第 {_k} 栋）")
        except Exception:
            pass
    # 人工切分的两块本来就贴着：不要合并回去，否则切分白做
    if not _cuts_active:
        buildings = _merge_touching_same_height(buildings, pts, log=log)
    buildings = _filter_debris_buildings(buildings, pts, log=log)
    buildings = _classify_and_clip_sheds(buildings, pts, log=log)
    # 人工足迹换掉主楼外形后，贴邻的低体量可能认不出共墙而没被标成棚屋；
    # 这里按“高度 ≤3.6 m + 与主楼共边 ≥1 m”补一次，车道敞口才有依据。
    if _DRIVEWAY_OPEN and len(buildings) >= 2:
        try:
            _main_b = max(buildings, key=lambda b2: _poly_area(
                np.asarray(b2.footprint_xz, np.float64)))
            for _b in buildings:
                if _b is _main_b:
                    continue
                _h = float(_b.eaves_y) - float(_b.ground_y)
                if _h > 3.6 or _poly_area(np.asarray(_b.footprint_xz, np.float64)) < 15.0:
                    continue
                if str(getattr(_b, "kind", "building")) == "shed":
                    continue
                _share = _poly_share_length(
                    np.asarray(_b.footprint_xz, np.float64),
                    np.asarray(_main_b.footprint_xz, np.float64), gap=1.50)
                if _share >= 1.0:
                    _b.kind = "shed"
                    _mark_shed_edges(_b, pts, host=_main_b)
                    _log(log, f"LOD2：低体量补标为棚屋 area="
                         f"{_poly_area(np.asarray(_b.footprint_xz, np.float64)):.1f} "
                         f"open={_b.open_edge_indices}")
        except Exception:
            pass
    buildings = _attach_canopies(buildings, pts, log=log)
    buildings = _filter_debris_buildings(buildings, pts, log=log)
    for b in buildings:
        if str(getattr(b, "kind", "building")) in ("canopy", "shed"):
            continue
        sel = pts
        if getattr(b, "point_idx", None) is not None and len(b.point_idx):
            try:
                sel = pts[np.asarray(b.point_idx, np.int64)]
            except Exception:
                sel = pts[_point_in_poly(pts[:, [0, 2]], b.footprint_xz)]
        b.roof_planes = _unify_almost_flat_planes(
            b.roof_planes, sel, b.footprint_xz)
        _rp = None
        if len(sel) >= 30 and (len(b.roof_planes) >= 2 or (
                b.roof_planes and 1.0 < _plane_tilt_deg(b.roof_planes[0][0]) <= 2.0)):
            _y = sel[:, 1]
            _rp = sel[_y >= float(np.percentile(_y, 85))]
            # The upper tail can leave out a deck strip when coping and
            # walls contribute more points than usual. Check the adjacent
            # height band under the same spatial and slope requirements.
            level = _supported_level_roof(b.roof_planes, _rp, b.footprint_xz)
            if level is None:
                deck_points = sel[_y >= float(np.percentile(_y, 80))]
                level = _supported_level_roof(b.roof_planes, deck_points, b.footprint_xz)
            if level is not None:
                b.roof_planes = level
                _log(log, f"LOD2：按足迹内侧屋面点的空间覆盖恢复水平屋面 y={-level[0][1]:.2f} m")
        b.roof_style = _roof_style(
            b.roof_planes, weights=_plane_point_weights(b.roof_planes, _rp))
        if b.roof_style == "flat" and b.roof_planes:
            ys = []
            nrm, dd = b.roof_planes[0]
            for x, z in _loop_ring(b.footprint_xz):
                yy = _plane_y_at(nrm, dd, float(x), float(z))
                if np.isfinite(yy):
                    ys.append(float(yy))
            if ys:
                new_eaves = float(np.median(ys))
                # 统一后的屋面不得明显低于原檐口（防止楼腰当屋面）
                if new_eaves >= float(b.eaves_y) - 0.8:
                    b.eaves_y = new_eaves
                if b.roof_y_max < b.eaves_y + 0.3:
                    b.roof_y_max = b.eaves_y + 0.8
    # 足迹定稿（收边/拆分/合并/棚屋分类都结束）后再筛内孔：孔必须落在最终足迹内
    _prune_holes_outside_footprint(buildings, log=log)
    _apply_envelope_params(buildings, pts, settings)
    _log(log, f"LOD2 足迹：检出 {len(buildings)} 栋（cell={cell:.2f}m，"
         f"min_area={min_area}m²）")
    return buildings


def _plane_y_at(n: np.ndarray, d: float, x: float, z: float,
                min_abs_ny: float | None = None) -> float:
    # n0 x + n1 y + n2 z + d = 0 -> y = -(n0 x + n2 z + d) / n1
    # 过陡平面（墙面）返回 NaN，禁止参与屋顶高度
    thr = _ROOF_MIN_ABS_NY if min_abs_ny is None else float(min_abs_ny)
    if abs(n[1]) < thr:
        return float("nan")
    return float(-(n[0] * x + n[2] * z + d) / n[1])


def _roof_y(planes: list[tuple[np.ndarray, float]], x: float, z: float,
            eaves_y: float, roof_y_max: float | None = None) -> float:
    ys = []
    for n, d in planes:
        y = _plane_y_at(n, d, x, z)
        if not np.isfinite(y):
            continue
        ys.append(y)
    if not ys:
        y = eaves_y
    else:
        # 多平面屋顶取最高（外轮廓），近似平/人字/四坡
        y = float(max(max(ys), eaves_y))
    y = max(y, eaves_y)
    if roof_y_max is not None and np.isfinite(roof_y_max) and roof_y_max > eaves_y:
        y = min(y, float(roof_y_max))
    return float(y)


STANDARD_FACE_COLORS = {
    "roof_band": np.array([181, 184, 161], np.uint8),
    "wall": np.array([232, 226, 216], np.uint8),   # 浅米白
    "reveal": np.array([232, 226, 216], np.uint8),
    "roof": np.array([98, 102, 106], np.uint8),    # 明显更深的灰
    "ground": np.array([142, 154, 140], np.uint8),  # 中性灰绿（兼容旧地面）
    "pavement": np.array([168, 166, 160], np.uint8),  # 铺装
    "grass": np.array([118, 148, 110], np.uint8),     # 绿地
    "fascia": np.array([210, 204, 194], np.uint8),    # 檐口立板
    "soffit": np.array([214, 208, 198], np.uint8),    # 檐下底板
    "canopy": np.array([110, 108, 102], np.uint8),    # 雨棚屋面
    "shed_roof": np.array([168, 96, 68], np.uint8),   # 棚屋金属皮/锈色
    "parapet": np.array([236, 231, 222], np.uint8),   # 女儿墙
}


def build_ground_quad(points: np.ndarray, buildings: list,
                      pad: float = 1.5
                      ) -> tuple[np.ndarray, np.ndarray, float] | tuple[None, None, None]:
    """简单水平地面四边形（无照片纹理）。"""
    pts = np.asarray(points, np.float64)
    if len(pts) < 10:
        return None, None, None
    x0, x1 = np.percentile(pts[:, 0], [2.0, 98.0])
    z0, z1 = np.percentile(pts[:, 2], [2.0, 98.0])
    x0, x1 = float(x0 - pad), float(x1 + pad)
    z0, z1 = float(z0 - pad), float(z1 + pad)
    if buildings:
        gy = min(float(b.ground_y) for b in buildings) - 0.04
    else:
        gy = float(np.percentile(pts[:, 1], 5)) - 0.04
    verts = np.array([
        [x0, gy, z0],
        [x1, gy, z0],
        [x1, gy, z1],
        [x0, gy, z1],
    ], np.float64)
    faces = np.array([[0, 2, 1], [0, 3, 2]], np.int32)
    return verts, faces, float(gy)


def append_ground_quad(V: np.ndarray, F: np.ndarray, points: np.ndarray,
                       buildings: list
                       ) -> tuple[np.ndarray, np.ndarray, float | None]:
    gV, gF, gy = build_ground_quad(points, buildings)
    if gV is None:
        return np.asarray(V, np.float64), np.asarray(F, np.int32), None
    V2 = np.vstack([np.asarray(V, np.float64), gV])
    F2 = np.vstack([np.asarray(F, np.int32), np.asarray(gF, np.int32) + len(V)])
    return V2, F2, gy


def classify_face_types(V: np.ndarray, F: np.ndarray,
                        ground_y: float | None = None) -> np.ndarray:
    """按法线与高度给每个三角打 wall / roof / ground 标签。"""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int32)
    types = np.full(len(F), "wall", dtype=object)
    if len(F) == 0:
        return types
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    ny = np.zeros(len(F), np.float64)
    ny[ok] = n[ok, 1] / ln[ok]
    c = (v0 + v1 + v2) / 3.0
    if ground_y is not None and np.isfinite(ground_y):
        gthr = float(ground_y) + 0.25
    else:
        gthr = float(V[:, 1].min()) + 0.25
    wall = np.abs(ny) < 0.45
    ground = (~wall) & (c[:, 1] <= gthr)
    types[wall] = "wall"
    types[ground] = "ground"
    types[(~wall) & (~ground)] = "roof"
    return types


def color_mesh_by_face_type(V: np.ndarray, F: np.ndarray, types: np.ndarray,
                            palette: dict | None = None
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按面类型写标准顶点色；同位置不同类型拆开顶点，避免墙/屋/地串色。"""
    pal = palette or STANDARD_FACE_COLORS
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int32)
    types = np.asarray(types, dtype=object)
    new_v: list[np.ndarray] = []
    new_c: list[np.ndarray] = []
    new_f: list[list[int]] = []
    new_t: list[str] = []
    index: dict[tuple[int, str], int] = {}
    for fi, typ in enumerate(types):
        typ_s = str(typ) if typ in pal else "wall"
        col = pal.get(typ_s, pal["wall"])
        tri: list[int] = []
        for vi in F[fi]:
            key = (int(vi), typ_s)
            if key not in index:
                index[key] = len(new_v)
                new_v.append(V[int(vi)])
                new_c.append(np.asarray(col, np.uint8)[:3])
            tri.append(index[key])
        new_f.append(tri)
        new_t.append(typ_s)
    if not new_v:
        return (np.zeros((0, 3), np.float64), np.zeros((0, 3), np.int32),
                np.zeros((0, 3), np.uint8), np.zeros((0,), dtype=object))
    return (np.asarray(new_v, np.float64), np.asarray(new_f, np.int32),
            np.asarray(new_c, np.uint8), np.asarray(new_t, dtype=object))


def _flat_shade(V: np.ndarray, F: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按面拆分顶点，返回平面法线：建筑立面/屋面需要硬边，不能被邻面平均成圆弧。"""
    T = np.asarray(V, np.float64)[np.asarray(F, np.int64)]
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(ln, 1e-12)
    V2 = T.reshape(-1, 3).copy()
    F2 = np.arange(len(V2), dtype=np.int32).reshape(-1, 3)
    N2 = np.repeat(fn, 3, axis=0)
    return V2, F2, N2


def _sliver_keep_mask(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    if len(F) == 0:
        return np.zeros(0, dtype=bool)
    area, aspect = _face_areas_aspects(V, F)
    keep = (area >= 0.025) & (aspect <= 40.0)
    if int(keep.sum()) < max(2, int(len(F) * 0.5)):
        keep = area >= min(0.025, 0.008)
    return keep


def build_mesh_from_buildings(buildings: list[Building],
                              settings: Settings | None = None, *,
                              use_default_envelope: bool = True,
                              wall_openings: dict | None = None,
                              window_frames=None, face_owners=None,
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """挤出墙 + 屋顶三角网。平屋面带闭合挑檐和有厚度的女儿墙。返回 view-space V,F,N,face_types。"""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    types: list[str] = []

    def add_v(p) -> int:
        verts.append([float(p[0]), float(p[1]), float(p[2])])
        return len(verts) - 1

    def add_tri(i0, i1, i2, typ: str) -> None:
        faces.append([int(i0), int(i1), int(i2)])
        types.append(typ)
        if face_owners is not None:
            face_owners.append(bi)

    def add_wall_quad(bot_i, top_i, bot_j, top_j, typ: str = "wall") -> None:
        # 与旧实现相同绕序：法线朝环的右侧（外环向外、内孔向孔内）
        add_tri(bot_i, top_j, bot_j, typ)
        add_tri(bot_i, top_i, top_j, typ)

    def add_quad(p0, p1, p2, p3, typ: str, toward=None, outward=None) -> None:
        P = [np.asarray(p, np.float64) for p in (p0, p1, p2, p3)]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        if float(np.linalg.norm(n)) < 1e-10:
            return
        flip = False
        if outward is not None:
            flip = float(np.dot(n, np.asarray(outward, np.float64))) < 0.0
        elif toward is not None:
            mid = (P[0] + P[1] + P[2] + P[3]) * 0.25
            flip = float(np.dot(n, np.asarray(toward, np.float64) - mid)) < 0.0
        if flip:
            P = [P[0], P[3], P[2], P[1]]
        i0, i1, i2, i3 = add_v(P[0]), add_v(P[1]), add_v(P[2]), add_v(P[3])
        add_tri(i0, i1, i2, typ)
        add_tri(i0, i2, i3, typ)

    def deck_y(b, x, z) -> float:
        # 仅当足迹上高差很小（近似水平）才锁成常数，避免墙顶折痕；
        # 有支撑的缓坡仍按平面取样，不能压成平板。
        y = getattr(b, "_deck_const", None)
        if y is not None:
            return float(y)
        ys = []
        tilts = []
        for n, d in (b.roof_planes or []):
            tilts.append(_plane_tilt_deg(n))
            for xz in _loop_ring(np.asarray(b.footprint_xz, np.float64)):
                yy = _plane_y_at(n, d, float(xz[0]), float(xz[1]))
                if np.isfinite(yy):
                    ys.append(float(yy))
        if ys and (not tilts or max(tilts) <= 8.0) and (max(ys) - min(ys)) <= 0.10:
            b._deck_const = float(np.median(ys))
            return float(b._deck_const)
        return float(_roof_y(b.roof_planes, x, z, b.eaves_y, b.roof_y_max))

    def add_recessed_openings(a, b, base, height, openings) -> bool:
        length = float(np.linalg.norm(b - a))
        along = (b - a) / length
        outside = np.array([along[1], 0., -along[0]])
        origin = np.array([a[0], base, a[1]])
        horizontal = np.array([along[0], 0., along[1]])
        outer = np.array([[0, 0], [length, 0], [length, height], [0, height]])
        cutouts = []
        for opening in openings:
            x0, y0, x1, y1 = opening["bounds"]
            if opening["kind"] == "canopy":
                # Separate closed slab, with its rear edge on the facade.
                depth = opening["depth_m"]
                if 0 < x0 < x1 < length and 0 < y0 < y1 < height and depth > 0:
                    rear = np.array([origin + x*horizontal + y*ey for x, y in
                                     [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])
                    front = rear + depth*outside
                    add_quad(*rear, "canopy", outward=-outside)
                    add_quad(*front, "canopy", outward=outside)
                    for k, direction in enumerate((-ey, horizontal, ey, -horizontal)):
                        j = (k+1) % 4
                        add_quad(rear[k], rear[j], front[j], front[k], "canopy", outward=direction)
                continue
            if 0 < x0 < x1 < length and 0 < y0 < y1 < height:
                cutouts.append((opening["kind"],
                                np.array([[x0, y0], [x0, y1], [x1, y1], [x1, y0]])))
        if not cutouts:
            return False
        holes = [rect for _, rect in cutouts]
        indices = triangulate_polygon(outer, holes)
        local = np.concatenate([outer, *holes])
        if not indices:
            # Collinear rows of window corners can leave degenerate earcut faces.
            # Reuse the exact rim vertices and validate the alternative tessellation.
            try:
                from shapely import constrained_delaunay_triangles, Polygon, GEOSException
            except ImportError:
                return False
            domain = Polygon(outer, holes)
            if not domain.is_valid:
                return False
            lookup = {tuple(xy): i for i, xy in enumerate(local)}
            try:
                triangles = constrained_delaunay_triangles(domain)
                cells = []
                for tri in triangles.geoms:
                    ring = tri.exterior
                    ids = [lookup[p] for p in ring.coords[:3]]
                    cells.append(ids if ring.is_ccw else ids[::-1])
            except (KeyError, GEOSException):
                return False
            indices = _validate_polygon_triangles(local, np.asarray(cells), outer, holes)
        if not indices:
            return False
        wall = origin + local[:, 0, None] * horizontal + local[:, 1, None] * ey
        wall_ids = [add_v(point) for point in wall]
        for i, j, k in indices:
            add_tri(wall_ids[i], wall_ids[k], wall_ids[j], "wall")
        for index, (kind, _) in enumerate(cutouts):
            rim = wall[4 + index * 4:8 + index * 4]
            # Regularized reveal depth. The photos measure only the rectangle.
            panel = rim - 0.14 * outside
            add_quad(*panel, "door" if kind == "door" else "glass", outward=outside)
            if window_frames is not None and kind == "window":
                from .lod_detail import _window, DetailOptions
                _window(window_frames, (rim[0] + rim[3]) / 2, horizontal, outside,
                        DetailOptions(), height=float(rim[1, 1] - rim[0, 1]),
                        w=float(np.linalg.norm(rim[3] - rim[0])), frame_only=True)
            center = panel.mean(axis=0)
            for i, j in zip(range(4), (1, 2, 3, 0)):
                add_quad(rim[i], rim[j], panel[j], panel[i], "reveal", toward=center)
        return True

    ey = np.array([0.0, 1.0, 0.0], np.float64)

    for bi, b in enumerate(buildings):
        poly = _loop_ring(b.footprint_xz)
        if len(poly) < 3:
            continue
        if _poly_signed_area(poly) < 0:
            poly = poly[::-1].copy()
        holes: list[np.ndarray] = []
        for h in (b.holes_xz or []):
            hr = _loop_ring(h)
            if len(hr) < 3:
                continue
            if _poly_signed_area(hr) > 0:
                hr = hr[::-1].copy()
            holes.append(hr)

        if b.span_roof is not None and b.span_index >= 0:
            from .industrial_roof import emit_span
            emit_span(b, add_quad)
            continue
        is_canopy = str(getattr(b, "kind", "building")) == "canopy"
        is_shed = str(getattr(b, "kind", "building")) == "shed"
        if is_shed:
            _emit_shed_mass(b, add_v, add_tri, add_quad, add_wall_quad)
            continue
        style = str(getattr(b, "roof_style", "") or _roof_style(b.roof_planes))
        oh = float(getattr(b, "eaves_overhang_m", 0.0) or 0.0)
        if (use_default_envelope and not is_canopy and style == "flat"
                and oh < 0.08 and settings is not None):
            oh = float(getattr(settings, "lod_eaves_overhang_m", 0.28) or 0.0)
        # 单元测试未传 settings、也未打标时，仍走默认闭合挑檐
        if (use_default_envelope and not is_canopy and style == "flat" and oh < 0.08
                and getattr(b, "has_eaves", False) is False):
            if settings is None and not getattr(b, "has_parapet", False) and getattr(b, "eaves_overhang_m", 0.0) == 0.0:
                # 保持测试可显式关闭：只有默认 Building() 才套用 0.28
                oh = 0.28
        do_eaves = (not is_canopy) and style == "flat" and oh >= 0.08
        ph = float(getattr(b, "parapet_height_m", 0.0) or 0.0)
        pt = float(getattr(b, "parapet_thickness_m", 0.0) or 0.0)
        if use_default_envelope and not is_canopy and style == "flat":
            if ph <= 0:
                ph = float(getattr(settings, "lod_parapet_height_m", 0.65) or 0.65) if settings is not None else 0.65
            if pt <= 0:
                pt = float(getattr(settings, "lod_parapet_thickness_m", 0.25) or 0.25) if settings is not None else 0.25
        do_parapet = (not is_canopy) and style == "flat" and ph >= 0.12 and pt >= 0.08
        fascia_h = 0.18 if do_eaves else 0.0
        roof_typ = "canopy" if is_canopy else "roof"
        if is_canopy:
            if _emit_pitched_canopy(b, add_v, add_tri, add_quad, add_wall_quad):
                continue

        rings = [poly] + holes
        eave_rings = []
        for ri, ring in enumerate(rings):
            if do_eaves:
                try:
                    eave_rings.append(_offset_ring(ring, oh))
                except Exception:
                    eave_rings.append(ring.copy())
            else:
                eave_rings.append(ring.copy())

        # 墙
        for ri, ring in enumerate(rings):
            n = len(ring)
            bot, top = [], []
            for i in range(n):
                x, z = float(ring[i, 0]), float(ring[i, 1])
                dy = deck_y(b, x, z)
                wy = dy - fascia_h if do_eaves else dy
                bot.append(add_v([x, b.ground_y, z]))
                top.append(add_v([x, wy, z]))
            for i in range(n):
                j = (i + 1) % n
                openings = wall_openings.get((bi, i)) if wall_openings and ri == 0 else None
                if openings and add_recessed_openings(
                        ring[i], ring[j], b.ground_y, b.eaves_y - b.ground_y, openings):
                    continue
                add_wall_quad(bot[i], top[i], bot[j], top[j], "wall")

        if b.span_roof is not None:
            from .industrial_roof import emit_span
            emit_span(b, add_quad)
            continue

        # 闭合挑檐：soffit + fascia（墙顶到出挑外沿，避免檐下开缝）
        if do_eaves:
            for ri, ring in enumerate(rings):
                eave = eave_rings[ri]
                n = min(len(ring), len(eave))
                if n < 3:
                    continue
                for i in range(n):
                    j = (i + 1) % n
                    x0, z0 = float(ring[i, 0]), float(ring[i, 1])
                    x1, z1 = float(ring[j, 0]), float(ring[j, 1])
                    u0, w0 = float(eave[i, 0]), float(eave[i, 1])
                    u1, w1 = float(eave[j, 0]), float(eave[j, 1])
                    y0 = deck_y(b, x0, z0)
                    y1 = deck_y(b, x1, z1)
                    ye0 = deck_y(b, u0, w0)
                    ye1 = deck_y(b, u1, w1)
                    soff_y0, soff_y1 = y0 - fascia_h, y1 - fascia_h
                    soff_ye0, soff_ye1 = ye0 - fascia_h, ye1 - fascia_h
                    # 底板朝下
                    add_quad([x0, soff_y0, z0], [u0, soff_ye0, w0],
                             [u1, soff_ye1, w1], [x1, soff_y1, z1],
                             "soffit", outward=-ey)
                    # 立板在外沿，朝外（用出挑方向）
                    out_dir = np.array([u0 - x0, 0.0, w0 - z0], np.float64)
                    add_quad([u0, soff_ye0, w0], [u1, soff_ye1, w1],
                             [u1, ye1, w1], [u0, ye0, w0],
                             "fascia", outward=out_dir)

        # 屋面板：出挑外环（或原环）三角化
        roof_outer = eave_rings[0] if eave_rings else poly
        roof_holes = eave_rings[1:] if do_eaves else holes
        if _poly_signed_area(roof_outer) < 0:
            roof_outer = roof_outer[::-1].copy()
        rh = []
        for h in roof_holes:
            hr = _loop_ring(h)
            if len(hr) < 3:
                continue
            if _poly_signed_area(hr) > 0:
                hr = hr[::-1].copy()
            rh.append(hr)
        tri_idx = triangulate_polygon(roof_outer, rh)
        used_holes = rh
        if not tri_idx and rh:
            # 带孔三角化失败（孔与外环贴边/退化、earcut 验收不过）时不能整块跳过：
            # 按无孔外环落下封闭屋面板。小孔（内院/天井）本就不该把整块屋面挖穿。
            tri_idx = triangulate_polygon(roof_outer, [])
            if tri_idx:
                used_holes = []
        if not tri_idx:
            tri_idx = triangulate_footprint(roof_outer)
            if tri_idx:
                used_holes = []
        roof_pts = []
        for ring in [roof_outer] + used_holes:
            ids = []
            for x, z in ring:
                y = deck_y(b, float(x), float(z))
                ids.append(add_v([float(x), y, float(z)]))
            roof_pts.extend(ids)
        for i0, i1, i2 in tri_idx:
            # 反转绕序让屋面法线朝 +Y
            add_tri(roof_pts[i0], roof_pts[i2], roof_pts[i1], roof_typ)

        # 有厚度的女儿墙：外沿在檐口外缘，厚度向内，压顶闭合
        if do_parapet:
            for ri, ring in enumerate(eave_rings if eave_rings else rings):
                try:
                    inner = _offset_ring(ring, -pt)
                except Exception:
                    continue
                n = min(len(ring), len(inner))
                if n < 3:
                    continue
                for i in range(n):
                    j = (i + 1) % n
                    x0, z0 = float(ring[i, 0]), float(ring[i, 1])
                    x1, z1 = float(ring[j, 0]), float(ring[j, 1])
                    u0, w0 = float(inner[i, 0]), float(inner[i, 1])
                    u1, w1 = float(inner[j, 0]), float(inner[j, 1])
                    y0 = deck_y(b, x0, z0)
                    y1 = deck_y(b, x1, z1)
                    yi0 = deck_y(b, u0, w0)
                    yi1 = deck_y(b, u1, w1)
                    out_dir = np.array([x0 - u0, 0.0, z0 - w0], np.float64)
                    # 外立面
                    add_quad([x0, y0, z0], [x1, y1, z1],
                             [x1, y1 + ph, z1], [x0, y0 + ph, z0],
                             "parapet", outward=out_dir)
                    # 压顶
                    add_quad([x0, y0 + ph, z0], [x1, y1 + ph, z1],
                             [u1, yi1 + ph, w1], [u0, yi0 + ph, w0],
                             "parapet", outward=ey)
                    # 内立面，落到屋面板
                    add_quad([u0, yi0 + ph, w0], [u1, yi1 + ph, w1],
                             [u1, yi1, w1], [u0, yi0, w0],
                             "parapet", outward=-out_dir)

    if not faces:
        empty_t = np.zeros((0,), dtype=object)
        return (np.zeros((0, 3), np.float64), np.zeros((0, 3), np.int32),
                np.zeros((0, 3), np.float64), empty_t)
    V = np.asarray(verts, np.float64)
    F = np.asarray(faces, np.int32)
    T = np.asarray(types, dtype=object)
    # Narrow caps and strips between slope breaks are intentional, including
    # in the closed mesh used to check camera visibility before cutting windows.
    if not wall_openings and not any(b.span_roof is not None for b in buildings):
        kept = _sliver_keep_mask(V, F)
        # A long, low wall is still a boundary. Removing one triangle opens
        # the ground loop. Keep positive-area wall faces even at high aspect.
        rejected_walls = (T == "wall") & ~kept
        if rejected_walls.any():
            area, _ = _face_areas_aspects(V, F[rejected_walls])
            kept[rejected_walls] = np.isfinite(area) & (area > 1e-8)
        F, T = F[kept], T[kept]
        if face_owners is not None:
            face_owners[:] = np.asarray(face_owners)[kept].tolist()
    if len(F) == 0:
        empty_t = np.zeros((0,), dtype=object)
        return (np.zeros((0, 3), np.float64), np.zeros((0, 3), np.int32),
                np.zeros((0, 3), np.float64), empty_t)
    V, F, N = _flat_shade(V, F)
    return V, F, N, T


def _write_ply_enu(path: Path, vertices: np.ndarray, faces: np.ndarray,
                   normals: np.ndarray | None = None) -> None:
    import open3d as o3d
    om = o3d.geometry.TriangleMesh()
    om.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, np.float64))
    om.triangles = o3d.utility.Vector3iVector(np.asarray(faces, np.int32))
    if normals is not None and len(normals) == len(vertices):
        om.vertex_normals = o3d.utility.Vector3dVector(np.asarray(normals, np.float64))
    else:
        om.compute_vertex_normals()
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), om, write_ascii=False,
                               write_vertex_normals=True, write_vertex_colors=False,
                               compressed=False)



def _texture_with_ortho(sfm, vertices_enu, faces, workspace: Path,
                        settings: Settings, progress=None, log=None,
                        cancel=None) -> dict | None:
    """按共面墙/屋面正射贴图。缺相机或照片时返回 None，由调用方回退。"""
    cameras = list(getattr(sfm, "cameras", None) or [])
    from .config import resolve_image_dir
    image_dir = resolve_image_dir(sfm, settings)
    if not cameras or image_dir is None:
        _log(log, "LOD2 正射贴图：缺少相机或影像目录")
        return None
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        _log(log, f"LOD2 正射贴图：影像目录不存在：{image_dir}")
        return None
    try:
        from .lod2_ortho_tex import texture_lod2_ortho
        if progress:
            progress(0.7, "按墙/屋面正射贴图")
        tex_dir = Path(workspace) / "ortho_atlas"
        return texture_lod2_ortho(
            vertices_enu, faces, cameras, image_dir, tex_dir,
            settings=settings, log=log, cancel=cancel)
    except Exception as exc:
        _log(log, f"LOD2 正射贴图失败，将尝试 COLMAP 图集：{exc}")
        return None


def _texture_with_colmap(sfm, mvs_workspace: Path, mesh_ply_enu: Path,
                         workspace: Path, settings: Settings,
                         progress=None, log=None, cancel=None) -> dict | None:
    from .cuda_colmap import find_colmap
    if not find_colmap(getattr(settings, "colmap_exe", "") or ""):
        return None
    und = Path(mvs_workspace) / "undistorted"
    if not und.exists():
        return None
    try:
        from .openmvs_mvs import _texture_colmap
        logs = Path(mvs_workspace) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        tex_dir = Path(mvs_workspace) / "textured_lod2"
        if progress:
            progress(0.7, "COLMAP 纹理映射（规则化网格）")
        return _texture_colmap(settings, Path(mvs_workspace), mesh_ply_enu, tex_dir,
                               logs, cancel=cancel, log=log)
    except Exception as exc:
        _log(log, f"LOD2 COLMAP 纹理失败：{exc}")
        return None


def _fallback_vertex_colors(verts_view: np.ndarray, dense: DenseResult) -> np.ndarray:
    colors = np.full((len(verts_view), 3), 180, np.uint8)
    try:
        from scipy.spatial import cKDTree
        _, idx = cKDTree(np.asarray(dense.points, np.float64)).query(
            verts_view, k=1, workers=-1)
        colors = np.asarray(dense.colors, np.uint8)[idx]
    except Exception:
        pass
    return colors


def _simple_uv_atlas(verts: np.ndarray, faces: np.ndarray
                     ) -> tuple[np.ndarray, Path | None]:
    """无照片纹理时生成平面 UV（不做点云上色主路径）。返回 uvs, None texture."""
    # 按 XZ 归一化作屋顶/整体俯视 UV；立面效果差但可让查看器不崩
    xz = verts[:, [0, 2]]
    lo, hi = xz.min(axis=0), xz.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    uv = (xz - lo) / span
    return uv.astype(np.float32), None


def run_mesh(sfm, mvs_workspace: Path, dense: DenseResult, workspace: Path,
             settings: Settings, progress=None, log=None, cancel=None, *,
             prepared_buildings: list[Building] | None = None,
             detect_prepared_openings: bool = False,
             ) -> MeshResult | None:
    """规则化建筑网格入口，签名对齐 openmvs_mvs.run_mesh。"""
    t0 = time.time()
    p = progress or (lambda *a, **k: None)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    mvs_workspace = Path(mvs_workspace) if mvs_workspace else workspace
    pts = np.asarray(dense.points, np.float64)
    if len(pts) < 500:
        _log(log, "LOD2：点云过少")
        return None
    p(0.05, "LOD2：提取建筑足迹")
    if cancel is not None and cancel.is_set():
        raise RuntimeError("用户取消")
    buildings = (extract_buildings(pts, settings, log=log)
                 if prepared_buildings is None else prepared_buildings)
    if not buildings:
        _log(log, "LOD2：未检出足够大的建筑足迹")
        return None
    r_up = _rot_align_up(np.asarray(getattr(sfm, "up_vector", [0, 0, 1]), np.float64))
    if prepared_buildings is not None and detect_prepared_openings:
        from .config import resolve_image_dir
        cameras = list(getattr(dense, "cameras", None) or getattr(sfm, "cameras", None) or [])
        image_dir = resolve_image_dir(sfm, settings)
        try:
            from .industrial_roof import refine
            buildings = refine(buildings, pts, cameras, image_dir, r_up, log, cancel)
        except Exception as exc:
            if cancel is not None and cancel.is_set():
                raise
            _log(log, f"厂房坡面复核失败，保留原屋面：{exc}")
        span = buildings[0].span_roof
        if span is not None and cameras and image_dir:
            try:
                from .industrial_bands import detect
                span.bands = detect(span, cameras, image_dir, r_up, cancel)
                _log(log, f"多视角确认 {len(span.bands)} 条屋面色带")
            except Exception as exc:
                if cancel is not None and cancel.is_set():
                    raise
                _log(log, f"屋面色带检测跳过：{exc}")
    p(0.35, f"LOD2：建模 {len(buildings)} 栋")
    owners = []
    V_view, F, N_view, face_types = build_mesh_from_buildings(
        buildings, settings, use_default_envelope=prepared_buildings is None, face_owners=owners)
    if len(V_view) < 8 or len(F) < 4:
        _log(log, "LOD2：网格为空")
        return None

    color_mode = str(getattr(settings, "lod_color_mode", "standard") or "standard")
    color_mode = color_mode.lower().strip()
    if color_mode not in ("standard", "photo", "ortho", "texture"):
        color_mode = "standard"
    if prepared_buildings is not None:
        color_mode = "standard"
    use_photo = color_mode in ("photo", "ortho", "texture")

    # view Y-up -> ENU for COLMAP texturer
    V_enu = V_view @ r_up
    N_enu = N_view @ r_up if len(N_view) == len(V_view) else None
    window_frames = None
    openings = {}
    industrial_finish = bool(prepared_buildings is not None and buildings
                             and getattr(buildings[0], "span_roof", None) is not None)
    if prepared_buildings is not None and detect_prepared_openings:
        if cameras and image_dir is not None:
            from .industrial_facades import detect_openings
            p(0.40, "LOD2：从独立照片确认工厂门窗")
            try:
                original_mesh = None
                if buildings is not prepared_buildings:
                    old_v, old_f, _, _ = build_mesh_from_buildings(
                        prepared_buildings, settings, use_default_envelope=False)
                    original_mesh = (old_v @ r_up, old_f, prepared_buildings)
                openings = detect_openings(V_enu, F, buildings, r_up, cameras, image_dir,
                                           workspace / "facade_evidence", log=log, cancel=cancel,
                                           points=pts, original_mesh=original_mesh)
                if any(openings.values()):
                    from .lod_detail import _DetailMesh
                    frames = _DetailMesh() if settings.lod_detail and not use_photo else None
                    opened_owners = []
                    V_view, F, N_view, face_types = build_mesh_from_buildings(
                        buildings, settings, use_default_envelope=False, wall_openings=openings,
                        window_frames=frames, face_owners=opened_owners)
                    owners = opened_owners
                    window_frames = frames
                    V_enu = V_view @ r_up
                    N_enu = N_view @ r_up
                    _log(log, f"工厂立面网格：门 {np.count_nonzero(face_types == 'door') // 2} 扇，"
                              f"窗 {np.count_nonzero(face_types == 'glass') // 2} 扇")
            except Exception as exc:
                if cancel is not None and cancel.is_set():
                    raise
                _log(log, f"工厂立面门窗未生成，保留基础几何：{exc}")
        else:
            _log(log, "工厂立面门窗跳过：缺少相机或影像目录")

    mesh_ply = mvs_workspace / "mesh_lod2.ply"
    _write_ply_enu(mesh_ply, V_enu, F, N_enu)

    uvs = None
    texture_path = None
    textured_obj = textured_mtl = None
    uv_flip = False
    tex_data = None
    colors = None
    ground_y = None

    if not use_photo:
        # 默认标准色：加简单地面四边形，不生成/不加载照片图集
        from .lod_detail import DETAIL_FACE_COLORS, DetailOptions, build_detail_mesh
        if window_frames is not None and window_frames.faces:
            # Industrial glass already sits inside cutouts. Add only the frame and sill.
            F = np.vstack([F, np.asarray(window_frames.faces, np.int32) + len(V_view)])
            V_view = np.vstack([V_view, window_frames.verts])
            face_types = np.concatenate([face_types, window_frames.types])
            owners.extend([-1] * len(window_frames.faces))
            _log(log, f"工厂标准色：已为实测窗添加窗框和窗台，共 {len(window_frames.faces)} 面")
        elif prepared_buildings is None and bool(getattr(settings, "lod_detail", True)):
            try:
                _wsrc = str(getattr(settings, "lod_window_source", "demo")
                            or "demo").strip().lower()
                if _wsrc == "photo" and not getattr(settings, "lod_window_boxes", None):
                    try:
                        from .photo_windows import detect_above_sheds, detect_for_buildings
                        _dbg = str(getattr(settings, "lod_window_debug_dir", "")
                                   or "").strip()
                        _wb = detect_for_buildings(
                            sfm, dense, buildings, settings, log=log,
                            keep_dir=Path(_dbg) if _dbg else None)
                        if _wb:
                            settings.lod_window_boxes = _wb
                        _above = detect_above_sheds(sfm, dense, buildings, settings, log=log)
                        from .config import resolve_image_dir
                        from .stepped_windows import detect_rows
                        directory = resolve_image_dir(sfm, settings)
                        cameras = getattr(dense, "cameras", None) or getattr(sfm, "cameras", None)
                        for block in buildings:
                            if getattr(block, "measured_steps", False) and directory and cameras:
                                _above.update(detect_rows(cameras, directory, block, log))
                        if _above:
                            settings.lod_window_boxes = {**_above, **(_wb or {})}
                        if not _wb and not _above:
                            _log(log, "照片检窗未产出，保留示意窗")
                    except Exception as _wexc:
                        _log(log, f"照片检窗异常，保留示意窗：{_wexc}")
                # 照片模式失败时不为 building 猜入口，棚屋细节仍走原有规则。
                _dsrc = str(getattr(settings, "lod_door_source", "demo")
                            or "demo").strip().lower()
                _photo_doors = (_dsrc == "photo"
                                and bool(getattr(settings, "lod_detect_doors", True)))
                _door_failed = False
                try:
                    if _photo_doors and not getattr(settings, "lod_door_boxes", None):
                        from .photo_doors import detect_for_buildings as _ddet
                        _ddbg = str(getattr(settings, "lod_door_debug_dir", "")
                                    or "").strip()
                        _dbox, _dcand = _ddet(
                            sfm, dense, buildings, settings, log=log,
                            keep_dir=Path(_ddbg) if _ddbg else None,
                            with_candidates=True)
                        if _dbox:
                            settings.lod_door_boxes = _dbox
                        if _dcand:
                            settings.lod_door_candidates = _dcand
                        _door_failed = not _dbox and not _dcand
                except Exception as _dexc:
                    _door_failed = True
                    _log(log, f"照片检门异常：{type(_dexc).__name__}: {_dexc}")
                if _door_failed:
                    _log(log, "照片检门无结果：不生成建筑入口示意门，棚屋仍按示意规则绘制")
                dopt = DetailOptions.from_settings(settings)
                dopt.building_demo_doors = _dsrc != "photo"
                dopt.skip_eaves = True
                dopt.skip_parapet = True
                dV, dF, dT = build_detail_mesh(buildings, dopt, face_owners=owners)
                if len(dF):
                    base_v = len(V_view)
                    V_view = np.vstack([V_view, dV])
                    F = np.vstack([F, dF + base_v])
                    face_types = np.concatenate(
                        [np.asarray(face_types, dtype=object),
                         np.asarray(dT, dtype=object)])
                    _log(log, f"LOD2.5：立面细节 {len(dF):,} 面（窗/窗台/楼层线）")
            except Exception as exc:
                _log(log, f"LOD2.5 立面细节跳过：{exc}")
        cols_in = None
        try:
            if getattr(dense, "colors", None) is not None:
                cols_in = np.asarray(dense.colors, np.uint8)
        except Exception:
            cols_in = None
        V_view, F, ground_y, face_types = append_ground_blocks(
            V_view, F, pts, buildings, colors=cols_in, face_types=face_types)
        palette = dict(STANDARD_FACE_COLORS)
        palette.update(DETAIL_FACE_COLORS)
        owners.extend([-1] * (len(F) - len(owners)))
        materials = face_types
        material_report = {}
        from .config import resolve_image_dir
        cameras = getattr(dense, "cameras", None) or getattr(sfm, "cameras", None)
        image_dir = resolve_image_dir(sfm, settings)
        if cameras and image_dir:
            from .lod_materials import estimate
            p(0.70, "LOD2：多视角照片取色")
            try:
                finishes = None
                if industrial_finish:
                    from .industrial_materials import Finishes
                    finishes = Finishes(cameras)
                materials, palette, material_report = estimate(
                    V_view @ r_up, F, face_types, np.asarray(owners), cameras,
                    image_dir, palette, cancel=cancel,
                    cloud=pts[::max(1, len(pts) // 160000)] @ r_up, industrial=finishes)
                if openings and "glass" in material_report:
                    from .industrial_frames import glass_color
                    pane = glass_color(openings, cameras)
                    if pane:
                        palette["glass"] = np.asarray(pane["rgb"], np.uint8)
                        material_report["glass"] = pane
                if finishes is not None:
                    changed = finishes.apply(palette, material_report, openings,
                                             workspace / "facade_evidence" / "views")
                    _log(log, f"厂房材质：原片表面和整流构件取色 {changed} 组")
                count = sum(row["source"] == "photos" for row in material_report.values())
                _log(log, f"LOD2：照片取色 {count}/{len(material_report)} 组，其余采用标准色")
            except Exception as exc:
                if cancel is not None and cancel.is_set():
                    raise
                _log(log, f"LOD2：照片取色失败，保留标准色：{exc}")
        else:
            _log(log, "LOD2：无相机或影像目录，保留标准色")
        V_view, F, colors, materials = color_mesh_by_face_type(
            V_view, F, materials, palette=palette)
        from .meshing import ensure_vertex_normals
        N_view = ensure_vertex_normals(V_view, F, None).astype(np.float64)
        V_enu = V_view @ r_up
        N_enu = N_view @ r_up
        _log(log, "LOD2：使用分组材质，未生成照片图集")
    else:
        tex_data = _texture_with_ortho(
            sfm, V_enu, F, workspace, settings,
            progress=progress, log=log, cancel=cancel)
        if tex_data is None:
            tex_data = _texture_with_colmap(
                sfm, mvs_workspace, mesh_ply, workspace, settings,
                progress=progress, log=log, cancel=cancel)
        if tex_data is not None:
            V_enu = np.asarray(tex_data["vertices"], np.float64)
            F = np.asarray(tex_data["faces"], np.int32)
            uvs = np.asarray(tex_data["uvs"], np.float32)
            N_enu = np.asarray(tex_data["normals"], np.float64)
            texture_path = Path(tex_data["texture"])
            uv_flip = bool(tex_data.get("uv_flip", False))
            if len(N_enu) != len(V_enu) or not np.any(np.abs(N_enu) > 1e-8):
                try:
                    from .meshing import compute_vertex_normals
                    N_enu = compute_vertex_normals(V_enu, F).astype(np.float64)
                except Exception:
                    N_enu = np.zeros((len(V_enu), 3), np.float64)
                    N_enu[:, 2] = 1.0  # ENU up
            V_view = (V_enu @ r_up.T).astype(np.float64)
            N_view = (N_enu @ r_up.T).astype(np.float64) if len(N_enu) == len(V_enu) \
                else np.zeros_like(V_view)
        else:
            _log(log, "LOD2：无 COLMAP 纹理，使用平面 UV（非点云最近点主路径）")
            uvs, texture_path = _simple_uv_atlas(V_view, F)
            uv_flip = False

        # 简单地面平面：已有/新生成的水平正射，不把周围塑成碎网格
        try:
            cams = list(getattr(sfm, "cameras", None) or [])
            image_dir = getattr(sfm, "image_dir", None) or getattr(settings, "image_dir", None)
            gnd = build_ground_plane(
                pts, buildings, r_up, cams, image_dir,
                Path(workspace) / "ortho_atlas", log=log)
            if gnd is not None:
                if uvs is None:
                    uvs, _ = _simple_uv_atlas(V_view, F)
                if texture_path is None or not Path(texture_path).exists():
                    ph = Path(workspace) / "ortho_atlas" / "texture.png"
                    ph.parent.mkdir(parents=True, exist_ok=True)
                    from .lod2_ortho_tex import _save_png
                    _save_png(ph, np.full((64, 64, 3), 180, np.uint8))
                    texture_path = ph
                if texture_path is not None and Path(texture_path).exists():
                    V_view, F, uvs, texture_path = append_ground_to_atlas(
                        V_view, F, uvs, Path(texture_path), gnd,
                        max_side=4096, log=log)
                    from .meshing import ensure_vertex_normals
                    N_view = ensure_vertex_normals(V_view, F, None).astype(np.float64)
                    V_enu = V_view @ r_up
                    N_enu = N_view @ r_up
                    from .colmap_mvs import choose_uv_flip
                    uv_flip = bool(choose_uv_flip(uvs, texture_path, faces=F))
        except Exception as exc:
            _log(log, f"地面平面未加入：{exc}")

    if texture_path is not None and Path(texture_path).exists() and uvs is not None:
        try:
            from .colmap_mvs import export_textured_obj
            n_enu = (np.asarray(N_view, np.float64) @ r_up) if len(N_view) == len(V_view) else None
            textured_obj, textured_mtl, tex_copy = export_textured_obj(
                np.asarray(V_view, np.float64) @ r_up, F, uvs, None, n_enu,
                Path(texture_path), workspace / "model_textured.obj")
            if tex_copy is not None:
                texture_path = tex_copy
        except Exception as exc:
            _log(log, f"LOD2 导出 textured OBJ 失败：{exc}")

    if colors is None or len(colors) != len(V_view):
        colors = _fallback_vertex_colors(V_view, dense)
    # 标准色路径禁止写出全黑顶点色
    if len(colors) != len(V_view) or not np.any(colors):
        colors = np.full((len(V_view), 3), 200, np.uint8)

    import open3d as o3d
    # 只保留落在建筑足迹（含挑檐 0.5 m 余量）内的三角面：
    # 屋面平面/女儿墙有时按旧足迹外扩，会画出界外的“幽灵体块”。
    try:
        if _HAS_SHAPELY and len(buildings) and len(F):
            from shapely.geometry import Polygon as _SP, Point as _Pt
            from shapely.ops import unary_union as _UU
            _polys = []
            for _b in buildings:
                _fp = _loop_ring(np.asarray(_b.footprint_xz, np.float64))
                if len(_fp) >= 3:
                    _pp = _SP(_fp)
                    if not _pp.is_valid:
                        _pp = _pp.buffer(0)
                    if not _pp.is_empty:
                        _polys.append(_pp.buffer(0.55))
            if _polys and len(F):
                _uni = _UU(_polys)
                _cent = V_view[F].mean(axis=1)
                _keep = np.array([_uni.contains(_Pt(x, z))
                                  for x, z in _cent[:, [0, 2]]], dtype=bool)
                # 地面/铺装/绿地本来就铺满场地，不能被裁
                _grd = np.array([str(t) in ("pavement", "grass", "ground")
                                 for t in face_types], dtype=bool)
                if len(_grd) == len(_keep):
                    _keep = _keep | _grd
                # A stereo-confirmed industrial awning intentionally projects
                # beyond the footprint. Keep its outer faces with the rear rim.
                if any(o.get("method") == "stereo_lip" and o["kind"] == "canopy"
                       for rows in openings.values() for o in rows):
                    _keep |= np.asarray(face_types) == "canopy"
                if int(_keep.sum()) >= int(0.5 * len(F)) and int(_keep.sum()) < len(F):
                    _drop = int(len(F) - _keep.sum())
                    F = F[_keep]
                    if not use_photo:
                        materials = materials[_keep]
                    face_types = [t for t, k in zip(face_types, _keep) if k]
                    _log(log, f"LOD2：裁掉足迹外三角面 {_drop} 个")
    except Exception:
        pass
    ply_out = workspace / "model_mesh.ply"
    om = o3d.geometry.TriangleMesh()
    om.vertices = o3d.utility.Vector3dVector(V_view)
    om.triangles = o3d.utility.Vector3iVector(F)
    om.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    om.vertex_normals = o3d.utility.Vector3dVector(N_view)
    o3d.io.write_triangle_mesh(str(ply_out), om, write_ascii=False,
                               write_vertex_normals=True, write_vertex_colors=True,
                               compressed=False)
    try:
        from .meshing import _write_obj
        _write_obj(workspace / "model.obj", V_view, F, colors)
    except Exception:
        pass
    try:
        if not use_photo and len(face_types) == len(F):
            from .lod_detail import write_grouped_obj
            obj2, mtl2 = write_grouped_obj(
                workspace / "model_detailed.obj", V_view, F, materials, palette=palette,
                industrial=industrial_finish)
            _log(log, f"LOD2.5：材质分组 OBJ {obj2.name} + {mtl2.name}")
    except Exception as exc:
        _log(log, f"LOD2.5 材质 OBJ 跳过：{exc}")

    meta = {
        "vertices": int(len(V_view)), "faces": int(len(F)),
        "buildings": int(len(buildings)),
        "textured": bool(texture_path is not None and Path(texture_path).exists()),
        "texture": str(texture_path) if texture_path else None,
        "texture_backend": (
            "standard_colors" if not use_photo
            else (tex_data.get("backend") if tex_data else "planar_uv")),
        "color_mode": color_mode,
        "backend": "LOD2 building regularization",
        "mesh_style": "lod2",
        "has_ground_plane": False,
        "elapsed_sec": time.time() - t0,
    }
    if buildings[0].span_roof is not None:
        span = buildings[0].span_roof
        meta["industrial_roof"] = {
            "side_evidence": span.side_evidence,
            "footprint_xz": np.asarray(buildings[0].footprint_xz).tolist(),
            "bands": span.bands,
            "width_m": float(span.width),
            "depth_m": float(np.ptp(span.knots)),
            "profile_m": np.column_stack((span.knots - span.knots[0],
                                          span.levels - buildings[0].ground_y)).tolist(),
        }
    if not use_photo:
        meta["materials"] = material_report
        if any(row["sources"] for row in material_report.values()):
            meta["texture_backend"] = "photo_colors"
    try:
        ft = np.asarray(face_types, dtype=object)
        meta["has_ground_plane"] = bool(
            np.any(np.isin(ft, ["ground", "pavement", "grass"])))
        if not meta["has_ground_plane"] and len(F) >= 2:
            gv = np.asarray(V_view, np.float64)[np.asarray(F[-2:], np.int32)]
            meta["has_ground_plane"] = bool(
                np.ptp(gv.reshape(-1, 3)[:, 1]) < 0.15)
    except Exception:
        meta["has_ground_plane"] = False
    try:
        from .meshing import ensure_vertex_normals
        N_view = ensure_vertex_normals(V_view, F, N_view).astype(np.float64)
    except Exception:
        pass
    try:
        counts = {k: int((np.asarray(face_types, dtype=object) == k).sum())
                  for k in ("wall", "roof", "roof_band", "ground", "pavement", "grass",
                            "trim", "glass", "parapet", "ledge", "plinth",
                            "door", "fascia", "soffit", "canopy", "shed_roof")}
        meta["face_types"] = {k: v for k, v in counts.items() if v}
        meta["buildings_detail"] = [{
            "kind": str(getattr(b, "kind", "building")),
            "roof_style": str(getattr(b, "roof_style", "")),
            "footprint_verts": int(len(b.footprint_xz)),
            "holes": int(len(b.holes_xz or [])),
            "has_eaves": bool(getattr(b, "has_eaves", False)),
            "eaves_overhang_m": float(getattr(b, "eaves_overhang_m", 0.0) or 0.0),
            "has_parapet": bool(getattr(b, "has_parapet", False)),
            "parapet_height_m": float(getattr(b, "parapet_height_m", 0.0) or 0.0),
            "parapet_thickness_m": float(getattr(b, "parapet_thickness_m", 0.0) or 0.0),
            "parapet_source": str(getattr(b, "parapet_source", "") or ""),
            "canopy_basis": str(getattr(b, "canopy_basis", "") or ""),
            "open_edges": [int(i) for i in (getattr(b, "open_edge_indices", None) or [])],
        } for b in buildings]
    except Exception:
        pass
    (workspace / "mesh_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    p(1.0, "LOD2 网格完成")
    _log(log, f"LOD2 网格完成：{len(buildings)} 栋，{len(V_view):,} 顶点 / "
         f"{len(F):,} 面，{time.time() - t0:.1f}s")
    return MeshResult(
        vertices=V_view.astype(np.float32), triangles=F.astype(np.int32),
        colors=colors.astype(np.uint8), normals=N_view.astype(np.float32),
        ply_path=ply_out, obj_path=workspace / "model.obj",
        face_count=int(len(F)), elapsed=time.time() - t0,
        uvs=None if uvs is None else np.asarray(uvs, np.float32),
        texture_path=Path(texture_path) if texture_path else None,
        textured_obj=textured_obj, textured_mtl=textured_mtl, uv_flip=uv_flip,
        material_backend=meta["texture_backend"] if not use_photo else "")



# ---- 单测可调用的纯函数别名 ----
regularize_footprint = _regularize_polygon
fit_roof_planes = _fit_roof_planes
clean_ortho_footprint = _clean_ortho_footprint
drop_skinny_bumps = _drop_skinny_bumps
merge_roof_planes = _merge_roof_planes
aabb_ratio = _aabb_ratio
decompose_rect_wings = _decompose_rect_wings
supported_roof_planes = _supported_roof_planes
offset_ring = _offset_ring
recess_back_edges = _recess_back_edges
double_pitch_planes = _double_pitch_planes
attach_canopies = _attach_canopies
estimate_parapet_height = _estimate_parapet_height
filter_debris_buildings = _filter_debris_buildings
unify_almost_flat_planes = _unify_almost_flat_planes
classify_and_clip_sheds = _classify_and_clip_sheds
fit_shed_roof_planes = _fit_shed_roof_planes
rectify_unsupported_jogs = _rectify_unsupported_jogs
attach_door_heads = _attach_door_heads
