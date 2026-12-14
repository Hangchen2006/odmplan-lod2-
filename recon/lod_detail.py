# -*- coding: utf-8 -*-
"""LOD2.5 立面细节：楼层线、窗框/玻璃、墙裙、檐口、女儿墙。

只依附在 LOD2 规则化体块表面，不改变建筑足印与屋面平面；
所有面都带显式类型，交给 color_mesh_by_face_type 平涂标准色。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DETAIL_FACE_COLORS = {
    "trim": np.array([246, 243, 236], np.uint8),     # 窗框 / 楼层线
    "glass": np.array([52, 68, 80], np.uint8),       # 窗玻璃
    "parapet": np.array([236, 231, 222], np.uint8),  # 女儿墙
    "ledge": np.array([224, 218, 208], np.uint8),    # 楼层线
    "plinth": np.array([128, 126, 120], np.uint8),   # 墙裙
    "door": np.array([40, 44, 48], np.uint8),        # 入口门扇
    "fascia": np.array([210, 204, 194], np.uint8),   # 檐口立板
    "soffit": np.array([214, 208, 198], np.uint8),   # 檐下底板
    "canopy": np.array([110, 108, 102], np.uint8),   # 雨棚屋面
    "shed_roof": np.array([168, 96, 68], np.uint8),  # 棚屋金属皮/锈色
    "pavement": np.array([168, 166, 160], np.uint8), # 铺装
    "grass": np.array([118, 148, 110], np.uint8),    # 绿地
}


@dataclass
class DetailOptions:
    """由 Settings 的 lod_detail_* 字段构造。"""
    floor_height: float = 3.2
    bay_width: float = 2.6
    window_width: float = 1.1
    window_height: float = 1.5
    sill_height: float = 0.95
    frame_width: float = 0.06
    frame_depth: float = 0.05
    glass_inset: float = 0.02
    plinth_height: float = 0.9
    ledge_height: float = 0.12
    ledge_depth: float = 0.08
    cornice_depth: float = 0.12
    cornice_drop: float = 0.20
    parapet_height: float = 0.65
    parapet_thickness: float = 0.25
    eaves_overhang: float = 0.28
    skip_eaves: bool = False
    skip_parapet: bool = False
    window_boxes: dict | None = None
    # 照片检门（高置信正门）：{edge_key: [(u, y, w, h), ...]}，没有就全用示意门
    door_boxes: dict | None = None
    # 留给示意门的候选：{edge_key: [(u, y, w, h), ...]}
    door_candidates: dict | None = None
    building_demo_doors: bool = True
    # 某面墙没检出窗时，是否退回等距示意窗（默认退）
    window_grid_fallback: bool = True
    min_wall_height: float = 2.8
    min_edge_length: float = 2.0
    max_windows_per_edge: int = 8

    @classmethod
    def from_settings(cls, settings) -> "DetailOptions":
        def val(name: str, default: float) -> float:
            try:
                v = float(getattr(settings, name, default))
            except Exception:
                return default
            return v if np.isfinite(v) and v > 0 else default

        return cls(
            floor_height=val("lod_floor_height_m", 3.2),
            bay_width=val("lod_bay_width_m", 2.6),
            window_width=val("lod_window_width_m", 1.1),
            window_height=val("lod_window_height_m", 1.5),
            sill_height=val("lod_sill_height_m", 0.95),
            parapet_height=val("lod_parapet_height_m", 0.65),
            parapet_thickness=val("lod_parapet_thickness_m", 0.25),
            eaves_overhang=val("lod_eaves_overhang_m", 0.28),
            window_boxes=(dict(getattr(settings, "lod_window_boxes", None) or {}) or None),
            door_boxes=(dict(getattr(settings, "lod_door_boxes", None) or {}) or None),
            door_candidates=(dict(getattr(
                settings, "lod_door_candidates", None) or {}) or None),
            window_grid_fallback=bool(getattr(
                settings, "lod_window_grid_fallback", True)),
        )


class _DetailMesh:
    def __init__(self) -> None:
        self.verts: list[list[float]] = []
        self.faces: list[list[int]] = []
        self.types: list[str] = []

    def quad(self, pts, typ: str, outward=None, toward=None) -> None:
        P = [np.asarray(p, np.float64) for p in pts]
        if len(P) != 4:
            return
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
        i = len(self.verts)
        self.verts.extend([[float(p[0]), float(p[1]), float(p[2])] for p in P])
        self.faces.append([i, i + 1, i + 2])
        self.faces.append([i, i + 2, i + 3])
        self.types.extend([typ, typ])

    def box(self, center, ex, ey, ez, w: float, h: float, d: float,
            typ: str) -> None:
        if min(w, h, d) <= 1e-6:
            return
        c = np.asarray(center, np.float64)

        def P(sx: float, sy: float, sz: float):
            return c + ex * (sx * w * 0.5) + ey * (sy * h * 0.5) + ez * (sz * d * 0.5)

        self.quad([P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1)], typ, outward=ez)
        self.quad([P(1, -1, -1), P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1)], typ, outward=-ez)
        self.quad([P(1, -1, -1), P(1, -1, 1), P(1, 1, 1), P(1, 1, -1)], typ, outward=ex)
        self.quad([P(-1, -1, 1), P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1)], typ, outward=-ex)
        self.quad([P(-1, 1, -1), P(1, 1, -1), P(1, 1, 1), P(-1, 1, 1)], typ, outward=ey)
        self.quad([P(-1, -1, 1), P(1, -1, 1), P(1, -1, -1), P(-1, -1, -1)], typ, outward=-ey)


def _ccw(poly: np.ndarray) -> np.ndarray:
    p = np.asarray(poly, np.float64)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 4:
        return p
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                              - np.roll(p[:, 0], -1) * p[:, 1]))
    return p if area >= 0 else p[::-1]


def _window(mb: _DetailMesh, base: np.ndarray, ex: np.ndarray, ez: np.ndarray,
            opt: DetailOptions, height: float, w: float | None = None, *,
            frame_only: bool = False) -> None:
    w = float(w) if w else opt.window_width
    fw = opt.frame_width
    fd = max(opt.frame_depth, opt.glass_inset + 0.02)
    gd = opt.glass_inset
    ey = np.array([0.0, 1.0, 0.0])

    def P(u: float, v: float, d: float):
        return base + ex * u + ey * v + ez * d

    ow = w + 2.0 * fw
    oh = height + 2.0 * fw

    # 玻璃略退进墙内
    if not frame_only:
        mb.quad([P(-w / 2, 0, gd), P(w / 2, 0, gd),
                 P(w / 2, height, gd), P(-w / 2, height, gd)], "glass", outward=ez)

    # 窗框：四边压条，位于玻璃外侧
    mb.quad([P(-ow / 2, 0, fd), P(ow / 2, 0, fd),
             P(ow / 2, fw, fd), P(-ow / 2, fw, fd)], "trim", outward=ez)
    mb.quad([P(-ow / 2, height + fw, fd), P(ow / 2, height + fw, fd),
             P(ow / 2, height, fd), P(-ow / 2, height, fd)], "trim", outward=ez)
    mb.quad([P(-ow / 2, fw, fd), P(-w / 2, fw, fd),
             P(-w / 2, height, fd), P(-ow / 2, height, fd)], "trim", outward=ez)
    mb.quad([P(w / 2, fw, fd), P(ow / 2, fw, fd),
             P(ow / 2, height, fd), P(w / 2, height, fd)], "trim", outward=ez)

    # 中竖梃
    mw = min(0.05, w * 0.08)
    mb.quad([P(-mw / 2, 0.04, fd + 0.006), P(mw / 2, 0.04, fd + 0.006),
             P(mw / 2, height - 0.04, fd + 0.006),
             P(-mw / 2, height - 0.04, fd + 0.006)], "trim", outward=ez)

    # 窗台：略出挑
    mb.box(base + ey * (-0.035) + ez * 0.05, ex, ey, ez,
           w + 0.24, 0.07, 0.10, "trim")


def _door(mb: _DetailMesh, base: np.ndarray, ex: np.ndarray, ez: np.ndarray,
          opt: DetailOptions, h: float | None = None,
          w: float | None = None, w_max: float = 3.0) -> None:
    """入口门：白框 + 深色玻璃门扇 + 中梃。

    默认是示意门尺寸（1.9 x 2.45）；照片检门时按检测到的宽高传入。
    w_max 是渲染上限：单樘门 3.0 m；整樘宽门（折叠/伸缩门）由调用方放宽到 6.0 m。
    """
    w = float(w) if w else 1.9
    h = float(h) if h else 2.45
    w = max(0.7, min(w, float(w_max)))
    h = max(1.6, min(h, 3.2))
    fw = 0.09
    fd = 0.07
    pd = 0.03
    ey = np.array([0.0, 1.0, 0.0])

    def P(u: float, v: float, d: float):
        return base + ex * u + ey * v + ez * d

    ow = w + 2.0 * fw
    oh = h + 2.0 * fw
    # 门扇
    mb.quad([P(-w / 2, 0, pd), P(w / 2, 0, pd),
             P(w / 2, h, pd), P(-w / 2, h, pd)], "door", outward=ez)
    # 门框
    mb.quad([P(-ow / 2, 0, fd), P(ow / 2, 0, fd),
             P(ow / 2, fw, fd), P(-ow / 2, fw, fd)], "trim", outward=ez)
    mb.quad([P(-ow / 2, h + fw, fd), P(ow / 2, h + fw, fd),
             P(ow / 2, h, fd), P(-ow / 2, h, fd)], "trim", outward=ez)
    mb.quad([P(-ow / 2, fw, fd), P(-w / 2, fw, fd),
             P(-w / 2, h, fd), P(-ow / 2, h, fd)], "trim", outward=ez)
    mb.quad([P(w / 2, fw, fd), P(ow / 2, fw, fd),
             P(ow / 2, h, fd), P(w / 2, h, fd)], "trim", outward=ez)
    # 门中梃 + 拉手横档
    mb.quad([P(-0.025, 0.05, pd + 0.006), P(0.025, 0.05, pd + 0.006),
             P(0.025, h - 0.05, pd + 0.006),
             P(-0.025, h - 0.05, pd + 0.006)], "trim", outward=ez)
    # 门槛
    mb.box(base + ey * (-0.02) + ez * 0.05, ex, ey, ez,
           w + 0.26, 0.06, 0.10, "trim")


def _merge_door_candidates(lst, max_w: float = 3.0,
                           gap_max: float = 1.20,
                           v_overlap_min: float = 0.60) -> list:
    """同一面墙上属于同一入口的多扇候选合成一扇。

    判定（通则）：水平间隙 ≤ gap_max、竖向重叠 ≥ v_overlap_min、
    并集宽度不超过单扇门上限 —— 三者同时满足才合并（并集框）。
    真正的两扇门间隙大或并起来超宽，不会被误合并。
    """
    items = []
    for one in (lst or []):
        try:
            u, y, w, h = (float(v) for v in one[:4])
        except Exception:
            continue
        items.append((u, y, w, h))
    items.sort(key=lambda t: t[0])
    out: list = []
    for it in items:
        if not out:
            out.append(list(it))
            continue
        pu, py, pw, ph = out[-1]
        u, y, w, h = it
        gap = (u - w * 0.5) - (pu + pw * 0.5)
        b1, t1 = py - ph * 0.5, py + ph * 0.5
        b2, t2 = y - h * 0.5, y + h * 0.5
        ov = max(0.0, min(t1, t2) - max(b1, b2))
        ov_ratio = ov / max(1e-6, min(ph, h))
        u1, u2 = pu - pw * 0.5, u + w * 0.5
        union_w = u2 - u1
        if gap <= gap_max and ov_ratio >= v_overlap_min and union_w <= max_w:
            nb, nt = min(b1, b2), max(t1, t2)
            out[-1] = [(u1 + u2) * 0.5, (nb + nt) * 0.5, union_w, nt - nb]
        else:
            out.append(list(it))
    return [tuple(round(v, 3) for v in o) for o in out]


def _recess_back_edge_indices(poly: np.ndarray, min_len: float = 1.5) -> list[int]:
    """U 形凹廊的后墙：两端都是凹点（反射顶点）的边。"""
    p = _ccw(poly)
    n = len(p)
    if n < 6:
        return []
    reflex = set()
    for i in range(n):
        a, b, c = p[(i - 1) % n], p[i], p[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cross < -1e-8:
            reflex.add(i)
    out = []
    for i in range(n):
        j = (i + 1) % n
        if i in reflex and j in reflex:
            if float(np.linalg.norm(p[j] - p[i])) >= min_len:
                out.append(i)
    return out


def _entrance_edge_index(poly: np.ndarray, b, edge_len: list[float]) -> int:
    """门应落在凹廊/雨棚所在边，而不是一律用最长墙中点。"""
    n = len(poly)
    if n < 2:
        return 0
    mid = getattr(b, "entrance_edge_mid", None)
    if mid is not None:
        mid = np.asarray(mid, np.float64).reshape(2)
        best, bi = 1e9, None
        for i in range(n):
            a, c = poly[i], poly[(i + 1) % n]
            t = c - a
            ln = float(np.linalg.norm(t))
            if ln < 1e-6:
                continue
            u = t / ln
            s = float(np.clip(np.dot(mid - a, u), 0.0, ln))
            dist = float(np.linalg.norm(mid - (a + u * s)))
            if dist < best:
                best, bi = dist, i
        if bi is not None and best < 1.6:
            return int(bi)
    idx = getattr(b, "entrance_edge_index", None)
    if idx is not None:
        try:
            i = int(idx)
            if 0 <= i < n:
                return i
        except Exception:
            pass
    recess = _recess_back_edge_indices(poly, min_len=1.5)
    if recess:
        return max(recess, key=lambda i: edge_len[i] if i < len(edge_len) else 0.0)
    return int(np.argmax(edge_len)) if edge_len else 0


def _add_shed_door(mb: _DetailMesh, b, opt: DetailOptions, poly) -> None:
    """棚屋：只在封闭长墙上放一扇简单门。"""
    p = _ccw(poly)
    n = len(p)
    if n < 3:
        return
    skip = set(int(i) for i in (getattr(b, "skip_wall_edges", None) or []))
    open_i = set(int(i) for i in (getattr(b, "open_edge_indices", None) or []))
    skip |= open_i
    edge_len = [float(np.linalg.norm(p[(k + 1) % n] - p[k])) for k in range(n)]
    cand = [i for i in range(n) if i not in skip and edge_len[i] >= 2.0]
    if not cand:
        return
    i = max(cand, key=lambda k: edge_len[k])
    a = p[i]
    c = p[(i + 1) % n]
    ex3 = np.array([c[0] - a[0], 0.0, c[1] - a[1]], np.float64)
    length = float(np.linalg.norm(ex3))
    if length < 2.0:
        return
    ex = ex3 / length
    ez = np.array([ex[2], 0.0, -ex[0]], np.float64)
    base = np.array([a[0] + ex[0] * (length * 0.5),
                     float(b.ground_y) + 0.04,
                     a[1] + ex[2] * (length * 0.5)], np.float64)
    _door(mb, base, ex, ez, opt)


def _shed_blocks_window(sheds, base, ex, width):
    """沿窗台宽度检查局部棚顶高度，保留棚顶上方的外窗。"""
    from .lod_buildings import _gable_roof_y, _roof_y, cv2

    if not sheds:
        return False
    # 窗台左右各比玻璃宽 12 cm（见 _window）。
    half = width / 2 + .12
    offsets = np.linspace(-half, half, 2 * int(np.ceil(half / .15)) + 1)
    samples = base[[0, 2]] + offsets[:, None] * ex[[0, 2]]
    for shed in sheds:
        # 足迹栅格宽 35 cm，会把紧邻棚边的窗误判为遮挡。
        ring = np.ascontiguousarray(shed.footprint_xz, np.float32)
        inside = [cv2.pointPolygonTest(ring, (float(x), float(z)), True) >= -.001
                  for x, z in samples]
        planes = shed.roof_planes
        height_at = (_gable_roof_y if shed.roof_style == "gable" and len(planes) >= 2
                     else _roof_y)
        ceiling = shed.roof_y_max if shed.roof_y_max > shed.eaves_y else None
        for x, z in samples[inside]:
            top = height_at(planes, x, z, shed.eaves_y, ceiling)
            if base[1] <= top + .1:
                return True
    return False


def _add_building(mb: _DetailMesh, b, opt: DetailOptions,
                  sheds: list | None = None,
                  _detect_boxes: dict | None = None) -> None:
    from .lod_buildings import _roof_y

    poly = _ccw(b.footprint_xz)
    n = len(poly)
    if n < 4:
        return
    ground = float(b.ground_y)
    eaves = float(b.eaves_y)
    wall_h = eaves - ground
    kind = str(getattr(b, "kind", "building") or "building")
    if kind in ("canopy", "door_head"):
        # 大门头/小门头都不套主楼窗格、墙裙、女儿墙
        return
    if kind == "shed":
        # 棚屋不做主楼那套窗格/墙裙/楼层线/女儿墙；封闭墙上可以有一扇简单门
        _add_shed_door(mb, b, opt, poly)
        return
    if wall_h < opt.min_wall_height:
        return

    n_floors = int(np.floor(wall_h / opt.floor_height + 0.5))
    n_floors = max(1, min(n_floors, 8))
    floor_h = wall_h / float(n_floors)

    style = str(getattr(b, "roof_style", "") or "flat")
    if style == "flat":
        roof_y = [float(eaves)] * n
    else:
        roof_y = [_roof_y(b.roof_planes, float(poly[i, 0]), float(poly[i, 1]),
                          b.eaves_y, b.roof_y_max) for i in range(n)]
    ey = np.array([0.0, 1.0, 0.0])
    edge_len = [float(np.linalg.norm(poly[(k + 1) % n] - poly[k])) for k in range(n)]
    longest_i = int(np.argmax(edge_len)) if edge_len else -1
    door_i = _entrance_edge_index(poly, b, edge_len) if opt.building_demo_doors else -1
    door_map = getattr(opt, "door_boxes", None) or {}
    cand_map = getattr(opt, "door_candidates", None) or {}
    # 门不再“整栋一扇”：把 key 预先映射到本栋每条边，一条边可挂多扇
    _auto_by_edge: dict[int, list] = {}
    _cand_by_edge: dict[int, list] = {}
    for _i in range(n):
        _pa, _pc = poly[_i], poly[(_i + 1) % n]
        _pmx, _pmz = (_pa[0] + _pc[0]) * 0.5, (_pa[1] + _pc[1]) * 0.5
        _pL = float(np.linalg.norm(_pc - _pa))
        _pymin = min(float(roof_y[_i]), float(roof_y[(_i + 1) % n]))
        for _src, _dst in ((door_map, _auto_by_edge),
                           (cand_map, _cand_by_edge)):
            _bd, _bk = 9e9, None
            for _k in _src:
                try:
                    _kx, _kz = (float(t) for t in str(_k).split(","))
                except Exception:
                    continue
                _d = ((_kx - _pmx) ** 2 + (_kz - _pmz) ** 2) ** 0.5
                if _d < _bd:
                    _bd, _bk = _d, _k
            if _bk is None or _bd > 0.8:
                continue
            # 只收放得下的：宽度够、不贴墙端、门高在可用墙高内
            _ok = []
            for _one in (_src[_bk] or []):
                try:
                    _u, _y, _w, _h = (float(v) for v in _one[:4])
                except Exception:
                    continue
                if _w <= 0.3 or _h <= 0.3:
                    continue
                if _u < _w * 0.5 + 0.15 or _u > _pL - _w * 0.5 - 0.15:
                    continue
                if _pymin - ground - 0.25 < 1.5:
                    continue
                _ok.append(_one)
            if _ok:
                _dst[_i] = _ok if _dst is _auto_by_edge else _merge_door_candidates(_ok)
    _has_any_door = bool(_auto_by_edge) or bool(_cand_by_edge)
    skip_eaves = bool(opt.skip_eaves or getattr(b, "has_eaves", False))
    skip_parapet = bool(opt.skip_parapet or getattr(b, "has_parapet", False))

    for i in range(n):
        j = (i + 1) % n
        a = poly[i]
        c = poly[j]
        ex3 = np.array([c[0] - a[0], 0.0, c[1] - a[1]], np.float64)
        length = float(np.linalg.norm(ex3))
        if length < 0.35:
            continue
        ex = ex3 / length
        # CCW 足迹的右手侧即外侧
        ez = np.array([ex[2], 0.0, -ex[0]], np.float64)
        ya = float(roof_y[i])
        yc = float(roof_y[j])

        def P(u: float, y: float, d: float = 0.0):
            return np.array([a[0] + ex[0] * u + ez[0] * d, y,
                             a[1] + ex[2] * u + ez[2] * d], np.float64)

        # 这条边的门：优先照片门（auto_kept），没有再按候选框摆示意门；
        # 一条边可以有多扇，摆过之后不再叠加中点示意门。
        _placed_door_uv: list[tuple[float, float]] = []
        _placed_any_door = False
        _edge_lists = [(_auto_by_edge.get(i) or []), (_cand_by_edge.get(i) or [])]
        for _li, _lst in enumerate(_edge_lists):
            if _li == 1 and _placed_any_door:
                break                    # 已有照片门，不再叠示意门
            for _one in _lst:
                try:
                    _du, _dy, _dw, _dh = (float(v) for v in _one[:4])
                except Exception:
                    continue
                if _dw <= 0.3 or _dh <= 0.3:
                    continue
                if _du < _dw * 0.5 + 0.15 or _du > length - _dw * 0.5 - 0.15:
                    continue
                _hmax = min(float(ya), float(yc)) - ground - 0.25
                if _hmax < 1.5:
                    continue
                _dh = max(1.5, min(_dh, _hmax))
                # 候选通道里比单樘上限宽的门（整樘折叠/伸缩门）按检出宽画，
                # 封顶 6.0 m；auto_kept 与普通候选仍是单樘 3.0 m
                _wmax = 6.0 if (_li == 1 and _dw > 3.0) else 3.0
                _door(mb, P(_du, ground + 0.04, 0.0), ex, ez, opt,
                      h=_dh, w=_dw, w_max=_wmax)
                _placed_any_door = True
                _placed_door_uv.append((_du, _dw))

        # 墙裙
        ph = min(opt.plinth_height, wall_h * 0.3)
        if ph > 0.15:
            pd = 0.03
            mb.quad([P(0, ground, pd), P(length, ground, pd),
                     P(length, ground + ph, pd), P(0, ground + ph, pd)],
                    "plinth", outward=ez)
            mb.quad([P(0, ground + ph, 0), P(length, ground + ph, 0),
                     P(length, ground + ph, pd), P(0, ground + ph, pd)],
                    "plinth", outward=ey)

        # 楼层线：每层交界一道浅挑檐
        for k in range(1, n_floors):
            y = ground + k * floor_h
            hh = min(opt.ledge_height, floor_h * 0.12)
            dd = opt.ledge_depth
            mb.quad([P(0, y - hh * 0.5, dd), P(length, y - hh * 0.5, dd),
                     P(length, y + hh * 0.5, dd), P(0, y + hh * 0.5, dd)],
                    "ledge", outward=ez)
            mb.quad([P(0, y + hh * 0.5, 0), P(length, y + hh * 0.5, 0),
                     P(length, y + hh * 0.5, dd), P(0, y + hh * 0.5, dd)],
                    "ledge", outward=ey)
            mb.quad([P(0, y - hh * 0.5, 0), P(length, y - hh * 0.5, 0),
                     P(length, y - hh * 0.5, dd), P(0, y - hh * 0.5, dd)],
                    "ledge", outward=-ey)

        # 檐口：主网格已做闭合挑檐时不再叠一层
        if (not skip_eaves) and opt.cornice_depth > 0.0:
            dd = opt.cornice_depth
            drop = opt.cornice_drop
            mb.quad([P(0, ya - drop, dd), P(length, yc - drop, dd),
                     P(length, yc - 0.02, dd), P(0, ya - 0.02, dd)],
                    "trim", outward=ez)
            mb.quad([P(0, ya - drop, 0), P(length, yc - drop, 0),
                     P(length, yc - drop, dd), P(0, ya - drop, dd)],
                    "trim", outward=-ey)
            mb.quad([P(0, ya - 0.02, 0), P(length, yc - 0.02, 0),
                     P(length, yc - 0.02, dd), P(0, ya - 0.02, dd)],
                    "trim", outward=ey)

        # 女儿墙：主体已带厚度女儿墙时不再叠一层
        if (not skip_parapet) and opt.parapet_height > 0.05:
            ph2 = opt.parapet_height
            t = opt.parapet_thickness
            mb.quad([P(0, ya, 0), P(length, yc, 0),
                     P(length, yc + ph2, 0), P(0, ya + ph2, 0)],
                    "parapet", outward=ez)
            mb.quad([P(0, ya + ph2, 0), P(length, yc + ph2, 0),
                     P(length, yc + ph2, -t), P(0, ya + ph2, -t)],
                    "parapet", outward=ey)
            mb.quad([P(0, ya + ph2, -t), P(length, yc + ph2, -t),
                     P(length, yc + 0.02, -t), P(0, ya + 0.02, -t)],
                    "parapet", outward=-ez)

        # 窗：只放在足够长的墙上
        if length < opt.min_edge_length:
            continue
        margin = max(0.55, opt.window_width * 0.5 + 0.35)
        usable = length - 2.0 * margin
        if usable < max(0.7, opt.window_width * 0.7):
            continue
        # 有检测框就按检测位置摆窗，不再用等距网格
        _boxes = []
        if _detect_boxes:
            try:
                # 中点最近匹配（避免绕向/取整差异导致 key 对不上）
                _mx = (a[0] + c[0]) * 0.5
                _mz = (a[1] + c[1]) * 0.5
                _bd, _bk = 9e9, None
                for _k in _detect_boxes:
                    _kx, _kz = (float(t) for t in str(_k).split(","))
                    _d = ((_kx - _mx) ** 2 + (_kz - _mz) ** 2) ** 0.5
                    if _d < _bd:
                        _bd, _bk = _d, _k
                if _bk is not None and _bd <= 0.8:
                    _boxes = list(_detect_boxes[_bk] or [])
            except Exception:
                _boxes = []
        if _detect_boxes is not None and (not _boxes) and \
                not bool(getattr(opt, "window_grid_fallback", True)):
            # 不开回退：检不到就不摆窗
            if (not _has_any_door) and i == door_i and length >= 2.4:
                _door(mb, P(length * 0.5, ground + 0.04, 0.0), ex, ez, opt)
            continue
        if _boxes:
            # 这面墙有照片检出的窗：按真实位置摆（不再用等距网格）
            for (_bu, _by, _bw, _bh) in _boxes:
                # 注意不要用 yc：它在本函数里是屋面高度
                clearance = _bw / 2 + opt.frame_width if getattr(b, "measured_steps", False) else margin
                if _bu < clearance or _bu > length - clearance:
                    continue
                _ytop = ya + (yc - ya) * (_bu / length)
                _yw = min(ground + _by, _ytop - 0.25)
                if _yw + _bh * 0.5 > eaves - 0.15:
                    continue
                if (_yw - _bh * 0.5) < ground + 2.2 and any(
                        abs(_bu - _pu) < _pw * 0.5 + 0.55
                        for _pu, _pw in _placed_door_uv):
                    continue          # 与门同一位置的窗不重复摆
                _base = P(_bu, _yw - _bh * 0.5, 0.0)
                if _shed_blocks_window(sheds, _base, ex, _bw):
                    continue
                _window(mb, _base, ex, ez, opt, _bh, w=_bw)
            # 入口门放在窗口跳过的后面，别被 continue 吃掉
            if (not _has_any_door) and i == door_i and length >= 2.4:
                _door(mb, P(length * 0.5, ground + 0.04, 0.0), ex, ez, opt)
            continue
        nwin = int(np.floor(usable / opt.bay_width + 0.5))
        nwin = max(1, min(nwin, opt.max_windows_per_edge))
        pitch = usable / float(nwin)
        for k in range(n_floors):
            y0 = ground + k * floor_h + opt.sill_height
            for wi in range(nwin):
                u = margin + (wi + 0.5) * pitch
                if k == 0 and (
                        ((not _has_any_door) and i == door_i
                         and abs(u - length * 0.5) < 1.55)
                        or any(abs(u - _pu) < _pw * 0.5 + 0.55
                               for _pu, _pw in _placed_door_uv)):
                    continue
                ytop = ya + (yc - ya) * (u / length)
                wh = min(opt.window_height, ytop - 0.30 - y0)
                if wh < 0.7:
                    continue
                base = P(u, y0, 0.0)
                if _shed_blocks_window(sheds, base, ex, opt.window_width):
                    continue
                _window(mb, base, ex, ez, opt, wh)

        # 入口：对准凹廊/雨棚所在边；没有凹廊时才退回最长墙
        if (not _has_any_door) and i == door_i and length >= 2.4:
            _door(mb, P(length * 0.5, ground + 0.04, 0.0), ex, ez, opt)


def build_detail_mesh(buildings, options: DetailOptions | None = None, *, face_owners=None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 detail 的 V,F,face_types；失败/无细节时返回空数组。"""
    opt = options or DetailOptions()
    mb = _DetailMesh()
    sheds = [
        b for b in buildings
        if str(getattr(b, "kind", "")) == "shed" and getattr(b, "footprint_xz", None) is not None
    ]
    for bi, b in enumerate(buildings):
        start = len(mb.faces)
        try:
            _add_building(mb, b, opt, sheds=sheds,
                          _detect_boxes=getattr(opt, "window_boxes", None))
        except Exception:
            continue
        finally:
            if face_owners is not None:
                face_owners.extend([bi] * (len(mb.faces) - start))
    if not mb.faces:
        return (np.zeros((0, 3), np.float64), np.zeros((0, 3), np.int32),
                np.zeros((0,), dtype=object))
    return (np.asarray(mb.verts, np.float64), np.asarray(mb.faces, np.int32),
            np.asarray(mb.types, dtype=object))


def _material_color(typ: str) -> np.ndarray:
    from .lod_buildings import STANDARD_FACE_COLORS

    if typ in DETAIL_FACE_COLORS:
        return DETAIL_FACE_COLORS[typ]
    return STANDARD_FACE_COLORS.get(typ, STANDARD_FACE_COLORS["wall"])


def write_grouped_obj(path, V, F, face_types, mtl_name: str | None = None, *, palette=None,
                      industrial=False) -> tuple:
    """按面类型写 OBJ + MTL，Blender/MeshLab 打开后直接带材质分组。"""
    from pathlib import Path

    path = Path(path)
    mtl_path = path.with_suffix(".mtl")
    mtl_ref = mtl_name or mtl_path.name
    types = [str(t) for t in np.asarray(face_types, dtype=object)]
    order = ["wall", "roof", "shed_roof", "ground", "pavement", "grass",
             "plinth", "ledge", "trim", "fascia", "soffit",
             "parapet", "canopy", "glass", "door"]
    seen = [t for t in order if t in set(types)]
    seen += sorted(set(types) - set(seen))

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Orbit3D LOD2.5 building mesh\n")
        f.write(f"mtllib {mtl_ref}\n")
        f.write("o lod2_detail\n")
        for v in np.asarray(V, np.float64):
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for typ in seen:
            ids = np.nonzero(np.asarray(types, dtype=object) == typ)[0]
            if len(ids) == 0:
                continue
            f.write(f"usemtl {typ}\n")
            for fi in ids:
                t = F[fi]
                f.write(f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}\n")

    with open(mtl_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Orbit3D LOD2.5 materials\n")
        for typ in seen:
            base = typ.split("_b", 1)[0]
            color = palette[typ] if palette is not None and typ in palette else _material_color(base)
            c = np.asarray(color, np.float64) / 255.0
            f.write(f"newmtl {typ}\n")
            f.write(f"Ka {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
            f.write(f"Kd {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
            if industrial and base in {"glass", "trim", "door", "canopy", "roof"}:
                # Opaque glazing and satin metal. No UV maps or baked highlights.
                specular, exponent = {"glass": (.32, 72), "trim": (.14, 30),
                                      "door": (.035, 8), "canopy": (.10, 22),
                                      "roof": (.09, 18)}[base]
                f.write(f"Ks {specular} {specular} {specular}\nNs {exponent}\nillum 2\nd 1.0\n")
            elif base == "glass":
                f.write("Ks 0.55 0.62 0.70\nNs 80\nillum 2\nd 1.0\n")
            elif base == "roof":
                f.write("Ks 0.06 0.06 0.06\nNs 12\nillum 2\nd 1.0\n")
            elif base == "shed_roof":
                f.write("Ks 0.18 0.12 0.08\nNs 28\nillum 2\nd 1.0\n")
            else:
                f.write("Ks 0.04 0.04 0.04\nNs 8\nillum 2\nd 1.0\n")
            f.write("\n")
    return path, mtl_path
