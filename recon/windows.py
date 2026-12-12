# -*- coding: utf-8 -*-
"""立面窗洞检测：把每面墙按 (u, y) 展开成图，用“暗色玻璃 + 内凹”找窗。

结果按“墙边中点坐标”索引，供 lod_detail 在布窗时直接采用，替代等距网格。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:                                     # pragma: no cover
    cv2 = None


def edge_key(a, b) -> str:
    """墙边中点坐标做 key（0.1 m 取整），保证建窗时能对回同一面墙。"""
    m = (np.asarray(a, float) + np.asarray(b, float)) * 0.5
    return f"{round(float(m[0]), 1):.1f},{round(float(m[1]), 1):.1f}"


def detect_boxes(pts: np.ndarray, colors: np.ndarray | None, a, b,
                 ground_y: float, eaves_y: float,
                 res: float = 0.05) -> list[tuple[float, float, float, float]]:
    """返回该面墙的窗框列表：[(u_center, y_center, width, height), ...]。"""
    if cv2 is None or len(pts) < 500:
        return []
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    t = b - a
    L = float(np.linalg.norm(t))
    if L < 2.0:
        return []
    u = t / L
    n = np.array([-u[1], u[0]])
    rel = pts[:, [0, 2]] - a
    s = rel @ u
    dp = rel @ n
    m = ((s > 0.10) & (s < L - 0.10) & (dp > -0.25) & (dp < 0.9)
         & (pts[:, 1] > ground_y + 0.30) & (pts[:, 1] < eaves_y - 0.10))
    if int(m.sum()) < 300:
        return []
    sub = pts[m]
    col = (np.asarray(colors, np.uint8)[m] if colors is not None
           else np.full((len(sub), 3), 128, np.uint8))
    bright = col.mean(axis=1)
    su, sy = s[m], sub[:, 1]
    nu = max(10, int(L / res))
    nv = max(10, int((eaves_y - ground_y) / res))
    ui = np.clip((su / res).astype(int), 0, nu - 1)
    vi = np.clip(((sy - ground_y) / res).astype(int), 0, nv - 1)
    acc = np.zeros((nv, nu, 3))
    cnt = np.zeros((nv, nu))
    np.add.at(acc, (vi, ui), col.astype(float))
    np.add.at(cnt, (vi, ui), 1)
    ok = cnt > 0
    img = np.zeros((nv, nu, 3), np.uint8)
    img[ok] = np.clip(acc[ok] / cnt[ok][:, None], 0, 255).astype(np.uint8)
    med = float(np.median(bright))
    dark = ((img.mean(axis=2) < med - 28) & ok).astype(np.uint8) * 255
    dark[:, :int(0.5 / res)] = 0
    dark[:, -int(0.5 / res):] = 0
    dark[:int(0.9 / res), :] = 0
    dark[-int(0.35 / res):, :] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nlab, _lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = []
    for k in range(1, nlab):
        x, y, w, h, ar = st[k]
        wm, hm = w * res, h * res
        if not (0.55 <= wm <= 2.4 and 0.7 <= hm <= 2.0):
            continue
        if ar < 100:
            continue
        out.append(((x + w / 2) * res, (y + h / 2) * res, wm, hm))
    out.sort(key=lambda r: (round(r[1], 1), r[0]))
    return out


def detect_footprint(pts: np.ndarray, colors: np.ndarray | None, ring,
                     ground_y: float, eaves_y: float,
                     min_len: float = 2.6) -> dict:
    """对一圈足迹的每条边做检测，返回 {edge_key: [boxes]}。"""
    ring = np.asarray(ring, float)
    res = {}
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        if float(np.linalg.norm(b - a)) < min_len:
            continue
        boxes = detect_boxes(pts, colors, a, b, ground_y, eaves_y)
        if boxes:
            res[edge_key(a, b)] = boxes
    return res
