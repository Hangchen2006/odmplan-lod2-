# -*- coding: utf-8 -*-
"""立面窗洞检测：按墙线展开 (u,y)，用“内凹深度 + 暗度 + 窗框亮边”找窗。

输出：每面墙的检测框，以及一张立面展开图（检测框画在原图上）。
"""
from __future__ import annotations
import argparse
import numpy as np
import cv2
from pathlib import Path

FP = [(-11.08,6.29),(-11.05,-1.16),(-5.95,-1.19),(-5.89,-2.45),(-1.07,-2.48),(-0.95,-3.68),
      (4.29,-3.77),(4.32,-2.45),(9.38,-2.57),(9.41,-1.34),(15.25,-1.37),(15.25,6.17),
      (4.11,6.29),(4.02,7.43),(-0.74,7.47),(-0.71,6.32)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", default=r"output/医务室整区_densev3_20261126_195535/dense.npz")
    ap.add_argument("--out", default=r"output/_annotate/facades.png")
    ap.add_argument("--min-len", type=float, default=3.0)
    args = ap.parse_args()

    d = np.load(args.cloud)
    P = np.asarray(d["points"], np.float64)
    C = np.asarray(d["colors"], np.uint8) if "colors" in d.files else None
    if C is None:
        C = np.full((len(P), 3), 128, np.uint8)
    bright = C.mean(axis=1)
    poly = np.asarray(FP, np.float64)
    cen = poly.mean(axis=0)
    gy = -6.25
    eve = 0.71

    tiles = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        t = b - a
        L = float(np.linalg.norm(t))
        if L < args.min_len:
            continue
        u = t / L
        n = np.array([-u[1], u[0]])
        if np.dot(n, (a + b) * 0.5 - cen) < 0:
            n = -n                     # 朝外
        rel = P[:, [0, 2]] - a
        s = rel @ u
        dperp = rel @ n
        m = (s > 0.15) & (s < L - 0.15) & (np.abs(dperp) < 1.2) & \
            (P[:, 1] > gy + 0.25) & (P[:, 1] < eve - 0.05)
        if m.sum() < 200:
            continue
        su, sy, sd, sb = s[m], P[m, 1], dperp[m], bright[m]
        # 栅格：0.08 m
        res = 0.08
        nu = max(8, int(L / res)); nv = max(8, int((eve - gy) / res))
        ui = np.clip((su / res).astype(int), 0, nu - 1)
        vi = np.clip(((sy - gy) / res).astype(int), 0, nv - 1)
        img = np.zeros((nv, nu, 3), np.uint8)
        acc = np.zeros((nv, nu, 3)); cnt = np.zeros((nv, nu))
        np.add.at(acc, (vi, ui), C[m].astype(float)); np.add.at(cnt, (vi, ui), 1)
        ok = cnt > 0
        img[ok] = np.clip(acc[ok] / cnt[ok][:, None], 0, 255).astype(np.uint8)
        # 暗度掩膜（窗玻璃）：亮度低于该面中位数 - 18
        med = float(np.median(bright[m]))
        dark = (img.mean(axis=2) < med - 18) & ok
        mask = (dark.astype(np.uint8) * 255)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nlab, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        boxes = []
        for k in range(1, nlab):
            x, y, w, h, ar = st[k]
            wm, hm = w * res, h * res
            if not (0.45 <= wm <= 3.2 and 0.55 <= hm <= 2.6):
                continue
            if ar < 30:
                continue
            boxes.append((round(x * res, 2), round(y * res, 2), round(wm, 2), round(hm, 2)))
        # 画图
        vis = img.copy()
        for (u0, y0, wm, hm) in boxes:
            cv2.rectangle(vis, (int(u0 / res), int(y0 / res)),
                          (int((u0 + wm) / res), int((y0 + hm) / res)), (0, 0, 255), 1)
        vis = cv2.resize(vis, (int(nu * 2.2), int(nv * 2.2)), interpolation=cv2.INTER_NEAREST)
        cv2.putText(vis, f"edge {i}  L={L:.1f}m  windows={len(boxes)}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        tiles.append(vis)
        print(f"edge {i:2d} L={L:5.2f} 检出 {len(boxes)} 窗：{boxes}")
    # 拼接
    if tiles:
        h = max(t.shape[0] for t in tiles)
        w = sum(t.shape[1] for t in tiles) + 8 * (len(tiles) - 1)
        sheet = np.full((h, w, 3), 255, np.uint8)
        x = 0
        for t in tiles:
            sheet[:t.shape[0], x:x + t.shape[1]] = t
            x += t.shape[1] + 8
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out, sheet)
        print("saved", args.out, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
