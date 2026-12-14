# -*- coding: utf-8 -*-
"""软件光栅预览：不依赖 OpenGL，直接把 viewer_data.npz 的网格渲成一张 PNG。

用途：改完立面细节后，不需要开 GUI 也能看一眼窗的位置/数量对不对，
以及“这一帧不是纯黑”。

用法：
  python tools/preview_mesh.py --run output/<成果目录> --out preview.png \
      [--az 35] [--el 18] [--size 1200]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def render(V, T, C, az=35.0, el=18.0, size=1200, fov=38.0, bg=(24, 26, 30),
           frame_from=None, perspective_depth=False):
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    C = np.asarray(C, np.float64) if C is not None and len(C) else np.full((len(V), 3), 200.0)
    F = np.asarray(frame_from if frame_from is not None else V, np.float64)
    ctr = (F.min(0) + F.max(0)) * 0.5
    rad = float(np.linalg.norm(F.max(0) - F.min(0))) * 0.5
    dist = rad / np.tan(np.deg2rad(fov) * 0.5) * 1.05

    a, e = np.deg2rad(az), np.deg2rad(el)
    eye = ctr + dist * np.array([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
    fwd = ctr - eye
    fwd /= np.linalg.norm(fwd)
    up0 = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up0)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    rel = V - eye
    zc = rel @ fwd
    f = (size * 0.5) / np.tan(np.deg2rad(fov) * 0.5)
    sx = size * 0.5 + (rel @ right) / np.maximum(zc, 1e-6) * f
    sy = size * 0.5 - (rel @ up) / np.maximum(zc, 1e-6) * f

    img = np.zeros((size, size, 3), np.uint8)
    img[:, :] = bg
    depth = np.full((size, size), np.inf)
    tri = T
    vz = zc[tri]
    ok = np.all(vz > 1e-3, axis=1)
    tri = tri[ok]
    order = np.argsort(-np.abs(zc[tri].mean(1)))     # 远的先画
    tri = tri[order]

    px = np.stack([sx[tri], sy[tri]], axis=2)         # (n,3,2)
    col = C[tri].mean(1).astype(np.uint8)            # 面平均色
    for i in range(len(tri)):
        p = px[i]
        x0 = max(0, int(np.floor(p[:, 0].min())))
        x1 = min(size - 1, int(np.ceil(p[:, 0].max())))
        y0 = max(0, int(np.floor(p[:, 1].min())))
        y1 = min(size - 1, int(np.ceil(p[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1)
        ys = np.arange(y0, y1 + 1)
        if not len(xs) or not len(ys):
            continue
        X, Y = np.meshgrid(xs, ys)
        d = ((p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0])
             + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1]))
        if abs(d) < 1e-9:
            continue
        w0 = ((p[1, 1] - p[2, 1]) * (X - p[2, 0]) + (p[2, 0] - p[1, 0]) * (Y - p[2, 1])) / d
        w1 = ((p[2, 1] - p[0, 1]) * (X - p[2, 0]) + (p[0, 0] - p[2, 0]) * (Y - p[2, 1])) / d
        w2 = 1.0 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        if perspective_depth:
            # Screen-space barycentric coordinates interpolate inverse camera depth.
            z = 1.0 / (w0 / zc[tri[i, 0]] + w1 / zc[tri[i, 1]] + w2 / zc[tri[i, 2]])
        else:
            z = w0 * zc[tri[i, 0]] + w1 * zc[tri[i, 1]] + w2 * zc[tri[i, 2]]
        sub = depth[y0:y1 + 1, x0:x1 + 1]
        hit = m & (z < sub)
        if not hit.any():
            continue
        sub[hit] = z[hit]
        img[y0:y1 + 1, x0:x1 + 1][hit] = col[i]
    return img[:, :, ::-1]          # viewer_data 是 RGB，保存给 cv2 要 BGR


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--az", type=float, default=35.0)
    ap.add_argument("--el", type=float, default=18.0)
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--ref", default="", help="用另一个成果的 viewer_data 定相机取景")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    d = np.load(run / "viewer_data.npz", allow_pickle=True)
    V = d["mesh_vertices"]
    T = d["mesh_triangles"]
    C = d["mesh_colors"] if "mesh_colors" in d.files else None
    refV = None
    if args.ref:
        dr = np.load(Path(args.ref).resolve() / "viewer_data.npz", allow_pickle=True)
        refV = dr["mesh_vertices"]
    img = render(V, T, C, az=args.az, el=args.el, size=args.size,
                 frame_from=refV)
    out = Path(args.out) if args.out else run / "preview.png"
    import cv2
    cv2.imwrite(str(out), img)
    print(f"{out}  mean={img.mean():.1f}  colors={len(np.unique(img.reshape(-1,3),axis=0))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
