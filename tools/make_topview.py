# -*- coding: utf-8 -*-
"""把点云顶视图（含 1 m/5 m 坐标网格）画成 PNG，供人工标定墙线坐标。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

def main() -> int:
    cloud = Path(sys.argv[1])
    out = Path(sys.argv[2])
    d = np.load(cloud)
    pts = np.asarray(d["points"], np.float64)
    cols = np.asarray(d["colors"], np.uint8) if "colors" in d.files else None
    x, z = pts[:, 0], pts[:, 2]
    y = pts[:, 1]
    keep = (y >= np.percentile(y, 1)) & (y <= np.percentile(y, 99))
    x, z = x[keep], z[keep]
    cols = cols[keep] if cols is not None else None
    res = 0.05
    x0, x1 = np.floor(x.min()) - 1, np.ceil(x.max()) + 1
    z0, z1 = np.floor(z.min()) - 1, np.ceil(z.max()) + 1
    nx, nz = int((x1 - x0) / res) + 1, int((z1 - z0) / res) + 1
    ix = ((x - x0) / res).astype(int)
    iz = ((z - z0) / res).astype(int)
    img = np.full((nz, nx, 3), 255, np.uint8)
    if cols is not None:
        acc = np.zeros((nz, nx, 3)); cnt = np.zeros((nz, nx))
        np.add.at(acc, (iz, ix), cols.astype(np.float64))
        np.add.at(cnt, (iz, ix), 1)
        m = cnt > 0
        img[m] = np.clip(acc[m] / cnt[m][:, None], 0, 255).astype(np.uint8)
    else:
        img[iz, ix] = 60
    # 网格：1 m 淡线，5 m 深线
    for gx in range(int(np.ceil(x0)), int(np.floor(x1)) + 1):
        c = int((gx - x0) / res)
        col = (200, 200, 200) if gx % 5 else (120, 120, 120)
        img[:, max(0, c - 0):c + 2] = np.where(np.array(col, np.uint8), col, col)
    for gz in range(int(np.ceil(z0)), int(np.floor(z1)) + 1):
        r = int((gz - z0) / res)
        col = (200, 200, 200) if gz % 5 else (120, 120, 120)
        img[r:r + 2, :] = col
    # 网格坐标写在图上？用 PIL 画刻度
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).transpose(Image.FLIP_TOP_BOTTOM)
    dr = ImageDraw.Draw(im)
    W, H = im.size
    for gx in range(int(np.ceil(x0)), int(np.floor(x1)) + 1):
        if gx % 5: continue
        c = int((gx - x0) / res)
        dr.line([(c, 0), (c, H)], fill=(90, 90, 90), width=1)
        dr.text((c + 2, 2), f"x={gx}", fill=(200, 0, 0))
    for gz in range(int(np.ceil(z0)), int(np.floor(z1)) + 1):
        if gz % 5: continue
        r = int((gz - z0) / res)
        dr.line([(0, r), (W, r)], fill=(90, 90, 90), width=1)
        dr.text((2, r + 1), f"z={gz}", fill=(0, 0, 200))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print(f"saved {out} size={im.size} x {x0}..{x1} z {z0}..{z1}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
