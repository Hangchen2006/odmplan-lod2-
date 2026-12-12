# -*- coding: utf-8 -*-
"""并排渲染两个成果，用于目视对比（同一相机 / 同一取景）。

用法：
  python tools/compare_runs.py --a output/<旧> --b output/<新> --out side.png \
      --az 205 --el 8 [--crop x0,y0,x1,y1]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.preview_mesh import render  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--az", type=float, default=205.0)
    ap.add_argument("--el", type=float, default=8.0)
    ap.add_argument("--size", type=int, default=1100)
    ap.add_argument("--crop", default="", help="x0,y0,x1,y1，像素裁剪后再并排")
    args = ap.parse_args()

    import cv2
    ra, rb = Path(args.a).resolve(), Path(args.b).resolve()
    da = np.load(ra / "viewer_data.npz", allow_pickle=True)
    db = np.load(rb / "viewer_data.npz", allow_pickle=True)
    frame = da["mesh_vertices"]
    ia = render(da["mesh_vertices"], da["mesh_triangles"], da["mesh_colors"],
                az=args.az, el=args.el, size=args.size, frame_from=frame)
    ib = render(db["mesh_vertices"], db["mesh_triangles"], db["mesh_colors"],
                az=args.az, el=args.el, size=args.size, frame_from=frame)

    def _lab(img, text):
        out = cv2.copyMakeBorder(img, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 24))
        cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 220, 255), 2, cv2.LINE_AA)
        return out

    ia, ib = _lab(ia, "A: " + ra.name), _lab(ib, "B: " + rb.name)
    side = np.hstack([ia, np.full((ia.shape[0], 8, 3), 60, np.uint8), ib])
    if args.crop:
        x0, y0, x1, y1 = (int(v) for v in args.crop.split(","))
        side = side[max(0, y0):y1, max(0, x0):x1]
    cv2.imwrite(args.out, side)
    print(args.out, side.shape, f"mean={side.mean():.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
