# -*- coding: utf-8 -*-
"""把照片检窗接到「已有 LOD2 网格」上做一次试跑：只整流+检窗+把窗框画回立面图，
不重建网格。用于目视核对映射是否正确。

用法：
  python tools/photo_windows_try.py --viewer <viewer_data.npz> --cameras <dense_cameras.json> \
      --images <照片目录> --out output/windet_try_<时间戳>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--px-per-m", type=float, default=40.0)
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--max-walls", type=int, default=6)
    ap.add_argument("--footprint", default="", help="x,z;x,z;... 直接用这圈足迹当一栋楼")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "tools"))
    from recon import photo_windows as pw
    from recon.config import Settings
    from facade_rectify_probe import _wall_rects

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tiles_dir = out / "tiles"

    img_dir = Path(args.images)
    if not img_dir.exists():
        cands = [d for d in Path(args.images).parent.iterdir()
                 if d.is_dir() and any(d.glob("*.JPG"))]
        img_dir = cands[0]
    print("images =", img_dir.name)

    d = np.load(args.viewer)
    V = np.asarray(d["mesh_vertices"], np.float64)
    T = np.asarray(d["mesh_triangles"], np.int64)
    cams = json.loads(Path(args.cameras).read_text(encoding="utf-8"))

    rects = _wall_rects(V, T)[:args.max_walls]
    # 把每面墙包成一个 building 对象，走真实的 detect_for_buildings 路径
    walls = None
    buildings = []
    if args.footprint:
        ring = np.array([[float(u), float(v)] for u, v in
                         (tok.split(",") for tok in args.footprint.split(";"))])
        buildings = [SimpleNamespace(kind="building", footprint_xz=ring,
                                     ground_y=float(V[:, 1].min()),
                                     eaves_y=float(np.percentile(V[:, 1], 99.9)))]
    else:
        walls = [(np.asarray(a, float), np.asarray(b, float), float(y0), float(y1))
                 for (a, b, y0, y1, _ar) in rects]
    sfm = SimpleNamespace(image_dir=img_dir, cameras=cams)
    dense = SimpleNamespace(cameras=cams, points=np.zeros((1, 3)))

    s = Settings(image_dir=img_dir, output_root=out)
    s.lod_window_source = "photo"
    s.lod_window_px_per_m = float(args.px_per_m)
    s.lod_window_score = float(args.score)

    logs = []
    boxes = pw.detect_for_buildings(sfm, dense, buildings, s, walls=walls,
                                    log=lambda m: (logs.append(str(m)), print(m)),
                                    keep_dir=tiles_dir)
    if boxes is None:
        print("没有检出，boxes=None")
        (out / "boxes.json").write_text("{}", encoding="utf-8")
        return 2

    (out / "boxes.json").write_text(
        json.dumps({k: [list(map(float, r)) for r in v] for k, v in boxes.items()},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    # 把窗框画回立面图（同一面墙若被切成多块，这里按整墙重画）
    total = 0
    for bi, (a, b, y0, y1, _ar) in enumerate(rects):
        fr = pw.rectify_wall(cams, img_dir, a, b, y0, y1, px_per_m=args.px_per_m)
        if fr is None:
            continue
        img = fr["image"].copy()
        sc = fr["scale"]
        key = None
        for k in boxes:
            kx, kz = (float(t) for t in k.split(","))
            mx, mz = (float(a[0]) + float(b[0])) / 2, (float(a[1]) + float(b[1])) / 2
            if abs(kx - mx) < 0.6 and abs(kz - mz) < 0.6:
                key = k
                break
        for (u, y, w, h) in (boxes.get(key) or []):
            x0, x1 = (u - w / 2) * sc, (u + w / 2) * sc
            yt, yb = (fr["eaves_y"] - (y + h / 2)) * sc, (fr["eaves_y"] - (y - h / 2)) * sc
            cv2.rectangle(img, (int(x0), int(yt)), (int(x1), int(yb)), (0, 255, 0), 3)
            total += 1
        cv2.imwrite(str(out / f"wall_{bi}.jpg"), img)
        print(f"wall {bi}: {len(boxes.get(key) or [])} 窗")
    print("总窗数", total, "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
