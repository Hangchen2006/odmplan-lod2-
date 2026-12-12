# -*- coding: utf-8 -*-
"""只跑 SfM（不跑稠密/网格），用于匹配与相机模型 A/B。

用法：
  python tools/run_sfm_only.py --images <dir> --camera OPENCV --max-side 2400 \
      --out output/医务室整区_sfm2400_<stamp>
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--camera", default="OPENCV")
    ap.add_argument("--max-side", type=int, default=2400)
    ap.add_argument("--max-features", type=int, default=20000)
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="sfm")
    ap.add_argument("--refine-focal", action="store_true")
    ap.add_argument("--neighbors", type=int, default=0)
    ap.add_argument("--spatial", type=float, default=0.0)
    ap.add_argument("--force-prior", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from recon.config import Settings
    from recon import sfm as sfm_mod

    img_dir = Path(args.images)
    if not img_dir.is_dir():
        raise SystemExit(f"影像目录不存在：{img_dir}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else root / "output" / f"医务室整区_{args.tag}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    ws = out / "opensfm"
    ws.mkdir(parents=True, exist_ok=True)

    s = Settings(image_dir=img_dir, output_root=root / "output")
    s.camera_model = args.camera
    s.sfm_max_image_size = int(args.max_side)
    s.sfm_max_features = int(args.max_features)
    s.sfm_start_refine_focal = bool(args.refine_focal)
    s.force_prior_position = bool(args.force_prior)
    if args.neighbors:
        s.match_neighbors = int(args.neighbors)
    if args.spatial:
        s.spatial_max_distance = float(args.spatial)
    s.night_mode = False
    s.night_mask = False

    print(f"images={img_dir}", flush=True)
    print(f"camera={s.camera_model} max_side={s.sfm_max_image_size} "
          f"max_features={s.sfm_max_features} out={out}", flush=True)

    res = sfm_mod.run_sfm(img_dir, ws, s, log=lambda m: print("  |", m, flush=True))

    info = {
        "registered": int(res.registered), "total": int(res.total),
        "points": int(res.points), "mean_reproj": float(res.mean_reproj),
        "focal_px": float(getattr(res, "focal_px", 0.0) or 0.0),
        "up_vector": list(res.up_vector), "backend": res.backend,
        "elapsed_s": round(float(res.elapsed), 1),
        "camera_model": s.camera_model, "max_side": s.sfm_max_image_size,
        "max_features": s.sfm_max_features,
        "refine_focal": bool(s.sfm_start_refine_focal),
        "images": str(img_dir),
    }
    cams = list(getattr(res, "cameras", []) or [])
    if cams:
        c0 = cams[0]
        info["camera0"] = {k: c0.get(k) for k in
                           ("model", "params", "width", "height") if k in c0}
    (out / "sfm_report.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)

    # 相机朝向统计：天底角（0=正下视）
    F = []
    for c in cams:
        R = np.asarray(c.get("R"), float) if c.get("R") is not None else None
        if R is not None and R.shape == (3, 3):
            F.append(R[2, :])
    if F:
        F = np.asarray(F, float)
        ang = np.degrees(np.arccos(np.clip(-F[:, 1], -1, 1)))
        print("tilt from nadir: mean %.1f  p10 %.1f p50 %.1f p90 %.1f | "
              "nadir<20:%d 20-60:%d >60:%d"
              % (ang.mean(), *np.percentile(ang, [10, 50, 90]),
                 int((ang < 20).sum()), int(((ang >= 20) & (ang < 60)).sum()),
                 int((ang >= 60).sum())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
