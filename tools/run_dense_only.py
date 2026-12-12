# -*- coding: utf-8 -*-
"""用指定 SfM 结果跑 OpenMVS 稠密（不建网格），产出 dense.npz 供 LOD2 诊断。

用法：
  python tools/run_dense_only.py --images <dir> --neighbors 30 --spatial 160 \
      --tag denseN30
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--camera", default="SIMPLE_RADIAL")
    ap.add_argument("--max-side", type=int, default=2400)
    ap.add_argument("--max-features", type=int, default=20000)
    ap.add_argument("--neighbors", type=int, default=30)
    ap.add_argument("--spatial", type=float, default=160.0)
    ap.add_argument("--tag", default="dense")
    ap.add_argument("--force-prior", action="store_true")
    ap.add_argument("--mvs-res", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from recon.config import Settings
    from recon import sfm as sfm_mod
    from recon import openmvs_mvs
    from recon import cuda_colmap
    # 不清 CUDA 前端临时工作区：批量删除会被 safe-delete 钩子拦下，
    # 且这些目录在 cuda_work 下不占成果空间。
    cuda_colmap.cleanup = lambda meta: None

    img_dir = Path(args.images)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / "output" / f"医务室整区_{args.tag}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    ws_sfm = out / "opensfm"
    ws_mvs = out / "openmvs"
    ws_sfm.mkdir(parents=True, exist_ok=True)
    ws_mvs.mkdir(parents=True, exist_ok=True)

    s = Settings(image_dir=img_dir, output_root=root / "output")
    s.camera_model = args.camera
    s.sfm_max_image_size = int(args.max_side)
    s.sfm_max_features = int(args.max_features)
    s.match_neighbors = int(args.neighbors)
    s.spatial_max_distance = float(args.spatial)
    s.force_prior_position = bool(args.force_prior)
    if args.mvs_res:
        s.mvs_max_image_size = int(args.mvs_res)
    s.mvs_backend = "openmvs"

    print(f"out={out}", flush=True)
    sfm = sfm_mod.run_sfm(img_dir, ws_sfm, s, log=lambda m: print("  |", m, flush=True))
    print(f"SfM: {sfm.registered}/{sfm.total} pts={sfm.points} "
          f"reproj={sfm.mean_reproj:.3f}", flush=True)

    dense = openmvs_mvs.run_mvs(sfm, img_dir, ws_mvs, s,
                                log=lambda m: print("  |", m, flush=True))
    info = {
        "out": str(out), "images": int(sfm.registered),
        "sfm_points": int(sfm.points), "mean_reproj": float(sfm.mean_reproj),
        "dense_points": int(dense.point_count),
        "dense_raw": int(getattr(dense, "point_count_raw", 0)),
    }
    (out / "dense_report.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
