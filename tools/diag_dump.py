# -*- coding: utf-8 -*-
"""一次性 dump：把主楼 fit 的 (poly, wall, gy, ey) 存 npz 后立即中止（调参用）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OUT = Path(r"C:\Users\admin\AppData\Local\Temp\odm_diag_v3.npz")


def main() -> int:
    cloud = Path(sys.argv[1])
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from recon.config import Settings
    from recon import lod_buildings as lod

    def patched(poly, wall_pts, gy, ey, log=None):
        np.savez_compressed(OUT, poly=np.asarray(poly, np.float64),
                            wall=np.asarray(wall_pts, np.float32),
                            gy=np.float64(gy), ey=np.float64(ey))
        print(f"DUMP poly={len(poly)} wall={len(wall_pts)} gy={gy:.2f} ey={ey:.2f}",
              flush=True)
        raise SystemExit(0)

    lod._fit_wall_supported_rectangle = patched
    data = np.load(cloud, allow_pickle=True)
    pts = np.asarray(data["points"], np.float64)
    data.close()
    s = Settings(image_dir=root, output_root=root / "output")
    s.mesh_style = "lod2"
    s.lod_detail = True
    lod.extract_buildings(pts, s, log=lambda m: print("  |", m, flush=True))
    print("fit not reached", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
