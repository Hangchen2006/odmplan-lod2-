# -*- coding: utf-8 -*-
"""读取 COLMAP 稀疏模型，打印注册数/点数/重投影/相机参数/天底角统计。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

def main() -> int:
    d = Path(sys.argv[1])
    sp = d / "opensfm" / "sparse" / "0"
    if not sp.is_dir():
        sp = d / "sparse" / "0"
    import pycolmap
    rec = pycolmap.Reconstruction(str(sp))
    n_img = rec.num_reg_images()
    n_pts = rec.num_points3D()
    errs = np.array([p.error for p in rec.points3D.values()], float) if n_pts else np.array([])
    cam = list(rec.cameras.values())[0]
    print(f"{d.name}: images={n_img} points={n_pts} "
          f"mean_reproj={errs.mean():.3f}px p90={np.percentile(errs,90):.3f}px " if n_pts else
          f"{d.name}: images={n_img} points=0")
    print("  camera model:", cam.model_name, "params", np.round(np.asarray(cam.params, float), 3),
          "size", cam.width, "x", cam.height)
    F = []
    for im in rec.images.values():
        R = im.cam_from_world().rotation.matrix()
        F.append(R[2, :])
    F = np.asarray(F, float)
    ang = np.degrees(np.arccos(np.clip(-F[:, 1], -1, 1)))
    print("  tilt from nadir: mean %.1f p10 %.1f p50 %.1f p90 %.1f | nadir<20:%d 20-60:%d >60:%d"
          % (ang.mean(), *np.percentile(ang, [10, 50, 90]),
             int((ang < 20).sum()), int(((ang >= 20) & (ang < 60)).sum()), int((ang >= 60).sum())))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
