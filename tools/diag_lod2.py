# -*- coding: utf-8 -*-
"""现场诊断：只跑 LOD2 建筑提取，打印足迹数值，不写成果目录、不做网格。

用法：
  python tools/diag_lod2.py --cloud output/.../openmvs/nogreen.npz [--max-pts N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _edges(ring: np.ndarray):
    out = []
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        d = b - a
        ln = float(np.linalg.norm(d))
        ang = float(np.degrees(np.arctan2(d[1], d[0])) % 180.0)
        out.append((ln, ang, a, b))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--max-pts", type=int, default=0)
    ap.add_argument("--cut-x", type=float, default=0.0)
    ap.add_argument("--cut-z", type=float, default=0.0)
    ap.add_argument("--driveway", action="store_true")
    ap.add_argument("--footprint", default="")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))

    from recon.config import Settings
    from recon import lod_buildings as lod

    data = np.load(Path(args.cloud), allow_pickle=True)
    pts = np.asarray(data["points"], np.float64)
    if args.max_pts and len(pts) > args.max_pts:
        rng = np.random.default_rng(7)
        pts = pts[rng.choice(len(pts), args.max_pts, replace=False)]
    data.close()
    print(f"points={len(pts)}", flush=True)

    s = Settings(image_dir=root, output_root=root / "output")
    s.mesh_style = "lod2"
    if args.footprint:
        s.lod_manual_footprint = [[float(a), float(b)] for a, b in
                                  (tok.split(",") for tok in args.footprint.split(";"))]
    if args.driveway:
        s.lod_shed_driveway_open = True
    if args.cut_x:
        s.lod_manual_cuts = [(0, float(args.cut_x))]
    if args.cut_z:
        s.lod_manual_cuts = list(getattr(s, "lod_manual_cuts", []) or []) + [(2, float(args.cut_z))]
    s.lod_detail = True

    logs: list[str] = []

    def log(m):
        s2 = str(m)
        logs.append(s2)
        print("  | " + s2, flush=True)

    blds = lod.extract_buildings(pts, s, log=log)
    print(f"buildings={len(blds)}")
    for bi, b in enumerate(blds):
        bpts = pts[np.asarray(b.point_idx, np.int64)] if getattr(b, 'point_idx', None) is not None and len(b.point_idx) else pts
        ring = np.asarray(b.footprint_xz, np.float64)
        area = float(lod._poly_area(ring))
        kind = getattr(b, "kind", "building")
        print(f"\n[{bi}] kind={kind} style={getattr(b, 'roof_style', '?')} "
              f"nv={len(ring)} area={area:.2f} "
              f"minw={float(lod._poly_min_width(ring)):.2f} "
              f"ground={b.ground_y:.2f} eaves={b.eaves_y:.2f} "
              f"h={b.eaves_y - b.ground_y:.2f} "
              f"parapet={getattr(b, 'parapet_height_m', 0):.3f}"
              f"({getattr(b, 'parapet_source', '')}) "
              f"open={getattr(b, 'open_edge_indices', [])}")
        # 腰部(1.2–3.0 m)立面点密度：点/m，衡量该边是否真的有竖墙
        y = bpts[:, 1]
        waist = (y >= b.ground_y + 1.2) & (y <= b.ground_y + 3.0)
        wp = bpts[waist][:, [0, 2]]
        for i, (ln, ang, a, bb) in enumerate(_edges(ring)):
            t = (bb - a) / max(ln, 1e-6)
            rel = wp - a
            sp = rel @ t
            dist = np.linalg.norm(rel - sp[:, None] * t, axis=1)
            n = int(((sp >= 0) & (sp <= ln) & (dist <= 0.8)).sum())
            print(f"    e{i}: len={ln:6.2f} ang={ang:6.2f} waist={n / max(ln, 1e-6):7.0f} 点/m "
                  f"a=({a[0]:8.2f},{a[1]:8.2f})")
    if len(blds) >= 2:
        for i in range(len(blds)):
            for j in range(i + 1, len(blds)):
                ov = lod._poly_share_length(
                    np.asarray(blds[i].footprint_xz, np.float64),
                    np.asarray(blds[j].footprint_xz, np.float64), gap=0.30)
                if ov > 0.5:
                    print(f"share[{i},{j}]={ov:.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
