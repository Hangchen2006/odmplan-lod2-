# -*- coding: utf-8 -*-
"""在完整正射上量每面墙的“地面线”，写进 walls.json（供一层条带与向下扩展用）。

做法：在点云里取墙线两侧 1m 走廊内的点，取 Y 的低分位作为该墙墙脚高程；
若结果明显高于全局地面（说明走廊里混进了棚屋/坡地），回退到全局地面。
不写死任何建筑尺寸。

用法：python tools/wall_groundline.py --run output/xxx_doordet_xxxx --cloud <dense.npz>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--corridor", type=float, default=1.0)
    ap.add_argument("--pct", type=float, default=8.0)
    ap.add_argument("--max-rise", type=float, default=1.0,
                    help="墙脚比全局地面高出这个值就认为估计不可靠，回退")
    args = ap.parse_args()

    run = Path(args.run).resolve()
    wj = run / "ortho" / "walls.json"
    meta = json.loads(wj.read_text(encoding="utf-8"))
    g0 = float(meta["ground_y"])
    eaves = float(meta["eaves_y"])
    P = np.load(args.cloud)["points"].astype(np.float64)

    for w in meta["walls"]:
        a = np.array(w["a"], float)
        b = np.array(w["b"], float)
        ex = (b - a) / max(1e-9, np.linalg.norm(b - a))
        L = float(np.linalg.norm(b - a))
        rel = P[:, [0, 2]] - a[None, :]
        u = rel @ ex
        n = np.stack([-ex[1], ex[0]])[None, :]
        d = rel @ n.T
        d = d[:, 0] if d.ndim > 1 else d
        m = (np.abs(d) < args.corridor) & (u > 0) & (u < L)
        if int(m.sum()) < 200:
            gy = g0
            src = "global(few points)"
        else:
            cand = float(np.percentile(P[m, 1], args.pct))
            if cand > g0 + args.max_rise:
                gy, src = g0, "global(implausible)"
            else:
                gy, src = cand, "cloud"
        sc = float(w["scale_px_per_m"])
        w["ground_line_y"] = round(gy, 3)
        w["ground_row"] = int(round((eaves - gy) * sc))
        w["ground_src"] = src
        print(f"{w['file']}: ground_line {gy:.2f} (global {g0:.2f}, {src}) "
              f"row {w['ground_row']} / {w['height_px']}")

    meta["ground_line_note"] = ("每面墙的墙脚高程：点云走廊低分位；"
                                "不可靠时回退全局地面")
    wj.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("updated", wj)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
