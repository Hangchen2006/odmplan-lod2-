# -*- coding: utf-8 -*-
"""近地稠密实验：同一批影像 + 现有空三，只调能保住近地结构的融合/裁剪参数。

与 tools/redense_baseline.py 同一路子，差别只在 DensifyPointCloud 的几项：
  · --number-views-fuse 3 -> 2        两视图一致就留点（近地掠射角处只有 2~3 个视图看得到）
  · --number-views      8 -> 12       深度图多用几张邻居视图
  · --estimate-roi 0 / --crop-to-roi 0 不做 ROI 估计与裁剪（避免把门前地坪裁掉）
其余保持 densev3 的 2560 / resolution-level 0 / geometric-iters 2 / 不做点云后处理滤波。

输出 output/医务室整区_densenear_<stamp>/（dense.ply / dense.npz / dense_report.json）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def _bin(name: str) -> Path:
    p = Path(__file__).resolve().parents[1] / "tools" / "openmvs-2.4.0-cuda" / name
    if not p.exists():
        raise SystemExit(f"缺少 {p}")
    return p


def _run(cmd, log_path: Path, cwd: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(" ".join(str(c) for c in cmd) + "\n")
        f.flush()
        r = subprocess.run([str(c) for c in cmd], cwd=str(cwd),
                           stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"命令失败({r.returncode})：{cmd[0]}，见 {log_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-run", required=True, help="已有成果目录（含 openmvs/undistorted）")
    ap.add_argument("--res-level", type=int, default=0)
    ap.add_argument("--max-res", type=int, default=2560)
    ap.add_argument("--views-fuse", type=int, default=2)
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--tag", default="densenear")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    src = Path(args.src_run).resolve()
    und = src / "openmvs" / "undistorted"
    if not (und / "sparse").is_dir():
        raise SystemExit(f"缺少去畸变 COLMAP 场景：{und}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / "output" / f"医务室整区_{args.tag}_{stamp}"
    ws = out / "openmvs"
    ws.mkdir(parents=True, exist_ok=True)
    logs = ws / "logs"

    iface = _bin("InterfaceCOLMAP.exe")
    densify = _bin("DensifyPointCloud.exe")

    scene = ws / "scene.mvs"
    print(f"out={out}", flush=True)
    if not scene.exists():
        _run([iface, "-i", und, "-o", scene,
              "--image-folder", und / "images"], logs / "interface.log", ws)

    dense_mvs = ws / "scene_dense.mvs"
    cmd = [densify, "-i", scene, "-o", dense_mvs,
           "--cuda-device", "0",
           "--resolution-level", str(args.res_level),
           "--max-resolution", str(args.max_res),
           "--number-views", str(args.views),
           "--number-views-fuse", str(args.views_fuse),
           "--estimate-roi", "0",
           "--crop-to-roi", "0",
           "--max-threads", "0", "--process-priority", "0"]
    print("densify: " + " ".join(str(c) for c in cmd), flush=True)
    _run(cmd, logs / "densify.log", ws)

    ply = ws / "scene_dense.ply"
    if not ply.exists():
        cands = sorted(ws.glob("*_dense.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            raise SystemExit("未生成稠密 ply")
        ply = cands[0]

    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(ply))
    pts = np.asarray(pcd.points, np.float64)
    cols = np.clip(np.asarray(pcd.colors) * 255, 0, 255).astype(np.uint8)
    meta = {}
    mp = src / "cloud_meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    R = np.asarray(meta.get("alignment") or [[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)
    pts_view = (pts @ R.T).astype(np.float32)
    np.savez_compressed(out / "dense.npz", points=pts_view, colors=cols,
                        alignment=R.astype(np.float32))
    o3d.io.write_point_cloud(str(out / "dense.ply"), pcd, write_ascii=False)

    info = {"out": str(out), "points": int(len(pts_view)),
            "res_level": args.res_level, "max_res": args.max_res,
            "views_fuse": args.views_fuse, "views": args.views,
            "estimate_roi": 0, "crop_to_roi": 0, "src_run": str(src)}
    (out / "dense_report.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
