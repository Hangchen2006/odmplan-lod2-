# -*- coding: utf-8 -*-
"""固定基线相机（70/70），只重跑 OpenMVS 稠密并调参。

输入：已有成果的 openmvs/undistorted（COLMAP 格式：images + sparse）
输出：output/医务室整区_densev2_<stamp>/ 下 dense.ply / dense.npz / 日志
"""
from __future__ import annotations

import argparse
import json
import shutil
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
    ap.add_argument("--views-fuse", type=int, default=8)
    ap.add_argument("--tag", default="densev2")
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
    print(f"densify: level={args.res_level} max_res={args.max_res} "
          f"views_fuse={args.views_fuse}", flush=True)
    _run([densify, "-i", scene, "-o", dense_mvs,
          "--cuda-device", "0",
          "--resolution-level", str(args.res_level),
          "--max-resolution", str(args.max_res),
          "--number-views-fuse", str(args.views_fuse),
          "--max-threads", "0", "--process-priority", "0"],
         logs / "densify.log", ws)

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
            "views_fuse": args.views_fuse, "src_run": str(src)}
    (out / "dense_report.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
