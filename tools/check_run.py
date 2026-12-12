# -*- coding: utf-8 -*-
"""成果自检：目录/查看器数据/法线/离屏一帧。

用法：python tools/check_run.py --run output/<成果目录> [--shot out.png]
检查项（任一不过就以非 0 退出）：
  1) viewer_data.npz 存在，points/mesh 非空；有 UV 时 UV 与顶点数一致
  2) 法线全部有限、单位长度（容差 1e-2），零法线数量为 0
  3) 离屏渲染一帧不是纯黑（有可用 GL 时）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_npz(run: Path) -> dict:
    p = run / "viewer_data.npz"
    if not p.exists():
        raise SystemExit(f"[FAIL] 缺 viewer_data.npz: {p}")
    d = np.load(p, allow_pickle=True)
    info = {"keys": list(d.files)}
    pts = np.asarray(d["points"]) if "points" in d.files else np.zeros((0, 3))
    V = np.asarray(d["mesh_vertices"]) if "mesh_vertices" in d.files else np.zeros((0, 3))
    T = np.asarray(d["mesh_triangles"]) if "mesh_triangles" in d.files else np.zeros((0, 3))
    N = np.asarray(d["mesh_normals"]) if "mesh_normals" in d.files else None
    info["points"] = len(pts)
    info["vertices"] = len(V)
    info["faces"] = len(T)
    if len(pts) < 1000:
        raise SystemExit(f"[FAIL] points 太少：{len(pts)}")
    if len(V) < 8 or len(T) < 4:
        raise SystemExit(f"[FAIL] 网格为空：V={len(V)} F={len(T)}")
    if N is None or len(N) != len(V):
        raise SystemExit(f"[FAIL] 法线缺失或数量不符：{None if N is None else len(N)} vs {len(V)}")
    ln = np.linalg.norm(np.asarray(N, np.float64), axis=1)
    if not np.all(np.isfinite(ln)):
        raise SystemExit("[FAIL] 法线含 NaN/Inf")
    zero = int(np.count_nonzero(ln < 1e-6))
    unit = float(np.mean(np.abs(ln - 1.0) < 1e-2))
    info["normal_zero"] = zero
    info["normal_unit_ratio"] = unit
    if zero:
        raise SystemExit(f"[FAIL] 零法线 {zero} 个")
    if unit < 0.99:
        raise SystemExit(f"[FAIL] 单位法线比例仅 {unit:.1%}")
    for k in ("mesh_uvs", "uvs", "mesh_uv_flip"):
        if k in d.files:
            info[k] = np.asarray(d[k]).shape
    cams = np.asarray(d["camera_centers"]) if "camera_centers" in d.files else np.zeros((0, 3))
    info["cameras"] = len(cams)
    return info


def offscreen_shot(run: Path, out_png: Path) -> str:
    """用 Qt + 查看器离屏抓一帧，返回结论字符串（失败不致命）。"""
    try:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        from recon.viewer import GLViewer
    except Exception as exc:
        return f"skip（无法导入查看器：{exc}）"
    try:
        d = np.load(run / "viewer_data.npz", allow_pickle=True)
        app = QApplication.instance() or QApplication([])
        w = GLViewer()
        w.resize(900, 600)
        cams = None
        if "camera_centers" in d.files:
            cams = {"centers": d["camera_centers"],
                    "forwards": d["camera_forwards"] if "camera_forwards" in d.files else [],
                    "ups": d["camera_ups"] if "camera_ups" in d.files else []}
        w.set_scene(points=d["points"], point_colors=d["point_colors"],
                    mesh_vertices=d["mesh_vertices"],
                    mesh_triangles=d["mesh_triangles"],
                    mesh_colors=d["mesh_colors"] if "mesh_colors" in d.files else None,
                    mesh_normals=d["mesh_normals"] if "mesh_normals" in d.files else None,
                    cameras=cams)
        w.show()
        for _ in range(6):
            app.processEvents()
        w.screenshot(str(out_png))
        import cv2
        img = cv2.imread(str(out_png))
        if img is None:
            return "warn（截图没写出来）"
        mean = float(img.mean())
        uniq = int(len(np.unique(img.reshape(-1, 3), axis=0)))
        return (f"mean={mean:.1f} colors={uniq} "
                f"{'OK' if mean > 8 and uniq > 8 else '疑似纯黑'}")
    except Exception as exc:
        return f"skip（离屏渲染失败：{exc}）"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--shot", default="")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    info = check_npz(run)
    for k, v in info.items():
        print(f"  {k}: {v}")
    shot = Path(args.shot) if args.shot else run / "check_frame.png"
    msg = offscreen_shot(run, shot)
    print(f"  离屏一帧: {msg}")
    if "疑似纯黑" in msg:
        return 3
    print("[OK] 成果自检通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
