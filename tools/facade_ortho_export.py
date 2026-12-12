# -*- coding: utf-8 -*-
"""把 LOD2 的每面墙导成正立面正射（供门/窗检测用）。

只读已有成果（footprint + 相机 + 照片），不写任何建模目录、不改 lod_detail。
输出：<out>/ortho/wall_XX.jpg + <out>/ortho/walls.json（每面墙的几何与像素比例）

用法：
  python tools/facade_ortho_export.py \
    --viewer output/医务室整区_winv4_.../viewer_data.npz \
    --cameras output/医务室整区_densev3_.../dense_cameras.json \
    --images "三维建模/校医院/..." \
    --footprint "x,z;x,z;..." --out output/xxx_doordet_20261203_2200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", required=True, help="用于取地面/檐口高程")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--footprint", required=True, help="x,z;x,z;...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--px-per-m", type=float, default=40.0)
    ap.add_argument("--min-len", type=float, default=2.0)
    ap.add_argument("--relax-below", type=float, default=0.72,
                    help="覆盖率低于该值时换更宽的视角阈值重整流一次")
    ap.add_argument("--relax-facing", type=float, default=0.12)
    ap.add_argument("--relax-angle", type=float, default=84.0)
    ap.add_argument("--margin-m", type=float, default=1.2,
                    help="墙两端各多取这么多米，避免门口被墙端切掉")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from recon.photo_windows import rectify_wall

    out = Path(args.out).resolve()
    ortho_dir = out / "ortho"
    mask_dir = out / "ortho_mask"
    filled_dir = out / "ortho_filled"
    for _d in (ortho_dir, mask_dir, filled_dir):
        _d.mkdir(parents=True, exist_ok=True)

    d = np.load(args.viewer)
    V = np.asarray(d["mesh_vertices"], np.float64)
    ground = float(V[:, 1].min())
    eaves = float(np.percentile(V[:, 1], 99.5))

    cams = json.loads(Path(args.cameras).read_text(encoding="utf-8"))
    img_dir = Path(args.images)
    if not img_dir.exists():
        cands = [p for p in Path(args.images).parent.iterdir()
                 if p.is_dir() and any(p.glob("*.JPG"))]
        if not cands:
            print("找不到影像目录")
            return -1
        img_dir = cands[0]

    ring = np.array([[float(u), float(v)] for u, v in
                     (tok.split(",") for tok in args.footprint.split(";"))],
                    np.float64)
    # 与 lod_detail 同向（逆时针），保证 u 从同一端起量
    if len(ring) > 3:
        area = 0.5 * float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1)
                                  - np.roll(ring[:, 0], -1) * ring[:, 1]))
        if area < 0:
            ring = ring[::-1]

    meta = {"ground_y": ground, "eaves_y": eaves,
            "px_per_m": args.px_per_m, "walls": []}
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        L = float(np.linalg.norm(b - a))
        if L < args.min_len:
            continue
        ex = (b - a) / L
        m = float(args.margin_m)
        a2, b2 = a - ex * m, b + ex * m
        fr = rectify_wall(cams, img_dir, a2, b2, ground, eaves,
                          px_per_m=args.px_per_m, return_mask=True,
                          keep_sides=True)
        relaxed = False
        if (fr is None or fr["coverage"] < args.relax_below):
            fr2 = rectify_wall(cams, img_dir, a2, b2, ground, eaves,
                               px_per_m=args.px_per_m, return_mask=True,
                               keep_sides=True,
                               min_facing=args.relax_facing,
                               max_angle_deg=args.relax_angle)
            if fr2 is not None and (fr is None or
                                    fr2["coverage"] > fr["coverage"] + 0.02):
                fr, relaxed = fr2, True
        if fr is None:
            print(f"  wall {i}: L={L:.1f} 覆盖不足，跳过")
            continue
        name = f"wall_{i:02d}.jpg"
        stem = Path(name).stem
        mask = np.asarray(fr.get("mask_strict", fr["mask"]), bool)
        cv2.imwrite(str(ortho_dir / name), fr["image"])
        cv2.imwrite(str(mask_dir / (stem + ".png")),
                    (mask.astype(np.uint8) * 255))
        # 无效像素填成该墙有效区的中位色再轻模糊，避免黑边被当成口子
        filled = fr["image"].copy()
        valid = mask
        if valid.any() and (~valid).any():
            med = np.median(filled[valid].reshape(-1, 3), axis=0)
            fill_mask = (~valid).astype(np.uint8) * 255
            fill_mask = cv2.dilate(fill_mask, np.ones((5, 5), np.uint8))
            fill_mask &= (~valid).astype(np.uint8) * 255
            flat = np.zeros_like(filled)
            flat[:] = med.astype(np.uint8)
            filled = np.where(fill_mask[..., None] > 0, flat, filled)
            if valid.any():
                blur = cv2.GaussianBlur(filled, (0, 0), 3)
                filled = np.where(fill_mask[..., None] > 0, blur, filled)
        cv2.imwrite(str(filled_dir / name), filled)
        meta["walls"].append({
            "index": i, "file": name, "a": [float(a[0]), float(a[1])],
            "b": [float(b[0]), float(b[1])], "length_m": L,
            "height_m": float(eaves - ground), "scale_px_per_m": fr["scale"],
            "coverage": float(fr["coverage"]),
            "rect_length_m": float(fr["length"]),
            "width_px": int(fr["image"].shape[1]),
            "height_px": int(fr["image"].shape[0]),
            "valid_ratio": float(np.mean(mask)) if mask.size else 0.0,
            "relaxed": bool(relaxed)})
        print(f"  wall {i}: L={L:.1f} H={eaves-ground:.1f} "
              f"cover={fr['coverage']:.0%} valid={np.mean(mask):.0%}"
              f"{' (relaxed)' if relaxed else ''} -> {name} "
              f"{fr['image'].shape[1]}x{fr['image'].shape[0]}")

    (ortho_dir / "walls.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ortho -> {ortho_dir}（{len(meta['walls'])} 面墙）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
