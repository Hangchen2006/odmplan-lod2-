# -*- coding: utf-8 -*-
"""方法一：ArchiVision YOLOv8n-seg（MIT）只取 door 类。

输入：<ortho>/ 下的正射图（tools/facade_ortho_export.py 产出）
输出：<out>/method1_archivision/{vis_*.jpg, json/*.json, index.json}

跑在独立的 conda 环境（torch + ultralytics），不进软件用的 Python 3.12。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _door_io import (box_to_wall_coords, collect_wall, draw_detections,
                      dump_json, invalid_ratio, load_walls, to_pixels_meta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ortho", required=True, help="正射目录（含 walls.json）")
    ap.add_argument("--out", required=True, help="输出根目录（会自动加子目录）")
    ap.add_argument("--weights", default=str(
        Path(__file__).resolve().parents[1]
        / "third_party/archivision_yolo/weights/best.pt"))
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-invalid", type=float, default=0.30,
                    help="框内无效（无观测）像素占比上限，超过则丢弃")
    args = ap.parse_args()

    from ultralytics import YOLO

    ortho = Path(args.ortho)
    out = Path(args.out) / "method1_archivision"
    (out / "json").mkdir(parents=True, exist_ok=True)
    walls = load_walls(ortho)

    model = YOLO(args.weights)
    names = model.names
    print("[M1] classes:", names)

    src_dir = ortho.parent / "ortho_filled"
    if not src_dir.is_dir():
        src_dir = ortho
    mask_dir = ortho.parent / "ortho_mask"
    imgs = sorted(src_dir.glob("*.jpg"))
    print(f"[M1] 输入 {src_dir}")
    index = {"method": "archivision-yolov8n-seg (door only)",
             "weights": str(args.weights), "conf": args.conf,
             "images": []}
    total = 0
    for p in imgs:
        res = model.predict(str(p), conf=args.conf, imgsz=args.imgsz,
                            device=args.device, verbose=False)[0]
        img = cv2.imread(str(p))
        w = collect_wall(ortho, p.name, walls)
        scale, ground, eaves, u_off = (to_pixels_meta(w) if w
                                       else (0.0, 0.0, 0.0, 0.0))
        mask = None
        mp = mask_dir / (p.stem + ".png")
        if mp.exists():
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        dets = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            polys = []
            if res.masks is not None and res.masks.xy is not None:
                polys = res.masks.xy
            for i in range(len(xyxy)):
                cname = str(names.get(int(clss[i]), clss[i])) if isinstance(
                    names, dict) else str(names[int(clss[i])])
                if cname.lower() != "door":
                    continue           # 窗仍以 win_det_heatmaps 为准
                ir = invalid_ratio(mask, xyxy[i])
                if ir > args.max_invalid:
                    continue           # 落在无观测的黑区上，不算
                d = {"class": cname, "score": round(float(confs[i]), 4),
                     "box_px": [round(float(v), 1) for v in xyxy[i]],
                     "invalid_ratio": round(ir, 3)}
                if i < len(polys) and polys[i] is not None and len(polys[i]):
                    d["polygon_px"] = [[round(float(x), 1), round(float(y), 1)]
                                       for x, y in polys[i]]
                if scale:
                    d["center_m"] = box_to_wall_coords(xyxy[i], scale, eaves,
                                                       u_off)
                dets.append(d)
        total += len(dets)
        dump_json(out / "json" / (p.stem + ".json"), {
            "image": p.name, "method": "archivision_yolo",
            "width_px": int(img.shape[1]), "height_px": int(img.shape[0]),
            "px_per_m": scale, "detections": dets})
        vis = draw_detections(img, dets, (0, 255, 0), "door ")
        cv2.imwrite(str(out / ("vis_" + p.name)), vis)
        index["images"].append({"image": p.name, "doors": len(dets)})
        print(f"  {p.name}: {len(dets)} door(s)")
    index["total"] = total
    dump_json(out / "index.json", index)
    print(f"[M1] 合计 {total} 扇门 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
