# -*- coding: utf-8 -*-
"""方法二：YOLO-World（开放词汇）文本提示 door，作为对照。

输入/输出格式与方法一一致，便于逐面墙对比。
跑在独立的 conda 环境（torch + ultralytics），不进软件用的 Python 3.12。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _door_io import (box_to_wall_coords, collect_wall, draw_detections,
                      dump_json, load_walls, to_pixels_meta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=str(
        Path(__file__).resolve().parents[1]
        / "third_party/openvocab_det/weights/yolov8s-worldv2.pt"))
    ap.add_argument("--prompt", default="door")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    ortho = Path(args.ortho)
    out = Path(args.out) / "method2_yoloworld"
    (out / "json").mkdir(parents=True, exist_ok=True)
    walls = load_walls(ortho)

    model = YOLO(args.weights)
    model.set_classes([args.prompt])
    print(f"[M2] prompt={args.prompt!r}")

    index = {"method": "yolo-world", "weights": str(args.weights),
             "prompt": args.prompt, "conf": args.conf, "images": []}
    total = 0
    for p in sorted(ortho.glob("*.jpg")):
        res = model.predict(str(p), conf=args.conf, imgsz=args.imgsz,
                            device=args.device, verbose=False)[0]
        img = cv2.imread(str(p))
        w = collect_wall(ortho, p.name, walls)
        scale, ground, eaves = to_pixels_meta(w) if w else (0.0, 0.0, 0.0)
        dets = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                d = {"class": args.prompt, "score": round(float(confs[i]), 4),
                     "box_px": [round(float(v), 1) for v in xyxy[i]]}
                if scale:
                    d["center_m"] = box_to_wall_coords(xyxy[i], scale, eaves)
                dets.append(d)
        total += len(dets)
        dump_json(out / "json" / (p.stem + ".json"), {
            "image": p.name, "method": "yolo_world",
            "width_px": int(img.shape[1]), "height_px": int(img.shape[0]),
            "px_per_m": scale, "detections": dets})
        vis = draw_detections(img, dets, (0, 180, 255), "door ")
        cv2.imwrite(str(out / ("vis_" + p.name)), vis)
        index["images"].append({"image": p.name, "doors": len(dets)})
        print(f"  {p.name}: {len(dets)} door(s)")
    index["total"] = total
    dump_json(out / "index.json", index)
    print(f"[M2] 合计 {total} 扇门 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
