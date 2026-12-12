# -*- coding: utf-8 -*-
"""一层门专用检测：整墙 + 放大分层条带 + 重叠分块 + 残框补检。

通则（不写死任何建筑尺寸）：
  · 一层条带按该墙正射高度的相对比例切，且**向上留余量**（band_frac 默认 0.62），
    保证从地面线到门楣的高门能完整落进裁图
  · 条带先放大 scale 倍，再沿水平方向按 tile 宽度、overlap 重叠分块
  · 每个开口在输入里占足够比例；重叠框用 NMS 合并
  · 若某原始框落在一层条带但“不完整”（过矮/过扁/只盖下部），
    就在该位置再裁一块更高的图（地面线向上覆盖整个条带、水平留边）重检；
    只有新检出的完整竖框才写进结果，残框丢弃

用法：
  python tools/door_detect_1f.py --method dino|archi --run <dir> [--only wall_08,wall_04]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROMPTS_DINO = ["door", "metal door", "folding door", "security door",
                "metal gate door", "barred door", "grille door", "iron gate"]
PROMPTS_ARCHI = [None]           # ArchiVision 不吃文本提示


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a1 = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    a2 = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, a1 + a2 - inter)


def nms(items, thr=0.5):
    items = sorted(items, key=lambda t: -t[1])
    keep = []
    for box, sc, lab, src in items:
        if all(iou(box, k[0]) <= thr for k in keep):
            keep.append((box, sc, lab, src))
    return keep


def complete(box, sc_px_per_m, min_h=1.70, max_aspect=1.80):
    w = (box[2] - box[0]) / sc_px_per_m
    h = (box[3] - box[1]) / sc_px_per_m
    if h < min_h:
        return False
    if w / max(h, 1e-6) > max_aspect:
        return False
    return True


class Detector:
    def __init__(self, method: str, device: str = "0"):
        self.method = method
        if method == "dino":
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            import torch
            self.torch = torch
            self.proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                "IDEA-Research/grounding-dino-tiny").to(self.device).eval()
        else:
            from ultralytics import YOLO
            root = Path(__file__).resolve().parents[1]
            self.model = YOLO(str(root / "third_party/archivision_yolo/weights/best.pt"))
            self.names = self.model.names
            self.device = device

    def run(self, bgr, prompts, box_thr=0.25, text_thr=0.10):
        """返回 [(box_in_crop, score, label)]。"""
        out = []
        if self.method == "dino":
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for p in prompts:
                txt = p if p.endswith(".") else p + "."
                inp = self.proc(images=rgb, text=txt, return_tensors="pt").to(self.device)
                with self.torch.no_grad():
                    o = self.model(**inp)
                r = self.proc.post_process_grounded_object_detection(
                    o, inp.input_ids, box_threshold=box_thr,
                    text_threshold=text_thr,
                    target_sizes=[(bgr.shape[0], bgr.shape[1])])[0]
                for b, s, l in zip(r["boxes"], r["scores"], r["labels"]):
                    out.append(([float(v) for v in b], float(s), str(l)))
        else:
            res = self.model.predict(bgr, conf=box_thr, imgsz=960,
                                     device=self.device, verbose=False)[0]
            if res.boxes is not None and len(res.boxes):
                xy = res.boxes.xyxy.cpu().numpy()
                cf = res.boxes.conf.cpu().numpy()
                cl = res.boxes.cls.cpu().numpy().astype(int)
                for i in range(len(xy)):
                    name = (self.names.get(int(cl[i]), cl[i])
                            if isinstance(self.names, dict) else self.names[int(cl[i])])
                    if str(name).lower() != "door":
                        continue
                    out.append(([float(v) for v in xy[i]], float(cf[i]), "door"))
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["dino", "archi"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--band-frac", type=float, default=0.62,
                    help="一层条带占墙高比例（含向上余量）")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--tile-w", type=int, default=0,
                    help="放大后每块的宽度（像素）；0=不切块，整条带一次推理")
    ap.add_argument("--overlap", type=float, default=0.30)
    ap.add_argument("--box-thr", type=float, default=0.25)
    ap.add_argument("--text-thr", type=float, default=0.10)
    ap.add_argument("--min-valid-wall", type=float, default=0.45,
                    help="该墙有效墙面低于此比例就不当主楼墙检门（如棚顶为主）")
    ap.add_argument("--no-refine", action="store_true",
                    help="不做残框补检（高置信策略下不需要）")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    run = Path(args.run).resolve()
    meta = json.loads((run / "ortho" / "walls.json").read_text(encoding="utf-8"))
    walls = {w["file"]: w for w in meta["walls"]}
    only = [s.strip() for s in args.only.split(",") if s.strip()]

    det = Detector(args.method, "0")
    out_dir = run / ("method1_archivision" if args.method == "archi"
                     else "method2_groundingdino")
    (out_dir / "json").mkdir(parents=True, exist_ok=True)
    prompts = PROMPTS_DINO if args.method == "dino" else PROMPTS_ARCHI

    index = {"method": args.method, "band_frac": args.band_frac,
             "scale": args.scale, "tile_w": args.tile_w,
             "overlap": args.overlap, "prompts": prompts, "walls": []}

    for wf, w in sorted(walls.items()):
        stem = Path(wf).stem
        if only and stem not in only:
            continue
        img = cv2.imread(str(run / "ortho_filled" / wf))
        mask = cv2.imread(str(run / "ortho_mask" / (stem + ".png")),
                          cv2.IMREAD_GRAYSCALE)
        H, W = img.shape[:2]
        sc = float(w["scale_px_per_m"])
        gr = int(w.get("ground_row", H))
        valid = float(np.mean(mask > 0)) if mask is not None else 1.0
        rec = {"wall": wf, "valid_ratio": round(valid, 3),
               "ground_row": gr, "length_m": round(float(w["length_m"]), 2),
               "passes": {}}
        if valid < args.min_valid_wall:
            rec["skipped"] = f"有效墙面仅{valid:.0%}，不作为主楼墙检门"
            (out_dir / "json" / (stem + ".json")).write_text(
                json.dumps({"image": wf, "detections": [], "skipped": rec["skipped"]},
                           ensure_ascii=False, indent=1), encoding="utf-8")
            index["walls"].append(rec)
            print(f"{wf}: 跳过（有效墙面 {valid:.0%}）")
            continue

        pools = []
        # 1) 整墙
        for b, s, l in det.run(img, prompts, args.box_thr, args.text_thr):
            pools.append((b, s, l, "full"))
        rec["passes"]["full"] = len(pools)

        # 2) 一层条带：放大 + 水平重叠分块
        top = max(0, int(round(gr - args.band_frac * H)))
        band = img[top:min(H, gr + 2), :]
        if band.shape[0] >= 64:
            band2 = cv2.resize(band, None, fx=args.scale, fy=args.scale,
                               interpolation=cv2.INTER_CUBIC)
            bh, bw = band2.shape[:2]
            tw = min(bw, args.tile_w) if args.tile_w > 0 else bw
            step = max(1, int(tw * (1 - args.overlap)))
            xs = list(range(0, max(1, bw - tw + 1), step)) or [0]
            if args.tile_w > 0 and xs[-1] + tw < bw:
                xs.append(max(0, bw - tw))
            n_band = 0
            for x0 in xs:
                sub = band2[:, x0:x0 + tw]
                if sub.shape[1] < 64:
                    continue
                for b, s, l in det.run(sub, prompts, args.box_thr, args.text_thr):
                    bb = [b[0] / args.scale + x0 / args.scale,
                          b[1] / args.scale + top,
                          b[2] / args.scale + x0 / args.scale,
                          b[3] / args.scale + top]
                    pools.append((bb, s, l, "band"))
                    n_band += 1
            rec["passes"]["band_tiles"] = len(xs)
            rec["passes"]["band_boxes"] = n_band

        # 3) 残框补检：条带里不完整的框，就地裁高图重检
        merged = nms(pools)
        cand = [t for t in merged if t[0][3] >= gr - args.band_frac * H]
        n_ref = 0
        for box, _s, _l, _src in ([] if args.no_refine else cand):
            if complete(box, sc):
                continue
            bx1, by1, bx2, by2 = box
            wpx = max(1.0, bx2 - bx1)
            rx1 = int(max(0, bx1 - 0.45 * wpx))
            rx2 = int(min(W, bx2 + 0.45 * wpx))
            ry1 = max(0, int(round(gr - args.band_frac * H)))
            ry2 = min(H, gr + 2)
            if rx2 - rx1 < 48 or ry2 - ry1 < 64:
                continue
            patch = img[ry1:ry2, rx1:rx2]
            patch2 = cv2.resize(patch, None, fx=args.scale, fy=args.scale,
                                interpolation=cv2.INTER_CUBIC)
            for b, s, l in det.run(patch2, prompts, args.box_thr, args.text_thr):
                bb = [b[0] / args.scale + rx1, b[1] / args.scale + ry1,
                      b[2] / args.scale + rx1, b[3] / args.scale + ry1]
                # 新框要覆盖原残框的中心
                cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                if bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]:
                    pools.append((bb, s, l, "refine"))
                    n_ref += 1
        rec["passes"]["refine_boxes"] = n_ref

        final = nms(pools)
        dets = [{"class": l, "score": round(s, 4),
                 "box_px": [round(v, 1) for v in b], "src": src}
                for b, s, l, src in final]
        (out_dir / "json" / (stem + ".json")).write_text(
            json.dumps({"image": wf, "detections": dets, "passes": rec["passes"]},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        rec["boxes"] = len(dets)
        index["walls"].append(rec)
        print(f"{wf}: full {rec['passes'].get('full',0)} / band {rec['passes'].get('band_boxes',0)} "
              f"/ refine {n_ref} -> {len(dets)} 框（有效墙面 {valid:.0%}）")

    (out_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
