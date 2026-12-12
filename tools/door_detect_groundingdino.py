# -*- coding: utf-8 -*-
"""方法二（对照）：Grounding DINO 零样本，文本提示 door。

与 YOLO-World 同属开放词汇；实测 YOLO-World 在这批整流立面上 door 类得分为 0，
所以方法二以 Grounding DINO 为准，YOLO-World 的结果保留在 method2_yoloworld/ 作对照。

跑在独立的 conda 环境（torch + transformers），不进软件用的 Python 3.12。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _door_io import (box_to_wall_coords, collect_wall, draw_detections,
                      dump_json, invalid_ratio, load_walls, to_pixels_meta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--prompt", default="door.|metal door.",
                    help="多个提示用 | 分隔，逐个单独推理再按 IoU 合并"
                         "（拼成一个字符串会让类别混淆，实测更差）")
    ap.add_argument("--box-threshold", type=float, default=0.20)
    ap.add_argument("--text-threshold", type=float, default=0.15)
    ap.add_argument("--half", action="store_true",
                    help="再按左右半幅各跑一遍（前景遮挡严重时提高召回）")
    ap.add_argument("--band-frac", type=float, default=0.0,
                    help="一层条带高度占墙面高度的比例（0=不跑条带）")
    ap.add_argument("--band-prompts", default="folding door|security door|metal gate door",
                    help="一层条带额外提示（| 分隔）")
    ap.add_argument("--tile", type=int, default=0,
                    help="按该边长切块检测（0=整图）")
    ap.add_argument("--tile-overlap", type=float, default=0.25)
    ap.add_argument("--max-invalid", type=float, default=0.30,
                    help="框内无效（无观测）像素占比上限，超过则丢弃")
    args = ap.parse_args()

    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    ortho = Path(args.ortho)
    out = Path(args.out) / "method2_groundingdino"
    (out / "json").mkdir(parents=True, exist_ok=True)
    walls = load_walls(ortho)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model).to(device)
    model.eval()
    print(f"[M2] {args.model} on {device}, prompt={args.prompt!r}")

    index = {"method": "grounding-dino", "model": args.model,
             "prompt": args.prompt, "box_threshold": args.box_threshold,
             "text_threshold": args.text_threshold, "images": []}
    total = 0
    src_dir = ortho.parent / "ortho_filled"
    if not src_dir.is_dir():
        src_dir = ortho
    mask_dir = ortho.parent / "ortho_mask"
    print(f"[M2] 输入 {src_dir}")
    for p in sorted(src_dir.glob("*.jpg")):
        img = cv2.imread(str(p))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        crops = [(0, 0, W, H)]
        if args.tile and (W > args.tile or H > args.tile):
            step = max(1, int(args.tile * (1.0 - args.tile_overlap)))
            xs = list(range(0, max(1, W - args.tile + 1), step)) or [0]
            ys = list(range(0, max(1, H - args.tile + 1), step)) or [0]
            if xs[-1] + args.tile < W:
                xs.append(max(0, W - args.tile))
            if ys[-1] + args.tile < H:
                ys.append(max(0, H - args.tile))
            crops = [(x, y, min(W, x + args.tile), min(H, y + args.tile))
                     for y in ys for x in xs]

        pools = []
        for x0, y0, x1, y1 in crops:
            sub = rgb[y0:y1, x0:x1]
            if sub.shape[0] < 32 or sub.shape[1] < 32:
                continue
            for prompt in [x.strip() for x in args.prompt.split("|") if x.strip()]:
                txt = prompt if prompt.endswith(".") else prompt + "."
                inputs = proc(images=sub, text=txt, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                r = proc.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    target_sizes=[(sub.shape[0], sub.shape[1])])[0]
                for b, sc, lb in zip(r["boxes"], r["scores"], r["labels"]):
                    bb = [float(b[0]) + x0, float(b[1]) + y0,
                          float(b[2]) + x0, float(b[3]) + y0]
                    pools.append((bb, float(sc), str(lb)))
        # 同一条门被两次命中时按 IoU 合并，保留分高的
        pools.sort(key=lambda t: -t[1])
        kept = []
        for box, sc, lb in pools:
            dup = False
            for kb, _ks, _kl in kept:
                ix1, iy1 = max(box[0], kb[0]), max(box[1], kb[1])
                ix2, iy2 = min(box[2], kb[2]), min(box[3], kb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                a1 = (box[2] - box[0]) * (box[3] - box[1])
                a2 = (kb[2] - kb[0]) * (kb[3] - kb[1])
                if inter / max(1e-6, a1 + a2 - inter) > 0.5:
                    dup = True
                    break
            if not dup:
                kept.append((box, sc, lb))

        # ---- 半幅遍：左右各跑一次（给被前景遮挡的开口补召回）----
        if args.half:
            half_w = int(W * 0.6)
            spans = [(0, half_w), (W - half_w, W)]
            prompts = [x.strip() for x in args.prompt.split("|") if x.strip()]
            for (hx0, hx1) in spans:
                sub = rgb[:, hx0:hx1]
                if sub.shape[1] < 64:
                    continue
                for prompt in prompts:
                    txt = prompt if prompt.endswith(".") else prompt + "."
                    inputs = proc(images=sub, text=txt, return_tensors="pt").to(device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                    r = proc.post_process_grounded_object_detection(
                        outputs, inputs.input_ids, box_threshold=args.box_threshold,
                        text_threshold=args.text_threshold,
                        target_sizes=[(sub.shape[0], sub.shape[1])])[0]
                    for b, sc, lb in zip(r["boxes"], r["scores"], r["labels"]):
                        bb = [float(b[0]) + hx0, float(b[1]),
                              float(b[2]) + hx0, float(b[3])]
                        pools.append((bb, float(sc), str(lb)))
            pools.sort(key=lambda t: -t[1])
            kept = []
            for box, sc, lb in pools:
                dup = False
                for kb, _ks, _kl in kept:
                    ix1, iy1 = max(box[0], kb[0]), max(box[1], kb[1])
                    ix2, iy2 = min(box[2], kb[2]), min(box[3], kb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    a1 = (box[2] - box[0]) * (box[3] - box[1])
                    a2 = (kb[2] - kb[0]) * (kb[3] - kb[1])
                    if inter / max(1e-6, a1 + a2 - inter) > 0.5:
                        dup = True
                        break
                if not dup:
                    kept.append((box, sc, lb))

        # ---- 第二遍：只在一层条带上再检一次（相对比例切，不写死层高）----
        if args.band_frac and args.band_frac > 0:
            wall_meta = collect_wall(ortho, p.name, walls)
            gr = int(wall_meta.get("ground_row", H))
            frac = float(args.band_frac)
            top = max(0, int(round(gr - frac * H)))
            bot = min(H, max(gr, top + 32))
            if bot - top >= 48:
                band = rgb[top:bot, :]
                prompts = [x.strip() for x in args.band_prompts.split("|") if x.strip()]
                for prompt in prompts:
                    txt = prompt if prompt.endswith(".") else prompt + "."
                    inputs = proc(images=band, text=txt, return_tensors="pt").to(device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                    r = proc.post_process_grounded_object_detection(
                        outputs, inputs.input_ids, box_threshold=args.box_threshold,
                        text_threshold=args.text_threshold,
                        target_sizes=[(band.shape[0], band.shape[1])])[0]
                    for b, sc, lb in zip(r["boxes"], r["scores"], r["labels"]):
                        bb = [float(b[0]), float(b[1]) + top,
                              float(b[2]), float(b[3]) + top]
                        pools.append((bb, float(sc), str(lb)))
                pools.sort(key=lambda t: -t[1])
                kept = []
                for box, sc, lb in pools:
                    dup = False
                    for kb, _ks, _kl in kept:
                        ix1, iy1 = max(box[0], kb[0]), max(box[1], kb[1])
                        ix2, iy2 = min(box[2], kb[2]), min(box[3], kb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        a1 = (box[2] - box[0]) * (box[3] - box[1])
                        a2 = (kb[2] - kb[0]) * (kb[3] - kb[1])
                        if inter / max(1e-6, a1 + a2 - inter) > 0.5:
                            dup = True
                            break
                    if not dup:
                        kept.append((box, sc, lb))

        w = collect_wall(ortho, p.name, walls)
        scale, ground, eaves, u_off = (to_pixels_meta(w) if w
                                       else (0.0, 0.0, 0.0, 0.0))
        mask = None
        mp = mask_dir / (p.stem + ".png")
        if mp.exists():
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        dets = []
        for xy, score, label in kept:
            ir = invalid_ratio(mask, xy)
            if ir > args.max_invalid:
                continue
            d = {"class": str(label), "score": round(float(score), 4),
                 "box_px": [round(float(v), 1) for v in xy],
                 "invalid_ratio": round(ir, 3)}
            if scale:
                d["center_m"] = box_to_wall_coords(xy, scale, eaves, u_off)
            dets.append(d)
        total += len(dets)
        dump_json(out / "json" / (p.stem + ".json"), {
            "image": p.name, "method": "grounding_dino",
            "width_px": int(img.shape[1]), "height_px": int(img.shape[0]),
            "px_per_m": scale, "detections": dets})
        vis = draw_detections(img, dets, (0, 200, 255), "door ")
        cv2.imwrite(str(out / ("vis_" + p.name)), vis)
        index["images"].append({"image": p.name, "doors": len(dets)})
        print(f"  {p.name}: {len(dets)} door(s)")
    index["total"] = total
    dump_json(out / "index.json", index)
    print(f"[M2] 合计 {total} 扇门 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
