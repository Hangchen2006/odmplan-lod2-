# -*- coding: utf-8 -*-
"""把两种方法的检门结果并排拼在一张图上，并汇总每面墙的检出数。

用法：
  python tools/door_compare.py --run output/xxx_doordet_20261203_2150
产出：
  <run>/compare/wall_XX.jpg   （正射 | 方法一 | 方法二）
  <run>/summary.json          （每面墙两种方法的门数、分数、米制位置）
  <run>/compare/sheet.jpg     （全部墙的缩略总览）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


MIN_W, MAX_W = 0.60, 2.60      # 室外门的常见宽度范围（m）
MIN_H, MAX_H = 1.40, 3.20      # 常见高度范围（m）
BOTTOM_TOL = 1.00              # 门底应贴地：距地面不超过该值（m）


def _door_prior_ok(d: dict, ground: float) -> bool:
    """通用的“门”物理先验：尺寸合理、底边贴地。不看建筑具体尺寸。"""
    cm = d.get("center_m")
    if not cm:
        return True                # 没有米制信息就不筛，保留
    _u, y, w, h = cm
    if not (MIN_W <= w <= MAX_W and MIN_H <= h <= MAX_H):
        return False
    bottom = y - h * 0.5
    return bottom <= ground + BOTTOM_TOL


def _load_json(p: Path) -> dict:
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run).resolve()
    ortho = run / "ortho"
    meta = _load_json(ortho / "walls.json")
    ground = float(meta.get("ground_y", 0.0) or 0.0)
    walls = (meta.get("walls") or [])
    m1_dir = run / "method1_archivision"
    m2_dir = run / "method2_groundingdino"
    comp = run / "compare"
    comp.mkdir(parents=True, exist_ok=True)

    summary = {"run": run.name, "walls": []}
    thumbs = []
    for w in walls:
        name = w["file"]
        o = cv2.imread(str(ortho / name))
        v1 = cv2.imread(str(m1_dir / ("vis_" + name)))
        v2 = cv2.imread(str(m2_dir / ("vis_" + name)))
        raw1 = _load_json(m1_dir / "json" / (Path(name).stem + ".json")).get("detections", [])
        raw2 = _load_json(m2_dir / "json" / (Path(name).stem + ".json")).get("detections", [])
        d1 = [d for d in raw1 if _door_prior_ok(d, ground)]
        d2 = [d for d in raw2 if _door_prior_ok(d, ground)]
        pads = []
        for _img, label, dets in ((v1, "M1 archivision (filtered)", d1),
                                  (v2, "M2 grounding-dino (filtered)", d2)):
            base = o.copy()
            for d in dets:
                x1, y1, x2, y2 = [int(round(v)) for v in d["box_px"]]
                col = (0, 255, 0) if label.startswith("M1") else (0, 200, 255)
                cv2.rectangle(base, (x1, y1), (x2, y2), col, 2)
                cv2.putText(base, "%.2f" % d["score"], (x1 + 2, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            base = cv2.copyMakeBorder(base, 26, 0, 0, 0, cv2.BORDER_CONSTANT,
                                      value=(22, 22, 26))
            tag = label if not dets else f"{label}  n={len(dets)}"
            cv2.putText(base, tag, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 220, 255), 1, cv2.LINE_AA)
            pads.append(base)
        pads.insert(0, cv2.copyMakeBorder(o.copy(), 26, 0, 0, 0, cv2.BORDER_CONSTANT,
                                          value=(22, 22, 26)))
        cv2.putText(pads[0], "ortho", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 220, 255), 1, cv2.LINE_AA)
        row = np.hstack([pads[0], np.full((pads[0].shape[0], 6, 3), 60, np.uint8),
                         pads[1], np.full((pads[1].shape[0], 6, 3), 60, np.uint8),
                         pads[2]])
        cv2.imwrite(str(comp / name), row)
        s = max(1.0, 420.0 / row.shape[1])
        thumbs.append(cv2.resize(row, (int(row.shape[1] * s), int(row.shape[0] * s))))
        summary["walls"].append({
            "wall": name, "length_m": w.get("length_m"),
            "M1_archivision": {"raw": len(raw1), "count": len(d1),
                               "detections": [{"score": d["score"],
                                               "box_px": d["box_px"],
                                               "center_m": d.get("center_m")}
                                              for d in d1]},
            "M2_groundingdino": {"raw": len(raw2), "count": len(d2),
                                 "detections": [{"score": d["score"],
                                                 "box_px": d["box_px"],
                                                 "center_m": d.get("center_m")}
                                                for d in d2]}})
        print(f"{name}: M1 {len(raw1)}->{len(d1)}  M2 {len(raw2)}->{len(d2)}")

    summary["totals"] = {
        "M1_archivision": sum(x["M1_archivision"]["count"] for x in summary["walls"]),
        "M1_archivision_raw": sum(x["M1_archivision"]["raw"] for x in summary["walls"]),
        "M2_groundingdino": sum(x["M2_groundingdino"]["count"] for x in summary["walls"]),
        "M2_groundingdino_raw": sum(x["M2_groundingdino"]["raw"] for x in summary["walls"]),
        "prior": {"min_w": MIN_W, "max_w": MAX_W, "min_h": MIN_H, "max_h": MAX_H,
                  "bottom_tol_m": BOTTOM_TOL, "ground_y": ground}}
    (run / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    if thumbs:
        W = min(1500, max(t.shape[1] for t in thumbs))
        rows = []
        for t in thumbs:
            if t.shape[1] > W:
                k = W / t.shape[1]
                t = cv2.resize(t, (W, int(t.shape[0] * k)))
            pad = np.full((t.shape[0], W - t.shape[1], 3), 30, np.uint8)
            rows.append(np.hstack([t, pad]))
        cv2.imwrite(str(comp / "sheet.jpg"), np.vstack(rows))
    print("totals", summary["totals"], "->", comp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
