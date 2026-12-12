# -*- coding: utf-8 -*-
"""按“通则”过滤两种方法的检门结果，并出过滤前后的对照图。

过滤条件（都不看具体建筑尺寸/方位）：
  1) 框要落在有效墙面上：与掩膜（ortho_mask）重叠不足的丢掉
  2) 一层开口：框的底边必须落到墙脚附近（允许门外有栅、有门槛）
  3) 尺寸像门：高 1.5–3.6 m、宽 ≥0.6 m（不设宽度上限，折叠铁门可以很宽）
  4) 顶边不能高过檐口

刻意不做的事：
  · 不用“与窗检结果重叠”来删框（防盗栅常被窗检测器当成窗）
  · 不因为开口看着像栅窗就丢一层的框
  · 不写死任何医务室的尺寸/坐标/朝向

用法：
  python tools/door_filter.py --run output/xxx_doordet_2026xxxx_xxxx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# 通用阈值（米）
MIN_W = 0.60
MIN_H = 1.70
MAX_H = 3.60
BOTTOM_LO = -0.60      # 允许框底低于墙脚（贴合误差/门前有台阶）
BOTTOM_HI = 0.45       # 框底距墙脚的最大高度：门是落地的，窗外有窗台
MIN_VALID = 0.45       # 框内有效墙面占比下限
MAX_ASPECT = 1.80      # 过扁的宽盒子不算门
SILL_BAND_M = 0.35     # 框下方这段里若还是墙面/空调，判为窗台
WALL_LIKE_MAX = 0.55   # 该带里“墙面/空调”像素占比超过这个就丢


def _load(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _valid_ratio(mask, box) -> float:
    if mask is None:
        return 1.0
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    sub = mask[y1:y2 + 1, x1:x2 + 1]
    return float(np.mean(sub > 0)) if sub.size else 0.0


def _wall_like_ratio(img, box, scale: float, band_m: float = SILL_BAND_M):
    """框正下方一条带里，像墙面/空调（亮且低饱和）的像素占比。

    框已经贴到图像底边（下面没像素）时返回 0，视为落地。
    """
    if img is None:
        return 0.0
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    y0 = min(h - 1, y2 + 1)
    y1b = min(h, y2 + 1 + max(2, int(round(band_m * scale))))
    if y1b <= y0 + 1:
        return 0.0
    xa, xb = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
    if xb <= xa:
        return 0.0
    patch = img[y0:y1b, xa:xb]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    bright = hsv[:, :, 2] > 135
    low_sat = hsv[:, :, 1] < 70
    return float(np.mean(bright & low_sat))


def judge(det: dict, wall: dict, mask, ground: float,
          eaves_top: float = 0.0, ortho=None) -> tuple[bool, str]:
    """返回 (保留?, 原因)。det['box_px'] 为像素框，wall 提供比例与檐口。"""
    sc = float(wall.get("scale_px_per_m") or 0)
    if sc <= 0:
        return False, "无比例"
    eaves = float(wall.get("eaves_y", eaves_top) or eaves_top)
    x1, y1, x2, y2 = [float(v) for v in det["box_px"]]
    w_m = (x2 - x1) / sc
    h_m = (y2 - y1) / sc
    bottom_m = eaves - y2 / sc          # 框底边的高程
    top_m = eaves - y1 / sc
    vr = _valid_ratio(mask, det["box_px"])
    u_off = float(wall.get("u_offset_m", 0) or 0)
    u_c = 0.5 * (x1 + x2) / sc + u_off
    y_c = eaves - 0.5 * (y1 + y2) / sc
    det["center_m"] = [round(u_c, 3), round(y_c, 3), round(w_m, 3), round(h_m, 3)]
    det["_geom"] = {"w_m": round(w_m, 3), "h_m": round(h_m, 3),
                    "bottom_m": round(bottom_m, 3), "top_m": round(top_m, 3),
                    "valid_ratio": round(vr, 3),
                    "above_ground": round(bottom_m - ground, 3),
                    "u_center_m": round(u_c, 3)}
    if vr < MIN_VALID:
        return False, f"有效墙面仅{vr:.0%}"
    if not (MIN_W <= w_m):
        return False, f"宽{w_m:.2f}m过窄"
    if not (MIN_H <= h_m <= MAX_H):
        return False, f"高{h_m:.2f}m不合"
    rel = bottom_m - ground
    if not (BOTTOM_LO <= rel <= BOTTOM_HI):
        return False, f"底边离墙脚{rel:.2f}m（未贴地，判为窗/上层开口）"
    sill = _wall_like_ratio(ortho, det["box_px"], sc)
    det["_geom"]["below_wall_ratio"] = round(sill, 3)
    if sill > WALL_LIKE_MAX:
        return False, f"框下仍有墙面/空调（{sill:.0%}），是窗台不是门"
    if w_m / max(h_m, 1e-6) > MAX_ASPECT:
        return False, f"过扁（宽高比{w_m / max(h_m, 1e-6):.2f}）"
    if top_m > eaves - 0.10:
        return False, "顶边高过檐口"
    return True, "一层落地开口"


def draw(img, dets, color, thick, label_score=True, dashed=False):
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box_px"]]
        if dashed:
            for x in range(x1, x2, 14):
                cv2.line(out, (x, y1), (min(x + 7, x2), y1), color, thick)
                cv2.line(out, (x, y2), (min(x + 7, x2), y2), color, thick)
            for y in range(y1, y2, 14):
                cv2.line(out, (x1, y), (x1, min(y + 7, y2)), color, thick)
                cv2.line(out, (x2, y), (x2, min(y + 7, y2)), color, thick)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        if label_score:
            cv2.putText(out, "%.2f" % d.get("score", 0), (x1 + 2, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run).resolve()
    meta = _load(run / "ortho" / "walls.json")
    ground = float(meta.get("ground_y", 0) or 0)
    eaves_top = float(meta.get("eaves_y", 0) or 0)
    walls = {w["file"]: w for w in (meta.get("walls") or [])}
    cmp_dir = run / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)

    methods = [("method1_archivision", "M1 archivision", (60, 200, 60)),
               ("method2_groundingdino", "M2 grounding-dino", (0, 170, 255))]
    summary = {"run": run.name, "rules": {
        "min_w_m": MIN_W, "min_h_m": MIN_H, "max_h_m": MAX_H,
        "bottom_above_ground_m": [BOTTOM_LO, BOTTOM_HI],
        "max_aspect": MAX_ASPECT, "sill_band_m": SILL_BAND_M,
        "below_wall_ratio_max": WALL_LIKE_MAX,
        "min_valid_ratio": MIN_VALID,
        "note": "一层落地开口一律按门保留；不用窗检结果删门"},
        "walls": []}

    for name, label, color in methods:
        mdir = run / name
        (mdir / "json_filtered").mkdir(parents=True, exist_ok=True)
        (mdir / "vis_kept").mkdir(parents=True, exist_ok=True)
        (mdir / "vis_raw").mkdir(parents=True, exist_ok=True)

    for wf, wall in sorted(walls.items()):
        stem = Path(wf).stem
        ortho = cv2.imread(str(run / "ortho" / wf))
        mask = cv2.imread(str(run / "ortho_mask" / (stem + ".png")),
                          cv2.IMREAD_GRAYSCALE)
        rec = {"wall": wf, "length_m": round(float(wall.get("length_m", 0)), 2)}
        panels_raw, panels_kept = [], []
        for name, label, color in methods:
            dets = _load(run / name / "json" / (stem + ".json")).get("detections", [])
            kept = []
            for d in dets:
                ok, why = judge(d, wall, mask, ground, eaves_top, ortho)
                d["kept"] = bool(ok)
                d["reason"] = why
                if ok:
                    kept.append(d)
            out = {"image": wf, "method": name,
                   "px_per_m": wall.get("scale_px_per_m"),
                   "ground_y": ground, "detections": dets,
                   "kept": len(kept), "raw": len(dets)}
            (run / name / "json_filtered" / (stem + ".json")).write_text(
                json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            vis_raw = draw(ortho, dets, (60, 60, 255), 1, True, dashed=False)
            vis_kept = draw(ortho, kept, color, 3, True)
            cv2.imwrite(str(run / name / "vis_raw" / (stem + ".jpg")), vis_raw)
            cv2.imwrite(str(run / name / "vis_kept" / (stem + ".jpg")), vis_kept)
            rec[name] = {"raw": len(dets), "kept": len(kept),
                         "kept_detail": [{"score": d["score"],
                                          "box_px": d["box_px"],
                                          "center_m": d["center_m"],
                                          "geom": d["_geom"],
                                          "level": ("贴地" if d["_geom"]["above_ground"] <= 0.60
                                                    else "有窗台"),
                                          "class": d.get("class")} for d in kept],
                         "dropped": [{"score": d["score"], "reason": d["reason"],
                                      "geom": d["_geom"]}
                                     for d in dets if not d["kept"]]}
            panels_raw.append(vis_raw)
            panels_kept.append(vis_kept)
            print(f"{wf} {label}: raw {len(dets)} -> kept {len(kept)}")
        # 2x3 对照：上排 M1（raw|kept），下排 M2（raw|kept），左侧原图
        def _lab(im, txt):
            im = cv2.copyMakeBorder(im, 26, 0, 0, 0, cv2.BORDER_CONSTANT,
                                    value=(20, 20, 24))
            cv2.putText(im, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 220, 255), 1, cv2.LINE_AA)
            return im
        o = _lab(ortho.copy(), "ortho")
        r1 = _lab(panels_raw[0], f"M1 raw {rec[methods[0][0]]['raw']}")
        k1 = _lab(panels_kept[0], f"M1 kept {rec[methods[0][0]]['kept']}")
        r2 = _lab(panels_raw[1], f"M2 raw {rec[methods[1][0]]['raw']}")
        k2 = _lab(panels_kept[1], f"M2 kept {rec[methods[1][0]]['kept']}")
        gap = np.full((o.shape[0], 6, 3), 70, np.uint8)
        row1 = np.hstack([o, gap, r1, gap, k1])
        row2 = np.hstack([o, gap, r2, gap, k2])
        cv2.imwrite(str(cmp_dir / wf), np.vstack([row1, row2]))
        summary["walls"].append(rec)

    summary["totals"] = {
        m[0]: {"raw": sum(w[m[0]]["raw"] for w in summary["walls"]),
               "kept": sum(w[m[0]]["kept"] for w in summary["walls"])}
        for m in methods}
    (run / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("totals", summary["totals"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
