# -*- coding: utf-8 -*-
"""门检测过滤 v2：允许“向下扩到地面线”，其余通则照旧。

流程（两种方法同一套）：
  1) 框与有效墙面重叠 ≥45%
  2) 框必须落在一层条带内（底部在墙脚以上 band_frac×墙高 以内）
  3) 框底到墙脚之间：
       · 已经贴地（≤0.45m）→ 原样保留
       · 中间看不到墙面/空调（wall-like ≤55%）→ **向下扩到地面线**，标记 extended
       · 中间是窗台/墙面/空调 → 丢掉，禁止扩展
  4) 扩展后复核：高 1.7–3.6m、宽 ≥0.6m、宽高比 ≤1.8、顶边不高于檐口
  5) 地面线来自 walls.json 的 ground_row（在完整正射上量的，不在裁图上量）

用法：python tools/door_filter_v2.py --run output/xxx_doordet_xxxx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

MIN_W, MAX_W = 0.60, 99.0
MIN_H, MAX_H = 1.70, 3.60
MAX_ASPECT = 1.80
MIN_VALID = 0.45
GROUNDED_TOL = 0.45      # 与墙脚相差多少以内算“已经贴地”
BAND_FRAC = 0.38         # 一层条带占墙高比例（与检测时一致）
WALL_LIKE_MAX = 0.55     # 框下带里墙面/空调占比超过它就禁止扩展
SIDE_WALL_MIN = 0.35     # 框左右两侧至少有一侧是墙面（开口应嵌在墙里）
SIDE_STRIP_M = 0.35
WALL_LIKE_V = 135
WALL_LIKE_S = 70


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


def _wall_like(img, x1, x2, y1, y2) -> float:
    if img is None:
        return 0.0
    h, w = img.shape[:2]
    x1, x2 = max(0, min(int(x1), w - 1)), max(0, min(int(x2), w - 1))
    y1, y2 = max(0, min(int(y1), h - 1)), max(0, min(int(y2), h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return float(np.mean((hsv[:, :, 2] > WALL_LIKE_V) & (hsv[:, :, 1] < WALL_LIKE_S)))


def judge(det: dict, wall: dict, mask, ortho) -> tuple[bool, str, dict]:
    sc = float(wall.get("scale_px_per_m") or 0)
    if sc <= 0:
        return False, "无比例", {}
    eaves = float(wall.get("eaves_y", 0) or 0)
    ground_row = int(wall.get("ground_row", ortho.shape[0] if ortho is not None else 0))
    H = float(ortho.shape[0]) if ortho is not None else 1.0
    x1, y1, x2, y2 = [float(v) for v in det["box_px"]]
    w_m = (x2 - x1) / sc
    vr = _valid_ratio(mask, det["box_px"])
    info = {"valid_ratio": round(vr, 3), "w_m": round(w_m, 3),
            "bottom_row": int(round(y2)), "ground_row": ground_row}

    if vr < MIN_VALID:
        return False, f"有效墙面仅{vr:.0%}", info
    if w_m < MIN_W:
        return False, f"宽{w_m:.2f}m过窄", info

    # 一层条带：框底不能高于 墙脚 - band_frac*H
    band_top = ground_row - BAND_FRAC * H
    if y2 < band_top:
        info["above_ground_m"] = round((ground_row - y2) / sc, 2)
        return False, f"框底在墙脚以上{(ground_row - y2) / sc:.2f}m，非一层", info

    gap_px = ground_row - y2
    gap_m = gap_px / sc
    info["gap_m"] = round(gap_m, 2)
    if gap_px <= GROUNDED_TOL * sc:
        info["extended"] = False
        info["gap_wall_ratio"] = round(_wall_like(ortho, x1, x2, y2, ground_row), 3)
    else:
        ratio = _wall_like(ortho, x1, x2, y2, ground_row)
        info["gap_wall_ratio"] = round(ratio, 3)
        if ratio > WALL_LIKE_MAX:
            return False, f"框下{_wall_like(ortho, x1, x2, y2, ground_row):.0%}是墙面/空调（窗台），不扩展", info
        y2 = float(ground_row)          # 向下扩到地面线
        info["extended"] = True
        info["extend_m"] = round(gap_m, 2)

    h_m = (y2 - y1) / sc
    info["h_m"] = round(h_m, 3)
    info["aspect"] = round(w_m / max(h_m, 1e-6), 2)
    if not (MIN_H <= h_m <= MAX_H):
        return False, f"扩展后高{h_m:.2f}m不合", info
    if w_m / max(h_m, 1e-6) > MAX_ASPECT:
        return False, f"过扁（宽高比{w_m / max(h_m, 1e-6):.2f}）", info
    top_m = eaves - y1 / sc
    if top_m > eaves - 0.10:
        return False, "顶边高过檐口", info

    # 开口应嵌在墙里：左右至少一侧在框中部高度是墙面
    sw = max(2, int(round(SIDE_STRIP_M * sc)))
    ymid1, ymid2 = int(y1 + 0.25 * (y2 - y1)), int(y1 + 0.75 * (y2 - y1))
    left = _wall_like(ortho, x1 - sw, x1, ymid1, ymid2)
    right = _wall_like(ortho, x2, x2 + sw, ymid1, ymid2)
    info["side_wall"] = [round(left, 2), round(right, 2)]
    if max(left, right) < SIDE_WALL_MIN:
        return False, f"左右都不是墙面（{left:.0%}/{right:.0%}），判为屋面/前景误检", info

    det["box_px_final"] = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    u_off = float(wall.get("u_offset_m", 0) or 0)
    u_c = 0.5 * (x1 + x2) / sc + u_off
    y_c = eaves - 0.5 * (y1 + y2) / sc
    det["center_m"] = [round(u_c, 3), round(y_c, 3), round(w_m, 3), round(h_m, 3)]
    return True, ("扩展后落地" if info.get("extended") else "本就贴地"), info


def draw(img, dets, color, thick, use_final=True):
    out = img.copy()
    for d in dets:
        box = d.get("box_px_final") if (use_final and d.get("box_px_final")) else d["box_px"]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        tag = "%.2f" % d.get("score", 0)
        if d.get("_info", {}).get("extended"):
            tag += " +ext"
        cv2.putText(out, tag, (x1 + 2, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run).resolve()
    meta = _load(run / "ortho" / "walls.json")
    walls = {w["file"]: w for w in (meta.get("walls") or [])}
    cmp_dir = run / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)

    methods = [("method1_archivision", "M1 archivision", (60, 200, 60)),
               ("method2_groundingdino", "M2 grounding-dino", (0, 170, 255))]
    for name, _l, _c in methods:
        for sub in ("json_filtered", "vis_raw", "vis_kept"):
            (run / name / sub).mkdir(parents=True, exist_ok=True)

    summary = {"run": run.name, "rules": {
        "band_frac": BAND_FRAC, "grounded_tol_m": GROUNDED_TOL,
        "wall_like_max": WALL_LIKE_MAX, "min_w_m": MIN_W,
        "h_m": [MIN_H, MAX_H], "max_aspect": MAX_ASPECT,
        "min_valid_ratio": MIN_VALID,
        "note": "一层条带内、框下无窗台/墙面/空调时可向下扩到地面线并标记 extended"},
        "walls": []}

    for wf, wall in sorted(walls.items()):
        stem = Path(wf).stem
        ortho = cv2.imread(str(run / "ortho" / wf))
        mask = cv2.imread(str(run / "ortho_mask" / (stem + ".png")),
                          cv2.IMREAD_GRAYSCALE)
        rec = {"wall": wf, "length_m": round(float(wall.get("length_m", 0)), 2),
               "ground_row": wall.get("ground_row")}
        raws, kepts = [], []
        for name, label, color in methods:
            dets = _load(run / name / "json" / (stem + ".json")).get("detections", [])
            kept = []
            for d in dets:
                ok, why, info = judge(d, wall, mask, ortho)
                d["kept"] = bool(ok)
                d["reason"] = why
                d["_info"] = info
                if ok:
                    kept.append(d)
            (run / name / "json_filtered" / (stem + ".json")).write_text(
                json.dumps({"image": wf, "method": name,
                            "px_per_m": wall.get("scale_px_per_m"),
                            "ground_row": wall.get("ground_row"),
                            "detections": dets, "raw": len(dets),
                            "kept": len(kept)},
                           ensure_ascii=False, indent=1), encoding="utf-8")
            raws.append(draw(ortho, dets, (60, 60, 255), 1))
            kepts.append(draw(ortho, kept, color, 3))
            cv2.imwrite(str(run / name / "vis_raw" / (stem + ".jpg")), raws[-1])
            cv2.imwrite(str(run / name / "vis_kept" / (stem + ".jpg")), kepts[-1])
            rec[name] = {"raw": len(dets), "kept": len(kept),
                         "kept_detail": [{"score": d["score"],
                                          "class": d.get("class"),
                                          "extended": bool(d["_info"].get("extended")),
                                          "center_m": d["center_m"],
                                          "box_px_final": d["box_px_final"],
                                          "info": d["_info"]} for d in kept],
                         "dropped": [{"score": d["score"], "reason": d["reason"],
                                      "info": d["_info"]}
                                     for d in dets if not d["kept"]]}
            print(f"{wf} {label}: raw {len(dets)} -> kept {len(kept)}")
        def _lab(im, txt):
            im = cv2.copyMakeBorder(im, 26, 0, 0, 0, cv2.BORDER_CONSTANT,
                                    value=(20, 20, 24))
            cv2.putText(im, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 220, 255), 1, cv2.LINE_AA)
            return im
        o = _lab(ortho.copy(), "ortho")
        gap = np.full((o.shape[0], 6, 3), 70, np.uint8)
        row1 = np.hstack([o, gap, _lab(raws[0], f"M1 raw {rec[methods[0][0]]['raw']}"),
                          gap, _lab(kepts[0], f"M1 kept {rec[methods[0][0]]['kept']}")])
        row2 = np.hstack([o, gap, _lab(raws[1], f"M2 raw {rec[methods[1][0]]['raw']}"),
                          gap, _lab(kepts[1], f"M2 kept {rec[methods[1][0]]['kept']}")])
        cv2.imwrite(str(cmp_dir / wf), np.vstack([row1, row2]))
        summary["walls"].append(rec)

    summary["totals"] = {
        m[0]: {"raw": sum(w[m[0]]["raw"] for w in summary["walls"]),
               "kept": sum(w[m[0]]["kept"] for w in summary["walls"]),
               "extended": sum(1 for w in summary["walls"]
                               for d in w[m[0]]["kept_detail"] if d["extended"])}
        for m in methods}
    (run / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("totals", summary["totals"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
