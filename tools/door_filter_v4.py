# -*- coding: utf-8 -*-
"""门检测过滤 v4：几何规则不变 + “两法共识”才自动保留。

几何过滤完全沿用 v3（未放宽）：
  有效墙面 ≥45% / 一层条带 / gap≤0.45 算贴地 / gap>0.45 需过“带内亮面≤30%+带色更像开口”
  / 高 1.7–3.2m / 宽 0.6–3.0m / 宽高比 ≤1.8 / 开口内部饱和度 ≤75 / 开口须嵌在墙里 /
  框中心须在墙长内；近重复去重

自动保留（auto_kept）额外要求：
  1) 两种方法框住同一开口：IoU ≥ 0.5
  2) 共识框是完整竖框：高 ≥1.7m、宽高比 ≤1.8、底边距地面线 ≤0.45m
  3) 两法分数都 ≥0.50（低分残框不能凑共识）

其余（单方法、过扁过矮、只盖下部、折叠门/栅门碎片）不自动保留，留给示意门。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from door_filter_v3 import judge, _load  # 复用未改动的几何判定

IOU_MIN = 0.50
SCORE_MIN = 0.50
GROUNDED_TOL = 0.45
MIN_H, MAX_ASPECT = 1.70, 1.80


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    a2 = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, a1 + a2 - inter)


def draw(img, dets, color, thick, use_final=True, prefix=""):
    out = img.copy()
    for d in dets:
        box = d.get("box_px_final") if (use_final and d.get("box_px_final")) else d["box_px"]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        tag = "%s%.2f" % (prefix, d.get("score", 0))
        if d.get("_info", {}).get("extended") and use_final:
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
    eaves_top = float(meta.get("eaves_y", 0) or 0)
    cmp_dir = run / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)

    m1_dir = run / "method1_archivision"
    m2_dir = run / "method2_groundingdino"
    for d in (m1_dir, m2_dir):
        for sub in ("json_filtered", "vis_raw", "vis_filtered", "vis_auto"):
            (d / sub).mkdir(parents=True, exist_ok=True)

    summary = {"run": run.name,
               "policy": {"iou_min": IOU_MIN, "score_min": SCORE_MIN,
                          "require_not_extended": True,
                          "grounded_tol_m": GROUNDED_TOL,
                          "min_h_m": MIN_H, "max_aspect": MAX_ASPECT,
                          "note": "只有两法共识的高置信完整竖框才 auto_kept，其余留给示意门"},
               "walls": []}

    for wf, wall in sorted(walls.items()):
        stem = Path(wf).stem
        ortho = cv2.imread(str(run / "ortho" / wf))
        mask = cv2.imread(str(run / "ortho_mask" / (stem + ".png")),
                          cv2.IMREAD_GRAYSCALE)
        rec = {"wall": wf, "length_m": round(float(wall.get("length_m", 0)), 2),
               "ground_row": wall.get("ground_row")}

        per = {}
        for name, mdir in (("M1", m1_dir), ("M2", m2_dir)):
            dets = _load(mdir / "json" / (stem + ".json")).get("detections", [])
            kept = []
            for d in dets:
                ok, why, info = judge(d, wall, mask, ortho)
                d["kept"] = bool(ok)
                d["reason"] = why
                d["_info"] = info
                d["method"] = name
                if ok:
                    kept.append(d)
            # 近重复去重（同 v3）
            kept.sort(key=lambda x: -x["score"])
            ded = []
            for x in kept:
                b = x.get("box_px_final") or x["box_px"]
                if all(iou(b, (e.get("box_px_final") or e["box_px"])) <= 0.35 for e in ded):
                    ded.append(x)
            per[name] = {"all": dets, "kept": ded}
            for x in dets:
                if x["kept"] and x not in ded:
                    x["kept"] = False
                    x["reason"] = "与更优框近重复，已合并"
            (mdir / "json_filtered" / (stem + ".json")).write_text(
                json.dumps({"image": wf, "method": name,
                            "detections": dets, "kept": len(ded)},
                           ensure_ascii=False, indent=1), encoding="utf-8")

        # ---- 共识判定 ----
        auto, left = [], []
        used2 = set()
        for a in per["M1"]["kept"]:
            ba = a.get("box_px_final") or a["box_px"]
            best, best_iou = None, 0.0
            for j, b in enumerate(per["M2"]["kept"]):
                if j in used2:
                    continue
                bb = b.get("box_px_final") or b["box_px"]
                v = iou(ba, bb)
                if v > best_iou:
                    best, best_iou = j, v
            if best is None or best_iou < IOU_MIN:
                left.append({"method": "M1", "score": a["score"],
                             "box_px": ba, "reason": "只有方法一"})
                continue
            b = per["M2"]["kept"][best]
            bb = b.get("box_px_final") or b["box_px"]
            if min(a["score"], b["score"]) < SCORE_MIN:
                left.append({"method": "M1+M2", "score": min(a["score"], b["score"]),
                             "box_px": ba, "reason": "共识但分数不足"})
                continue
            # 共识框：取两框并集（覆盖整个开口），再按完整竖框/贴地复核
            cb = [min(ba[0], bb[0]), min(ba[1], bb[1]),
                  max(ba[2], bb[2]), max(ba[3], bb[3])]
            sc = float(wall["scale_px_per_m"])
            gr = int(wall.get("ground_row", ortho.shape[0]))
            h_m = (cb[3] - cb[1]) / sc
            w_m = (cb[2] - cb[0]) / sc
            gap = (gr - cb[3]) / sc
            ext = bool(a["_info"].get("extended") or b["_info"].get("extended"))
            if h_m < MIN_H:
                left.append({"method": "M1+M2", "score": min(a["score"], b["score"]),
                             "box_px": cb, "reason": f"共识框高{h_m:.2f}m不足"})
            elif w_m / max(h_m, 1e-6) > MAX_ASPECT:
                left.append({"method": "M1+M2", "score": min(a["score"], b["score"]),
                             "box_px": cb, "reason": "共识框过扁"})
            elif gap > GROUNDED_TOL:
                left.append({"method": "M1+M2", "score": min(a["score"], b["score"]),
                             "box_px": cb, "reason": f"共识框未贴地（{gap:.2f}m）"})
            elif ext:
                # 靠“向下扩展”才贴到地面的，不算原本就贴地的完整竖框
                left.append({"method": "M1+M2", "score": min(a["score"], b["score"]),
                             "box_px": cb,
                             "reason": "共识框是扩展得到的（原始框未贴地），不算高置信"})
            else:
                u_off = float(wall.get("u_offset_m", 0) or 0)
                u_c = 0.5 * (cb[0] + cb[2]) / sc + u_off
                y_c = float(wall.get("eaves_y", eaves_top)) - 0.5 * (cb[1] + cb[3]) / sc
                auto.append({"box_px": [round(v, 1) for v in cb],
                             "center_m": [round(u_c, 3), round(y_c, 3),
                                          round(w_m, 3), round(h_m, 3)],
                             "score_m1": a["score"], "score_m2": b["score"],
                             "iou": round(best_iou, 3), "extended": ext,
                             "gap_m": round(gap, 2)})
                used2.add(best)
        for j, b in enumerate(per["M2"]["kept"]):
            if j in used2:
                continue
            if not any(x.get("method") == "M2" for x in left):
                left.append({"method": "M2", "score": b["score"],
                             "box_px": b.get("box_px_final") or b["box_px"],
                             "reason": "只有方法二"})

        rec["M1"] = {"raw": len(per["M1"]["all"]), "filtered": len(per["M1"]["kept"])}
        rec["M2"] = {"raw": len(per["M2"]["all"]), "filtered": len(per["M2"]["kept"])}
        rec["auto_kept"] = auto
        rec["left_to_schematic"] = left
        summary["walls"].append(rec)
        (run / "doors").mkdir(exist_ok=True)
        (run / "doors" / (stem + ".json")).write_text(json.dumps({
            "image": wf, "ground_row": wall.get("ground_row"),
            "px_per_m": wall.get("scale_px_per_m"),
            "auto_kept": auto,
            "left_to_schematic": left,
            "filtered": {k: [{"score": x["score"],
                              "box_px": x.get("box_px_final") or x["box_px"],
                              "extended": bool(x["_info"].get("extended")),
                              "center_m": x.get("center_m")}
                             for x in per[k]["kept"]] for k in ("M1", "M2")},
            "raw_counts": {"M1": len(per["M1"]["all"]), "M2": len(per["M2"]["all"])},
        }, ensure_ascii=False, indent=1), encoding="utf-8")

        # ---- 可视化：原图 / raw / filtered / auto_kept ----
        raw = ortho.copy()
        raw = draw(raw, per["M1"]["all"], (60, 60, 255), 1, use_final=False)
        raw = draw(raw, per["M2"]["all"], (255, 120, 60), 1, use_final=False)
        filt = ortho.copy()
        filt = draw(filt, per["M1"]["kept"], (60, 200, 60), 2)
        filt = draw(filt, per["M2"]["kept"], (0, 170, 255), 2)
        aut = ortho.copy()
        for d in auto:
            x1, y1, x2, y2 = [int(round(v)) for v in d["box_px"]]
            cv2.rectangle(aut, (x1, y1), (x2, y2), (255, 0, 255), 4)
            cv2.putText(aut, "AUTO %.2f/%.2f" % (d["score_m1"], d["score_m2"]),
                        (x1 + 2, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 0, 255), 2, cv2.LINE_AA)

        def _lab(im, txt):
            im = cv2.copyMakeBorder(im, 26, 0, 0, 0, cv2.BORDER_CONSTANT,
                                    value=(20, 20, 24))
            cv2.putText(im, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 220, 255), 1, cv2.LINE_AA)
            return im
        panels = [_lab(ortho.copy(), "ortho"),
                  _lab(raw, f"raw M1={len(per['M1']['all'])} M2={len(per['M2']['all'])}"),
                  _lab(filt, f"filtered M1={len(per['M1']['kept'])} M2={len(per['M2']['kept'])}"),
                  _lab(aut, f"auto_kept {len(auto)}")]
        gp = np.full((panels[0].shape[0], 6, 3), 70, np.uint8)
        row = np.hstack([panels[0], gp, panels[1], gp, panels[2], gp, panels[3]])
        cv2.imwrite(str(cmp_dir / wf), row)
        cv2.imwrite(str(m1_dir / "vis_raw" / (stem + ".jpg")), raw)
        cv2.imwrite(str(m2_dir / "vis_raw" / (stem + ".jpg")), raw)
        cv2.imwrite(str(m1_dir / "vis_filtered" / (stem + ".jpg")), filt)
        cv2.imwrite(str(m2_dir / "vis_filtered" / (stem + ".jpg")), filt)
        cv2.imwrite(str(m1_dir / "vis_auto" / (stem + ".jpg")), aut)
        cv2.imwrite(str(m2_dir / "vis_auto" / (stem + ".jpg")), aut)
        print(f"{wf}: M1 {len(per['M1']['kept'])} / M2 {len(per['M2']['kept'])} "
              f"-> auto_kept {len(auto)}")

    summary["totals"] = {
        "M1_filtered": sum(w["M1"]["filtered"] for w in summary["walls"]),
        "M2_filtered": sum(w["M2"]["filtered"] for w in summary["walls"]),
        "auto_kept": sum(len(w["auto_kept"]) for w in summary["walls"])}
    (run / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("totals", summary["totals"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
