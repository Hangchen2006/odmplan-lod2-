# -*- coding: utf-8 -*-
"""门检测过滤 v3：扩展判定卡在“原始框”上，不先拉长再判断。

判定顺序（全部用原始框）：
  1) 有效墙面重叠 ≥45%
  2) 原始框底必须落在该墙的一层条带内（条带 = 靠地面线的一段，按墙高相对比例）
  3) 原始框底到地面线之间（gap）：
       · gap ≤ 0.45m  → 本来就算贴地，直接保留（extended=False）
       · gap > 0.45m  → 做两道检查，都过才允许扩展：
           a) 这条带里不能有“窗台/连续墙面/空调”：亮像素占比 ≤0.30
           b) 这条带的颜色要更像开口本身，而不是更像旁边的墙
              （与框内均值距离 < 与墙参考距离）
         任一不满足 → **丢弃**（既不扩展，也不当门留下）
  4) 扩展后复核：高 1.7–3.6m、宽 ≥0.6m、宽高比 ≤1.8、顶边不高于檐口
  5) 开口须嵌在墙里：左右至少一侧在框中部高度是墙面

用法：python tools/door_filter_v3.py --run output/xxx_doordet_xxxx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

MIN_W, MAX_W = 0.60, 3.00   # 单扇门/栅门宽度上限（折叠门也在这个量级）
MIN_H, MAX_H = 1.70, 3.20
MAX_ASPECT = 1.80
MIN_VALID = 0.45
GROUNDED_TOL = 0.45       # 与地面线相差多少以内算“本来就贴地”
BAND_FRAC = 0.38          # 一层条带占墙高比例（与检测一致）
STRIP_BRIGHT_MAX = 0.30   # 带内亮像素（墙面/空调/窗台）占比上限
STRIP_BRIGHT_V = 140
SIDE_WALL_MIN = 0.35
INNER_SAT_MAX = 75        # 开口内部应是中性色（灰/白/暗）；彩色屋面、铺装会被挡掉
SIDE_STRIP_M = 0.35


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


def _trim_to_valid(mask, box, min_ratio: float = 0.85):
    """框里被前景（植被/矮墙）盖住时，用有效墙面把框收到最大连通块上。"""
    if mask is None:
        return None
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    sub = (mask[y1:y2, x1:x2] > 0).astype(np.uint8)
    n, lab, stats, _c = cv2.connectedComponentsWithStats(sub, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y, ww, hh, area = stats[i]
    nb = [x + x1, y + y1, x + x1 + ww, y + y1 + hh]
    inside = float(np.mean(mask[nb[1]:nb[3], nb[0]:nb[2]] > 0))
    if inside < min_ratio:
        return None
    return [float(v) for v in nb]


def _region(img, x1, x2, y1, y2):
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, x2 = max(0, min(int(x1), w - 1)), max(0, min(int(x2), w - 1))
    y1, y2 = max(0, min(int(y1), h - 1)), max(0, min(int(y2), h - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def _bright_ratio(patch) -> float:
    if patch is None or patch.size == 0:
        return 1.0
    v = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2]
    return float(np.mean(v > STRIP_BRIGHT_V))


def _mean_color(patch):
    if patch is None or patch.size == 0:
        return None
    return patch.reshape(-1, 3).mean(axis=0)


def judge(det: dict, wall: dict, mask, ortho) -> tuple[bool, str, dict]:
    sc = float(wall.get("scale_px_per_m") or 0)
    if sc <= 0:
        return False, "无比例", {}
    eaves = float(wall.get("eaves_y", 0) or 0)
    H = float(ortho.shape[0]) if ortho is not None else 1.0
    ground_row = int(wall.get("ground_row", ortho.shape[0] if ortho is not None else 0))
    # 原始框（绝不修改，判定都用它）
    x1, y1, x2, y2 = [float(v) for v in det["box_px"]]
    w_m = (x2 - x1) / sc
    vr = _valid_ratio(mask, det["box_px"])
    info = {"valid_ratio": round(vr, 3), "w_m": round(w_m, 3),
            "orig_box": [round(v, 1) for v in (x1, y1, x2, y2)],
            "ground_row": ground_row}

    trimmed = False
    if vr < MIN_VALID:
        tb = _trim_to_valid(mask, det["box_px"])
        if tb is None:
            return False, f"有效墙面仅{vr:.0%}，且收不到有效块", info
        x1, y1, x2, y2 = tb
        trimmed = True
        w_m = (x2 - x1) / sc
        vr = _valid_ratio(mask, tb)
        info["trimmed"] = True
        info["trim_box"] = [round(v, 1) for v in tb]
        info["valid_ratio_after_trim"] = round(vr, 3)
        if vr < 0.80:
            return False, f"收窄后有效墙面仍只有{vr:.0%}", info
        if w_m < MIN_W:
            return False, f"收窄后宽{w_m:.2f}m过窄", info
    if w_m < MIN_W:
        return False, f"宽{w_m:.2f}m过窄", info
    if w_m > MAX_W:
        return False, f"宽{w_m:.2f}m超过单扇门宽度上限", info

    # 框中心必须落在这面墙自身的长度范围内（正射两端各留了 1.5m 边距，那里属于邻墙/邻体量）
    L_m = float(wall.get("length_m", 0) or 0)
    u_off0 = float(wall.get("u_offset_m", 0) or 0)
    u_center = 0.5 * (x1 + x2) / sc + u_off0
    info["u_center"] = round(u_center, 2)
    if L_m > 0 and not (0.0 <= u_center <= L_m):
        return False, f"框中心在墙长之外（u={u_center:.2f}/{L_m:.2f}m）", info

    band_top = ground_row - BAND_FRAC * H
    info["band_top_row"] = int(round(band_top))
    if y2 < band_top:
        info["above_ground_m"] = round((ground_row - y2) / sc, 2)
        return False, f"原始框不在一层条带（底边离地 {(ground_row - y2) / sc:.2f}m）", info

    gap_px = ground_row - y2
    gap_m = gap_px / sc
    info["gap_m"] = round(gap_m, 2)
    extended = False
    final_y2 = y2
    if gap_px > GROUNDED_TOL * sc:
        strip = _region(ortho, x1, x2, y2, ground_row)
        br = _bright_ratio(strip)
        info["strip_bright"] = round(br, 3)
        if br > STRIP_BRIGHT_MAX:
            return False, f"框下亮面占{br:.0%}（窗台/墙面/空调），禁止扩展", info
        inner = _region(ortho, x1 + 0.15 * (x2 - x1), x2 - 0.15 * (x2 - x1),
                        y1 + 0.15 * (y2 - y1), y2 - 0.05 * (y2 - y1))
        sw = max(2, int(round(SIDE_STRIP_M * sc)))
        wall_ref = _region(ortho, x1 - sw, x1, y1 + 0.3 * (y2 - y1), y2)
        if wall_ref is None or _mean_color(wall_ref) is None:
            wall_ref = _region(ortho, x2, x2 + sw, y1 + 0.3 * (y2 - y1), y2)
        c_in, c_st, c_wall = _mean_color(inner), _mean_color(strip), _mean_color(wall_ref)
        if c_st is not None and c_in is not None and c_wall is not None:
            d_in = float(np.linalg.norm(c_st - c_in))
            d_wall = float(np.linalg.norm(c_st - c_wall))
            info["d_to_inner"] = round(d_in, 1)
            info["d_to_wall"] = round(d_wall, 1)
            if d_in >= d_wall:
                return False, (f"框下颜色更像墙面（距墙{d_wall:.0f} < 距开口{d_in:.0f}），"
                               f"判为窗台，禁止扩展"), info
        final_y2 = float(ground_row)
        extended = True
        info["extend_m"] = round(gap_m, 2)
    info["extended"] = bool(extended)

    h_m = (final_y2 - y1) / sc
    info["h_m"] = round(h_m, 3)
    info["aspect"] = round(w_m / max(h_m, 1e-6), 2)
    if not (MIN_H <= h_m <= MAX_H):
        return False, f"扩展后高{h_m:.2f}m不合", info
    if w_m / max(h_m, 1e-6) > MAX_ASPECT:
        return False, f"过扁（宽高比{w_m / max(h_m, 1e-6):.2f}）", info
    top_m = eaves - y1 / sc
    if top_m > eaves - 0.10:
        return False, "顶边高过檐口", info

    inner_patch = _region(ortho, x1 + 0.15 * (x2 - x1), x2 - 0.15 * (x2 - x1),
                          y1 + 0.15 * (y2 - y1), y2 - 0.05 * (y2 - y1))
    if inner_patch is not None and inner_patch.size:
        sat = float(cv2.cvtColor(inner_patch, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        info["inner_sat"] = round(sat, 1)
        if sat > INNER_SAT_MAX:
            return False, f"开口内部饱和度过高（{sat:.0f}），不像门窗开口", info

    # 开口须嵌在墙里
    sw = max(2, int(round(SIDE_STRIP_M * sc)))
    ymid1, ymid2 = int(y1 + 0.25 * (y2 - y1)), int(y1 + 0.75 * (y2 - y1))
    left = _bright_ratio(_region(ortho, x1 - sw, x1, ymid1, ymid2))
    right = _bright_ratio(_region(ortho, x2, x2 + sw, ymid1, ymid2))
    info["side_wall"] = [round(left, 2), round(right, 2)]
    if max(left, right) < SIDE_WALL_MIN:
        return False, f"左右都不是墙面（{left:.0%}/{right:.0%}），判为屋面/前景误检", info

    det["box_px_final"] = [round(x1, 1), round(y1, 1), round(x2, 1), round(final_y2, 1)]
    if trimmed:
        info["trimmed"] = True
    u_off = float(wall.get("u_offset_m", 0) or 0)
    u_c = 0.5 * (x1 + x2) / sc + u_off
    y_c = eaves - 0.5 * (y1 + final_y2) / sc
    det["center_m"] = [round(u_c, 3), round(y_c, 3), round(w_m, 3), round(h_m, 3)]
    return True, ("扩展后落地" if extended else "本就贴地"), info


def draw(img, dets, color, thick, use_final=True):
    out = img.copy()
    for d in dets:
        box = d.get("box_px_final") if (use_final and d.get("box_px_final")) else d["box_px"]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        if d.get("_info", {}).get("extended") and use_final:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
            ob = d["box_px"]
            cv2.line(out, (int(ob[0]), int(ob[3])), (int(ob[2]), int(ob[3])),
                     (255, 255, 0), 1)      # 原始底边位置
        else:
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
        "strip_bright_max": STRIP_BRIGHT_MAX, "side_wall_min": SIDE_WALL_MIN,
        "min_valid_ratio": MIN_VALID, "h_m": [MIN_H, MAX_H],
        "max_aspect": MAX_ASPECT, "inner_sat_max": INNER_SAT_MAX,
        "note": "扩展判定只用原始框：先判条带与框下带，再决定是否拉长；"
                "框下有窗台/墙面/空调一律丢弃"}, "walls": []}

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
            # 同一条门被检出多个近重复框时，按 IoU>0.35 去重（留分高的）
            kept.sort(key=lambda d: -d["score"])
            dedup = []
            for d in kept:
                b = d.get("box_px_final") or d["box_px"]
                dup = False
                for e in dedup:
                    eb = e.get("box_px_final") or e["box_px"]
                    ix1, iy1 = max(b[0], eb[0]), max(b[1], eb[1])
                    ix2, iy2 = min(b[2], eb[2]), min(b[3], eb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    a1 = (b[2] - b[0]) * (b[3] - b[1])
                    a2 = (eb[2] - eb[0]) * (eb[3] - eb[1])
                    if inter / max(1e-6, a1 + a2 - inter) > 0.35:
                        dup = True
                        break
                if not dup:
                    dedup.append(d)
            kept = dedup
            keep_ids = {id(d) for d in kept}
            for d in dets:
                if d["kept"] and id(d) not in keep_ids:
                    d["kept"] = False
                    d["reason"] = "与更优框近重复，已合并"
            (run / name / "json_filtered" / (stem + ".json")).write_text(
                json.dumps({"image": wf, "method": name,
                            "px_per_m": wall.get("scale_px_per_m"),
                            "ground_row": wall.get("ground_row"),
                            "detections": dets, "raw": len(dets),
                            "kept": len(kept)},
                           ensure_ascii=False, indent=1), encoding="utf-8")
            raws.append(draw(ortho, dets, (60, 60, 255), 1, use_final=False))
            kepts.append(draw(ortho, kept, color, 3))
            cv2.imwrite(str(run / name / "vis_raw" / (stem + ".jpg")), raws[-1])
            cv2.imwrite(str(run / name / "vis_kept" / (stem + ".jpg")), kepts[-1])
            rec[name] = {"raw": len(dets), "kept": len(kept),
                         "kept_detail": [{"score": d["score"],
                                          "class": d.get("class"),
                                          "extended": bool(d["_info"].get("extended")),
                                          "center_m": d["center_m"],
                                          "box_px_orig": d["box_px"],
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
