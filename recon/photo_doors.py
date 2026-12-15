# -*- coding: utf-8 -*-
"""照片检门（实验）：把离线试跑的那套收成管线可调用的入口。

流程与 tools/ 下的试跑完全一致，只是包成函数：
  1) 对每栋 building 的每条外墙做立面整流（多视融合 + 掩膜），120 px/m，两端各留 1.5m
  2) 在完整正射上量地面线（点云沿墙走廊的低分位，异常回退全局地面）
  3) 调 tools/door_detect_1f.py 跑两种方法（ArchiVision / Grounding DINO）
  4) 调 tools/door_filter_v4.py 做几何过滤 + 两法共识，只留 auto_kept
  5) 把 auto_kept 的 (u, y, w, h) 按 edge_key 返回，格式与 photo_windows 一致

设计原则：
  · 只有两种方法都框住、完整竖框、贴地、分数够高、且不是“向下扩展”得到的门才算 auto_kept
  · 任何一步失败都记录原因，照片模式不再猜测主楼入口
  · 不写死任何建筑尺寸；足迹归一与 lod_detail 同一套 _ccw + edge_key，避免 u 镜像
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .config import resolve_image_dir

try:
    import cv2
except Exception:                                    # pragma: no cover
    cv2 = None

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
ARCHI_WEIGHTS = REPO / "third_party" / "archivision_yolo" / "weights" / "best.pt"

# 与离线试跑一致的参数（不随建筑变化）
PX_PER_M = 120.0
MARGIN_M = 1.5
BAND_FRAC = 0.62
IOU_MIN = 0.50
SCORE_MIN = 0.50


def find_door_python() -> str | None:
    """找能跑检门的环境（torch + ultralytics + transformers）。"""
    local = REPO / "tools" / ".venv-door" / "Scripts" / "python.exe"
    if local.is_file():
        return str(local)
    for key in ("ODMPLAN_DOOR_PYTHON", "DOOR_PYTHON"):
        p = os.environ.get(key, "")
        if p and Path(p).exists():
            return p
    cands = [
        r"C:\Users\admin\anaconda3\envs\door\python.exe",
        r"D:\anaconda\envs\door\python.exe",
        r"C:\anaconda3\envs\door\python.exe",
    ]
    for c in cands:
        if Path(c).exists():
            return c
    return None


def _door_env() -> dict[str, str]:
    env = dict(os.environ)
    # GUI worker adds its own Python's site-packages for pycolmap.
    # The door interpreter must import its own binary packages.
    env.pop("PYTHONPATH", None)
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # A reconstruction uses the installed model. Hub metadata requests can
    # fail through the GUI's inherited proxy even with a complete local cache.
    env["HF_HUB_OFFLINE"] = "1"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def doors_available() -> tuple[bool, str]:
    py = find_door_python()
    if not py:
        return False, "找不到检门环境（可设 ODMPLAN_DOOR_PYTHON）"
    if not ARCHI_WEIGHTS.exists():
        return False, f"缺少 ArchiVision 权重 {ARCHI_WEIGHTS}"
    if not (TOOLS / "door_detect_1f.py").exists():
        return False, "tools/door_detect_1f.py 缺失"
    try:
        r = _run([py, "-c", "import torch,ultralytics,transformers;"
                            "print(torch.cuda.is_available())"],
                 cwd=REPO, env=_door_env(), timeout=180)
        if r.returncode != 0:
            return False, f"检门环境导入失败（退出码 {r.returncode}）：{r.stderr.strip()[-1500:]}"
        if "True" not in r.stdout:
            return False, "检门环境没有可用 CUDA"
    except Exception as exc:
        return False, f"检门环境自检失败：{exc}"
    return True, py


def _wall_ground_row(points: np.ndarray, a, b, ground0: float,
                     eaves: float, scale: float,
                     corridor: float = 1.0, pct: float = 8.0,
                     max_rise: float = 1.0) -> int:
    """在完整正射的坐标系里量墙脚行号（点云走廊低分位，异常回退全局地面）。"""
    H = int(round((eaves - ground0) * scale))
    if points is None or len(points) < 200:
        return H
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ex = (b - a) / max(1e-9, float(np.linalg.norm(b - a)))
    L = float(np.linalg.norm(b - a))
    rel = points[:, [0, 2]] - a[None, :]
    u = rel @ ex
    n = np.array([-ex[1], ex[0]])
    d = rel @ n
    m = (np.abs(d) < corridor) & (u > 0) & (u < L)
    if int(m.sum()) < 200:
        return H
    cand = float(np.percentile(points[m, 1], pct))
    if not np.isfinite(cand) or cand > ground0 + max_rise:
        return H
    return int(round((eaves - cand) * scale))


def _export_orthos(dense, buildings, out_dir: Path, cameras, image_dir,
                   log=None) -> tuple[list[dict], float, float]:
    """把每栋楼每条外墙整流成正射，返回 (walls_meta, ground0, eaves)。"""
    from .photo_windows import rectify_wall
    from .lod_detail import _ccw

    pts = getattr(dense, "points", None)
    if pts is not None:
        pts = np.asarray(pts, np.float64)

    # 全局地面/檐口：取所有 building 的极值
    g0 = min(float(b.ground_y) for b in buildings)
    e1 = max(float(b.eaves_y) for b in buildings)

    walls: list[dict] = []
    for bi, b in enumerate(buildings):
        poly = _ccw(np.asarray(b.footprint_xz, np.float64))
        if len(poly) < 4:
            continue
        ground = float(b.ground_y)
        eaves = float(b.eaves_y)
        n = len(poly)
        for i in range(n):
            a = poly[i]
            c = poly[(i + 1) % n]
            L = float(np.linalg.norm(c - a))
            if L < 2.0 or eaves - ground < 2.2:
                continue
            ex = (c - a) / L
            a2 = a - ex * MARGIN_M
            b2 = c + ex * MARGIN_M
            fr = rectify_wall(cameras, image_dir, a2, b2, ground, eaves,
                              px_per_m=PX_PER_M, return_mask=True, keep_sides=True)
            if fr is None:
                continue
            img = fr["image"]
            mask = np.asarray(fr.get("mask_strict", fr["mask"]), bool)
            stem = f"b{bi}_e{i}"
            cv2.imwrite(str(out_dir / "ortho" / f"{stem}.jpg"), img)
            cv2.imwrite(str(out_dir / "ortho_mask" / f"{stem}.png"),
                        (mask.astype(np.uint8) * 255))
            # 无观测处填该墙中位色再轻模糊
            filled = img.copy()
            if mask.any() and (~mask).any():
                med = np.median(filled[mask].reshape(-1, 3), axis=0)
                fm = ((~mask).astype(np.uint8) * 255)
                fm = cv2.dilate(fm, np.ones((5, 5), np.uint8)) & ((~mask).astype(np.uint8) * 255)
                flat = np.zeros_like(filled)
                flat[:] = med.astype(np.uint8)
                filled = np.where(fm[..., None] > 0, flat, filled)
                blur = cv2.GaussianBlur(filled, (0, 0), 3)
                filled = np.where(fm[..., None] > 0, blur, filled)
            cv2.imwrite(str(out_dir / "ortho_filled" / f"{stem}.jpg"), filled)
            gr = _wall_ground_row(pts, a, c, ground, eaves, PX_PER_M)
            walls.append({
                "index": i, "file": f"{stem}.jpg", "a": [float(a[0]), float(a[1])],
                "b": [float(c[0]), float(c[1])], "length_m": L,
                "height_m": float(eaves - ground),
                "scale_px_per_m": float(fr["scale"]),
                "coverage": float(fr["coverage"]),
                "width_px": int(img.shape[1]), "height_px": int(img.shape[0]),
                "valid_ratio": float(np.mean(mask)) if mask.size else 0.0,
                "margin_m": MARGIN_M, "u_offset_m": -MARGIN_M,
                "ground_y": ground, "eaves_y": eaves,
                "ground_row": gr, "building": bi,
            })
            if log:
                log(f"  检门整流 {stem}: L={L:.1f} 有效{np.mean(mask):.0%} "
                    f"{img.shape[1]}x{img.shape[0]}")
    meta = {"ground_y": g0, "eaves_y": e1, "px_per_m": PX_PER_M,
            "walls": walls}
    (out_dir / "ortho" / "walls.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return walls, g0, e1


def _run(cmd: list[str], cwd: Path, env: dict, timeout: int = 2400):
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    a2 = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, a1 + a2 - inter)


def _seg_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-9:
        return float(np.linalg.norm(p - a)), 0.0
    t = float((p - a) @ ab) / L2
    tc = max(0.0, min(1.0, t))
    q = a + ab * tc
    return float(np.linalg.norm(p - q)), t


def _reassign_by_3d(walls: list[dict], boxes: dict) -> dict:
    """把 {edge_key: [(u,y,w,h)]} 里的框投影回三维，归到真正所属的墙段。

    正射两端各有 1.5m 边距，邻墙开口会漏进来；框中心落在别段墙的范围内时改挂过去。
    这是通则：不看建筑尺寸，只看足迹几何。
    """
    by_bld: dict[int, list[dict]] = {}
    for w in walls:
        by_bld.setdefault(int(w.get("building", 0)), []).append(w)
    key_of = {}
    for w in walls:
        a = np.array(w["a"], float)
        b = np.array(w["b"], float)
        key_of[w["file"]] = (a, b, w)

    out: dict[str, list] = {}
    for k, lst in (boxes or {}).items():
        # 找到这个 key 对应的墙（用中点匹配）
        src = None
        for w in walls:
            a, b = np.array(w["a"], float), np.array(w["b"], float)
            m = (a + b) * 0.5
            if f"{round(float(m[0]), 1):.1f},{round(float(m[1]), 1):.1f}" == str(k):
                src = w
                break
        if src is None:
            out.setdefault(k, []).extend(lst)
            continue
        a = np.array(src["a"], float)
        b = np.array(src["b"], float)
        L = float(np.linalg.norm(b - a))
        ex = (b - a) / max(1e-9, L)
        segs = []
        for w2 in by_bld.get(int(src.get("building", 0)), []):
            a2 = np.array(w2["a"], float)
            b2 = np.array(w2["b"], float)
            segs.append((w2, a2, b2, float(np.linalg.norm(b2 - a2))))
        for (u, y, ww, hh) in lst:
            p = a + ex * float(u)
            # 框中心落在本墙范围里 → 就是这面墙的门
            if -0.05 <= float(u) <= L + 0.05:
                out.setdefault(k, []).append((u, y, ww, hh))
                continue
            # 落在两端边距里 → 找最近的邻段，归过去（1.2m 内）
            best = None
            for (w2, a2, b2, L2) in segs:
                if w2["file"] == src["file"]:
                    continue
                d, t = _seg_dist(p, a2, b2)
                if best is None or d < best[0]:
                    best = (d, t, w2, a2, b2, L2)
            if best is None:
                continue
            d, t, w2, a2, b2, L2 = best
            if d > 1.20 or not (0.0 <= t <= 1.0):
                out.setdefault(k, []).append((u, y, ww, hh))
                continue
            # 改挂到邻段：u 取在该段上的投影长度
            u2 = max(0.0, min(L2, t * L2))
            from .windows import edge_key as _ek
            k2 = _ek(a2, b2)
            out.setdefault(k2, []).append((round(u2, 3), y, ww, hh))
            _ = key_of
    return out


def _tall_grounded(box, wall: dict | None) -> bool:
    """原始框本身是否就是「高≥2.2 m 且贴地」的落地开口。"""
    if not wall or not box:
        return False
    sc = float(wall.get("scale_px_per_m") or 0)
    gr = float(wall.get("ground_row") or 0)
    if sc <= 0 or gr <= 0:
        return False
    h = (float(box[3]) - float(box[1])) / sc
    gap = (gr - float(box[3])) / sc
    return h >= 2.20 and gap <= 0.45


def _leftover_candidates(doc: dict, wall: dict | None = None) -> list[dict]:
    """从单面墙的 doors/*.json 里挑出“留给示意门”的候选。

    通用规则（不看建筑尺寸/朝向），只收**原始框本身就贴地**的开口：
      · 两法框住同一开口（IoU≥0.5）且两法分数都 ≥SCORE_MIN → 留一扇（并集框）
      · 单方法：原始框就高 ≥2.2 m 且贴地 → 留
      · 靠“向下扩展”才落到地面线的框一律不留：窗台/栅栏窗下方被阴影或绿篱盖住时，
        “框下无明显亮面”会通过，扩出来的其实是窗下那段墙，摆上去就是一扇假落地门
        （同一面墙两扇夹垛就是这么来的）。v4 对 auto_kept 也有同样的「扩展不算」判据。
      · 同一开口只留一扇，近重复按 IoU>0.35 去重
    """
    kept_boxes = {k: list((doc.get("filtered") or {}).get(k) or [])
                  for k in ("M1", "M2")}
    auto = doc.get("auto_kept") or []
    auto_boxes = [d.get("box_px") for d in auto if d.get("box_px")]

    cands: list[dict] = []
    used_m2 = set()
    for a in kept_boxes["M1"]:
        ba = a.get("box_px")
        if a.get("extended"):
            continue                      # 扩展得到的框不当示意门
        best, best_iou = None, 0.0
        for j, b in enumerate(kept_boxes["M2"]):
            if b.get("extended"):
                continue
            v = _iou(ba, b.get("box_px"))
            if v > best_iou:
                best, best_iou = j, v
        if best is not None and best_iou >= IOU_MIN:
            other = kept_boxes["M2"][best]
            used_m2.add(best)
            if min(a.get("score", 0), other.get("score", 0)) < SCORE_MIN:
                continue                  # 共识但分数不足：不当示意门（另一法也不再单独算）
            bb = other.get("box_px")
            ub = [min(ba[0], bb[0]), min(ba[1], bb[1]),
                  max(ba[2], bb[2]), max(ba[3], bb[3])]
            if any(_iou(ub, ab) >= 0.5 for ab in auto_boxes):
                continue
            cands.append({"box_px": ub, "src": "consensus",
                          "score": min(a.get("score", 0),
                                       other.get("score", 0))})
        elif _tall_grounded(ba, wall):
            cands.append({"box_px": ba, "src": "single",
                          "score": a.get("score", 0)})
    for j, b in enumerate(kept_boxes["M2"]):
        if j in used_m2 or b.get("extended"):
            continue
        if _tall_grounded(b.get("box_px"), wall):
            cands.append({"box_px": b.get("box_px"), "src": "single",
                          "score": b.get("score", 0)})
    # 同一开口只留一扇
    cands.sort(key=lambda d: -d["score"])
    ded: list[dict] = []
    for c in cands:
        if all(_iou(c["box_px"], d["box_px"]) <= 0.35 for d in ded):
            ded.append(c)
    return ded


def _box_to_wall(box, wall) -> tuple[float, float, float, float] | None:
    sc = float(wall.get("scale_px_per_m") or 0)
    if sc <= 0:
        return None
    u_off = float(wall.get("u_offset_m", 0) or 0)
    x1, y1, x2, y2 = [float(v) for v in box]
    u = 0.5 * (x1 + x2) / sc + u_off
    y_abs = float(wall.get("eaves_y", 0)) - 0.5 * (y1 + y2) / sc
    return (round(u, 3), round(y_abs - float(wall.get("ground_y", 0)), 3),
            round((x2 - x1) / sc, 3), round((y2 - y1) / sc, 3))


# ── 整樘宽门（双扇/折叠/伸缩门）───────────────────────────────────────────────
# v3/v4 的几何上限是「单扇门」宽度；比它宽的整樘门会被判超宽直接丢掉。
# 这里单独走一条**只产出候选（示意门）**的通道，不参与 auto_kept 共识：
#   · 单方法高分（≥SCORE_MIN）、原生就贴地（gap≤0.45）、高 2.2–3.2 m
#   · 宽在 (单扇上限, 2×单扇上限] 之间
#   · 开口正前方的点云里确有台阶/平台（下条）
def _wall_axes(wall):
    a = np.array(wall["a"], float)
    b = np.array(wall["b"], float)
    ex = (b - a) / max(1e-9, float(np.linalg.norm(b - a)))
    ez = np.array([ex[1], -ex[0]], float)      # CCW 足迹的右手侧朝外
    return a, ex, ez


def _points_near(dense, wall, pad: float = 2.8):
    """这面墙附近的点（外接框粗筛），给「门前台阶」量法用。"""
    pts = getattr(dense, "points", None)
    if pts is None or len(pts) < 1000:
        return None
    a, ex, ez = _wall_axes(wall)
    L = float(wall.get("length_m", 0) or 0)
    b = a + ex * max(L, 1.0)
    corners = np.array([a - ex * pad - ez * pad, b + ex * pad - ez * pad,
                        b + ex * pad + ez * pad, a - ex * pad + ez * pad])
    x0, x1 = float(corners[:, 0].min()), float(corners[:, 0].max())
    z0, z1 = float(corners[:, 1].min()), float(corners[:, 1].max())
    p = pts
    m = ((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 2] >= z0) & (p[:, 2] <= z1))
    if int(m.sum()) < 500:
        return None
    return np.asarray(p[m], np.float64)


def _landing_profile(points, wall, u0: float, u1: float,
                     near=(0.25, 1.30), far=(1.90, 2.40)) -> tuple[float, float] | None:
    """开口正前方（墙外 near 带）相对 2 m 外地面的抬升分位与台阶带占比。

    只取开口自身的 u 跨度（两端各内缩 0.15 m），所以同一面墙上别的开口
    前的铺地不会串味。返回 (抬升 p50, 抬升 0.12–0.60 m 的点占比)。
    """
    if points is None or len(points) < 200:
        return None
    a, ex, ez = _wall_axes(wall)
    p = np.asarray(points, np.float64)
    rel = p[:, [0, 2]] - a[None, :]
    u = rel @ ex
    d = rel @ ez
    lo, hi = min(u0, u1) + 0.15, max(u0, u1) - 0.15
    if hi - lo < 0.5:
        return None
    m = ((u >= lo) & (u <= hi) & (d >= near[0] * 0.5) & (d <= far[1] + 0.2))
    if int(m.sum()) < 200:
        return None
    sub = p[m]
    du = d[m]
    f = (du >= far[0]) & (du <= far[1])
    n2 = (du >= near[0]) & (du <= near[1])
    if int(f.sum()) < 40 or int(n2.sum()) < 40:
        return None
    g_local = float(np.percentile(sub[f, 1], 20))
    n2 &= (sub[:, 1] <= g_local + 1.2)
    if int(n2.sum()) < 40:
        return None
    rise = sub[n2, 1] - g_local
    p50 = float(np.percentile(rise, 50))
    frac = float(np.mean((rise >= 0.12) & (rise <= 0.60)))
    return p50, frac


def _landing_is_raised(profile) -> bool:
    return (profile is not None and 0.10 <= profile[0] <= 0.45
            and profile[1] >= 0.50)


def _wide_gate_landing(points, wall, u0: float, u1: float):
    profile = _landing_profile(points, wall, u0, u1)
    if _landing_is_raised(profile):
        return profile
    # A shallower platform leaves low paving inside the default near band.
    # Verify the inner band independently across the opening so that a
    # local riser or isolated patch cannot supply the entire gate's evidence.
    edges = np.linspace(u0, u1, 4)
    sections = [_landing_profile(points, wall, a, b, near=(0.25, 0.95))
                for a, b in zip(edges, edges[1:])]
    if all(_landing_is_raised(section) for section in sections):
        return float(np.median([s[0] for s in sections])), min(s[1] for s in sections)
    return profile


def _raw_detections(work: Path, stem: str) -> list[dict]:
    """两个方法各自过滤前的框（含被几何判据挡掉的）。"""
    out: list[dict] = []
    for sub in ("method1_archivision", "method2_groundingdino"):
        f = work / sub / "json_filtered" / f"{stem}.json"
        if not f.is_file():
            continue
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for d in (doc.get("detections") or []):
            box = d.get("box_px")
            if not box:
                continue
            out.append({"box_px": box, "score": float(d.get("score", 0) or 0),
                        "method": doc.get("method", ""),
                        "class": d.get("class", "")})
    return out


def _wide_gate_candidates(raw: list[dict], wall: dict,
                          landing, log=None) -> list[dict]:
    """整樘宽门的候选：单方法高分 + 原生贴地 + 前方确有台阶/平台。"""
    sc = float(wall.get("scale_px_per_m") or 0)
    gr = float(wall.get("ground_row") or 0)
    if sc <= 0 or gr <= 0:
        return []
    u_off = float(wall.get("u_offset_m", 0) or 0)
    L = float(wall.get("length_m", 0) or 0)
    out: list[dict] = []
    for d in raw or []:
        x1, y1, x2, y2 = [float(v) for v in d["box_px"]]
        w = (x2 - x1) / sc
        h = (y2 - y1) / sc
        gap = (gr - y2) / sc
        if not (3.00 < w <= 6.00):        # 只接比单扇上限宽、又不至于整面墙
            continue
        score = float(d.get("score", 0))
        u0 = x1 / sc + u_off
        u1 = x2 / sc + u_off
        evidence = (f"照片检门：{wall.get('file', '')} 宽门框 "
                    f"宽 {w:.2f}m 高 {h:.2f}m 离地 {gap:.2f}m 分 {score:.2f}")
        if h < 2.20 or h > 3.20:
            if log:
                log(evidence + "，高度未通过")
            continue
        if gap > 0.45:
            if log:
                log(evidence + "，离地距离未通过")
            continue
        if score < SCORE_MIN:
            if log:
                log(evidence + "，分数未通过")
            continue
        if L > 0 and (u0 < 0.05 or u1 > L - 0.05):
            if log:
                log(evidence + "，超出墙段有效范围")
            continue
        prof = landing(u0, u1) if landing else None
        if not prof:
            if log:
                log(evidence + "，台阶或参照地面采样不足")
            continue
        p50, frac = prof
        if not _landing_is_raised(prof):
            if log:
                log(evidence + f"，台阶未通过（抬升 {p50:.2f}m，占比 {frac:.0%}）")
            continue
        out.append({"box_px": [x1, y1, x2, y2], "src": "wide_gate",
                    "score": score,
                    "landing": [round(p50, 2), round(frac, 2)],
                    "cls": d.get("class", "")})
    # 同一面墙只留最宽的一樘
    out.sort(key=lambda c: -((c["box_px"][2] - c["box_px"][0])))
    ded: list[dict] = []
    for c in out:
        if all(_iou(c["box_px"], e["box_px"]) <= 0.35 for e in ded):
            ded.append(c)
    return ded[:1]



def detect_for_buildings(sfm, dense, buildings, settings, log=None,
                         keep_dir: Path | None = None,
                         with_candidates: bool = False):
    """对每栋楼每条外墙检门，返回 {edge_key: [(u, y, w, h), ...]}。

    只返回两法共识、完整竖框、贴地、非扩展的 auto_kept 门。
    未获得有效检测结果时返回空结果。
    """
    def _log(msg):
        if log:
            log(msg)

    dense_cameras = getattr(dense, "cameras", None) or []
    sfm_cameras = getattr(sfm, "cameras", None) or []
    cameras = list(dense_cameras or sfm_cameras)
    # sfm.image_dir 在 CUDA 空三清理临时 job 后会指向已删目录 → 回退用户选的目录
    image_dir = resolve_image_dir(sfm, settings)
    _log(f"照片检门输入：dense 相机 {len(dense_cameras)}，"
         f"SfM 相机 {len(sfm_cameras)}，影像目录 {image_dir}")
    if not cameras:
        _log("照片检门跳过：没有相机")
        return (None, None) if with_candidates else None
    if image_dir is None:
        _log("照片检门跳过：影像目录不存在"
             f"（sfm={getattr(sfm, 'image_dir', None)}，"
             f"settings={getattr(settings, 'image_dir', None)}）")
        return (None, None) if with_candidates else None
    only_buildings = [b for b in (buildings or [])
                      if str(getattr(b, "kind", "building") or "building") == "building"]
    if not only_buildings:
        _log("照片检门跳过：没有 building 体量")
        return (None, None) if with_candidates else None

    ok, why = doors_available()
    if not ok:
        _log(f"照片检门不可用：{why}")
        return (None, None) if with_candidates else None
    py = why

    work = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="doordet_"))
    for sub in ("ortho", "ortho_mask", "ortho_filled"):
        (work / sub).mkdir(parents=True, exist_ok=True)

    try:
        walls, g0, e1 = _export_orthos(dense, only_buildings, work, cameras,
                                       image_dir, log=_log)
    except Exception as exc:
        _log(f"照片检门整流失败：{exc}")
        return (None, None) if with_candidates else None
    if not walls:
        _log("照片检门：没有可用的立面整流图")
        return (None, None) if with_candidates else None

    env = _door_env()
    try:
        for method in ("dino", "archi"):
            r = _run([py, str(TOOLS / "door_detect_1f.py"), "--method", method,
                      "--run", str(work), "--no-refine", "--tile-w", "0"],
                     cwd=REPO, env=env)
            if r.returncode != 0:
                hint = ("（Grounding DINO 使用本地 Hugging Face 缓存）"
                        if method == "dino" else "")
                _log(f"照片检门（{method}）失败（退出码 {r.returncode}）："
                     f"{hint}{(r.stderr or r.stdout).strip()[-1500:]}")
                return (None, None) if with_candidates else None
        r = _run([py, str(TOOLS / "door_filter_v4.py"), "--run", str(work)],
                 cwd=REPO, env=env)
        if r.returncode != 0:
            _log(f"照片检门过滤失败（退出码 {r.returncode}）："
                 f"{(r.stderr or r.stdout).strip()[-1500:]}")
            return (None, None) if with_candidates else None
    except Exception as exc:
        _log(f"照片检门调用异常：{exc}")
        return (None, None) if with_candidates else None

    doors_dir = work / "doors"
    if not doors_dir.is_dir():
        _log("照片检门：没有产出 doors/")
        return (None, None) if with_candidates else None

    from .windows import edge_key

    skip = {str(x).strip() for x in
            (getattr(settings, "lod_door_skip_edges", None) or []) if str(x).strip()}

    out: dict[str, list[tuple[float, float, float, float]]] = {}
    cand_out: dict[str, list[tuple[float, float, float, float]]] = {}
    n_total = 0
    n_cand = 0
    by_file = {w["file"]: w for w in walls}
    for f in sorted(doors_dir.glob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            _log(f"照片检门：无法读取 {f.name}：{exc}")
            continue
        w = by_file.get(doc.get("image", ""))
        if not w:
            continue
        stem = Path(w["file"]).stem
        key = edge_key(np.array(w["a"], float), np.array(w["b"], float))
        if stem in skip or key in skip:
            _log(f"照片检门：跳过 {stem}（用户标注该立面不摆门）")
            continue
        for d in (doc.get("auto_kept") or []):
            u, y_abs, ww, hh = d["center_m"]
            y_rel = float(y_abs) - float(w["ground_y"])
            out.setdefault(key, []).append((round(float(u), 3),
                                            round(y_rel, 3),
                                            round(float(ww), 3),
                                            round(float(hh), 3)))
            n_total += 1
        for c in _leftover_candidates(doc, w):
            conv = _box_to_wall(c["box_px"], w)
            if conv is None:
                continue
            cand_out.setdefault(key, []).append(conv)
            n_cand += 1
        # 整樘宽门：只在「单方法高分 + 原生贴地 + 门前确有台阶/平台」时收一扇，
        # 并把同一樘门里被单独框出的门扇候选去掉（避免一樘门摆两扇）
        pts_wall = _points_near(dense, w)
        wide = _wide_gate_candidates(
            _raw_detections(work, stem), w,
            landing=lambda u0, u1: _wide_gate_landing(pts_wall, w, u0, u1),
            log=_log)
        if wide:
            sc_w = float(w.get("scale_px_per_m") or 0)
            u_off_w = float(w.get("u_offset_m", 0) or 0)
            spans = [((c["box_px"][0] / sc_w + u_off_w,
                       c["box_px"][2] / sc_w + u_off_w)) for c in wide]
            keep_list = []
            for one in (cand_out.get(key) or []):
                if any(a0 - 0.35 <= float(one[0]) <= a1 + 0.35 for a0, a1 in spans):
                    n_cand -= 1
                    continue
                keep_list.append(one)
            for c in wide:
                conv = _box_to_wall(c["box_px"], w)
                if conv is None:
                    continue
                keep_list.append(conv)
                n_cand += 1
            cand_out[key] = keep_list
            _log(f"照片检门：{stem} 整樘宽门 "
                 f"{(wide[0]['box_px'][2] - wide[0]['box_px'][0]) / sc_w:.2f}m"
                 f"（门前台阶 抬升{wide[0]['landing'][0]:.2f}m/"
                 f"占比{wide[0]['landing'][1]:.0%}，类 {wide[0]['cls']} "
                 f"分{wide[0]['score']:.2f}）")

    # 人工标定的门（u,y,w,h）：优先于自动候选，用于用户确认过的开口
    extra = getattr(settings, "lod_door_extra", None) or {}
    for stem, lst in extra.items():
        for w in walls:
            if Path(w["file"]).stem != str(stem):
                continue
            key = edge_key(np.array(w["a"], float), np.array(w["b"], float))
            for one in (lst or []):
                try:
                    u, y, ww, hh = (float(v) for v in one[:4])
                except Exception:
                    continue
                cand_out.setdefault(key, []).append((round(u, 3), round(y, 3),
                                                     round(ww, 3), round(hh, 3)))
                n_cand += 1
            _log(f"照片检门：{stem} 采用人工标定门位 {len(lst or [])} 扇")

    # 框投影回三维，归到真正所属的墙段（正射边距里的邻墙开口）
    cand_out = _reassign_by_3d(walls, cand_out)
    cand_out = {k: v for k, v in cand_out.items()
                if k not in skip and not any(
                    Path(w["file"]).stem in skip for w in walls
                    if edge_key(np.array(w["a"], float), np.array(w["b"], float)) == k)}

    if not n_total and not n_cand:
        _log("照片检门：没有可用门（auto_kept 与候选都为空）")
        return (None, None) if with_candidates else None
    _log(f"照片检门：{len(out)} 条边 {n_total} 扇高置信正门；"
         f"{len(cand_out)} 条边 {n_cand} 扇候选（留给示意门）")
    if with_candidates:
        return (out or None), (cand_out or None)
    return out or None
