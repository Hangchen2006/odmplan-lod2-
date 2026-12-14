# -*- coding: utf-8 -*-
"""照片检窗：把每面 LOD2 墙整流成正立面图，交给 win_det_heatmaps 检测，
再把窗口四角映回墙面 (u, y) 坐标，产出 lod_detail 能直接用的窗框表。

设计约束：
  * 只读第三方仓库，不 import 它的训练代码；推理跑在单独的 Python 3.8 + torch
    环境里（见 ``find_windet_python``），通过子进程调用 ``infer_json.py``。
  * 任何一环失败（没有 torch 环境、没有权重、CUDA 不可用、0 个窗）都返回 None，
    调用方据此回退到示意窗格，不让整次建模失败。
  * 不写死任何建筑尺寸/方位：墙边、地面高程、檐口高程都来自当期几何。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .config import resolve_image_dir

try:                                              # pragma: no cover
    import cv2
except Exception:
    cv2 = None

REPO = Path(__file__).resolve().parent.parent
WINDET_DIR = REPO / "third_party" / "win_det_heatmaps"
WINDET_CFG = WINDET_DIR / "experiments" / "resnet" / "infer_resnet18.yaml"
WINDET_WEIGHTS = WINDET_DIR / "weights" / "resnet18.tar"

# 校验用的窗口尺寸范围（米）：两个方向都不放太松，避免把局部检测当成窗
MIN_W, MAX_W = 0.60, 3.60
MIN_H, MAX_H = 0.60, 3.00
MIN_AREA_M2 = 0.65


def find_windet_python() -> str | None:
    """找一个能跑官方推理的解释器（Python 3.8 左右 + 带 CUDA 的旧 torch）。"""
    for key in ("ODMPLAN_WINDET_PYTHON", "WINDET_PYTHON"):
        p = os.environ.get(key, "")
        if p and Path(p).exists():
            return p
    cands = [
        r"C:\Users\admin\anaconda3\envs\windet\python.exe",
        r"D:\anaconda\envs\windet\python.exe",
        r"C:\anaconda3\envs\windet\python.exe",
    ]
    for c in cands:
        if Path(c).exists():
            return c
    return None


def windet_available() -> tuple[bool, str]:
    py = find_windet_python()
    if not py:
        return False, "找不到 win_det 的 Python 环境（可设 ODMPLAN_WINDET_PYTHON）"
    if not WINDET_WEIGHTS.exists():
        return False, f"缺少权重 {WINDET_WEIGHTS}"
    if not (WINDET_DIR / "infer_json.py").exists():
        return False, "third_party/win_det_heatmaps 不完整"
    return True, py


# --------------------------------------------------------------------------- #
# 相机
# --------------------------------------------------------------------------- #
def _cam_pose(cam: dict):
    """返回 (K, R, t, k1, w, h)；k1 支持 SIMPLE_RADIAL。"""
    K = np.asarray(cam.get("K"), np.float64)
    R = np.asarray(cam.get("R"), np.float64)
    t = np.asarray(cam.get("t"), np.float64).reshape(3)
    if K.shape != (3, 3) or R.shape != (3, 3):
        return None
    k1 = 0.0
    model = str(cam.get("model", "")).upper()
    params = cam.get("params") or []
    if model in ("SIMPLE_RADIAL", "RADIAL") and len(params) >= 4:
        k1 = float(params[3])
    w = int(cam.get("width", 0) or 0)
    h = int(cam.get("height", 0) or 0)
    return K, R, t, k1, w, h


def _project(K, R, t, k1, X):
    """世界点(Y-up 视图坐标) -> 像素；返回 (uv[N,2], 相机空间深度 z[N])。

    COLMAP/OpenMVS 的 R,t 在 Z-up 世界系里，而本工程的点云/网格是 Y-up，
    所以先做 (x, y, z) -> (x, -z, y) 的旋转再投影。
    """
    Xz = np.stack([X[:, 0], -X[:, 2], X[:, 1]], axis=1)
    Xc = Xz @ R.T + t
    z = Xc[:, 2]
    zz = np.where(np.abs(z) < 1e-9, 1e-9, z)
    x = Xc[:, 0] / zz
    y = Xc[:, 1] / zz
    if k1:
        r2 = x * x + y * y
        s = 1.0 + k1 * r2
        x = x * s
        y = y * s
    u = K[0, 0] * x + K[0, 1] * y + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    return np.stack([u, v], axis=1), z


def _load_image(path: Path):
    if cv2 is None:
        return None
    try:
        buf = np.frombuffer(Path(path).read_bytes(), np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


_IMG_INDEX: dict[str, dict[str, Path]] = {}


def image_index(image_dir) -> dict[str, Path]:
    """基名 -> 实际路径。目录名可能是乱码/代理对，这里按内容扫一遍缓存。"""
    key = str(image_dir)
    if key in _IMG_INDEX:
        return _IMG_INDEX[key]
    idx: dict[str, Path] = {}
    try:
        for p in Path(image_dir).iterdir():
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                idx[p.name.lower()] = p
    except Exception:
        pass
    _IMG_INDEX[key] = idx
    return idx


def _load_by_name(image_dir, name: str):
    idx = image_index(image_dir)
    p = idx.get(str(name).lower())
    if p is not None:
        return _load_image(p)
    # 名字可能来自另一套编码，退化为后缀匹配
    stem = Path(str(name)).stem[-6:]
    for k, v in idx.items():
        if stem and stem.lower() in k:
            return _load_image(v)
    return None


# --------------------------------------------------------------------------- #
# 立面整流
# --------------------------------------------------------------------------- #
def rectify_wall(cameras: list[dict], image_dir: Path, a, b,
                 ground_y: float, eaves_y: float,
                 px_per_m: float = 28.0, max_views: int = 4,
                 max_angle_deg: float = 72.0,
                 min_facing: float = 0.25,
                 return_mask: bool = False,
                 keep_sides: bool = False):
    """把一面墙按 (u, y) 展开成正立面图。

    返回 dict：
      image  : (H, W, 3) uint8 BGR，第 0 行 = 檐口，最后一列 = 墙终点
      scale  : 每米像素数
      coverage: 有像素的比例
      src    : 用到的影像名列表
    覆盖不足 35% 时返回 None。
    """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    origin = np.array([a[0], 0.0, a[1]], np.float64)
    ex3 = np.array([b[0] - a[0], 0.0, b[1] - a[1]], np.float64)
    L = float(np.linalg.norm(ex3))
    H = float(eaves_y) - float(ground_y)
    if L < 1.0 or H < 1.0:
        return None
    ex = ex3 / L
    ez = np.array([ex[2], 0.0, -ex[0]], np.float64)   # CCW 足迹的右手侧朝外

    W = int(round(L * px_per_m))
    Hp = int(round(H * px_per_m))
    if W < 24 or Hp < 24:
        return None
    uu = (np.arange(W) + 0.5) / px_per_m
    vv = (np.arange(Hp) + 0.5) / px_per_m
    U, V = np.meshgrid(uu, vv)                       # V=0 在顶部（檐口）
    Y = eaves_y - V
    Xw = (origin[None, None, :] + ex[None, None, :] * U[..., None]
          + np.array([0.0, 1.0, 0.0])[None, None, :] * Y[..., None])
    X = Xw.reshape(-1, 3)

    # 逐像素竞争只在同一侧内进行：墙的正面不可能被它背后的相机看到。
    # 之前是两侧一起比权重，楼内的相机偶尔权重更高，就把正面像素"抢"走并判成无效，
    # 填回来是一块纯色——整面墙中间被抹掉一块（南面正中的门就是这样丢的）。
    best_col = np.zeros((2, len(X), 3), np.uint8)
    best_w = np.full((2, len(X)), -1.0, np.float64)
    used = []
    cos_lim = np.cos(np.deg2rad(max_angle_deg))
    side = np.zeros(len(X), np.int8)   # +1: 相机在 +ez 侧, -1: 在 -ez 侧
    for ci, cam in enumerate(cameras or []):
        pose = _cam_pose(cam)
        if pose is None:
            continue
        K, R, t, k1, iw, ih = pose
        if iw <= 0 or ih <= 0:
            continue
        C_z = -R.T @ t
        C = np.array([C_z[0], C_z[2], -C_z[1]], np.float64)   # Z-up -> Y-up
        uv, z = _project(K, R, t, k1, X)
        ok = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] <= iw - 1) \
            & (uv[:, 1] >= 0) & (uv[:, 1] <= ih - 1)
        if not np.any(ok):
            continue
        idxs = np.nonzero(ok)[0]
        ray = X[idxs] - C[None, :]
        rl = np.linalg.norm(ray, axis=1)
        rn = (ray @ ez) / np.maximum(rl, 1e-9)      # <0: 相机在 +ez 侧
        facing = np.abs(rn)                          # 越正对越大
        good = facing > float(min_facing)
        if not np.any(good):
            continue
        idxs = idxs[good]
        facing = facing[good]
        rl = rl[good]
        sd = np.where(rn[good] < 0, 1, -1).astype(np.int8)
        img = _load_by_name(image_dir, cam.get("name", ""))
        if img is None:
            continue
        hgt, wid = img.shape[:2]
        sx = wid / float(iw)
        sy = hgt / float(ih)
        px = np.clip((uv[idxs, 0] * sx).astype(np.int32), 0, wid - 1)
        py = np.clip((uv[idxs, 1] * sy).astype(np.int32), 0, hgt - 1)
        col = img[py, px]                                  # BGR
        wgt = facing ** 3 * (1.0 / np.maximum(rl / 15.0, 0.35))
        side_i = np.where(sd > 0, 0, 1)              # 0: +ez 侧（正面）, 1: -ez 侧（背面）
        sel0 = idxs[side_i == 0]
        sel1 = idxs[side_i == 1]
        for s_i, sel in ((0, sel0), (1, sel1)):
            if not len(sel):
                continue
            better = wgt[side_i == s_i] > best_w[s_i][sel]
            if np.any(better):
                ss = sel[better]
                best_col[s_i][ss] = col[side_i == s_i][better]
                best_w[s_i][ss] = wgt[side_i == s_i][better]
                side[ss] = sd[side_i == s_i][better]
        if cam.get("name") not in used:
            used.append(cam.get("name"))

    # 朝向二选一：取覆盖更多的一侧，并把该侧像素拼成图
    n_pos = int(np.count_nonzero(best_w[0] >= 0.0))
    n_neg = int(np.count_nonzero(best_w[1] >= 0.0))
    use = 0 if n_pos >= n_neg else 1
    image = best_col[use].reshape(Hp, W, 3).copy()
    bw = best_w[use]
    if keep_sides:
        # 只保留选中那一侧的像素：另一侧看到的是墙的背面，不能进成图
        cover = float(np.count_nonzero(bw >= 0.0)) / float(len(X))
        mask = bw >= 0.0
        mask_strict = mask.reshape(Hp, W)
    else:
        cover = float(np.count_nonzero(bw >= 0.0)) / float(len(X))
        if cover < 0.35:
            return None
        mask = bw >= 0.0
    out = {"image": image, "scale": px_per_m, "coverage": cover,
           "length": L, "height": H, "src": used,
           "ground_y": float(ground_y), "eaves_y": float(eaves_y)}
    if return_mask:
        out["mask"] = mask.reshape(Hp, W)
        if keep_sides:
            out["mask_strict"] = mask_strict
    return out


def rectify_wall_single_view(cam: dict, image_dir, a, b,
                             ground_y: float, eaves_y: float,
                             px_per_m: float = 40.0, margin_px: float = 24.0):
    """单张影像的透视矫正：把墙的四角用单应映射成正矩形。

    与多视融合版互补——融合图会有“没人看见”的黑块，单视图没有拼接缝，
    更接近模型训练用的照片立面，召回通常更高。
    """
    if cv2 is None:
        return None
    pose = _cam_pose(cam)
    if pose is None:
        return None
    K, R, t, k1, iw, ih = pose
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    L = float(np.linalg.norm(b - a))
    H = float(eaves_y) - float(ground_y)
    if L < 1.0 or H < 1.0:
        return None
    W = int(round(L * px_per_m))
    Hp = int(round(H * px_per_m))
    if W < 24 or Hp < 24:
        return None
    c3 = np.array([
        [a[0], ground_y, a[1]], [b[0], ground_y, b[1]],
        [b[0], eaves_y, b[1]], [a[0], eaves_y, a[1]]], np.float64)
    uv, z = _project(K, R, t, k1, c3)
    if np.any(z < 0.5):
        return None
    if np.any(uv[:, 0] < -margin_px) or np.any(uv[:, 0] > iw + margin_px) \
            or np.any(uv[:, 1] < -margin_px) or np.any(uv[:, 1] > ih + margin_px):
        return None
    img = _load_by_name(image_dir, cam.get("name", ""))
    if img is None:
        return None
    hgt, wid = img.shape[:2]
    sx, sy = wid / float(iw), hgt / float(ih)
    src = uv * np.array([sx, sy])
    dst = np.array([[0, Hp], [W, Hp], [W, 0], [0, 0]], np.float32)
    Hm = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
    # 尺度太夸张（掠射角）就放弃，避免糊成一片
    area_src = abs(cv2.contourArea(src.astype(np.float32)))
    if area_src < 4000:
        return None
    out = cv2.warpPerspective(img, Hm, (W, Hp), flags=cv2.INTER_CUBIC)
    return {"image": out, "scale": px_per_m, "coverage": 1.0,
            "length": L, "height": H, "src": [cam.get("name")],
            "ground_y": float(ground_y), "eaves_y": float(eaves_y)}


def _best_views(cameras, a, b, ground_y, eaves_y, limit: int = 2,
                min_cos: float = 0.35):
    """按“正对程度 × 距离”挑几张单视矫正用的照片。"""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ex3 = np.array([b[0] - a[0], 0.0, b[1] - a[1]], np.float64)
    L = float(np.linalg.norm(ex3))
    if L < 1e-6:
        return []
    ex = ex3 / L
    ez = np.array([ex[2], 0.0, -ex[0]], np.float64)
    ctr = np.array([(a[0] + b[0]) * 0.5, (ground_y + eaves_y) * 0.5,
                    (a[1] + b[1]) * 0.5], np.float64)
    out = []
    for cam in cameras or []:
        pose = _cam_pose(cam)
        if pose is None:
            continue
        K, R, t, k1, iw, ih = pose
        Cz = -R.T @ t
        C = np.array([Cz[0], Cz[2], -Cz[1]], np.float64)
        v = C - ctr
        d = float(np.linalg.norm(v))
        if d < 1e-6:
            continue
        c = abs(float(np.dot(v / d, ez)))
        if c < min_cos:
            continue
        out.append((c / (1.0 + d / 40.0), cam))
    out.sort(key=lambda r: -r[0])
    return [c for _s, c in out[:limit]]


# --------------------------------------------------------------------------- #
# 推理（子进程）
# --------------------------------------------------------------------------- #
def run_detector(facade_paths: list[Path], workdir: Path,
                 min_score: float = 0.5, batch: int = 2,
                 window_t: float | None = None,
                 timeout: int = 1800) -> dict:
    """调 infer_json.py，返回 {文件名: [{'position': [[x,y]x4], 'score': s}]}。"""
    ok, py = windet_available()
    if not ok:
        raise RuntimeError(py)
    workdir = Path(workdir).resolve()
    img_dir = workdir / "images"
    json_dir = workdir / "json"
    img_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    for p in facade_paths:
        p = Path(p)
        dst = img_dir / (p.stem + ".jpg")
        if not dst.exists():
            dst.write_bytes(p.read_bytes())
    cmd = [py, "infer_json.py", "--cfg", str(WINDET_CFG),
           "--model", str(WINDET_WEIGHTS), "--infer", str(img_dir),
           "--json", str(json_dir), "--batch", str(int(batch)),
           "--min-score", str(float(min_score))]
    if window_t is not None and float(window_t) >= 0:
        cmd += ["--window-t", str(float(window_t))]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WINDET_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, cwd=str(WINDET_DIR), env=env,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("win_det 推理失败：\n"
                           + ("STDOUT://n" + proc.stdout[-800:] + "\nSTDERR://n"
                              + proc.stderr[-800:]))
    out = {}
    for jf in sorted(json_dir.glob("*.json")):
        if jf.name == "index.json":
            continue
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        out[Path(doc.get("image", jf.name)).stem] = doc.get("windows", [])
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _boxes_from_windows(wins: list, fr: dict,
                        u_offset: float = 0.0) -> list[tuple[float, float, float, float]]:
    """立面图（或其中一块）上的四角 -> 墙面 (u_center, y_center, w, h)，米。"""
    sc = float(fr["scale"])
    eaves = float(fr["eaves_y"])
    ground = float(fr.get("ground_y", 0.0))
    out = []
    for w in wins or []:
        pos = np.asarray(w.get("position", []), np.float64)
        if pos.shape != (4, 2):
            continue
        u = pos[:, 0] / sc + float(u_offset)
        # lod_detail 约定 y 是「离地高度」，不是绝对高程
        y = eaves - pos[:, 1] / sc - ground
        wm = float(np.max(u) - np.min(u))
        hm = float(np.max(y) - np.min(y))
        if not (MIN_W <= wm <= MAX_W and MIN_H <= hm <= MAX_H):
            continue
        if wm * hm < MIN_AREA_M2:
            continue
        if not (0.45 <= wm / max(hm, 1e-6) <= 2.2):
            continue
        out.append((float((np.min(u) + np.max(u)) * 0.5),
                    float((np.min(y) + np.max(y)) * 0.5), wm, hm))
    # 去重：中心过近且尺寸接近的合并，取先出现（score 高）的
    keep = []
    for bx in sorted(out, key=lambda r: (-(r[2] * r[3]))):
        dup = False
        for kx in keep:
            if (abs(bx[0] - kx[0]) < 0.45 and abs(bx[1] - kx[1]) < 0.45):
                dup = True
                break
        if not dup:
            keep.append(bx)
    keep.sort(key=lambda r: (round(r[1], 1), r[0]))
    return keep


def _dark_upper_windows(frame, clear_height):
    """在棚顶以上的明亮外墙上提取暗色矩形，坐标从墙起点和地面量起。"""
    scale = frame["scale"]
    height = frame["height"]
    rows = int((height - clear_height) * scale)
    if rows < MIN_H * scale:
        return []
    gray = cv2.cvtColor(frame["image"][:rows], cv2.COLOR_BGR2GRAY)
    mask = (gray < min(105, np.median(gray) - 50)).astype(np.uint8)
    # 去掉横穿窗框的细分缝，再合并被窗梃分开的玻璃。
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2]
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if min(x, gray.shape[1] - x - w, y, rows - y - h) < .15 * scale:
            continue
        if not (MIN_W <= w / scale <= MAX_W and MIN_H <= h / scale <= MAX_H
                and w * h >= MIN_AREA_M2 * scale ** 2 and area >= .78 * w * h):
            continue
        boxes.append(((x + w / 2) / scale, height - (y + h / 2) / scale,
                      w / scale, h / scale))
    return boxes


def _confirmed_windows(views):
    """至少三张独立照片的位置和尺寸吻合才采用，每张照片只投一票。"""
    result = []
    for view in views:
        for box in view:
            matches = []
            for other in views:
                for candidate in other:
                    if np.max(np.abs(np.subtract(candidate, box))) <= .18:
                        matches.append(candidate)
                        break
            if len(matches) >= 3 and not any(
                    np.linalg.norm(np.subtract(box[:2], prev[:2])) < .35 for prev in result):
                result.append(tuple(map(float, np.median(matches, axis=0))))
    return result


def detect_above_sheds(sfm, dense, buildings, settings, log=None):
    """检测贴棚主墙露出的上层窗，不改变其它立面。"""
    from .lod_buildings import _point_in_poly
    from .lod_detail import _ccw
    from .windows import edge_key

    sheds = [b for b in buildings if b.kind == "shed"]
    cameras = getattr(dense, "cameras", None) or getattr(sfm, "cameras", None) or []
    if cv2 is None or not sheds or not cameras:
        return {}
    directory = resolve_image_dir(sfm, settings)
    if directory is None:
        return {}
    boxes = {}
    for building in buildings:
        if building.kind != "building":
            continue
        ring = _ccw(building.footprint_xz)
        ground, eaves = building.ground_y, building.eaves_y
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            length = np.linalg.norm(b - a)
            if not 2.4 <= length <= 25:
                continue
            samples = np.linspace(a, b, 11)[1:-1]
            adjacent = [s for s in sheds if _point_in_poly(samples, s.footprint_xz).mean() >= .7]
            if not adjacent:
                continue
            clear = max(s.eaves_y for s in adjacent) - ground
            normal = np.array([b[1] - a[1], a[0] - b[0]]) / length
            views = {}
            for cam in _best_views(cameras, a, b, ground, eaves, limit=len(cameras)):
                _, r, t, *_ = _cam_pose(cam)
                center = -r.T @ t
                name = cam.get("name")
                if not name or name in views or (center[[0, 1]] * [1, -1] - a) @ normal <= 0:
                    continue
                frame = rectify_wall_single_view(cam, directory, a, b, ground, eaves, px_per_m=80)
                if frame is None:
                    continue
                views[name] = _dark_upper_windows(frame, clear)
                if len(views) == 4:
                    break
            confirmed = _confirmed_windows(list(views.values()))
            if confirmed:
                key = edge_key(a, b)
                boxes[key] = confirmed
                if log:
                    log(f"棚顶上方检窗：墙 {key}，{len(views)} 张照片，"
                        f"窗中心及宽高(m) {np.round(confirmed, 3).tolist()}")
    return boxes


def detect_for_buildings(sfm, dense, buildings, settings,
                         log=None, keep_dir: Path | None = None,
                         walls: list | None = None) -> dict | None:
    """对每栋楼的每条外墙整流后检窗，返回 {edge_key: [(u,y,w,h), ...]}。

    ``walls`` 可直接给 [(a, b, ground_y, eaves_y), ...]，用于只跑几面墙的试跑；
    不给时按 buildings 的足迹边展开。

    返回 None 表示「这次没做/做得不可信」，调用方应保留示意窗。
    """
    def _log(msg):
        if log:
            log(msg)

    ok, why = windet_available()
    if not ok:
        _log(f"照片检窗不可用：{why}")
        return None
    cameras = list(getattr(dense, "cameras", None) or getattr(sfm, "cameras", None) or [])
    image_dir = resolve_image_dir(sfm, settings)
    if not cameras or image_dir is None:
        _log("照片检窗跳过：缺少相机或影像目录")
        return None

    from .windows import edge_key

    min_len = float(getattr(settings, "lod_window_min_edge_m", 2.4) or 2.4)
    px_per_m = float(getattr(settings, "lod_window_px_per_m", 28.0) or 28.0)
    min_score = float(getattr(settings, "lod_window_score", 0.5) or 0.5)

    work = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="windet_"))
    work.mkdir(parents=True, exist_ok=True)
    tile_w_m = float(getattr(settings, "lod_window_tile_m", 9.6) or 9.6)
    # 展开成待检墙面列表
    if walls is None:
        # 必须和 lod_detail 用同一套足迹归一（去重复尾点 + 逆时针），
        # 否则 u 会从墙的另一端量起，窗会左右镜像。
        from .lod_detail import _ccw
        walls = []
        for b in buildings or []:
            kind = str(getattr(b, "kind", "building") or "building")
            if kind != "building":
                continue
            poly = _ccw(np.asarray(b.footprint_xz, np.float64))
            if len(poly) < 4:
                continue
            for i in range(len(poly)):
                walls.append((poly[i], poly[(i + 1) % len(poly)],
                              float(b.ground_y), float(b.eaves_y)))

    faces = []          # (edge_key, tile_dict, path)

    def _emit(img, fr, key, tag):
        """把一张立面图按 tile_w_m 切块落盘，登记到 faces。"""
        tw = max(48, int(round(tile_w_m * px_per_m)))
        step = max(1, int(round(tw * 0.75)))
        w_img = img.shape[1]
        starts = list(range(0, max(1, w_img - tw + 1), step)) or [0]
        if starts and starts[-1] + tw < w_img:
            starts.append(max(0, w_img - tw))
        for ti, s0 in enumerate(starts):
            tile = img[:, s0:min(w_img, s0 + tw)]
            if tile.shape[1] < 40 or tile.shape[0] < 40:
                continue
            fp = work / f"facade_{tag}_t{ti}.jpg"
            try:
                cv2.imwrite(str(fp), tile)
            except Exception:
                fp.write_bytes(cv2.imencode(".jpg", tile)[1].tobytes())
            faces.append((key, {"u0": s0 / px_per_m, "fr": fr,
                                "wall_len": float(fr.get("length", 0.0))}, fp))

    n_single = int(getattr(settings, "lod_window_single_views", 2) or 0)
    for wi, (p, q, ground, eaves) in enumerate(walls):
        if eaves - ground < 2.2:
            continue
        if float(np.linalg.norm(q - p)) < min_len:
            continue
        key = edge_key(p, q)
        # A) 多视融合整流（正射，但遮挡区会是黑的）
        fr = rectify_wall(cameras, image_dir, p, q, ground, eaves,
                          px_per_m=px_per_m)
        if fr is not None:
            _emit(fr["image"], fr, key, f"w{wi}")
        # B) 单视透视矫正（无拼接缝，更接近训练域）
        for vi, cam in enumerate(_best_views(cameras, p, q, ground, eaves,
                                             limit=n_single)):
            fr1 = rectify_wall_single_view(cam, image_dir, p, q, ground, eaves,
                                           px_per_m=px_per_m)
            if fr1 is not None:
                _emit(fr1["image"], fr1, key, f"w{wi}v{vi}")

    if not faces:
        _log("照片检窗：没有可用的立面整流图，回退示意窗")
        return None
    try:
        dets = run_detector([f[2] for f in faces], work,
                            min_score=min_score,
                            batch=int(getattr(settings, "lod_window_batch", 2) or 2))
    except Exception as exc:
        _log(f"照片检窗推理失败，回退示意窗：{exc}")
        return None

    boxes = {}
    n_win = 0
    wall_len = {}
    for key, meta, fp in faces:
        wins = dets.get(fp.stem, [])
        bx = _boxes_from_windows(wins, meta["fr"], u_offset=meta["u0"])
        wall_len[key] = max(wall_len.get(key, 0.0), meta.get("wall_len", 0.0))
        if bx:
            boxes.setdefault(key, []).extend(bx)
    for key, lst in boxes.items():
        # 相邻块重叠会重复检到同一个窗
        acc = []
        for bx in sorted(lst, key=lambda r: -(r[2] * r[3])):
            if not any(abs(bx[0] - ax[0]) < 0.45 and abs(bx[1] - ax[1]) < 0.45
                       for ax in acc):
                acc.append(bx)
        acc.sort(key=lambda r: (round(r[1], 1), r[0]))
        # 长墙只检出 1 个窗多半是漏检，交给对方回退示意窗更稳妥
        need = max(1, int(np.floor(wall_len.get(key, 0.0) / 10.0)))
        if len(acc) < need:
            _log("照片检窗：墙 %s（%.1fm）只检出 %d 个，按漏检处理"
                 % (key, wall_len.get(key, 0.0), len(acc)))
            continue
        boxes[key] = acc
        n_win += len(acc)
    _log(f"照片检窗：{len(wall_len)} 面墙整流，{len(boxes)} 面采用照片窗，共 {n_win} 个；"
         f"其余墙回退示意窗格")
    if n_win <= 0:
        _log("照片检窗：0 个窗，回退示意窗")
        return None
    return boxes
