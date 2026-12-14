# -*- coding: utf-8 -*-
"""DJI 图片序列读取、RTK 元数据与地理配准。

元数据解析已改用 ``odmcompat.photo``（从 ODM 的 ``opendm/photo.py`` 移植）：
  drone-dji:GpsLatitude / GpsLongitude / AbsoluteAltitude
  drone-dji:GimbalYawDegree / GimbalPitchDegree / GimbalRollDegree
  drone-dji:GpsStatus (RTK) / RtkStd...
COLMAP 也能从同样字段生成 pose prior，因此影像模式可以直接利用 RTK。
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from odmcompat.photo import parse_photo

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def discover_images(folder: str | Path, prefer_visible: bool = True) -> list[Path]:
    """扫描图片文件夹。

    大疆双光数据中每张照片有 `_V`（可见光）和 `_T`（热红外）两个文件；
    对三维几何重建默认只使用可见光。没有 `_V` 时使用全部图片。
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(str(folder))
    all_imgs = sorted([p for p in folder.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not all_imgs:
        raise RuntimeError(f"文件夹中没有可识别的图片：{folder}")
    visible = [p for p in all_imgs if "_V" in p.stem.upper()]
    if prefer_visible and visible:
        return visible
    # 兼容普通图片文件夹，排除明显不是影像的缩略图/联系表
    return [p for p in all_imgs if "contact" not in p.stem.lower()
            and "thumb" not in p.stem.lower()]


def read_metadata(path: Path) -> dict:
    """读取单张 DJI 照片的 XMP/EXIF 信息（复用 ODM 照片模型）。"""
    return parse_photo(Path(path)).to_legacy_dict()


def read_metadata_many(files: list[Path]) -> list[dict]:
    return [read_metadata(p) for p in files]


def _parse_time(s: str):
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def view_role_from_pitch(pitch) -> str:
    """云台俯仰 → nadir / oblique。DJI 正下视约 -90°。"""
    try:
        p = float(pitch)
    except (TypeError, ValueError):
        return "oblique"
    if not np.isfinite(p):
        return "oblique"
    return "nadir" if abs(p + 90.0) <= 15.0 else "oblique"


def _meta_for_file(by_name: dict, path: Path) -> dict:
    return by_name.get(path.name) or by_name.get(str(path)) or {}


def _time_strips(files: list[Path], metadata: list[dict],
                 gap_sec: float = 5.0) -> list[list[int]]:
    by_name = {m.get("file"): m for m in metadata if m.get("file")}
    times = [_parse_time(_meta_for_file(by_name, p).get("timestamp", ""))
             for p in files]
    groups: list[list[int]] = []
    cur: list[int] = []
    prev = None
    for i, t in enumerate(times):
        if prev is not None and t is not None and (t - prev).total_seconds() > gap_sec:
            groups.append(cur)
            cur = []
        cur.append(i)
        prev = t
    if cur:
        groups.append(cur)
    return groups or [list(range(len(files)))]


def _linspace_pick(indices: list[int], n: int) -> list[int]:
    if n <= 0 or not indices:
        return []
    n = min(n, len(indices))
    if n >= len(indices):
        return list(indices)
    idxs = np.linspace(0, len(indices) - 1, n).round().astype(int).tolist()
    return [indices[i] for i in sorted(set(idxs))]


def _annotate_roles(files: list[Path], metadata: list[dict],
                    chosen: list[int],
                    strip_of: dict[int, int] | None = None) -> list[dict]:
    by_name = {m.get("file"): dict(m) for m in metadata if m.get("file")}
    out = []
    for i in chosen:
        p = files[i]
        m = dict(_meta_for_file(by_name, p))
        m["file"] = p.name
        m["view_role"] = view_role_from_pitch(m.get("gimbal_pitch"))
        if strip_of is not None and i in strip_of:
            m["strip_id"] = int(strip_of[i])
        out.append(m)
    return out


# 8 方位中文标签（扇区中心：N, NE, E, SE, S, SW, W, NW）
_YAW_BIN_LABELS_8 = ("北", "东北", "东", "东南", "南", "西南", "西", "西北")
_YAW_BIN_LABELS_4 = ("北", "东", "南", "西")


def _norm_yaw(yaw) -> float | None:
    try:
        y = float(yaw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(y):
        return None
    return float(y % 360.0)


def _yaw_span_deg(yaws: list[float]) -> float:
    """圆形航向跨度（度）。"""
    if len(yaws) < 2:
        return 0.0
    ys = sorted(float(y % 360.0) for y in yaws)
    gaps = [(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
    gaps.append(ys[0] + 360.0 - ys[-1])
    return float(360.0 - max(gaps))


def coverage_by_yaw(metadata: list[dict], bins: int = 8,
                    oblique_only: bool = True) -> dict:
    """按云台航向统计覆盖；标出弱扇区（0 张或低于中位数一半）。"""
    bins = 4 if bins <= 4 else 8
    labels = list(_YAW_BIN_LABELS_4 if bins == 4 else _YAW_BIN_LABELS_8)
    counts = [0] * bins
    used = 0
    for m in metadata or []:
        if oblique_only and (m.get("view_role") or view_role_from_pitch(
                m.get("gimbal_pitch"))) != "oblique":
            continue
        y = _norm_yaw(m.get("gimbal_yaw"))
        if y is None:
            continue
        # 扇区 0 以正北为中心：[-22.5, 22.5) → bin0 for 8-bin
        half = 180.0 / bins
        idx = int(((y + half) % 360.0) / (360.0 / bins)) % bins
        counts[idx] += 1
        used += 1
    sectors = [{"label": labels[i], "count": int(counts[i]), "bin": i}
               for i in range(bins)]
    positive = [c for c in counts if c > 0]
    med = float(np.median(positive)) if positive else 0.0
    thr = max(1.0, med * 0.5) if med > 0 else 1.0
    weak = [labels[i] for i in range(bins) if counts[i] == 0 or counts[i] < thr]
    # 全空时不算「弱」提示（无倾斜数据）
    if used == 0:
        weak = []
    return {
        "bins": bins,
        "labels": labels,
        "counts": counts,
        "sectors": sectors,
        "oblique_with_yaw": used,
        "weak": weak,
        "summary": " · ".join(f"{labels[i]}{counts[i]}" for i in range(bins)),
        "hint": (("弱方位：" + "、".join(weak) + " — 立面糊时优先补这些倾斜带")
                 if weak else ""),
    }


def selection_summary(selected_meta: list[dict]) -> dict:
    """选片结果摘要：正射/倾斜数量与航带。"""
    nadir = sum(1 for m in selected_meta if m.get("view_role") == "nadir")
    oblique = sum(1 for m in selected_meta if m.get("view_role") == "oblique")
    strips = sorted({int(m["strip_id"]) for m in selected_meta
                     if m.get("strip_id") is not None})
    by_strip: dict[int, dict] = {}
    for m in selected_meta:
        sid = m.get("strip_id")
        if sid is None:
            continue
        sid = int(sid)
        row = by_strip.setdefault(sid, {"strip_id": sid, "nadir": 0,
                                        "oblique": 0, "count": 0,
                                        "kind": "mixed"})
        role = m.get("view_role") or "oblique"
        row[role] = int(row.get(role, 0)) + 1
        row["count"] += 1
    for row in by_strip.values():
        if row["nadir"] >= row["oblique"]:
            row["kind"] = "nadir"
        else:
            row["kind"] = "oblique"
    return {
        "nadir": nadir,
        "oblique": oblique,
        "total": len(selected_meta),
        "strips": strips,
        "strip_count": len(strips),
        "by_strip": [by_strip[k] for k in sorted(by_strip)],
        "yaw_coverage": coverage_by_yaw(selected_meta, bins=8, oblique_only=True),
    }


def _pick_oblique_strip(indices: list[int], metadata: list[dict], n: int,
                        per_cap: int = 12) -> list[int]:
    """倾斜带抽样：航向跨度 >90° 时按 N/E/S/W 扇区均衡，否则时间均匀。"""
    per_cap = max(4, int(per_cap))
    n = min(int(n), len(indices), per_cap)
    if n <= 0 or not indices:
        return []
    yaws = []
    for i in indices:
        y = _norm_yaw(metadata[i].get("gimbal_yaw"))
        if y is not None:
            yaws.append(y)
    if len(yaws) < 2 or _yaw_span_deg(yaws) <= 90.0:
        return _linspace_pick(indices, n)

    # 4 方位扇区（北为中心）
    bins = 4
    half = 180.0 / bins
    sectors: list[list[int]] = [[] for _ in range(bins)]
    for i in indices:
        y = _norm_yaw(metadata[i].get("gimbal_yaw"))
        if y is None:
            sectors[0].append(i)
            continue
        idx = int(((y + half) % 360.0) / (360.0 / bins)) % bins
        sectors[idx].append(i)
    nonempty = [s for s in sectors if s]
    if not nonempty:
        return _linspace_pick(indices, n)
    # 每扇区至少 1（若有），再均分剩余
    base = min(1, n // max(1, len(nonempty)))
    alloc = [0] * bins
    chosen: list[int] = []
    for b, sec in enumerate(sectors):
        if not sec:
            continue
        take = min(base, len(sec), n - len(chosen))
        if take > 0:
            picked = _linspace_pick(sec, take)
            chosen.extend(picked)
            alloc[b] = take
    left = n - len(chosen)
    # 按扇区大小继续补
    order = sorted(range(bins), key=lambda b: len(sectors[b]), reverse=True)
    for b in order:
        if left <= 0:
            break
        sec = sectors[b]
        if not sec:
            continue
        room = min(len(sec), per_cap) - alloc[b]
        if room <= 0:
            continue
        take = min(room, left, max(1, (n + bins - 1) // bins))
        # 避免重复已选
        remain = [i for i in sec if i not in set(chosen)]
        if not remain:
            continue
        picked = _linspace_pick(remain, take)
        chosen.extend(picked)
        alloc[b] += len(picked)
        left = n - len(chosen)
    return sorted(set(chosen))[:n]


def select_images(files: list[Path], metadata: list[dict], max_images: int = 64,
                  mode: str = "default") -> tuple[list[Path], list[dict]]:
    """按航带分层抽取。

    mode=default：时间断带后按比例抽，避免只落到一条航带。
    mode=sandbox：正射/倾斜配额（正射约 6～8，倾斜每带 4～8），贴合少图精细工作流。
    """
    mode = (mode or "default").lower()
    if not files:
        return [], []
    by_name = {m.get("file"): m for m in metadata if m.get("file")}
    # 元数据不足时按文件名对齐
    if len(metadata) == len(files):
        aligned = [dict(m) for m in metadata]
        for m, p in zip(aligned, files):
            m.setdefault("file", p.name)
    else:
        aligned = []
        for p in files:
            m = dict(_meta_for_file(by_name, p))
            m["file"] = p.name
            aligned.append(m)
    by_name = {m["file"]: m for m in aligned}

    if max_images <= 0 or len(files) <= max_images:
        strip_groups = _time_strips(files, aligned)
        strip_of = {i: si for si, g in enumerate(strip_groups) for i in g}
        chosen = list(range(len(files)))
        meta_out = _annotate_roles(files, aligned, chosen, strip_of)
        return files, meta_out

    if mode == "sandbox":
        return _select_sandbox(files, aligned, max_images)

    groups = _time_strips(files, aligned)
    strip_of = {i: si for si, g in enumerate(groups) for i in g}
    if len(groups) == 1:
        chosen = _linspace_pick(list(range(len(files))), max_images)
        meta_out = _annotate_roles(files, aligned, chosen, strip_of)
        return [files[i] for i in chosen], meta_out

    total = sum(len(g) for g in groups)
    alloc = []
    remaining = max_images
    for k, g in enumerate(groups):
        if k == len(groups) - 1:
            n = remaining
        else:
            n = max(4, int(round(max_images * len(g) / total)))
            n = min(n, remaining - 4 * (len(groups) - k - 1))
        alloc.append(max(1, n))
        remaining -= alloc[-1]
    while sum(alloc) > max_images:
        alloc[int(np.argmax(alloc))] -= 1
    while sum(alloc) < max_images:
        alloc[int(np.argmax(alloc))] += 1
    chosen: list[int] = []
    for g, n in zip(groups, alloc):
        chosen.extend(_linspace_pick(g, min(n, len(g))))
    chosen = sorted(set(chosen))[:max_images]
    meta_out = _annotate_roles(files, aligned, chosen, strip_of)
    return [files[i] for i in chosen], meta_out


def _select_sandbox(files: list[Path], metadata: list[dict],
                    max_images: int) -> tuple[list[Path], list[dict]]:
    """沙盒配额：正射约 6～8；倾斜带每带上限随带数变化（≤2 带时放宽到 12）。"""
    groups = _time_strips(files, metadata)
    strip_of = {i: si for si, g in enumerate(groups) for i in g}
    roles = [view_role_from_pitch(metadata[i].get("gimbal_pitch"))
             for i in range(len(files))]

    nadir_strips: list[list[int]] = []
    oblique_strips: list[list[int]] = []
    for g in groups:
        n_nadir = sum(1 for i in g if roles[i] == "nadir")
        if n_nadir >= max(1, len(g) - n_nadir):
            nadir_strips.append(g)
        else:
            oblique_strips.append(g)
    # 无倾斜带时退回时间比例抽样
    if not oblique_strips and not nadir_strips:
        return select_images(files, metadata, max_images=max_images, mode="default")
    if not oblique_strips:
        # 全是正射：均匀抽满上限
        chosen = _linspace_pick(list(range(len(files))), max_images)
        meta_out = _annotate_roles(files, metadata, chosen, strip_of)
        return [files[i] for i in chosen], meta_out

    n_obl = len(oblique_strips)
    # 倾斜带少时提高单带上限，减轻已有朝向上的空洞；带多时仍每带 ≤8
    per_cap = 12 if n_obl <= 2 else 8

    nadir_budget = int(np.clip(max_images // 4, 6, 8))
    nadir_budget = min(nadir_budget, max_images - 4 * max(1, n_obl))
    nadir_budget = max(4, nadir_budget)

    nadir_pool = [i for g in nadir_strips for i in g if roles[i] == "nadir"]
    if not nadir_pool:
        nadir_pool = [i for i, r in enumerate(roles) if r == "nadir"]
    if not nadir_pool and nadir_strips:
        nadir_pool = [i for g in nadir_strips for i in g]

    chosen: list[int] = []
    if nadir_pool:
        chosen.extend(_linspace_pick(nadir_pool, min(nadir_budget, len(nadir_pool))))

    remaining = max_images - len(chosen)
    if n_obl <= 0 or remaining <= 0:
        chosen = sorted(set(chosen))[:max_images]
        meta_out = _annotate_roles(files, metadata, chosen, strip_of)
        return [files[i] for i in chosen], meta_out

    per = int(np.clip(remaining // n_obl, 4, per_cap))
    if per * n_obl > remaining:
        per = max(1, remaining // n_obl)
    alloc = [min(per, len(g)) for g in oblique_strips]
    left = remaining - sum(alloc)
    order = sorted(range(n_obl), key=lambda k: len(oblique_strips[k]), reverse=True)
    for k in order:
        if left <= 0:
            break
        room = min(per_cap, len(oblique_strips[k])) - alloc[k]
        if room <= 0:
            continue
        take = min(room, left)
        alloc[k] += take
        left -= take

    for g, n in zip(oblique_strips, alloc):
        obl = [i for i in g if roles[i] == "oblique"] or list(g)
        chosen.extend(_pick_oblique_strip(obl, metadata, min(n, per_cap),
                                          per_cap=per_cap))

    chosen = sorted(set(chosen))[:max_images]
    meta_out = _annotate_roles(files, metadata, chosen, strip_of)
    return [files[i] for i in chosen], meta_out


def make_contact_sheet(files: list[Path], dest: Path, out_w: int = 1600,
                       max_images: int = 72, cols: int = 6) -> None:
    if not files:
        return
    sel = files
    if len(sel) > max_images:
        idx = np.linspace(0, len(sel) - 1, max_images).round().astype(int)
        sel = [sel[i] for i in sorted(set(idx))]
    tw, th = 260, 195
    rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 18)), (22, 25, 32))
    draw = ImageDraw.Draw(sheet)
    for i, p in enumerate(sel):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((tw, th), Image.Resampling.LANCZOS)
                tile = Image.new("RGB", (tw, th), (12, 15, 20))
                tile.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
        except Exception:
            continue
        x = (i % cols) * tw
        y = (i // cols) * (th + 18)
        sheet.paste(tile, (x, y))
        draw.text((x + 5, y + th + 3), f"#{i:02d}  {p.stem[-4:]}", fill=(205, 212, 225))
    sheet.save(dest, quality=90)

    # 额外生成原始图片数量/飞行区域图（仅用于界面预览）
    if len(files) != len(sel):
        pass


def local_enu(metadata: list[dict]) -> tuple[np.ndarray, dict]:
    """经纬度 -> 局部 ENU（米），返回位置和原点。"""
    valid = [m for m in metadata if np.isfinite(m.get("lat", np.nan))
             and np.isfinite(m.get("lon", np.nan))]
    if not valid:
        return np.zeros((0, 3)), {"lat0": 0.0, "lon0": 0.0, "alt0": 0.0}
    lat = np.array([m["lat"] for m in valid], float)
    lon = np.array([m["lon"] for m in valid], float)
    alt = np.array([m["abs_alt"] for m in valid], float)
    lat0, lon0 = float(lat.mean()), float(lon.mean())
    alt0 = float(np.nanmean(alt)) if np.isfinite(alt).any() else 0.0
    x = (lon - lon0) * 111320.0 * math.cos(math.radians(lat0))
    y = (lat - lat0) * 110540.0
    z = alt - alt0
    out = np.c_[x, y, z]
    return out, {"lat0": lat0, "lon0": lon0, "alt0": alt0}


def align_reconstruction_to_gps(recon, metadata: list[dict],
                                ransac_error: float = 1.0, *,
                               apply_transform: bool = True,
                               include_errors: bool = False) -> dict:
    """把 SfM 重建对齐到 RTK ENU，并返回精度统计。

    SfM（即使使用 COLMAP pose prior）常常仍有一个整体 Sim3 偏移；
    这里用全部注册影像的 RTK 位置做稳健 Sim3 配准。
    """
    import pycolmap
    by_name = {m["file"]: m for m in metadata}
    names, C, G = [], [], []
    for im in recon.images.values():
        if not im.has_pose:
            continue
        m = by_name.get(im.name)
        if not m:
            continue
        lat, lon, alt = m.get("lat"), m.get("lon"), m.get("abs_alt")
        if not (np.isfinite(lat) and np.isfinite(lon) and np.isfinite(alt)):
            continue
        names.append(im.name)
        C.append(np.asarray(im.projection_center(), float))
        G.append([lat, lon, alt])
    if len(names) < 5:
        return {"georeferenced": False, "reason": "too_few_rtk_images"}
    G = np.asarray(G, float)
    lat0, lon0, alt0 = G[:, 0].mean(), G[:, 1].mean(), G[:, 2].mean()
    Gm = np.c_[(G[:, 1] - lon0) * 111320.0 * math.cos(math.radians(lat0)),
               (G[:, 0] - lat0) * 110540.0,
               G[:, 2] - alt0]
    C = np.asarray(C, float)
    try:
        result = pycolmap.estimate_sim3d_robust(
            C, Gm, pycolmap.RANSACOptions(max_error=float(ransac_error),
                                          min_inlier_ratio=0.5, confidence=0.999))
        if not result:
            raise RuntimeError("estimate_sim3d_robust returned None")
        sim = result["tgt_from_src"]
    except Exception as exc:
        # 兜底：非鲁棒最小二乘
        from .mvs import _rot_align_up  # 不用于这里，仅避免循环导入问题
        # Umeyama
        mu_c, mu_g = C.mean(0), Gm.mean(0)
        X = C - mu_c
        Y = Gm - mu_g
        cov = X.T @ Y / max(len(C), 1)
        U, S, Vt = np.linalg.svd(cov)
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ D @ U.T
        scale = float((S * np.diag(D)).sum() / max((X * X).sum() / len(C), 1e-12))
        t = mu_g - scale * (R @ mu_c)
        sim = pycolmap.Sim3d(float(scale), pycolmap.Rotation3d(R), t)
    Cs = sim * C
    if apply_transform:
        recon.transform(sim)
    err = np.linalg.norm(Cs - Gm, axis=1)
    return {
        "georeferenced": True,
        "scale": float(sim.scale),
        "rotation": np.asarray(sim.rotation.matrix()).tolist(),
        "translation": np.asarray(sim.translation).tolist(),
        "origin": {"lat": float(lat0), "lon": float(lon0), "alt": float(alt0)},
        "camera_rmse": float(np.sqrt(np.mean(err ** 2))),
        "camera_mae": float(np.mean(err)),
        "camera_max_error": float(err.max()),
        "inliers": int(np.count_nonzero(err <= ransac_error)),
        **({"errors_m": dict(zip(names, err.tolist()))} if include_errors else {}),
        "registered": len(Cs),
    }


def apply_reviewed_alignment(recon, metadata, fit):
    """Apply the accepted Sim3 once and remeasure the actual transformed cameras."""
    import pycolmap
    sim = pycolmap.Sim3d(float(fit["scale"]), pycolmap.Rotation3d(np.asarray(fit["rotation"])),
                         np.asarray(fit["translation"]))
    recon.transform(sim)
    by_name = {m["file"]: m for m in metadata}
    origin = fit["origin"]
    east = 111320.0 * math.cos(math.radians(origin["lat"]))
    errors = {}
    for im in recon.images.values():
        if not im.has_pose or im.name not in fit["errors_m"]:
            continue
        m = by_name[im.name]
        target = np.array([(m["lon"]-origin["lon"])*east,
                           (m["lat"]-origin["lat"])*110540.,
                           m["abs_alt"]-origin["alt"]])
        errors[im.name] = float(np.linalg.norm(im.projection_center()-target))
    if errors.keys() != fit["errors_m"].keys():
        raise ValueError("对齐前后相机集合不一致")
    return errors


def camera_rotation_from_gimbal(yaw_deg: float, pitch_deg: float,
                                roll_deg: float = 0.0) -> np.ndarray:
    """云台角 → cam_from_world 旋转，行向量依次为相机右、下、前，世界系为 ENU。

    DJI 航向从正北顺时针为正，俯仰 0° 为水平、-90° 为正下视。
    """
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    roll = math.radians(float(roll_deg) if np.isfinite(roll_deg) else 0.0)
    forward = np.array([
        math.cos(pitch) * math.sin(yaw),
        math.cos(pitch) * math.cos(yaw),
        math.sin(pitch),
    ], float)
    n = float(np.linalg.norm(forward))
    if n < 1e-8:
        forward = np.array([0.0, 0.0, -1.0])
    else:
        forward /= n
    heading = np.array([math.sin(yaw), math.cos(yaw), 0.0])
    up_hint = heading - np.dot(heading, forward) * forward
    if float(np.linalg.norm(up_hint)) < 1e-6:
        world_up = np.array([0.0, 0.0, 1.0])
        up_hint = world_up - np.dot(world_up, forward) * forward
    up_hint = up_hint / np.linalg.norm(up_hint)
    right = np.cross(forward, up_hint)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)
    if abs(roll) > 1e-8:
        c, s = math.cos(roll), math.sin(roll)
        right, down = right * c - down * s, right * s + down * c
        right = right / np.linalg.norm(right)
        down = down / np.linalg.norm(down)
    return np.stack([right, down, forward], axis=0)


def choose_initial_pair(names: list[str], metadata: list[dict]) -> dict:
    """为航空影像选择稳定的初始像对。

    要求：同一航带/相近云台姿态、基线 6–20m、时间相近。COLMAP 若自动选择
    纹理相似但几何不相关的像对，很容易只注册一个局部小模型。
    """
    by_name = {m["file"]: m for m in metadata}
    data = []
    for i, n in enumerate(names):
        m = by_name.get(n)
        if not m:
            continue
        if not (np.isfinite(m.get("lat", np.nan)) and np.isfinite(m.get("lon", np.nan))):
            continue
        data.append((i, n, m))
    if len(data) < 2:
        return {}
    lat0 = np.mean([m["lat"] for _, _, m in data])
    lon0 = np.mean([m["lon"] for _, _, m in data])

    def xy(m):
        return np.array([(m["lon"] - lon0) * 111320.0 * math.cos(math.radians(lat0)),
                         (m["lat"] - lat0) * 110540.0])

    best = None
    for a in range(len(data)):
        ia, na, ma = data[a]
        for b in range(a + 1, min(a + 6, len(data))):
            ib, nb, mb = data[b]
            if abs(ma.get("gimbal_pitch", 0) - mb.get("gimbal_pitch", 0)) > 8:
                continue
            d = float(np.linalg.norm(xy(ma) - xy(mb)))
            if not (4.0 <= d <= 30.0):
                continue
            ta, tb = _parse_time(ma.get("timestamp", "")), _parse_time(mb.get("timestamp", ""))
            dt = abs((ta - tb).total_seconds()) if ta and tb else 99
            if dt > 12:
                continue
            dyaw = abs(ma.get("gimbal_yaw", 0) - mb.get("gimbal_yaw", 0))
            dyaw = min(dyaw, 360 - dyaw)
            if dyaw > 25:
                continue
            score = abs(d - 10.0) + dt * 0.5 + dyaw * 0.10 + a * 0.05
            # 优先正射像对：正射影像重叠关系最稳定
            if abs(ma.get("gimbal_pitch", -90) + 90.0) > 10.0:
                score += 0.8
            if best is None or score < best[0]:
                best = (score, na, nb, d)
    if best is None:
        return {}
    return {"image1": best[1], "image2": best[2],
            "baseline_m": float(best[3])}


def summary_text(metadata: list[dict]) -> str:
    if not metadata:
        return "无图片"
    n = len(metadata)
    rtk = sum(1 for m in metadata if str(m.get("rtk", "")).upper() == "RTK")
    pitches = sorted(set(round(m.get("gimbal_pitch", 0)) for m in metadata
                         if np.isfinite(m.get("gimbal_pitch", np.nan))))
    lat = [m["lat"] for m in metadata if np.isfinite(m.get("lat", np.nan))]
    lon = [m["lon"] for m in metadata if np.isfinite(m.get("lon", np.nan))]
    if lat and lon:
        area = f"范围 {min(lat):.5f}–{max(lat):.5f}°N / {min(lon):.5f}–{max(lon):.5f}°E"
    else:
        area = "无 GPS"
    return f"{n} 张图片 · RTK {rtk} 张 · 云台俯仰 {pitches} · {area}"
