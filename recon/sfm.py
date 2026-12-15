# -*- coding: utf-8 -*-
"""COLMAP / pycolmap 稀疏重建与相机位姿估计。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import cuda_colmap, dji
from .config import SfMResult, Settings


def _import_pycolmap():
    try:
        import pycolmap  # noqa: F401
    except Exception as exc:  # pragma: no cover - 环境缺失时给出可读提示
        raise RuntimeError(
            "未找到 pycolmap。请通过 run_app.bat 启动，或在支持 Python 3.12 的环境中安装 pycolmap。"
        ) from exc
    # 关闭 COLMAP C++ 的 INFO 级日志，避免刷屏；警告/错误仍保留。
    try:
        pycolmap.logging.minloglevel = 1
        pycolmap.logging.stderrthreshold = 2
    except Exception:
        pass
    return pycolmap


def _camera_dict(image, recon) -> dict:
    pose = image.cam_from_world()
    R = np.asarray(pose.rotation.matrix(), dtype=float)
    t = np.asarray(pose.translation, dtype=float)
    center = -R.T @ t
    cam = recon.cameras[image.camera_id]
    K = np.asarray(cam.calibration_matrix(), dtype=float)
    return {
        "name": image.name,
        "image_id": int(image.image_id),
        "camera_id": int(image.camera_id),
        "width": int(cam.width),
        "height": int(cam.height),
        "model": cam.model_name,
        "params": [float(x) for x in cam.params],
        "K": K.tolist(),
        "R": R.tolist(),
        "t": t.tolist(),
        "center": center.tolist(),
        "up": (-R.T @ np.array([0.0, 1.0, 0.0])).tolist(),
        "forward": (R.T @ np.array([0.0, 0.0, 1.0])).tolist(),
    }


def _sfm_cache_key(image_dir: Path, image_names: list[str], settings) -> str:
    h = hashlib.sha1()
    h.update(b"fixed-rtk-review-v6")
    if getattr(settings, "night_mode", False):
        h.update(b"night-rtk-pair-v1")
    h.update(str(Path(image_dir).resolve()).encode("utf-8", "replace"))
    for name in image_names:
        h.update(name.encode("utf-8", "replace"))
        try:
            stat = (Path(image_dir) / name).stat()
            h.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
        except OSError:
            pass
    h.update("|".join(str(x) for x in (
        settings.sfm_max_features, settings.sfm_max_image_size,
        settings.match_neighbors, settings.spatial_max_distance,
        int(settings.use_cuda_sfm), settings.colmap_exe,
        int(getattr(settings, "night_mode", False)),
        int(getattr(settings, "force_prior_position", False)),
        float(getattr(settings, "sift_peak_threshold", 0.0045)),
        float(getattr(settings, "prior_position_std_m", 1.0)),
        str(getattr(settings, "night_prior_sigma_mode", "fixed")),
        str(getattr(settings, "mask_dir", "") or ""),
    )).encode())
    return h.hexdigest()[:20]


def _prune_cache(root: Path, keep: int = 5) -> None:
    try:
        dirs = sorted([p for p in root.iterdir() if p.is_dir()],
                      key=lambda p: p.stat().st_mtime, reverse=True)
        for old in dirs[keep:]:
            shutil.rmtree(old, ignore_errors=True)
    except Exception:
        pass


def save_cache(result: "SfMResult", image_dir: Path, image_names: list[str],
               settings, log=None) -> None:
    """缓存稀疏模型；相同影像/参数下次直接跳过空三。"""
    try:
        root = Path(settings.output_root) / ".sfm_cache"
        key = _sfm_cache_key(image_dir, image_names, settings)
        cache = root / key
        if cache.exists():
            shutil.rmtree(cache, ignore_errors=True)
        (cache / "sparse").mkdir(parents=True, exist_ok=True)
        shutil.copytree(result.sparse_dir, cache / "sparse" / "0")
        for name in ("sfm_summary.json", "sparse.ply", "cuda_colmap.log", "rtk_review.json"):
            src = Path(result.sparse_dir).parent / name
            if src.exists():
                shutil.copy2(src, cache / name)
        (cache / "meta.json").write_text(json.dumps({
            "registered": result.registered, "total": result.total,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        _prune_cache(root, keep=5)
        if log:
            log(f"空三结果已写入缓存：{key}（下次相同影像可跳过 SfM）")
    except Exception:
        pass


def load_cache(image_dir: Path, image_names: list[str], settings,
               workspace: Path, log=None) -> "SfMResult | None":
    """尝试从缓存恢复稀疏模型，返回可直接用于 MVS/网格的 SfMResult。"""
    try:
        root = Path(settings.output_root) / ".sfm_cache"
        key = _sfm_cache_key(image_dir, image_names, settings)
        cache = root / key
        sparse0 = cache / "sparse" / "0"
        summary_path = cache / "sfm_summary.json"
        if not (sparse0 / "cameras.bin").exists() or not summary_path.exists():
            return None
        workspace = Path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        target = workspace / "sparse" / "0"
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(sparse0, target)
        for name in ("sfm_summary.json", "sparse.ply", "cuda_colmap.log", "rtk_review.json"):
            src = cache / name
            if src.exists():
                shutil.copy2(src, workspace / name)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if log:
            log(f"空三缓存命中：{key}（跳过 SfM，注册 "
                f"{summary.get('registered')}/{summary.get('total_images')}）")
        return SfMResult(
            reconstruction=None,
            database=workspace / "database.db",
            sparse_dir=target,
            sparse_ply=workspace / "sparse.ply",
            registered=int(summary.get("registered", 0)),
            total=int(summary.get("total_images", len(image_names))),
            points=int(summary.get("points3D", 0)),
            mean_reproj=float(summary.get("mean_reproj_error", 0.0)),
            cameras=summary.get("cameras", []),
            up_vector=summary.get("up_vector", [0.0, 0.0, 1.0]),
            elapsed=0.0,
            geo=summary.get("geo", {}),
            backend="SfM cache（" + str(summary.get("backend", "")) + "）",
            image_dir=Path(image_dir),
            pairs=int(summary.get("pairs", 0)),
            focal_px=float(summary.get("focal_px", 0.0)),
            registered_names=list(summary.get("registered_names") or []),
            unregistered_names=list(summary.get("unregistered_names") or []),
        )
    except Exception:
        return None


def _sigma_from_capture(meta: dict | None, base_std: float, mode: str) -> float:
    """按单张影像 RTK/GPS 质量映射位置先验 σ（米）。"""
    base = float(max(0.05, base_std))
    if mode == "day_fixed":
        if not meta or str(meta.get("rtk_flag")) != "50":
            return base
        try:
            std = [float(meta[k]) for k in ("rtk_std_lat", "rtk_std_lon", "rtk_std_hgt")]
        except (KeyError, ValueError, TypeError):
            return base
        # Use the least precise axis; allow for camera/antenna offsets.
        if all(math.isfinite(v) and v > 0 for v in std):
            return max(.02, max(std))
        return base
    if (mode or "fixed").lower() != "auto" or not meta:
        return base
    is_rtk = bool(meta.get("is_rtk"))
    xy = meta.get("rtk_std_lat", meta.get("gps_xy_stddev", float("nan")))
    try:
        xy = float(xy)
    except Exception:
        xy = float("nan")
    if is_rtk:
        if math.isfinite(xy) and xy > 0:
            return float(np.clip(xy, 0.05, 2.0))
        return min(base, 0.35)
    # 普通 GPS：放宽，避免过紧拉歪 BA
    if math.isfinite(xy) and xy > 0:
        return float(np.clip(max(xy, 2.0), 2.0, 8.0))
    return max(base, 2.5)


def _prepare_prior_positions(db_path: Path, std_m: float = 1.0, log=None,
                             sigma_mode: str = "fixed",
                             capture_by_name: dict | None = None) -> dict:
    """把 WGS84 pose prior 转成局部 ENU 笛卡尔坐标，并补协方差。

    COLMAP 4.2 对 WGS84 先验的支持要求协方差，且直接混用经纬度/米制
    容易把 BA 拉坏；先统一成局部 ENU（米），再作为位置先验使用。
    ``sigma_mode=auto`` 时按照片 RTK/GPS 质量分档 σ。
    """
    summary = {"changed": 0, "sigma_min": None, "sigma_max": None,
               "sigma_mean": None, "mode": sigma_mode or "fixed"}
    try:
        import pycolmap
        db = pycolmap.Database.open(str(db_path))
        priors = db.read_all_pose_priors()
        if not priors:
            db.close()
            return summary
        lats = [p.position[0] for p in priors if p.has_position()]
        lons = [p.position[1] for p in priors if p.has_position()]
        alts = [p.position[2] for p in priors if p.has_position()]
        if not lats:
            db.close()
            return summary
        lat0, lon0, alt0 = float(np.mean(lats)), float(np.mean(lons)), float(np.mean(alts))
        capture_by_name = capture_by_name or {}
        # image_id -> name
        id_to_name = {}
        try:
            for im in db.read_all_images():
                id_to_name[int(im.image_id)] = str(im.name)
        except Exception:
            id_to_name = {}
        sigmas = []
        changed = 0
        for p in priors:
            if not p.has_position():
                continue
            image_id = getattr(p, "image_id", None)
            if image_id is None:
                image_id = getattr(getattr(p, "corr_data_id", None), "id", -1)
            name = id_to_name.get(int(image_id), "")
            meta = capture_by_name.get(name) or capture_by_name.get(Path(name).name)
            sig = _sigma_from_capture(meta, std_m, sigma_mode)
            sigmas.append(sig)
            s2 = float(sig) ** 2
            la, lo, al = p.position
            if p.coordinate_system != pycolmap.PosePriorCoordinateSystem.CARTESIAN:
                p.position = [
                    (lo - lon0) * 111320.0 * math.cos(math.radians(lat0)),
                    (la - lat0) * 110540.0,
                    al - alt0,
                ]
                p.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
            p.position_covariance = np.array([[s2, 0.0, 0.0],
                                              [0.0, s2, 0.0],
                                              [0.0, 0.0, s2]], np.float64)
            db.update_pose_prior(p)
            changed += 1
        db.close()
        summary["changed"] = changed
        if sigmas:
            summary["sigma_min"] = round(float(min(sigmas)), 3)
            summary["sigma_max"] = round(float(max(sigmas)), 3)
            summary["sigma_mean"] = round(float(np.mean(sigmas)), 3)
        if log and changed:
            if summary["sigma_mean"] is not None:
                log(f"已把 {changed} 个 WGS84 位置先验转为局部 ENU"
                    f"（mode={sigma_mode}，σ∈"
                    f"[{summary['sigma_min']:.2f},{summary['sigma_max']:.2f}] m，"
                    f"均 {summary['sigma_mean']:.2f} m）")
            else:
                log(f"已把 {changed} 个 WGS84 位置先验转为局部 ENU（σ={std_m:.2f} m）")
        return summary
    except Exception as exc:
        if log:
            log(f"位置先验预处理失败：{exc}")
        return summary


def _maybe_supplement_sequential(pycolmap, db, images, settings, match, verification,
                                 cpu, n_pairs, used_spatial, log=None) -> int:
    """夜间：空间匹配像对偏少时，再补一轮顺序匹配（不替换已有像对）。"""
    n_img = max(1, len(images))
    # 经验：平均每图至少 ~2.5 个有效像对才算够密；夜间更易稀疏
    min_pairs = max(8, int(n_img * 2.5))
    night = bool(getattr(settings, "night_mode", False))
    if not (night and used_spatial and int(n_pairs or 0) < min_pairs):
        return int(n_pairs or 0)
    if log:
        log(f"夜间像对偏少（{int(n_pairs or 0)} < {min_pairs}），补充顺序匹配")
    try:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = int(min(24, max(10, n_img // 3)))
        pairing.quadratic_overlap = True
        pycolmap.match_sequential(
            db,
            matching_options=match,
            pairing_options=pairing,
            verification_options=verification,
            device=pycolmap.Device.cpu,
        )
        database = pycolmap.Database.open(db)
        try:
            n_pairs = int(database.num_verified_image_pairs())
        finally:
            database.close()
        if log:
            log(f"补充顺序匹配后：{n_pairs:,} 个有效影像对")
    except Exception as exc:
        if log:
            log(f"补充顺序匹配失败（继续用现有像对）：{exc}")
    return int(n_pairs or 0)


def _meta_by_name(capture_metadata: list[dict] | None, name: str) -> dict | None:
    for row in capture_metadata or []:
        if not isinstance(row, dict):
            continue
        file_name = str(row.get("file") or row.get("filename") or "")
        if file_name == name or Path(file_name).name == name:
            return row
    return None


def _pose_from_metadata(meta: dict, lat0: float, lon0: float, alt0: float):
    """RTK + 云台角 → (R cam_from_world, t, center_enu)。"""
    lat, lon, alt = meta.get("lat"), meta.get("lon"), meta.get("abs_alt")
    yaw, pitch = meta.get("gimbal_yaw"), meta.get("gimbal_pitch")
    if not all(isinstance(v, (int, float)) and np.isfinite(v)
               for v in (lat, lon, alt, yaw, pitch)):
        return None
    roll = meta.get("gimbal_roll", 0.0)
    x = (float(lon) - lon0) * 111320.0 * math.cos(math.radians(lat0))
    y = (float(lat) - lat0) * 110540.0
    z = float(alt) - alt0
    center = np.array([x, y, z], np.float64)
    R = dji.camera_rotation_from_gimbal(float(yaw), float(pitch), float(roll))
    t = -R @ center
    return R, t, center


def _reconstruct_from_priors(pycolmap, db_path: Path, frame_dir: Path, workspace: Path,
                             capture_metadata: list[dict] | None, log=None):
    """增量建图失败时，用 RTK 位置和云台角播种位姿，再三角化并做光束法平差。"""
    db = pycolmap.Database.open(str(db_path))
    try:
        db_images = list(db.read_all_images())
        db_cameras = list(db.read_all_cameras())
    finally:
        db.close()
    metas = []
    for im in db_images:
        meta = _meta_by_name(capture_metadata, str(im.name))
        if meta is None:
            if log:
                log(f"位姿回退跳过：缺少 {im.name} 的 RTK/云台元数据")
            return None
        metas.append(meta)
    lats = [float(m["lat"]) for m in metas]
    lons = [float(m["lon"]) for m in metas]
    alts = [float(m["abs_alt"]) for m in metas]
    lat0, lon0, alt0 = float(np.mean(lats)), float(np.mean(lons)), float(np.mean(alts))
    recon = pycolmap.Reconstruction()
    for cam in db_cameras:
        recon.add_camera_with_trivial_rig(cam)
    db = pycolmap.Database.open(str(db_path))
    try:
        db_images = list(db.read_all_images())
    finally:
        db.close()
    for im in db_images:
        meta = _meta_by_name(capture_metadata, str(im.name))
        posed = _pose_from_metadata(meta, lat0, lon0, alt0)
        if posed is None:
            if log:
                log(f"位姿回退跳过：{im.name} 的云台或位置无效")
            return None
        R, t, _center = posed
        try:
            image = pycolmap.Image(
                name=str(im.name),
                points2D=im.points2D,
                camera_id=int(im.camera_id),
                image_id=int(im.image_id),
            )
        except Exception:
            image = pycolmap.Image(
                name=str(im.name),
                camera_id=int(im.camera_id),
                image_id=int(im.image_id),
            )
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(R), np.asarray(t, np.float64))
        recon.add_image_with_trivial_frame(image, pose)
    out = workspace / "_prior_sfm"
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    if log:
        log("增量建图未完成，改用 RTK + 云台角初始位姿做三角化")
    recon = pycolmap.triangulate_points(
        recon, db_path, frame_dir, out, clear_points=True, refine_intrinsics=False)
    opts = pycolmap.BundleAdjustmentOptions()
    opts.refine_focal_length = False
    opts.refine_principal_point = False
    opts.refine_extra_params = False
    opts.refine_sensor_from_rig = False
    pycolmap.bundle_adjustment(recon, opts)
    if log:
        log(f"先验位姿三角化：注册 {recon.num_reg_images()} 张，"
            f"{recon.num_points3D():,} 点")
    if int(recon.num_reg_images()) < 3 or int(recon.num_points3D()) < 30:
        return None
    return recon


def _night_rtk_pair(settings, init_ids, metadata, count):
    """Only pair seeding with extensive fixed RTK coverage warrants automatic priors."""
    return bool(settings.night_mode and init_ids and
                sum(str(m.get("rtk_flag")) == "50" for m in (metadata or []))
                >= max(10, 0.8 * count))


def _rtk_reasons(fit, fixed_count, registered):
    reasons = []
    n = fit["registered"]
    if n < max(10, .9*fixed_count, .8*registered):
        reasons.append("固定解覆盖不足")
    rmse = fit["camera_rmse"]
    if rmse is None or not math.isfinite(rmse):
        reasons.append("相机残差不可用")
    else:
        if rmse > 2:
            reasons.append("RMSE 超过 2 米")
        if fit["inliers"] < .9*n:
            reasons.append("1 米内点不足 90%")
        if fit.get("camera_max_error", 0) > 5:
            reasons.append("单张偏差超过 5 米")
    return reasons


def _night_rtk_ok(fit, fixed_count):
    return bool(fit and not _rtk_reasons(fit, fixed_count, fit["registered"]))


def _rtk_review(errors, fixed_count, registered, *, fixed=()):
    """Evaluate only fixed RTK positions, including the worst individual pose."""
    values = np.asarray(list(errors.values()), dtype=float)
    valid = bool(len(values) and np.isfinite(values).all())
    rmse = float(np.sqrt(np.mean(values**2))) if valid else None
    maximum = float(values.max()) if valid else None
    inliers = int(np.count_nonzero(values <= 1.0))
    fit = dict(registered=len(values), inliers=inliers, camera_rmse=rmse,
               camera_max_error=maximum,
               errors_m={k:v if math.isfinite(v) else None for k,v in errors.items()})
    fit["reasons"] = _rtk_reasons(fit, fixed_count, registered)
    # A local block can drift together while the global 90% test still passes.
    # Use capture order, never COLMAP's image iteration order.
    if valid and fixed:
        times = [dji._parse_time(m.get("timestamp") or "") for m in fixed]
        if all(times) and len({dt.tzinfo is None for dt in times}) == 1:
            streak = []
            for _, meta in sorted(zip(times, fixed), key=lambda item: item[0]):
                name = meta.get("file")
                if errors.get(name, 0.) <= 2.:
                    streak.clear()
                    continue
                streak.append(name)
                if len(streak) == 3:
                    fit["reasons"].append(
                        f"连续三张固定解相机偏差超过 2 米（{streak[0]} 至 {name}）")
                    break
    return fit


def _alternate_heading_pair(names, metadata, primary):
    """Choose a fixed-RTK pair from another flight direction when available."""
    by_name = {m["file"]: m for m in metadata}
    try:
        heading = float(by_name[primary["image1"]]["gimbal_yaw"])
    except (KeyError, TypeError, ValueError):
        return {}
    other = []
    for name in names:
        m = by_name.get(name, {})
        if str(m.get("rtk_flag")) != "50" or name in (primary["image1"],primary["image2"]):
            continue
        try:
            delta = (float(m["gimbal_yaw"])-heading+180)%360-180
        except (KeyError,TypeError,ValueError):
            continue
        if abs(delta) >= 45:
            other.append(name)
    return dji.choose_initial_pair(other,metadata)


def _visual_support(model):
    """Do not accept a tightly constrained position-only solution."""
    tracks = [int(im.num_points3D) for im in model.images.values() if im.has_pose]
    error = np.array([p.error for p in model.points3D.values()], dtype=float)
    valid = bool(error.size and np.isfinite(error).all() and (error>=0).all())
    mean = float(np.mean(error)) if valid else None
    p90 = float(np.percentile(error,90)) if valid else None
    minimum = min(tracks,default=0)
    return dict(min_points=minimum,mean_px=mean,p90_px=p90,
                passed=bool(valid and minimum>=30 and mean<=1.5 and p90<=3.))


def _validated_mapping(model, fixed, attempt, workspace, *, forced, night,
                       fix_focal, log, cancel, other_pair=None, adaptive=False):
    """Write each decision before retrying or handing a model to dense reconstruction."""
    report = dict(fixed=len(fixed), attempts=[], accepted=None)
    path = workspace / "rtk_review.json"
    minimum = .9 * model.num_reg_images()
    retries = [("initial", forced, 0)]
    if night:
        retries.extend([("rtk_retry_pair", True, 1), ("rtk_retry_pair_alt", True, 2),
                        ("rtk_retry_auto", False, 3)])
        if other_pair:
            retries.append(("rtk_retry_heading", True, 4))
        if adaptive:
            retries.extend([("rtk_retry_sigma", True, 1), ("rtk_retry_sigma_alt", True, 2)])
    else:
        retries.extend([("rtk_retry_auto", False, 1), ("rtk_retry_seed", forced, 2)])
        if adaptive:
            retries.extend([("rtk_retry_sigma", forced, 1), ("rtk_retry_sigma_alt", False, 2)])
    for tag, use_pair, seed in retries:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        opts = dict(refine_focal=not fix_focal, force_pair=use_pair, seed=seed)
        if tag == "rtk_retry_heading":
            opts["pair"] = other_pair
        candidate = model if not seed else attempt(tag, **opts)
        count = int(candidate.num_reg_images()) if candidate is not None else 0
        row = dict(tag=tag, model_images=count)
        if tag == "rtk_retry_heading":
            row["pair"] = other_pair
        if count < minimum:
            row["reasons"] = ["无模型或注册数量下降超过 10%"]
        else:
            try:
                fit = dji.align_reconstruction_to_gps(
                    candidate, fixed, apply_transform=False, include_errors=True)
                row.update(_rtk_review(fit.get("errors_m", {}), len(fixed), count, fixed=fixed))
                if tag.startswith("rtk_retry_sigma"):
                    row["visual"] = _visual_support(candidate)
                    if not row["visual"]["passed"]:
                        row["reasons"].append("三维点支撑或重投影精度不足")
            except Exception as exc:
                row["reasons"] = [f"无法计算相机残差 {exc}"]
        report["attempts"].append(row)
        if not row["reasons"]:
            report["accepted"] = tag
        path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
        if log:
            detail = ""
            if row.get("camera_rmse") is not None:
                worst = max(row["errors_m"],key=row["errors_m"].get)
                detail = (f"RMSE={row['camera_rmse']:.3f}m，内点 {row['inliers']}/{row['registered']}，"
                          f"最大 {row['camera_max_error']:.2f}m（{worst}）")
            verdict = "、".join(row["reasons"]) or "通过"
            if row["reasons"] and len(report["attempts"]) < len(retries):
                verdict += "，自动重试建图"
            log(f"空三 RTK 复核 {tag}：{detail} {verdict}")
        if not row["reasons"]:
            return candidate, {k:row[k] for k in (
                "tag","camera_rmse","camera_max_error","registered","inliers")}, fit
    raise RuntimeError("空三 RTK 复核未通过：重试后仍无法确认相机位置，已在稠密重建前停止。")


def run_sfm(frame_dir: Path, workspace: Path, settings: Settings,
            progress=None, log=None, cancel=None, image_names: list[str] | None = None,
            capture_metadata: list[dict] | None = None) -> SfMResult:
    pycolmap = _import_pycolmap()
    t_start = time.time()
    frame_dir = Path(frame_dir)
    if image_names:
        images = [frame_dir / n for n in image_names]
    else:
        images = sorted([p for p in frame_dir.iterdir()
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if len(images) < 6:
        raise RuntimeError("图像数量不足，无法进行运动恢复结构。")
    min_reg = 6
    names = [p.name for p in images]
    image_mode = settings.input_kind == "images"

    workspace.mkdir(parents=True, exist_ok=True)
    db = workspace / "database.db"
    sparse_dir = workspace / "sparse"
    if db.exists():
        db.unlink()
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    cpu = max(2, min(12, os.cpu_count() or 4))
    if log:
        kind = "无人机图片" if image_mode else "视频关键帧"
        log(f"COLMAP SfM：{len(images)} 张{kind}，{cpu} 线程（SIFT + 增量式建图）")
        if getattr(settings, "use_cuda_sfm", False) and cuda_colmap.find_colmap(
                getattr(settings, "colmap_exe", "") or ""):
            log("COLMAP CUDA 前端：GPU SIFT + GPU 匹配；增量建图/BA 在 CPU")
        else:
            log("PyCOLMAP 为 CPU 版：SfM 阶段不使用 GPU；GPU 将在稠密 MVS 阶段启用")

    init_pair = {}
    if image_mode and capture_metadata:
        try:
            init_pair = dji.choose_initial_pair(names, capture_metadata)
        except Exception:
            init_pair = {}

    cuda_meta = None
    orig_frame_dir = frame_dir
    if getattr(settings, "use_cuda_sfm", False):
        try:
            if progress:
                progress(0.03, "CUDA COLMAP 提取特征 / 匹配")
            if log:
                log("CUDA COLMAP 前端：GPU SIFT + GPU 特征匹配")
            cuda_meta = cuda_colmap.run_frontend(
                images, workspace, settings,
                progress=progress, log=log, cancel=cancel)
            db = Path(cuda_meta["db"])
            frame_dir = Path(cuda_meta["image_dir"])
        except Exception as exc:
            cuda_meta = None
            db = workspace / "database.db"
            frame_dir = orig_frame_dir
            if log:
                log(f"CUDA COLMAP 前端失败，回退 PyCOLMAP CPU：{exc}")

    if cuda_meta is None:
        # 1) SIFT 特征（COLMAP 会从 DJI XMP 自动读取 GPS / 焦距先验）
        if progress:
            progress(0.03, "提取 SIFT 特征")
        if log:
            log("步骤 1/3 · 提取 SIFT 特征（COLMAP 自动读取 EXIF/XMP 的 GPS 与焦距先验）")
        ext = pycolmap.FeatureExtractionOptions()
        ext.max_image_size = int(settings.sfm_max_image_size)
        ext.num_threads = cpu
        ext.use_gpu = False
        ext.sift.max_num_features = int(settings.sfm_max_features)
        ext.sift.peak_threshold = float(getattr(settings, "sift_peak_threshold", 0.0045))
        ext.sift.estimate_affine_shape = False
        # 相机模型可由 settings 指定；默认保持 SIMPLE_RADIAL 兼容旧结果
        _cam = str(getattr(settings, "camera_model", "") or "").strip() or "SIMPLE_RADIAL"
        reader_kwargs = {"camera_model": _cam}
        mask_dir = str(getattr(settings, "mask_dir", "") or "")
        if mask_dir and Path(mask_dir).is_dir() and any(Path(mask_dir).glob("*.png")):
            reader_kwargs["mask_path"] = mask_dir
            if log:
                log(f"使用夜间 mask：{mask_dir}")
        pycolmap.extract_features(
            db, frame_dir,
            image_names=names,
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=pycolmap.ImageReaderOptions(**reader_kwargs),
            extraction_options=ext,
            device=pycolmap.Device.cpu,
        )
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")

        # 2) 匹配：无人机图片优先使用 GPS 邻域；视频使用顺序匹配
        if progress:
            progress(0.28, "匹配影像对")
        match = pycolmap.FeatureMatchingOptions()
        match.num_threads = cpu
        match.use_gpu = False
        match.max_num_matches = 16384 if image_mode else 32768
        match.sift.max_ratio = 0.9 if image_mode else 0.85
        match.sift.max_distance = 0.85
        match.sift.cross_check = True
        verification = pycolmap.TwoViewGeometryOptions(min_num_inliers=12)
        database = pycolmap.Database.open(db)
        num_priors = int(database.num_pose_priors())
        used_spatial = False
        if image_mode and (bool(getattr(settings, "force_prior_position", False))
                           or num_priors >= max(3, len(images) // 2)):
            if log:
                log(f"步骤 2/3 · GPS 邻域匹配（{num_priors} 个位置先验，"
                    f"每图最多 {settings.match_neighbors} 个邻居，半径 {settings.spatial_max_distance:.0f}m）")
            try:
                pairing = pycolmap.SpatialPairingOptions(
                    ignore_z=True,
                    max_distance=float(settings.spatial_max_distance),
                    max_num_neighbors=int(settings.match_neighbors),
                    min_num_neighbors=3,
                    num_threads=cpu,
                )
                pycolmap.match_spatial(
                    db,
                    matching_options=match,
                    pairing_options=pairing,
                    verification_options=verification,
                    device=pycolmap.Device.cpu,
                )
                used_spatial = True
            except Exception as exc:
                if log:
                    log(f"GPS 邻域匹配失败，回退到顺序匹配：{exc}")
        if not used_spatial:
            if log:
                log("步骤 2/3 · 顺序匹配（quadratic overlap）")
            pairing = pycolmap.SequentialPairingOptions()
            pairing.overlap = int(min(20, max(8, len(images) // 3)))
            pairing.quadratic_overlap = True
            pycolmap.match_sequential(
                db,
                matching_options=match,
                pairing_options=pairing,
                verification_options=verification,
                device=pycolmap.Device.cpu,
            )
        try:
            n_pairs = int(database.num_verified_image_pairs())
        except Exception:
            n_pairs = 0
        database.close()
        n_pairs = _maybe_supplement_sequential(
            pycolmap, db, images, settings, match, verification, cpu,
            n_pairs, used_spatial, log=log)
        database = pycolmap.Database.open(db)
        if log:
            log(f"匹配完成：{int(n_pairs or 0):,} 个有效影像对")
    else:
        database = pycolmap.Database.open(db)
        try:
            num_priors = int(database.num_pose_priors())
        except Exception:
            num_priors = 0
        try:
            n_pairs = int(database.num_verified_image_pairs())
        except Exception:
            n_pairs = 0
        if log:
            log(f"CUDA COLMAP 匹配完成：{n_pairs:,} 个有效影像对，"
                f"{num_priors} 个位置先验")
        # 构造与 CPU 路径一致的 match options，供夜间补匹配
        match = pycolmap.FeatureMatchingOptions()
        match.num_threads = cpu
        match.use_gpu = False
        match.max_num_matches = 16384
        match.sift.max_ratio = 0.9
        match.sift.max_distance = 0.85
        match.sift.cross_check = True
        verification = pycolmap.TwoViewGeometryOptions(min_num_inliers=12)
        database.close()
        n_pairs = _maybe_supplement_sequential(
            pycolmap, db, images, settings, match, verification, cpu,
            n_pairs, used_spatial=True, log=log)
        database = pycolmap.Database.open(db)

    init_ids = {}
    other_pair = None
    if image_mode and init_pair:
        try:
            init_ids = {
                "id1": int(database.read_image_with_name(init_pair["image1"]).image_id),
                "id2": int(database.read_image_with_name(init_pair["image2"]).image_id),
            }
        except Exception:
            init_ids = {}
        if _night_rtk_pair(settings, init_ids, capture_metadata, len(images)):
            try:
                alt = _alternate_heading_pair(names,capture_metadata,init_pair)
                if alt:
                    other_pair = dict(alt,
                        id1=int(database.read_image_with_name(alt["image1"]).image_id),
                        id2=int(database.read_image_with_name(alt["image2"]).image_id))
            except Exception as exc:
                if log:
                    log(f"备用航向像对不可用：{exc}")
    try:
        has_focal_prior = all(bool(c.has_prior_focal_length)
                              for c in database.read_all_cameras())
    except Exception:
        has_focal_prior = False
    database.close()
    if cancel is not None and cancel.is_set():
        raise RuntimeError("用户取消")

    # 3) 增量式 SfM + 光束法平差
    prior_summary = {"changed": 0}
    explicit_prior = bool(getattr(settings, "force_prior_position", False))
    night_pair = _night_rtk_pair(settings, init_ids, capture_metadata, len(images))
    if explicit_prior or night_pair:
        cap_by_name = {}
        for row in (capture_metadata or []):
            if not isinstance(row, dict):
                continue
            for key in ("filename", "file"):
                if row.get(key):
                    cap_by_name[str(row[key])] = row
                    cap_by_name[Path(str(row[key])).name] = row
        prior_summary = _prepare_prior_positions(
            db, float(getattr(settings, "prior_position_std_m", 1.0)), log=log,
            sigma_mode=str(getattr(settings, "night_prior_sigma_mode", "fixed")
                           if settings.night_mode and explicit_prior else "fixed"),
            capture_by_name=cap_by_name)
    if night_pair and prior_summary["changed"] < max(10, 0.8 * len(images)):
        raise RuntimeError("夜景空三位置先验不足，无法核验 RTK 约束。")
    if night_pair and log:
        log(f"夜景 RTK 软约束 + 初始像对 {init_pair['image1']} / {init_pair['image2']}")
    if progress:
        progress(0.64, "增量式 SfM / 光束法平差")
    if log:
        log("步骤 3/3 · 增量式建图 + 全局 Bundle Adjustment")

    # 影像模式：COLMAP 从 EXIF 得到 focal prior，但建图时如果让 BA 自由
    # refine focal，120 张等大子集可能把焦距拉塌（实测 2795px -> 284px），
    # 导致只注册一个局部小模型。优先固定焦距；失败再放开重试。
    fix_focal = bool(image_mode and has_focal_prior)
    if bool(getattr(settings, "sfm_start_refine_focal", False)):
        fix_focal = False
    if log and fix_focal:
        log("影像 EXIF 有焦距先验：建图阶段固定焦距（避免焦距漂移）")

    def build_opts(refine_focal: bool, force_pair: bool, relax: bool = False, seed=0,
                   pair=None, adaptive=False):
        o = pycolmap.IncrementalPipelineOptions()
        o.num_threads = cpu
        o.multiple_models = False
        o.extract_colors = True
        o.min_num_matches = 12
        o.min_model_size = max(6, len(images) // 8)
        o.ba_use_gpu = False
        o.ba_refine_focal_length = bool(refine_focal)
        o.ba_refine_principal_point = False
        if settings.night_mode or bool(getattr(settings, "force_prior_position", False)):
            o.ba_refine_extra_params = False
            o.mapper.abs_pose_refine_extra_params = False
        o.mapper.init_min_tri_angle = 2.0 if relax else (4.0 if image_mode else 5.0)
        o.mapper.init_max_error = 6.0 if image_mode else 5.0
        o.mapper.abs_pose_refine_focal_length = bool(refine_focal)
        o.mapper.abs_pose_min_num_inliers = 15 if settings.night_mode else 20
        o.mapper.abs_pose_min_inlier_ratio = 0.10 if settings.night_mode else (
            0.15 if image_mode else 0.20)
        o.mapper.filter_max_reproj_error = 4.0
        if force_pair and image_mode and init_ids:
            try:
                o.init_image_id1 = (pair or init_ids)["id1"]
                o.init_image_id2 = (pair or init_ids)["id2"]
                o.init_num_trials = 1
            except Exception:
                pass
        if relax:
            o.mapper.init_min_num_inliers = 40 if settings.night_mode else 60
        # 夜间/强制空间先验：WGS84 先验已转局部 ENU，作为位置软约束参与 BA
        if night_pair or seed:
            o.random_seed = seed
        force_prior = explicit_prior or night_pair or adaptive
        o.use_prior_position = force_prior
        o.use_robust_loss_on_prior_position = force_prior and not adaptive
        if force_prior:
            o.prior_position_loss_scale = 1.0
        return o

    def attempt(tag: str, refine_focal: bool, force_pair: bool, seed=0, pair=None):
        if tag == "rtk_retry_sigma":
            # Daytime priors may still be WGS84. The night path already uses ENU.
            if log:
                log("空三：按逐张定位精度加权，采用平方损失，追加三维点和重投影复核")
            prior_summary["adaptive"] = _prepare_prior_positions(
                db, float(getattr(settings,"prior_position_std_m",1.0)), log=log,
                sigma_mode="auto" if night_pair else "day_fixed",
                capture_by_name=cap_by_name if night_pair else
                {m["file"]: m for m in fixed_rtk})
        required_priors = max(10, .8*len(images)) if night_pair else len(images)
        if tag.startswith("rtk_retry_sigma") and prior_summary["adaptive"]["changed"] < required_priors:
            if log:
                log("空三：可更新的位置先验不足，跳过本次尝试")
            return None
        root = workspace / f"_sfm_try_{tag}"
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        if log:
            suffix = f"，随机种子={seed}" if night_pair or seed else ""
            if pair:
                suffix += f"，备用航向 {pair['image1']} / {pair['image2']}"
            log(f"建图尝试 {tag}：焦距={'refine' if refine_focal else 'fixed'}，"
                f"初始像对={'forced' if force_pair and init_ids else 'auto'}{suffix}")
        kwargs = dict(seed=seed, pair=pair, adaptive=tag.startswith("rtk_retry_sigma"))
        out = pycolmap.incremental_mapping(db, frame_dir, root,
                                           build_opts(refine_focal, force_pair, **kwargs))
        if not out:
            if log:
                log(f"建图尝试 {tag} 无模型，放宽初始化门限再试")
            out = pycolmap.incremental_mapping(db, frame_dir, root,
                                               build_opts(refine_focal, force_pair, relax=True, **kwargs))
        if not out:
            shutil.rmtree(root, ignore_errors=True)
            return None
        r = max(out.values(), key=lambda z: (z.num_reg_images(), z.num_points3D()))
        if log:
            log(f"建图尝试 {tag}：注册 {r.num_reg_images()}/{len(images)}，"
                f"{r.num_points3D():,} 点")
        # 只保留内存中的 reconstruction；尝试目录不进入最终成果
        shutil.rmtree(root, ignore_errors=True)
        return r

    need = 0.5 * len(images) if image_mode else 0.0
    use_forced = bool(init_ids) and (night_pair or not explicit_prior)
    recon = None
    if fix_focal:
        recon = attempt("fixed_pair" if use_forced else "fixed_auto",
                        refine_focal=False, force_pair=use_forced)
    if recon is None or recon.num_reg_images() < need:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        if night_pair and fix_focal:
            alt = attempt("fixed_pair_alt", refine_focal=False, force_pair=True, seed=1)
        else:
            alt = attempt("auto_fixed" if fix_focal else "auto_refine",
                          refine_focal=not fix_focal, force_pair=False)
        if alt is not None and (recon is None or alt.num_reg_images() > recon.num_reg_images()):
            recon = alt
    if recon is None or recon.num_reg_images() < need:
        if fix_focal:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("用户取消")
            if night_pair:
                alt = attempt("fixed_auto", refine_focal=False, force_pair=False)
            else:
                alt = attempt("refine_pair" if use_forced else "refine_auto",
                              refine_focal=True, force_pair=use_forced)
            if alt is not None and (recon is None or alt.num_reg_images() > recon.num_reg_images()):
                recon = alt
    registered = int(recon.num_reg_images()) if recon is not None else 0
    if recon is None:
        raise RuntimeError(
            "COLMAP 未能建立三维模型。请检查影像重叠、纹理与曝光，或减少图片数量后重试。"
        )

    registered = int(recon.num_reg_images())
    if registered < min_reg:
        raise RuntimeError(f"仅 {registered} 张成功注册，无法稳定重建。")
    if image_mode and registered < 0.5 * len(images):
        if night_pair:
            raise RuntimeError(f"夜景空三仅注册 {registered}/{len(images)} 张，未达到 50% 门限。")
        raise RuntimeError(
            f"空三只注册了 {registered}/{len(images)} 张影像，未达到 50% 门限。"
            "已尝试固定焦距、自动初始像对和放开焦距；请减少“最多影像”数量后重试。"
        )

    # 图像模式：对齐 RTK ENU，得到米制、可定向、可地理配准的模型
    geo = {}
    if image_mode and capture_metadata:
        if progress:
            progress(0.86, "RTK 地理配准")
        selected = set(names)
        fixed_rtk = [m for m in capture_metadata if str(m.get("rtk_flag")) == "50"
                     and m.get("file") in selected]
        guarded = len(fixed_rtk) >= max(10, .8*len(images))
        if guarded:
            try:
                recon, check, approved = _validated_mapping(
                    recon, fixed_rtk, attempt, workspace, forced=use_forced, night=night_pair,
                    fix_focal=fix_focal, log=log, cancel=cancel, other_pair=other_pair,
                    adaptive=not explicit_prior and (night_pair or (
                        not settings.night_mode and len(fixed_rtk) == len(images)
                        and {m["file"] for m in fixed_rtk} == selected)))
            except Exception:
                if cuda_meta is not None:
                    cuda_colmap.cleanup(cuda_meta)
                raise
            registered = int(recon.num_reg_images())
            prior_summary["check"] = check
        elif log:
            log(f"空三 RTK 复核跳过：固定解 {len(fixed_rtk)}/{len(images)}，需至少 10 张且覆盖 80%")
        try:
            if guarded:
                errors = dji.apply_reviewed_alignment(recon, fixed_rtk, approved)
                final = _rtk_review(errors, len(fixed_rtk), registered, fixed=fixed_rtk)
                review_path = workspace / "rtk_review.json"
                report = json.loads(review_path.read_text(encoding="utf8"))
                report["final"] = final
                if final["reasons"]:
                    report["accepted"] = None
                review_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),
                                       encoding="utf8")
                if final["reasons"]:
                    raise ValueError("、".join(final["reasons"]))
                geo = {k:v for k,v in approved.items() if k!="errors_m"}
                geo["rtk_fixed_only"] = True
                if night_pair and log:
                    log(f"夜景空三 RTK 复核通过，RMSE={final['camera_rmse']:.3f}m，"
                        f"内点 {final['inliers']}/{final['registered']}")
            else:
                geo = dji.align_reconstruction_to_gps(recon, capture_metadata)
            if log and geo.get("georeferenced"):
                log(f"RTK 对齐：scale={geo['scale']:.5f}，"
                    f"相机中心 RMSE={geo['camera_rmse']:.3f}m（{geo['registered']} 张）")
        except Exception as exc:
            if guarded:
                if cuda_meta is not None:
                    cuda_colmap.cleanup(cuda_meta)
                raise RuntimeError(f"空三 RTK 最终对齐失败，稠密重建已停止：{exc}") from exc
            if log:
                log(f"RTK 对齐失败，保留 COLMAP 相对坐标：{exc}")
            geo = {"georeferenced": False, "reason": str(exc)}

    # 只保留选中的重建目录，便于查看
    best_dir = sparse_dir / "0"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)
    recon.write(str(best_dir))
    sparse_ply = workspace / "sparse.ply"
    recon.export_PLY(str(sparse_ply))

    backend = "PyCOLMAP CPU (SIFT/match/BA)"
    if cuda_meta is not None:
        backend = str(cuda_meta.get("backend", "COLMAP CUDA frontend + PyCOLMAP mapper"))
        try:
            target_db = workspace / "database.db"
            shutil.copy2(db, target_db)
            db = target_db
            src_log = cuda_meta.get("log")
            if src_log and Path(src_log).exists():
                shutil.copy2(src_log, workspace / "cuda_colmap.log")
        finally:
            cuda_colmap.cleanup(cuda_meta)
            cuda_meta = None
            # 临时 job（含临时影像副本）已经删了：把 image_dir 指回原始影像目录，
            # 否则后面检门/检窗/贴图拿着一个不存在的路径整段跳过
            frame_dir = orig_frame_dir
        if log:
            log("CUDA 前端完成；稀疏建图/BA 使用 PyCOLMAP CPU")

    cams = sorted([_camera_dict(im, recon) for im in recon.images.values() if im.has_pose],
                  key=lambda d: d["name"])
    registered_names = [str(c["name"]) for c in cams]
    reg_set = set(registered_names)
    unregistered_names = [n for n in names if n not in reg_set]
    if geo.get("georeferenced"):
        up = np.array([0.0, 0.0, 1.0])
    else:
        ups = np.asarray([c["up"] for c in cams], dtype=float)
        up = ups.mean(axis=0)
        n = float(np.linalg.norm(up))
        up = up / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])

    mean_reproj = 0.0
    if recon.num_points3D() > 0:
        mean_reproj = float(np.mean([p.error for p in recon.points3D.values()]))
    elapsed = time.time() - t_start
    ratio = float(registered) / float(max(1, len(images)))
    if progress:
        progress(1.0, "稀疏重建完成")
    if log:
        log(f"稀疏模型：注册 {registered}/{len(images)} 张，"
            f"{recon.num_points3D():,} 个三维点，重投影误差 {mean_reproj:.3f}px，"
            f"耗时 {elapsed:.1f}s")
        if geo.get("georeferenced") and geo.get("camera_rmse") is not None:
            log(f"RTK 相机中心 RMSE={float(geo['camera_rmse']):.3f}m")
    if ratio < 0.85 and unregistered_names and log:
        show = unregistered_names[:12]
        more = len(unregistered_names) - len(show)
        tail = f" …另有 {more} 张" if more > 0 else ""
        log("未注册影像：" + ", ".join(show) + tail)
        log("提示：立面糊/缺块时优先补倾斜带，勿猛加正射张数。")
    elif registered < len(images) * 0.6 and log:
        log(f"提示：仅 {registered}/{len(images)} 张成功注册，稠密模型可能出现空洞。")

    focal_px = 0.0
    try:
        first_cam = next(iter(recon.cameras.values()))
        focal_px = float(first_cam.params[0])
    except Exception:
        focal_px = 0.0

    summary = {
        "input_kind": settings.input_kind,
        "registered": registered,
        "total_images": len(images),
        "points3D": int(recon.num_points3D()),
        "mean_reproj_error": mean_reproj,
        "elapsed_sec": elapsed,
        "up_vector": up.tolist(),
        "initial_pair": init_pair,
        "pairs": int(n_pairs or 0),
        "focal_px": focal_px,
        "backend": backend,
        "geo": geo,
        "cameras": cams,
        "night_mode": bool(getattr(settings, "night_mode", False)),
        "force_prior_position": bool(getattr(settings, "force_prior_position", False)),
        "prior": prior_summary,
        "registration_ratio": round(ratio, 4),
        "registered_names": registered_names,
        "unregistered_names": unregistered_names,
    }
    (workspace / "sfm_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return SfMResult(
        reconstruction=recon, database=db, sparse_dir=best_dir,
        sparse_ply=sparse_ply, registered=registered, total=len(images),
        points=int(recon.num_points3D()), mean_reproj=mean_reproj,
        cameras=cams, up_vector=up.tolist(), elapsed=elapsed, geo=geo,
        backend=backend, image_dir=frame_dir, pairs=int(n_pairs or 0),
        focal_px=focal_px,
        registered_names=registered_names,
        unregistered_names=unregistered_names,
    )

