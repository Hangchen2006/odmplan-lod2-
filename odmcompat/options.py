# -*- coding: utf-8 -*-
"""重建选项映射与 options.json 读写。

字段命名沿用 ODM 工程习惯，便于对照与归档；本程序实际引擎是
COLMAP / OpenMVS，options.json 不能拿到真 ODM 中复现同一结果。
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from recon.config import Settings

#: 界面预设 -> 默认最多影像数
PRESET_MAX_IMAGES = {
    "fast": 48,
    "standard": 80,
    "high": 143,
    "sandbox": 36,
}

#: 界面可调参数说明（不含不驱动算法的假 ODM 同名项）
OPTION_HELP = [
    ("mesh_size", 500000, "mesh-size",
     "网格目标三角面数（OpenMVS decimate / Poisson 简化上限）"),
    ("orthophoto_resolution", 5.0, "正射分辨率",
     "正射目标分辨率（cm/px）；实际按点距自动限制"),
    ("dem_resolution", 10.0, "DSM 分辨率",
     "DSM 目标分辨率（cm/px）；实际按点距自动限制"),
    ("max_concurrency", 8, "并行线程",
     "并行线程数（传给 COLMAP / 本地处理）"),
    ("auto_boundary", True, "航迹边界",
     "用相机航迹约束正射/DSM 的有效范围（本工程始终开启）"),
    ("three_d_tiles", True, "3D Tiles",
     "输出 tileset.json + B3DM（auto 时可按场景 XY 分块）"),
]


def settings_to_options(settings: Settings) -> dict:
    """生成 options.json 字典（含归档用的 ODM 同名字段）。"""
    return {
        # ---- 归档字段（由质量预设写入，界面不再单独调节）----
        "project_path": str(Path(settings.output_root)),
        "name": settings.project_name or Path(settings.image_dir).name,
        "images_path": str(Path(settings.image_dir)),
        "feature_quality": settings.feature_quality,
        "pc_quality": settings.pc_quality,
        "mesh_size": int(settings.max_mesh_faces),
        "mesh_octree_depth": int(settings.mesh_depth),
        "orthophoto_resolution": float(settings.ortho_resolution_cm),
        "dem_resolution": float(settings.dem_resolution_cm),
        "max_concurrency": int(settings.max_concurrency),
        "auto_boundary": True,
        "3d_tiles": bool(settings.export_b3dm),
        "dsm": True,
        "dtm": False,
        "skip_3dmodel": not bool(settings.run_mesh),
        "skip_report": False,
        # ---- odmplan 扩展 ----
        "x_odmplan": {
            "preset": settings.quality,
            "max_images": int(settings.max_images),
            "match_neighbors": int(settings.match_neighbors),
            "spatial_max_distance": float(settings.spatial_max_distance),
            "sfm_max_features": int(settings.sfm_max_features),
            "sfm_max_image_size": int(settings.sfm_max_image_size),
            "dense_max_side": int(settings.dense_max_side),
            "dense_depth_planes": int(settings.dense_depth_planes),
            "dense_refine_planes": int(settings.dense_refine_planes),
            "dense_max_views": int(settings.dense_max_views),
            "use_gpu": bool(settings.use_gpu),
            "use_cuda_sfm": bool(settings.use_cuda_sfm),
            "night_mode": bool(settings.night_mode),
            "night_deblur": bool(settings.night_deblur),
            "night_mask": bool(settings.night_mask),
            "night_enhance_max_side": int(settings.night_enhance_max_side),
            "night_cache": bool(settings.night_cache),
            "night_prior_sigma_mode": str(settings.night_prior_sigma_mode),
            "force_prior_position": bool(settings.force_prior_position),
            "prior_position_std_m": float(settings.prior_position_std_m),
            "sift_peak_threshold": float(settings.sift_peak_threshold),
            "texture_overexpose_skip": float(settings.texture_overexpose_skip),
            "ortho_facade_max_tilt_deg": float(settings.ortho_facade_max_tilt_deg),
            "ortho_fill_max_gap_m": float(settings.ortho_fill_max_gap_m),
            "ortho_fill_z_jump_m": float(settings.ortho_fill_z_jump_m),
            "ortho_nadir_max_deg": float(settings.ortho_nadir_max_deg),
            "ortho_nadir_recolor_tilt_deg": float(settings.ortho_nadir_recolor_tilt_deg),
            "mvs_backend": settings.mvs_backend,
            "openmvs_dir": settings.openmvs_dir,
            "openmvs_cuda_device": int(settings.openmvs_cuda_device),
            "openmvs_resolution_level": int(settings.openmvs_resolution_level),
            "openmvs_views_fuse": int(settings.openmvs_views_fuse),
            "openmvs_mesh": bool(settings.openmvs_mesh),
            "openmvs_mesh_smoothing": int(settings.openmvs_mesh_smoothing),
            "openmvs_texture_max_size": int(settings.openmvs_texture_max_size),
            "openmvs_refine_mesh": bool(settings.openmvs_refine_mesh),
            "openmvs_refine_close_holes": int(settings.openmvs_refine_close_holes),
            "openmvs_refine_scales": int(settings.openmvs_refine_scales),
            "openmvs_refine_resolution_level": int(
                settings.openmvs_refine_resolution_level),
            "openmvs_close_holes": int(settings.openmvs_close_holes),
            "mvs_max_image_size": int(settings.mvs_max_image_size),
            "mvs_iterations": int(settings.mvs_iterations),
            "mvs_window_radius": int(settings.mvs_window_radius),
            "mvs_num_samples": int(settings.mvs_num_samples),
            "mvs_geom_consistency": bool(settings.mvs_geom_consistency),
            "mvs_src_images": int(settings.mvs_src_images),
            "reuse_mvs": bool(settings.reuse_mvs),
            "texture_image_size": int(settings.texture_image_size),
            "texture_mesh": bool(settings.texture_mesh),
            "texture_scale_factor": float(settings.texture_scale_factor),
            "texture_max_size": int(settings.texture_max_size),
            "tiles_mode": str(settings.tiles_mode),
            "tiles_size_m": float(settings.tiles_size_m),
            "tiles_max_tris": int(settings.tiles_max_tris),
            "ortho_true_prefer_nadir": bool(settings.ortho_true_prefer_nadir),
            "ortho_true_roof_tilt_deg": float(settings.ortho_true_roof_tilt_deg),
            "colmap_exe": settings.colmap_exe,
            "mesh_style": str(getattr(settings, "mesh_style", "lod2") or "lod2"),
            "lod_min_building_area_m2": float(getattr(
                settings, "lod_min_building_area_m2", 15.0) or 15.0),
            "lod_ground_offset_m": float(getattr(
                settings, "lod_ground_offset_m", 0.05) or 0.0),
            "lod_min_height_m": float(getattr(
                settings, "lod_min_height_m", 1.5) or 1.5),
            "lod_simplify_tol_m": float(getattr(
                settings, "lod_simplify_tol_m", 0.4) or 0.4),
            "lod_color_mode": str(getattr(
                settings, "lod_color_mode", "standard") or "standard"),
            "lod_detail": bool(getattr(settings, "lod_detail", True)),
            "lod_window_source": str(getattr(
                settings, "lod_window_source", "demo") or "demo"),
            "lod_eaves_overhang_m": float(getattr(
                settings, "lod_eaves_overhang_m", 0.28) or 0.28),
            "lod_parapet_thickness_m": float(getattr(
                settings, "lod_parapet_thickness_m", 0.25) or 0.25),
            "lod_parapet_height_m": float(getattr(
                settings, "lod_parapet_height_m", 0.65) or 0.65),
            "lod_roof_hole_min_ground_density": float(getattr(
                settings, "lod_roof_hole_min_ground_density", 150.0) or 150.0),
        },
    }


def apply_options(settings: Settings, options: dict) -> Settings:
    """把 ``options.json`` 反向写回 Settings（用于复现一次本程序任务）。"""
    if not options:
        return settings
    settings.feature_quality = str(options.get("feature_quality", settings.feature_quality))
    settings.pc_quality = str(options.get("pc_quality", settings.pc_quality))
    settings.max_mesh_faces = int(options.get("mesh_size", settings.max_mesh_faces))
    settings.mesh_depth = int(options.get("mesh_octree_depth", settings.mesh_depth))
    settings.ortho_resolution_cm = float(
        options.get("orthophoto_resolution", settings.ortho_resolution_cm))
    settings.dem_resolution_cm = float(
        options.get("dem_resolution", settings.dem_resolution_cm))
    settings.max_concurrency = int(options.get("max_concurrency", settings.max_concurrency))
    settings.export_b3dm = bool(options.get("3d_tiles", settings.export_b3dm))
    settings.run_mesh = not bool(options.get("skip_3dmodel", not settings.run_mesh))
    ext = options.get("x_odmplan") or {}
    if ext:
        settings.quality = str(ext.get("preset", settings.quality))
        settings.max_images = int(ext.get("max_images", settings.max_images))
        settings.match_neighbors = int(ext.get("match_neighbors", settings.match_neighbors))
        settings.spatial_max_distance = float(
            ext.get("spatial_max_distance", settings.spatial_max_distance))
        settings.sfm_max_features = int(ext.get("sfm_max_features", settings.sfm_max_features))
        settings.sfm_max_image_size = int(
            ext.get("sfm_max_image_size", settings.sfm_max_image_size))
        settings.dense_max_side = int(ext.get("dense_max_side", settings.dense_max_side))
        settings.dense_depth_planes = int(
            ext.get("dense_depth_planes", settings.dense_depth_planes))
        settings.dense_refine_planes = int(
            ext.get("dense_refine_planes", settings.dense_refine_planes))
        settings.dense_max_views = int(ext.get("dense_max_views", settings.dense_max_views))
        settings.use_gpu = bool(ext.get("use_gpu", settings.use_gpu))
        settings.use_cuda_sfm = bool(ext.get("use_cuda_sfm", settings.use_cuda_sfm))
        settings.night_mode = bool(ext.get("night_mode", settings.night_mode))
        settings.night_deblur = bool(ext.get("night_deblur", settings.night_deblur))
        settings.night_mask = bool(ext.get("night_mask", settings.night_mask))
        settings.night_enhance_max_side = int(ext.get("night_enhance_max_side",
                                                      settings.night_enhance_max_side))
        settings.night_cache = bool(ext.get("night_cache", settings.night_cache))
        settings.night_prior_sigma_mode = str(ext.get("night_prior_sigma_mode",
                                                      settings.night_prior_sigma_mode))
        settings.force_prior_position = bool(ext.get("force_prior_position",
                                                     settings.force_prior_position))
        settings.prior_position_std_m = float(ext.get("prior_position_std_m",
                                                      settings.prior_position_std_m))
        settings.sift_peak_threshold = float(ext.get("sift_peak_threshold",
                                                      settings.sift_peak_threshold))
        settings.texture_overexpose_skip = float(ext.get(
            "texture_overexpose_skip", settings.texture_overexpose_skip))
        settings.ortho_facade_max_tilt_deg = float(ext.get(
            "ortho_facade_max_tilt_deg", settings.ortho_facade_max_tilt_deg))
        settings.ortho_fill_max_gap_m = float(ext.get(
            "ortho_fill_max_gap_m", settings.ortho_fill_max_gap_m))
        settings.ortho_fill_z_jump_m = float(ext.get(
            "ortho_fill_z_jump_m", settings.ortho_fill_z_jump_m))
        settings.ortho_nadir_max_deg = float(ext.get(
            "ortho_nadir_max_deg", settings.ortho_nadir_max_deg))
        settings.ortho_nadir_recolor_tilt_deg = float(ext.get(
            "ortho_nadir_recolor_tilt_deg", settings.ortho_nadir_recolor_tilt_deg))
        settings.mvs_backend = str(ext.get("mvs_backend", settings.mvs_backend))
        settings.openmvs_dir = str(ext.get("openmvs_dir", settings.openmvs_dir))
        if settings.mvs_backend not in ("openmvs", "colmap", "sweep"):
            settings.mvs_backend = "openmvs"
        settings.openmvs_cuda_device = int(ext.get("openmvs_cuda_device",
                                                    settings.openmvs_cuda_device))
        settings.openmvs_resolution_level = int(ext.get("openmvs_resolution_level",
                                                         settings.openmvs_resolution_level))
        settings.openmvs_views_fuse = int(ext.get("openmvs_views_fuse",
                                                   settings.openmvs_views_fuse))
        settings.openmvs_mesh = bool(ext.get("openmvs_mesh", settings.openmvs_mesh))
        settings.openmvs_mesh_smoothing = int(ext.get("openmvs_mesh_smoothing",
                                                      settings.openmvs_mesh_smoothing))
        settings.openmvs_texture_max_size = int(ext.get("openmvs_texture_max_size",
                                                         settings.openmvs_texture_max_size))
        settings.openmvs_refine_mesh = bool(ext.get("openmvs_refine_mesh",
                                                    settings.openmvs_refine_mesh))
        settings.openmvs_refine_close_holes = int(ext.get(
            "openmvs_refine_close_holes", settings.openmvs_refine_close_holes))
        settings.openmvs_refine_scales = int(ext.get(
            "openmvs_refine_scales", settings.openmvs_refine_scales))
        settings.openmvs_refine_resolution_level = int(ext.get(
            "openmvs_refine_resolution_level",
            settings.openmvs_refine_resolution_level))
        settings.openmvs_close_holes = int(ext.get(
            "openmvs_close_holes", settings.openmvs_close_holes))
        settings.mvs_max_image_size = int(ext.get("mvs_max_image_size",
                                                  settings.mvs_max_image_size))
        settings.mvs_iterations = int(ext.get("mvs_iterations", settings.mvs_iterations))
        settings.mvs_window_radius = int(ext.get("mvs_window_radius",
                                                 settings.mvs_window_radius))
        settings.mvs_num_samples = int(ext.get("mvs_num_samples", settings.mvs_num_samples))
        settings.mvs_geom_consistency = bool(ext.get("mvs_geom_consistency",
                                                     settings.mvs_geom_consistency))
        settings.mvs_src_images = int(ext.get("mvs_src_images", settings.mvs_src_images))
        settings.reuse_mvs = bool(ext.get("reuse_mvs", settings.reuse_mvs))
        settings.texture_image_size = int(ext.get("texture_image_size",
                                                  settings.texture_image_size))
        settings.texture_mesh = bool(ext.get("texture_mesh", settings.texture_mesh))
        settings.texture_scale_factor = float(ext.get("texture_scale_factor",
                                                     settings.texture_scale_factor))
        settings.texture_max_size = int(ext.get("texture_max_size",
                                                settings.texture_max_size))
        settings.tiles_mode = str(ext.get("tiles_mode", settings.tiles_mode))
        if settings.tiles_mode not in ("auto", "single", "grid"):
            settings.tiles_mode = "auto"
        settings.tiles_size_m = float(ext.get("tiles_size_m", settings.tiles_size_m))
        settings.tiles_max_tris = int(ext.get("tiles_max_tris", settings.tiles_max_tris))
        settings.ortho_true_prefer_nadir = bool(ext.get(
            "ortho_true_prefer_nadir", settings.ortho_true_prefer_nadir))
        settings.ortho_true_roof_tilt_deg = float(ext.get(
            "ortho_true_roof_tilt_deg", settings.ortho_true_roof_tilt_deg))
        settings.colmap_exe = str(ext.get("colmap_exe", settings.colmap_exe))
        settings.mesh_style = str(ext.get(
            "mesh_style", getattr(settings, "mesh_style", "lod2")) or "lod2")
        if settings.mesh_style not in ("organic", "lod2"):
            settings.mesh_style = "lod2"
        settings.lod_min_building_area_m2 = float(ext.get(
            "lod_min_building_area_m2",
            getattr(settings, "lod_min_building_area_m2", 15.0)))
        settings.lod_ground_offset_m = float(ext.get(
            "lod_ground_offset_m",
            getattr(settings, "lod_ground_offset_m", 0.05)))
        settings.lod_min_height_m = float(ext.get(
            "lod_min_height_m", getattr(settings, "lod_min_height_m", 1.5)))
        settings.lod_simplify_tol_m = float(ext.get(
            "lod_simplify_tol_m", getattr(settings, "lod_simplify_tol_m", 0.4)))
        settings.lod_color_mode = str(ext.get(
            "lod_color_mode", getattr(settings, "lod_color_mode", "standard"))
            or "standard")
        if settings.lod_color_mode not in ("standard", "photo", "ortho", "texture"):
            settings.lod_color_mode = "standard"
        settings.lod_detail = bool(ext.get(
            "lod_detail", getattr(settings, "lod_detail", True)))
        _wsrc = str(ext.get("lod_window_source",
                            getattr(settings, "lod_window_source", "demo")) or "demo")
        settings.lod_window_source = _wsrc if _wsrc in ("demo", "photo") else "demo"
        settings.lod_eaves_overhang_m = float(ext.get(
            "lod_eaves_overhang_m",
            getattr(settings, "lod_eaves_overhang_m", 0.28)))
        settings.lod_parapet_thickness_m = float(ext.get(
            "lod_parapet_thickness_m",
            getattr(settings, "lod_parapet_thickness_m", 0.25)))
        settings.lod_parapet_height_m = float(ext.get(
            "lod_parapet_height_m",
            getattr(settings, "lod_parapet_height_m", 0.65)))
        settings.lod_roof_hole_min_ground_density = float(ext.get(
            "lod_roof_hole_min_ground_density",
            getattr(settings, "lod_roof_hole_min_ground_density", 150.0)))
    return settings


def preset_table() -> list[dict]:
    """给界面用的预设摘要（与 config.Settings.apply_quality 保持一致）。"""
    rows = []
    for preset, label, desc in (
        ("fast", "快速预览", "48 张 / 800px MVS / 小图集，优先速度"),
        ("standard", "标准", "80 张 / 1400px MVS / 纹理 4k·scale1.15"),
        ("high", "精细", "143 张 / 1800px MVS / 纹理对齐沙盒锐度"),
        ("sandbox", "沙盒：少图精细",
         "36 张 / 精细 OpenMVS / 1 正射+倾斜带抽样"),
    ):
        s = Settings(image_dir=Path("."), output_root=Path("."),
                     max_images=PRESET_MAX_IMAGES[preset])
        s.apply_quality(preset)
        rows.append({
            "preset": preset, "label": label, "desc": desc,
            "max_images": s.max_images,
            "feature_quality": s.feature_quality,
            "pc_quality": s.pc_quality,
            "dense_max_side": s.dense_max_side,
            "mesh_depth": s.mesh_depth,
            "mesh_size": s.max_mesh_faces,
            "ortho_resolution_cm": s.ortho_resolution_cm,
            "dem_resolution_cm": s.dem_resolution_cm,
        })
    return rows


def summarize(settings: Settings) -> str:
    """一行参数摘要，可写进日志/报告。"""
    return (f"preset={settings.quality} · "
            f"images≤{settings.max_images} · "
            f"mesh-size={settings.max_mesh_faces:,} · "
            f"ortho={settings.ortho_resolution_cm:g}cm/px · "
            f"dem={settings.dem_resolution_cm:g}cm/px · "
            f"mvs={settings.mvs_backend}")


def as_dict(settings: Settings) -> dict:
    """不含 Path 的 Settings 字典，供 JSON 报告使用。"""
    raw = asdict(settings)
    for k, v in list(raw.items()):
        if isinstance(v, Path):
            raw[k] = str(v)
    return raw
