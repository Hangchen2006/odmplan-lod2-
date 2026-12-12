# -*- coding: utf-8 -*-
"""重建参数与数据结构（影像模式）。

参数命名参考 OpenDroneMap 的 ``--feature-quality`` / ``--pc-quality`` /
``--mesh-size`` / ``--orthophoto-resolution`` 等选项，便于把本工程的预设
直接对应到 ODM 的配置；实际执行仍使用本机 pycolmap + Open3D + CUDA MVS。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ODM 的质量档位：ultra / high / medium / low / lowest
FEATURE_QUALITY_LEVELS = ("ultra", "high", "medium", "low", "lowest")
PC_QUALITY_LEVELS = ("ultra", "high", "medium", "low", "lowest")


# 稠密基线：与已跑通的 densev3（医务室整区_densev3_20261126_195535）对齐。
# DensifyPointCloud 收到的三项就是这三个值，任何质量档都不会低于它。
DENSE_BASELINE_MAX_RESOLUTION = 2560
DENSE_BASELINE_VIEWS_FUSE = 3
DENSE_BASELINE_RESOLUTION_LEVEL = 0


def resolve_image_dir(sfm=None, settings=None) -> Path | None:
    """影像目录：先用 sfm.image_dir，目录不存在再回退 settings.image_dir。

    CUDA 空三把影像复制进临时 job 并让 sfm.image_dir 指着它，job 清理后这个
    路径就没了（检门/检窗/贴图都会因此整段跳过）。这里只做一件事：
    指向不存在的目录时退回用户选的原目录；两边都不在才返回 None。
    """
    for cand in (getattr(sfm, "image_dir", None),
                 getattr(settings, "image_dir", None)):
        if not cand:
            continue
        try:
            p = Path(cand)
            if p.is_dir():
                return p
        except OSError:
            continue
    return None



@dataclass
class Settings:
    """一次重建任务的全部参数。"""

    image_dir: Path
    output_root: Path
    input_kind: str = "images"         # 兼容旧引擎分支：本工程只处理影像
    # 影像选择
    max_images: int = 80
    quality: str = "standard"          # fast | standard | high | sandbox
    feature_quality: str = "high"      # ODM --feature-quality
    pc_quality: str = "medium"         # ODM --pc-quality
    # SfM（COLMAP）
    sfm_max_features: int = 8000
    sfm_max_image_size: int = 1400
    # True 时首轮就让 BA 细化焦距（默认沿用 EXIF 焦距固定，兼容旧结果）
    sfm_start_refine_focal: bool = False
    # True 才沿内部全高墙线切分粘连体量（默认关：会在多体量粘连场景里切错）
    lod_split_inner_wall: bool = False
    # 人工标定的切分线：[(轴 0=x/2=z, 坐标), ...]，在足迹规则化前切开粘连体量
    lod_manual_cuts: list = field(default_factory=list)
    # True 时把贴主楼棚屋“离主体最远的非共墙长边”强制记为车道敞口
    lod_shed_driveway_open: bool = False
    # 人工给定的主楼足迹（[[x,z],...]），用于照片上明确的台阶凸起
    lod_manual_footprint: list = field(default_factory=list)
    # {墙边中点key: [(u_c, y_c, w, h), ...]}，由立面窗洞检测生成，替代等距窗格
    lod_window_boxes: dict = field(default_factory=dict)
    lod_detect_windows: bool = False
    # 立面窗来源：'demo' 示意窗格（默认）| 'photo' 照片检窗（win_det_heatmaps）
    lod_window_source: str = "demo"
    # 门：photo=照片检门（默认，高置信正门）；demo=示意门（用户可显式切回）
    lod_door_source: str = "photo"
    lod_door_boxes: dict = field(default_factory=dict)
    # 留给示意门的候选：{edge_key: [(u, y, w, h), ...]}
    lod_door_candidates: dict = field(default_factory=dict)
    # 用户标注“这面墙不摆门”的边（按整流文件 stem 或 edge_key）
    lod_door_skip_edges: list = field(default_factory=list)
    # 人工标定的门位（用户确认过的开口）：{wall_stem: [(u, y, w, h), ...]}
    lod_door_extra: dict = field(default_factory=dict)
    lod_detect_doors: bool = True
    lod_door_debug_dir: str = ""
    # 照片检窗参数：立面整流分辨率、最短可检墙、score 阈值、推理 batch
    lod_window_px_per_m: float = 40.0
    lod_window_tile_m: float = 9.6
    # 每面墙额外跑几张单视透视矫正（0=只用多视融合图）
    lod_window_single_views: int = 2
    lod_window_min_edge_m: float = 2.4
    lod_window_score: float = 0.5
    lod_window_batch: int = 2
    # 某面墙没检出窗时退回等距示意窗（照片检窗模式下默认开）
    lod_window_grid_fallback: bool = True
    # 调试：把整流后的立面切块留在该目录，便于目视核对（默认不落盘）
    lod_window_debug_dir: str = ""
    match_neighbors: int = 15
    # 夜间增强 / 空间先验
    night_mode: bool = False
    night_deblur: bool = True
    night_mask: bool = True
    night_enhance_max_side: int = 1600   # 增强工作长边（加速）
    night_cache: bool = True             # 按 mtime+参数哈希复用 night_inputs
    night_prior_sigma_mode: str = "auto"  # auto | fixed
    force_prior_position: bool = False
    prior_position_std_m: float = 1.0
    mask_dir: str = ""
    sift_peak_threshold: float = 0.0045
    spatial_max_distance: float = 120.0
    texture_overexpose_skip: float = 0.35  # 过曝占比超此值的视图纹理降权/跳过
    # 网格正射细化（近似真正射）
    ortho_facade_max_tilt_deg: float = 60.0  # 倾角大于此视为立面，正射不采色
    ortho_fill_max_gap_m: float = 1.35       # 补洞最大半径（米）
    ortho_fill_z_jump_m: float = 1.5         # 补洞深度门控，超过则不跨填
    ortho_nadir_max_deg: float = 30.0        # 光轴偏离正下视不超过此角度才参与选色
    ortho_nadir_recolor_tilt_deg: float = 45.0  # 表面倾角大于此则改从正下视影像取色
    use_cuda_sfm: bool = True
    colmap_exe: str = ""
    # MVS（平面扫描）
    dense_max_side: int = 640
    dense_depth_planes: int = 72
    dense_refine_planes: int = 24
    dense_neighbors: int = 4
    dense_max_views: int = 42
    dense_cost_threshold: float = 0.055
    use_gpu: bool = True
    gpu_batch_depths: int = 24
    aerial: bool = True
    # COLMAP MVS + 纹理（真实感路径）
    mvs_backend: str = "openmvs"       # openmvs | colmap | sweep
    mvs_max_image_size: int = 1200     # 稠密工作分辨率
    openmvs_dir: str = ""              # 留空自动找 tools/openmvs-*
    openmvs_cuda_device: int = 0
    openmvs_resolution_level: int = 1
    openmvs_views_fuse: int = 2
    openmvs_mesh: bool = True          # 用 ReconstructMesh 代替 COLMAP Poisson
    openmvs_mesh_smoothing: int = 20   # COLMAP mesh_texturer 视图平滑次数
    openmvs_texture_max_size: int = 8192
    openmvs_refine_mesh: bool = True   # ReconstructMesh 后 RefineMesh 补洞/细化
    openmvs_refine_close_holes: int = 30
    openmvs_refine_scales: int = 1     # 光度迭代尺度层数（越大越慢）
    openmvs_refine_resolution_level: int = 1
    openmvs_close_holes: int = 30      # ReconstructMesh --close-holes
    mvs_iterations: int = 5
    mvs_window_radius: int = 5
    mvs_num_samples: int = 15
    mvs_geom_consistency: bool = True
    mvs_src_images: int = 20
    texture_image_size: int = 3000     # 纹理采样用的去畸变影像长边
    texture_mesh: bool = True
    texture_scale_factor: float = 1.0
    texture_max_size: int = 4096
    reuse_mvs: bool = False            # 默认不启用缓存，保持与之前完全一致的行为
    # 网格
    run_dense: bool = True
    run_mesh: bool = True
    mesh_style: str = "lod2"          # organic | lod2（规则化建筑）
    # LOD2 默认按建筑和材质多视角取色，证据不足时用标准色，不生成照片图集。
    # photo = 走按面正射图集（lod2_ortho_tex），失败再回退 COLMAP。
    lod_color_mode: str = "standard"  # standard | photo
    lod_min_building_area_m2: float = 15.0
    lod_ground_offset_m: float = 0.05
    lod_min_height_m: float = 1.5
    lod_simplify_tol_m: float = 0.4
    # 屋面数据洞判定：孔内地面点密度低于该值(点/m²)时补成连续屋面；
    # 高于该值才按真实院落/天井保留为内孔。
    lod_roof_hole_min_ground_density: float = 150.0
    # LOD2.5 立面细节（仅 standard 色路径）：楼层线、窗、墙裙；默认开启。
    # 挑檐/女儿墙厚度由主网格生成，细节层不再叠一层冲突几何。
    lod_detail: bool = True
    lod_floor_height_m: float = 3.2
    lod_bay_width_m: float = 2.6
    lod_window_width_m: float = 1.1
    lod_window_height_m: float = 1.5
    lod_sill_height_m: float = 0.95
    lod_parapet_height_m: float = 0.65
    lod_eaves_overhang_m: float = 0.28
    lod_parapet_thickness_m: float = 0.25
    mesh_depth: int = 9              # ODM --mesh-octree-depth
    max_mesh_faces: int = 500_000    # ODM --mesh-size
    # ODM 成果
    export_b3dm: bool = True         # ODM --3d-tiles
    tiles_mode: str = "auto"         # auto | single | grid
    tiles_size_m: float = 40.0       # 分块边长（米，ENU XY）
    tiles_max_tris: int = 250_000    # 单块面数上限（粗略切块参考）
    ortho_true_prefer_nadir: bool = True  # 屋顶也优先正下视采色
    ortho_true_roof_tilt_deg: float = 25.0  # 小于此倾角视为屋顶，仍可强制下视
    ortho_resolution_cm: float = 5.0    # ODM --orthophoto-resolution (cm/px)
    dem_resolution_cm: float = 10.0     # ODM --dem-resolution (cm/px)
    report_pdf: bool = True
    # 运行环境
    max_concurrency: int = 8
    project_name: str = ""
    geo_origin: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def for_images(cls, image_dir: Path, output_root: Path,
                   max_images: int = 80, quality: str = "standard",
                   run_dense: bool = True, run_mesh: bool = True) -> "Settings":
        s = cls(image_dir=Path(image_dir), output_root=Path(output_root),
                max_images=int(max_images), quality=quality,
                run_dense=run_dense, run_mesh=run_mesh)
        s.apply_quality(quality)
        # 界面「最多影像」优先于预设默认值
        s.max_images = int(max_images)
        s.max_concurrency = max(2, min(16, s.max_images // 6 + 4))
        return s

    def apply_quality(self, quality: str) -> None:
        """按预设写入质量参数。"""
        quality = (quality or "standard").lower()
        self.quality = quality
        # 各档共享默认：切换预设时必须清掉上一档抬高的纹理/平滑，避免残留
        # 稠密三项按 densev3 基线（--max-resolution 2560 / --number-views-fuse 3 /
        # --resolution-level 0）；快速档下面单独降，其余档沿用
        self.mvs_max_image_size = DENSE_BASELINE_MAX_RESOLUTION
        self.openmvs_resolution_level = DENSE_BASELINE_RESOLUTION_LEVEL
        self.openmvs_views_fuse = DENSE_BASELINE_VIEWS_FUSE
        self.openmvs_mesh = True
        self.openmvs_mesh_smoothing = 20
        self.openmvs_texture_max_size = 8192
        self.openmvs_refine_mesh = True
        self.openmvs_refine_close_holes = 30
        self.openmvs_refine_scales = 1
        self.openmvs_refine_resolution_level = 1
        self.openmvs_close_holes = 30
        self.texture_scale_factor = 1.0
        self.texture_max_size = 4096
        self.ortho_facade_max_tilt_deg = 60.0
        self.ortho_true_prefer_nadir = True
        self.ortho_true_roof_tilt_deg = 25.0
        self.tiles_mode = "auto"
        self.force_prior_position = False
        self.mvs_backend = "openmvs"
        if quality in ("fast", "draft"):
            self.quality = "fast"
            self.max_images = 48
            self.feature_quality = "medium"
            self.pc_quality = "low"
            self.sfm_max_features = 6000
            self.sfm_max_image_size = 1200
            self.match_neighbors = 10
            self.dense_max_side = 560
            self.dense_depth_planes = 48
            self.dense_refine_planes = 16
            self.dense_max_views = 28
            self.dense_neighbors = 3
            self.mesh_depth = 9
            self.max_mesh_faces = 300_000
            self.ortho_resolution_cm = 10.0
            self.dem_resolution_cm = 20.0
            self.mvs_max_image_size = 800
            self.openmvs_views_fuse = 2
            self.texture_image_size = 2000
            # 快速：小图集、中等平滑，优先耗时
            self.texture_max_size = 2048
            self.openmvs_texture_max_size = 2048
            self.openmvs_mesh_smoothing = 12
        elif quality in ("sandbox", "sandbox_fine", "few_fine"):
            # 沙盒：1 正射带 + 2～4 倾斜带，每带 4～8 张 → 约 20～40 张；
            # 少图但走精细 OpenMVS；立面糊应加倾斜带，勿猛加正射张数。
            self.quality = "sandbox"
            # 默认 36：给「仅 1～2 条倾斜带」留出每带约 12 张的密度
            self.max_images = 36
            self.feature_quality = "ultra"
            self.pc_quality = "high"
            self.sfm_max_features = 14000
            self.sfm_max_image_size = 1800
            self.match_neighbors = 24
            self.dense_max_side = 800
            self.dense_depth_planes = 72
            self.dense_refine_planes = 24
            self.dense_max_views = 56
            self.dense_neighbors = 4
            self.mesh_depth = 12
            self.max_mesh_faces = 800_000
            self.ortho_resolution_cm = 3.0
            self.dem_resolution_cm = 5.0
            self.mvs_max_image_size = 1800
            # 纹理：更高采样 + 更大图集上限 + 略提 scale，已有表面更锐
            self.texture_image_size = 5000
            self.texture_max_size = 6144
            self.texture_scale_factor = 1.25
            self.openmvs_texture_max_size = 6144
            self.openmvs_resolution_level = 0
            self.openmvs_views_fuse = 2
            # 默认不开位置先验：GPS/视觉冲突时易拧空三、加重空洞
            self.force_prior_position = False
            # 立面：更少平滑 → 接缝更干净、减少跨视图渗色；正射更严剔立面色
            self.openmvs_mesh_smoothing = 6
            self.ortho_facade_max_tilt_deg = 55.0
        elif quality in ("high", "ultra", "fine"):
            # 精细：几何用足量图；纹理/稠密不低于沙盒锐度档
            self.quality = "high"
            self.max_images = 143
            self.feature_quality = "ultra"
            self.pc_quality = "high"
            self.sfm_max_features = 12000
            self.sfm_max_image_size = 1600
            self.match_neighbors = 20
            self.dense_max_side = 800
            self.dense_depth_planes = 72
            self.dense_refine_planes = 24
            self.dense_max_views = 56
            self.dense_neighbors = 4
            self.mesh_depth = 12
            self.max_mesh_faces = 800_000
            self.ortho_resolution_cm = 3.0
            self.dem_resolution_cm = 5.0
            # 稠密沿用基线 2560/3/0（不低于标准档）
            self.texture_image_size = 5000
            self.texture_max_size = 6144
            self.texture_scale_factor = 1.25
            self.openmvs_texture_max_size = 6144
            self.openmvs_mesh_smoothing = 6
            self.ortho_facade_max_tilt_deg = 55.0
        else:
            # 标准：OpenMVS 全分辨率 + 纹理接近沙盒，平滑略保守
            self.quality = "standard"
            self.max_images = 80
            self.feature_quality = "high"
            self.pc_quality = "medium"
            self.sfm_max_features = 8000
            self.sfm_max_image_size = 1400
            self.match_neighbors = 18
            self.dense_max_side = 640
            self.dense_depth_planes = 72
            self.dense_refine_planes = 24
            self.dense_max_views = 42
            self.dense_neighbors = 4
            self.mesh_depth = 11
            self.max_mesh_faces = 500_000
            self.ortho_resolution_cm = 5.0
            self.dem_resolution_cm = 10.0
            # 稠密沿用基线 2560/3/0（与 densev3 一致）
            self.texture_image_size = 4000
            self.texture_max_size = 5120
            self.texture_scale_factor = 1.15
            self.openmvs_texture_max_size = 5120
            self.openmvs_mesh_smoothing = 10
        # 影像多时适当加密匹配图；沙盒少图也保持较密邻域
        if self.max_images >= 100 and self.match_neighbors < 24:
            self.match_neighbors = 24
        self.max_concurrency = max(2, min(16, self.max_images // 6 + 4))

    def apply_night_profile(self) -> None:
        """在质量预设之上叠加夜间专用参数（仅 night_mode 时调用）。

        目标：稳住空三（更密邻域、更低 SIFT 峰阈、先验），略降稠密分辨率控噪，
        并设定增强工作分辨率与缓存开关。不覆盖用户已在界面改过的 mesh/ortho 数值。
        """
        self.night_mode = True
        self.night_deblur = True
        self.night_mask = True
        self.night_cache = True
        self.night_prior_sigma_mode = "auto"
        # AB：enhance+mask 注册不足时更密邻域 + 更低峰阈有助于补回像对
        self.sift_peak_threshold = 0.0025
        self.match_neighbors = max(int(self.match_neighbors), 24)
        self.spatial_max_distance = max(float(self.spatial_max_distance), 180.0)
        self.prior_position_std_m = max(float(self.prior_position_std_m), 1.5)
        # 稠密：略降分辨率控噪；融合视图略增
        self.mvs_max_image_size = max(640, int(self.mvs_max_image_size * 0.85))
        self.openmvs_views_fuse = max(int(self.openmvs_views_fuse) + 1, 3)
        # 纹理：略降采样边长；平滑略增，减轻灯晕跳变
        self.texture_image_size = max(1200, int(self.texture_image_size * 0.85))
        self.openmvs_mesh_smoothing = max(int(self.openmvs_mesh_smoothing), 24)
        self.texture_overexpose_skip = 0.35
        if self.quality in ("high", "ultra", "fine", "sandbox"):
            self.night_enhance_max_side = 2000
        elif self.quality in ("fast", "draft"):
            self.night_enhance_max_side = 1400
        else:
            self.night_enhance_max_side = 1600
        if self.max_images >= 100 and self.match_neighbors < 24:
            self.match_neighbors = 24


@dataclass
class CaptureInfo:
    """输入影像集合的摘要（对应 ODM 的 dataset 阶段）。"""

    directory: str
    kind: str = "images"
    total_files: int = 0
    visible_count: int = 0
    thermal_count: int = 0
    selected_count: int = 0
    width: int = 0
    height: int = 0
    rtk_count: int = 0
    size_mb: float = 0.0
    summary: str = ""
    camera_model: str = ""

    @property
    def frame_count(self) -> int:
        return self.selected_count


@dataclass
class FrameSet:
    directory: Path
    files: list[Path] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    sharpness: list[float] = field(default_factory=list)
    width: int = 0
    height: int = 0
    warning: str = ""


@dataclass
class SfMResult:
    reconstruction: object
    database: Path
    sparse_dir: Path
    sparse_ply: Path
    registered: int
    total: int
    points: int
    mean_reproj: float
    cameras: list[dict]
    up_vector: list[float]
    elapsed: float
    geo: dict = field(default_factory=dict)
    backend: str = "pycolmap-cpu"
    image_dir: Path | None = None
    pairs: int = 0
    focal_px: float = 0.0
    registered_names: list[str] = field(default_factory=list)
    unregistered_names: list[str] = field(default_factory=list)


@dataclass
class DenseResult:
    points: object
    colors: object
    point_count_raw: int
    point_count: int
    voxel_size: float
    cameras: list[dict]
    sparse_points: object = None
    sparse_colors: object = None
    tsdf_mesh_path: Path | None = None
    elapsed: float = 0.0
    gpu_used: bool = False
    gpu_name: str = ""
    up_vector: list[float] = field(default_factory=list)


@dataclass
class MeshResult:
    vertices: object
    triangles: object
    colors: object
    normals: object
    ply_path: Path | None = None
    obj_path: Path | None = None
    face_count: int = 0
    elapsed: float = 0.0
    uvs: object = None
    texture_path: Path | None = None
    textured_obj: Path | None = None
    textured_mtl: Path | None = None
    uv_flip: bool = False         # False: PLY/图集左上原点，与 QImage 上传一致；texturer 可按采样改写
    material_backend: str = ""


@dataclass
class RasterResult:
    """正射影像 / DSM 输出。"""

    image_path: Path | None
    preview_path: Path | None
    width: int = 0
    height: int = 0
    resolution_m: float = 0.0
    bounds: dict = field(default_factory=dict)
    valid_ratio: float = 0.0
    elapsed: float = 0.0


@dataclass
class PipelineResult:
    run_dir: Path
    capture: CaptureInfo
    frames: FrameSet
    sfm: SfMResult
    dense: DenseResult | None
    mesh: MeshResult | None
    orthophoto: RasterResult | None
    dsm: RasterResult | None
    report: dict
