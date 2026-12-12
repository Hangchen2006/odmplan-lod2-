# -*- coding: utf-8 -*-
"""一键影像建模流水线（ODM 风格 7 阶段）。

数据集 -> 影像筛选 -> 空三 SfM -> 稠密点云 -> 网格 -> 正射/DSM -> 成果导出

复用 ``test/recon`` 中已验证的 SfM / MVS / 网格 / 3D Tiles / 查看器实现；
新增 ODM 风格的数据集整理、options.json、正射影像、DSM 和报告。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from odmcompat import options as odm_options
from odmcompat import project as odm_project
from odmcompat import report as odm_report
from odmcompat.photo import utc_seconds

from . import (b3dm, colmap_mvs, coverage_tips, dji, lod_buildings, meshing, mvs, night,
               openmvs_mvs, orthophoto, sfm)
from .config import (CaptureInfo, DenseResult, FrameSet, MeshResult,
                     PipelineResult, RasterResult, Settings, SfMResult)
from .cuda_colmap import find_colmap
from .large_roof import detect_industrial_buildings

STAGES = [
    (0, "准备工程", "扫描 ODM 数据集与影像元数据"),
    (1, "筛选影像", "波段过滤 + 航段抽样 + 联系表"),
    (2, "空三 SfM", "CUDA COLMAP GPU SIFT/匹配 + 增量建图"),
    (3, "稠密点云", "GPU / CPU 平面扫描 MVS"),
    (4, "表面网格", "Poisson 重建 + 密度裁剪 + QEM"),
    (5, "正射与高程", "正射影像 + DSM GeoTIFF"),
    (6, "导出成果", "3D Tiles + 报告 + 查看器数据"),
]
WEIGHTS = [0.03, 0.05, 0.18, 0.44, 0.19, 0.06, 0.05]


def _app_version() -> str:
    try:
        return (Path(__file__).resolve().parent.parent / "VERSION").read_text(
            encoding="utf-8").strip().splitlines()[0]
    except Exception:
        return "1.0.0"


def _jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _jsonable(v) for k, v in obj.__dict__.items()
                if k not in ("reconstruction", "points", "colors", "sparse_points",
                             "sparse_colors", "vertices", "triangles", "normals")}
    return obj


def _stem(name: str, limit: int = 40) -> str:
    text = "".join(c if (c.isalnum() or c in "-_") else "_" for c in name)
    return (text or "project")[:limit]


def _link_or_copy(src: Path, dst: Path) -> None:
    """在成果根目录放一个硬链接，失败则复制（便于同时保留 ODM 目录结构）。"""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        return
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except Exception:
        try:
            shutil.copy2(src, dst)
        except Exception:
            pass



def write_viewer_data(run_dir: Path, dense: DenseResult,
                      mesh: MeshResult | None = None) -> Path:
    """写入 GUI 历史成果所需的 viewer_data.npz（含 mesh_uvs / mesh_uv_flip）。

    完整 pipeline 与 LOD2 remesh 共用，避免只拷 OBJ/纹理却缺 UV 导致黑色线框。
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(dense.points, np.float32)
    cols = np.asarray(dense.colors, np.uint8)
    if len(pts) > 800_000:
        rng = np.random.default_rng(7)
        idx = rng.choice(len(pts), 800_000, replace=False)
        pts, cols = pts[idx], cols[idx]
    arrays: dict = {"points": pts, "point_colors": cols}
    if mesh is not None and len(getattr(mesh, "triangles", [])) > 0:
        arrays["mesh_vertices"] = np.asarray(mesh.vertices, np.float32)
        arrays["mesh_triangles"] = np.asarray(mesh.triangles, np.int32)
        arrays["mesh_colors"] = np.asarray(mesh.colors, np.uint8)
        try:
            from .meshing import ensure_vertex_normals
            arrays["mesh_normals"] = ensure_vertex_normals(
                mesh.vertices, mesh.triangles, getattr(mesh, "normals", None))
        except Exception:
            arrays["mesh_normals"] = np.asarray(mesh.normals, np.float32)
        uv = getattr(mesh, "uvs", None)
        if uv is not None and len(uv) == len(mesh.vertices):
            arrays["mesh_uvs"] = np.asarray(uv, np.float32)
            arrays["mesh_uv_flip"] = np.asarray(
                [1 if getattr(mesh, "uv_flip", False) else 0], np.int32)
    cams = list(getattr(dense, "cameras", None) or [])
    if cams:
        centers = np.asarray([c.get("center_aligned", c["center"]) for c in cams],
                             np.float32)
        forwards = np.asarray([c.get("forward_aligned", c.get("forward", [0, 0, 1.0]))
                               for c in cams], np.float32)
        ups = np.asarray([c.get("up_aligned", c.get("up", [0, -1.0, 0.0]))
                          for c in cams], np.float32)
    else:
        centers = np.zeros((0, 3), np.float32)
        forwards = np.zeros((0, 3), np.float32)
        ups = np.zeros((0, 3), np.float32)
    arrays["camera_centers"] = centers
    arrays["camera_forwards"] = forwards
    arrays["camera_ups"] = ups
    out = run_dir / "viewer_data.npz"
    np.savez_compressed(out, **arrays)
    return out


class ReconstructionPipeline:
    def __init__(self, settings: Settings, on_stage=None, on_progress=None,
                 on_log=None, cancel=None):
        self.settings = settings
        self.on_stage = on_stage or (lambda *a, **k: None)
        self.on_progress = on_progress or (lambda *a, **k: None)
        self.on_log = on_log or (lambda *a, **k: None)
        self.cancel = cancel
        self.run_dir: Path | None = None
        self._stage_index = -1

    # ------------------------------------------------------------------
    def _stage(self, index: int, title: str, subtitle: str = ""):
        self._stage_index = index
        self.on_stage(index, title, subtitle)

    def _sub_progress(self, frac: float, message: str = ""):
        frac = max(0.0, min(1.0, float(frac)))
        base = sum(WEIGHTS[:max(0, self._stage_index)])
        total = base + WEIGHTS[max(0, self._stage_index)] * frac
        self.on_progress(int(round(total * 100)), message)

    def _log(self, msg: str):
        if self.run_dir is not None:
            with (self.run_dir / "pipeline.log").open("a", encoding="utf-8") as f:
                f.write(msg + "\n")
        self.on_log(msg)

    def _check_cancel(self):
        if self.cancel is not None and self.cancel.is_set():
            raise RuntimeError("用户取消")

    # ------------------------------------------------------------------
    def run(self) -> PipelineResult:
        s = self.settings
        t_all = time.time()
        stage_sec: dict[str, float] = {}
        src_dir = Path(s.image_dir)
        if not src_dir.is_dir():
            raise RuntimeError(f"影像文件夹不存在：{src_dir}")
        s.output_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = s.project_name or src_dir.name
        self.run_dir = s.output_root / f"{_stem(name)}_{stamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tree = odm_project.ProjectTree(self.run_dir).ensure()

        # ---------------------------------------------------------- 0 准备
        t0 = time.time()
        self._stage(0, "准备工程", "扫描 ODM 数据集与影像元数据")
        self._sub_progress(0.05, "扫描影像与 XMP/EXIF")
        self._log("=" * 64)
        self._log(f"odmplan 影像三维建模  |  {datetime.now():%Y-%m-%d %H:%M:%S}")
        self._log(f"输入影像：{src_dir}")
        dataset = odm_project.scan_dataset(src_dir)
        self._log(f"影像总计 {len(dataset.all_images)} 张：可见光 "
                  f"{len(dataset.visible)} 张，热红外 {len(dataset.thermal)} 张")
        if dataset.warnings:
            for w in dataset.warnings[:5]:
                self._log(f"警告：{w}")
        self._sub_progress(0.8, "整理相机与 RTK 信息")
        self._check_cancel()
        stage_sec["dataset"] = time.time() - t0

        # ---------------------------------------------------------- 1 筛选
        t0 = time.time()
        self._stage(1, "筛选影像", "波段过滤 + 航段抽样 + 联系表")
        by_name = {p.filename: p for p in dataset.photos}
        all_meta = [by_name[p.name].to_legacy_dict() for p in dataset.visible
                    if p.name in by_name]
        select_mode = "sandbox" if s.quality == "sandbox" else "default"
        files, selected_meta = dji.select_images(
            dataset.visible, all_meta, max_images=int(s.max_images),
            mode=select_mode)
        if len(files) < 6:
            raise RuntimeError(f"可用影像仅 {len(files)} 张，不足以进行三维重建。")
        sel_info = dji.selection_summary(selected_meta)
        first_photo = by_name.get(files[0].name)
        width = int(first_photo.width) if first_photo else 0
        height = int(first_photo.height) if first_photo else 0
        camera_model = first_photo.camera_model if first_photo else ""
        rtk_count = sum(1 for m in selected_meta if str(m.get("rtk", "")).upper() == "RTK")
        capture = CaptureInfo(
            directory=str(src_dir), kind="images",
            total_files=len(dataset.all_images),
            visible_count=len(dataset.visible), thermal_count=len(dataset.thermal),
            selected_count=len(files), width=width, height=height,
            rtk_count=rtk_count,
            size_mb=sum(p.stat().st_size for p in files) / 1024 / 1024,
            summary=dataset.summary(), camera_model=camera_model,
        )
        self._log(f"本次选用 {len(files)} 张可见光影像（上限 {s.max_images}，"
                  f"模式 {select_mode}）")
        self._log(
            f"选片：正射 {sel_info['nadir']} · 倾斜 {sel_info['oblique']} · "
            f"航带 {sel_info['strip_count']}")
        yaw_cov = sel_info.get("yaw_coverage") or {}
        if yaw_cov.get("summary"):
            self._log(f"倾斜航向覆盖：{yaw_cov['summary']}")
        if yaw_cov.get("hint"):
            self._log(str(yaw_cov["hint"]))
        self._selection_yaw_coverage = yaw_cov
        self._selected_meta = selected_meta
        self._log(capture.summary)
        self._log(f"重建参数：{odm_options.summarize(s)}")
        self._log(f"工程目录：{self.run_dir}")
        self._sub_progress(0.25, "写入 options.json / 影像清单")
        odm_project.write_options(self.run_dir, odm_options.settings_to_options(s))
        (self.run_dir / "images.json").write_text(json.dumps({
            "selected": [p.name for p in files],
            "view_roles": {m.get("file", ""): m.get("view_role", "")
                           for m in selected_meta if m.get("view_role")},
            "strip_ids": {m.get("file", ""): m.get("strip_id")
                          for m in selected_meta if m.get("file")},
            "selection": sel_info,
            "select_mode": select_mode,
            "all_visible": len(dataset.visible),
            "all_thermal": len(dataset.thermal),
            "selected_count": len(files),
            "max_images": int(s.max_images),
            "preset": s.quality,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        # ODM 工程有 images/；本工程不复制 500 MB 原图，只放说明
        (tree.images / "README.txt").write_text(
            "原始影像未复制到工程目录（节省磁盘，也避免中文长路径问题）。\n"
            f"源目录：{src_dir}\n"
            "本次使用的影像清单：..\\images.json\n"
            "全部影像元数据：..\\capture_metadata.json\n", encoding="utf-8")
        (self.run_dir / "capture_metadata.json").write_text(json.dumps(
            [by_name[p.name].to_legacy_dict() for p in dataset.all_images
             if p.name in by_name], ensure_ascii=False, indent=2), encoding="utf-8")
        self._sub_progress(0.45, "生成影像联系表")
        dji.make_contact_sheet(files, self.run_dir / "contact_sheet.jpg",
                               max_images=min(96, len(files)))
        self._sub_progress(0.75, "生成缩略图")
        try:
            from PIL import Image
            with Image.open(files[0]) as im:
                im = im.convert("RGB")
                im.thumbnail((720, 720), Image.Resampling.LANCZOS)
                im.save(self.run_dir / "thumbnail.jpg", quality=90)
        except Exception:
            pass
        # 夜间模式：生成增强影像 + mask；报告 source 仍保留原始目录
        work_dir = src_dir
        night_meta: dict = {}
        if s.night_mode:
            self._sub_progress(0.85, "夜间增强 / 自动 mask")
            try:
                prep = night.prepare(
                    src_dir, self.run_dir / "night_inputs", files,
                    deblur=bool(s.night_deblur), mask=bool(s.night_mask),
                    log=self._log,
                    progress=lambda f, msg="": self._sub_progress(f, msg),
                    max_side=int(getattr(s, "night_enhance_max_side", 1600) or 1600),
                    workers=int(getattr(s, "max_concurrency", 4) or 4),
                    use_cache=bool(getattr(s, "night_cache", True)),
                )
                work_dir = prep["images_dir"]
                s.mask_dir = str(prep["mask_dir"] or "")
                files = [work_dir / p.name for p in files]
                night_meta = dict(prep.get("meta") or {})
                night_meta["elapsed_sec"] = float(prep.get("elapsed_sec") or 0.0)
                night_meta["mean_mask_keep_ratio"] = float(
                    prep.get("mean_mask_keep_ratio") or 0.0)
                self._log(f"夜间增强：{prep['count']} 张，mask 目录 "
                          f"{s.mask_dir or '（未启用）'}")
            except Exception as exc:
                self._log(f"夜间增强失败，使用原图继续：{exc}")
                s.mask_dir = ""
                night_meta = {"error": str(exc)}
        # 挂到 settings 供报告阶段读取（不进 options 必填字段）
        setattr(s, "_night_runtime", night_meta)
        t0_ts = utc_seconds(first_photo) if first_photo else None
        times = []
        for p in files:
            photo = by_name.get(p.name)
            dt = utc_seconds(photo) if photo else None
            times.append((dt - t0_ts).total_seconds() if (dt and t0_ts) else 0.0)
        frames = FrameSet(directory=work_dir, files=files, times=times,
                          sharpness=[], width=width, height=height)
        src_dir = work_dir
        self._sub_progress(1.0, "影像准备完成")
        self._check_cancel()
        stage_sec["dataset_select"] = time.time() - t0

        # ---------------------------------------------------------- 2 SfM
        t0 = time.time()
        cuda_sfm = bool(s.use_cuda_sfm and find_colmap(s.colmap_exe or ""))
        image_names = [p.name for p in files]
        sfm_res = None
        dense = None
        mesh = None
        dense_error = ""
        mesh_error = ""
        if s.mvs_backend not in ("openmvs", "colmap", "sweep"):
            s.mvs_backend = "openmvs"
        if s.reuse_mvs and s.mvs_backend in ("colmap", "openmvs"):
            sfm_res = sfm.load_cache(src_dir, image_names, s, tree.opensfm,
                                     log=self._log)
        if sfm_res is None:
            self._stage(2, "空三 SfM",
                        ("CUDA COLMAP GPU SIFT/匹配 + PyCOLMAP 建图" if cuda_sfm
                         else "PyCOLMAP CPU（SIFT + GPS 邻域匹配）"))
            self._log("步骤 2/7 · 空中三角测量（GPS 邻域匹配 + RTK 先验）")
            sfm_res = sfm.run_sfm(
                src_dir, tree.opensfm, s,
                progress=lambda f, msg="": self._sub_progress(f, msg),
                log=self._log, cancel=self.cancel,
                image_names=image_names, capture_metadata=selected_meta,
            )
            if s.reuse_mvs:
                sfm.save_cache(sfm_res, src_dir, image_names, s, log=self._log)
        else:
            self._stage(2, "空三 SfM", "命中空三缓存，跳过 SIFT/匹配/BA")
        # 已注册倾斜影像的航向覆盖（立面补带提示）
        reg_names = set(getattr(sfm_res, "registered_names", None) or [])
        if not reg_names and getattr(sfm_res, "cameras", None):
            reg_names = {str(c.get("name")) for c in (sfm_res.cameras or [])
                         if c.get("name")}
        reg_oblique_meta = [
            m for m in (selected_meta or [])
            if m.get("file") in reg_names
            and (m.get("view_role") or dji.view_role_from_pitch(
                m.get("gimbal_pitch"))) == "oblique"
        ]
        reg_yaw = dji.coverage_by_yaw(reg_oblique_meta, bins=8, oblique_only=True)
        self._registered_yaw_coverage = reg_yaw
        if reg_yaw.get("summary"):
            self._log(f"已注册倾斜航向：{reg_yaw['summary']}")
        if reg_yaw.get("weak"):
            self._log(
                "建议补 " + "、".join(reg_yaw["weak"])
                + " 倾斜带，勿猛加正射张数。")
        self._check_cancel()
        stage_sec["sfm"] = time.time() - t0

        # ---------------------------------------------------------- 3 稠密
        t0 = time.time()
        ov_info = openmvs_mvs.find_openmvs(s)
        use_openmvs = bool(s.mvs_backend == "openmvs" and ov_info["available"])
        use_colmap_mvs = bool(s.mvs_backend in ("colmap", "openmvs")
                              and not use_openmvs
                              and find_colmap(s.colmap_exe or ""))
        mvs_workspace = tree.openmvs / ("openmvs" if use_openmvs else "colmap_mvs")
        if s.run_dense:
            if use_openmvs:
                stage3_msg = "OpenMVS CUDA PatchMatch 稠密 + 深度融合"
            elif use_colmap_mvs:
                stage3_msg = "COLMAP PatchMatch MVS（GPU）+ 深度融合"
            else:
                stage3_msg = "平面扫描 MVS + 深度融合"
            self._stage(3, "稠密点云", stage3_msg)
            self._log("步骤 3/7 · 稠密重建（"
                      + ("OpenMVS CUDA DensifyPointCloud" if use_openmvs
                         else "COLMAP PatchMatch 立体匹配" if use_colmap_mvs
                         else "多视图平面扫描立体") + "）")
            try:
                if use_openmvs:
                    dense = openmvs_mvs.run_mvs(
                        sfm_res, src_dir, mvs_workspace, s,
                        progress=lambda f, msg="": self._sub_progress(f, msg),
                        log=self._log, cancel=self.cancel)
                elif use_colmap_mvs:
                    dense = colmap_mvs.run_mvs(
                        sfm_res, src_dir, mvs_workspace, s,
                        progress=lambda f, msg="": self._sub_progress(f, msg),
                        log=self._log, cancel=self.cancel)
                else:
                    dense = mvs.run_dense(
                        sfm_res, src_dir, tree.openmvs, s,
                        progress=lambda f, msg="": self._sub_progress(f, msg),
                        log=self._log, cancel=self.cancel)
            except Exception as exc:
                dense_error = str(exc)
                self._log(f"稠密重建失败：{exc}")
                if self.cancel is not None and self.cancel.is_set():
                    raise
                if use_openmvs and find_colmap(s.colmap_exe or ""):
                    self._log("OpenMVS 稠密失败，回退 COLMAP PatchMatch MVS。")
                    try:
                        mvs_workspace = tree.openmvs / "colmap_mvs"
                        dense = colmap_mvs.run_mvs(
                            sfm_res, src_dir, mvs_workspace, s,
                            progress=lambda f, msg="": self._sub_progress(f, msg),
                            log=self._log, cancel=self.cancel)
                        use_openmvs, use_colmap_mvs = False, True
                    except Exception as exc2:
                        self._log(f"COLMAP PatchMatch 回退也失败：{exc2}")
                if dense is None and (use_colmap_mvs or use_openmvs):
                    self._log("回退平面扫描 MVS。")
                    if sfm_res.reconstruction is None:
                        self._log("空三来自缓存，无内存重建对象，跳过平面扫描回退。")
                    else:
                        try:
                            dense = mvs.run_dense(
                                sfm_res, src_dir, tree.openmvs / "sweep", s,
                                progress=lambda f, msg="": self._sub_progress(f, msg),
                                log=self._log, cancel=self.cancel)
                            use_openmvs = use_colmap_mvs = False
                        except Exception as exc2:
                            self._log(f"平面扫描回退也失败：{exc2}")
                if dense is None:
                    self._log("回退到稀疏点云；正射影像与网格精度会明显下降。")
            self._check_cancel()
        if dense is None:
            dense = self._sparse_fallback(sfm_res)
        stage_sec["dense"] = time.time() - t0

        # ---------------------------------------------------------- 4 网格
        t0 = time.time()
        use_colmap_mesh = bool((use_openmvs or use_colmap_mvs)
                               and find_colmap(s.colmap_exe or ""))
        use_openmvs_mesh = bool(use_openmvs and s.openmvs_mesh and s.texture_mesh)
        mesh_style = str(getattr(s, "mesh_style", "lod2") or "lod2").lower().strip()
        if mesh_style not in ("organic", "lod2"):
            mesh_style = "lod2"
        lod2_done = False
        if s.run_mesh and dense.point_count >= 1500 and mesh_style == "lod2":
            self._stage(4, "表面网格", "规则化建筑（LOD2）")
            self._log("步骤 4/7 · 网格化（规则化建筑 LOD2）")
            try:
                prepared = None
                if not (s.lod_manual_footprint or s.lod_manual_cuts or s.lod_shed_driveway_open):
                    prepared = detect_industrial_buildings(dense.points, log=self._log)
                mesh = lod_buildings.run_mesh(
                    sfm_res, mvs_workspace, dense, tree.odm_texturing, s,
                    progress=lambda f, msg="": self._sub_progress(f, msg),
                    log=self._log, cancel=self.cancel, prepared_buildings=prepared,
                    detect_prepared_openings=prepared is not None)
                if mesh is not None:
                    lod2_done = True
                    mesh_error = ""
                else:
                    mesh_error = "规则化建筑未检出有效足迹/网格"
                    self._log("规则化建筑返回空，回退真实表面路径")
            except Exception as exc:
                mesh_error = str(exc)
                self._log(f"规则化建筑失败，回退真实表面：{exc}")
                mesh = None
                if self.cancel is not None and self.cancel.is_set():
                    raise
            self._check_cancel()
        if s.run_mesh and dense.point_count >= 1500 and not lod2_done:
            textured = bool((use_colmap_mesh or use_openmvs_mesh) and s.texture_mesh)
            self._stage(4, "表面网格",
                        ("OpenMVS ReconstructMesh + COLMAP 纹理" if use_openmvs_mesh
                         else "COLMAP Poisson + 纹理映射" if textured
                         else "Poisson 重建 + 密度裁剪 + QEM"))
            self._log("步骤 4/7 · 网格化（"
                      + ("OpenMVS ReconstructMesh + 单图集纹理" if use_openmvs_mesh
                         else "Poisson + 真实影像纹理" if textured else "Poisson 表面重建")
                      + "）")
            try:
                if use_openmvs_mesh:
                    mesh = openmvs_mvs.run_mesh(
                        sfm_res, mvs_workspace, dense, tree.odm_texturing, s,
                        progress=lambda f, msg="": self._sub_progress(f, msg),
                        log=self._log, cancel=self.cancel)
                elif use_colmap_mesh:
                    mesh = colmap_mvs.run_mesh(
                        sfm_res, mvs_workspace, dense, tree.odm_texturing, s,
                        progress=lambda f, msg="": self._sub_progress(f, msg),
                        log=self._log, cancel=self.cancel)
                else:
                    mesh = meshing.run_mesh(
                        dense, tree.odm_texturing, s,
                        progress=lambda f, msg="": self._sub_progress(f, msg),
                        log=self._log, cancel=self.cancel)
                if mesh is None:
                    mesh_error = "输入点云不足以形成封闭表面"
                else:
                    mesh_error = ""
            except Exception as exc:
                mesh_error = str(exc)
                self._log(f"网格生成失败：{exc}")
                if self.cancel is not None and self.cancel.is_set():
                    raise
                if use_openmvs_mesh and use_colmap_mesh:
                    self._log("OpenMVS 网格失败，回退 COLMAP Poisson。")
                    try:
                        mesh = colmap_mvs.run_mesh(
                            sfm_res, mvs_workspace, dense, tree.odm_texturing, s,
                            progress=lambda f, msg="": self._sub_progress(f, msg),
                            log=self._log, cancel=self.cancel)
                        mesh_error = ""
                    except Exception as exc2:
                        self._log(f"COLMAP Poisson 回退也失败：{exc2}")
                elif use_colmap_mesh:
                    self._log("COLMAP 网格失败，回退 Open3D Poisson。")
                    try:
                        mesh = meshing.run_mesh(
                            dense, tree.odm_texturing / "fallback", s,
                            progress=lambda f, msg="": self._sub_progress(f, msg),
                            log=self._log, cancel=self.cancel)
                    except Exception as exc2:
                        self._log(f"Open3D 网格回退也失败：{exc2}")
            self._check_cancel()
        elif not (s.run_mesh and dense.point_count >= 1500):
            self._log("跳过网格阶段。")
        stage_sec["mesh"] = time.time() - t0
        if (use_colmap_mesh or use_openmvs_mesh) and mesh is not None and not mesh_error:
            try:
                colmap_mvs.cleanup_workspace(mvs_workspace, log=self._log)
            except Exception:
                pass
            try:
                for name in ("mesh_poisson.ply", "mesh_normals.ply",
                             "mesh_simplified.ply"):
                    p = tree.odm_texturing / name
                    if p.exists():
                        p.unlink()
            except Exception:
                pass

        # ---------------------------------------------------------- 5 正射
        t0 = time.time()
        ortho = dsm = None
        raster_source = "pointcloud"
        self._stage(5, "正射与高程", "网格纹理正射 / 点云回退 + DSM")
        self._log("步骤 5/7 · 正射影像与 DSM")
        # 优先：一次网格光栅同时出正射+DSM（遮挡正确）
        if orthophoto._mesh_ready(mesh):
            try:
                self._log("正射来源：网格纹理（俯视 z-buffer / 射线）")
                bundle = orthophoto.build_rasters_from_mesh(
                    mesh, sfm_res, s,
                    progress=lambda f, msg="": self._sub_progress(f * 0.45, msg),
                    log=self._log)
                if bundle is not None:
                    ortho, dsm = orthophoto.write_rasters_from_mesh_bundle(
                        bundle, sfm_res, s, tree,
                        progress=lambda f, msg="": self._sub_progress(
                            0.45 + f * 0.55, msg),
                        log=self._log)
                    raster_source = str(bundle.get("source") or "mesh_texture")
            except Exception as exc:
                self._log(f"网格正射失败，回退点云：{exc}")
                ortho = dsm = None
        if ortho is None:
            try:
                self._log("正射来源：稠密点云俯视栅格化")
                ortho = orthophoto.build_orthophoto(
                    dense.points, dense.colors, sfm_res, s, tree,
                    progress=lambda f, msg="": self._sub_progress(f * 0.5, msg),
                    log=self._log, mesh=None)
                raster_source = "pointcloud"
            except Exception as exc:
                self._log(f"正射影像生成失败：{exc}")
        self._check_cancel()
        if dsm is None:
            try:
                dsm = orthophoto.build_dsm(
                    dense.points, sfm_res, s, tree,
                    progress=lambda f, msg="": self._sub_progress(0.5 + f * 0.5, msg),
                    log=self._log, mesh=None)
            except Exception as exc:
                self._log(f"DSM 生成失败：{exc}")
        setattr(s, "_raster_source", raster_source)
        try:
            odm_project.write_georeferencing(tree, sfm_res.geo or {}, s)
            odm_project.write_shots(tree, sfm_res, sfm_res.geo or {})
        except Exception as exc:
            self._log(f"地理配准信息写入失败：{exc}")
        self._check_cancel()
        stage_sec["raster"] = time.time() - t0

        # ---------------------------------------------------------- 6 导出
        t0 = time.time()
        self._stage(6, "导出成果", "3D Tiles + 报告 + 查看器数据")
        self._sub_progress(0.05, "导出 3D Tiles")
        self._log("步骤 6/7 · 导出模型与工程报告")
        b3dm_info = None
        if s.export_b3dm and mesh is not None:
            try:
                b3dm_info = b3dm.export(mesh, sfm_res, tree.tiles, settings=s)
                mode = b3dm_info.get("mode") or "single"
                n_tiles = int(b3dm_info.get("tile_count") or 1)
                self._log(f"3D Tiles 已导出（{mode}×{n_tiles}）："
                          f"{b3dm_info['bytes'] / 1024 / 1024:.1f} MB，"
                          f"{b3dm_info['triangles']:,} 三角面")
            except Exception as exc:
                self._log(f"3D Tiles 导出失败（不影响点云/网格）：{exc}")
        self._sub_progress(0.35, "写入查看器数据")
        self._export_view(sfm_res, dense, mesh)
        self._link_products(tree)
        refill = {}
        try:
            refill = coverage_tips.write_suggestions(
                tree, {}, ortho=ortho, sfm=sfm_res,
                selected_meta=getattr(self, "_selected_meta", None) or [],
                settings=s, log=self._log)
        except Exception as exc:
            self._log(f"补飞建议生成失败：{exc}")
            refill = {}
        elapsed = time.time() - t_all
        payload = self._payload(capture, frames, sfm_res, dense, mesh, ortho, dsm,
                               b3dm_info, elapsed, stage_sec, dense_error,
                               mesh_error, dataset, refill=refill)
        self._sub_progress(0.65, "生成质量报告")
        try:
            odm_report.write_stats(tree, payload)
            odm_report.write_html(tree, payload)
            pdf = odm_report.write_pdf(tree, payload, {
                "contact_sheet": self.run_dir / "contact_sheet.jpg",
                "ortho_preview": ortho.preview_path if ortho else None,
                "dsm_preview": dsm.preview_path if dsm else None,
                "texture_atlas": (mesh.texture_path if mesh is not None
                                  and getattr(mesh, "texture_path", None) else None),
            })
            if pdf:
                self._log(f"质量报告：{tree.rel(pdf)}")
        except Exception as exc:
            self._log(f"报告生成失败：{exc}")
        (self.run_dir / "report.json").write_text(
            json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
            encoding="utf-8")
        self._write_readme(capture, sfm_res, dense, mesh, ortho, dsm)
        self._log("步骤 7/7 · 完成")
        self._log(f"总耗时 {elapsed / 60:.1f} 分钟。成果目录：{self.run_dir}")
        self._log("=" * 64)
        self._sub_progress(1.0, "完成")
        stage_sec["export"] = time.time() - t0
        report = _jsonable(dict(payload, stages=stage_sec))
        return PipelineResult(run_dir=self.run_dir, capture=capture, frames=frames,
                              sfm=sfm_res, dense=dense, mesh=mesh,
                              orthophoto=ortho, dsm=dsm, report=report)

    # ------------------------------------------------------------------
    def _sparse_fallback(self, sfm_res: SfMResult) -> DenseResult:
        from .mvs import _rot_align_up
        recon = sfm_res.reconstruction
        r_up = _rot_align_up(np.asarray(sfm_res.up_vector, np.float64))
        if recon is None:
            # 空三来自缓存时没有内存 reconstruction，直接读 sparse.ply
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(sfm_res.sparse_ply))
            pts = np.asarray(pcd.points, np.float64)
            cols = np.clip(np.asarray(pcd.colors) * 255.0, 0, 255).astype(np.uint8) \
                if len(pcd.colors) else np.zeros((len(pts), 3), np.uint8)
            pts_view = (pts @ r_up.T).astype(np.float32)
            cams = []
            for c in sfm_res.cameras:
                r = np.asarray(c["R"], np.float64)
                cams.append({**c,
                             "center_aligned": (r_up @ np.asarray(c["center"], np.float64)).tolist(),
                             "forward_aligned": (r_up @ (r.T @ np.array([0, 0, 1.0]))).tolist(),
                             "up_aligned": (r_up @ (r.T @ np.array([0, -1.0, 0.0]))).tolist()})
            self._log(f"使用稀疏点云显示：{len(pts_view):,} 点")
            return DenseResult(points=pts_view, colors=cols,
                               point_count_raw=len(pts_view), point_count=len(pts_view),
                               voxel_size=0.0, cameras=cams, elapsed=0.0,
                               up_vector=list(np.asarray(sfm_res.up_vector, float)))
        pts = np.asarray([p.xyz for p in recon.points3D.values()], np.float32)
        cols = np.asarray([p.color for p in recon.points3D.values()], np.uint8)
        if len(pts):
            pts = (pts.astype(np.float64) @ r_up.T).astype(np.float32)
        cams = []
        for c in sfm_res.cameras:
            r = np.asarray(c["R"], np.float64)
            cams.append({
                **c,
                "center_aligned": (r_up @ np.asarray(c["center"], np.float64)).tolist(),
                "forward_aligned": (r_up @ (r.T @ np.array([0, 0, 1.0]))).tolist(),
                "up_aligned": (r_up @ (r.T @ np.array([0, -1.0, 0.0]))).tolist(),
            })
        self._log(f"使用稀疏点云显示：{len(pts):,} 点")
        return DenseResult(points=pts, colors=cols, point_count_raw=len(pts),
                           point_count=len(pts), voxel_size=0.0, cameras=cams,
                           elapsed=0.0, up_vector=list(np.asarray(sfm_res.up_vector, float)))

    def _export_view(self, sfm_res: SfMResult, dense: DenseResult,
                     mesh: MeshResult | None) -> None:
        write_viewer_data(self.run_dir, dense, mesh)

    def _link_products(self, tree: odm_project.ProjectTree) -> None:
        """把主要成果链接到根目录，兼容 test 工程的查看/打开习惯。"""
        _link_or_copy(tree.openmvs / "dense.ply", self.run_dir / "dense.ply")
        _link_or_copy(tree.odm_texturing / "model_mesh.ply",
                      self.run_dir / "model_mesh.ply")
        _link_or_copy(tree.odm_texturing / "model.obj", self.run_dir / "model.obj")
        _link_or_copy(tree.odm_texturing / "model_textured.obj",
                      self.run_dir / "model_textured.obj")
        _link_or_copy(tree.opensfm / "sparse.ply", self.run_dir / "sparse.ply")

    def _payload(self, capture, frames, sfm_res, dense, mesh, ortho, dsm,
                 b3dm_info, elapsed, stage_sec, dense_error, mesh_error,
                 dataset, refill: dict | None = None) -> dict:
        pts = np.asarray(dense.points) if dense is not None else np.zeros((0, 3))
        bbox = {}
        if len(pts):
            # 点云是查看器 Y-up；报告里的范围要用 ENU（east/north/up）
            from .mvs import _rot_align_up
            r_up = _rot_align_up(np.asarray(sfm_res.up_vector, np.float64))
            enu = np.asarray(pts, np.float64) @ r_up
            lo = enu.min(0)
            hi = enu.max(0)
            bbox = {"min": lo.tolist(), "max": hi.tolist(),
                    "extent": (hi - lo).tolist(),
                    "diagonal": float(np.linalg.norm(hi - lo)),
                    "crs": "LOCAL_ENU"}
        geo = sfm_res.geo or {}
        textured = bool(mesh is not None and getattr(mesh, "textured_obj", None))
        dense_backend = ("COLMAP PatchMatch MVS（GPU）" if "COLMAP" in str(getattr(dense, "gpu_name", ""))
                         else "平面扫描 MVS")
        raster_src = str(getattr(self.settings, "_raster_source", "") or "")
        if raster_src.startswith("mesh_true"):
            ortho_note = "正射影像/DSM 为网格真正射路径（正下视优先采色）；"
        elif raster_src.startswith("mesh"):
            ortho_note = "正射影像/DSM 由带纹理网格俯视 z-buffer 生成（遮挡优于点云）；"
        else:
            ortho_note = "正射影像/DSM 由稠密点云俯视 z-buffer 栅格化（无可用纹理网格时回退）；"
        notes = [
            "模型为局部 ENU 米制坐标" + ("（RTK Sim3 配准）" if geo.get("georeferenced")
                                          else "（无 RTK，尺度为相对值）"),
            f"稠密：{dense_backend}；网格："
            + ("OpenMVS ReconstructMesh(+Refine) + COLMAP mesh_texturer"
               if textured else "网格 + 顶点色"),
            ortho_note,
            ("规则化材质详见 odm_texturing/model_detailed.obj 和同名 MTL，取色记录见 mesh_meta.json"
             if getattr(mesh, "material_backend", "") else
             "纹理图集用于实时查看；OBJ+MTL+PNG 可在 Blender / MeshLab 中直接打开"),
        ]
        if refill and int(refill.get("count") or 0) > 0:
            notes.append(
                f"补飞建议 {int(refill['count'])} 条，见 odm_report/refill_suggestions.json")
        if dataset.thermal:
            notes.append(f"已忽略 {len(dataset.thermal)} 张热红外影像（_T），只使用可见光")
        if dense_error:
            notes.append(f"稠密阶段失败并回退稀疏点云：{dense_error[:160]}")
        if mesh_error:
            notes.append(f"网格阶段未产出：{mesh_error[:160]}")
        tex_px = None
        tex_rel = ""
        if mesh is not None and getattr(mesh, "texture_path", None):
            try:
                from PIL import Image as _PILImage
                with _PILImage.open(mesh.texture_path) as _im:
                    tex_px = [int(_im.width), int(_im.height)]
            except Exception:
                tex_px = None
            try:
                tex_rel = Path(mesh.texture_path).resolve().relative_to(
                    self.run_dir.resolve()).as_posix()
            except Exception:
                tex_rel = str(mesh.texture_path)
        return {
            "app": "odmplan",
            "version": _app_version(),
            "source_type": "images",
            "created": datetime.now().isoformat(timespec="seconds"),
            "source": str(capture.directory),
            "capture": {
                "total_files": capture.total_files,
                "visible_count": capture.visible_count,
                "thermal_count": capture.thermal_count,
                "selected_count": capture.selected_count,
                "width": capture.width, "height": capture.height,
                "rtk_count": capture.rtk_count,
                "camera_model": capture.camera_model,
                "size_mb": capture.size_mb,
                "summary": capture.summary,
            },
            "frames": {
                "count": len(frames.files),
                "width": frames.width,
                "height": frames.height,
                "times": [round(t, 3) for t in frames.times],
            },
            "settings": odm_options.as_dict(self.settings),
            "options_summary": odm_options.summarize(self.settings),
            "sfm": {
                "registered": sfm_res.registered,
                "total": sfm_res.total,
                "pairs": sfm_res.pairs,
                "points3D": sfm_res.points,
                "backend": sfm_res.backend,
                "mean_reprojection_error_px": sfm_res.mean_reproj,
                "focal_px": sfm_res.focal_px,
                "elapsed_sec": sfm_res.elapsed,
                "registration_ratio": round(
                    float(sfm_res.registered) / float(max(1, sfm_res.total)), 4),
                "registered_names": list(
                    getattr(sfm_res, "registered_names", None) or []),
                "unregistered_names": list(
                    getattr(sfm_res, "unregistered_names", None) or []),
                "camera_rmse_m": float(
                    (sfm_res.geo or {}).get("camera_rmse") or 0.0),
                "georeferenced": bool(
                    (sfm_res.geo or {}).get("georeferenced")),
            },
            "coverage": {
                "selection_yaw": getattr(self, "_selection_yaw_coverage", None) or {},
                "registered_yaw": getattr(self, "_registered_yaw_coverage", None) or {},
                "weak_azimuths": list(
                    (getattr(self, "_registered_yaw_coverage", None) or {}).get("weak")
                    or (getattr(self, "_selection_yaw_coverage", None) or {}).get("weak")
                    or []),
            },
            "dense": {
                "points_raw": dense.point_count_raw,
                "points": dense.point_count,
                "voxel_size": dense.voxel_size,
                "gpu": bool(getattr(dense, "gpu_used", False)),
                "gpu_name": getattr(dense, "gpu_name", ""),
                "elapsed_sec": dense.elapsed,
                "error": dense_error,
            },
            "mesh": {
                "vertices": int(len(mesh.vertices)) if mesh else 0,
                "faces": int(mesh.face_count) if mesh else 0,
                "textured": bool(mesh is not None and getattr(mesh, "textured_obj", None)),
                "texture_px": tex_px,
                "texture_atlas": tex_rel,
                "texture_backend": getattr(mesh, "material_backend", ""),
                "elapsed_sec": float(mesh.elapsed) if mesh else 0.0,
                "error": mesh_error,
            },
            "orthophoto": {
                "width": ortho.width if ortho else 0,
                "height": ortho.height if ortho else 0,
                "resolution_m": ortho.resolution_m if ortho else 0.0,
                "valid_ratio": ortho.valid_ratio if ortho else 0.0,
                "bounds": ortho.bounds if ortho else {},
                "source": (ortho.bounds or {}).get("source") if ortho else
                          getattr(self.settings, "_raster_source", ""),
            },
            "dsm": {
                "width": dsm.width if dsm else 0,
                "height": dsm.height if dsm else 0,
                "resolution_m": dsm.resolution_m if dsm else 0.0,
                "valid_ratio": dsm.valid_ratio if dsm else 0.0,
                "bounds": dsm.bounds if dsm else {},
                "source": (dsm.bounds or {}).get("source") if dsm else "",
            },
            "geo": _jsonable(geo),
            "bbox": bbox,
            "b3dm": b3dm_info or {},
            "refill_suggestions": refill or {},
            "elapsed_sec": elapsed,
            "stages": stage_sec,
            "notes": notes,
            "contact_sheet": "contact_sheet.jpg",
            "texture_atlas": tex_rel,
            "ortho_preview": (f"odm_orthophoto/{ortho.preview_path.name}"
                              if ortho and ortho.preview_path else ""),
            "dsm_preview": (f"odm_dem/{dsm.preview_path.name}"
                            if dsm and dsm.preview_path else ""),
            "night": self._night_payload(sfm_res),
        }

    def _night_payload(self, sfm_res) -> dict:
        s = self.settings
        rt = getattr(s, "_night_runtime", None) or {}
        prior = {}
        try:
            summary_path = self.run_dir / "opensfm" / "sfm_summary.json"
            if summary_path.is_file():
                sm = json.loads(summary_path.read_text(encoding="utf-8"))
                prior = sm.get("prior") or {}
        except Exception:
            prior = {}
        geo = getattr(sfm_res, "geo", None) or {}
        return {
            "enabled": bool(getattr(s, "night_mode", False)),
            "deblur": bool(getattr(s, "night_deblur", False)),
            "mask": bool(getattr(s, "night_mask", False)),
            "force_prior": bool(getattr(s, "force_prior_position", False)),
            "enhance_elapsed_sec": float(rt.get("elapsed_sec") or 0.0),
            "mean_mask_keep_ratio": float(rt.get("mean_mask_keep_ratio") or 0.0),
            "cached_count": int(rt.get("cached_count") or 0),
            "max_side": int(rt.get("max_side") or getattr(s, "night_enhance_max_side", 0) or 0),
            "workers": int(rt.get("workers") or 0),
            "prior_sigma_mode": str(getattr(s, "night_prior_sigma_mode", "")),
            "prior": prior,
            "registration_ratio": round(
                float(sfm_res.registered) / float(max(1, sfm_res.total)), 4),
            "rtk_rmse_m": geo.get("camera_rmse"),
            "error": rt.get("error") or "",
        }

    def _write_readme(self, capture, sfm_res, dense, mesh, ortho, dsm) -> None:
        mesh_line = (f"model_mesh.ply / model.obj 表面网格（{mesh.face_count:,} 面）"
                     if mesh else "model_mesh.ply / model.obj 未生成网格")
        textured = bool(mesh is not None and getattr(mesh, "textured_obj", None))
        tex_line = ("model_textured.obj / .mtl / *_texture.png 真实影像纹理（Blender / MeshLab 可直接打开）"
                    if textured else "纹理网格未生成（顶点色）")
        if getattr(mesh, "material_backend", ""):
            tex_line = "odm_texturing/model_detailed.obj + .mtl 分组材质，取色记录见同目录 mesh_meta.json"
        ortho_line = (f"odm_orthophoto.tif 正射影像 {ortho.width}×{ortho.height} @ "
                      f"{ortho.resolution_m * 100:.1f}cm/px" if ortho
                      else "odm_orthophoto.tif 未生成")
        dsm_line = (f"dsm.tif DSM {dsm.width}×{dsm.height} @ "
                    f"{dsm.resolution_m * 100:.1f}cm/px" if dsm else "dsm.tif 未生成")
        text = f"""odmplan 三维重建成果
========================================
输入影像：{capture.directory}
可见光 {capture.visible_count} 张（使用 {capture.selected_count} 张）· 热红外 {capture.thermal_count} 张（忽略）
分辨率：{capture.width} x {capture.height} · RTK {capture.rtk_count} 张
相机型号：{capture.camera_model or '未知'}
重建参数：{odm_options.summarize(self.settings)}

成果文件
--------
dense.ply                 稠密点云（{dense.point_count:,} 点）
{mesh_line}
{tex_line}
viewer_data.npz           内置查看器数据（点云 / 纹理网格 / 相机轨迹）
contact_sheet.jpg         本次使用影像联系表
images.json               本次选用的影像清单
capture_metadata.json     全部影像的 XMP/EXIF/RTK 元数据
options.json              ODM 风格参数（可用同名字段在 ODM 中复现）
report.json               单次工程报告

opensfm/                  空三：database.db + sparse/ + sparse.ply
openmvs/                  稠密：OpenMVS CUDA scene_dense.ply（或回退 COLMAP fused.ply）
odm_texturing/            网格：model_mesh.ply + model_textured.obj + 纹理图集
odm_georeferencing/       coords.txt + georef.json（局部 ENU 原点/尺度）
odm_orthophoto/           {ortho_line}
odm_dem/                  {dsm_line}
odm_report/               report.pdf / report.html / stats.json / shots.geojson
3dtiles/                  tileset.json + model.b3dm（可含 tile_x_y.b3dm 分块）
odm_report/refill_*.json  空洞/航向缺口补飞建议（若有）

说明
----
1. 如 RTK 有效，模型已通过 Sim3 配准到局部 ENU 米制坐标。
2. 只使用 `_V` 可见光影像；`_T` 热红外影像不参与几何重建。
3. 网格来自 OpenMVS ReconstructMesh（或回退 COLMAP Poisson）；纹理来自原始影像投影，
   门窗、道路、屋面细节是真实照片，不是顶点色插值。
4. 正射影像与 DSM 由稠密点云俯视栅格化生成，属于轻量化成果。
5. 薄立面、玻璃、树木和重复纹理仍可能产生空洞或噪点。
"""
        (self.run_dir / "README.txt").write_text(text, encoding="utf-8")
