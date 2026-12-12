# -*- coding: utf-8 -*-
"""OpenMVS CUDA 稠密：COLMAP 空三 -> InterfaceCOLMAP -> DensifyPointCloud。

只替换稠密阶段；后续 Poisson / 纹理仍复用 colmap_mvs.run_mesh。
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .colmap_mvs import (_cams_aligned, _find_exe, _run,
                         export_textured_obj, prepare_texture, read_ply_data)
from .config import DenseResult, MeshResult, Settings
from .mvs import _rot_align_up

ROOT = Path(__file__).resolve().parents[1]


def _candidate_dirs(settings: Settings | None = None) -> list[Path]:
    out: list[Path] = []
    for key in ("ODMPLAN_OPENMVS", "OPENMVS_DIR", "OPENMVS_PATH"):
        v = os.environ.get(key, "").strip().strip('"')
        if v:
            p = Path(v)
            out.append(p.parent if p.is_file() else p)
    if settings is not None and getattr(settings, "openmvs_dir", ""):
        p = Path(settings.openmvs_dir)
        out.append(p.parent if p.is_file() else p)
    out += sorted((ROOT / "tools").glob("openmvs*"), reverse=True)
    out += sorted((ROOT.parent / "test" / "tools").glob("openmvs*"), reverse=True)
    which = shutil.which("DensifyPointCloud")
    if which:
        out.append(Path(which).parent)
    seen, uniq = set(), []
    for p in out:
        try:
            key = str(p.resolve()).lower()
        except Exception:
            key = str(p).lower()
        if key not in seen and p.is_dir():
            seen.add(key)
            uniq.append(p)
    return uniq


def find_openmvs(settings: Settings | None = None) -> dict:
    for d in _candidate_dirs(settings):
        densify = d / "DensifyPointCloud.exe"
        iface = d / "InterfaceCOLMAP.exe"
        if densify.exists() and iface.exists():
            return {"available": True, "dir": str(d),
                    "densify": str(densify), "interface": str(iface), "reason": ""}
    return {"available": False, "dir": "", "densify": "", "interface": "",
            "reason": "未找到 OpenMVS CUDA（DensifyPointCloud.exe）"}


def openmvs_info(settings: Settings | None = None) -> dict:
    info = find_openmvs(settings)
    if info["available"]:
        info["label"] = "OpenMVS CUDA"
        info["version"] = "2.4.0"
    return info


def _env(openmvs_dir: Path) -> dict:
    paths = [str(openmvs_dir)]
    try:
        import torch
        paths.append(str(Path(torch.__file__).parent / "lib"))
    except Exception:
        pass
    cuda = os.environ.get("CUDA_PATH", "")
    if cuda:
        paths.append(str(Path(cuda) / "bin"))
    env = os.environ.copy()
    env["PATH"] = ";".join(paths + [env.get("PATH", "")])
    env.setdefault("OPENMVS_DIR", str(openmvs_dir))
    return env


def run_mvs(sfm, image_dir: Path, workspace: Path, settings: Settings,
            progress=None, log=None, cancel=None) -> DenseResult:
    """用 OpenMVS CUDA 生成稠密点云，返回与 COLMAP MVS 相同的 DenseResult。"""
    t0 = time.time()
    info = find_openmvs(settings)
    if not info["available"]:
        raise RuntimeError(info["reason"])
    odir = Path(info["dir"])
    densify, iface = Path(info["densify"]), Path(info["interface"])
    colmap_exe = _find_exe(settings)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    logs = workspace / "logs"
    logs.mkdir(exist_ok=True)
    p = progress or (lambda *a, **k: None)
    env = _env(odir)

    if log:
        log(f"OpenMVS CUDA 稠密：{densify}（{settings.mvs_max_image_size}px，"
            f"CUDA device {settings.openmvs_cuda_device}）")

    undistorted = workspace / "undistorted"
    if undistorted.exists():
        shutil.rmtree(undistorted, ignore_errors=True)
    p(0.03, "去畸变并准备 OpenMVS 工作区")
    _run(colmap_exe, ["image_undistorter",
                      "--image_path", str(image_dir),
                      "--input_path", str(sfm.sparse_dir),
                      "--output_path", str(undistorted),
                      "--output_type", "COLMAP",
                      "--max_image_size", str(int(settings.texture_image_size)),
                      "--copy_policy", "copy", "--log_target", "stderr"],
         logs / "undistort.log", cancel, log=log, label="image_undistorter")

    p(0.10, "转换 COLMAP 空三为 OpenMVS 场景")
    scene = workspace / "scene.mvs"
    _run(iface, ["-i", str(undistorted), "-o", str(scene),
                 "--image-folder", str(undistorted / "images")],
         logs / "interface.log", cancel, log=log, label="InterfaceCOLMAP",
         env=env, tool="OpenMVS", cwd=workspace)

    p(0.15, "OpenMVS CUDA PatchMatch 稠密重建")
    dense_mvs = workspace / "scene_dense.mvs"
    _run(densify, ["-i", str(scene), "-o", str(dense_mvs),
                   "--cuda-device", str(int(settings.openmvs_cuda_device)),
                   "--resolution-level", str(int(settings.openmvs_resolution_level)),
                   "--max-resolution", str(max(640, int(settings.mvs_max_image_size))),
                   "--number-views-fuse", str(int(settings.openmvs_views_fuse)),
                   "--max-threads", "0", "--process-priority", "0"],
         logs / "densify.log", cancel, log=log, label="DensifyPointCloud",
         env=env, tool="OpenMVS", cwd=workspace)

    ply = workspace / "scene_dense.ply"
    if not ply.exists():
        cand = sorted(workspace.glob("*_dense.ply"), key=lambda x: x.stat().st_mtime,
                      reverse=True)
        if cand:
            ply = cand[0]
    if not ply.exists() or ply.stat().st_size < 1024:
        raise RuntimeError("OpenMVS 未生成 scene_dense.ply")

    p(0.90, "读取并过滤 OpenMVS 稠密点云")
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(ply))
    pts_enu = np.asarray(pcd.points, np.float64)
    if len(pts_enu) < 1000:
        raise RuntimeError("OpenMVS 稠密点云为空")
    raw_count = len(pts_enu)
    cols = np.clip(np.asarray(pcd.colors) * 255, 0, 255).astype(np.uint8) \
        if pcd.has_colors() else np.full((len(pts_enu), 3), 180, np.uint8)
    if pcd.has_normals():
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(pcd.normals))

    # 分位数裁剪 + 统计去噪（与 COLMAP 稠密一致）
    keep = np.ones(len(pts_enu), bool)
    for axis in range(3):
        lo, hi = np.percentile(pts_enu[:, axis], [0.2, 99.8])
        keep &= (pts_enu[:, axis] >= lo) & (pts_enu[:, axis] <= hi)
    if keep.sum() > 5000:
        pts_enu, cols = pts_enu[keep], cols[keep]
        if pcd.has_normals():
            pcd.normals = o3d.utility.Vector3dVector(
                np.asarray(pcd.normals)[keep])
        pcd.points = o3d.utility.Vector3dVector(pts_enu)
        pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
    try:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=2.5)
        pts_enu = np.asarray(pcd.points, np.float64)
        cols = np.clip(np.asarray(pcd.colors) * 255, 0, 255).astype(np.uint8)
    except Exception:
        pass
    if len(pts_enu) < 1000:
        raise RuntimeError("OpenMVS 稠密点云过滤后为空")

    clean = workspace / "fused_clean.ply"
    # 用 Open3D 重写，去掉 OpenMVS 的 view_weights，COLMAP poisson 才能读
    o3d.io.write_point_cloud(str(clean), pcd, write_ascii=False, compressed=False)
    if log:
        log(f"OpenMVS 稠密点云去噪：{raw_count:,} → {len(pts_enu):,} 点")

    from .mvs import _rot_align_up
    r_up = _rot_align_up(np.asarray(sfm.up_vector, np.float64))
    pts_view = (pts_enu @ r_up.T).astype(np.float32)
    np.savez_compressed(workspace.parent / "dense.npz",
                        points=pts_view, colors=cols,
                        alignment=r_up.astype(np.float32))
    cams = _cams_aligned(sfm)
    (workspace.parent / "dense_cameras.json").write_text(
        json.dumps(cams, ensure_ascii=False, indent=2), encoding="utf-8")
    dst = workspace.parent / "dense.ply"
    if dst.exists():
        dst.unlink()
    try:
        os.link(clean, dst)
    except Exception:
        shutil.copy2(clean, dst)
    (workspace.parent / "dense_meta.json").write_text(json.dumps({
        "backend": "OpenMVS CUDA DensifyPointCloud",
        "points_raw": int(raw_count), "points": int(len(pts_view)),
        "gpu": True, "gpu_name": "OpenMVS CUDA (DensifyPointCloud)",
        "elapsed_sec": time.time() - t0,
        "max_resolution": int(settings.mvs_max_image_size),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    p(1.0, "OpenMVS 稠密点云完成")
    return DenseResult(
        points=pts_view, colors=cols, point_count_raw=int(raw_count),
        point_count=int(len(pts_view)), voxel_size=0.0, cameras=cams,
        elapsed=time.time() - t0, gpu_used=True,
        gpu_name="OpenMVS CUDA (DensifyPointCloud)",
        up_vector=list(np.asarray(sfm.up_vector, float)))


def _atlas_cap(settings: Settings) -> int:
    atlas_cap = int(getattr(settings, "texture_max_size", 4096) or 0)
    openmvs_cap = int(getattr(settings, "openmvs_texture_max_size", 0) or 0)
    if openmvs_cap > 0:
        atlas_cap = max(atlas_cap, openmvs_cap) if atlas_cap > 0 else openmvs_cap
    return max(512, atlas_cap or 4096)


def _texture_colmap(settings: Settings, mvs_workspace: Path, mesh_ply: Path,
                    tex_dir: Path, logs: Path, cancel=None, log=None) -> dict:
    colmap_exe = _find_exe(settings)
    if tex_dir.exists():
        shutil.rmtree(tex_dir, ignore_errors=True)
    from . import night as night_mod
    tex_ws = night_mod.prepare_texture_workspace(
        mvs_workspace / "undistorted", settings, log=log)
    tex_scale = float(getattr(settings, "texture_scale_factor", 1.0) or 1.0)
    tex_scale = max(0.5, min(2.0, tex_scale))
    _run(colmap_exe, ["mesh_texturer",
                      "--workspace_path", str(tex_ws),
                      "--input_path", str(mesh_ply),
                      "--output_path", str(tex_dir),
                      "--MeshTextureMapping.view_selection_smoothing_iterations",
                      str(int(settings.openmvs_mesh_smoothing)),
                      "--MeshTextureMapping.texture_scale_factor", f"{tex_scale:.4f}",
                      "--MeshTextureMapping.apply_color_correction", "1",
                      "--log_target", "stderr"],
         logs / "texturer.log", cancel, log=log, label="mesh_texturer")
    tex_ply, src_tex = tex_dir / "mesh.ply", tex_dir / "texture.png"
    if not tex_ply.exists() or not src_tex.exists():
        raise RuntimeError("COLMAP mesh_texturer 未输出 mesh.ply / texture.png")
    prepare_texture(src_tex, _atlas_cap(settings), log=log)
    data = read_ply_data(tex_ply)
    V = np.asarray(data["vertices"], np.float64)
    F = np.asarray(data["faces"], np.int32)
    UV = np.asarray(data["uvs"], np.float64)
    N = data.get("normals")
    N = np.asarray(N, np.float64) if N is not None and len(N) == len(V) \
        else np.zeros((len(V), 3), np.float64)
    if not np.any(np.abs(N) > 1e-8):
        try:
            from .meshing import compute_vertex_normals
            N = compute_vertex_normals(V, F).astype(np.float64)
        except Exception:
            N = np.zeros((len(V), 3), np.float64)
            N[:, 2] = 1.0
    from .colmap_mvs import choose_uv_flip
    uv_flip = bool(choose_uv_flip(UV, src_tex, faces=F))
    if log:
        log(f"纹理 UV flip={int(uv_flip)}（PLY 左上原点，按图集采样选定）")
    return {"vertices": V, "faces": F, "uvs": UV, "normals": N,
            "texture": src_tex, "materials": 1, "uv_flip": uv_flip,
            "backend": "COLMAP mesh_texturer"}


def run_mesh(sfm, mvs_workspace: Path, dense: DenseResult, workspace: Path,
             settings: Settings, progress=None, log=None, cancel=None) -> MeshResult:
    """OpenMVS ReconstructMesh → RefineMesh（可选）→ COLMAP mesh_texturer。"""
    t0 = time.time()
    info = find_openmvs(settings)
    if not info["available"]:
        raise RuntimeError(info["reason"])
    odir = Path(info["dir"])
    recon_exe = odir / "ReconstructMesh.exe"
    if not recon_exe.exists():
        raise RuntimeError("OpenMVS 包缺少 ReconstructMesh.exe")
    mvs_workspace = Path(mvs_workspace)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    logs = mvs_workspace / "logs"
    logs.mkdir(exist_ok=True)
    scene = mvs_workspace / "scene_dense.mvs"
    dense_ply = mvs_workspace / "scene_dense.ply"
    if not scene.exists() or not dense_ply.exists():
        raise RuntimeError("找不到 scene_dense.mvs / scene_dense.ply")
    p = progress or (lambda *a, **k: None)
    env = _env(odir)

    pts = max(1000, int(getattr(dense, "point_count_raw", 0) or len(dense.points)))
    decimate = float(settings.max_mesh_faces) / (pts * 1.2)
    decimate = max(0.03, min(1.0, decimate))
    mesh_ply = mvs_workspace / "mesh_openmvs.ply"
    close_holes = int(getattr(settings, "openmvs_close_holes", 30) or 0)
    p(0.05, f"OpenMVS ReconstructMesh（decimate {decimate:.2f}）")
    _run(recon_exe, ["-i", str(scene), "-p", str(dense_ply),
                     "-o", str(mesh_ply), "--export-type", "ply",
                     "--decimate", f"{decimate:.4f}",
                     "--close-holes", str(close_holes),
                     "--cuda-device", str(int(settings.openmvs_cuda_device)),
                     "--max-threads", "0", "--process-priority", "0"],
         logs / "reconstruct.log", cancel, log=log, label="ReconstructMesh",
         env=env, tool="OpenMVS", cwd=mvs_workspace)
    if not mesh_ply.exists() or mesh_ply.stat().st_size < 1024:
        raise RuntimeError("ReconstructMesh 未生成网格 PLY")

    refined = False
    refine_sec = 0.0
    refine_exe = odir / "RefineMesh.exe"
    if bool(getattr(settings, "openmvs_refine_mesh", True)) and refine_exe.exists():
        p(0.28, "OpenMVS RefineMesh（补洞/细化）")
        refined_ply = mvs_workspace / "mesh_refined.ply"
        t_ref = time.time()
        try:
            _run(refine_exe, [
                "-i", str(scene), "-m", str(mesh_ply),
                "-o", str(refined_ply), "--export-type", "ply",
                "--close-holes", str(int(getattr(
                    settings, "openmvs_refine_close_holes", 30) or 0)),
                "--decimate", "1",
                "--scales", str(int(getattr(settings, "openmvs_refine_scales", 1) or 1)),
                "--resolution-level", str(int(getattr(
                    settings, "openmvs_refine_resolution_level", 1) or 0)),
                "--cuda-device", str(int(settings.openmvs_cuda_device)),
                "--max-threads", "0", "--process-priority", "0",
            ], logs / "refine.log", cancel, log=log, label="RefineMesh",
                env=env, tool="OpenMVS", cwd=mvs_workspace, timeout=5400.0)
            if refined_ply.exists() and refined_ply.stat().st_size > 1024:
                try:
                    mesh_ply.unlink()
                except Exception:
                    pass
                refined_ply.replace(mesh_ply)
                refined = True
            elif log:
                log("RefineMesh 未产出有效网格，沿用 ReconstructMesh 结果")
        except Exception as exc:
            if log:
                log(f"RefineMesh 失败，沿用未细化网格：{exc}")
        refine_sec = time.time() - t_ref
    elif log and bool(getattr(settings, "openmvs_refine_mesh", True)):
        log("RefineMesh.exe 不存在，跳过网格细化")

    tex_dir_col = mvs_workspace / "textured_openmvs"
    p(0.55, "COLMAP 纹理映射（视图平滑，单图集）")
    tex_data = _texture_colmap(
        settings, mvs_workspace, mesh_ply, tex_dir_col, logs,
        cancel=cancel, log=log)

    p(0.85, "读取网格 / UV / 纹理")
    V = np.asarray(tex_data["vertices"], np.float64)
    F = np.asarray(tex_data["faces"], np.int32)
    UV = np.asarray(tex_data["uvs"], np.float64)
    N = np.asarray(tex_data["normals"], np.float64)
    src_tex = Path(tex_data["texture"])
    uv_flip = bool(tex_data.get("uv_flip", False))
    if len(V) < 100 or len(F) < 100:
        raise RuntimeError("OpenMVS 网格为空")
    if not np.any(N):
        import open3d as o3d
        om = o3d.geometry.TriangleMesh()
        om.vertices = o3d.utility.Vector3dVector(V)
        om.triangles = o3d.utility.Vector3iVector(F)
        om.compute_vertex_normals()
        N = np.asarray(om.vertex_normals, np.float64)

    r_up = _rot_align_up(np.asarray(sfm.up_vector, np.float64))
    verts_view = (V @ r_up.T).astype(np.float32)
    normals_view = (N @ r_up.T).astype(np.float32) if len(N) == len(V) else \
        np.zeros((len(V), 3), np.float32)
    from scipy.spatial import cKDTree
    try:
        _, idx = cKDTree(np.asarray(dense.points, np.float64)).query(
            verts_view, k=1, workers=-1)
        colors = np.asarray(dense.colors, np.uint8)[idx]
    except Exception:
        colors = np.full((len(V), 3), 180, np.uint8)

    import open3d as o3d
    ply_out = workspace / "model_mesh.ply"
    om = o3d.geometry.TriangleMesh()
    om.vertices = o3d.utility.Vector3dVector(verts_view.astype(np.float64))
    om.triangles = o3d.utility.Vector3iVector(F)
    om.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    om.vertex_normals = o3d.utility.Vector3dVector(normals_view.astype(np.float64))
    o3d.io.write_triangle_mesh(str(ply_out), om, write_ascii=False,
                               write_vertex_normals=True, write_vertex_colors=True,
                               compressed=False)

    textured_obj, textured_mtl, tex_copy = export_textured_obj(
        V, F, UV, colors, N if len(N) == len(V) else None, src_tex,
        workspace / "model_textured.obj")
    viewer_tex = tex_copy if tex_copy is not None else src_tex
    try:
        from .meshing import _write_obj
        _write_obj(workspace / "model.obj", verts_view.astype(np.float64), F, colors)
    except Exception:
        pass

    shutil.rmtree(tex_dir_col, ignore_errors=True)
    for tmp in (mesh_ply, mvs_workspace / "mesh_refined.ply"):
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass

    tex_wh = None
    try:
        from PIL import Image
        with Image.open(viewer_tex) as _im:
            tex_wh = [_im.width, _im.height]
    except Exception:
        tex_wh = None
    backend_label = (f"OpenMVS ReconstructMesh"
                     + (" + RefineMesh" if refined else "")
                     + " + COLMAP mesh_texturer")
    meta = {"vertices": int(len(V)), "faces": int(len(F)),
            "textured": True, "texture": str(viewer_tex),
            "texture_px": tex_wh,
            "texture_max_size": int(getattr(settings, "texture_max_size", 4096) or 0),
            "texture_backend": "COLMAP mesh_texturer",
            "refined": bool(refined),
            "refine_sec": round(float(refine_sec), 2),
            "backend": backend_label,
            "elapsed_sec": time.time() - t0}
    (workspace / "mesh_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    p(1.0, "OpenMVS 网格与纹理完成")
    if log:
        log(f"OpenMVS 网格完成：{len(V):,} 顶点 / {len(F):,} 面，"
            f"{'已 Refine · ' if refined else ''}"
            f"纹理=COLMAP mesh_texturer，{time.time() - t0:.1f}s")
    return MeshResult(
        vertices=verts_view, triangles=F, colors=colors.astype(np.uint8),
        normals=normals_view, ply_path=ply_out, obj_path=workspace / "model.obj",
        face_count=int(len(F)), elapsed=time.time() - t0, uvs=UV.astype(np.float32),
        texture_path=viewer_tex, textured_obj=textured_obj, textured_mtl=textured_mtl,
        uv_flip=uv_flip)
