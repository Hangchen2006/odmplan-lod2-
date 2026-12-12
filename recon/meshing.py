# -*- coding: utf-8 -*-
"""点云表面重建：Open3D Poisson + 密度裁剪 + 二次误差简化。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import DenseResult, MeshResult, Settings


def compute_vertex_normals(vertices, faces) -> np.ndarray:
    """Area-weighted per-vertex normals (pure numpy). Degenerate verts -> (0,1,0)."""
    V = np.asarray(vertices, np.float64)
    F = np.asarray(faces, np.int64).reshape(-1, 3) if faces is not None and len(faces) else         np.zeros((0, 3), np.int64)
    if len(V) == 0:
        return np.zeros((0, 3), np.float32)
    N = np.zeros((len(V), 3), np.float64)
    if len(F) == 0:
        N[:, 1] = 1.0
        return N.astype(np.float32)
    # drop out-of-range faces
    F = F[(F.min(axis=1) >= 0) & (F.max(axis=1) < len(V))]
    if len(F) == 0:
        N[:, 1] = 1.0
        return N.astype(np.float32)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    lens = np.linalg.norm(N, axis=1)
    out = np.zeros_like(N)
    good = lens > 1e-12
    out[good] = N[good] / lens[good, None]
    out[~good, 1] = 1.0
    return out.astype(np.float32)


def ensure_vertex_normals(vertices, faces, normals=None, eps: float = 1e-8) -> np.ndarray:
    """Keep usable normals; recompute when missing, wrong length, or mostly degenerate."""
    V = np.asarray(vertices, np.float32)
    n = len(V)
    if n == 0:
        return np.zeros((0, 3), np.float32)
    if normals is not None:
        N = np.asarray(normals, np.float32)
        if len(N) == n:
            norms = np.linalg.norm(N.astype(np.float64), axis=1)
            if float(np.mean(norms > eps)) >= 0.5:
                out = np.zeros((n, 3), np.float32)
                good = norms > eps
                out[good] = (N[good].astype(np.float64) / norms[good, None]).astype(np.float32)
                if np.any(~good):
                    # fill sparse degenerates from geometry when possible
                    recomputed = compute_vertex_normals(V, faces)
                    out[~good] = recomputed[~good]
                return out
    return compute_vertex_normals(V, faces)



def _nearest_colors(vertices: np.ndarray, points: np.ndarray, colors: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree
        _, idx = cKDTree(points).query(vertices, k=1, workers=-1)
        return colors[np.asarray(idx, dtype=np.int64)]
    except Exception:
        # 兜底：按顶点自身位置取最近点（较慢）
        out = np.empty((len(vertices), 3), np.uint8)
        for i, v in enumerate(vertices):
            j = int(np.argmin(((points - v) ** 2).sum(axis=1)))
            out[i] = colors[j]
        return out


def run_mesh(dense: DenseResult, workspace: Path, settings: Settings,
             progress=None, log=None, cancel=None) -> MeshResult | None:
    t0 = time.time()
    try:
        import open3d as o3d
    except Exception as exc:
        raise RuntimeError("未找到 open3d，无法生成网格。") from exc
    if dense.points is None or len(dense.points) < 800:
        if log:
            log("有效点过少，跳过网格生成，仅输出点云。")
        return None

    pts = np.asarray(dense.points, np.float64)
    cols = np.asarray(dense.colors, np.uint8)
    # 限制 Poisson 输入规模（采样保持空间覆盖）
    max_input = 240_000
    if len(pts) > max_input:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(pts), max_input, replace=False)
        pts = pts[sel]
        cols = cols[sel]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
    bbox = pcd.get_axis_aligned_bounding_box()
    diag = float(np.linalg.norm(bbox.get_extent()))
    if not np.isfinite(diag) or diag <= 0:
        diag = 1.0

    if progress is not None:
        progress(0.10, "准备表面数据")
    mesh = None
    densities = None
    from_tsdf = False
    tsdf_path = getattr(dense, "tsdf_mesh_path", None)
    if tsdf_path:
        try:
            loaded = o3d.io.read_triangle_mesh(str(tsdf_path))
            if len(loaded.triangles) >= 100:
                mesh = loaded
                from_tsdf = True
                if log:
                    log(f"使用 TSDF 融合表面：{len(mesh.vertices):,} 顶点 / "
                        f"{len(mesh.triangles):,} 面")
        except Exception as exc:
            if log:
                log(f"读取 TSDF 网格失败，将改用 Poisson：{exc}")

    if mesh is None:
        if progress is not None:
            progress(0.18, "估计法线")
        radius = dense.voxel_size * 5.0 if dense.voxel_size > 0 else diag * 0.01
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=42))
        try:
            pcd.orient_normals_consistent_tangent_plane(24)
        except Exception:
            pcd.orient_normals_towards_camera_location(np.asarray(dense.points, np.float64).mean(0))
        if log:
            log(f"网格输入：{len(pcd.points):,} 点，法线半径 {radius:.4g}")

        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        if progress is not None:
            progress(0.28, "Poisson 表面重建")
        try:
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=int(settings.mesh_depth), scale=1.08, linear_fit=True,
                n_threads=8)
        except Exception as exc:
            if log:
                log(f"Poisson 失败：{exc}，尝试 Ball Pivoting…")

        if mesh is None or len(mesh.triangles) < 100:
            if log:
                log("回退到 Ball Pivoting 表面重建")
            try:
                radii = [dense.voxel_size * f for f in (2.0, 4.0, 8.0) if dense.voxel_size > 0]
                mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                    pcd, o3d.utility.DoubleVector(radii))
            except Exception as exc:
                if log:
                    log(f"Ball Pivoting 也失败：{exc}")
                return None

    if mesh is None or len(mesh.triangles) < 100:
        return None

    if densities is not None and len(densities) > 0:
        d = np.asarray(densities, np.float64)
        if log:
            log("按 Poisson 密度裁剪低置信表面 (3%)")
        trim = np.percentile(d, 3.0)
        mesh.remove_vertices_by_mask(d < trim)
    # 适当裁掉包围盒外的气泡面
    if not from_tsdf:
        try:
            crop_box = bbox.scale(1.06, bbox.get_center())
            mesh = mesh.crop(crop_box)
        except Exception:
            pass
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    try:
        mesh.remove_non_manifold_edges()
    except Exception:
        pass
    if len(mesh.triangles) == 0:
        return None

    # 保留主要连通块（去掉零散气泡）
    try:
        labels, counts, _ = mesh.cluster_connected_triangles()
        labels = np.asarray(labels)
        counts = np.asarray(counts)
        if len(counts) > 1:
            keep = np.where(counts >= max(200, counts.max() * 0.015))[0]
            mask = np.isin(labels, keep)
            mesh.remove_triangles_by_mask(~mask)
            mesh.remove_unreferenced_vertices()
    except Exception:
        pass

    if progress is not None:
        progress(0.68, "网格简化与颜色回填")
    target = int(settings.max_mesh_faces)
    if len(mesh.triangles) > target:
        if log:
            log(f"网格 {len(mesh.triangles):,} 面 > {target:,}，执行 QEM 简化")
        try:
            mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target)
        except Exception:
            pass
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    if len(mesh.triangles) < 100:
        return None

    verts = np.asarray(mesh.vertices, np.float64)
    tris = np.asarray(mesh.triangles, np.int32)
    vcols = None
    if from_tsdf and mesh.has_vertex_colors():
        try:
            c = np.asarray(mesh.vertex_colors, np.float64)
            if len(c) == len(verts) and np.isfinite(c).all():
                vcols = np.clip(c * 255.0, 0, 255).astype(np.uint8)
        except Exception:
            vcols = None
    if vcols is None:
        vcols = _nearest_colors(verts, np.asarray(dense.points, np.float64),
                                np.asarray(dense.colors, np.uint8))
    mesh.vertex_colors = o3d.utility.Vector3dVector(vcols.astype(np.float64) / 255.0)
    mesh.compute_vertex_normals()
    normals = np.asarray(mesh.vertex_normals, np.float64).astype(np.float32)

    ply = workspace / "model_mesh.ply"
    o3d.io.write_triangle_mesh(str(ply), mesh, write_ascii=False,
                              write_vertex_normals=True, write_vertex_colors=True,
                              compressed=False)
    obj = workspace / "model.obj"
    _write_obj(obj, verts, tris, vcols)

    if progress is not None:
        progress(1.0, "网格完成")
    elapsed = time.time() - t0
    meta = {
        "vertices": int(len(verts)), "faces": int(len(tris)),
        "poisson_depth": int(settings.mesh_depth), "elapsed_sec": elapsed,
        "input_points": int(len(pcd.points)),
    }
    (workspace / "mesh_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if log:
        log(f"网格完成：{len(verts):,} 顶点 / {len(tris):,} 面，耗时 {elapsed:.1f}s -> {ply.name}")
    return MeshResult(vertices=verts.astype(np.float32), triangles=tris,
                      colors=vcols, normals=normals,
                      ply_path=ply, obj_path=obj, face_count=int(len(tris)),
                      elapsed=float(elapsed))


def _write_obj(path: Path, verts: np.ndarray, tris: np.ndarray, cols: np.ndarray) -> None:
    """写带顶点颜色的 OBJ（MeshLab / CloudCompare / Blender 均支持扩展）。"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Orbit3D reconstruction\n")
        f.write("# vertex colors are stored as extended RGB after XYZ\n")
        for v, c in zip(verts, cols):
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} "
                    f"{c[0] / 255:.4f} {c[1] / 255:.4f} {c[2] / 255:.4f}\n")
        for t in tris:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
