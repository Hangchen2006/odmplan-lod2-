# -*- coding: utf-8 -*-
"""CPU 多视图立体（plane-sweep + 由粗到细深度细化 + 多视图融合）。

不依赖 CUDA：对每个参考视角，在逆深度平面上把邻居视图 warp 过来，
计算截断光度代价，盒式聚合后取最优深度，再在最优点附近细化。
深度图反投影为带颜色点云，最后用 Open3D 做体素融合和统计去噪。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .config import DenseResult, SfMResult, Settings
from .gpu_utils import probe_gpu


# ------------------------------------------------------------------ 基础工具
def _as_rgb(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _distortion(cam) -> np.ndarray:
    p = list(cam.params)
    name = cam.model_name
    if name in ("SIMPLE_PINHOLE", "PINHOLE"):
        return np.zeros(5, np.float64)
    if name == "SIMPLE_RADIAL":
        return np.array([p[3], 0, 0, 0, 0], np.float64)
    if name == "RADIAL":
        return np.array([p[3], p[4], 0, 0, 0], np.float64)
    if name in ("OPENCV", "FULL_OPENCV"):
        return np.array([p[4], p[5], p[6], p[7], 0], np.float64)
    return np.zeros(5, np.float64)


def _bilinear(img: np.ndarray, uv: np.ndarray, ok: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x = np.clip(uv[:, 0], 0, w - 1.001)
    y = np.clip(uv[:, 1], 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return np.where(ok, top * (1 - fy) + bot * fy, 0.0).astype(np.float32)


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """分离式均值滤波，对 (K,H,W) 逐层处理。"""
    if r <= 0:
        return a
    for axis in (1, 2):
        c = np.cumsum(a, axis=axis, dtype=np.float32)
        pad = list(a.shape)
        pad[axis] = 1
        c = np.concatenate([np.zeros(pad, np.float32), c], axis=axis)
        n = a.shape[axis]
        lo = np.clip(np.arange(n) - r, 0, n)
        hi = np.clip(np.arange(n) + r + 1, 0, n)
        shape = [1, 1, 1]
        shape[axis] = n
        a = (np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)) / (hi - lo).reshape(shape)
    return a


def _rot_align_up(up: np.ndarray) -> np.ndarray:
    up = np.asarray(up, np.float64)
    n = np.linalg.norm(up)
    if n < 1e-8:
        return np.eye(3)
    up = up / n
    tgt = np.array([0.0, 1.0, 0.0])
    v = np.cross(up, tgt)
    c = float(np.dot(up, tgt))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


# ------------------------------------------------------------------ 主流程
def _fuse_tsdf(o3d, depth_cache, rgb_imgs, K, W, H, raw_pts, raw_cols,
               R_up, workspace: Path, settings: Settings, log=None,
               camera_span: float = 0.0) -> Path | None:
    """把多视角深度图融合为 TSDF 表面（Open3D ScalableTSDFVolume）。"""
    if len(depth_cache) < 3 or len(raw_pts) < 1000:
        return None
    diag = float(np.linalg.norm(np.percentile(raw_pts, 98, axis=0) -
                                np.percentile(raw_pts, 2, axis=0)))
    if not np.isfinite(diag) or diag <= 0:
        return None
    # 体素尺寸以相机轨迹尺度为准，避免离群点把体素撑得过大
    span_basis = camera_span if camera_span > 0 else diag
    voxel = max(span_basis / 300.0, 1e-5)
    all_depths = [d[m] for (_r, _t, d, m) in depth_cache.values() if np.any(m)]
    if not all_depths:
        return None
    depth_trunc = float(np.percentile(np.concatenate(all_depths), 99.5) * 1.15)
    if log:
        log(f"TSDF 融合：{len(depth_cache)} 视角，体素 {voxel:.4g}，"
            f"depth_trunc {depth_trunc:.3g}")
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel,
        sdf_trunc=voxel * 4.0,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    for i, (Rr, tr, depth, valid) in depth_cache.items():
        depth_img = np.where(valid, depth, 0.0).astype(np.float32)
        color = np.ascontiguousarray(rgb_imgs[i])
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color),
            o3d.geometry.Image(depth_img),
            depth_scale=1.0,
            depth_trunc=max(depth_trunc, float(np.max(depth_img)) * 1.1),
            convert_rgb_to_intensity=False,
        )
        extrinsic = np.eye(4, dtype=np.float64)
        extrinsic[:3, :3] = Rr
        extrinsic[:3, 3] = tr
        volume.integrate(rgbd, intrinsic, extrinsic)
    mesh = volume.extract_triangle_mesh()
    if log:
        log(f"TSDF 提取：{len(mesh.vertices):,} 顶点 / {len(mesh.triangles):,} 面")
    if len(mesh.triangles) < 500:
        return None
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > settings.max_mesh_faces * 2:
        try:
            mesh = mesh.simplify_quadric_decimation(
                target_number_of_triangles=settings.max_mesh_faces * 2)
        except Exception:
            pass
    V = np.asarray(mesh.vertices, np.float64)
    if len(V):
        mesh.vertices = o3d.utility.Vector3dVector(V @ R_up.T)
    if not mesh.has_vertex_colors():
        try:
            from scipy.spatial import cKDTree
            _, idx = cKDTree(raw_pts).query(V, k=1, workers=-1)
            mesh.vertex_colors = o3d.utility.Vector3dVector(
                raw_cols[np.asarray(idx, dtype=np.int64)].astype(np.float64) / 255.0)
        except Exception:
            pass
    mesh.compute_vertex_normals()
    path = Path(workspace) / "tsdf_mesh.ply"
    o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False,
                              write_vertex_normals=True, write_vertex_colors=True,
                              compressed=False)
    if log:
        log(f"TSDF 表面：{len(mesh.vertices):,} 顶点 / {len(mesh.triangles):,} 面，"
            f"体素 {voxel:.4g}")
    return path


def run_dense(sfm: SfMResult, frame_dir: Path, workspace: Path, settings: Settings,
              progress=None, log=None, cancel=None) -> DenseResult:
    t_start = time.time()
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        import open3d as o3d
    except Exception as exc:
        raise RuntimeError("未找到 open3d，无法执行稠密融合。") from exc

    recon = sfm.reconstruction
    images = sorted(recon.images.values(), key=lambda im: im.name)
    image_index = {im.image_id: i for i, im in enumerate(images)}
    if len(images) < 6:
        raise RuntimeError("注册帧不足，无法稠密重建。")

    cam0 = recon.cameras[images[0].camera_id]
    max_side = max(cam0.width, cam0.height)
    scale = min(1.0, float(settings.dense_max_side) / max(1, max_side))
    W = max(64, int(round(cam0.width * scale)))
    H = max(64, int(round(cam0.height * scale)))
    K0 = np.asarray(cam0.calibration_matrix(), np.float64)
    dist = _distortion(cam0)
    Kinv = np.linalg.inv(np.array([[K0[0, 0] * scale, 0, K0[0, 2] * scale],
                                   [0, K0[1, 1] * scale, K0[1, 2] * scale],
                                   [0, 0, 1.0]]))
    K = np.linalg.inv(Kinv)

    # 读取并去畸变；统一工作分辨率
    rgb_imgs, grays = [], []
    for k, im in enumerate(images):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        rgb = _as_rgb(Path(frame_dir) / im.name)
        if rgb is None:
            raise RuntimeError(f"无法读取图像：{im.name}")
        rgb = cv2.undistort(rgb, K0, dist, None, K0)
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        rgb_imgs.append(rgb)
        grays.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0)
        if progress is not None and k % 6 == 0:
            progress(0.04 + 0.12 * (k + 1) / len(images), "载入并去畸变图像")
    grays_np = np.stack(grays)
    rgb_np = np.stack(rgb_imgs)
    if log:
        log(f"稠密阶段工作分辨率 {W}×{H}，相机模型 {cam0.model_name}，"
            f"去畸变系数 {np.round(dist[:2], 5).tolist()}")

    # CUDA 平面扫描：将灰度图和代价体放到 GPU；失败时随时回退到 CPU。
    use_gpu = False
    grays_t = None
    torch = None
    F = None
    gpu_info = probe_gpu()
    if settings.use_gpu and gpu_info.available:
        try:
            import torch as _torch
            import torch.nn.functional as _F
            torch, F = _torch, _F
            grays_t = torch.from_numpy(grays_np).to(device="cuda", dtype=torch.float32)
            use_gpu = True
            if log:
                log(f"GPU MVS 已启用：{gpu_info.short_name} "
                    f"({gpu_info.total_memory_gb} GB, CUDA {gpu_info.cuda_version})")
        except Exception as exc:
            use_gpu = False
            grays_t = None
            if log:
                log(f"GPU MVS 初始化失败，回退 CPU：{exc}")
    elif log:
        if settings.use_gpu:
            log(f"未启用 GPU MVS：{gpu_info.reason or '无可用 CUDA'}；使用 CPU")
        else:
            log("GPU MVS 已在界面关闭；使用 CPU")

    poses, centers, cams = [], [], []
    for im in images:
        pose = im.cam_from_world()
        R = np.asarray(pose.rotation.matrix(), np.float64)
        t = np.asarray(pose.translation, np.float64)
        poses.append((R, t))
        centers.append(-R.T @ t)
        c = recon.cameras[im.camera_id]
        cams.append({
            "name": im.name, "R": R.tolist(), "t": t.tolist(),
            "center": (-R.T @ t).tolist(), "K": K.tolist(),
            "width": W, "height": H,
            "forward": (R.T @ np.array([0.0, 0.0, 1.0])).tolist(),
            "up": (R.T @ np.array([0.0, -1.0, 0.0])).tolist(),
            "right": (R.T @ np.array([1.0, 0.0, 0.0])).tolist(),
        })
    centers = np.asarray(centers)
    camera_span = float(np.linalg.norm(centers.max(0) - centers.min(0)))
    if camera_span < 1e-8:
        camera_span = 1.0

    # 每帧可见稀疏点的深度统计（用于确定扫描范围）
    pts_all = np.asarray([p.xyz for p in recon.points3D.values()], np.float64)
    obs = {im.image_id: [] for im in images}
    for pid, p in recon.points3D.items():
        for el in p.track.elements:
            if el.image_id in obs:
                obs[el.image_id].append(pid)
    point_ids = list(recon.points3D.keys())
    pid_to_idx = {pid: i for i, pid in enumerate(point_ids)}
    scene_pts = np.asarray([p.xyz for p in recon.points3D.values()], np.float64)

    # 航空影像：用 RTK 对齐后的地面高度限制扫描深度，避免把远处背景
    # 当成建筑立面，出现大面积径向“鬼影”。
    ground_z = 0.0
    aerial_height = 0.0
    if settings.aerial and len(scene_pts):
        ground_z = float(np.percentile(scene_pts[:, 2], 2.0))
        aerial_height = float(np.median(centers[:, 2] - ground_z))
        if log:
            log(f"航空深度约束：地面 z={ground_z:.2f}m，"
                f"平均航高 {aerial_height:.1f}m，扫描上限约 {1.65 * aerial_height:.0f}m")

    def depth_range(i: int):
        R, t = poses[i]
        ids = obs.get(images[i].image_id, [])
        if len(ids) >= 12:
            inds = [pid_to_idx[x] for x in ids if x in pid_to_idx]
            P = scene_pts[inds] @ R.T + t
            z = P[:, 2]
            z = z[(z > 1e-7) & np.isfinite(z)]
        else:
            z = np.array([])
        if len(z) >= 8:
            lo, hi = np.percentile(z, [2.0, 96.0])
            med = float(np.median(z))
            hi = min(float(hi), med * 12.0)
            lo = max(float(lo) * 0.8, med * 0.02)
            if settings.aerial and aerial_height > 1.0:
                # 相机到地面的距离约 aerial_height；45° 倾斜时地面最远约 1.4H。
                lo = max(lo, 0.25 * aerial_height)
                hi = min(hi, 1.65 * aerial_height)
            if hi <= lo * 1.05:
                hi = lo * 4.0
            return lo, hi
        d = np.linalg.norm(centers - centers[i], axis=1)
        d = d[d > 1e-7]
        near = float(np.percentile(d, 25)) if len(d) else camera_span * 0.2
        return max(near * 0.35, 1e-4), max(camera_span * 1.8, near * 4.0)

    # 参考视角：均匀覆盖整个视频
    n_all = len(images)
    n_ref = int(min(settings.dense_max_views, n_all))
    ref_idx = np.linspace(0, n_all - 1, n_ref).round().astype(int).tolist()
    ref_idx = sorted(set(ref_idx))
    if log:
        log(f"稠密平面扫描：{len(ref_idx)} 个参考视角，"
            f"{settings.dense_depth_planes}+{settings.dense_refine_planes} 层逆深度")

    up = np.asarray(sfm.up_vector, np.float64)
    R_up = _rot_align_up(up)

    # 纹理掩膜：Sobel 梯度，低纹理区域不产生可靠深度
    texture = []
    for g in grays:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.boxFilter(np.sqrt(gx * gx + gy * gy), -1, (5, 5))
        texture.append(mag > 0.0045)
    texture = np.stack(texture)

    def neighbors_for(i: int) -> list[int]:
        med = np.median(depth_range(i))
        cand = []
        for lag in range(1, min(10, n_all)):
            for j in (i - lag, i + lag):
                if not (0 <= j < n_all) or j == i:
                    continue
                base = float(np.linalg.norm(centers[j] - centers[i]))
                if base < max(camera_span * 1e-4, 1e-9):
                    continue
                ratio = base / max(med, 1e-9)
                if ratio < 0.015:
                    continue
                shared = len(set(obs.get(images[i].image_id, [])) &
                             set(obs.get(images[j].image_id, [])))
                # 基线/深度比在 3%~60% 较理想；同时偏好共视点多
                score = min(ratio / 0.08, 1.0) * min(shared / 40.0, 1.0)
                cand.append((score, -abs(j - i), j))
        cand.sort(reverse=True)
        chosen = []
        for _, _, j in cand:
            if j not in chosen:
                chosen.append(j)
            if len(chosen) >= settings.dense_neighbors:
                break
        if not chosen:
            order = np.argsort(np.linalg.norm(centers - centers[i], axis=1))
            chosen = [int(j) for j in order[1:1 + settings.dense_neighbors]]
        return chosen

    all_pts, all_cols = [], []
    depth_stats = []
    depth_cache = {}
    pts_by_view, cols_by_view, view_ids = [], [], []
    t_dense = time.time()
    for ri, i in enumerate(ref_idx):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("用户取消")
        Rr, tr = poses[i]
        dmin, dmax = depth_range(i)
        nb = neighbors_for(i)
        if not nb:
            continue
        us, vs = np.meshgrid(np.arange(W), np.arange(H))
        uv = np.stack([us.ravel(), vs.ravel()], 1).astype(np.float64)
        rays = uv @ Kinv[:, :2].T + Kinv[:, 2][None, :]
        warps = []
        for j in nb:
            Rn, tn = poses[j]
            A = Rn @ Rr.T
            b = tn - A @ tr
            warps.append((j, b, rays @ A.T))
        N = rays.shape[0]
        ref = grays[i].ravel()

        def costs(depths: np.ndarray):
            per_pixel = depths.ndim > 1
            nK = depths.shape[1] if per_pixel else depths.shape[0]
            cost = np.zeros((nK, N), np.float32)
            nvalid = np.zeros((nK, N), np.float32)
            for (nimg, b, Ar) in warps:
                nb_img = grays[nimg]
                for di in range(nK):
                    Xn = (depths[:, di][:, None] if per_pixel else depths[di]) * Ar + b
                    z = Xn[:, 2]
                    ok = z > 1e-7
                    zz = np.where(ok, z, 1.0)
                    un = (Xn[:, 0] / zz) * K[0, 0] + K[0, 2]
                    vn = (Xn[:, 1] / zz) * K[1, 1] + K[1, 2]
                    ok &= (un >= 0) & (un < W - 1) & (vn >= 0) & (vn < H - 1)
                    samp = _bilinear(nb_img, np.stack([un, vn], 1), ok)
                    diff = np.minimum(np.abs(ref - samp), 0.25)
                    cost[di] += np.where(ok, diff, 0.0)
                    nvalid[di] += ok
            cost /= np.maximum(nvalid, 1.0)
            cost[nvalid == 0] = 0.0
            return cost, nvalid

        def costs_gpu_tensor(depths: np.ndarray):
            """同一代价体的 CUDA 版本，按深度层分块控制显存。"""
            per_pixel = depths.ndim > 1
            depths = np.ascontiguousarray(depths, dtype=np.float32)
            dt = torch.as_tensor(depths, dtype=torch.float32, device="cuda")
            if per_pixel:
                D = dt.permute(1, 0)                     # (K, N)
            else:
                D = dt[:, None].expand(-1, N)            # (K, N)
            nK = D.shape[0]
            cost = torch.zeros((nK, N), dtype=torch.float32, device="cuda")
            nvalid = torch.zeros((nK, N), dtype=torch.float32, device="cuda")
            ref_t = grays_t[i].reshape(-1)
            chunk = max(1, int(settings.gpu_batch_depths))
            for (nimg, b, Ar) in warps:
                Ar_t = torch.as_tensor(np.ascontiguousarray(Ar), dtype=torch.float32, device="cuda")
                b_t = torch.as_tensor(np.ascontiguousarray(b), dtype=torch.float32, device="cuda")
                nb = grays_t[nimg].view(1, 1, H, W)
                for c0 in range(0, nK, chunk):
                    c1 = min(nK, c0 + chunk)
                    Dc = D[c0:c1]                        # (c, N)
                    X = Dc[:, :, None] * Ar_t[None, :, :] + b_t[None, None, :]
                    z = X[..., 2]
                    ok = z > 1e-7
                    zz = torch.where(ok, z, torch.ones_like(z))
                    u = (X[..., 0] / zz) * K[0, 0] + K[0, 2]
                    v = (X[..., 1] / zz) * K[1, 1] + K[1, 2]
                    ok = ok & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
                    gx = 2.0 * u / max(1, W - 1) - 1.0
                    gy = 2.0 * v / max(1, H - 1) - 1.0
                    grid = torch.stack([gx, gy], dim=-1)
                    grid = torch.where(ok.unsqueeze(-1), grid,
                                       torch.full_like(grid, -2.0)).unsqueeze(2)
                    nb_c = nb.expand(c1 - c0, 1, H, W).contiguous()
                    samp = F.grid_sample(nb_c, grid, mode="bilinear",
                                         padding_mode="zeros", align_corners=True)
                    samp = samp.squeeze(1).squeeze(-1)   # (c, N)
                    diff = (ref_t[None, :] - samp).abs().clamp(max=0.25)
                    cost[c0:c1] += torch.where(ok, diff, torch.zeros_like(diff))
                    nvalid[c0:c1] += ok.to(torch.float32)
            cost = cost / nvalid.clamp(min=1.0)
            return cost, nvalid

        def best_depth_gpu(depths: np.ndarray, per_pixel: bool, ratio_np=None):
            """在 GPU 上完成盒式聚合、覆盖率门限、argmin 和亚像素细化。"""
            cost, nvalid = costs_gpu_tensor(depths)      # (K,N) tensors
            K = cost.shape[0]
            cost_vol = F.avg_pool2d(cost.view(1, K, H, W), kernel_size=5,
                                    stride=1, padding=2).view(K, N)
            valid = (nvalid >= 2).to(torch.float32).view(1, K, H, W)
            cov = F.avg_pool2d(valid, kernel_size=5, stride=1,
                               padding=2).view(K, N)
            cost_vol = torch.where(cov < 0.18,
                                   torch.ones_like(cost_vol), cost_vol)
            best = torch.argmin(cost_vol, dim=0)         # (N,)
            ar = torch.arange(N, device="cuda")
            bc = cost_vol[best, ar]
            cov_b = cov[best, ar]
            nv_b = nvalid[best, ar]
            dt = torch.as_tensor(np.ascontiguousarray(depths), dtype=torch.float32,
                                 device="cuda")
            if per_pixel:
                depth = dt[ar, best]
                if ratio_np is not None:
                    ratio_t = torch.as_tensor(np.ascontiguousarray(ratio_np),
                                              dtype=torch.float32, device="cuda")
                    ok_sub = ((best > 0) & (best < K - 1) & (bc < 0.25))
                    if bool(ok_sub.any()):
                        a = ar[ok_sub]
                        bi = best[ok_sub]
                        c0 = cost_vol[bi - 1, a]
                        c1v = cost_vol[bi, a]
                        c2v = cost_vol[bi + 1, a]
                        den = c0 - 2.0 * c1v + c2v
                        delta = torch.zeros_like(den)
                        good = den > 1e-9
                        delta[good] = 0.5 * (c0[good] - c2v[good]) / den[good]
                        delta = delta.clamp(-0.5, 0.5)
                        depth[ok_sub] = (depth[ok_sub]
                                         * ratio_t[ok_sub].pow(delta))
            else:
                depth = dt[best]
            return (depth.cpu().numpy(), bc.cpu().numpy(),
                    cov_b.cpu().numpy(), nv_b.cpu().numpy())

        def depth1_cpu(depths1: np.ndarray):
            c1, nv1 = costs(depths1)
            valid1 = (nv1 >= 2).astype(np.float32)
            cost_vol1 = _box_mean(c1.reshape(settings.dense_depth_planes, H, W), 2)
            cov1 = _box_mean(valid1.reshape(settings.dense_depth_planes, H, W), 2)
            cost_vol1[cov1 < 0.18] = 1.0
            cost_vol1 = cost_vol1.reshape(settings.dense_depth_planes, N)
            best1 = np.argmin(cost_vol1, axis=0)
            return depths1[best1]

        def depth2_cpu(depths2: np.ndarray):
            c2, nv2 = costs(depths2)
            valid2 = (nv2 >= 2).astype(np.float32)
            cost_vol2 = _box_mean(c2.reshape(settings.dense_refine_planes, H, W), 2)
            cov2 = _box_mean(valid2.reshape(settings.dense_refine_planes, H, W), 2)
            cost_vol2[cov2 < 0.18] = 1.0
            cost_vol2 = cost_vol2.reshape(settings.dense_refine_planes, N)
            best2 = np.argmin(cost_vol2, axis=0)
            ar = np.arange(N)
            bc2 = cost_vol2[best2, ar]
            depth = depths2[ar, best2]
            ok_sub = (best2 > 0) & (best2 < settings.dense_refine_planes - 1) & (bc2 < 0.25)
            if np.any(ok_sub):
                a = ar[ok_sub]
                bi = best2[ok_sub]
                c0 = cost_vol2[bi - 1, a]
                c1v = cost_vol2[bi, a]
                c2v = cost_vol2[bi + 1, a]
                den = c0 - 2 * c1v + c2v
                delta = np.zeros_like(den, dtype=np.float32)
                good = den > 1e-9
                delta[good] = 0.5 * (c0[good] - c2v[good]) / den[good]
                delta = np.clip(delta, -0.5, 0.5)
                depth[a] = depth[a] * ratio[ok_sub] ** delta
            return (depth, bc2,
                    cov2.reshape(settings.dense_refine_planes, N)[best2, ar],
                    nv2.reshape(settings.dense_refine_planes, N)[best2, ar])

        # 第一轮：逆深度均匀采样
        inv = np.linspace(1.0 / dmax, 1.0 / dmin, settings.dense_depth_planes)
        depths1 = (1.0 / inv)[::-1]
        if use_gpu:
            try:
                with torch.inference_mode():
                    d1 = best_depth_gpu(depths1, per_pixel=False)[0]
            except Exception as exc:
                use_gpu = False
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                if log:
                    log(f"GPU 深度聚合失败，回退 CPU：{exc}")
                d1 = depth1_cpu(depths1)
        else:
            d1 = depth1_cpu(depths1)

        # 第二轮：逐像素窄区间几何细分
        lo = np.maximum(d1 * 0.88, dmin)
        hi = np.minimum(d1 * 1.14, dmax)
        ratio = np.maximum(hi / lo, 1.0001)
        t = np.linspace(0.0, 1.0, settings.dense_refine_planes)[None, :]
        depths2 = lo[:, None] * ratio[:, None] ** t
        if use_gpu:
            try:
                with torch.inference_mode():
                    depth, bc2, cov2, nv2 = best_depth_gpu(depths2, per_pixel=True,
                                                           ratio_np=ratio)
            except Exception as exc:
                use_gpu = False
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                if log:
                    log(f"GPU 深度细化失败，回退 CPU：{exc}")
                depth, bc2, cov2, nv2 = depth2_cpu(depths2)
        else:
            depth, bc2, cov2, nv2 = depth2_cpu(depths2)

        # 阈值：绝对门限防止把无纹理区域放进来
        p = float(np.percentile(bc2, 55)) if np.isfinite(bc2).any() else 1.0
        thr = max(0.026, min(settings.dense_cost_threshold, p))
        ok = ((bc2 < thr) & (cov2 > 0.22) & (nv2 >= 2))
        depth_img = depth.reshape(H, W)
        ok &= texture[i].reshape(-1)
        # 去除深度边缘的混合像素
        med = cv2.medianBlur(depth_img.astype(np.float32), 3)
        rel = np.abs(depth_img - med) / np.maximum(med, 1e-7)
        ok &= rel.reshape(-1) < 0.12
        # 只保留前景附近的主要深度簇，抑制远处离群点
        if np.count_nonzero(ok) > 100:
            zz = depth[ok]
            z_med = float(np.median(zz))
            ok &= (depth < max(z_med * 10.0, dmax)) & (depth > z_med * 0.08)
        eroded = cv2.erode(ok.reshape(H, W).astype(np.uint8),
                           np.ones((3, 3), np.uint8)) > 0
        ok &= eroded.reshape(-1)
        ok = ok.reshape(-1)
        ys, xs = np.nonzero(ok.reshape(H, W))
        if len(xs) == 0:
            if log:
                log(f"视图 {i + 1}/{n_all} 无有效深度，跳过")
            continue
        uvi = np.stack([xs, ys], 1).astype(np.float64)
        rays_v = uvi @ Kinv[:, :2].T + Kinv[:, 2][None, :]
        d = depth_img[ys, xs].astype(np.float64)
        Xc = rays_v * d[:, None]
        Xw = (Xc - tr[None, :]) @ Rr  # 相机 -> 世界
        col = rgb_np[i][ys, xs]
        all_pts.append(Xw.astype(np.float32))
        all_cols.append(col.astype(np.uint8))
        pts_by_view.append(Xw.astype(np.float32))
        cols_by_view.append(col.astype(np.uint8))
        view_ids.append(i)
        depth_cache[i] = (Rr, tr, depth_img.astype(np.float32), ok.reshape(H, W))
        depth_stats.append({"view": i, "valid_ratio": float(ok.mean()),
                            "range": [float(dmin), float(dmax)]})
        elapsed = time.time() - t_dense
        eta = elapsed / (ri + 1) * (len(ref_idx) - ri - 1)
        if progress is not None:
            progress(0.18 + 0.68 * (ri + 1) / len(ref_idx),
                     f"稠密深度 {ri + 1}/{len(ref_idx)}（剩余约 {eta:.0f}s）")
        if log and (ri == 0 or (ri + 1) % 4 == 0 or ri == len(ref_idx) - 1):
            log(f"视图 {i + 1:02d}/{n_all}：有效 {int(ok.sum()):,} 像素，"
                f"有效比例 {100 * ok.mean():.0f}%，耗时 {elapsed:.0f}s")

    if not all_pts:
        raise RuntimeError("稠密重建没有得到任何有效点。请尝试更清晰、视差更大的视频。")

    # 多视图深度一致性：把每个反投影点投到其它参考视角的深度图上，
    # 只有至少两个视角的深度吻合时才保留。这是抑制“星芒状”离群点的关键。
    consistency_meta = {"before": int(sum(len(a) for a in pts_by_view))}
    if len(depth_cache) >= 2:
        ref_ids = sorted(depth_cache.keys())
        kept_pts, kept_cols, kept_ids = [], [], []
        for k, i in enumerate(view_ids):
            P = pts_by_view[k].astype(np.float64)
            if not len(P):
                continue
            # 优先检查相机中心较近的视角
            targets = sorted([j for j in ref_ids if j != i],
                             key=lambda j: np.linalg.norm(centers[j] - centers[i]))
            targets = targets[:6]
            tested = np.zeros(len(P), np.int16)
            consistent = np.zeros(len(P), np.int16)
            for j in targets:
                Rj, tj, dj, vj = depth_cache[j]
                Xn = P @ Rj.T + tj
                z = Xn[:, 2]
                front = z > 1e-7
                zz = np.where(front, z, 1.0)
                u = (Xn[:, 0] / zz) * K[0, 0] + K[0, 2]
                v = (Xn[:, 1] / zz) * K[1, 1] + K[1, 2]
                inside = front & (u >= 1) & (u < W - 2) & (v >= 1) & (v < H - 2)
                if not np.any(inside):
                    continue
                ui = np.clip(np.rint(u).astype(np.int32), 0, W - 1)
                vi = np.clip(np.rint(v).astype(np.int32), 0, H - 1)
                visible = inside & vj[vi, ui]
                tested += visible.astype(np.int16)
                dz = dj[vi, ui].astype(np.float64)
                good = visible & (np.abs(z - dz) <= np.maximum(0.025, 0.055 * z))
                consistent += good.astype(np.int16)
            keep = (consistent >= 2) | ((tested <= 1) & (consistent >= 1))
            frac = float(keep.mean()) if len(keep) else 0.0
            if log:
                log(f"  一致性检查 视图 {i + 1:02d}: 保留 {keep.sum():,}/{len(keep):,} "
                    f"({100 * frac:.0f}%)")
            if np.any(keep):
                kept_pts.append(pts_by_view[k][keep])
                kept_cols.append(cols_by_view[k][keep])
                kept_ids.append(i)
        if kept_pts:
            kept_count = int(sum(len(a) for a in kept_pts))
            if kept_count >= 1200:
                all_pts, all_cols = kept_pts, kept_cols
                view_ids = kept_ids
                consistency_meta["kept"] = kept_count
            else:
                consistency_meta["kept"] = int(sum(len(a) for a in all_pts))
                consistency_meta["note"] = "too_few_consistent_points_fallback"
                if log:
                    log("一致性过滤后点数过少，回退到未过滤点云（模型可能较噪）。")
        else:
            consistency_meta["kept"] = int(sum(len(a) for a in all_pts))
            consistency_meta["note"] = "no_consistent_points_fallback"
    if log and "kept" in consistency_meta:
        log(f"多视图一致性：{consistency_meta['before']:,} -> "
            f"{consistency_meta['kept']:,} 点")

    P = np.concatenate(all_pts, 0)
    C = np.concatenate(all_cols, 0)
    if settings.aerial and len(P):
        zmax = ground_z + max(40.0, min(70.0, 0.70 * aerial_height))
        keep = (P[:, 2] >= ground_z - 8.0) & (P[:, 2] <= zmax)
        if keep.sum() > 1000 and keep.mean() < 0.99:
            if log:
                log(f"航空高程过滤：保留 {int(keep.sum()):,}/{len(P):,} 点 "
                    f"(z {ground_z - 8:.1f} .. {zmax:.1f}m)")
            P, C = P[keep], C[keep]
    raw_count = len(P)
    if log:
        log(f"稠密反投影原始点云 {raw_count:,} 点，开始体素融合与去噪")

    if progress is not None:
        progress(0.88, "融合稠密点云与统计去噪")

    # 体素融合，按场景包围盒自适应
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(C.astype(np.float64) / 255.0)
    diag = float(np.linalg.norm(pcd.get_axis_aligned_bounding_box().get_extent()))
    if not np.isfinite(diag) or diag <= 0:
        diag = max(camera_span, 1.0)
    voxel = max(diag / (900.0 if settings.aerial else 650.0), 1e-6)
    pcd = pcd.voxel_down_sample(voxel)
    try:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=2.0)
    except Exception:
        pass
    # 空间连通聚类：去掉与主体分离的“鬼影”点云（常见于弱纹理与反射区域）。
    try:
        labels = np.asarray(pcd.cluster_dbscan(
            eps=max(voxel * 4.0, diag * 0.004), min_points=12, print_progress=False))
        valid = labels >= 0
        if valid.any():
            sizes = np.bincount(labels[valid])
            main_id = int(np.argmax(sizes))
            main_mask = labels == main_id
            main_bbox = pcd.select_by_index(np.where(main_mask)[0]).get_axis_aligned_bounding_box()
            main_bbox = main_bbox.scale(1.35, main_bbox.get_center())
            keep = np.zeros(len(labels), bool)
            for cid, n in enumerate(sizes):
                if n < max(24, sizes[main_id] * 0.006):
                    continue
                idx = np.where(labels == cid)[0]
                cen = np.asarray(pcd.points)[idx].mean(0)
                if main_bbox.get_point_indices_within_bounding_box(
                        o3d.utility.Vector3dVector(cen[None, :])):
                    keep[idx] = True
            if keep.sum() >= 0.25 * len(labels):
                pcd = pcd.select_by_index(np.where(keep)[0])
                if log:
                    log(f"空间聚类保留主体：{int(keep.sum()):,}/{len(labels):,} 点 "
                        f"({len(sizes)} 个连通块)")
    except Exception:
        pass
    # 若点太多，增大体素重采样，保证界面流畅
    if len(pcd.points) > 420_000:
        voxel *= (len(pcd.points) / 300_000.0) ** (1.0 / 3.0)
        pcd = pcd.voxel_down_sample(voxel)
    pts = np.asarray(pcd.points, np.float64)
    cols = np.clip(np.asarray(pcd.colors, np.float64) * 255.0, 0, 255).astype(np.uint8)
    # 统一向上方向（单目重建的重力方向不可观，用相机姿态近似）
    pts = pts @ R_up.T
    cams_aligned = []
    for c in cams:
        cen = R_up @ np.asarray(c["center"], np.float64)
        fwd = R_up @ (np.asarray(c["R"], np.float64).T @ np.array([0, 0, 1.0]))
        upv = R_up @ (np.asarray(c["R"], np.float64).T @ np.array([0, -1.0, 0.0]))
        cams_aligned.append({**c, "center_aligned": cen.tolist(),
                             "forward_aligned": fwd.tolist(),
                             "up_aligned": upv.tolist()})

    dense_ply = workspace / "dense.ply"
    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(pts)
    out_pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(str(dense_ply), out_pcd, write_ascii=False, compressed=False)

    # TSDF 体素融合（实验性）：部分 Open3D 构建上 extract_triangle_mesh 会返回空，
    # 默认关闭；只有显式设置 ORBIT3D_TSDF=1 时才尝试，失败会自动回退 Poisson。
    tsdf_path = None
    if os.environ.get("ORBIT3D_TSDF", "0") == "1":
        if progress is not None:
            progress(0.94, "TSDF 体素融合")
        try:
            tsdf_path = _fuse_tsdf(o3d, depth_cache, rgb_np, K, W, H,
                                   P if len(P) else pts, C if len(C) else cols,
                                   R_up, workspace, settings, log,
                                   camera_span=camera_span)
        except Exception as exc:
            if log:
                log(f"TSDF 融合失败（将改用 Poisson）：{exc}")
            tsdf_path = None

    np.savez_compressed(workspace / "dense.npz",
                        points=pts.astype(np.float32),
                        colors=cols,
                        alignment=R_up.astype(np.float32))
    (workspace / "dense_cameras.json").write_text(
        json.dumps(cams_aligned, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "raw_points": int(raw_count),
        "points": int(len(pts)),
        "voxel_size": float(voxel),
        "views": len(ref_idx),
        "aerial": bool(settings.aerial),
        "ground_z": float(ground_z),
        "aerial_height": float(aerial_height),
        "depth_stats": depth_stats,
        "consistency": consistency_meta,
        "tsdf_mesh": str(tsdf_path) if tsdf_path else None,
        "gpu_used": bool(use_gpu),
        "gpu_name": gpu_info.name if use_gpu else "",
        "elapsed_sec": time.time() - t_start,
    }
    (workspace / "dense_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    # 稀疏点云也转换到同一坐标系，供失败时回退显示
    sparse_pts = scene_pts @ R_up.T if len(scene_pts) else None
    sparse_cols = None
    if len(scene_pts):
        sparse_cols = np.asarray([p.color for p in recon.points3D.values()], np.uint8)
    if progress is not None:
        progress(1.0, "稠密点云完成")
    if log:
        log(f"稠密完成：{len(pts):,} 点，耗时 {time.time() - t_start:.1f}s -> {dense_ply.name}")
    return DenseResult(
        points=pts.astype(np.float32), colors=cols,
        point_count_raw=int(raw_count), point_count=int(len(pts)),
        voxel_size=float(voxel), cameras=cams_aligned,
        sparse_points=sparse_pts.astype(np.float32) if sparse_pts is not None else None,
        sparse_colors=sparse_cols,
        tsdf_mesh_path=tsdf_path,
        elapsed=time.time() - t_start,
        gpu_used=bool(use_gpu),
        gpu_name=gpu_info.name if use_gpu else "",
        up_vector=list(np.asarray(sfm.up_vector, float)),
    )
