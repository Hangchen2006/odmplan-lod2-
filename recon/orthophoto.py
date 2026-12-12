# -*- coding: utf-8 -*-
"""正射影像（ODM ``odm_orthophoto``）与 DSM（ODM ``odm_dem``）。

优先：有 UV+纹理的网格时，用俯视射线 / z-buffer 采样纹理与高程（遮挡正确）。
回退：对稠密点云做俯视 z-buffer 栅格化（每个像素取最高点颜色/高程）。

结果写为带 GeoTIFF 标签的 TIFF（WGS84 线性近似），可用 QGIS / ArcGIS 打开。

坐标约定：点云/网格顶点已旋转到查看器 Y-up；写栅格前先用重力旋转还原到
局部 ENU（x=east, y=north, z=up），与 ``recon.b3dm`` 的处理一致。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .config import MeshResult, RasterResult, Settings

# GeoTIFF 标签
TAG_PIXEL_SCALE = 33550
TAG_TIEPOINT = 33922
TAG_GEOKEY = 34735
TAG_GDAL_NODATA = 42113


def _to_enu(points: np.ndarray, up_vector) -> np.ndarray:
    from .mvs import _rot_align_up
    r_up = _rot_align_up(np.asarray(up_vector, np.float64))
    return np.asarray(points, np.float64) @ r_up


def _mesh_ready(mesh) -> bool:
    if mesh is None:
        return False
    uvs = getattr(mesh, "uvs", None)
    tex = getattr(mesh, "texture_path", None)
    faces = getattr(mesh, "triangles", None)
    verts = getattr(mesh, "vertices", None)
    if uvs is None or faces is None or verts is None or not tex:
        return False
    try:
        if len(verts) < 100 or len(faces) < 100 or len(uvs) != len(verts):
            return False
        return Path(tex).is_file()
    except Exception:
        return False


def _load_texture_rgb(path: Path) -> np.ndarray:
    old = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    finally:
        Image.MAX_IMAGE_PIXELS = old


def _grid_from_bounds(x_lo: float, x_hi: float, y_lo: float, y_hi: float,
                      resolution_m: float, max_pixels: int = 9000):
    width_m = max(float(x_hi - x_lo), 1e-3)
    height_m = max(float(y_hi - y_lo), 1e-3)
    res = max(float(resolution_m), 1e-3)
    if max(width_m, height_m) / res > max_pixels:
        res = max(width_m, height_m) / max_pixels
    W = max(2, int(math.ceil(width_m / res)) + 1)
    H = max(2, int(math.ceil(height_m / res)) + 1)
    return W, H, float(x_lo), float(y_hi), res


def _triangle_abs_nz(verts_enu: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """每个三角形法线与竖直方向夹角的 |nz|（ENU，z 朝上）。"""
    v0 = verts_enu[faces[:, 0]]
    v1 = verts_enu[faces[:, 1]]
    v2 = verts_enu[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    nn = np.linalg.norm(n, axis=1)
    nn = np.maximum(nn, 1e-12)
    return np.abs(n[:, 2] / nn)


def _rasterize_textured_mesh_raycast(
        verts_enu: np.ndarray, faces: np.ndarray, uvs: np.ndarray,
        tex_rgb: np.ndarray, uv_flip: bool,
        W: int, H: int, x_lo: float, y_hi: float, res: float,
        facade_max_tilt_deg: float = 60.0,
        log=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Open3D 俯视射线：命中 → UV 采样；陡立面丢弃 RGB、保留 z。

    返回 rgb, z, z_valid, color_valid, stats, hit_nz
    """
    import open3d as o3d

    verts = np.asarray(verts_enu, np.float64)
    faces = np.asarray(faces, np.int64)
    uvs = np.asarray(uvs, np.float64)
    th, tw = tex_rgb.shape[:2]
    nz = _triangle_abs_nz(verts, faces)
    # 倾角 > facade_max_tilt_deg ⇒ |nz| < cos(tilt)
    nz_min = float(math.cos(math.radians(max(1.0, min(89.0, facade_max_tilt_deg)))))

    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(verts, dtype=o3d.core.Dtype.Float32)
    mesh.triangle.indices = o3d.core.Tensor(faces.astype(np.int32),
                                            dtype=o3d.core.Dtype.Int32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)

    z_max = float(np.percentile(verts[:, 2], 99.9)) + 5.0
    cols = (np.arange(W, dtype=np.float64) + 0.5) * res + x_lo
    rows = y_hi - (np.arange(H, dtype=np.float64) + 0.5) * res
    ee, nn = np.meshgrid(cols, rows)
    origins = np.stack([ee, nn, np.full_like(ee, z_max)], axis=-1).reshape(-1, 3)
    directions = np.zeros_like(origins)
    directions[:, 2] = -1.0
    rays = np.concatenate([origins, directions], axis=1).astype(np.float32)

    zbuf = np.full(W * H, np.nan, np.float32)
    nz_buf = np.full(W * H, np.nan, np.float32)
    rgb = np.zeros((W * H, 3), np.uint8)
    color_ok = np.zeros(W * H, np.bool_)
    n_facade = 0
    n_hit = 0
    chunk = max(50_000, min(400_000, W * H))
    invalid_id = int(o3d.t.geometry.RaycastingScene.INVALID_ID)
    n_faces = int(len(faces))
    for start in range(0, W * H, chunk):
        end = min(W * H, start + chunk)
        ans = scene.cast_rays(o3d.core.Tensor(rays[start:end]))
        tid_u = ans["primitive_ids"].numpy()
        tid = tid_u.astype(np.int64, copy=False)
        hit = (tid != invalid_id) & (tid >= 0) & (tid < n_faces)
        if not np.any(hit):
            continue
        t_hit = ans["t_hit"].numpy().astype(np.float64)
        z_hit = (z_max - t_hit).astype(np.float32)
        uv_b = ans["primitive_uvs"].numpy().astype(np.float64)
        u_b, v_b = uv_b[:, 0], uv_b[:, 1]
        w0, w1, w2 = 1.0 - u_b - v_b, u_b, v_b
        fidx = tid[hit]
        tri = faces[fidx]
        uv0, uv1, uv2 = uvs[tri[:, 0]], uvs[tri[:, 1]], uvs[tri[:, 2]]
        w0h, w1h, w2h = w0[hit], w1[hit], w2[hit]
        uv = (w0h[:, None] * uv0 + w1h[:, None] * uv1 + w2h[:, None] * uv2)
        uu = np.clip(uv[:, 0], 0.0, 1.0)
        vv = 1.0 - uv[:, 1] if uv_flip else uv[:, 1]
        vv = np.clip(vv, 0.0, 1.0)
        ix = np.clip((uu * (tw - 1)).astype(np.int32), 0, tw - 1)
        iy = np.clip((vv * (th - 1)).astype(np.int32), 0, th - 1)
        idx = np.arange(start, end)[hit]
        zbuf[idx] = z_hit[hit]
        nz_buf[idx] = nz[fidx].astype(np.float32)
        n_hit += int(hit.sum())
        roof = nz[fidx] >= nz_min
        n_facade += int((~roof).sum())
        if np.any(roof):
            idx_c = idx[roof]
            rgb[idx_c] = tex_rgb[iy[roof], ix[roof]]
            color_ok[idx_c] = True

    z_valid = np.isfinite(zbuf).reshape(H, W)
    c_valid = color_ok.reshape(H, W)
    stats = {
        "hit_pixels": int(n_hit),
        "facade_pixels": int(n_facade),
        "facade_pixel_ratio": round(float(n_facade) / float(max(1, n_hit)), 4),
        "facade_max_tilt_deg": float(facade_max_tilt_deg),
        "nz_min": round(nz_min, 4),
    }
    if log:
        log(f"网格正射射线：命中 {z_valid.mean() * 100:.1f}% z，"
            f"采色 {c_valid.mean() * 100:.1f}%，"
            f"立面剔除 {stats['facade_pixel_ratio'] * 100:.1f}% "
            f"（倾角>{facade_max_tilt_deg:.0f}°）")
    return (rgb.reshape(H, W, 3), zbuf.reshape(H, W), z_valid, c_valid, stats,
            nz_buf.reshape(H, W))


def _rasterize_textured_mesh_soft(
        verts_enu: np.ndarray, faces: np.ndarray, uvs: np.ndarray,
        tex_rgb: np.ndarray, uv_flip: bool,
        W: int, H: int, x_lo: float, y_hi: float, res: float,
        facade_max_tilt_deg: float = 60.0,
        log=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """纯 NumPy 软光栅回退：z-buffer + UV；陡立面不写 RGB。

    返回 rgb, z, z_valid, color_valid, stats, hit_nz
    """
    verts = np.asarray(verts_enu, np.float64)
    faces = np.asarray(faces, np.int32)
    uvs = np.asarray(uvs, np.float64)
    th, tw = tex_rgb.shape[:2]
    nz = _triangle_abs_nz(verts, faces)
    nz_min = float(math.cos(math.radians(max(1.0, min(89.0, facade_max_tilt_deg)))))
    sx = (verts[:, 0] - x_lo) / res
    sy = (y_hi - verts[:, 1]) / res
    sz = verts[:, 2].astype(np.float32)
    zbuf = np.full((H, W), -np.inf, np.float32)
    nz_map = np.full((H, W), np.nan, np.float32)
    rgb = np.zeros((H, W, 3), np.uint8)
    color_ok = np.zeros((H, W), np.bool_)
    face_id = np.full((H, W), -1, np.int32)
    written = 0
    for ti, tri in enumerate(faces):
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-6:
            continue
        minx = max(0, int(math.floor(min(x0, x1, x2))))
        maxx = min(W - 1, int(math.ceil(max(x0, x1, x2))))
        miny = max(0, int(math.floor(min(y0, y1, y2))))
        maxy = min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue
        xs = np.arange(minx, maxx + 1, dtype=np.float64) + 0.5
        ys = np.arange(miny, maxy + 1, dtype=np.float64) + 0.5
        xx, yy = np.meshgrid(xs, ys)
        w0 = ((x1 - xx) * (y2 - yy) - (x2 - xx) * (y1 - yy)) / area
        w1 = ((x2 - xx) * (y0 - yy) - (x0 - xx) * (y2 - yy)) / area
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if not mask.any():
            continue
        zz = (w0 * z0 + w1 * z1 + w2 * z2).astype(np.float32)
        deeper = mask & (zz > zbuf[miny:maxy + 1, minx:maxx + 1])
        if not deeper.any():
            continue
        zbuf[miny:maxy + 1, minx:maxx + 1][deeper] = zz[deeper]
        nz_map[miny:maxy + 1, minx:maxx + 1][deeper] = np.float32(nz[ti])
        face_id[miny:maxy + 1, minx:maxx + 1][deeper] = ti
        if nz[ti] >= nz_min:
            uu = w0 * uvs[i0, 0] + w1 * uvs[i1, 0] + w2 * uvs[i2, 0]
            vv = w0 * uvs[i0, 1] + w1 * uvs[i1, 1] + w2 * uvs[i2, 1]
            if uv_flip:
                vv = 1.0 - vv
            ix = np.clip((np.clip(uu, 0, 1) * (tw - 1)).astype(np.int32), 0, tw - 1)
            iy = np.clip((np.clip(vv, 0, 1) * (th - 1)).astype(np.int32), 0, th - 1)
            rgb[miny:maxy + 1, minx:maxx + 1][deeper] = tex_rgb[iy[deeper], ix[deeper]]
            color_ok[miny:maxy + 1, minx:maxx + 1][deeper] = True
        else:
            color_ok[miny:maxy + 1, minx:maxx + 1][deeper] = False
            rgb[miny:maxy + 1, minx:maxx + 1][deeper] = 0
        written += 1
    z_valid = np.isfinite(zbuf) & (zbuf > -np.inf)
    zbuf = np.where(z_valid, zbuf, np.nan).astype(np.float32)
    n_hit = int(z_valid.sum())
    n_facade = int((z_valid & ~color_ok).sum())
    stats = {
        "hit_pixels": n_hit,
        "facade_pixels": n_facade,
        "facade_pixel_ratio": round(float(n_facade) / float(max(1, n_hit)), 4),
        "facade_max_tilt_deg": float(facade_max_tilt_deg),
        "nz_min": round(nz_min, 4),
    }
    if log:
        log(f"网格正射软光栅：{written:,}/{len(faces):,} 面，"
            f"z 命中 {z_valid.mean() * 100:.1f}%，采色 {color_ok.mean() * 100:.1f}%，"
            f"立面剔除 {stats['facade_pixel_ratio'] * 100:.1f}%")
    return rgb, zbuf, z_valid, color_ok, stats, nz_map


def _distort_normalized(x, y, model: str, params) -> tuple[np.ndarray, np.ndarray]:
    """归一化相机坐标加上 COLMAP 畸变，得到乘 K 之前的 xd, yd。"""
    model = (model or "").upper()
    params = list(params or [])
    k1 = k2 = p1 = p2 = 0.0
    if model in ("SIMPLE_RADIAL", "RADIAL"):
        if len(params) >= 4:
            k1 = float(params[3])
        if model == "RADIAL" and len(params) >= 5:
            k2 = float(params[4])
    elif model == "OPENCV" and len(params) >= 6:
        k1, k2 = float(params[4]), float(params[5])
        if len(params) >= 8:
            p1, p2 = float(params[6]), float(params[7])
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def _project_world(points, cam, K, width: int, height: int):
    R = np.asarray(cam["R"], np.float64)
    t = np.asarray(cam["t"], np.float64)
    Xc = (R @ np.asarray(points, np.float64).T).T + t
    z = Xc[:, 2]
    ok = z > 1e-4
    x = np.zeros(len(points), np.float64)
    y = np.zeros(len(points), np.float64)
    x[ok] = Xc[ok, 0] / z[ok]
    y[ok] = Xc[ok, 1] / z[ok]
    xd, yd = _distort_normalized(x, y, str(cam.get("model") or ""), cam.get("params"))
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    inside = ok & (u >= 0.0) & (v >= 0.0) & (u < width - 1) & (v < height - 1)
    return u, v, inside


def _load_nadir_image(path: Path, cam: dict, max_side: int = 1600):
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    cam_w = max(int(cam.get("width") or iw), 1)
    cam_h = max(int(cam.get("height") or ih), 1)
    shrink = min(1.0, float(max_side) / float(max(iw, ih)))
    nw = max(2, int(round(iw * shrink)))
    nh = max(2, int(round(ih * shrink)))
    if (nw, nh) != (iw, ih):
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    K = np.asarray(cam["K"], np.float64).copy()
    K[0, :] *= nw / cam_w
    K[1, :] *= nh / cam_h
    return np.asarray(im, np.uint8), K, nw, nh


def _first_hit_near(scene, origin: np.ndarray, points: np.ndarray,
                    eps: float = 0.35) -> np.ndarray:
    """射线第一交点与目标距离差不超过 eps 米。"""
    import open3d as o3d

    delta = np.asarray(points, np.float64) - np.asarray(origin, np.float64)
    dist = np.linalg.norm(delta, axis=1)
    direc = delta / np.maximum(dist[:, None], 1e-6)
    origin = np.asarray(origin, np.float64)
    keep = np.zeros(len(points), np.bool_)
    chunk = 200_000
    for start in range(0, len(points), chunk):
        end = min(len(points), start + chunk)
        origins = np.repeat(origin.reshape(1, 3), end - start, axis=0)
        rays = np.concatenate([origins, direc[start:end]], axis=1).astype(np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = ans["t_hit"].numpy().astype(np.float64)
        keep[start:end] = np.isfinite(t_hit) & (np.abs(t_hit - dist[start:end]) <= eps)
    return keep


def _select_nadir_cameras(cameras, up, scene_center, max_deg: float, limit: int = 16):
    up = np.asarray(up, np.float64)
    n = float(np.linalg.norm(up))
    up = up / n if n > 1e-8 else np.array([0.0, 0.0, 1.0])
    nadir = -up
    min_dot = math.cos(math.radians(max(1.0, min(89.0, max_deg))))
    scene_center = np.asarray(scene_center, np.float64)
    picked = []
    for cam in cameras or []:
        try:
            R = np.asarray(cam["R"], np.float64)
            center = np.asarray(cam["center"], np.float64)
        except Exception:
            continue
        forward = R.T @ np.array([0.0, 0.0, 1.0])
        fn = float(np.linalg.norm(forward))
        if fn < 1e-8:
            continue
        forward = forward / fn
        score = float(np.dot(forward, nadir))
        if score < min_dot:
            continue
        delta = center - scene_center
        horiz = float(np.linalg.norm(delta - np.dot(delta, up) * up))
        angle = math.degrees(math.acos(float(np.clip(score, -1.0, 1.0))))
        picked.append({"cam": cam, "angle": angle, "horiz": horiz, "center": center})
    picked.sort(key=lambda item: item["horiz"])
    return picked[:limit]


def _recolor_steep_from_nadir(rgb, z, z_valid, color_valid, hit_nz,
                              x_lo, y_hi, res, verts_enu, faces, sfm, settings,
                              log=None):
    """陡面 / 屋顶 / 无图集色的像素改从接近正下视的相机采样（近似真正射）。"""
    max_deg = float(getattr(settings, "ortho_nadir_max_deg", 30.0) or 30.0)
    tilt_deg = float(getattr(settings, "ortho_nadir_recolor_tilt_deg", 45.0) or 45.0)
    prefer_nadir = bool(getattr(settings, "ortho_true_prefer_nadir", True))
    roof_tilt = float(getattr(settings, "ortho_true_roof_tilt_deg", 25.0) or 25.0)
    stats = {
        "nadir_cameras": 0,
        "nadir_recolored_pixels": 0,
        "nadir_max_deg": max_deg,
        "nadir_recolor_tilt_deg": tilt_deg,
        "true_ortho_prefer_nadir": prefer_nadir,
        "true_ortho_roof_tilt_deg": roof_tilt,
        "true_ortho_applied": False,
    }
    cameras = list(getattr(sfm, "cameras", None) or [])
    image_dir = getattr(sfm, "image_dir", None)
    if not cameras or not image_dir:
        if log:
            log("正下视选色跳过：无相机或影像目录")
        return rgb, color_valid, stats
    image_dir = Path(image_dir)
    scene_center = np.median(np.asarray(verts_enu, np.float64), axis=0)
    picked = _select_nadir_cameras(
        cameras, getattr(sfm, "up_vector", [0.0, 0.0, 1.0]), scene_center, max_deg,
        limit=24 if prefer_nadir else 16)
    if not picked:
        if log:
            log(f"正下视选色跳过：没有光轴偏离 ≤{max_deg:.0f}° 的相机")
        return rgb, color_valid, stats

    loaded = []
    for item in picked:
        cam = item["cam"]
        path = image_dir / str(cam.get("name") or "")
        if not path.is_file():
            continue
        try:
            image, K, width, height = _load_nadir_image(path, cam)
        except Exception:
            continue
        loaded.append({**item, "image": image, "K": K, "width": width, "height": height})
    stats["nadir_cameras"] = int(len(loaded))
    if not loaded:
        if log:
            log("正下视选色跳过：找不到可用影像")
        return rgb, color_valid, stats

    nz = np.asarray(hit_nz, np.float64)
    slope = np.degrees(np.arccos(np.clip(nz, 0.0, 1.0)))
    # 陡面 / 无色：始终下视；真正射开启时，缓坡屋顶也强制下视采色
    need = np.asarray(z_valid, bool) & (
        (slope > tilt_deg) | (~np.asarray(color_valid, bool)))
    if prefer_nadir:
        need = need | (np.asarray(z_valid, bool) & (slope <= float(roof_tilt)))
        stats["true_ortho_applied"] = True
    rows, cols = np.nonzero(need)
    if len(rows) == 0:
        if log:
            log(f"正下视选色：{len(loaded)} 台相机，无需改色")
        return rgb, color_valid, stats

    pts = np.stack([
        (cols.astype(np.float64) + 0.5) * float(res) + float(x_lo),
        float(y_hi) - (rows.astype(np.float64) + 0.5) * float(res),
        np.asarray(z, np.float64)[rows, cols],
    ], axis=1)
    import open3d as o3d
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(
        np.asarray(verts_enu, np.float32), dtype=o3d.core.Dtype.Float32)
    mesh.triangle.indices = o3d.core.Tensor(
        np.asarray(faces, np.int32), dtype=o3d.core.Dtype.Int32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)

    best_angle = np.full(len(pts), np.inf, np.float64)
    best_dist = np.full(len(pts), np.inf, np.float64)
    best_rgb = np.zeros((len(pts), 3), np.uint8)
    has = np.zeros(len(pts), np.bool_)
    for item in loaded:
        u, v, inside = _project_world(pts, item["cam"], item["K"], item["width"], item["height"])
        if not np.any(inside):
            continue
        idx = np.flatnonzero(inside)
        vis = _first_hit_near(scene, item["center"], pts[idx])
        if not np.any(vis):
            continue
        sel_pts = idx[vis]
        dist = np.linalg.norm(pts[sel_pts] - item["center"], axis=1)
        angle = float(item["angle"])
        better = (angle < best_angle[sel_pts] - 1e-4) | (
            (np.abs(angle - best_angle[sel_pts]) <= 1e-4) & (dist < best_dist[sel_pts]))
        if not np.any(better):
            continue
        chosen = sel_pts[better]
        ui = np.clip(u[chosen].astype(np.int32), 0, item["width"] - 1)
        vi = np.clip(v[chosen].astype(np.int32), 0, item["height"] - 1)
        best_rgb[chosen] = item["image"][vi, ui]
        best_angle[chosen] = angle
        best_dist[chosen] = dist[better]
        has[chosen] = True

    if np.any(has):
        rgb = np.array(rgb, copy=True)
        color_valid = np.array(color_valid, copy=True)
        rgb[rows[has], cols[has]] = best_rgb[has]
        color_valid[rows[has], cols[has]] = True
    stats["nadir_recolored_pixels"] = int(has.sum())
    if log:
        extra = (f"，真正射屋顶≤{roof_tilt:.0f}°" if prefer_nadir else "")
        log(f"正下视选色：{len(loaded)} 台相机（光轴≤{max_deg:.0f}°），"
            f"改色 {stats['nadir_recolored_pixels']} px"
            f"（倾角>{tilt_deg:.0f}°或无图集色{extra}）")
    return rgb, color_valid, stats


def build_rasters_from_mesh(mesh: MeshResult, sfm, settings: Settings,
                            progress=None, log=None) -> dict | None:
    """一次网格光栅，同时得到正射 RGB 与 DSM 高程。

    返回 dict：rgb, z, valid(z), color_valid, facade stats, grid meta
    """
    if not _mesh_ready(mesh):
        return None
    t0 = time.time()
    verts_view = np.asarray(mesh.vertices, np.float64)
    faces = np.asarray(mesh.triangles, np.int32)
    uvs = np.asarray(mesh.uvs, np.float64)
    uv_flip = bool(getattr(mesh, "uv_flip", False))
    enu = _to_enu(verts_view, sfm.up_vector)
    try:
        tex_rgb = _load_texture_rgb(Path(mesh.texture_path))
    except Exception as exc:
        if log:
            log(f"网格纹理读取失败：{exc}")
        return None

    x = enu[:, 0]
    y = enu[:, 1]
    x_lo, x_hi = np.percentile(x, [0.3, 99.7])
    y_lo, y_hi = np.percentile(y, [0.3, 99.7])
    spacing = _mean_spacing(enu)
    requested = max(settings.ortho_resolution_cm / 100.0, 0.005)
    res, spacing, capped = _cap_resolution(enu, requested, factor=0.55)
    if capped and log:
        log(f"网格顶点点距≈{spacing:.2f}m：正射分辨率 {requested * 100:.1f} → "
            f"{res * 100:.1f}cm/px")
    W, H, x_lo, y_hi, res = _grid_from_bounds(x_lo, x_hi, y_lo, y_hi, res)
    if progress:
        progress(0.15, f"网格正射光栅 {W}×{H} @ {res * 100:.1f}cm/px")

    tilt = float(getattr(settings, "ortho_facade_max_tilt_deg", 60.0) or 60.0)
    rgb = z = z_valid = c_valid = hit_nz = None
    stats: dict = {}
    try:
        rgb, z, z_valid, c_valid, stats, hit_nz = _rasterize_textured_mesh_raycast(
            enu, faces, uvs, tex_rgb, uv_flip, W, H, x_lo, y_hi, res,
            facade_max_tilt_deg=tilt, log=log)
    except Exception as exc:
        if log:
            log(f"Open3D 射线正射失败，改用软光栅：{exc}")
        try:
            rgb, z, z_valid, c_valid, stats, hit_nz = _rasterize_textured_mesh_soft(
                enu, faces, uvs, tex_rgb, uv_flip, W, H, x_lo, y_hi, res,
                facade_max_tilt_deg=tilt, log=log)
        except Exception as exc2:
            if log:
                log(f"网格软光栅失败：{exc2}")
            return None
    if z_valid is None or not z_valid.any() or float(z_valid.mean()) < 0.02:
        if log:
            log("网格正射有效像素过少，放弃网格路径")
        return None
    nadir_stats = {
        "nadir_cameras": 0,
        "nadir_recolored_pixels": 0,
        "nadir_max_deg": float(getattr(settings, "ortho_nadir_max_deg", 30.0) or 30.0),
        "nadir_recolor_tilt_deg": float(
            getattr(settings, "ortho_nadir_recolor_tilt_deg", 45.0) or 45.0),
    }
    if progress:
        progress(0.7, "正下视选色")
    try:
        rgb, c_valid, nadir_stats = _recolor_steep_from_nadir(
            rgb, z, z_valid, c_valid, hit_nz, x_lo, y_hi, res, enu, faces,
            sfm, settings, log=log)
    except Exception as exc:
        if log:
            log(f"正下视选色失败，保留图集颜色：{exc}")
    if progress:
        progress(1.0, "网格光栅完成")
    true_ortho = bool(nadir_stats.get("true_ortho_applied")) and int(
        nadir_stats.get("nadir_recolored_pixels") or 0) > 0
    source = "mesh_true_ortho" if true_ortho else "mesh_texture"
    return {
        "rgb": rgb, "z": z, "valid": z_valid, "color_valid": c_valid,
        "W": int(W), "H": int(H), "x_lo": float(x_lo), "y_hi": float(y_hi),
        "res": float(res), "spacing": float(spacing),
        "requested": float(requested), "capped": bool(capped),
        "elapsed": time.time() - t0,
        "source": source,
        "facade_filtered": True,
        "facade_max_tilt_deg": tilt,
        "facade_pixel_ratio": float(stats.get("facade_pixel_ratio") or 0.0),
        "fill_max_gap_m": float(getattr(settings, "ortho_fill_max_gap_m", 1.35) or 1.35),
        "fill_z_jump_m": float(getattr(settings, "ortho_fill_z_jump_m", 1.5) or 1.5),
        **nadir_stats,
    }


def _mean_spacing(points_enu: np.ndarray) -> float:
    """点云在 XY 平面的平均点距（用范围/点数估计，足够指导栅格分辨率）。"""
    x = points_enu[:, 0]
    y = points_enu[:, 1]
    x_lo, x_hi = np.percentile(x, [0.3, 99.7])
    y_lo, y_hi = np.percentile(y, [0.3, 99.7])
    area = max(float((x_hi - x_lo) * (y_hi - y_lo)), 1e-6)
    return float(math.sqrt(area / max(len(points_enu), 1)))


def _cap_resolution(points_enu: np.ndarray, requested_m: float,
                    factor: float) -> tuple[float, float, bool]:
    """ODM 的 GSD 上限思路：栅格不能比点云本身更细。

    稠密点云经体素下采样后点距通常 0.2–0.7 m，直接按 5 cm 栅格化会把
    单点噪声放大成“彩椒”状正射影像。这里按平均点距把分辨率抬到合理值，
    并在报告里记录 requested / actual，保持可追溯。
    """
    spacing = _mean_spacing(points_enu)
    effective = max(float(requested_m), float(factor) * spacing)
    effective = min(effective, 1.0)
    capped = effective > float(requested_m) * 1.05
    return effective, spacing, capped


def _grid(points_enu: np.ndarray, resolution_m: float, max_pixels: int = 9000):
    """按分辨率建立俯视栅格，返回 (W,H,min_e,max_n,res,x_idx,y_idx)。"""
    x = points_enu[:, 0]
    y = points_enu[:, 1]
    # 去掉极端离群点，避免一条长尾把栅格拉爆
    x_lo, x_hi = np.percentile(x, [0.3, 99.7])
    y_lo, y_hi = np.percentile(y, [0.3, 99.7])
    width_m = max(float(x_hi - x_lo), 1e-3)
    height_m = max(float(y_hi - y_lo), 1e-3)
    res = max(float(resolution_m), 1e-3)
    if max(width_m, height_m) / res > max_pixels:
        res = max(width_m, height_m) / max_pixels
    W = max(2, int(math.ceil(width_m / res)) + 1)
    H = max(2, int(math.ceil(height_m / res)) + 1)
    col = np.clip(((x - x_lo) / res).astype(np.int32), 0, W - 1)
    # 影像行从上到下：北在上
    row = np.clip(((y_hi - y) / res).astype(np.int32), 0, H - 1)
    return W, H, float(x_lo), float(y_hi), res, col, row


def _top_surface(pts: np.ndarray, cols: np.ndarray, col: np.ndarray, row: np.ndarray,
                 W: int, H: int):
    """每个栅格取 z 最高的点，返回 (z, rgb, count)。"""
    flat = row.astype(np.int64) * W + col.astype(np.int64)
    order = np.argsort(-pts[:, 2], kind="stable")
    flat_sorted = flat[order]
    _, first = np.unique(flat_sorted, return_index=True)
    tops = order[first]
    z = np.full(W * H, np.nan, np.float32)
    rgb = np.zeros((W * H, 3), np.uint8)
    z[flat[tops]] = pts[tops, 2].astype(np.float32)
    rgb[flat[tops]] = cols[tops, :3]
    counts = np.zeros(W * H, np.int32)
    np.add.at(counts, flat, 1)
    return z.reshape(H, W), rgb.reshape(H, W, 3), counts.reshape(H, W)


def _fill_nearest(values: np.ndarray, valid: np.ndarray, max_gap_px: float = 8.0):
    """用最近有效像素补洞；返回填补结果与保留掩膜。"""
    if not valid.any():
        return values, valid
    from scipy import ndimage
    dist, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    filled = values[iy, ix]
    keep = dist <= float(max_gap_px)
    return filled, keep


def _fill_nearest_rgb(rgb: np.ndarray, valid: np.ndarray):
    if not valid.any():
        return rgb
    from scipy import ndimage
    _, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    return rgb[iy, ix]


def _guided_fill_rgb_z(rgb: np.ndarray, z: np.ndarray, color_valid: np.ndarray,
                       z_valid: np.ndarray, res: float,
                       max_gap_m: float = 1.35, z_jump_m: float = 1.5
                       ) -> tuple[np.ndarray, np.ndarray, dict]:
    """受控补洞：距离限制 + 深度门控，避免屋顶色糊到地面/立面空洞。

    种子像素 = 已采色且有高程。洞像素：近邻种子 +（有 z 时 |dz|≤门控；无 z 仅距离）。
    返回 filled_rgb, alpha_keep, stats
    """
    from scipy import ndimage
    max_gap_px = max(2.0, float(max_gap_m) / max(float(res), 1e-6))
    z_jump = float(max(0.05, z_jump_m))
    src = np.asarray(color_valid, bool) & np.isfinite(z)
    before = float(src.mean()) if src.size else 0.0
    if not src.any():
        # 退化：仅有颜色无 z 时，退回普通距离补洞
        src = np.asarray(color_valid, bool)
        if not src.any():
            return rgb.copy(), src, {"fill_before": 0.0, "fill_after": 0.0,
                                     "fill_max_gap_m": max_gap_m, "fill_z_jump_m": z_jump_m,
                                     "filled_pixels": 0}
        dist, (iy, ix) = ndimage.distance_transform_edt(~src, return_indices=True)
        fill_mask = (~src) & (dist <= max_gap_px)
        out = rgb.copy()
        out[fill_mask] = rgb[iy[fill_mask], ix[fill_mask]]
        keep = src | fill_mask
        return out, keep, {
            "fill_before": round(before, 4),
            "fill_after": round(float(keep.mean()), 4),
            "fill_max_gap_m": float(max_gap_m),
            "fill_z_jump_m": float(z_jump_m),
            "filled_pixels": int(fill_mask.sum()),
        }

    dist, (iy, ix) = ndimage.distance_transform_edt(~src, return_indices=True)
    near = (~src) & (dist <= max_gap_px)
    z_src = z[iy, ix]
    has_z = np.isfinite(z)
    dz_ok = (~has_z) | (np.isfinite(z_src) & (np.abs(z.astype(np.float64) -
                                                z_src.astype(np.float64)) <= z_jump))
    fill_mask = near & dz_ok & np.isfinite(z_src)

    out = rgb.copy()
    out[fill_mask] = rgb[iy[fill_mask], ix[fill_mask]]
    keep = src | fill_mask
    after = float(keep.mean())
    return out, keep, {
        "fill_before": round(before, 4),
        "fill_after": round(after, 4),
        "fill_max_gap_m": float(max_gap_m),
        "fill_z_jump_m": float(z_jump_m),
        "filled_pixels": int(fill_mask.sum()),
    }


def _geokey_directory(projected: bool = False) -> tuple:
    keys = []
    if projected:
        keys += [(1024, 0, 1, 1), (1025, 0, 1, 1), (3072, 0, 1, 32767)]
    else:
        keys += [(1024, 0, 1, 2), (1025, 0, 1, 1), (2048, 0, 1, 4326), (2054, 0, 1, 9102)]
    payload = [1, 1, 0, len(keys)]
    for key in keys:
        payload += list(key)
    return tuple(int(v) for v in payload)


def _geo_tags(lat0: float, lon0: float, res_m: float) -> list[tuple]:
    """局部 ENU -> WGS84 的 GeoTIFF 标签（小范围线性近似，米级精度）。"""
    dlon = res_m / (111320.0 * max(math.cos(math.radians(lat0)), 1e-6))
    dlat = res_m / 110540.0
    return [
        (TAG_PIXEL_SCALE, "d", 3, (dlon, dlat, 0.0)),
        (TAG_TIEPOINT, "d", 6, (0.0, 0.0, 0.0, lon0, lat0, 0.0)),
        (TAG_GEOKEY, "H", len(_geokey_directory()), _geokey_directory()),
    ]


def _write_geotiff(path: Path, data: np.ndarray, geo, res_m: float,
                   nodata: float | None = None, rgb: bool = False) -> None:
    import tifffile
    extratags = []
    if geo and geo.get("origin") and res_m > 0:
        origin = geo["origin"]
        extratags = _geo_tags(float(origin.get("lat", 0.0)), float(origin.get("lon", 0.0)),
                              float(res_m))
    kwargs = dict(compression="deflate", extratags=extratags, metadata=None)
    if rgb:
        kwargs["photometric"] = "rgb"
        if data.ndim == 3 and data.shape[2] == 4:
            kwargs["extrasamples"] = ["unassalpha"]
    if nodata is not None:
        extratags.append((TAG_GDAL_NODATA, "s", len(str(nodata)) + 1,
                          str(nodata).encode("ascii") + b"\x00"))
    tifffile.imwrite(str(path), data, **kwargs)


def _save_preview(path: Path, image: np.ndarray, max_side: int = 1600) -> None:
    im = Image.fromarray(image)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    im.save(path, quality=92)


def _dsm_preview(dsm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """DSM 晕渲+高程配色预览。"""
    z = dsm.astype(np.float32)
    lo = float(np.nanpercentile(z[valid], 2)) if valid.any() else 0.0
    hi = float(np.nanpercentile(z[valid], 98)) if valid.any() else 1.0
    span = max(hi - lo, 1e-3)
    t = np.clip((z - lo) / span, 0.0, 1.0)
    t = np.nan_to_num(t, nan=0.0, posinf=1.0, neginf=0.0)
    # 地形配色：绿 -> 黄 -> 棕 -> 白
    stops = np.array([[0.12, 0.45, 0.22], [0.55, 0.72, 0.32],
                      [0.85, 0.72, 0.42], [0.62, 0.45, 0.30], [0.95, 0.95, 0.95]])
    pos = np.array([0.0, 0.35, 0.65, 0.85, 1.0])
    rgb = np.zeros(t.shape + (3,), np.float32)
    for c in range(3):
        rgb[..., c] = np.interp(t, pos, stops[:, c])
    # 晕渲
    gy, gx = np.gradient(np.where(valid, z, np.nan))
    gy = np.nan_to_num(gy)
    gx = np.nan_to_num(gx)
    normal = np.dstack([-gx * 1.4, -gy * 1.4, np.ones_like(z)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True) + 1e-9
    light = np.array([-0.45, -0.55, 0.70], np.float32)
    light /= np.linalg.norm(light)
    shade = np.clip((normal * light).sum(2), 0.0, 1.0)
    rgb = rgb * (0.72 + 0.40 * shade[..., None])
    out = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out


def _bounds_geo(geo: dict, x_lo: float, y_hi: float, W: int, H: int, res: float,
                requested: float, spacing: float, capped: bool,
                source: str, extra: dict | None = None) -> dict:
    bounds = {
        "east_min": x_lo, "east_max": x_lo + (W - 1) * res,
        "north_min": y_hi - (H - 1) * res, "north_max": y_hi,
        "resolution_m": res, "requested_resolution_m": requested,
        "point_spacing_m": spacing, "resolution_capped": bool(capped),
        "width": int(W), "height": int(H),
        "source": source,
    }
    if extra:
        bounds.update(extra)
    origin = (geo or {}).get("origin") or {}
    if origin:
        lat0 = float(origin.get("lat", 0.0))
        lon0 = float(origin.get("lon", 0.0))
        bounds.update({
            "lon_min": lon0 + bounds["east_min"] / (111320.0 * max(math.cos(math.radians(lat0)), 1e-6)),
            "lon_max": lon0 + bounds["east_max"] / (111320.0 * max(math.cos(math.radians(lat0)), 1e-6)),
            "lat_min": lat0 + bounds["north_min"] / 110540.0,
            "lat_max": lat0 + bounds["north_max"] / 110540.0,
        })
    return bounds


def _write_ortho_from_arrays(rgb, z, valid, sfm, tree, res, requested, spacing,
                             capped, x_lo, y_hi, W, H, source: str,
                             t0: float, progress=None, log=None,
                             median_blur: bool = True,
                             color_valid=None, fill_meta: dict | None = None
                             ) -> RasterResult:
    fill_stats: dict = {}
    if source.startswith("mesh") and color_valid is not None:
        gap_m = float((fill_meta or {}).get("fill_max_gap_m", 1.35))
        jump_m = float((fill_meta or {}).get("fill_z_jump_m", 1.5))
        filled_rgb, keep, fill_stats = _guided_fill_rgb_z(
            rgb, z, color_valid, valid, res, max_gap_m=gap_m, z_jump_m=jump_m)
        if log:
            log(f"网格正射补洞：有效色 {fill_stats['fill_before'] * 100:.1f}% → "
                f"{fill_stats['fill_after'] * 100:.1f}% "
                f"（+{fill_stats['filled_pixels']} px，"
                f"gap≤{gap_m:.2f}m，|dz|≤{jump_m:.2f}m）")
    else:
        filled_rgb = _fill_nearest_rgb(rgb, valid)
        max_gap_px = max(6.0, 0.9 / max(res, 1e-6))
        keep = valid
        if valid.any() and float(valid.mean()) < 0.995:
            _, keep = _fill_nearest(z, valid, max_gap_px=max_gap_px)
            keep = keep | valid
        keep = keep & valid.any()
    alpha = np.where(keep, 255, 0).astype(np.uint8)
    if median_blur:
        try:
            import cv2
            filled_rgb = cv2.medianBlur(filled_rgb, 3 if source.startswith("mesh") else 5)
        except Exception:
            pass
    rgba = np.dstack([filled_rgb, alpha])
    tree.odm_orthophoto.mkdir(parents=True, exist_ok=True)
    tif = tree.odm_orthophoto / "odm_orthophoto.tif"
    png = tree.odm_orthophoto / "odm_orthophoto.png"
    geo = sfm.geo or {}
    _write_geotiff(tif, rgba, geo, res, rgb=True)
    _save_preview(png, rgba[:, :, :3])
    extra = dict(fill_meta or {})
    extra.update(fill_stats)
    if fill_meta:
        extra.setdefault("facade_filtered", fill_meta.get("facade_filtered", True))
        extra.setdefault("facade_max_tilt_deg", fill_meta.get("facade_max_tilt_deg"))
        extra.setdefault("facade_pixel_ratio", fill_meta.get("facade_pixel_ratio"))
    bounds = _bounds_geo(geo, x_lo, y_hi, W, H, res, requested, spacing, capped,
                         source, extra=extra or None)
    (tree.odm_orthophoto / "bounds.json").write_text(
        json.dumps(bounds, ensure_ascii=False, indent=2), encoding="utf-8")
    if log:
        log(f"正射影像（{source}）：{W}×{H}，{res * 100:.1f}cm/px，"
            f"有效像素 {alpha.mean() / 2.55:.0f}% -> {tif.name}")
    if progress:
        progress(1.0, "正射影像完成")
    return RasterResult(image_path=tif, preview_path=png, width=W, height=H,
                        resolution_m=res, bounds=bounds,
                        valid_ratio=float(keep.mean()), elapsed=time.time() - t0)


def _write_dsm_from_arrays(z, valid, sfm, tree, res, requested, spacing, capped,
                           x_lo, y_hi, W, H, source: str, t0: float,
                           progress=None, log=None,
                           smooth: bool = True,
                           fill_max_gap_m: float | None = None,
                           fill_z_jump_m: float | None = None) -> RasterResult:
    if source.startswith("mesh") and fill_max_gap_m is not None:
        from scipy import ndimage
        max_gap_px = max(2.0, float(fill_max_gap_m) / max(float(res), 1e-6))
        _ = fill_z_jump_m  # DSM 空洞通常无 z，仅距离填充；门控留给正射 RGB
        src = valid & np.isfinite(z)
        if src.any():
            dist, (iy, ix) = ndimage.distance_transform_edt(~src, return_indices=True)
            near = (~src) & (dist <= max_gap_px)
            z_src = z[iy, ix]
            fill_mask = near & np.isfinite(z_src)
            # 无自身 z 的洞：只按距离从邻域取高程；有 z 的洞本已 valid
            filled = np.where(src, z, np.nan).astype(np.float32)
            filled[fill_mask] = z_src[fill_mask].astype(np.float32)
            keep = src | fill_mask
        else:
            filled, keep = z, valid
    else:
        max_gap_px = max(6.0, 1.2 / max(res, 1e-6))
        filled, keep = _fill_nearest(z, valid, max_gap_px=max_gap_px)
    keep = keep & valid.any()
    if keep.any() and smooth:
        from scipy import ndimage
        base = np.where(keep, filled, np.nan)
        base = np.where(np.isfinite(base), base, np.nanmedian(base[keep]))
        # 网格 DSM 少椒盐，平滑略轻，保住屋檐
        k = 5 if source.startswith("mesh") else 9
        sig = 0.8 if source.startswith("mesh") else 1.2
        smoothed = ndimage.median_filter(base, size=k)
        smoothed = ndimage.gaussian_filter(smoothed, sigma=sig)
        filled = np.where(keep, smoothed, np.nan)
    out = np.where(keep, filled, -9999.0).astype(np.float32)
    tree.odm_dem.mkdir(parents=True, exist_ok=True)
    tif = tree.odm_dem / "dsm.tif"
    png = tree.odm_dem / "dsm_preview.png"
    geo = sfm.geo or {}
    _write_geotiff(tif, out, geo, res, nodata=-9999.0, rgb=False)
    _save_preview(png, _dsm_preview(out, keep))
    bounds = _bounds_geo(
        geo, x_lo, y_hi, W, H, res, requested, spacing, capped,
        "mesh" if source.startswith("mesh") else source,
        extra={
            "z_min": float(np.nanmin(filled[keep])) if keep.any() else 0.0,
            "z_max": float(np.nanmax(filled[keep])) if keep.any() else 0.0,
        })
    (tree.odm_dem / "bounds.json").write_text(
        json.dumps(bounds, ensure_ascii=False, indent=2), encoding="utf-8")
    if log and keep.any():
        log(f"DSM（{bounds['source']}）：{W}×{H}，{res * 100:.1f}cm/px，高程 "
            f"{bounds['z_min']:.1f}–{bounds['z_max']:.1f}m -> {tif.name}")
    if progress:
        progress(1.0, "DSM 完成")
    return RasterResult(image_path=tif, preview_path=png, width=W, height=H,
                        resolution_m=res, bounds=bounds,
                        valid_ratio=float(keep.mean()), elapsed=time.time() - t0)


def _mesh_fill_meta(bundle: dict) -> dict:
    return {
        "facade_filtered": bool(bundle.get("facade_filtered", True)),
        "facade_max_tilt_deg": bundle.get("facade_max_tilt_deg"),
        "facade_pixel_ratio": bundle.get("facade_pixel_ratio"),
        "fill_max_gap_m": bundle.get("fill_max_gap_m", 1.35),
        "fill_z_jump_m": bundle.get("fill_z_jump_m", 1.5),
        "nadir_cameras": bundle.get("nadir_cameras", 0),
        "nadir_recolored_pixels": bundle.get("nadir_recolored_pixels", 0),
        "nadir_max_deg": bundle.get("nadir_max_deg"),
        "nadir_recolor_tilt_deg": bundle.get("nadir_recolor_tilt_deg"),
        "true_ortho_prefer_nadir": bundle.get("true_ortho_prefer_nadir"),
        "true_ortho_applied": bundle.get("true_ortho_applied"),
    }


def write_rasters_from_mesh_bundle(bundle: dict, sfm, settings: Settings, tree,
                                   progress=None, log=None
                                   ) -> tuple[RasterResult | None, RasterResult | None]:
    """把 ``build_rasters_from_mesh`` 的结果写成正射 + DSM。"""
    if not bundle:
        return None, None
    t0 = time.time()
    rgb, z, valid = bundle["rgb"], bundle["z"], bundle["valid"]
    color_valid = bundle.get("color_valid", valid)
    W, H = bundle["W"], bundle["H"]
    x_lo, y_hi, res = bundle["x_lo"], bundle["y_hi"], bundle["res"]
    dem_req = max(settings.dem_resolution_cm / 100.0, 0.005)
    fill_meta = _mesh_fill_meta(bundle)
    ortho_source = str(bundle.get("source") or "mesh_texture")
    ortho = _write_ortho_from_arrays(
        rgb, z, valid, sfm, tree, res, bundle["requested"], bundle["spacing"],
        bundle["capped"], x_lo, y_hi, W, H, ortho_source, t0,
        progress=lambda f, msg="": progress(f * 0.5, msg) if progress else None,
        log=log, median_blur=True, color_valid=color_valid, fill_meta=fill_meta)
    dsm = _write_dsm_from_arrays(
        z, valid, sfm, tree, res, dem_req, bundle["spacing"], bundle["capped"],
        x_lo, y_hi, W, H, "mesh", t0,
        progress=lambda f, msg="": progress(0.5 + f * 0.5, msg) if progress else None,
        log=log, smooth=True,
        fill_max_gap_m=float(fill_meta.get("fill_max_gap_m", 1.35)),
        fill_z_jump_m=float(fill_meta.get("fill_z_jump_m", 1.5)))
    # 供补飞建议使用（补洞前的几何有效掩膜）
    if ortho is not None:
        setattr(ortho, "_valid_mask", np.asarray(valid, bool))
    return ortho, dsm


def build_orthophoto(points, colors, sfm, settings: Settings, tree,
                     progress=None, log=None, mesh=None) -> RasterResult | None:
    """正射影像：优先纹理网格 z-buffer，失败回退稠密点云。"""
    t0 = time.time()
    if _mesh_ready(mesh):
        try:
            bundle = build_rasters_from_mesh(
                mesh, sfm, settings, progress=progress, log=log)
            if bundle is not None:
                return _write_ortho_from_arrays(
                    bundle["rgb"], bundle["z"], bundle["valid"], sfm, tree,
                    bundle["res"], bundle["requested"], bundle["spacing"],
                    bundle["capped"], bundle["x_lo"], bundle["y_hi"],
                    bundle["W"], bundle["H"], "mesh_texture", t0,
                    progress=progress, log=log,
                    color_valid=bundle.get("color_valid"),
                    fill_meta=_mesh_fill_meta(bundle))
        except Exception as exc:
            if log:
                log(f"网格正射失败，回退点云：{exc}")
    pts = np.asarray(points, np.float64)
    cols = np.asarray(colors, np.uint8)
    if pts is None or len(pts) < 500:
        if log:
            log("点数不足，跳过正射影像生成。")
        return None
    enu = _to_enu(pts, sfm.up_vector)
    requested = max(settings.ortho_resolution_cm / 100.0, 0.005)
    res, spacing, capped = _cap_resolution(enu, requested, factor=0.7)
    if capped and log:
        log(f"点云平均点距 {spacing:.2f}m：正射分辨率 {requested * 100:.1f} → "
            f"{res * 100:.1f}cm/px（避免单点噪声被放大）")
    W, H, x_lo, y_hi, res, col, row = _grid(enu, res)
    if progress:
        progress(0.2, f"正射栅格 {W}×{H} @ {res * 100:.1f}cm/px")
    z, rgb, _counts = _top_surface(enu, cols, col, row, W, H)
    valid = np.isfinite(z)
    return _write_ortho_from_arrays(
        rgb, z, valid, sfm, tree, res, requested, spacing, capped,
        x_lo, y_hi, W, H, "pointcloud", t0, progress=progress, log=log,
        median_blur=True)


def build_dsm(points, sfm, settings: Settings, tree,
              progress=None, log=None, mesh=None) -> RasterResult | None:
    """DSM：优先网格高程 z-buffer，失败回退稠密点云。"""
    t0 = time.time()
    if mesh is not None and getattr(mesh, "vertices", None) is not None \
            and getattr(mesh, "triangles", None) is not None:
        try:
            # 无纹理时仍可用网格几何做 DSM（软光栅只写 z，颜色忽略）
            if _mesh_ready(mesh):
                bundle = build_rasters_from_mesh(
                    mesh, sfm, settings, progress=progress, log=log)
                if bundle is not None:
                    dem_req = max(settings.dem_resolution_cm / 100.0, 0.005)
                    return _write_dsm_from_arrays(
                        bundle["z"], bundle["valid"], sfm, tree, bundle["res"],
                        dem_req, bundle["spacing"], bundle["capped"],
                        bundle["x_lo"], bundle["y_hi"], bundle["W"], bundle["H"],
                        "mesh", t0, progress=progress, log=log)
        except Exception as exc:
            if log:
                log(f"网格 DSM 失败，回退点云：{exc}")
    pts = np.asarray(points, np.float64)
    if pts is None or len(pts) < 500:
        if log:
            log("点数不足，跳过 DSM 生成。")
        return None
    enu = _to_enu(pts, sfm.up_vector)
    requested = max(settings.dem_resolution_cm / 100.0, 0.005)
    res, spacing, capped = _cap_resolution(enu, requested, factor=1.0)
    if capped and log:
        log(f"点云平均点距 {spacing:.2f}m：DSM 分辨率 {requested * 100:.1f} → "
            f"{res * 100:.1f}cm/px（避免过度采样）")
    W, H, x_lo, y_hi, res, col, row = _grid(enu, res)
    if progress:
        progress(0.25, f"DSM 栅格 {W}×{H} @ {res * 100:.1f}cm/px")
    z, _rgb, _counts = _top_surface(enu, np.zeros((len(enu), 3), np.uint8),
                                    col, row, W, H)
    valid = np.isfinite(z)
    return _write_dsm_from_arrays(
        z, valid, sfm, tree, res, requested, spacing, capped,
        x_lo, y_hi, W, H, "pointcloud", t0, progress=progress, log=log)


def hillshade_preview(points, sfm, size: int = 1400) -> np.ndarray | None:
    """点云俯视晕渲图，用于报告首页。"""
    pts = np.asarray(points, np.float64)
    if len(pts) < 500:
        return None
    enu = _to_enu(pts, sfm.up_vector)
    W, H, _x, _y, _res, col, row = _grid(enu, 1.0, max_pixels=size)
    z, _rgb, _c = _top_surface(enu, np.zeros((len(enu), 3), np.uint8), col, row, W, H)
    valid = np.isfinite(z)
    filled, keep = _fill_nearest(z, valid, max_gap_px=8.0)
    img = _dsm_preview(filled, keep)
    return img
