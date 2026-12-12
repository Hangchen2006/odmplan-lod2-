# -*- coding: utf-8 -*-
"""LOD2 按共面墙/屋面分组的正射贴图。

把规则化网格的每个共面组投到最正对、可见覆盖足够的一张照片上，
再把各块打进一张图集并写出顶点 UV。不做多照片混合，以免模糊窗栅。
"""
from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np

# 图集最长边（查看器也会再缩小，但成果需可被 _find_texture 直接加载）
DEFAULT_ATLAS_CAP = 4096
_ANGLE_DEG = 12.0
_PLANE_DIST_M = 0.18
_MIN_FACE_AREA = 1e-4
_PAD_PX = 4


def _log(log, msg: str) -> None:
    if log:
        log(msg)


def _as_faces(faces) -> np.ndarray:
    F = np.asarray(faces, np.int32)
    if F.ndim != 2 or F.shape[1] < 3:
        return np.zeros((0, 3), np.int32)
    return np.ascontiguousarray(F[:, :3])


def face_geometry(vertices, faces):
    """返回面法线、面积、重心。退化面法线为零、面积为零。"""
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    if len(F) == 0:
        empty = np.zeros((0, 3), np.float64)
        return empty, np.zeros((0,), np.float64), empty
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = np.zeros_like(cr)
    good = area > 1e-14
    n[good] = cr[good] / (2.0 * area[good, None])
    c = (v0 + v1 + v2) / 3.0
    return n, area, c


def group_coplanar_faces(vertices, faces, angle_deg: float = _ANGLE_DEG,
                         dist_tol: float = _PLANE_DIST_M,
                         min_area: float = _MIN_FACE_AREA, *,
                         oriented=False) -> list[dict]:
    """按法向夹角 + 平面距离把三角面合成共面组。

    每组含 face_indices、normal（单位、朝外/朝上）、centroid、area、kind
    （wall / roof / other）。平行但偏移的墙面不会被并到一起。
    """
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    n, area, c = face_geometry(V, F)
    n_faces = len(F)
    if n_faces == 0:
        return []

    cos_thresh = math.cos(math.radians(float(angle_deg)))
    labels = np.full(n_faces, -1, np.int32)
    groups: list[dict] = []

    order = np.argsort(-area)
    for i in order:
        if area[i] < min_area or not np.isfinite(n[i]).all() or np.linalg.norm(n[i]) < 0.5:
            continue
        best = -1
        best_abs = 1e9
        for gi, g in enumerate(groups):
            dot = float(np.dot(n[i], g["normal"]))
            if (dot if oriented else abs(dot)) < cos_thresh:
                continue
            # 平面 n·x = d；法向相反仍是同一平面，距离相同
            dist = abs(float(np.dot(g["normal"], c[i]) - g["d"]))
            if dist <= dist_tol and dist < best_abs:
                best = gi
                best_abs = dist
        if best < 0:
            nn = n[i].copy()
            groups.append({
                "face_indices": [int(i)],
                "normal": nn,
                "d": float(np.dot(nn, c[i])),
                "area": float(area[i]),
            })
            labels[i] = len(groups) - 1
        else:
            g = groups[best]
            sign = 1.0 if float(np.dot(n[i], g["normal"])) >= 0.0 else -1.0
            # 面积加权更新法向
            new_n = g["normal"] * g["area"] + sign * n[i] * area[i]
            ln = float(np.linalg.norm(new_n))
            if ln > 1e-12:
                new_n = new_n / ln
            new_area = g["area"] + float(area[i])
            new_d = (g["d"] * g["area"] + float(np.dot(new_n, c[i])) * area[i]) / max(new_area, 1e-12)
            g["normal"] = new_n
            g["d"] = float(new_d)
            g["area"] = new_area
            g["face_indices"].append(int(i))
            labels[i] = best

    # 极小未分组面并到最近平面（放宽阈值）
    loose_cos = math.cos(math.radians(min(25.0, float(angle_deg) * 1.8)))
    for i in range(n_faces):
        if labels[i] >= 0 or area[i] < 1e-10:
            continue
        best, best_abs = -1, 1e9
        for gi, g in enumerate(groups):
            dot = float(np.dot(n[i], g["normal"]))
            if (dot if oriented else abs(dot)) < loose_cos:
                continue
            dist = abs(float(np.dot(g["normal"], c[i]) - g["d"]))
            if dist < best_abs:
                best, best_abs = gi, dist
        if best >= 0 and best_abs <= dist_tol * 2.5:
            groups[best]["face_indices"].append(int(i))
            groups[best]["area"] += float(area[i])
            labels[i] = best

    # 朝向：屋顶朝上（ENU +Z），墙朝远离网格重心
    origin = V.mean(axis=0) if len(V) else np.zeros(3)
    up = np.array([0.0, 0.0, 1.0])
    out = []
    for g in groups:
        idxs = np.asarray(g["face_indices"], np.int32)
        if len(idxs) == 0:
            continue
        nn = np.asarray(g["normal"], np.float64)
        ln = float(np.linalg.norm(nn))
        if ln < 1e-12:
            continue
        nn = nn / ln
        gcent = c[idxs].mean(axis=0) if len(idxs) else origin
        kind = _kind_from_normal(nn, up)
        if kind == "roof":
            if float(np.dot(nn, up)) < 0:
                nn = -nn
        elif not oriented and float(np.dot(nn, gcent - origin)) < 0:
            nn = -nn
        d = float(np.dot(nn, gcent))
        # 用更新后的法向重算 d（面积加权重心在平面上更稳）
        pts = c[idxs]
        d = float(np.dot(nn, (pts * area[idxs, None]).sum(axis=0) / max(area[idxs].sum(), 1e-12)))
        out.append({
            "face_indices": idxs,
            "normal": nn,
            "d": d,
            "centroid": gcent,
            "area": float(area[idxs].sum()),
            "kind": kind,
        })
    out.sort(key=lambda g: -g["area"])
    return out


def _kind_from_normal(n: np.ndarray, up: np.ndarray) -> str:
    c = abs(float(np.dot(n, up) / max(np.linalg.norm(up), 1e-12)))
    if c >= math.cos(math.radians(35.0)):
        return "roof"
    if c <= math.cos(math.radians(65.0)):
        return "wall"
    return "other"


def plane_basis(normal: np.ndarray, kind: str = "wall"
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (n, u, v)。墙面 u 水平、v 向上；屋面 u 朝东、v 朝北。"""
    n = np.asarray(normal, np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0])
    if kind == "roof" or abs(float(np.dot(n, world_up))) > 0.9:
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(n, tmp))) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        u = np.cross(tmp, n)
        u = u / max(np.linalg.norm(u), 1e-12)
        v = np.cross(n, u)
        v = v / max(np.linalg.norm(v), 1e-12)
        # 让 v 更靠近北（+Y）
        if float(v[1]) < 0:
            u, v = -u, -v
        return n, u, v
    u = np.cross(world_up, n)
    lu = float(np.linalg.norm(u))
    if lu < 1e-8:
        u = np.array([1.0, 0.0, 0.0])
    else:
        u = u / lu
    v = np.cross(n, u)
    v = v / max(np.linalg.norm(v), 1e-12)
    if float(np.dot(v, world_up)) < 0:
        u, v = -u, -v
    return n, u, v


def plane_coords(points, origin, u, v) -> np.ndarray:
    p = np.asarray(points, np.float64) - np.asarray(origin, np.float64)
    return np.column_stack((p @ np.asarray(u, np.float64), p @ np.asarray(v, np.float64)))


def _distort_xy(x, y, model: str, params) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP 相机模型的去中心化平面畸变（已是 x/z, y/z）。"""
    model = (model or "SIMPLE_PINHOLE").upper()
    p = [float(v) for v in (params or [])]
    if model in ("SIMPLE_PINHOLE", "PINHOLE"):
        return x, y
    if model == "SIMPLE_RADIAL":
        k = p[3] if len(p) > 3 else 0.0
        r2 = x * x + y * y
        s = 1.0 + k * r2
        return x * s, y * s
    if model == "RADIAL":
        k1 = p[3] if len(p) > 3 else 0.0
        k2 = p[4] if len(p) > 4 else 0.0
        r2 = x * x + y * y
        s = 1.0 + k1 * r2 + k2 * r2 * r2
        return x * s, y * s
    if model in ("OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
        # 只用 k1,k2,p1,p2（OPENCV）；其余高阶忽略
        if model == "PINHOLE":
            return x, y
        # OPENCV params: fx, fy, cx, cy, k1, k2, p1, p2
        if len(p) >= 8:
            k1, k2, p1, p2 = p[4], p[5], p[6], p[7]
        elif len(p) >= 6:
            k1, k2, p1, p2 = p[4], p[5], 0.0, 0.0
        else:
            return x, y
        r2 = x * x + y * y
        s = 1.0 + k1 * r2 + k2 * r2 * r2
        x2 = x * s + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        y2 = y * s + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return x2, y2
    if model == "SIMPLE_RADIAL_FISHEYE":
        k = p[3] if len(p) > 3 else 0.0
        r = np.sqrt(x * x + y * y)
        theta = np.arctan(r)
        t2 = theta * theta
        s = np.ones_like(theta)
        nz = r > 1e-12
        s[nz] = (theta[nz] * (1.0 + k * t2[nz])) / r[nz]
        return x * s, y * s
    return x, y


def _intrinsics(cam: dict) -> tuple[float, float, float, float, int, int]:
    params = [float(v) for v in (cam.get("params") or [])]
    model = str(cam.get("model") or "SIMPLE_PINHOLE").upper()
    w = int(cam.get("width") or 0)
    h = int(cam.get("height") or 0)
    K = cam.get("K")
    if K is not None:
        K = np.asarray(K, np.float64).reshape(3, 3)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        return fx, fy, cx, cy, w, h
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
        f = params[0] if params else 1.0
        cx = params[1] if len(params) > 1 else w * 0.5
        cy = params[2] if len(params) > 2 else h * 0.5
        return f, f, cx, cy, w, h
    if len(params) >= 4:
        return params[0], params[1], params[2], params[3], w, h
    f = params[0] if params else 1.0
    return f, f, w * 0.5, h * 0.5, w, h


def project_points(points, cam: dict):
    """世界点（与 cam 的 R,t 同一坐标系，通常是 ENU）投影到像素。

    返回 u, v, z_cam, valid。像素原点在左上，v 向下，与 PNG 一致。
    """
    X = np.asarray(points, np.float64).reshape(-1, 3)
    R = np.asarray(cam["R"], np.float64).reshape(3, 3)
    t = np.asarray(cam["t"], np.float64).reshape(3)
    Xc = X @ R.T + t
    z = Xc[:, 2]
    valid = z > 1e-6
    z_safe = np.where(valid, z, 1.0)
    x = Xc[:, 0] / z_safe
    y = Xc[:, 1] / z_safe
    x, y = _distort_xy(x, y, str(cam.get("model") or ""), cam.get("params"))
    fx, fy, cx, cy, w, h = _intrinsics(cam)
    u = fx * x + cx
    v = fy * y + cy
    if w <= 0 or h <= 0:
        valid = valid & np.isfinite(u) & np.isfinite(v)
    else:
        valid = valid & np.isfinite(u) & np.isfinite(v)
    return u, v, z, valid


def _imread_rgb(path: Path) -> np.ndarray | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        import cv2
        buf = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))
    except Exception:
        return None


def resolve_image_path(image_dir: Path, name: str) -> Path | None:
    image_dir = Path(image_dir)
    if not name:
        return None
    direct = image_dir / name
    if direct.is_file():
        return direct
    # 大小写不敏感
    want = name.lower()
    try:
        for p in image_dir.iterdir():
            if p.is_file() and p.name.lower() == want:
                return p
    except OSError:
        return None
    return None


def _sample_group_points(vertices, faces, group: dict, n_per_face: int = 3) -> np.ndarray:
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    idxs = np.asarray(group["face_indices"], np.int32)
    pts = []
    for fi in idxs:
        tri = V[F[fi]]
        pts.append(tri.mean(axis=0))
        pts.extend(list(tri))
        # 三个三分之一点
        pts.append(0.5 * (tri[0] + tri[1]))
        pts.append(0.5 * (tri[1] + tri[2]))
        pts.append(0.5 * (tri[2] + tri[0]))
    return np.asarray(pts, np.float64)


def _render_depth(cam: dict, vertices, faces, max_side: int = 480, *,
                  perspective=False) -> tuple[np.ndarray, float]:
    """粗深度图，用于遮挡判断。数值是相机 z。"""
    fx, fy, cx, cy, w0, h0 = _intrinsics(cam)
    if w0 <= 0 or h0 <= 0:
        w0, h0 = 1000, 1000
    scale = min(1.0, float(max_side) / float(max(w0, h0)))
    w = max(2, int(round(w0 * scale)))
    h = max(2, int(round(h0 * scale)))
    depth = np.full((h, w), np.inf, np.float32)
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    u, v, z, ok = project_points(V, cam)
    us, vs = u * scale, v * scale
    for tri in F:
        if not ok[tri].all():
            continue
        ztri = z[tri]
        if np.min(ztri) <= 1e-6:
            continue
        pts = np.column_stack((us[tri], vs[tri]))
        _fill_depth_triangle(depth, pts, ztri, perspective=perspective)
    return depth, scale


def _fill_depth_triangle(depth: np.ndarray, pts: np.ndarray, ztri: np.ndarray, *,
                         perspective=False) -> None:
    h, w = depth.shape
    x = pts[:, 0]
    y = pts[:, 1]
    minx = int(max(0, math.floor(x.min())))
    maxx = int(min(w - 1, math.ceil(x.max())))
    miny = int(max(0, math.floor(y.min())))
    maxy = int(min(h - 1, math.ceil(y.max())))
    if maxx < minx or maxy < miny:
        return
    # 重心坐标
    x0, y0, z0 = x[0], y[0], ztri[0]
    x1, y1, z1 = x[1], y[1], ztri[1]
    x2, y2, z2 = x[2], y[2], ztri[2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-12:
        return
    ys = np.arange(miny, maxy + 1)
    xs = np.arange(minx, maxx + 1)
    XX, YY = np.meshgrid(xs, ys)
    a = ((y1 - y2) * (XX - x2) + (x2 - x1) * (YY - y2)) / denom
    b = ((y2 - y0) * (XX - x2) + (x0 - x2) * (YY - y2)) / denom
    c = 1.0 - a - b
    mask = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
    if not np.any(mask):
        return
    if perspective:
        # Screen-space barycentrics interpolate reciprocal camera depth.
        inv = a / z0 + b / z1 + c / z2
        zz = np.reciprocal(np.maximum(inv, 1e-12)).astype(np.float32)
    else:
        zz = (a * z0 + b * z1 + c * z2).astype(np.float32)
    sl = depth[miny:maxy + 1, minx:maxx + 1]
    upd = mask & (zz < sl)
    sl[upd] = zz[upd]


def _visible_samples(pts, cam, depth: np.ndarray, scale: float,
                     margin: float = 8.0, z_eps: float = 0.12
                     ) -> tuple[np.ndarray, np.ndarray]:
    return _visible_projection(project_points(pts, cam), cam, depth, scale, margin, z_eps)


def _visible_projection(projection, cam, depth, scale, margin=8.0, z_eps=0.12):
    u, v, z, ok = projection
    finite = ok & np.isfinite(u) & np.isfinite(v) & np.isfinite(z)
    _, _, _, _, w, h = _intrinsics(cam)
    in_img = finite & (u >= margin) & (v >= margin) & (u < w - margin) & (v < h - margin)
    vis = in_img.copy()
    if depth is not None and depth.size and np.any(in_img):
        dh, dw = depth.shape
        xs = np.zeros(len(u), np.int32)
        ys = np.zeros(len(v), np.int32)
        xs[in_img] = np.clip(np.round(u[in_img] * scale).astype(np.int32), 0, dw - 1)
        ys[in_img] = np.clip(np.round(v[in_img] * scale).astype(np.int32), 0, dh - 1)
        zbuf = depth[ys, xs]
        vis = vis & (z <= zbuf * 1.02 + z_eps)
    return in_img, vis


def _industrial_wall(group):
    return group.get("kind") == "wall" and "surface_class" in group


def score_cameras(group: dict, vertices, faces, cameras: list[dict],
                  top_k: int = 10, *, occlusion_mesh=None) -> list[tuple[float, int, dict]]:
    """为共面组打分，返回 (score, cam_index, stats) 降序。"""
    pts = _sample_group_points(vertices, faces, group)
    n = np.asarray(group["normal"], np.float64)
    c = np.asarray(group["centroid"], np.float64)
    prelim = []
    for i, cam in enumerate(cameras):
        center = np.asarray(cam.get("center"), np.float64)
        if center.shape != (3,):
            R = np.asarray(cam["R"], np.float64).reshape(3, 3)
            t = np.asarray(cam["t"], np.float64).reshape(3)
            center = -R.T @ t
        vec = center - c
        dist = float(np.linalg.norm(vec))
        if dist < 1e-3:
            continue
        frontal = float(np.dot(vec, n) / dist)
        # A nadir camera can be in front of a wall but see mostly roof at
        # the image margin. Require the optical axis to face the facade too.
        if _industrial_wall(group):
            axis = np.asarray(cam["R"], np.float64).reshape(3, 3)[2]
            if -axis @ n < 0.25 or frontal < 0.30:
                continue
        # 屋面常只有斜视航片（相机仅略高于屋顶），放宽正对阈值
        min_front = 0.05 if group.get("kind") == "roof" else 0.15
        if frontal < min_front:
            continue
        u, v, z, ok = project_points(pts, cam)
        _, _, _, _, w, h = _intrinsics(cam)
        in_img = ok & np.isfinite(u) & np.isfinite(v) & (u >= 4) & (v >= 4) & (u < w - 4) & (v < h - 4)
        cover = float(in_img.mean()) if len(pts) else 0.0
        if cover < 0.05:
            continue
        fx, *_ = _intrinsics(cam)
        ppm = fx / dist * max(frontal, 0.05)
        prelim.append((frontal * (0.5 + 0.5 * cover) * math.log1p(ppm), i, frontal, cover, dist, ppm))
    prelim.sort(key=lambda r: -r[0])
    prelim = prelim[: max(int(top_k), 1)]

    ranked = []
    occlusion_vertices, occlusion_faces = occlusion_mesh or (vertices, faces)
    for _, i, frontal, cover, dist, ppm in prelim:
        cam = cameras[i]
        depth, scale = _render_depth(cam, occlusion_vertices, occlusion_faces,
                                     perspective=_industrial_wall(group))
        in_img, vis = _visible_samples(pts, cam, depth, scale)
        vis_r = float(vis.mean()) if len(pts) else 0.0
        in_r = float(in_img.mean()) if len(pts) else 0.0
        if vis_r < 0.12:
            continue
        score = (0.15 + 0.85 * vis_r) * (0.35 + 0.65 * frontal) * math.log1p(max(ppm, 1.0))
        ranked.append((float(score), i, {
            "frontal": frontal, "visible": vis_r, "in_frame": in_r,
            "dist": dist, "ppm": ppm,
        }))
    ranked.sort(key=lambda r: -r[0])
    return ranked


def _group_frame(vertices, faces, group: dict):
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    n, u, v = plane_basis(group["normal"], group.get("kind") or "wall")
    idxs = np.asarray(group["face_indices"], np.int32)
    verts_i = np.unique(F[idxs].ravel())
    pts = V[verts_i]
    # 原点取平面上投影的最小角
    # 先任意原点（重心在平面上）
    origin = np.asarray(group["centroid"], np.float64)
    origin = origin - n * (float(np.dot(n, origin) - group["d"]))
    st = plane_coords(pts, origin, u, v)
    s0, t0 = float(st[:, 0].min()), float(st[:, 1].min())
    s1, t1 = float(st[:, 0].max()), float(st[:, 1].max())
    origin = origin + s0 * u + t0 * v
    width = max(s1 - s0, 1e-4)
    height = max(t1 - t0, 1e-4)
    return n, u, v, origin, width, height, idxs, verts_i



def split_groups_spatially(groups: list[dict], vertices, faces,
                           max_extent: float = 10.0,
                           max_area: float = 90.0) -> list[dict]:
    """把过长/过大的共面组按平面坐标切成块，便于各块选自己的正对照片。

    同一平面仍可能用多张照片，但像素不混合。
    """
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    out: list[dict] = []
    for g in groups:
        n, u_ax, v_ax, origin, width, height, idxs, _ = _group_frame(V, F, g)
        if (width <= max_extent and height <= max_extent and g["area"] <= max_area) or len(idxs) <= 1:
            out.append(g)
            continue
        nx = max(1, int(math.ceil(width / max_extent)))
        ny = max(1, int(math.ceil(height / max_extent)))
        # 面心落入的格子
        cents = (V[F[idxs, 0]] + V[F[idxs, 1]] + V[F[idxs, 2]]) / 3.0
        st = plane_coords(cents, origin, u_ax, v_ax)
        sx = np.clip((st[:, 0] / max(width, 1e-6) * nx).astype(np.int32), 0, nx - 1)
        sy = np.clip((st[:, 1] / max(height, 1e-6) * ny).astype(np.int32), 0, ny - 1)
        bins = {}
        for k, fi in enumerate(idxs):
            bins.setdefault((int(sx[k]), int(sy[k])), []).append(int(fi))
        if len(bins) == 1:
            out.append(g)
            continue
        _fn, area_all, cents_all = face_geometry(V, F)
        for faces_i in bins.values():
            fa = np.asarray(faces_i, np.int32)
            if len(fa) == 0:
                continue
            a = float(area_all[fa].sum())
            if a <= 1e-8:
                continue
            c = (cents_all[fa] * area_all[fa, None]).sum(axis=0) / max(a, 1e-12)
            out.append({
                "face_indices": fa,
                "normal": np.asarray(g["normal"], np.float64),
                "d": float(g["d"]),
                "centroid": c,
                "area": a,
                "kind": g["kind"],
            })
    out.sort(key=lambda x: -x["area"])
    return out


def choose_ppm(groups: list[dict], vertices, faces, atlas_cap: int,
               target: float = 40.0) -> float:
    areas = [max(g["area"], 1e-3) for g in groups] or [1.0]
    # 矩形打包浪费：按面积 * 1.7 估
    budget = 0.62 * float(atlas_cap) * float(atlas_cap)
    est = budget / max(sum(areas) * 1.7, 1e-3)
    ppm = min(float(target), max(8.0, math.sqrt(max(est, 1e-6))))
    # 再按最大单块限制
    max_side_m = 1e-6
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    for g in groups:
        _, _, _, _, w, h, *_ = _group_frame(V, F, g)
        max_side_m = max(max_side_m, w, h)
    if max_side_m * ppm + 2 * _PAD_PX > atlas_cap:
        ppm = max(6.0, (atlas_cap - 2 * _PAD_PX) / max_side_m)
    return float(ppm)


def render_ortho_patch(vertices, faces, group: dict, cam: dict, image: np.ndarray,
                       ppm: float, pad: int = _PAD_PX) -> dict:
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    n, u_ax, v_ax, origin, width, height, face_idxs, _ = _group_frame(V, F, group)
    W = int(math.ceil(width * ppm)) + 2 * pad
    H = int(math.ceil(height * ppm)) + 2 * pad
    W = max(W, pad * 2 + 2)
    H = max(H, pad * 2 + 2)
    patch = np.zeros((H, W, 4), np.uint8)

    # 像素中心对应的平面 (s, t) 与世界点
    ii = np.arange(W)
    jj = np.arange(H)
    I, J = np.meshgrid(ii, jj)
    s = (I + 0.5 - pad) / ppm
    t = height - (J + 0.5 - pad) / ppm
    world = origin + s[..., None] * u_ax + t[..., None] * v_ax

    # 面内 mask：把组内三角栅格化
    mask = np.zeros((H, W), np.uint8)
    for fi in face_idxs:
        tri = V[F[fi]]
        st = plane_coords(tri, origin, u_ax, v_ax)
        # 列 = pad + s*ppm, 行 = pad + (height-t)*ppm
        px = pad + st[:, 0] * ppm
        py = pad + (height - st[:, 1]) * ppm
        _fill_mask_triangle(mask, px, py)

    if not np.any(mask):
        return {"patch": patch, "width_m": width, "height_m": height,
                "origin": origin, "u": u_ax, "v": v_ax, "n": n,
                "ppm": ppm, "pad": pad}

    uu, vv, zz, ok = project_points(world.reshape(-1, 3), cam)
    _, _, _, _, iw, ih = _intrinsics(cam)
    if iw <= 0:
        iw = image.shape[1]
    if ih <= 0:
        ih = image.shape[0]
    ok = ok & (uu >= 0) & (vv >= 0) & (uu < iw - 1) & (vv < ih - 1)
    ok_img = ok.reshape(H, W) & (mask > 0)
    colors = _bilinear_rgb(image, uu.reshape(H, W), vv.reshape(H, W), ok_img)
    patch[..., :3] = colors
    patch[..., 3] = np.where(ok_img, 255, 0).astype(np.uint8)

    # 向 pad 膨胀，减少图集接缝采样到黑边
    patch = _dilate_patch(patch, iterations=max(1, pad - 1))
    return {"patch": patch, "width_m": width, "height_m": height,
            "origin": origin, "u": u_ax, "v": v_ax, "n": n,
            "ppm": ppm, "pad": pad}


def _fill_mask_triangle(mask: np.ndarray, px: np.ndarray, py: np.ndarray) -> None:
    h, w = mask.shape
    minx = int(max(0, math.floor(px.min())))
    maxx = int(min(w - 1, math.ceil(px.max())))
    miny = int(max(0, math.floor(py.min())))
    maxy = int(min(h - 1, math.ceil(py.max())))
    if maxx < minx or maxy < miny:
        return
    x0, y0 = px[0], py[0]
    x1, y1 = px[1], py[1]
    x2, y2 = px[2], py[2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-12:
        return
    ys = np.arange(miny, maxy + 1)
    xs = np.arange(minx, maxx + 1)
    XX, YY = np.meshgrid(xs, ys)
    a = ((y1 - y2) * (XX - x2) + (x2 - x1) * (YY - y2)) / denom
    b = ((y2 - y0) * (XX - x2) + (x0 - x2) * (YY - y2)) / denom
    c = 1.0 - a - b
    hit = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
    sl = mask[miny:maxy + 1, minx:maxx + 1]
    sl[hit] = 1


def _bilinear_rgb(image: np.ndarray, u: np.ndarray, v: np.ndarray,
                  valid: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    out = np.zeros(u.shape + (3,), np.uint8)
    if not np.any(valid):
        return out
    uu = np.clip(u, 0, w - 1.001)
    vv = np.clip(v, 0, h - 1.001)
    x0 = np.floor(uu).astype(np.int32)
    y0 = np.floor(vv).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    ax = (uu - x0)[..., None]
    ay = (vv - y0)[..., None]
    c00 = image[y0, x0]
    c10 = image[y0, x1]
    c01 = image[y1, x0]
    c11 = image[y1, x1]
    col = (c00 * (1 - ax) + c10 * ax) * (1 - ay) + (c01 * (1 - ax) + c11 * ax) * ay
    out[valid] = np.clip(col[valid], 0, 255).astype(np.uint8)
    return out


def _dilate_patch(patch: np.ndarray, iterations: int = 3) -> np.ndarray:
    try:
        import cv2
        alpha = patch[..., 3]
        if int(alpha.max()) == 0:
            return patch
        kernel = np.ones((3, 3), np.uint8)
        rgb = patch[..., :3].copy()
        a = alpha.copy()
        for _ in range(max(0, int(iterations))):
            a2 = cv2.dilate(a, kernel)
            grow = (a2 > 0) & (a == 0)
            if not np.any(grow):
                break
            # 用已有颜色的均值滤波近似邻域色
            blur = cv2.blur(rgb, (3, 3))
            wts = cv2.blur((a > 0).astype(np.float32), (3, 3))
            wts = np.maximum(wts, 1e-6)
            # blur 已含零像素，改用掩膜扩散：取膨胀后最近色
            for ch in range(3):
                chb = cv2.dilate(np.where(a > 0, rgb[..., ch], 0), kernel)
                # 可能叠到 0；再试一次 mask
                rgb[..., ch][grow] = chb[grow]
            a = a2
        out = patch.copy()
        out[..., :3] = rgb
        out[..., 3] = np.maximum(patch[..., 3], a)
        # 膨胀区 alpha 也填满，避免采样到 0
        out[..., 3][a > 0] = 255
        # 但不要把原本完全空白的大区域算进去——a 只从有效区长出 iterations 圈
        return out
    except Exception:
        return patch


def pack_atlas(patches: list[dict], atlas_cap: int = DEFAULT_ATLAS_CAP
               ) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """货架装箱。返回 RGB 图集与每块左上角 (x, y)。"""
    if not patches:
        atlas = np.zeros((4, 4, 3), np.uint8)
        return atlas, []
    sizes = [(p["patch"].shape[1], p["patch"].shape[0]) for p in patches]
    order = sorted(range(len(patches)), key=lambda i: -sizes[i][1])
    # 先按 cap 装箱，不够再整体缩小
    for scale in (1.0, 0.85, 0.7, 0.55, 0.4):
        cap = int(atlas_cap)
        placed = [None] * len(patches)
        x = y = row_h = 0
        max_w = 0
        max_h = 0
        ok = True
        for i in order:
            w, h = sizes[i]
            w = max(1, int(math.ceil(w * scale)))
            h = max(1, int(math.ceil(h * scale)))
            if w > cap or h > cap:
                ok = False
                break
            if x > 0 and x + w > cap:
                y += row_h
                x = 0
                row_h = 0
            if y + h > cap:
                ok = False
                break
            placed[i] = (x, y, w, h, scale)
            x += w
            row_h = max(row_h, h)
            max_w = max(max_w, x)
            max_h = max(max_h, y + row_h)
        if ok and all(p is not None for p in placed):
            aw = max(1, int(max_w))
            ah = max(1, int(max_h))
            atlas = np.zeros((ah, aw, 3), np.uint8)
            xy = []
            for i, p in enumerate(patches):
                px, py, tw, th, sc = placed[i]
                img = p["patch"]
                rgb = img[..., :3]
                a = img[..., 3] if img.shape[2] == 4 else None
                if sc != 1.0 or rgb.shape[1] != tw or rgb.shape[0] != th:
                    try:
                        import cv2
                        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
                        if a is not None:
                            a = cv2.resize(a, (tw, th), interpolation=cv2.INTER_NEAREST)
                    except Exception:
                        from PIL import Image
                        rgb = np.asarray(Image.fromarray(rgb).resize((tw, th)))
                        if a is not None:
                            a = np.asarray(Image.fromarray(a).resize((tw, th), Image.NEAREST))
                dest = atlas[py:py + th, px:px + tw]
                if a is not None:
                    m = a > 0
                    dest[m] = rgb[m]
                else:
                    dest[:] = rgb
                # 记录未缩放时的逻辑：UV 按实际写入尺寸
                p["atlas_scale"] = sc
                p["atlas_size"] = (tw, th)
                xy.append((px, py))
            return atlas, xy
    # 兜底：全部缩到 cap
    raise RuntimeError("正射图集无法装箱到 %d 像素内" % atlas_cap)


def split_mesh_with_uvs(vertices, faces, groups: list[dict],
                        patches: list[dict], placements: list[tuple[int, int]],
                        atlas_shape: tuple[int, int]
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按共面组拆开共享顶点，写入图集 UV（V=0 在图上沿）。"""
    V = np.asarray(vertices, np.float64)
    F = _as_faces(faces)
    ah, aw = int(atlas_shape[0]), int(atlas_shape[1])
    aw = max(aw, 1)
    ah = max(ah, 1)
    new_v = []
    new_uv = []
    new_f = []
    cache: dict[tuple[int, int], int] = {}
    for gi, g in enumerate(groups):
        p = patches[gi]
        px, py = placements[gi]
        pad = int(p.get("pad", _PAD_PX))
        ppm = float(p["ppm"]) * float(p.get("atlas_scale", 1.0))
        # 若图块被缩放，pad/ppm 按同样比例
        sc = float(p.get("atlas_scale", 1.0))
        pad_s = pad * sc
        origin = p["origin"]
        u_ax, v_ax = p["u"], p["v"]
        height = float(p["height_m"])
        for fi in np.asarray(g["face_indices"], np.int32):
            ids = []
            for vi in F[fi]:
                key = (gi, int(vi))
                if key not in cache:
                    st = plane_coords(V[int(vi)], origin, u_ax, v_ax)[0]
                    s, t = float(st[0]), float(st[1])
                    x = px + pad_s + s * ppm
                    y = py + pad_s + (height - t) * ppm
                    cache[key] = len(new_v)
                    new_v.append(V[int(vi)])
                    new_uv.append((x / aw, y / ah))
                ids.append(cache[key])
            new_f.append(ids)
    return (np.asarray(new_v, np.float64),
            np.asarray(new_f, np.int32),
            np.asarray(new_uv, np.float64))


def _atlas_cap(settings, default: int = DEFAULT_ATLAS_CAP) -> int:
    cap = int(default)
    if settings is not None:
        for attr in ("texture_max_size", "openmvs_texture_max_size"):
            v = int(getattr(settings, attr, 0) or 0)
            if v > 0:
                cap = v
    # 查看器路径要求最长边不超过 4096
    return max(256, min(int(cap), DEFAULT_ATLAS_CAP))


def _render_visible_patch(vertices, faces, group, ranked, cameras, image_dir,
                          ppm, depth_cache, occlusion_mesh):
    """Fill visible pixels in camera rank order, then mark uncovered pixels."""
    n, u, v, origin, width, height, face_indices, _ = _group_frame(
        vertices, faces, group)
    pad = _PAD_PX
    shape = (max(2 * pad + 2, int(math.ceil(height * ppm)) + 2 * pad),
             max(2 * pad + 2, int(math.ceil(width * ppm)) + 2 * pad))
    mask = np.zeros(shape, np.uint8)
    for fi in face_indices:
        st = plane_coords(vertices[faces[fi]], origin, u, v)
        _fill_mask_triangle(mask, pad + st[:, 0] * ppm, pad + (height - st[:, 1]) * ppm)
    patch = np.zeros((*shape, 4), np.uint8)
    rows, cols = np.nonzero(mask)
    world = (origin + ((cols + 0.5 - pad) / ppm)[:, None] * u
             + (height - (rows + 0.5 - pad) / ppm)[:, None] * v)
    missing = np.arange(len(rows))
    sources = []
    for _score, index, _stats in ranked:
        if not len(missing):
            break
        cam = cameras[index]
        key = (index, _industrial_wall(group))
        if key not in depth_cache:
            depth_cache[key] = _render_depth(cam, *occlusion_mesh, max_side=720,
                                             perspective=_industrial_wall(group))
        depth, scale = depth_cache[key]
        projection = project_points(world[missing], cam)
        _, visible = _visible_projection(projection, cam, depth, scale)
        if not visible.any():
            continue
        name = str(cam.get("name") or "")
        path = resolve_image_path(image_dir, name)
        image = _imread_rgb(path) if path is not None else None
        if image is None:
            continue
        uu, vv = projection[:2]
        indices = missing[visible]
        rgb = _bilinear_rgb(image, uu[visible], vv[visible], np.ones(len(indices), bool))
        patch[rows[indices], cols[indices], :3] = rgb
        sources.append({"name": name, "pixels": int(len(indices))})
        missing = missing[~visible]
    neutral = (182, 182, 176) if group["kind"] == "wall" else (135, 140, 146)
    patch[rows[missing], cols[missing], :3] = neutral
    patch[..., 3] = mask * 255
    coverage = (len(rows) - len(missing)) / max(1, len(rows))
    return {"patch": _dilate_patch(patch, iterations=pad - 1),
            "width_m": width, "height_m": height, "origin": origin,
            "u": u, "v": v, "n": n, "ppm": ppm, "pad": pad}, coverage, sources


def texture_lod2_ortho(vertices_enu, faces, cameras: list[dict], image_dir: Path,
                       tex_dir: Path, settings=None, log=None, cancel=None,
                       max_atlas: int | None = None, *, fill_visible: bool = False,
                       face_classes=None, occlusion_mesh=None) -> dict:
    """对 ENU 网格做按面正射贴图，写出 texture.png 与拆分后的顶点/UV。"""
    V = np.asarray(vertices_enu, np.float64)
    F = _as_faces(faces)
    if len(V) == 0 or len(F) == 0:
        raise RuntimeError("LOD2 正射贴图：网格为空")
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise RuntimeError(f"LOD2 正射贴图：影像目录不存在：{image_dir}")
    cams = list(cameras or [])
    if not cams:
        raise RuntimeError("LOD2 正射贴图：没有可用相机")

    if face_classes is None:
        groups = group_coplanar_faces(V, F)
    else:
        classes = np.asarray(face_classes)
        groups = []
        for kind in np.unique(classes):
            selection = np.flatnonzero(classes == kind)
            # Industrial envelopes have outward winding. A site-wide centroid
            # can sit behind either building's facing wall across a passage.
            for group in group_coplanar_faces(V, F[selection], oriented=fill_visible):
                group["face_indices"] = selection[group["face_indices"]]
                group["surface_class"] = str(kind)
                groups.append(group)
        groups.sort(key=lambda group: -group["area"])
    if not groups:
        raise RuntimeError("LOD2 正射贴图：没有有效共面组")
    n0 = len(groups)
    if not fill_visible:
        groups = split_groups_spatially(groups, V, F)
    _log(log, f"LOD2 正射：{n0} 个共面组，切块后 {len(groups)} "
         f"（墙 {sum(g['kind']=='wall' for g in groups)} / 屋面 "
         f"{sum(g['kind']=='roof' for g in groups)}），"
         f"{len(F)} 面 / {len(V)} 顶")

    cap = int(max_atlas) if max_atlas else _atlas_cap(settings)
    ppm = choose_ppm(groups, V, F, cap)
    _log(log, f"LOD2 正射：目标分辨率约 {ppm:.1f} px/m，图集上限 {cap}")

    tex_dir = Path(tex_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)

    patches = []
    used = []
    depth_cache = {}
    occlusion_mesh = occlusion_mesh or (V, F)
    for gi, g in enumerate(groups):
        if cancel is not None and getattr(cancel, "is_set", lambda: False)():
            raise RuntimeError("用户取消")
        ranked = score_cameras(g, V, F, cams, occlusion_mesh=occlusion_mesh)
        if fill_visible:
            patch, coverage, sources = _render_visible_patch(
                V, F, g, ranked, cams, image_dir, ppm, depth_cache, occlusion_mesh)
            patches.append(patch)
            used.append({"kind": g.get("surface_class", g["kind"]), "area": g["area"],
                         "coverage": coverage, "sources": sources})
            _log(log, f"  组 {gi} {g['kind']} {g['area']:.1f}m²："
                 f"照片覆盖 {coverage:.0%}，采用 {len(sources)} 张")
            continue
        if not ranked:
            _log(log, f"  组 {gi} ({g['kind']}, {g['area']:.1f} m²) 无可用照片，填中性色")
            patches.append(_neutral_patch(V, F, g, ppm))
            used.append(None)
            continue
        score, idx, stats = ranked[0]
        cam = cams[idx]
        name = str(cam.get("name") or "")
        path = resolve_image_path(image_dir, name)
        img = _imread_rgb(path) if path is not None else None
        if img is None:
            # 试下一张
            img = None
            for _s, j, st in ranked[1:6]:
                path = resolve_image_path(image_dir, str(cams[j].get("name") or ""))
                img = _imread_rgb(path) if path is not None else None
                if img is not None:
                    cam, idx, stats = cams[j], j, st
                    name = str(cam.get("name") or "")
                    break
        if img is None:
            _log(log, f"  组 {gi} 无法读取照片（首选 {name}），填中性色")
            patches.append(_neutral_patch(V, F, g, ppm))
            used.append(None)
            continue
        patch = render_ortho_patch(V, F, g, cam, img, ppm)
        patches.append(patch)
        used.append({"name": name, "score": score, **stats, "kind": g["kind"],
                     "area": g["area"]})
        _log(log, f"  组 {gi} {g['kind']} {g['area']:.1f}m² ← {name} "
             f"frontal={stats['frontal']:.2f} vis={stats['visible']:.2f}")

    atlas, placements = pack_atlas(patches, cap)
    tex_path = tex_dir / "texture.png"
    _save_png(tex_path, atlas)
    V2, F2, UV = split_mesh_with_uvs(V, F, groups, patches, placements, atlas.shape[:2])

    from .meshing import ensure_vertex_normals
    N = ensure_vertex_normals(V2, F2, None)

    from .colmap_mvs import choose_uv_flip
    uv_flip = bool(choose_uv_flip(UV, tex_path, faces=F2))
    _log(log, f"LOD2 正射完成：图集 {atlas.shape[1]}×{atlas.shape[0]}，"
         f"拆分后 {len(V2)} 顶 / {len(F2)} 面，UV flip={int(uv_flip)}")
    return {
        "vertices": V2, "faces": F2, "uvs": UV.astype(np.float64),
        "normals": np.asarray(N, np.float64),
        "texture": tex_path, "materials": 1, "uv_flip": uv_flip,
        "backend": "LOD2 ortho atlas",
        "groups": used,
        "atlas_size": (int(atlas.shape[1]), int(atlas.shape[0])),
    }


def export_building_photo_obj(vertices, faces, cameras, image_dir, output_dir: Path,
                              settings=None, log=None, cancel=None, *,
                              face_classes=None, occlusion_mesh=None) -> dict | None:
    """Export a separate photo OBJ with auditable projected coverage."""
    from .colmap_mvs import export_textured_obj

    result = texture_lod2_ortho(vertices, faces, cameras, image_dir, output_dir / "atlas",
                                settings=settings, log=log, cancel=cancel, fill_visible=True,
                                face_classes=face_classes, occlusion_mesh=occlusion_mesh)
    groups = result["groups"]
    ratios = {}
    for kind in ("roof", "wall"):
        parts = [group for group in groups if group["kind"] == kind]
        if parts:
            ratios[kind] = sum(g["area"] * g["coverage"] for g in parts) / sum(g["area"] for g in parts)
    coverage_file = output_dir / "coverage.json"
    coverage_file.write_text(json.dumps({"coverage": ratios, "groups": groups},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    if not any(ratios.values()):
        _log(log, "LOD2 照片版未生成：照片未覆盖任何屋面或墙面")
        return None
    obj, _, _ = export_textured_obj(
        result["vertices"], result["faces"], result["uvs"], None, result["normals"],
        result["texture"], output_dir / "model_photo.obj")
    _log(log, f"LOD2 照片版：{obj.name}，屋面覆盖 {ratios.get('roof', 0):.1%}，"
              f"墙面覆盖 {ratios.get('wall', 0):.1%}")
    return {"obj": f"{output_dir.name}/{obj.name}",
            "coverage_report": f"{output_dir.name}/{coverage_file.name}",
            "coverage": ratios}


def _neutral_patch(vertices, faces, group: dict, ppm: float) -> dict:
    n, u_ax, v_ax, origin, width, height, *_ = _group_frame(vertices, faces, group)
    pad = _PAD_PX
    W = int(math.ceil(width * ppm)) + 2 * pad
    H = int(math.ceil(height * ppm)) + 2 * pad
    color = (150, 90, 70) if group.get("kind") == "wall" else (130, 130, 130)
    patch = np.zeros((max(H, 2), max(W, 2), 4), np.uint8)
    patch[..., :3] = color
    patch[..., 3] = 255
    return {"patch": patch, "width_m": width, "height_m": height,
            "origin": origin, "u": u_ax, "v": v_ax, "n": n,
            "ppm": ppm, "pad": pad}


def _save_png(path: Path, rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        pass
    try:
        import cv2
        if arr.ndim == 3 and arr.shape[2] == 3:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        else:
            bgr = arr
        cv2.imencode(".png", bgr)[1].tofile(str(path))
        return
    except Exception:
        pass
    from PIL import Image
    Image.fromarray(arr).save(path)
