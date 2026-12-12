# -*- coding: utf-8 -*-
"""COLMAP MVS + Poisson 网格 + 纹理映射（真实感路径）。

流程（全部由 COLMAP 4.2.1 CUDA 二进制完成）：

    image_undistorter  ->  patch_match_stereo  ->  stereo_fusion
    ->  poisson_mesher  ->  mesh_simplifier  ->  mesh_texturer

相比 ``recon.mvs`` 的 Python 平面扫描，PatchMatch 能给出更密、更贴合影像的
点云；Poisson 网格保留屋面/立面平面；``mesh_texturer`` 把原始影像投影成
纹理图集，门窗、道路、屋面细节都来自真实照片，而不是顶点色插值。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import DenseResult, MeshResult, Settings

COLMAP_NAME = "colmap.exe"


# ----------------------------------------------------------------------
# 子进程与日志
# ----------------------------------------------------------------------
def _kill_tree(proc: subprocess.Popen):
    if os.name == "nt" and proc.pid:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        proc.kill()


def _run(exe: Path, args: list[str], log_path: Path, cancel=None,
         timeout: float = 7200.0, log=None, label: str = "",
         env: dict | None = None, tool: str = "COLMAP",
         cwd: Path | None = None) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [str(exe)] + [str(a) for a in args]
    with open(log_path, "a", encoding="utf-8", errors="replace") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                                cwd=str(cwd) if cwd else None,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        while True:
            code = proc.poll()
            if code is not None:
                break
            if cancel is not None and cancel.is_set():
                _kill_tree(proc)
                raise RuntimeError("用户取消")
            if timeout and time.time() - t0 > timeout:
                _kill_tree(proc)
                raise RuntimeError(f"{tool} {label or '子进程'}超时")
            time.sleep(0.25)
    elapsed = time.time() - t0
    if code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
        raise RuntimeError(f"{tool} {label or args[0]} 失败（code {code}）\n{tail}")
    if log:
        log(f"{tool} {label or args[0]} 完成，{elapsed:.1f}s")
    return elapsed


# ----------------------------------------------------------------------
# PLY 读取（带 UV 的 COLMAP 纹理网格）
# ----------------------------------------------------------------------
_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
    "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
    "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply_data(path: Path) -> dict:
    """读取 COLMAP 风格的 PLY，返回 vertices/faces/colors/normals/uvs。

    COLMAP ``mesh_texturer`` 会把 UV 写进 PLY：通常是逐顶点 ``s`` / ``t``，
    也可能用逐面 ``texcoord`` 列表。这里两种都支持。
    """
    path = Path(path)
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.find(b"end_header")
    if end < 0:
        raise RuntimeError(f"不是有效的 PLY：{path}")
    header = raw[:end].decode("latin-1", "replace")
    body = raw[end + len(b"end_header"):]
    body = body.lstrip(b"\r\n")

    fmt = ""
    elements = []
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            elements.append({"name": parts[1], "count": int(parts[2]), "props": []})
        elif parts[0] == "property" and elements:
            if parts[1] == "list":
                elements[-1]["props"].append({
                    "name": parts[4], "list": True,
                    "count_type": _PLY_TYPES.get(parts[2], "u1"),
                    "type": _PLY_TYPES.get(parts[3], "i4")})
            else:
                elements[-1]["props"].append({
                    "name": parts[2], "list": False,
                    "type": _PLY_TYPES.get(parts[1], "f4")})

    out = {"vertices": np.zeros((0, 3), np.float32),
           "faces": np.zeros((0, 3), np.int32),
           "colors": None, "normals": None, "uvs": None}
    pos = 0
    for el in elements:
        if el["name"] == "vertex":
            vprops = [p for p in el["props"] if not p["list"]]
            dtype = np.dtype([(p["name"], "<" + p["type"]) for p in vprops])
            if fmt == "ascii":
                vals = np.loadtxt(path, dtype=np.float64, skiprows=header.count("\n") + 2,
                                  max_rows=el["count"], ndmin=2)
                names = [p["name"] for p in vprops]
                row = {n: vals[:, i] for i, n in enumerate(names)}
            else:
                arr = np.frombuffer(body[pos:pos + el["count"] * dtype.itemsize], dtype=dtype)
                pos += el["count"] * dtype.itemsize
                row = {n: arr[n] for n in dtype.names}
            out["vertices"] = np.c_[row["x"], row["y"], row["z"]].astype(np.float32)
            if all(k in row for k in ("red", "green", "blue")):
                out["colors"] = np.c_[row["red"], row["green"], row["blue"]].astype(np.uint8)
            if all(k in row for k in ("nx", "ny", "nz")):
                out["normals"] = np.c_[row["nx"], row["ny"], row["nz"]].astype(np.float32)
            if "s" in row and "t" in row:
                out["uvs"] = np.c_[row["s"], row["t"]].astype(np.float32)
            elif "u" in row and "v" in row:
                out["uvs"] = np.c_[row["u"], row["v"]].astype(np.float32)
        elif el["name"] == "face":
            fprops = el["props"]
            vprop = next((p for p in fprops if p["name"] in ("vertex_indices", "vertex_index")), None)
            tprop = next((p for p in fprops if p["name"] in ("texcoord", "texcoords", "texture_coordinates")), None)
            if vprop is None:
                continue
            nf = el["count"]
            if fmt == "ascii":
                rows = path.read_text(encoding="latin-1", errors="replace").splitlines()
                start = 0
                for i, ln in enumerate(rows):
                    if ln.strip() == "end_header":
                        start = i + 1
                        break
                face_rows = rows[start + el["count"] if elements[0]["name"] == "vertex" else start:]
                # 简单容错：ASCII 纹理网格很少见，按行解析
                faces, face_uv = [], []
                for ln in face_rows:
                    vals = ln.split()
                    if len(vals) < 4:
                        continue
                    n = int(vals[0])
                    faces.append([int(x) for x in vals[1:1 + n]])
                    if tprop is not None:
                        face_uv.append([float(x) for x in vals[1 + n:1 + n + 2 * n]])
                out["faces"] = np.asarray(faces, np.int32)
                if face_uv:
                    out["face_uvs"] = np.asarray(face_uv, np.float32).reshape(-1, 3, 2)
                continue
            # 二进制：三角网格占绝大多数，先按 3 顶点定长快速读取
            if len(fprops) == 1 and vprop["count_type"] == "u1" and vprop["type"] == "i4":
                itemsize = 13
                count_arr = np.frombuffer(body[pos:pos + nf * itemsize],
                                          dtype=np.dtype([("n", "u1"), ("v", "<i4", (3,))]))
                if len(count_arr) == nf and np.all(count_arr["n"] == 3):
                    out["faces"] = count_arr["v"].astype(np.int32)
                    pos += nf * itemsize
                    continue
            # 通用逐面读取
            faces, face_uv = [], []
            ctype = np.dtype("<" + vprop["count_type"])
            itype = np.dtype("<" + vprop["type"])
            for _ in range(nf):
                n = int(np.frombuffer(body[pos:pos + ctype.itemsize], dtype=ctype)[0])
                pos += ctype.itemsize
                idx = np.frombuffer(body[pos:pos + n * itype.itemsize], dtype=itype)
                pos += n * itype.itemsize
                faces.append(idx)
                if tprop is not None:
                    tctype = np.dtype("<" + tprop["count_type"])
                    tn = int(np.frombuffer(body[pos:pos + tctype.itemsize], dtype=tctype)[0])
                    pos += tctype.itemsize
                    # texcoord 的 list 元素是 float，count 是浮点个数（三角形=6）
                    tc = np.frombuffer(body[pos:pos + tn * 4], dtype="<f4")
                    pos += tn * 4
                    face_uv.append(tc.reshape(-1, 2))
            if faces:
                out["faces"] = np.asarray(faces, np.int32)
            if face_uv:
                out["face_uvs"] = np.asarray(face_uv, np.float32)

    # 逐面 UV -> 逐顶点 UV（拆点）
    if out.get("uvs") is None and out.get("face_uvs") is not None:
        verts = out["vertices"]
        faces = out["faces"]
        face_uv = out["face_uvs"]
        flat_v = faces.reshape(-1)
        flat_uv = face_uv.reshape(-1, 2)
        keys = np.c_[flat_v, np.round(flat_uv * 1e6).astype(np.int64)]
        uniq, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        out["vertices"] = verts[uniq[:, 0].astype(np.int64)]
        if out["colors"] is not None:
            out["colors"] = out["colors"][uniq[:, 0].astype(np.int64)]
        if out["normals"] is not None:
            out["normals"] = out["normals"][uniq[:, 0].astype(np.int64)]
        out["uvs"] = flat_uv[first].astype(np.float32)
        out["faces"] = inverse.reshape(faces.shape).astype(np.int32)
    return out


# ----------------------------------------------------------------------
# 纹理 OBJ 导出
# ----------------------------------------------------------------------
def export_textured_obj(vertices_enu: np.ndarray, faces: np.ndarray,
                        uvs: np.ndarray | None, colors: np.ndarray | None,
                        normals_enu: np.ndarray | None, texture: Path | None,
                        obj_path: Path) -> tuple[Path, Path | None, Path | None]:
    obj_path = Path(obj_path)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix(".mtl")
    tex_out = None
    if texture is not None and Path(texture).exists():
        tex_out = obj_path.with_name(obj_path.stem + "_texture" + Path(texture).suffix.lower())
        shutil.copy2(texture, tex_out)

    with open(mtl_path, "w", encoding="utf-8") as f:
        f.write("newmtl odmplan_texture\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\n")
        f.write("d 1.0\nillum 1\n")
        if tex_out is not None:
            f.write(f"map_Kd {tex_out.name}\n")

    with open(obj_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# odmplan textured mesh (ENU x=east y=north z=up)\n")
        f.write(f"mtllib {mtl_path.name}\n")
        for i, v in enumerate(vertices_enu):
            if colors is not None and i < len(colors):
                c = colors[i]
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} "
                        f"{c[0] / 255:.4f} {c[1] / 255:.4f} {c[2] / 255:.4f}\n")
            else:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if uvs is not None and len(uvs) == len(vertices_enu):
            # PLY 的 UV 原点在左上；OBJ 在左下
            for uv in uvs:
                f.write(f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}\n")
        if normals_enu is not None and len(normals_enu) == len(vertices_enu):
            for n in normals_enu:
                f.write(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
        f.write("usemtl odmplan_texture\n")
        has_uv = uvs is not None and len(uvs) == len(vertices_enu)
        has_n = normals_enu is not None and len(normals_enu) == len(vertices_enu)
        for t in faces:
            a, b, c = int(t[0]) + 1, int(t[1]) + 1, int(t[2]) + 1
            if has_uv and has_n:
                f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
            elif has_uv:
                f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
            else:
                f.write(f"f {a} {b} {c}\n")
    return obj_path, mtl_path, tex_out


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def _mvs_cache_key(sfm, image_dir: Path, settings: Settings, exe: Path) -> str:
    """相同影像 + 相同空三 + 相同 PatchMatch 参数 -> 相同稠密结果缓存键。"""
    h = hashlib.sha1()
    h.update(str(Path(image_dir).resolve()).encode("utf-8", "replace"))
    for cam in sorted(sfm.cameras, key=lambda c: c.get("name", "")):
        name = str(cam.get("name", ""))
        h.update(name.encode("utf-8", "replace"))
        p = Path(image_dir) / name
        try:
            h.update(str(p.stat().st_size).encode())
        except OSError:
            pass
    for fname in ("cameras.bin", "images.bin", "points3D.bin", "frames.bin"):
        p = Path(sfm.sparse_dir) / fname
        if p.exists():
            # RTK Sim3 后模型在局部 ENU 米制坐标；不同 SfM 的融合点云仍可复用。
            # 无地理配准时坐标系任意，必须把稀疏模型内容纳入键。
            if not (getattr(sfm, "geo", None) or {}).get("georeferenced"):
                h.update(p.read_bytes())
    h.update("|".join(str(x) for x in (
        settings.mvs_max_image_size, settings.mvs_iterations,
        settings.mvs_window_radius, settings.mvs_num_samples,
        int(settings.mvs_geom_consistency), settings.mvs_src_images,
        settings.aerial, settings.mvs_backend)).encode())
    try:
        st = exe.stat()
        h.update(f"{exe}|{st.st_size}".encode())
    except OSError:
        h.update(str(exe).encode())
    return h.hexdigest()[:20]


def _prune_cache(root: Path, keep: int = 5) -> None:
    try:
        dirs = sorted([p for p in root.iterdir() if p.is_dir()],
                      key=lambda p: p.stat().st_mtime, reverse=True)
        for old in dirs[keep:]:
            shutil.rmtree(old, ignore_errors=True)
    except Exception:
        pass


def cleanup_workspace(workspace: Path, log=None) -> None:
    """网格/纹理完成后清理 MVS 临时影像、深度图与 OpenMVS 中间点云。

    未去畸变影像、深度图 / 法线图、OpenMVS 的 .dmap 与 raw scene_dense.ply
    通常占 1–2 GB；成果已经写进 odm_texturing / 根目录，再保留只会让工程膨胀。
    """
    workspace = Path(workspace)
    removed = False
    undistorted = workspace / "undistorted"
    if undistorted.exists():
        shutil.rmtree(undistorted, ignore_errors=True)
        removed = True
    # OpenMVS 逐视图深度图
    for dmap in workspace.glob("*.dmap"):
        try:
            dmap.unlink()
            removed = True
        except Exception:
            pass
    # OpenMVS 原始 scene_dense.ply；根目录 dense.ply 已指向 fused_clean
    raw = workspace / "scene_dense.ply"
    if raw.exists() and (workspace / "fused_clean.ply").exists():
        try:
            raw.unlink()
            removed = True
        except Exception:
            pass
    if removed and log:
        log("已清理 MVS 临时工作区（去畸变影像 / 深度图 / OpenMVS 中间点云）")



def choose_uv_flip(uvs, texture: Path | None, faces=None) -> bool:
    """为查看器选择是否翻转 V。

    COLMAP mesh_texturer 写入 PLY 的 UV 原点在左上（与 PNG/QImage 一致）；
    本查看器用 QImage 上传纹理时 V=0 也在顶部，因此通常 **不需要** flip。
    若图集包装或驱动导致例外，则用双路径采样选平均亮度更高、近黑更少的一侧。
    """
    if uvs is None or texture is None:
        return False
    texture = Path(texture)
    if not texture.exists():
        return False
    try:
        from PIL import Image
        import numpy as np
        uv = np.asarray(uvs, np.float64)
        if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) == 0:
            return False
        with Image.open(texture) as im:
            arr = np.asarray(im.convert("RGB"))
        h, w = arr.shape[:2]
        if h < 2 or w < 2:
            return False
        # 顶点 + 面心（若有）一起评估
        samples = [uv]
        if faces is not None:
            f = np.asarray(faces)
            if f.ndim == 2 and f.shape[1] >= 3 and len(f):
                samples.append(uv[f[:, :3]].mean(axis=1))
        pts = np.concatenate(samples, axis=0)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) == 0:
            return False

        def score(flip: bool) -> tuple[float, float]:
            u = np.clip(pts[:, 0], 0.0, 1.0)
            v = np.clip(pts[:, 1], 0.0, 1.0)
            if flip:
                v = 1.0 - v
            xs = np.clip((u * (w - 1)).astype(np.int32), 0, w - 1)
            ys = np.clip((v * (h - 1)).astype(np.int32), 0, h - 1)
            pix = arr[ys, xs].astype(np.float64)
            mean = float(pix.mean())
            black = float((pix.max(axis=1) < 20).mean())
            # 更高 mean、更低 black 更好
            return mean - 80.0 * black, mean

        s0, m0 = score(False)
        s1, m1 = score(True)
        # 明显更好才选 flip；默认 False（PLY 左上）
        if s1 > s0 + 5.0:
            return True
        return False
    except Exception:
        return False

def prepare_texture(texture: Path, max_size: int = 4096, log=None) -> None:
    """缩放到可控尺寸，并用最近有效纹理填补图集黑边/透明边。"""
    texture = Path(texture)
    if not texture.exists():
        return
    try:
        from PIL import Image
        old_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(texture) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max_size > 0 and max(w, h) > max_size:
                    scale = max_size / float(max(w, h))
                    im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                                   Image.Resampling.LANCZOS)
                arr = np.asarray(im)
                # 图集背景通常是纯黑；用最近有效像素补边，减少模型上的黑缝
                mask = arr.max(axis=2) <= 12
                if 0.001 < float(mask.mean()) < 0.95:
                    from scipy import ndimage
                    _, (iy, ix) = ndimage.distance_transform_edt(mask, return_indices=True)
                    arr = arr.copy()
                    arr[mask] = arr[iy[mask], ix[mask]]
                out = Image.fromarray(arr)
                out.save(texture, optimize=True)
                if log:
                    log(f"纹理图集整理：→ {out.width}×{out.height}，填充黑边")
        finally:
            Image.MAX_IMAGE_PIXELS = old_limit
    except Exception:
        pass


def _find_exe(settings: Settings) -> Path:
    from .cuda_colmap import find_colmap
    exe = find_colmap(getattr(settings, "colmap_exe", "") or "")
    if exe is None:
        raise RuntimeError("未找到 COLMAP 可执行文件，无法使用 COLMAP MVS")
    return exe


def _cams_aligned(sfm) -> list[dict]:
    from .mvs import _rot_align_up
    r_up = _rot_align_up(np.asarray(sfm.up_vector, np.float64))
    cams = []
    for c in sfm.cameras:
        r = np.asarray(c["R"], np.float64)
        cams.append({**c,
                     "center_aligned": (r_up @ np.asarray(c["center"], np.float64)).tolist(),
                     "forward_aligned": (r_up @ (r.T @ np.array([0, 0, 1.0]))).tolist(),
                     "up_aligned": (r_up @ (r.T @ np.array([0, -1.0, 0.0]))).tolist()})
    return cams


def run_mvs(sfm, image_dir: Path, workspace: Path, settings: Settings,
            progress=None, log=None, cancel=None) -> DenseResult:
    """PatchMatch 稠密重建，返回查看器坐标系的点云。"""
    t0 = time.time()
    exe = _find_exe(settings)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    logs = workspace / "logs"
    logs.mkdir(exist_ok=True)

    if log:
        log(f"COLMAP MVS：PatchMatch 工作分辨率 ≤{settings.mvs_max_image_size}px，"
            f"纹理影像 ≤{settings.texture_image_size}px")
    p = progress or (lambda *a, **k: None)

    cache_dir = None
    if getattr(settings, "reuse_mvs", True):
        try:
            cache_root = Path(settings.output_root) / ".mvs_cache"
            key = _mvs_cache_key(sfm, image_dir, settings, exe)
            cache_dir = cache_root / key
            cached = cache_dir / "fused_clean.ply"
            if cached.exists():
                p(0.05, "命中稠密缓存，跳过 PatchMatch")
                if log:
                    log(f"稠密缓存命中：{cache_dir.name}（跳过 image_undistorter / "
                        f"patch_match_stereo / stereo_fusion，可节省约 10–15 分钟）")
                ws = workspace
                os.makedirs(ws, exist_ok=True)
                for name in ("fused_clean.ply", "fused.ply"):
                    dst = ws / name
                    if dst.exists():
                        dst.unlink()
                    try:
                        os.link(cached, dst)
                    except Exception:
                        shutil.copy2(cached, dst)
                # 纹理映射需要去畸变影像；这一步只要几秒
                if settings.run_mesh and settings.texture_mesh:
                    _run(exe, ["image_undistorter", "--image_path", str(image_dir),
                               "--input_path", str(sfm.sparse_dir),
                               "--output_path", str(ws / "undistorted"),
                               "--output_type", "COLMAP",
                               "--max_image_size", str(int(settings.texture_image_size)),
                               "--num_patch_match_src_images", str(int(settings.mvs_src_images)),
                               "--copy_policy", "copy", "--log_target", "stderr"],
                         logs / "undistort.log", cancel, log=log, label="image_undistorter")
                p(0.92, "读取缓存点云")
                import open3d as o3d
                pcd = o3d.io.read_point_cloud(str(cached))
                pts_enu = np.asarray(pcd.points, np.float64)
                c = np.asarray(pcd.colors, np.float64)
                cols = np.clip(c * 255.0, 0, 255).astype(np.uint8) if len(c) else \
                    np.zeros((0, 3), np.uint8)
                raw_count = len(pts_enu)
                try:
                    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
                    raw_count = int(meta.get("points_raw", raw_count))
                except Exception:
                    pass
                if len(pts_enu) < 1000:
                    raise RuntimeError("缓存点云为空")
                from .mvs import _rot_align_up
                r_up = _rot_align_up(np.asarray(sfm.up_vector, np.float64))
                pts_view = (pts_enu @ r_up.T).astype(np.float32)
                np.savez_compressed(workspace.parent / "dense.npz",
                                    points=pts_view, colors=cols,
                                    alignment=r_up.astype(np.float32))
                cams_aligned = _cams_aligned(sfm)
                (workspace.parent / "dense_cameras.json").write_text(
                    json.dumps(cams_aligned, ensure_ascii=False, indent=2), encoding="utf-8")
                dst = workspace.parent / "dense.ply"
                if dst.exists():
                    dst.unlink()
                try:
                    os.link(cached, dst)
                except Exception:
                    shutil.copy2(cached, dst)
                (workspace.parent / "dense_meta.json").write_text(json.dumps({
                    "backend": "COLMAP PatchMatch MVS（缓存）",
                    "points_raw": int(raw_count), "points": int(len(pts_view)),
                    "gpu": True, "gpu_name": "COLMAP PatchMatch (CUDA)",
                    "elapsed_sec": time.time() - t0, "cache": str(cache_dir),
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                p(1.0, "稠密点云完成（缓存）")
                return DenseResult(
                    points=pts_view, colors=cols, point_count_raw=int(raw_count),
                    point_count=int(len(pts_view)), voxel_size=0.0,
                    cameras=cams_aligned, elapsed=time.time() - t0, gpu_used=True,
                    gpu_name="COLMAP PatchMatch (CUDA)",
                    up_vector=list(np.asarray(sfm.up_vector, float)))
        except Exception as exc:
            if cancel is not None and cancel.is_set():
                raise
            if log:
                log(f"稠密缓存不可用，继续完整 MVS：{exc}")
            cache_dir = None

    p(0.03, "去畸变并准备 MVS 工作区")
    _run(exe, ["image_undistorter", "--image_path", str(image_dir),
               "--input_path", str(sfm.sparse_dir),
               "--output_path", str(workspace / "undistorted"),
               "--output_type", "COLMAP",
               "--max_image_size", str(int(settings.texture_image_size)),
               "--num_patch_match_src_images", str(int(settings.mvs_src_images)),
               "--copy_policy", "copy", "--log_target", "stderr"],
         logs / "undistort.log", cancel, log=log, label="image_undistorter")

    p(0.12, "PatchMatch 立体匹配（GPU）")
    _run(exe, ["patch_match_stereo",
               "--workspace_path", str(workspace / "undistorted"),
               "--workspace_format", "COLMAP",
               "--PatchMatchStereo.max_image_size", str(int(settings.mvs_max_image_size)),
               "--PatchMatchStereo.geom_consistency",
               "true" if settings.mvs_geom_consistency else "false",
               "--PatchMatchStereo.num_iterations", str(int(settings.mvs_iterations)),
               "--PatchMatchStereo.window_radius", str(int(settings.mvs_window_radius)),
               "--PatchMatchStereo.num_samples", str(int(settings.mvs_num_samples)),
               "--PatchMatchStereo.num_threads", str(max(4, int(settings.max_concurrency))),
               "--log_target", "stderr"],
         logs / "patchmatch.log", cancel, log=log, label="patch_match_stereo")

    fused = workspace / "fused.ply"
    p(0.82, "深度图融合为稠密点云")
    _run(exe, ["stereo_fusion",
               "--workspace_path", str(workspace / "undistorted"),
               "--workspace_format", "COLMAP",
               "--input_type", "geometric" if settings.mvs_geom_consistency else "photometric",
               "--output_path", str(fused),
               "--StereoFusion.max_image_size", str(int(settings.mvs_max_image_size)),
               "--log_target", "stderr"],
         logs / "fusion.log", cancel, log=log, label="stereo_fusion")

    p(0.94, "读取稠密点云")
    pcd = None
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(str(fused))
        pts_enu = np.asarray(pcd.points, np.float64)
        cols = np.asarray(pcd.colors, np.float64)
        cols = np.clip(cols * 255.0, 0, 255).astype(np.uint8) if len(cols) else np.zeros((0, 3), np.uint8)
    except Exception:
        data = read_ply_data(fused)
        pts_enu = data["vertices"].astype(np.float64)
        cols = data["colors"] if data["colors"] is not None else np.zeros((len(pts_enu), 3), np.uint8)
    if len(pts_enu) < 1000:
        raise RuntimeError("COLMAP MVS 点云过少，无法继续")
    raw_count = len(pts_enu)
    # PatchMatch 在天空/远景/玻璃处会产生少量飞点；用稳健分位数 + 统计去噪裁剪，
    # 否则 Poisson 包围盒会被拉大数倍，网格与正射都会被“摊平”。
    if len(pts_enu) > 5000:
        keep = np.ones(len(pts_enu), bool)
        for axis in range(3):
            lo, hi = np.percentile(pts_enu[:, axis], [0.2, 99.8])
            pad = max((hi - lo) * 0.02, 0.05)
            keep &= (pts_enu[:, axis] >= lo - pad) & (pts_enu[:, axis] <= hi + pad)
        pts_enu, cols = pts_enu[keep], cols[keep]
        if pcd is not None:
            try:
                pcd = pcd.select_by_index(np.where(keep)[0])
                pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=2.5)
                pts_enu = np.asarray(pcd.points, np.float64)
                c = np.asarray(pcd.colors, np.float64)
                cols = np.clip(c * 255.0, 0, 255).astype(np.uint8)
            except Exception:
                pass
        clean = workspace / "fused_clean.ply"
        try:
            if pcd is not None and len(pcd.points) == len(pts_enu):
                o3d.io.write_point_cloud(str(clean), pcd, write_ascii=False,
                                         compressed=False)
            else:
                cp = o3d.geometry.PointCloud()
                cp.points = o3d.utility.Vector3dVector(pts_enu)
                cp.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
                o3d.io.write_point_cloud(str(clean), cp, write_ascii=False, compressed=False)
        except Exception:
            pass
        if log:
            log(f"稠密点云去噪：{raw_count:,} → {len(pts_enu):,} 点（分位数裁剪 + 统计去噪）")
        if cache_dir is not None and clean.exists():
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cpath = cache_dir / "fused_clean.ply"
                if cpath.exists():
                    cpath.unlink()
                try:
                    os.link(clean, cpath)
                except Exception:
                    shutil.copy2(clean, cpath)
                (cache_dir / "meta.json").write_text(json.dumps({
                    "points_raw": int(raw_count), "points": int(len(pts_enu)),
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "max_image_size": int(settings.mvs_max_image_size),
                    "iterations": int(settings.mvs_iterations),
                    "window_radius": int(settings.mvs_window_radius),
                    "num_samples": int(settings.mvs_num_samples),
                    "geom_consistency": bool(settings.mvs_geom_consistency),
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                _prune_cache(cache_dir.parent, keep=5)
                if log:
                    log(f"稠密结果已写入缓存：{cache_dir.name}（下次相同影像可秒过 MVS）")
            except Exception:
                pass
    # 在 openmvs/ 下提供与平面扫描一致的 dense.ply / 相机 / meta，便于其他工具直接打开
    try:
        dst = workspace.parent / "dense.ply"
        if dst.exists():
            dst.unlink()
        src_ply = workspace / "fused_clean.ply"
        if not src_ply.exists():
            src_ply = fused
        try:
            os.link(src_ply, dst)
        except Exception:
            shutil.copy2(src_ply, dst)
        cams_aligned = _cams_aligned(sfm)
        (workspace.parent / "dense_cameras.json").write_text(
            json.dumps(cams_aligned, ensure_ascii=False, indent=2), encoding="utf-8")
        (workspace.parent / "dense_meta.json").write_text(json.dumps({
            "backend": "COLMAP PatchMatch MVS",
            "points_raw": int(raw_count),
            "points": int(len(pts_enu)),
            "gpu": True,
            "gpu_name": "COLMAP PatchMatch (CUDA)",
            "elapsed_sec": time.time() - t0,
            "workspace": str(workspace),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    from .mvs import _rot_align_up
    r_up = _rot_align_up(np.asarray(sfm.up_vector, np.float64))
    pts_view = (pts_enu @ r_up.T).astype(np.float32)
    try:
        np.savez_compressed(workspace.parent / "dense.npz",
                            points=pts_view, colors=cols,
                            alignment=r_up.astype(np.float32))
    except Exception:
        pass
    if log:
        log(f"COLMAP 稠密点云：{len(pts_view):,} 点，"
            f"范围 {np.ptp(pts_enu, axis=0).round(1).tolist()} m")
    p(1.0, "稠密点云完成")
    return DenseResult(
        points=pts_view, colors=cols,
        point_count_raw=int(raw_count), point_count=int(len(pts_view)),
        voxel_size=0.0, cameras=_cams_aligned(sfm),
        elapsed=time.time() - t0, gpu_used=True, gpu_name="COLMAP PatchMatch (CUDA)",
        up_vector=list(np.asarray(sfm.up_vector, float)))


def run_mesh(sfm, mvs_workspace: Path, dense: DenseResult, workspace: Path,
             settings: Settings, progress=None, log=None, cancel=None) -> MeshResult | None:
    """Poisson 网格 + QEM 简化 + 纹理映射。"""
    t0 = time.time()
    exe = _find_exe(settings)
    mvs_workspace = Path(mvs_workspace)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    logs = workspace / "logs"
    logs.mkdir(exist_ok=True)
    fused = mvs_workspace / "fused.ply"
    if (mvs_workspace / "fused_clean.ply").exists():
        fused = mvs_workspace / "fused_clean.ply"
    if not fused.exists():
        raise RuntimeError("找不到 fused.ply，无法生成 COLMAP 网格")
    p = progress or (lambda *a, **k: None)

    mesh_raw = workspace / "mesh_poisson.ply"
    p(0.08, f"Poisson 网格（octree depth {settings.mesh_depth}）")
    _run(exe, ["poisson_mesher", "--input_path", str(fused),
               "--output_path", str(mesh_raw),
               "--PoissonMeshing.depth", str(int(settings.mesh_depth)),
               "--PoissonMeshing.trim", "5", "--PoissonMeshing.color", "1",
               "--log_target", "stderr"],
         logs / "poisson.log", cancel, log=log, label="poisson_mesher")

    mesh_file = mesh_raw
    try:
        import open3d as o3d
        m = o3d.io.read_triangle_mesh(str(mesh_raw))
        faces = len(m.triangles)
        if log:
            log(f"Poisson 原始网格：{len(m.vertices):,} 顶点 / {faces:,} 面")
        target = int(settings.max_mesh_faces)
        if faces > target * 1.2:
            ratio = max(0.02, min(1.0, target / max(faces, 1)))
            mesh_simplified = workspace / "mesh_simplified.ply"
            p(0.45, f"QEM 简化到约 {target:,} 面")
            _run(exe, ["mesh_simplifier", "--input_path", str(mesh_raw),
                       "--output_path", str(mesh_simplified),
                       "--MeshSimplification.target_face_ratio", f"{ratio:.6f}",
                       "--MeshSimplification.boundary_weight", "1000",
                       "--MeshSimplification.interpolate_colors", "1",
                       "--log_target", "stderr"],
                 logs / "simplifier.log", cancel, log=log, label="mesh_simplifier")
            mesh_file = mesh_simplified
            m = o3d.io.read_triangle_mesh(str(mesh_simplified))
            if log:
                log(f"简化后网格：{len(m.vertices):,} 顶点 / {len(m.triangles):,} 面")
        if not m.has_vertex_normals():
            m.compute_vertex_normals()
        # 写回带法线的 PLY，mesh_texturer 需要几何/法线
        mesh_with_normals = workspace / "mesh_normals.ply"
        o3d.io.write_triangle_mesh(str(mesh_with_normals), m, write_ascii=False,
                                   write_vertex_normals=True,
                                   write_vertex_colors=bool(m.has_vertex_colors()),
                                   compressed=False)
        mesh_file = mesh_with_normals
    except Exception as exc:
        if log:
            log(f"网格简化/法线处理失败，直接使用 Poisson 网格：{exc}")

    uvs = None
    texture = None
    textured_ply = None
    tex_dir = workspace / "textured"
    if settings.texture_mesh:
        p(0.60, "纹理映射（投影原始影像到图集）")
        try:
            from . import night as night_mod
            tex_ws = night_mod.prepare_texture_workspace(
                mvs_workspace / "undistorted", settings, log=log)
            tex_scale = float(getattr(settings, "texture_scale_factor", 1.0) or 1.0)
            tex_scale = max(0.5, min(2.0, tex_scale))
            _run(exe, ["mesh_texturer",
                       "--workspace_path", str(tex_ws),
                       "--input_path", str(mesh_file),
                       "--output_path", str(tex_dir),
                       "--MeshTextureMapping.view_selection_smoothing_iterations",
                       str(int(getattr(settings, "openmvs_mesh_smoothing", 20) or 20)),
                       "--MeshTextureMapping.texture_scale_factor", f"{tex_scale:.4f}",
                       "--MeshTextureMapping.apply_color_correction", "1",
                       "--log_target", "stderr"],
                 logs / "texturer.log", cancel, log=log, label="mesh_texturer")
            plys = sorted(tex_dir.glob("*.ply"))
            pngs = sorted(list(tex_dir.glob("*.png")) + list(tex_dir.glob("*.jpg")),
                          key=lambda q: q.stat().st_size, reverse=True)
            if plys:
                textured_ply = plys[0]
                data = read_ply_data(textured_ply)
                uvs = data.get("uvs")
                if pngs:
                    texture = pngs[0]
                # COLMAP 会按 mesh 面积生成很大的图集（实测 16384×6940）。
                # UV 是归一化坐标，缩放图集不影响映射，但能让 B3DM/PDF 小一个数量级。
                if texture is not None:
                    prepare_texture(texture, int(getattr(settings, "texture_max_size", 4096) or 0),
                                    log=log)
                if uvs is not None and log:
                    log(f"纹理图集：{texture.name if texture else '无'}，"
                        f"UV {uvs.shape}，{texture.stat().st_size / 1024 / 1024:.1f} MB"
                        if texture else f"UV {uvs.shape}")
            else:
                raise RuntimeError("mesh_texturer 未输出 PLY")
        except Exception as exc:
            if log:
                log(f"纹理映射失败，回退顶点色网格：{exc}")
            textured_ply = None
            uvs = None
            texture = None

    # 载入最终网格（纹理 PLY 或普通 PLY）
    src = textured_ply or mesh_file
    data = read_ply_data(src)
    verts_enu = data["vertices"].astype(np.float64)
    faces = data["faces"].astype(np.int32)
    colors = data["colors"]
    normals = data["normals"]
    if uvs is None:
        uvs = data.get("uvs")
    if faces.size and int(faces.max()) >= len(verts_enu):
        faces = faces[faces.max(1) < len(verts_enu)]
    if (normals is None or len(normals) != len(verts_enu)
            or not np.any(np.abs(normals) > 1e-8)):
        # 纹理 PLY 不写法线，用网格几何重新计算（查看器需要法线做轻微明暗）
        try:
            import open3d as o3d
            om = o3d.geometry.TriangleMesh()
            om.vertices = o3d.utility.Vector3dVector(verts_enu)
            om.triangles = o3d.utility.Vector3iVector(faces)
            om.compute_vertex_normals()
            normals = np.asarray(om.vertex_normals, np.float64).astype(np.float32)
        except Exception:
            normals = None

    from .mvs import _rot_align_up
    r_up = _rot_align_up(np.asarray(sfm.up_vector, np.float64))
    verts_view = (verts_enu @ r_up.T).astype(np.float32)
    normals_view = (normals.astype(np.float64) @ r_up.T).astype(np.float32) if normals is not None and len(normals) == len(verts_enu) else None
    if colors is None or len(colors) != len(verts_enu):
        # 从稠密点云补颜色
        from scipy.spatial import cKDTree
        try:
            _, idx = cKDTree(np.asarray(dense.points, np.float64)).query(verts_view, k=1, workers=-1)
            colors = np.asarray(dense.colors, np.uint8)[idx]
        except Exception:
            colors = np.full((len(verts_enu), 3), 180, np.uint8)

    ply_out = workspace / "model_mesh.ply"
    obj_out = workspace / "model.obj"
    try:
        import open3d as o3d
        om = o3d.geometry.TriangleMesh()
        om.vertices = o3d.utility.Vector3dVector(verts_view.astype(np.float64))
        om.triangles = o3d.utility.Vector3iVector(faces)
        om.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
        if normals_view is not None:
            om.vertex_normals = o3d.utility.Vector3dVector(normals_view.astype(np.float64))
        else:
            om.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(ply_out), om, write_ascii=False,
                                   write_vertex_normals=True, write_vertex_colors=True,
                                   compressed=False)
    except Exception as exc:
        if log:
            log(f"写出网格 PLY 失败：{exc}")

    textured_obj = textured_mtl = None
    viewer_texture = texture
    if uvs is not None and len(uvs) == len(verts_enu) and texture is not None:
        try:
            textured_obj, textured_mtl, tex_copy = export_textured_obj(
                verts_enu, faces, uvs, colors,
                normals if normals is not None and len(normals) == len(verts_enu) else None,
                texture, workspace / "model_textured.obj")
            if tex_copy is not None:
                viewer_texture = tex_copy
            if log:
                log(f"纹理 OBJ：{textured_obj.name} + {textured_mtl.name}")
        except Exception as exc:
            if log:
                log(f"纹理 OBJ 写出失败：{exc}")

    # 兼容旧查看器的顶点色 OBJ
    try:
        from .meshing import _write_obj
        _write_obj(obj_out, verts_view.astype(np.float64), faces, colors)
    except Exception:
        pass

    meta = {"vertices": int(len(verts_enu)), "faces": int(len(faces)),
            "textured": bool(textured_obj), "texture": str(viewer_texture) if viewer_texture else "",
            "elapsed_sec": time.time() - t0}
    (workspace / "mesh_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    p(1.0, "网格与纹理完成")
    if log:
        log(f"COLMAP 网格完成：{len(verts_enu):,} 顶点 / {len(faces):,} 面，"
            f"{'带纹理' if textured_obj else '顶点色'}，{time.time() - t0:.1f}s")
    return MeshResult(
        vertices=verts_view.astype(np.float32), triangles=faces,
        colors=colors.astype(np.uint8),
        normals=normals_view if normals_view is not None else np.zeros((0, 3), np.float32),
        ply_path=ply_out, obj_path=obj_out, face_count=int(len(faces)),
        elapsed=time.time() - t0, uvs=uvs,
        texture_path=viewer_texture, textured_obj=textured_obj, textured_mtl=textured_mtl)
