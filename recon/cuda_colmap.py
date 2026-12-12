# -*- coding: utf-8 -*-
"""CUDA COLMAP frontend (GPU SIFT + GPU matching).

The Python `pycolmap` wheel in this project is CPU-only, but the official COLMAP
Windows CUDA build is a drop-in executable.  We use it only for the GPU-heavy
frontend (feature extraction + feature matching); incremental mapping / BA stays
in pycolmap, which gives us control over the initial pair and avoids the
no-covariance GPS-prior issue.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: 直接复用同级 test 工程里已经下载好的 CUDA COLMAP，避免重复拷贝 35 MB 二进制
SHARED_TOOLS = ROOT.parent / "test" / "tools"


def find_colmap(explicit: str = "") -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = (os.environ.get("ODMPLAN_COLMAP")
           or os.environ.get("ORBIT3D_COLMAP")
           or os.environ.get("COLMAP_EXE"))
    if env:
        candidates.append(Path(env))
    for base in (ROOT / "tools", SHARED_TOOLS):
        candidates += [
            base / "colmap-4.2.1-cuda" / "bin" / "colmap.exe",
            base / "colmap-4.2.1-cuda" / "colmap.exe",
            base / "colmap" / "bin" / "colmap.exe",
            base / "colmap" / "colmap.exe",
        ]
    candidates.append(ROOT / "vendor" / "colmap" / "bin" / "colmap.exe")
    which = shutil.which("colmap")
    if which:
        candidates.append(Path(which))
    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()
    return None


def colmap_info(explicit: str = "") -> dict:
    exe = find_colmap(explicit)
    if exe is None:
        return {"available": False, "path": "", "reason": "未找到 CUDA COLMAP 可执行文件"}
    try:
        out = subprocess.run([str(exe), "--version"], capture_output=True,
                             text=True, timeout=15,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        text = (out.stdout or out.stderr or "").strip().splitlines()
        version = text[0] if text else "COLMAP"
        return {"available": True, "path": str(exe), "version": version}
    except Exception as exc:
        return {"available": False, "path": str(exe), "reason": str(exc)}


def _run(cmd: list[str], log_path: Path, cancel=None, cwd: Path | None = None,
         timeout: float = 1800) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as logf:
        logf.write("\n$ " + " ".join(str(x) for x in cmd) + "\n")
        logf.flush()
        proc = subprocess.Popen(
            [str(x) for x in cmd],
            stdout=logf, stderr=subprocess.STDOUT,
            cwd=str(cwd) if cwd else None,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        start = time.time()
        while True:
            code = proc.poll()
            if code is not None:
                return int(code)
            if cancel is not None and cancel.is_set():
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                raise RuntimeError("用户取消")
            if timeout and time.time() - start > timeout:
                try:
                    proc.kill()
                except Exception:
                    pass
                raise RuntimeError("COLMAP 子进程超时")
            time.sleep(0.2)


def _job_root() -> Path:
    root = ROOT / "cuda_work"
    root.mkdir(parents=True, exist_ok=True)
    return root


def run_frontend(images: list[Path], workspace: Path, settings,
                 progress=None, log=None, cancel=None) -> dict:
    """Create a COLMAP DB with GPU SIFT and GPU matching on selected images."""
    exe = find_colmap(getattr(settings, "colmap_exe", "") or "")
    if exe is None:
        raise RuntimeError("未找到 CUDA COLMAP 可执行文件")
    if not images:
        raise RuntimeError("没有可用的输入影像")

    job = _job_root() / f"job_{int(time.time())}_{os.getpid()}"
    try:
        job.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        job = _job_root() / f"job_{int(time.time())}_{os.getpid()}_{id(images)}"
        job.mkdir(parents=True, exist_ok=True)
    img_dir = job / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    db = job / "database.db"
    log_path = job / "colmap.log"
    try:
        for p in images:
            p = Path(p)
            dst = img_dir / p.name
            try:
                os.link(p, dst)
            except Exception:
                shutil.copy2(p, dst)

        cpu = max(2, min(12, os.cpu_count() or 4))
        base = [str(exe)]
        feat = base + [
            "feature_extractor",
            "--database_path", str(db),
            "--image_path", str(img_dir),
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model",
            str(getattr(settings, "camera_model", "") or "SIMPLE_RADIAL"),
            "--FeatureExtraction.use_gpu", "1",
            "--FeatureExtraction.gpu_index", "0",
            "--FeatureExtraction.max_image_size", str(int(settings.sfm_max_image_size)),
            "--FeatureExtraction.num_threads", str(cpu),
            "--SiftExtraction.max_num_features", str(int(settings.sfm_max_features)),
            "--SiftExtraction.peak_threshold",
            str(float(getattr(settings, "sift_peak_threshold", 0.0045))),
            "--SiftExtraction.estimate_affine_shape", "0",
        ]
        mask_dir = str(getattr(settings, "mask_dir", "") or "")
        if mask_dir and Path(mask_dir).is_dir() and any(Path(mask_dir).glob("*.png")):
            feat += ["--ImageReader.mask_path", mask_dir]
        if progress:
            progress(0.04, "CUDA COLMAP 提取 SIFT 特征")
        if log:
            log(f"CUDA COLMAP: {exe}")
            log("步骤 1/3 · GPU SIFT 特征提取")
        code = _run(feat, log_path, cancel, cwd=exe.parent)
        if code != 0:
            raise RuntimeError(f"CUDA COLMAP feature_extractor 失败（code {code}）")

        common_match = [
            "--database_path", str(db),
            "--FeatureMatching.use_gpu", "1",
            "--FeatureMatching.gpu_index", "0",
            "--FeatureMatching.num_threads", str(cpu),
            "--FeatureMatching.max_num_matches", "16384",
            "--SiftMatching.max_ratio", "0.9",
            "--SiftMatching.max_distance", "0.85",
            "--SiftMatching.cross_check", "1",
            "--TwoViewGeometry.min_num_inliers", "12",
        ]
        spatial = base + [
            "spatial_matcher",
            "--SpatialMatching.ignore_z", "1",
            "--SpatialMatching.max_distance", str(float(settings.spatial_max_distance)),
            "--SpatialMatching.max_num_neighbors",
            str(max(int(settings.match_neighbors), 24 if len(images) >= 100 else 15)),
            "--SpatialMatching.min_num_neighbors", "3",
        ] + common_match
        if progress:
            progress(0.28, "CUDA COLMAP GPS 邻域匹配")
        if log:
            log("步骤 2/3 · GPU 特征匹配（GPS 空间邻域）")
        code = _run(spatial, log_path, cancel, cwd=exe.parent)
        spatial_ok = (code == 0)
        if code != 0:
            if log:
                log("CUDA COLMAP 空间匹配失败，改用顺序匹配")
            seq = base + [
                "sequential_matcher",
                "--SequentialMatching.overlap", str(int(min(20, max(8, len(images) // 3)))),
                "--SequentialMatching.quadratic_overlap", "1",
            ] + common_match
            code = _run(seq, log_path, cancel, cwd=exe.parent)
            if code != 0:
                raise RuntimeError(f"CUDA COLMAP 特征匹配失败（code {code}）")
        elif bool(getattr(settings, "night_mode", False)):
            # 夜间：空间匹配成功后再补一轮顺序匹配，加密弱纹理航带像对
            if log:
                log("夜间模式：CUDA 空间匹配后再补顺序匹配")
            seq = base + [
                "sequential_matcher",
                "--SequentialMatching.overlap", str(int(min(24, max(10, len(images) // 3)))),
                "--SequentialMatching.quadratic_overlap", "1",
            ] + common_match
            seq_code = _run(seq, log_path, cancel, cwd=exe.parent)
            if seq_code != 0 and log:
                log(f"夜间补充顺序匹配返回 code={seq_code}（保留空间匹配结果）")

        if progress:
            progress(0.60, "CUDA COLMAP 匹配完成")
        return {
            "db": db,
            "image_dir": img_dir,
            "log": log_path,
            "job_dir": job,
            "backend": "COLMAP 4.2.1 CUDA (GPU SIFT/match) + PyCOLMAP mapper",
            "gpu": True,
            "spatial_ok": spatial_ok,
        }
    except Exception:
        # 失败时保留日志；目录由调用者/系统临时目录清理
        raise


def cleanup(meta: dict | None):
    if not meta:
        return
    job = meta.get("job_dir")
    if job:
        try:
            shutil.rmtree(job, ignore_errors=True)
        except Exception:
            pass
