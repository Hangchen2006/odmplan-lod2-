# -*- coding: utf-8 -*-
"""odmplan 启动环境自检：Python、依赖、复用资源与默认数据集。"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
RECON_SITE = Path(r"D:\anaconda\envs\recon\Lib\site-packages")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(RECON_SITE) not in sys.path:
    sys.path.append(str(RECON_SITE))


def _check(mod: str, label: str) -> bool:
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "")
        print(f"  [OK]   {label:<30} {mod} {ver}")
        return True
    except Exception as exc:
        print(f"  [FAIL] {label:<30} {mod}: {exc}")
        return False


def main() -> int:
    print("odmplan 环境自检")
    print("=" * 64)
    print("Python:", sys.version.replace("\n", " "))
    print("Executable:", sys.executable)
    print("Platform:", platform.platform())
    print("Project:", ROOT)
    print("Recon site-packages:", RECON_SITE,
          "存在" if RECON_SITE.exists() else "不存在")
    print("-" * 64)
    checks = [
        ("cv2", "OpenCV（影像读写）"),
        ("numpy", "NumPy"),
        ("PIL", "Pillow（XMP / 预览）"),
        ("scipy", "SciPy（补洞 / 去噪）"),
        ("pycolmap", "PyCOLMAP（SfM）"),
        ("open3d", "Open3D（MVS 融合 / 网格）"),
        ("PyQt5", "PyQt5（界面）"),
        ("OpenGL", "PyOpenGL（内置查看器）"),
        ("reportlab", "ReportLab（PDF 报告）"),
        ("tifffile", "tifffile（GeoTIFF）"),
    ]
    failed = sum(0 if _check(mod, label) else 1 for mod, label in checks)
    print("-" * 64)

    # 复用资源
    colmap = ROOT / "tools" / "colmap-4.2.1-cuda" / "bin" / "colmap.exe"
    shared = WORKSPACE / "test" / "tools" / "colmap-4.2.1-cuda" / "bin" / "colmap.exe"
    if colmap.exists():
        print("CUDA COLMAP（本工程）:", colmap)
    elif shared.exists():
        print("CUDA COLMAP（复用 test）:", shared)
    else:
        print("CUDA COLMAP: 未找到（可设 ODMPLAN_COLMAP 指向 colmap.exe）")

    vendor = ROOT / "vendor" / "OpenGL"
    shared_vendor = WORKSPACE / "test" / "vendor" / "OpenGL"
    if vendor.exists():
        print("PyOpenGL（本工程）:", vendor)
    elif shared_vendor.exists():
        print("PyOpenGL（复用 test）:", shared_vendor)
    else:
        print("PyOpenGL: 使用 site-packages 中的版本")

    # 默认数据集
    try:
        from app import default_image_dir
        images = default_image_dir()
        if images:
            count = sum(1 for p in images.iterdir()
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            print(f"默认影像集: {images}  ({count} 张)")
        else:
            print("默认影像集: 未找到 三维建模/ 目录，可在界面中手动选择")
    except Exception as exc:
        print("默认影像集检测失败:", exc)

    # GPU / ODM 模块
    try:
        from recon.gpu_utils import probe_gpu
        info = probe_gpu()
        if info.available:
            print(f"GPU MVS: {info.name}  {info.total_memory_gb} GB  CUDA {info.cuda_version}")
        else:
            print("GPU MVS: 不可用 ->", info.reason or "无 CUDA")
    except Exception as exc:
        print("GPU 检测失败（不影响 CPU 重建）:", exc)
    try:
        from recon.cuda_colmap import colmap_info
        ci = colmap_info()
        print("CUDA COLMAP:", ci.get("version") if ci.get("available") else "不可用",
              "|", ci.get("path") or ci.get("reason", ""))
        if ci.get("available"):
            print("COLMAP 纹理: image_undistorter / poisson_mesher / mesh_texturer 可用")
    except Exception as exc:
        print("CUDA COLMAP 检测失败:", exc)
    try:
        from recon.openmvs_mvs import find_openmvs
        ov = find_openmvs()
        print("OpenMVS CUDA:", "可用" if ov["available"] else "不可用",
              "|", ov.get("dir") or ov.get("reason", ""))
        if ov["available"]:
            print("OpenMVS 稠密: DensifyPointCloud / InterfaceCOLMAP "
                  "（CUDA 版，稠密阶段约 40 秒/48 张）")
    except Exception as exc:
        print("OpenMVS 检测失败:", exc)
    try:
        from odmcompat import photo, options, project, report  # noqa: F401
        print("ODM 兼容层: photo / options / project / report 可导入")
    except Exception as exc:
        print("ODM 兼容层导入失败:", exc)

    print("=" * 64)
    if failed:
        print(f"{failed} 项依赖缺失。请使用 run_app.bat，或按 README 配置环境。")
        return 1
    print("自检通过。双击 run_app.bat 启动界面。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
