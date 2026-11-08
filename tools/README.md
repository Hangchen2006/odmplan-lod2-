# tools/

## OpenMVS CUDA（稠密）

`openmvs-2.4.0-cuda/` 是官方 **OpenMVS v2.4.0 Windows x64 CUDA** 预编译包：

```text
https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64_CUDA.7z
```

包含 `DensifyPointCloud.exe`、`InterfaceCOLMAP.exe`、`ReconstructMesh.exe`、
`RefineMesh.exe` 等及依赖 DLL。网格纹理由 COLMAP `mesh_texturer` 完成（不用 TextureMesh）。程序默认：

```text
odmplan\tools\openmvs-2.4.0-cuda\DensifyPointCloud.exe
```

`recon/openmvs_mvs.py::find_openmvs()` 的查找顺序：

1. `settings.openmvs_dir`
2. `ODMPLAN_OPENMVS` / `OPENMVS_DIR` / `OPENMVS_PATH`
3. `odmplan\tools\openmvs-*`
4. `..\test\tools\openmvs-*`
5. `PATH` 中的 `DensifyPointCloud`

运行时会自动把 `torch\lib` 加入 DLL 搜索路径（CUDA runtime 来自 PyTorch）。
本包依赖 CUDA 驱动，不需要单独安装 CUDA Toolkit。

OpenMVS 采用 AGPL-3.0，详见 `NOTICE.md`；本仓库只在本机调用其可执行文件。

---

## CUDA COLMAP（SfM / 纹理）

本机已安装 **COLMAP 4.2.1 Windows x64 CUDA**（官方预编译包）：

```text
https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip
```

解压到本目录，得到 `colmap-4.2.1-cuda/`（414 MB 压缩包 → 765 MB，含 `bin/`、`plugins/`、`COLMAP.bat`）。
`bin/colmap.exe` 自带 CUDA（RTX 4070 Laptop 上 GPU SIFT 实测 6 张影像特征+匹配约 0.4 秒）。

程序查找顺序（`recon/cuda_colmap.py::find_colmap`）：

1. 任务参数 `colmap_exe`（界面不会设置，供脚本调用）
2. 环境变量 `ODMPLAN_COLMAP`、`ORBIT3D_COLMAP`、`COLMAP_EXE`
3. `odmplan\tools\colmap-4.2.1-cuda\bin\colmap.exe`  ← 当前生效
4. `..\test\tools\colmap-4.2.1-cuda\bin\colmap.exe`（同级 test 工程，未安装时复用）
5. `PATH` 中的 `colmap`

> 下载提示：GitHub 直连在本机约 34 KB/s（414 MB 要 3 小时以上），
> 用加速前缀 `https://ghfast.top/` + 分段并行下载约 8 分钟；并发过高会被镜像
> 返回 429，建议 8 段以内、失败分段单独重试。

该二进制同时提供真实感链路所需的子命令：

```text
colmap image_undistorter
colmap patch_match_stereo      # GPU 稠密
colmap stereo_fusion
colmap poisson_mesher
colmap mesh_simplifier
colmap mesh_texturer           # 纹理图集 + UV
```
