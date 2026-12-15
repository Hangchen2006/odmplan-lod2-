# odmplan 无人机照片重建与规则化 LOD2 建筑

当前处于 **V9 内部试用收尾阶段**，暂停新增功能。试用前请阅读[试用范围、已知限制和反馈方式](docs/v9_trial.md)。[V9 验收标准](docs/v9_acceptance.md)和[离线复核说明](docs/v9_review.md)继续用于质量核查。

在 PyQt5 界面选择 DJI 原图目录，确认可见光选片数量和质量档，点击「开始」。程序用 COLMAP 做空三、OpenMVS 做稠密重建，默认按点云提取规则化建筑。热红外和缩略图不作为可见光几何输入。原图保留在原目录。

## 安装和验证

在 Windows x64、Python 3.12 的项目根目录执行以下 PowerShell 命令。使用虚拟环境解释器直接启动可以明确选择运行环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt pytest
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python app.py
```

- Python 包之外还需要配置 [COLMAP 和 OpenMVS](tools/README.md)。本机使用 CUDA COLMAP 4.2.1 和 OpenMVS 2.4.0，分别放在 `tools/colmap-4.2.1-cuda` 和 `tools/openmvs-2.4.0-cuda`，需兼容的 NVIDIA 驱动。Git 不包含这些二进制包。PyTorch 可选回退只适用于支持该路径的模块。
- 照片检门和工厂立面检测优先使用项目根目录下的 `tools/.venv-door/Scripts/python.exe`。本地解释器不存在时，可用 `ODMPLAN_DOOR_PYTHON` 指定外部解释器。环境需要可用的 CUDA、torch、ultralytics 和 transformers。本机虚拟环境共享系统 Python 3.12 的 PyTorch，换机需重建环境。准备 `third_party/archivision_yolo/weights/best.pt` 以及该账户可离线加载的 `IDEA-Research/grounding-dino-tiny` 缓存。工厂立面检测使用 ArchiVision。缺失环境时查看运行日志，不应将示意门窗计作照片证据。
- 默认测试仅收集 `tests/test_*.py`。运行目录、样例数据、模型权重和诊断脚本不随源码分发。

## 输出和复核

每次重建使用独立时间戳目录。打开「历史成果」选择包含 `viewer_data.npz` 的目录，或执行 `python app.py --result "成果目录"`。跨机器传递时保留整个目录，尤其是 OBJ 引用的 MTL 和贴图。检查 `pipeline.log`、`opensfm/sfm_summary.json`、`report.json`，以及实际生成的 OBJ、点云、正射、DSM、PDF 和启用的 3D Tiles。仅看到进度完成不足以证明所有导出均成功。

- GUI 默认 `mesh_style=lod2`。点击「开始」后，规则化建筑按楼栋和部件从原始照片取色。墙、屋面、门、玻璃、铺装和绿地使用平涂材质，窗框等细节沿用标准色。相机缺失、遮挡严重或不同机位的颜色无法相互印证时保留标准色。详细模型见 `odm_texturing/model_detailed.obj` 和同名 MTL，不另存照片贴图版。
- `odm_texturing/mesh_meta.json` 的 `materials` 按材质记录 RGB、有效视图数和采信的照片名。取色反映拍摄时的光照，阴影、反光和遮挡可能影响结果。历史成果继续使用生成时的颜色。
- 工业立面用多张照片确认独立窗和卷帘门，卷帘门另用点云估计的墙面整流。弱覆盖区不按对称关系补门窗。开启立面细节后，仅为已确认的窗添加标准窗框、中梃和窗台。可在 `odm_texturing/facade_evidence/openings.json` 核对墙面起终点、局部边框和来源视图。
- 夜景开启增强或掩膜后，若有初始像对且固定 RTK 至少 10 张并占选片 80% 以上，程序自动使用局部 ENU 位置软约束，默认夜间标准差至少 1.5 米。显式强制先验时按配置分档。优先固定有 EXIF 先验的焦距。夜景自动约束分支要求固定解覆盖至少 90%、其中内点至少 90%、相机中心 RMSE 不超过 2 米。失败会重试，仍不通过则在稠密前停止。该残差来自参与建图的相机，不能替代独立控制点测量。
- 复跑要保留原图哈希、选片清单、运行参数和软件版本。比较立面算法时固定同一份 `openmvs/dense.npz`、`dense_cameras.json` 和原图。重新空三可能改变局部墙线与窗数。

## 兼容流程及历史参考

下文的 ReconstructMesh、耗时、旧机器路径和预生成样例来自早期有机网格流程。默认 LOD2 使用上面的说明，仓库不附带示例成果。

## 2. 复用了哪些已有资源

“尽可能复用”在工程里是具体的：

| 资源 | 复用方式 |
|---|---|
| `test/recon/` 的 SfM / 网格 / B3DM / 查看器 | 复制到 `odmplan/recon/`，按影像模式裁剪参数，算法与阈值保持不变 |
| `tools/colmap-4.2.1-cuda/` | 官方 **COLMAP 4.2.1 Windows x64 CUDA** 预编译包（`colmap-x64-windows-cuda.zip`，414 MB → 解压 765 MB），提供 `image_undistorter` / `patch_match_stereo` / `stereo_fusion` / `poisson_mesher` / `mesh_simplifier` / `mesh_texturer`；`find_colmap()` 优先用它，也兼容 `..\test\tools\...` 与 `ODMPLAN_COLMAP` 覆盖 |
| `tools/openmvs-2.4.0-cuda/` | 官方 OpenMVS v2.4.0 Windows x64 CUDA 预编译包（DensifyPointCloud / InterfaceCOLMAP / ReconstructMesh），约 72 MB；稠密与网格由此提供 |
| `test/vendor/OpenGL` | 本工程没有 `vendor/` 时自动加入 `..\test\vendor`；本机 PyOpenGL 3.1 也可直接用 |
| `D:\anaconda\envs\recon\Lib\site-packages` | `run_app.bat` 与 `check_env.py` 直接挂到 `PYTHONPATH`（pycolmap / open3d / tifffile / reportlab） |
| `三维建模/` 影像 | 原地读取；运行目录只写清单与联系表 |
| `test/output/drone_building_cuda_20261023` | 可用“历史成果”直接载入对比（同一份数据、同一套引擎） |
| `ODM-master` 源码 | 移植元数据、选项、工程目录、DEM/正射、报告逻辑（见第 10 节） |

因此本工程**没有重复下载 COLMAP、没有重复安装依赖、没有复制 500 MB 原始影像**；
新增的只有官方 OpenMVS Windows x64 CUDA 预编译包（约 72 MB）。

---

## 3. 与 `test` 的差异

`test` 是“视频 + 无人机影像”双模式；`odmplan` 只保留影像链路，并把 ODM 的交付物补齐：

| 能力 | `test` | `odmplan` |
|---|---|---|
| 输入 | 视频 / 影像文件夹 | **仅影像文件夹**（自动发现 `三维建模/`） |
| 阶段 | 6 阶段 | **7 阶段**（新增“正射与高程”） |
| 正射影像 | — | **`odm_orthophoto/odm_orthophoto.tif`**（GeoTIFF + PNG） |
| DSM | — | **`odm_dem/dsm.tif`**（GeoTIFF + 晕渲预览） |
| 稠密 MVS | Python 平面扫描（CPU/GPU） | **OpenMVS CUDA `DensifyPointCloud`**（48 张约 39 秒 / 130 万点），失败可回退 COLMAP PatchMatch / 平面扫描 |
| 表面纹理 | 顶点色 | **真实影像纹理图集**（OBJ+MTL+PNG、查看器实时采样、B3DM 内嵌纹理） |
| ODM 参数 | — | `feature-quality` / `pc-quality` / `mesh-size` / `ortho` / `dem` |
| 工程目录 | `colmap/` | `opensfm/` `openmvs/` `odm_texturing/` `odm_georeferencing/` `odm_orthophoto/` `odm_dem/` `odm_report/` |
| 报告 | `report.json` | **`odm_report/report.pdf` + `stats.json` + `shots.geojson`** |
| 历史成果 | 支持 | 支持（`viewer_data.npz`，也兼容 `test` 的输出） |

---

## 4. 快速开始

### 方式一：双击启动（推荐）

```text
odmplan\run_app.bat
```

启动器会**自动挑选可用解释器**（依次探测候选路径，并用 `PyQt5 + PyOpenGL + cv2 + numpy + Pillow` 实际试导入，第一个通过的就用），
换机器拷贝工程后不需要再手改路径。当前本机实际生效的配置：

- Python：`C:\Users\admin\AppData\Local\Programs\Python\Python312\python.exe`（3.12.6）
- 重建依赖：上面这个 Python 的 site-packages（`pycolmap 4.2.1` / `open3d 0.20.0` / `tifffile` / `reportlab`，用 `--user` 装到 `%APPDATA%\Python\Python312`）
- 若存在 `D:\anaconda\envs\recon\Lib\site-packages` 会自动追加到 `PYTHONPATH`
- CUDA COLMAP / OpenMVS：本工程 `tools/` 自带（COLMAP 4.2.1 CUDA + OpenMVS 2.4.0 CUDA），不依赖外部工程
- PyOpenGL：优先本工程 `vendor`，其次 `..\test\vendor`，否则用 site-packages

> 启动器只硬性要求界面依赖；`pycolmap / open3d / tifffile / reportlab` 缺失时只告警，窗口仍能打开（但“开始影像建模”会失败）。

### 方式二：命令行

```powershell
cd D:\pycharm\PythonProject_SOFT\odmplan
$env:PYTHONPATH = "$PWD;..\test\vendor;D:\anaconda\envs\recon\Lib\site-packages"
& D:\anaconda\envs\pytorch\python.exe app.py
```

直接打开默认影像文件夹 + 已有成果：

```powershell
& D:\anaconda\envs\pytorch\python.exe app.py `
  --images "D:\pycharm\PythonProject_SOFT\三维建模\正常图片" `
  --result "D:\pycharm\PythonProject_SOFT\odmplan_lod2\output\night_demo\night_scene"
```

### 环境自检

```powershell
$env:PYTHONPATH = "$PWD;..\test\vendor;D:\anaconda\envs\recon\Lib\site-packages"
& D:\anaconda\envs\pytorch\python.exe check_env.py
```

会检查依赖、CUDA COLMAP 复用路径、PyOpenGL、GPU 与默认数据集。

---

## 5. 操作步骤

1. 启动后默认载入 `三维建模/正常图片`（143 张可见光）；也可拖入文件夹；
2. 选择质量预设：**快速预览 / 标准 / 精细**；
3. “最多影像”默认 **80**（80 张是速度与覆盖的平衡点；要全量改成 143）；
4. 可选：展开“高级 ODM 参数”调整 `feature-quality`、`pc-quality`、`mesh-size`、正射 / DSM 分辨率；
5. 点击 **开始影像建模**；
6. 等待 7 个阶段完成（OpenMVS 稠密约 40–60 秒，ReconstructMesh + 纹理约 1.5 分钟；48 张全程约 3–4 分钟）；
7. 在“三维模型 / 正射与 DSM / 影像总览”之间切换查看；
8. 点击 **质量报告** 打开 `odm_report/report.pdf`，或 **打开成果** 打开工程目录；
9. 以后可用 **历史成果** 重新载入任意一次运行（含 `test` 工程的成果）。

![影像总览](screenshots/04_images.png)

---

## 6. 成果目录

每次运行新建 `output/<工程名>_<时间戳>/`：

```text
drone_openmvs_mesh_demo/
├─ images/README.txt         说明原始影像未复制（清单见 images.json）
├─ dense.ply                 稠密点云（成果根目录，便于直接用 CloudCompare 打开）
├─ model_mesh.ply / model.obj 带顶点色网格
├─ model_textured.obj / .mtl / *_texture.png  真实影像纹理模型（Blender / MeshLab 可直接打开）
├─ viewer_data.npz           内置查看器数据（点云 / 网格 / 相机轨迹）
├─ contact_sheet.jpg         本次使用的影像联系表
├─ thumbnail.jpg             首张影像缩略图
├─ images.json               本次选用的影像清单
├─ capture_metadata.json     全部影像的 XMP/EXIF/RTK/云台/焦距
├─ options.json              ODM 风格参数清单
├─ report.json               完整工程报告（含 bbox、耗时、误差）
├─ README.txt                单次成果说明
│
├─ opensfm/                  空三
│  ├─ database.db            COLMAP 数据库
│  ├─ sparse/0/              COLMAP 稀疏模型（cameras/images/points3D）
│  ├─ sparse.ply             稀疏点云
│  ├─ sfm_summary.json       注册数、像对数、重投影误差、RTK Sim3
│  └─ cuda_colmap.log        CUDA 前端日志
├─ openmvs/                  OpenMVS CUDA 稠密
│  ├─ dense.ply / dense.npz
│  ├─ dense_cameras.json
│  ├─ dense_meta.json        GPU、耗时、点数
│  ├─ openmvs/               undistorted/、scene.mvs、scene_dense.ply、logs/
│  └─ colmap_mvs/            （回退）PatchMatch 工作区
├─ odm_texturing/            网格
│  ├─ model_mesh.ply
│  ├─ model.obj
│  ├─ model_textured.obj     带 UV 的纹理模型
│  ├─ model_textured.mtl
│  ├─ model_textured_texture.png  纹理图集
│  └─ mesh_meta.json
├─ odm_georeferencing/
│  ├─ coords.txt             局部 ENU 原点（lon/lat/alt）与尺度
│  └─ georef.json            Sim3 旋转/平移、RMSE、内点数
├─ odm_orthophoto/
│  ├─ odm_orthophoto.tif     GeoTIFF（RGBA，WGS84 线性近似）
│  ├─ odm_orthophoto.png     预览
│  └─ bounds.json            东/北范围与经纬度范围
├─ odm_dem/
│  ├─ dsm.tif                GeoTIFF float32（nodata = -9999）
│  ├─ dsm_preview.png        高程配色 + 晕渲
│  └─ bounds.json
├─ odm_report/
│  ├─ report.pdf             A4 质量报告（reportlab + 内置宋体）
│  ├─ report.html            离线图文报告
│  ├─ stats.json             ODM 风格统计树
│  ├─ shots.geojson          相机中心（WGS84，可在 QGIS 打开）
│  ├─ refill_suggestions.json  空洞/航向缺口补飞建议
│  └─ refill_suggestions.geojson 补飞点（WGS84）
└─ 3dtiles/
   ├─ tileset.json
   ├─ model.b3dm             整模兼容块（始终写出）
   └─ tile_x_y.b3dm          （可选）XY 分块，大场景 auto/grid
```

> 根目录的 `dense.ply` / `model_mesh.ply` / `model.obj` 是指向 ODM 子目录的**硬链接**
> （跨卷或权限不足时自动改为复制），因此既能按 ODM 目录交付，也能按 `test` 习惯直接打开。

---

## 7. ODM 参数映射

界面里的参数与 ODM 命令行同名，写进 `options.json`：

| 界面 / options.json | ODM 选项 | 默认 | 作用 |
|---|---|---:|---|
| `feature_quality` | `--feature-quality` | high | SIFT 特征质量档位 |
| `pc_quality` | `--pc-quality` | medium | 稠密点云质量档位 |
| `mesh_size` | `--mesh-size` | 500000 | 网格目标面数 |
| `mesh_octree_depth` | `--mesh-octree-depth` | 11 | 回退 Poisson 的八叉树深度 |
| `orthophoto_resolution` | `--orthophoto-resolution` | 5.0 | 正射影像 cm/px |
| `dem_resolution` | `--dem-resolution` | 10.0 | DSM cm/px |
| `max_concurrency` | `--max-concurrency` | 8 | 并行线程 |
| `auto_boundary` | `--auto-boundary` | true | 用航迹限制有效范围（本工程恒开） |
| `3d_tiles` | `--3d-tiles` | true | 输出 3D Tiles |
| `x_odmplan.mvs_backend` | —（扩展） | openmvs | `openmvs` DensifyPointCloud / `colmap` PatchMatch / `sweep` 平面扫描 |
| `x_odmplan.openmvs_dir` | —（扩展） | 自动 | OpenMVS CUDA 目录，默认 `tools/openmvs-2.4.0-cuda` |
| `x_odmplan.openmvs_cuda_device` | —（扩展） | 0 | CUDA 设备号（0 起） |
| `x_odmplan.openmvs_mesh` | —（扩展） | true | 用 OpenMVS `ReconstructMesh` 代替 COLMAP Poisson |
| `x_odmplan.openmvs_refine_mesh` | —（扩展） | true | ReconstructMesh 后跑 RefineMesh（失败沿用原网格） |
| `x_odmplan.tiles_mode` | —（扩展） | auto | `auto`/`single`/`grid`：大场景自动 XY 分块 3D Tiles |
| `x_odmplan.openmvs_mesh_smoothing` | —（扩展） | 20 | COLMAP `mesh_texturer` 视图平滑次数 |
| `x_odmplan.mvs_max_image_size` | —（扩展） | 1200 | 稠密最大分辨率（OpenMVS `--max-resolution`） |
| `x_odmplan.texture_image_size` | —（扩展） | 3000 | 纹理采样影像长边 |
| `x_odmplan.texture_max_size` | —（扩展） | 4096 | 图集最大边长（超出自动缩放） |

质量预设：

| 预设 | 最多影像 | feature-quality | pc-quality | 稠密分辨率 | 纹理影像 | 网格 | 正射 / DSM |
|---|---:|---|---|---:|---:|---:|---|
| 快速预览 | 48 | medium | low | 800 px | 2000 px | ReconstructMesh 30 万面 | 10 / 20 cm |
| 标准 | 80 | high | medium | 1200 px | 3000 px | ReconstructMesh 50 万面 | 5 / 10 cm |
| 精细 | 143 | ultra | high | 1600 px | 4000 px | ReconstructMesh 80 万面 | 3 / 5 cm |

> `options.json` 是 **参数清单**，字段命名对齐 ODM，方便把同一组值抄到真正的 ODM 命令行；
> 它不是 ODM 工程文件，ODM 不会直接读取本文件的扩展字段。
>
> `orthophoto-resolution` / `dem-resolution` 是**目标值**：程序会按稠密点云的平均点距自动抬升
> （类似 ODM 的 GSD 上限），避免远细于点云的栅格把噪声放大。`report.json`、`bounds.json`
> 同时记录 `resolution_m` 与 `requested_resolution_m`，界面与 PDF 会标注“点距限制”。

---

## 8. 流水线

```text
影像文件夹
  │  扫描 EXIF/XMP；按波段分组（_V / _T）；按时间航段分层抽样
  ▼
选定影像 + RTK/GPS/云台/焦距
  │  CUDA COLMAP GPU SIFT + GPS 空间邻域匹配（失败自动回退 CPU）
  │  PyCOLMAP 增量建图 + 全局 BA（EXIF 焦距先验时固定焦距）
  ▼
稀疏模型（任意尺度）── RTK Sim3 稳健配准 ──▶ 局部 ENU 米制坐标
  │  COLMAP image_undistorter（OpenMVS 输入，2000–4000px 长边）
  │  OpenMVS InterfaceCOLMAP → scene.mvs
  │  OpenMVS CUDA DensifyPointCloud（--max-resolution 1000/1200/1600）
  ▼
稠密点云（scene_dense.ply，百万级点；失败回退 COLMAP PatchMatch / 平面扫描）
  │  OpenMVS ReconstructMesh（Delaunay + close-holes）
  │  OpenMVS RefineMesh（可选，失败则沿用原网格）
  │  COLMAP mesh_texturer（视图平滑，单图集）
  ▼
带真实影像纹理的网格（OBJ+MTL+PNG；查看器实时采样）
  │  3D Tiles：单块或 XY 分块 B3DM（tiles_mode=auto/single/grid）
  │  网格真正射：立面剔除 + 正下视优先采色（屋顶也可强制下视）
  │  GeoTIFF + 补飞建议（refill_suggestions.json / .geojson）
  ▼
正射影像 + DSM + PDF/HTML 报告 + viewer_data.npz
```

### 正射/DSM 如何生成

有带 UV 的纹理网格时（`model_textured.obj` + 图集），优先对网格做**俯视射线 / z-buffer**：

- 每个像素取最高命中面片；**倾角大于约 60° 的立面不采色**（近似真正射，减少侧墙摊平），高程仍写入 DSM；
- **倾角大于约 45°、缓坡屋顶（默认 ≤25°）或没有图集色**的像素，改从光轴接近正下视（默认 ≤30°）且未被遮挡的影像取色；
- 采色空洞用**距离 + 深度门控**补洞（默认约 1.35 m / |dz|≤1.5 m），避免屋顶色糊到地面；
- `bounds.json`：`source=mesh_true_ortho`（真正射路径生效）或 `mesh_texture`，并记录 `facade_pixel_ratio`、`fill_*`、`nadir_*`。

无可用纹理网格时回退稠密点云栅格化（`source=pointcloud`）。

仍是轻量化 GeoTIFF，**不是**测绘产线多视真正射；但遮挡与立面处理优于纯点云栅格。

---

## 9. 实测（本机）

数据：`三维建模/正常图片`（143 张可见光，4032×3024，RTK 143 张）
参数：标准预设，最多 **48 张**，OpenMVS CUDA 1000px，ReconstructMesh 50 万面，纹理 8192
预生成成果：日间完整成果在父工程 `..\odmplan\output\openmvs_demo\drone_openmvs_mesh_demo/`；
历史测试使用的成果是夜间 `output/night_demo/night_scene/`（“历史成果”可直接载入）。

| 项目 | 结果 |
|---|---|
| 可用影像 | 143 张（热红外 0；若选完整 DJI 目录则另有 143 张 `_T` 被忽略） |
| 本次使用 | 48 张，3 条航段（正射 + 两段 45° 倾斜） |
| 有效像对 | 432 |
| 空三注册 | **48 / 48** |
| 稀疏点 | 39,057 |
| 重投影误差 | 1.178 px |
| RTK Sim3 | 相机中心 RMSE **0.476 m** |
| SfM 耗时 | 60.2 s |
| **OpenMVS 稠密** | **51.7 s**（去畸变 6.7 + InterfaceCOLMAP 0.3 + Densify 39.3 + 去噪） |
| 稠密点云 | 原始 1,336,637 → 去噪后 **1,289,633 点** |
| **OpenMVS 网格** | ReconstructMesh 58 s，`--decimate 0.31` → **49.4 万面 / 38.9 万顶点** |
| 纹理 | COLMAP `mesh_texturer`（视图平滑 20）→ **8192×5261 图集** |
| 网格阶段合计 | **86.3 s**（ReconstructMesh + 纹理 + 解析） |
| 正射影像 | **1850×1425 px · 12.0 cm/px**，有效 83% |
| DSM | **1296×998 px · 17.1 cm/px**，高差 28.8 m |
| 3D Tiles | 45.4 MB（带纹理 B3DM） |
| **总耗时** | **3.4 分钟**（206 s） |
| GPU | RTX 4060 Laptop 8 GB，CUDA 12.4，PyTorch 2.6.0+cu124 |

![OpenMVS ReconstructMesh + COLMAP 纹理](screenshots/12_final.png)

![正射影像](screenshots/02_ortho.png)

![DSM 晕渲](screenshots/03_dsm.png)

![质量报告](screenshots/05_report.png)

![顶视：屋面、道路、车辆与太阳能板来自真实影像纹理](screenshots/06_top.png)

> 正射分辨率被自动抬到 12.0 cm：去噪后点云平均点距 0.17 m，按 5 cm 栅格化只会放大单点噪声。

对比上一版 **OpenMVS 稠密 + COLMAP Poisson**：同 48 张、4.6 分钟、49.9 万面、152.5 s 网格；
现在用 `ReconstructMesh` 替代 Poisson + QEM，网格阶段从 **152.5 s 降到 86.3 s**，整次 **4.6 → 3.4 分钟**。
网格边界比 Poisson 干净，但 Delaunay 对弱纹理/树冠仍会产生少量孔洞；纹理使用 COLMAP 视图平滑，
避免 OpenMVS `TextureMesh` 在 8192 图集里产生过碎的小图块。

---

## 9.1 夜间模式

高级参数里三个开关互相独立：

- **夜间影像增强（去模糊 + CLAHE）**
- **夜间自动 mask（过曝灯光 / 暗天空）**
- **强制使用照片 RTK/GPS/姿态空间先验**

任一增强或 mask 打开即启用夜间档案（`Settings.apply_night_profile()`）；强制先验开关保持独立，满足上述固定解条件时另有自动软约束。

处理链：

```text
原始夜间 JPG
  → 缩到工作长边（约 1400–2000）+ 多线程 denoise/CLAHE/unsharp（可缓存）
  → 自适应 mask：过曝/天空阈值随亮度分位数变化
  → 用 PIL 写回 EXIF GPS/焦距（COLMAP 仍能生成 pose prior）
  → GPS 空间匹配；像对偏少时再补顺序匹配（CUDA 路径夜间也会补一轮）
  → WGS84 → 局部 ENU；σ 按 RTK/GPS 质量自动分档（night_prior_sigma_mode=auto）
  → COLMAP 增量建图 + 位置先验 BA
  → OpenMVS 稠密（夜间略降分辨率、提高 views_fuse）+ ReconstructMesh
  → COLMAP 纹理：过曝占比过高的视图压暗后再贴图
  → 报告写入夜间 KPI（增强耗时、mask 保有率、先验 σ、注册率、RTK RMSE）
```

### 夜景图 A/B（`D:\odmplan_lod2\夜景图`，23 张，全流程）

脚本：`python tools/night_ab_compare.py`。摘要见 `output/night_ab_*/compare_summary.json`。

| 标签 | 增强 | mask | 先验 | 注册率 | RTK RMSE | mask 保有 | 增强耗时 |
|---|:-:|:-:|:-:|---:|---:|---:|---:|
| off | | | | 100% | 14.66 m | — | — |
| full（调参前） | ✓ | ✓ | ✓ | **65%** | 8.69 m | 94% | 14.9 s |
| enh_mask | ✓ | ✓ | | 65% | 0.10 m* | 94% | 14.7 s |
| enh_prior | ✓ | | ✓ | 100% | 14.06 m | — | 14.4 s |
| mask_prior | | ✓ | ✓ | 100% | 26.02 m | 93% | 1.2 s |
| **full（soft mask 后）** | ✓ | ✓ | ✓ | **100%** | **14.67 m** | **98%** | 15.4 s |

\* 部分注册时的 Sim3 RMSE 不可与全注册直接比。

结论：增强与 mask 联用时需 **soft mask**（更弱过曝膨胀），否则注册率会掉到约 65%。调参后 full 恢复 23/23；本集 RMSE 约 14–15 m（与 off / enh_prior 同量级），未回到旧文档中的 1.35 m（该值来自更早实现与不同配准条件）。推荐排查时优先试 **enh_prior** 或调参后的 **full**。

![夜间模式](screenshots/night_scene.png)

说明：

- 夜间影像本身纹理弱、噪点高，**约 1.35 m RMSE 仍不是测绘级**；但相比无夜间档案的错位已明显收敛。
- `mask_keep_ratio` 过低时日志会告警，避免暗立面被过度屏蔽；可关 mask 仅保留增强+先验。
- COLMAP 的 WGS84 prior 不能直接混用经纬度和米制；本实现先转局部 ENU，再按影像质量写协方差。
- 若不想用先验 BA，可手动取消“强制空间先验”，仍保留 mask/去模糊和 RTK Sim3。
- 日间不勾选夜间时，质量预设与匹配行为与原先一致。


---

## 10. 从 ODM-master 移植了什么

| ODM 源文件 | odmplan 对应 | 说明 |
|---|---|---|
| `opendm/photo.py` | `odmcompat/photo.py` | EXIF SubIFD + DJI XMP；RTK 标准差、云台、35mm 等效焦距、`_T`/`_V` 波段、`has_gps()`/`is_thermal()` |
| `opendm/config.py` + `settings.yaml` | `odmcompat/options.py` | `feature-quality` / `pc-quality` / `mesh-size` / `ortho` / `dem` 命名、档位与 `options.json` |
| `stages/dataset.py` | `odmcompat/project.py` | 数据集扫描、波段分组、工程目录树 |
| `opendm/types.py` 工程目录约定 | `odmcompat/project.py::ProjectTree` | `opensfm/openmvs/odm_orthophoto/...` |
| `stages/odm_georeferencing.py` | `odmcompat/project.py` | `coords.txt` + `georef.json`（本工程用局部 ENU） |
| `stages/odm_dem.py` / `stages/odm_orthophoto.py` | `recon/orthophoto.py` | 成果命名、`dsm.tif` / `odm_orthophoto.tif`、GeoTIFF 标签 |
| `stages/odm_report.py` | `odmcompat/report.py` | `stats.json`、`shots.geojson`、`report.pdf` |

**没有直接 import ODM**：ODM 的 `photo.py` 依赖 `exifread`、`xmltodict`、`opensfm`，
`config.py` 依赖 `pyodm`，这些组件本机都没有安装。移植时用 Pillow / numpy 重写了同语义逻辑，
字段名保持一致，方便对照和把参数带到 ODM。

> ODM 采用 **AGPL-3.0**。本工程对 ODM 逻辑是“参考 + 重写”，不是二进制分发；
> 若要把本工程用于对外交付，请保留本节与 `README` 的出处说明，并按 AGPL 评估义务。

---

## 11. 已知限制

1. **不是测绘级成果**：RTK 配准误差约 0.48 m（相机中心），不能直接用于竣工测量、土方或产权边界。
2. **真正射仍是近似**：网格路径会优先正下视采色并剔除陡立面，但不是测绘产线多视真正射；弱纹理屋顶仍可能模糊。
3. **边缘/树冠孔洞**：RefineMesh / close-holes 可修补小洞；大片未覆盖、树冠与遮挡边界仍可能留孔。报告内「补飞建议」可提示缺口方位。
4. **SfM/BA 在 CPU**：CUDA COLMAP 只加速 SIFT/匹配；增量建图 / BA 仍是 CPU；稠密与网格由 OpenMVS CUDA 负责。
5. **没有语义/BIM**：不输出墙面、门窗、楼层、IFC；树、车、地面都作为真实表面保留。
6. **热红外不参与几何**：`_T` 影像尺寸与可见光不同，混用会破坏相机模型，因此只做记录。
7. **网格仍是主要耗时**：RefineMesh 会加长时间；纹理统一用 COLMAP mesh_texturer 单图集。
8. **B3DM 纹理是图集**：内嵌图集，无独立照片、无 PBR / 法线贴图；大场景可自动 XY 分块，但仍共享同一图集字节。
9. **模型边缘可能有黑洞**：影像未覆盖的屋面/立面不会被 Delaunay 补面；增加倾斜带或按补飞建议补飞可改善。
10. **纹理有接缝**：多视角颜色校正后仍可能在 UV 边界出现亮度差；黑边已用邻域颜色填补。

---

## 12. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| 双击启动黑框闪退 | 运行 `check_env.py`；确认 `run_app.bat` 里的 `call :try` 候选路径 |
| 启动器报 `No usable Python 3.12 found` | 没有满足 `PyQt5 + PyOpenGL + cv2 + numpy + Pillow` 的解释器；按提示 `pip install -r requirements.txt` |
| `open3d` 报 `DLL load failed while importing pybind` | PyQt5 与 open3d 自带 Qt5 运行时冲突：**必须先 import open3d 再 import PyQt5**。`app.py` 已在导入 PyQt5 之前预加载 open3d；自写脚本时同样注意顺序 |
| pip 装包报 `WinError 5 拒绝访问`（如 jedi/RECORD） | 目标 site-packages 被其他程序占用；改用 `pip install --user ...` 装到用户目录 |
| PyPI 官方源只有几十 KB/s | 换镜像：`-i https://mirrors.cloud.tencent.com/pypi/simple` |
| `pycolmap` 导入失败 | 必须用 Python 3.12；3.13 无法加载本机 cp312 的 pycolmap |
| 3D 区域全黑 | 检查 OpenGL 3.3 驱动；远程桌面 / 虚拟机可能不支持 Core Profile |
| 提示“可用影像仅 N 张” | 文件夹里需要至少 6 张可见光；热红外不能单独建图 |
| 空三注册不足 50% | 减少“最多影像”到 48–80；确认影像有重叠、有 GPS |
| 点云有长条/鬼影 | 弱纹理、重复屋面、远背景；已加高度与一致性过滤，仍可能有残留 |
| 网格呈波浪/气泡 | 多为回退到 COLMAP Poisson 时的弱纹理外延；正常 OpenMVS ReconstructMesh 不应出现 |
| 正射影像有大片空白 / 很糊 | 点云覆盖不足或点距偏大；增加“最多影像”、提高 `pc-quality`，或接受程序自动抬升的分辨率（见 `bounds.json` 的 `resolution_capped`） |
| MVS 阶段 GPU 跑 15–25 分钟 | 说明用的是 COLMAP PatchMatch 回退；正常 OpenMVS 稠密约 40–60 秒 |
| 模型边缘有黑洞 / 缺面 | 影像未覆盖或被遮挡；补飞/增加影像，Delaunay 无法凭空补出真实表面 |
| 纹理图集过大 / 显存占用高 | 程序会把图集压到 `texture_max_size`（默认 4096），3D Tiles 与 PDF 也随之缩小 |
| `CUDA COLMAP 未安装` | 确认 `..\test\tools\colmap-4.2.1-cuda\bin\colmap.exe` 存在；或设 `ODMPLAN_COLMAP` |
| GPU 显存不足 / CUDA OOM | 程序自动回退 CPU；也可取消 GPU 或减少影像 |
| 中文路径下 Open3D 读写失败 | Open3D 对部分中文路径不兼容；影像路径可中文，成果目录建议英文 |
| 取消后残留半成品目录 | 子进程被终止时当前 run 目录会保留一半；重新运行会新建目录 |
| 报告 PDF 中文变成方块 | 优先用 Windows 微软雅黑；若字体缺失会退回 `STSong-Light`，再失败则只写 `report.html` |

---

## 13. 目录结构

```text
odmplan/
├─ app.py                       PyQt5 主界面（影像 / 正射 / 影像总览 / 日志）
├─ run_app.bat                  Windows 一键启动
├─ check_env.py                 环境自检（依赖 / COLMAP / GPU / 数据集）
├─ requirements.txt
├─ VERSION
├─ odmcompat/                   ODM 兼容层（从 ODM-master 移植）
│  ├─ photo.py                  EXIF/XMP/RTK/云台/波段/焦距
│  ├─ options.py                ODM 选项与预设 + options.json
│  ├─ project.py                数据集扫描、工程目录、coords/georef/shots
│  └─ report.py                 stats.json / report.html / report.pdf
├─ recon/                       重建引擎（复用 test/recon）
│  ├─ config.py                 影像模式 Settings + 三档预设
│  ├─ dji.py                    XMP/RTK、航段抽样、Sim3 配准
│  ├─ sfm.py                    COLMAP / PyCOLMAP 空三
│  ├─ cuda_colmap.py            CUDA COLMAP 前端（自动复用 test/tools）
│  ├─ gpu_utils.py              CUDA 探测
│  ├─ mvs.py                    CPU / GPU 平面扫描 MVS（回退）
│  ├─ colmap_mvs.py             COLMAP PatchMatch（回退）+ Poisson + 纹理映射
│  ├─ openmvs_mvs.py            OpenMVS CUDA 稠密 + ReconstructMesh 网格 + 纹理
│  ├─ meshing.py                Open3D Poisson + QEM + OBJ/PLY（回退）
│  ├─ orthophoto.py             正射影像 + DSM GeoTIFF（含真正射选色）
│  ├─ b3dm.py                   3D Tiles 1.0 B3DM/GLB（单块/分块）
│  ├─ coverage_tips.py          空洞/航向缺口补飞建议
│  ├─ viewer.py                 QOpenGLWidget 查看器
│  ├─ job_runner.py             独立进程重建入口（可被 GUI kill）
│  └─ pipeline.py               7 阶段流水线
├─ tools/README.md              说明如何复用 / 迁移 CUDA COLMAP
├─ screenshots/                 界面与成果截图
└─ output/                      每次运行一个时间戳目录
```

---

## 14. 旧环境依赖记录

- Python 3.12（`D:\anaconda\envs\pytorch\python.exe`）
- 重建：`pycolmap 4.2.1`、`open3d 0.20`、`opencv 4.11`、`numpy`、`scipy`
- 界面：`PyQt5 5.15`、`PyOpenGL 3.1`
- ODM 成果：`tifffile`（GeoTIFF）、`reportlab`（PDF）
- GPU：CUDA 12.4 + PyTorch 2.6.0+cu124（可选，缺失自动回退 CPU）
- CUDA COLMAP 4.2.1（`tools\colmap-4.2.1-cuda\bin\colmap.exe`，官方 Windows x64 CUDA 包；SfM 前端 / 去畸变 / PatchMatch 回退 / 纹理）
- OpenMVS 2.4.0 CUDA（`tools\openmvs-2.4.0-cuda`，稠密；官方 Windows x64 CUDA 包，AGPL-3.0）

详见 `requirements.txt` 与 `check_env.py`。


## 候选版本复跑

Windows x64、CPython 3.12 可用 `python -m pip install -r requirements-win312.lock` 按本机验证环境的包版本安装，包括测试依赖。此清单不含 CUDA 工具和独立检测环境。使用 `python -m recon.job_runner job.json events.jsonl` 执行与界面相同的重建任务，job.json 使用 Settings 字段，复测时设置独立的 output_root、lod_door_debug_dir 和 reuse_mvs=false。保留每次事件日志。

同一坐标系且楼栋和边编号一致时，可执行 `python tools/compare_facade_windows.py old/openings.json new/openings.json comparison.csv`。脚本把窗心换算到模型三维坐标，在同一面墙内按 1 米门限一对一匹配。索引从零开始，空列表示未配对。编号改变时先做墙面对应。
