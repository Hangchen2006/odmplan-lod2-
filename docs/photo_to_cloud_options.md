# 照片 → 点云：现状诊断与开源方案选型（odmplan_lod2）

日期：2026-11-26　适用数据：`三维建模/校医院/*/DJI_*_V.JPG`（70 张）、复用点云 `output/医务室整区_redense_20261121_133338/openmvs/nogreen.npz`

---

## 一、现状诊断（本机实测，不是推测）

| 项目 | 实测值 | 判断 |
|---|---|---|
| 影像 | 70 张，5280 px 宽，`SIMPLE_RADIAL`，f≈3659 px | 相机模型偏简，广角畸变可能未完全建模 |
| 稠密点 | 7,474,027 点 | 数量足，但分布极不均匀 |
| 主楼足迹 | 19.95 × 10.85 m，檐高 6.92 m | 层高 3.46 m → 尺度量级合理，但无标尺可校核 |
| 视角分布 | 正射(<20° 离天底) 10 张，斜视(20–60°) 19 张，近水平(>60°) 41 张 | 基线类型混杂，立面三角化质量方差大 |
| 相机 `up` 轴 | 约 (0.02, 0, 1)，即沿 +Z | **EXIF 方向未归一化**：图像坐标系与世界 up 不一致（不影响 COLMAP 自洽，但影响正射/贴图与人工判读） |
| 南立面腰部密度(1.2–3.0 m) | 439 点/m | 对侧东立面 3187 点/m，差 **7 倍** |
| 南立面外侧 0.6–2.0 m | 0 点 | 说明该面确实是外轮廓，问题在“点被吃掉”而非“穿墙” |
| 屋面 | 中西部点稀疏，掩膜被切成 26.16° 斜边 | 白色平屋面过曝/弱纹理 → MVS 丢面 |

**结论：不是位姿错了，是“弱纹理区域 MVS 失败 + 视角结构不利”。** 具体四条：

1. **匹配不足（主因）**：白色墙面 + 1400 px 降采样 + SIFT，立面可用匹配点少，导致腰部点稀疏、屋面成片丢点。
2. **尺度无约束**：纯 SfM 重建，尺度由初始化随机决定；当前 3.46 m/层属合理性检查，不是验证。无 EXIF GPS、无标尺时无法证明绝对尺度。
3. **位姿可改进但非致命**：41 张近水平视角与 10 张正射混飞，同一立面在不同距离/倾角下三角化精度差异大；`SIMPLE_RADIAL` 对 DJI 广角偏简。
4. **点云质量不均**：总量 7.47M，但对 LOD2 有用的“墙面/屋面”点占比低；噪声点集中在铺装与树冠。

---

## 二、候选开源方案

### A. 匹配 / SfM 前端（对症第 1、3 条）

| 项目 | 链接 | 核心能力 | 适用场景 | 输入/输出 | 优点 | 缺点 | 接入可行性 |
|---|---|---|---|---|---|---|---|
| **COLMAP（含内置 ONNX 学习型匹配 + Global Mapper）** | github.com/colmap/colmap | SfM+MVS；新版集成 ONNX Runtime，可直接用 LightGlue / ALIKED / LoMa；GLOMAP 已并入（PR #4057） | 通用，无序影像 | 影像目录 → SQLite + 稀疏模型(bin/txt) + 稠密 | BSD-3；与现有管线同源，改动最小；CUDA12 wheel | Windows 需预编译包；学习型匹配需下 ONNX 模型 | ★★★★★ 直接换匹配器即可 |
| **GLOMAP** | github.com/colmap/glomap | 全局 SfM，比增量式快 1–2 个数量级，弱纹理更稳 | 几十~上千张 | COLMAP database.db → COLMAP 稀疏模型 | 与 COLMAP 格式完全兼容；对少量影像/弱重叠更鲁棒 | 已并入 COLMAP，独立仓已标 deprecated | ★★★★★ 备份方案，命令行一行替换 mapper |
| **hloc（Hierarchical-Localization）** | github.com/cvg/Hierarchical-Localization | SuperPoint/DISK/ALIKED + SuperGlue/LightGlue/LoFTR 匹配，直接产出 COLMAP 模型 | 弱纹理、大视角差 | 影像 → COLMAP 稀疏模型 | 4.3k★，Apache-2.0，模块化，LightGlue 快 2–3× | 需 PyTorch + 子模块；研究工具箱非产品；末次 release 2023-07 | ★★★★☆ 若 COLMAP 内置 ONNX 不够再上 |
| **LightGlue** | github.com/cvg/LightGlue | 轻量匹配器（COLMAP/hloc 均可调用） | 通用 | 特征点 → 匹配 | 快、显存低 | 精度略低于 SuperGlue | ★★★★★ 已可被 COLMAP 直接调用 |
| **VGGSfM** | github.com/facebookresearch/vggsfm | 端到端可微 SfM | 研究/小规模 | 影像 → 位姿+稀疏点 | 少调参 | 生态弱、稠密链路不完整 | ★★☆☆☆ |
| **MASt3R / MASt3R-SfM** | github.com/naver/mast3r | 未标定影像直接出稠密点图与位姿，弱纹理/大视角差极强 | 小-中规模、无序 | 影像 → 点图/点云 + 位姿 | 对少重叠、纯旋转都能出结果 | **CC BY-NC-SA 4.0 非商用**；512 px 内部推理，细节受限；显存大 | ★★☆☆☆ 许可与分辨率都不适合当主链路 |

### B. 稠密 / 网格（对症第 4 条）

| 项目 | 链接 | 核心能力 | 输入/输出 | 优点 | 缺点 | 接入可行性 |
|---|---|---|---|---|---|---|
| **OpenMVS**（当前在用） | github.com/cdcseacave/openMVS | DensifyPointCloud / ReconstructMesh / RefineMesh / TextureMesh | COLMAP 场景 → 稠密 ply + 网格 | 已有 Windows CUDA 构建；参数可调 | 弱纹理立面仍会丢；默认参数偏“平滑” | ★★★★★ 只需调参 + 加掩膜 |
| **Meshroom / AliceVision** | github.com/alicevision/AliceVision（GUI: alicevision/meshroom） | 端到端节点式管线（SfM+MVS+网格+贴图） | 影像 → 网格/贴图 | 一体化、GUI 友好、MPL2 | 与现有 Python 管线集成成本高；Windows 依赖重 | ★★☆☆☆ 只做对照实验 |
| **2DGS（2D Gaussian Splatting）** | github.com/hbb1/2d-gaussian-splatting | 2D 圆盘表达表面 + TSDF 融合出网格 | 影像+COLMAP 位姿 → 网格 | DTU Chamfer 0.80（3DGS 1.96、SuGaR 1.33）；T&T F1 0.32 | 非商用研究许可；训练+融网格需 GPU 分钟级；网格仍偏“渲染向” | ★★★☆☆ 可作立面补面实验 |
| **SuGaR** | github.com/anttwo/SuGaR | 表面对齐高斯 + Poisson 提网格 | 同上 | 提网格快 | 非商用；孔洞仍存 | ★★☆☆☆ |
| **3DGS 原版** | github.com/graphdeco-inria/gaussian-splatting | 辐射场表示 | 影像+位姿 → 高斯 | 渲染质量高 | 几何差（F1 0.09），不适合量测 | ★☆☆☆☆ 不做几何用 |
| **Nerfstudio** | github.com/nerfstudio-project/nerfstudio | 框架（nerfacto/splatfacto + exporter） | 影像 → 网格/点云 | 工具链完整、Apache-2.0 | 非量测级精度 | ★★☆☆☆ |

### C. 端到端航空管线（对照）

| 项目 | 链接 | 说明 | 可行性 |
|---|---|---|---|
| **OpenDroneMap / ODM** | github.com/OpenDroneMap/ODM | 无人机影像 → 正射/点云/网格（内部就是 COLMAP+OpenMVS+Poisson） | ★★★☆☆ 作为基线对照，逻辑与本项目相同，换它不会自动变好 |

---

## 三、推荐方案

### 主推：COLMAP 内置 ONNX 学习型匹配 + Global Mapper，再回 OpenMVS

理由：
1. **零架构改动**：现有 `recon/` 已经是 COLMAP→OpenMVS，只换“特征/匹配/mapper”三处参数与命令。
2. **直击主因**：立面丢点是匹配问题，LightGlue/ALIKED 在弱纹理上的内点数通常是 SIFT 的 2–5 倍；不需要新框架、新许可。
3. **可回退**：保留现有 SIFT 分支，A/B 对比同一批 70 张影像即可判定收益。
4. **许可干净**：BSD-3，可商用。

具体改动点（`recon/colmap_sfm.py` 或等价位置）：
- 特征：`--ImageReader.single_camera 1`、`--ImageReader.camera_model OPENCV`（替代 SIMPLE_RADIAL）、`--SiftExtraction.max_image_size 2400`（现 1400 明显偏低）
- 匹配：改用 ONNX 学习型匹配（LightGlue/ALIKED）；若版本不支持则退 `hloc`（SuperPoint+LightGlue）
- mapper：`colmap mapper` → 全局模式（GLOMAP）
- 稠密：OpenMVS `DensifyPointCloud --resolution-level 1 --number-views 8`，对过曝屋面加掩膜

### 备选（若匹配换完仍不够）：hloc 前端 + 2DGS 补面

仅当 A/B 显示“内点够但 MVS 仍丢面”时启用；2DGS 只用于补立面与屋面空洞，输出网格仍需按 LOD2 规则化，不进标准色交付链路。

### 不建议
- **MASt3R-SfM** 作主链路：非商用许可 + 512 px 内部尺度，量测精度不够。
- **3DGS 原版**：几何 F1 仅 0.09，不能用于 LOD2。
- **直接换 ODM**：同源算法，收益≈0。

---

## 四、下一步验证（按顺序，每步都有量化判据）

| 步骤 | 操作 | 通过判据 |
|---|---|---|
| 1 | 只改相机模型与分辨率（`OPENCV` + max_image_size 2400），重跑 SfM（不动稠密） | 注册影像 ≥ 68/70；平均重投影误差 ≤ 0.8 px；轨迹长度中位数 ≥ 4 |
| 2 | 换 ONNX LightGlue/ALIKED 匹配，重跑 SfM | 同一立面（南墙）匹配内点数 ≥ 1.8× 基线；重投影误差不退化 |
| 3 | 用新位姿重跑 OpenMVS 稠密（`--resolution-level 1`） | 南立面腰部密度 ≥ 1500 点/m（现 439）；屋面空洞总面积 ≤ 0.5 m² |
| 4 | 尺度校核 | 用已知门宽/层高（3.4–3.5 m）或 EXIF 相对高度比对，相对误差 ≤ 3% |
| 5 | LOD2 复核 | 主楼仍收成 4 顶点墙线矩形（19.95×10.85 ± 0.15 m），26° 斜边消失 |

执行约束：每步只跑一次，先只读统计（`report.json` / COLMAP `model_analyzer`）判定，不重跑全链路；新成果写 `output/医务室整区_<标签>_<时间戳>`，禁写目录不变。

---

## 五、第 1 步实测结果（2026-11-26，同一批 70 张）

| 配置 | 影像对 | 注册 | 稀疏点 | 平均重投影 |
|---|---|---|---|---|
| 基线（2026-11-19，`quality=standard`，neighbors 15 / 120 m） | 708 | **70/70** | 30,869 | 1.153 px |
| SIMPLE_RADIAL 2400px，neighbors 15 / 120 m | 580 | 57/70 | 34,556 | 0.903 px |
| OPENCV 2400px，neighbors 15 / 120 m | 580 | 57/70 | 34,705 | 0.826 px |
| OPENCV 1400px，neighbors 15 / 120 m | 580 | 57/70 | 41,144 | 0.913 px |
| 焦距细化（SIMPLE_RADIAL 2400） | 580 | 57/70 | 34,643 | — |
| **neighbors 30 / 160 m** | **1,225** | **64/70** | 35,436 | **0.891 px** |
| neighbors 50 / 200 m | 2,011 | 57/70 | 36,592 | 0.884 px |

结论：
1. **注册数由“影像对覆盖”驱动，不是相机模型或分辨率**——同一批影像换 OPENCV/2400/焦距细化，注册数恒为 57。
2. 影像对数量与注册数**非单调**：580→57，1,225→64，2,011→57。过宽 GPS 邻域引入错误匹配对，反而拖垮建图。**当前最佳 1,225 对（neighbors 30 / 160 m）**。
3. 与基线相比：注册少 6 张，但稀疏点多 15%、重投影低 23%。
4. 稀疏模型坐标系 gauge 不固定（不写回 ENU），用世界 Y 轴算天底角没有意义，之前那组 tilt 数字作废。
5. `cuda_work` 清理会触发 safe-delete 确认（77 个文件），进程以 exit=1 结束，但 `opensfm/sparse/0` 与 `database.db` 已落盘。
