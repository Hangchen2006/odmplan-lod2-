# 第三方资源与出处

本工程是课程项目 `SE2026-AI-06` 的原型实现，复用了同一工作区与开源社区的既有成果。

## 1. 同级 `test` 工程

`odmplan/recon/` 中的以下模块来自 `..\test\recon\`，保留原有算法、参数与注释结构，
仅按“影像模式”裁剪并补充 ODM 输出：

- `sfm.py`、`cuda_colmap.py`、`gpu_utils.py`、`mvs.py`、`meshing.py`、`b3dm.py`、`viewer.py`
- `dji.py` 的航段抽样 / 联系表 / Sim3 配准逻辑
- `config.py` 的预设与数据结构（重写为影像专用）

`..\test\tools\colmap-4.2.1-cuda\` 与 `..\test\vendor\` 通过路径回退直接复用，未复制。

## 2. OpenDroneMap（ODM-master）

参考并移植了 ODM 的纯 Python 逻辑（重写，不是直接 import）：

- `opendm/photo.py` → `odmcompat/photo.py`
- `opendm/config.py`、`settings.yaml` → `odmcompat/options.py`
- `stages/dataset.py`、`opendm/types.py` 的工程目录约定 → `odmcompat/project.py`
- `stages/odm_georeferencing.py` 的地理配准信息 → `odmcompat/project.py`
- `stages/odm_dem.py`、`stages/odm_orthophoto.py` 的成果命名与 GeoTIFF 语义 → `recon/orthophoto.py`
- `stages/odm_report.py` 的报告结构 → `odmcompat/report.py`

OpenDroneMap 采用 **AGPL-3.0**。本工程对 ODM 是参考与重写；如对外分发，请保留本说明，
并自行评估 AGPL 义务。ODM 仓库：<https://github.com/OpenDroneMap/ODM>

## 3. OpenMVS CUDA

`tools/openmvs-2.4.0-cuda/` 为 OpenMVS 官方 **Windows x64 CUDA** 预编译包：

- 版本：OpenMVS 2.4.0（2026-01-20 构建）
- 来源：<https://github.com/cdcseacave/openMVS/releases/tag/v2.4.0>
- 用途：`DensifyPointCloud` 稠密点云；`InterfaceCOLMAP` 格式转换；`ReconstructMesh` 表面网格
- 许可：**AGPL-3.0**（见 OpenMVS 仓库 `LICENSE`）

本工程只以独立进程调用其可执行文件，未修改源码；如对外分发，请同时遵守 AGPL-3.0
（提供对应源码/获取方式）并保留本说明。

## 4. 运行时与数据

| 组件 | 许可 / 说明 |
|---|---|
| COLMAP 4.2.1 (CUDA) | BSD-3-Clause，来自 `test/tools` |
| OpenMVS 2.4.0 CUDA | AGPL-3.0，官方 Windows x64 CUDA 预编译包（DensifyPointCloud / ReconstructMesh） |
| PyCOLMAP | BSD-3-Clause |
| Open3D | MIT |
| PyQt5 | GPL-3.0 / 商业许可 |
| PyOpenGL | BSD |
| tifffile / reportlab / Pillow / OpenCV / NumPy / SciPy | 各自开源许可 |
| `三维建模/` 影像 | 课程实测数据，仅用于本项目演示 |

## 5. 第三方：win_det_heatmaps（立面窗检测）

- 位置：`third_party/win_det_heatmaps/`（官方仓库的只读副本，仅新增 `infer_json.py`
  用于结构化导出，未改动官方训练/推理代码）
- 来源：<https://github.com/lck1201/win_det_heatmaps>
- 许可：**MIT**（见该目录 `LICENSE`，随仓库一并保留）
- 用途：把建筑立面图上的窗四角检测出来，替换 LOD2 立面里规则生成的示意窗格
- 运行方式：单独 Python 3.8 + PyTorch 1.13.1+cu117 环境，以子进程调用，
  本仓库不 import 它的代码，也不与其训练代码混编
- 预训练权重：ResNet18（19.6M 参数），文件名以 `.tar` 结尾但不是压缩包，
  直接用 `torch.load` 读取，`state_dict` 键为 `network`
- 从第三方目录内的 [`README.md`](third_party/win_det_heatmaps/README.md) 获取预训练权重，
  将 ResNet18 权重保存为 `third_party/win_det_heatmaps/weights/resnet18.tar`。
  可通过 `ODMPLAN_WINDET_PYTHON` 指定推理环境的 Python 路径。

若使用了该仓库的代码/权重，请引用：

> Chuan-Kang Li, Hong-Xin Zhang, Jia-Xin Liu, Yuan-Qing Zhang, Shan-Chen Zou,
> Yu-Tong Fang. Window Detection in Facades Using Heatmap Fusion.
> Journal of Computer Science and Technology, 2020, 35(4): 900-912.
> doi:10.1007/s11390-020-0253-4

```bibtex
@article{Chuan-Kang Li:900,
    author = {Chuan-Kang Li, Hong-Xin Zhang, Jia-Xin Liu, Yuan-Qing Zhang, Shan-Chen Zou, Yu-Tong Fang},
    title = {Window Detection in Facades Using Heatmap Fusion},
    publisher = {Journal of Computer Science and Technology},
    year = {2020},
    journal = {Journal of Computer Science and Technology},
    volume = {35},
    number = {4},
    pages = {900--912},
    url = {http://jcst.ict.ac.cn/EN/abstract/article_2660.shtml},
    doi = {10.1007/s11390-020-0253-4}
}
```

## 6. 可选门检测模型

- 照片检门需要 `third_party/archivision_yolo/weights/best.pt`，模型说明见该目录的
  [`README.md`](third_party/archivision_yolo/weights/README.md)。推理环境中的 Grounding DINO
  模型需提前缓存。可通过 `ODMPLAN_DOOR_PYTHON` 指定推理环境的 Python 路径。
- 开放词表检测试验脚本 `tools/door_detect_openvocab.py` 读取
  `third_party/openvocab_det/weights/yolov8s-worldv2.pt`。
- 这些模型权重需单独准备。
