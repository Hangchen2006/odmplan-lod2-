# V9 第五阶段 · 工业建筑照片取色与规则化材质

本轮只在预识别工业建筑、主楼存在多跨屋面且输出标准色模型时启用。航空照片受光照、阴影、曝光、玻璃反射影响。测量值描述照片中的外观，不能作为油漆色号、玻璃透光率或现场色度标定值。

## 取色逻辑

- 主墙、屋顶及色带沿用标定投影、深度和点云遮挡检查，从原始分辨率照片取样。若每个通道与已有照片色相差不超过 3 级，保留已有颜色，记录原图复核值。标准色没有这项优先权。
- 对明暗分组的墙面，至少六个独立机位、各明暗组有其他视图支持、去亮度后的颜色偏差足够小，才合并两组。无法形成共识时继续保留原有回退。
- 从本次运行保存的整流证据中取窗玻璃内部、两侧窗框亮部、门洞上半部及雨棚前沿内侧。避免把道路、框线和植被颜色计入玻璃或门洞。主楼和邻楼玻璃分开取色。窗框沿用同一个材质组。
- 每组每张照片一票，相机位置至少相隔两米，过滤截断高光和偏绿遮挡。颜色和采信照片记录在 odm_texturing/mesh_meta.json 的 materials 字段。view_rgb 为各独立机位的代表色，sources 为采用的照片，native_verified 另附 native_rgb 和 native_sources。
- 仍输出按面分组的 OBJ/MTL 和顶点色 PLY。门洞采用低反光，窗框和金属板采用柔和高光，玻璃保持不透明。高光参数为外观设定，只有支持 MTL 的查看器会使用。未生成照片图集。

## 复现

从项目根目录运行。对照模型只参与导出后检查，换用新的输出目录。工厂采用 228 个注册机位、4,651,656 个点及原片。校医院采用 70 个机位、7,194,847 个点及原片。两者都复用了空三和稠密结果。

```powershell
$src = (Get-ChildItem output/factory_v7_source -Recurse -Filter dense.npz).Directory.FullName
$out = 'output/v9_phase5_repeat'
python -m tools.replay_industrial $src 三维建模/工厂图 $out
python -m tools.v9_material_check output/v9_phase4b/verified228 $out $src 三维建模/工厂图 "$out/colors.json"
python -m tools.v9_awnings_check $out
python -m tools.v9_roof_check output/factory_v8 "$out/roof.json" $out --same-frame
python -m tools.v9_opening_evidence $out
python -m tools.compare_industrial output/v9_phase4b/verified228 $out
$clinic = (Get-ChildItem output/_gui_industrial_facades*/medical/* -Directory).FullName
python -m tools.remesh_lod2 --cloud "$clinic/openmvs/dense.npz" --source-run $clinic --output-root "$pwd/output/v9_phase5_repeat" --name-prefix clinic --doors-from-photo
python -m pytest -q
```

## 2026-12-14 最终复核

成果位于 output/v9_phase5/final228。以 output/v9_phase4b/verified228 为对照。18 个记录的材质组全部有照片依据，包含新纳入统计的窗框组。未为提高组数改变几何。colors.html 提供同机位对比和各组来源，final_colors.json 和 final_consistency.json 记录测量详情。

### 墙面、屋面与色带

每类另选八张照片，排除新旧采信来源及新版记录的逐机位色样。对通过可见性检查的像素取 RGB 中位数，求其与模型颜色的三通道平均绝对差，最后取各机位中位数。范围 0 到 255，越小越接近照片。初测后沿用这些视图检查保色策略，结果为同场景复核，不代表独立数据集上的泛化精度。

| 部件 | 上版 RGB | 本版 RGB | 上版误差 | 本版误差 |
|---|---|---|---:|---:|
| 主墙 | 164,180,195 | 159,174,189 | 9.33 | 3.67 |
| 主屋顶 | 146,162,178 | 146,162,178 | 3.00 | 3.00 |
| 屋面色带 | 148,154,132 | 146,152,128 | 4.17 | 4.17 |
| 原回退的凸起侧墙 | 232,226,216 | 108,128,144 | 118.50 | 23.17 |

### 立面部件

下表最后一列每次排除一个机位及距离它不足两米的机位，重新估计颜色后与留出机位的色样比较。前后两版与采样区的误差和最后一列采用不同的采样范围，不能直接对比。雨棚在不同拍摄角度和光照下差异较大，七次留出仅六次得到足够支持。固定灰色已由实拍灰色替代，仍需目视确认。

| 部件 | 本版 RGB | 上版与采样区误差 | 本版与采样区误差 | 逐机位留出误差 |
|---|---|---:|---:|---:|
| 雨棚 | 111,112,117 | 13.00 | 7.33 | 16.67 |
| 主楼玻璃 | 31,39,44 | 39.92 | 4.08 | 4.58 |
| 邻楼玻璃 | 33,38,43 | 28.50 | 4.00 | 4.00 |
| 窗框 | 196,208,216 | 33.97 | 7.43 | 7.76 |
| 门洞 | 55,56,54 | 11.33 | 0.67 | 1.00 |

### 回归

工厂分组 OBJ 和 openings.json 与第四阶段逐字节一致。PLY 顶点及三角面索引不变，顶点色更新。原有 8 个坡面、3 处凸起、独立长条楼、6 处闭合雨棚、2 处门洞、109 扇窗均保留。校医院改动前后的 model.obj、model_detailed.obj、model_detailed.mtl 和 model_mesh.ply 的 SHA-256 分别一致，4.13 米宽门保留，详情见 medical.json。306 项自动测试通过，另有一项第三方 pytest 插件弃用警告。未重跑空三、稠密或夜景全流程。
