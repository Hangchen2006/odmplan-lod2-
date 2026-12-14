# 工业厂房多跨屋面复核

## 入口与范围

当自动 LOD2 识别到矩形主厂房、条形屋面凸起及独立邻楼后，建网格前调用 recon/industrial_roof.py。原有手工足迹、切分和车道棚设置仍按已有路由处理。新流程不读取工厂图历史模型、人工窗表或预设的屋脊坐标。

1. 用屋面凸起长轴确定屋脊方向。沿垂直方向扫描旧范围外的连续点云，排除有邻楼的方向。
2. 在点云支撑末端附近，把同一组屋顶采样点投影到已标定的近垂直照片。要求跨边缘的颜色变化持续存在，且至少两个相机中心相距超过 3 米的视角给出一致边界。否则保持旧边界。
3. 对屋面按 1 米宽分箱，拟合交替的屋脊和谷线。只有坡度、支撑率及相对平屋面的误差改善均满足条件，才使用多跨屋面。失败时不修改原建筑列表。
4. 沿坡面折线、凸起边缘拆分面片，凸起底沿跟随屋面。女儿墙按最高屋脊加 0.25 米、厚度 0.2 米简化。mesh_meta.json 的 industrial_roof 字段记录宽度、进深及相对基底的剖面点。
5. 门窗检测保留原墙段的取景、可见性和墙面偏移量，在新墙面坐标中平移结果。新增段和移位端墙独立取景。旧端墙消失时不搬移其门窗。仍需要两张独立视角才能确认开口。

## 复跑与检查

在项目根目录运行。下列示例使用已对齐的 dense.npz、同目录 dense_cameras.json 和原片。复跑会重新检测门窗和取色。输出目录需使用新名称。

```powershell
$cloud = (Get-ChildItem output/_gui_factory_shutter* -Recurse -Filter dense.npz | Select-Object -First 1).Directory.FullName
python -m tools.replay_industrial $cloud 三维建模/工厂图 output/replay_example
python -m tools.compare_industrial output/materials/factory output/replay_example
python -m tools.check_industrial_roofs 三维建模/工厂图 output/replay_example/geometry.json $cloud
```

compare_industrial 比较项目分组 OBJ 中窗和门的几何中心，匹配半径为 0.1 米。对比时两份模型须共用同一世界坐标。check_industrial_roofs 可接受多个点云目录，分别验证带开口和封闭网格，额外的测试窗只用于内存中的面积检查。结果中 closed_area 和 opened_area 为屋面水平投影并集面积，包含凸起顶面，不含周边压顶。

## 已知限制

V9 第二阶段在重复坡面拟合成功后也复核另一方向的两端。影像投影基于估计屋面高程，边界和稀疏端部的外推高度存在误差。没有足够视角或连续点云时仍可能截短。V5 的人工幕墙、门窗校正、雨棚、停车和树木尚未自动重建。

## V7 屋面分带与多层窗

多坡面拟合成功时，按坡面高度把正射照片采样到屋面，剔除凸起附近区域，按局部红蓝差提取连续色带。色带需要间距规律且有相隔至少 3 米的两个机位支持。未检测到的间隔保留原屋面。色带按实测横向范围沿坡面延伸，避开屋面凸起。完整长度、材质和透光性未经核实。mesh_meta.json 中的 industrial_roof 记录分带位置和来源。

侧墙按点云偏移整流，每侧最多取 24 个视角。成排暗窗需满足双视角重叠、同排至少三处、与现有开口无重叠。facade_evidence/openings.json 中的 repeated_frame 记录相应照片、整流框和窗内颜色。主厂房玻璃优先用多张整流照片中已确认窗内的颜色。多个齐平窗角导致 earcut 验收失败时使用 Shapely 2.1 以上的约束三角化，并复用原有几何验收。

采用同一组相机做差异对照时可以复用旧开口记录。重新空三后必须重新测量，不能直接复制旧坐标。

## V9 第二阶段 · 两端边界复核

入口仍为 GUI「开始」的工业建模路径。仅对已通过多跨拟合的矩形主厂房启用。沿屋脊方向检查原矩形的两端，端部位移以向内为正。算法在主屋面局部坐标内工作，不使用对照模型、楼名或边号。

1. 对每端在压顶高度向内外各采样 7 米。用近垂直照片寻找跨边界后持续变化的色差，排除单条窄色带。要求多数投票聚集，且至少两张不同照片的机位相距超过 3 米。
2. 在拟合坡面上下 0.4 米范围比较候选边内外两条带状区域的点数和跨墙支撑。清晰的竖墙峰值须与照片边缘相距不超过 0.85 米。若没有可信墙峰，仅在内侧屋面点数至少为外侧三倍时允许内收。
3. 端面调整不得穿过凸起或超过原宽度的 8%。同步平移局部原点和凸起的局部横坐标，保留凸起世界位置。门窗继续按现有移位墙面规则重新取景。无证据时保留原宽度。可在 `mesh_meta.json` 的 `industrial_roof.side_evidence` 核对支持照片、影像偏移、最终偏移和判断依据。无影像共识的端面不会产生记录。

用同一组 228 相机的点云与原片重新生成模型，并从实际导出 OBJ 复核主楼落地墙线和屋面。以下命令需要新的输出目录。

```powershell
$src = (Get-ChildItem output/factory_v7_source -Recurse -Filter dense.npz | Select-Object -First 1).Directory.FullName
python -m tools.replay_industrial $src 三维建模/工厂图 output/phase2_repeat
python -m tools.v9_roof_check output/factory_v8 output/phase2_repeat/roof_check.json output/factory_v7_228 output/phase2_repeat --same-frame
```

检查器仅用于共用米制坐标系、楼体顺序相同的矩形多跨模型。用主楼底部墙顶点的凸包计算足迹，按 0.2 米压顶宽度内缩后检查屋面投影并集；测量坡面顶点相对剖面的高度残差，分别核对凸起顶面和邻楼足迹。不同空三批次应先用独立地物配准。相同点云复跑只能验证建模段，不能代替从原图重新空三的稳定性验收。
