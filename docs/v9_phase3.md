# V9 第三阶段 · 工厂多视角窗框复核

2026-12-13。工厂固定 228 个相机和 4,651,656 个稠密点，重新读取原片运行生产建模段。未重跑空三、稠密或 GUI 全流程。人工真值尚未冻结，90% 召回率尚未验收。

## 方法与限制

沿长墙斜拍时，同一窗在不同整流图上可相差近两米。工业多跨建筑分支从已有同尺寸窗估计楼层中心高度，至少需要四扇且横向跨度超过或等于五个窗宽。相机射线与该高度平面相交后，每个视图至少对上三个已有窗。每个新增位置要求独立机位相距超过两米，沿墙偏差小于窗宽的 24%。同一原图的不同阈值只计一次。已有门窗优先，冲突时放弃新增。

下排还需分别看到过梁下方的明暗分界和左右亮框。观测框保存在 views[].box_px，模型采用同排中位尺寸，局部观测标为 partial。局部框无法证明实际窗底高度。未按间距填空，未读取 V8 作为检测输入，未修改医务室分支、屋顶或评分门槛。

## 导出检查

| 与 V8 候选的一对一重合 | 第二阶段 | 第三阶段 |
|---|---:|---:|
| 主楼东侧上排 | 12/27 | 20/27 |
| 主楼东侧下排 | 1/14 | 7/14 |
| 主楼西侧 | 0/11 | 0/11 |
| 独立邻楼 | 60/60 | 60/60 |
| 全部窗 | 73/112 | 87/112 |
| 门 | 0/6 | 0/6 |

原 86 扇窗和一扇门的三角面坐标均保留。新增 13 个完整框和 8 个局部框，最小机位跨度 17.15 米。107 扇窗中有 20 扇未对应 V8，V8 另有 25 扇窗未匹配，均需复核。西墙位置相差约 0.70 米，玻璃内退后超过 0.75 米评分距离。单独比较墙面开口时西侧对应 5 扇，全套 92/112，仅供诊断。邻楼沿用旧结果，不能代表跨数据集表现。

门检测框在三个视角均包入雨棚，门高估计偏大。V8 六个门为推定位置，未按雨棚轴线补门。后续需独立核实门楣、两侧门框和地面接触线。玻璃取色由 RGB (43,50,56) 变为 (60,79,96)，来自两张整流图，色差仍需复核。保留规则化材质。

屋面 8 坡、4 脊、3 谷、3 处凸起及 21 条色带。主楼与 V8 足迹 IoU 99.56%，南侧独立楼 100%。285 项测试通过。校医院和夜景本轮未重新建模。

## 复现

在项目根目录使用新输出目录。复核页位于运行目录的 odm_texturing/facade_evidence/review.html，点击黄框图可查看完整整流图。第三阶段资料位于 output/v9_phase3，east.png 上方为第二阶段，下方为本轮。

```powershell
$src = (Get-ChildItem output/factory_v7_source -Recurse -Filter dense.npz).Directory.FullName
$out = 'output/v9_phase3_repeat'
python -m tools.replay_industrial $src 三维建模/工厂图 $out
python -m tools.v9_opening_evidence $out
python -m tools.v9_review compare output/v9_phase1/review/factory.json "$out/odm_texturing/model_detailed.obj" "$out/facades.json" --same-frame
python -m tools.v9_wall_diagnostic output/v9_phase1/review/factory.json $out "$out/wall.json" --same-frame
python -m tools.v9_roof_check output/factory_v8 "$out/roof.json" $out --same-frame
python -m tools.compare_industrial output/v9_phase2/factory228 $out
python -m pytest -q
```
