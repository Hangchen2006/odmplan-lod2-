# -*- coding: utf-8 -*-
"""照片检门（高置信正门）接入立面细节的测试。

只测“摆门”这一层：给定 door_boxes，门是否按检测的 (u, w, h) 落位、
同一条边是否不再叠加示意门、没有 auto_kept 时示意门是否还在入口边。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from recon import lod_buildings as lod
from recon import lod_detail
from recon import photo_doors
from recon.config import DenseResult, Settings
from recon.pipeline import ReconstructionPipeline
from recon.windows import edge_key


def test_door_python_prefers_project_and_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(photo_doors, "REPO", tmp_path)
    external = tmp_path / "external.exe"
    external.touch()
    monkeypatch.setenv("ODMPLAN_DOOR_PYTHON", str(external))
    assert photo_doors.find_door_python() == str(external)
    local = tmp_path / "tools" / ".venv-door" / "Scripts" / "python.exe"
    local.parent.mkdir(parents=True)
    local.touch()
    assert photo_doors.find_door_python() == str(local)


def _building(w=12.0, d=8.0, eaves=6.6):
    poly = np.array([[0, 0], [w, 0], [w, d], [0, d]], np.float64)
    return lod.Building(
        footprint_xz=poly, ground_y=0.0, eaves_y=eaves,
        roof_planes=[(np.array([0.0, 1.0, 0.0]), -eaves)],
        roof_y_max=eaves, has_eaves=True, has_parapet=True,
        eaves_overhang_m=0.28, parapet_height_m=0.3,
        parapet_thickness_m=0.25)


def _doors(b, boxes=None):
    """把门扇三角面按位置聚成一扇一扇，返回 [(中心, 该扇全部顶点)]。"""
    opt = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True,
                                   door_boxes=boxes)
    V, F, T = lod_detail.build_detail_mesh([b], opt)
    idx = [F[i] for i, t in enumerate(T) if t == "door"]
    # 一扇门的两个三角共用一条边（两个顶点索引）
    groups = []
    for tri in idx:
        s_tri = set(int(v) for v in tri)
        for g in groups:
            if len(s_tri & g["v"]) >= 2:
                g["tris"].append(tri)
                g["v"] |= s_tri
                break
        else:
            groups.append({"tris": [tri], "v": set(s_tri)})
    out = []
    for g in groups:
        pts = V[np.unique(np.concatenate([t for t in g["tris"]]))]
        out.append((pts.mean(axis=0), pts))
    return out


def _edge_mid_boxes(b, edge_i, boxes_list):
    poly = lod_detail._ccw(np.asarray(b.footprint_xz, np.float64))
    a, c = poly[edge_i], poly[(edge_i + 1) % len(poly)]
    return {edge_key(a, c): boxes_list}


@pytest.mark.parametrize("has_camera, reason", [
    (False, "没有相机"),
    (True, "影像目录不存在"),
])
def test_photo_skip_is_logged_and_does_not_generate_building_demo_door(
        tmp_path, monkeypatch, has_camera, reason):
    settings = Settings(image_dir=tmp_path / "missing", output_root=tmp_path)
    pipeline = ReconstructionPipeline(settings)
    pipeline.run_dir = tmp_path
    sfm = SimpleNamespace(image_dir=tmp_path / "deleted_job",
                          up_vector=[0.0, 0.0, 1.0], cameras=[])
    points = np.zeros((500, 3), np.float32)
    dense = DenseResult(points=points, colors=np.zeros_like(points, dtype=np.uint8),
                        point_count_raw=500, point_count=500, voxel_size=0.1,
                        cameras=[{}] if has_camera else [])
    monkeypatch.setattr(lod, "extract_buildings", lambda *a, **kw: [_building()])

    work = tmp_path / "texturing"
    lod.run_mesh(sfm, tmp_path / "mvs", dense, work, settings, log=pipeline._log)
    log = (tmp_path / "pipeline.log").read_text(encoding="utf-8")
    assert f"照片检门跳过：{reason}" in log
    assert "不生成建筑入口示意门" in log
    assert "usemtl door" not in (work / "model_detailed.obj").read_text(encoding="utf-8")


def test_door_preflight_uses_its_own_python_packages(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "gui-site-packages")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setattr(photo_doors, "find_door_python", lambda: "door-python")
    monkeypatch.setattr(photo_doors, "ARCHI_WEIGHTS", photo_doors.TOOLS / "door_detect_1f.py")

    def probe(cmd, *, cwd, env, timeout):
        assert cmd[0] == "door-python"
        assert "PYTHONPATH" not in env
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["OPENBLAS_NUM_THREADS"] == "1"
        assert env["PYTHONIOENCODING"] == "utf-8"
        return SimpleNamespace(returncode=0, stdout="True\n", stderr="")

    monkeypatch.setattr(photo_doors, "_run", probe)
    assert photo_doors.doors_available() == (True, "door-python")


def test_photo_door_placed_at_detected_u_w_h():
    b = _building()
    boxes = _edge_mid_boxes(b, 0, [(3.0, 1.05, 1.2, 2.1)])
    doors = _doors(b, boxes)
    assert len(doors) == 1, "应该只有一扇门"
    c, tri = doors[0]
    assert abs(float(c[0]) - 3.0) < 0.25, f"门中心 u 应≈3.0，实际 {c[0]:.2f}"
    xs = tri[:, 0]
    assert abs(float(xs.max() - xs.min()) - 1.2) < 0.15, "门宽应≈1.2"
    ys = tri[:, 1]
    assert abs(float(ys.max() - ys.min()) - 2.1) < 0.15, "门高应≈2.1"


def test_no_double_door_on_same_edge():
    """同一条边有照片门时，不应再出现中点示意门。"""
    b = _building()
    boxes = _edge_mid_boxes(b, 0, [(3.0, 1.05, 1.2, 2.1)])
    doors = _doors(b, boxes)
    centers = [float(c[0]) for c, _ in doors]
    assert len(doors) == 1
    assert all(abs(u - 6.0) > 1.0 for u in centers), "不应有落在边中点的示意门"


def test_schematic_door_kept_without_auto_kept():
    b = _building()
    doors = _doors(b, None)
    assert len(doors) == 1
    c, _ = doors[0]
    assert abs(float(c[0]) - 6.0) < 0.4, "没有照片门时示意门仍在入口边中点"


def test_building_with_one_door_does_not_add_entrance_door():
    """整栋已经有门（哪怕是别的边）时，不再额外放入口中点示意门。"""
    b = _building()
    boxes = _edge_mid_boxes(b, 2, [(4.0, 1.05, 1.2, 2.1)])
    doors = _doors(b, boxes)
    centers = sorted(float(c[0]) for c, _ in doors)
    assert len(doors) == 1, "只应有检测到的那一扇"
    assert all(abs(u - 6.0) > 1.0 for u in centers), "不应再有入口中点示意门"


def test_invalid_box_falls_back_to_schematic():
    """框贴墙端放不下时（u 太靠边），退回示意门，不摆半个门。"""
    b = _building()
    boxes = _edge_mid_boxes(b, 0, [(0.15, 1.05, 1.2, 2.1)])
    doors = _doors(b, boxes)
    assert len(doors) == 1
    c, _ = doors[0]
    assert abs(float(c[0]) - 6.0) < 0.4


def test_not_hardcoded_to_one_building_size():
    """换一栋尺寸不同的楼，门仍落在检测给的 u 上。"""
    b = _building(w=20.0, d=6.0, eaves=7.2)
    boxes = _edge_mid_boxes(b, 0, [(8.5, 1.2, 1.4, 2.2)])
    doors = _doors(b, boxes)
    assert len(doors) == 1
    c, _ = doors[0]
    assert abs(float(c[0]) - 8.5) < 0.3


def test_door_boxes_from_settings():
    """DetailOptions.from_settings 要能读到 lod_door_boxes。"""

    class S:
        lod_door_boxes = {"0.0,0.0": [(3.0, 1.0, 1.2, 2.1)]}

    opt = lod_detail.DetailOptions.from_settings(S())
    assert opt.door_boxes == {"0.0,0.0": [(3.0, 1.0, 1.2, 2.1)]}


def test_default_is_photo_doors():
    """默认走照片检门（一键即照片门）；未检出前 door_boxes 仍为空，检不到回退示意门。"""
    from recon.config import Settings
    s = Settings(image_dir=".", output_root=".")
    assert str(s.lod_door_source).strip().lower() == "photo"
    assert bool(s.lod_detect_doors)
    assert not (getattr(s, "lod_door_boxes", None) or {})


def _cand_boxes(b, per_edge):
    """per_edge: {edge_i: [(u,y,w,h), ...]} → {edge_key: [...]}"""
    poly = lod_detail._ccw(np.asarray(b.footprint_xz, np.float64))
    out = {}
    for i, lst in per_edge.items():
        a, c = poly[i], poly[(i + 1) % len(poly)]
        out[edge_key(a, c)] = lst
    return out


def _doors_multi(b, auto=None, cand=None):
    opt = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True,
                                   door_boxes=auto, door_candidates=cand)
    V, F, T = lod_detail.build_detail_mesh([b], opt)
    idx = [F[i] for i, t in enumerate(T) if t == "door"]
    groups = []
    for tri in idx:
        s_tri = set(int(v) for v in tri)
        for g in groups:
            if len(s_tri & g["v"]) >= 2:
                g["tris"].append(tri)
                g["v"] |= s_tri
                break
        else:
            groups.append({"tris": [tri], "v": set(s_tri)})
    out = []
    for g in groups:
        pts = V[np.unique(np.concatenate([t for t in g["tris"]]))]
        out.append((pts.mean(axis=0), pts))
    return out


def test_multiple_edges_can_have_doors():
    """同一栋楼可以在多条边上都有门。"""
    b = _building()
    auto = _edge_mid_boxes(b, 3, [(3.0, 1.05, 1.2, 2.1)])
    cand = _cand_boxes(b, {0: [(2.0, 1.0, 1.0, 2.0), (9.5, 1.0, 1.0, 2.0)]})
    doors = _doors_multi(b, auto=auto, cand=cand)
    assert len(doors) == 3, f"应有 3 扇门，实际 {len(doors)}"
    # 边 0（z=0 那条）上两扇候选门，边 3（x=0 那条）上一扇照片门
    on_e0 = sorted(round(float(c[0]), 1) for c, _ in doors
                   if abs(float(c[2])) < 0.6)
    on_e3 = [c for c, _ in doors if abs(float(c[0])) < 0.6]
    assert on_e0 == [pytest.approx(2.0, abs=0.3), pytest.approx(9.5, abs=0.3)]
    assert len(on_e3) == 1


def test_candidates_place_doors_at_their_own_u_w_h():
    b = _building()
    cand = _cand_boxes(b, {0: [(2.0, 1.0, 1.0, 2.0)]})
    doors = _doors_multi(b, cand=cand)
    assert len(doors) == 1
    c, pts = doors[0]
    assert abs(float(c[0]) - 2.0) < 0.25
    assert abs(float(np.ptp(pts[:, 0])) - 1.0) < 0.15
    assert abs(float(np.ptp(pts[:, 1])) - 2.0) < 0.15


def test_photo_door_wins_over_candidate_on_same_edge():
    b = _building()
    auto = _edge_mid_boxes(b, 0, [(3.0, 1.05, 1.2, 2.1)])
    cand = _cand_boxes(b, {0: [(8.0, 1.0, 1.0, 2.0)]})
    doors = _doors_multi(b, auto=auto, cand=cand)
    assert len(doors) == 1, "同一条边有照片门时不再叠示意门"
    assert abs(float(doors[0][0][0]) - 3.0) < 0.3


def test_no_door_when_nothing_placed_on_that_edge():
    """南向立面：不给候选就不摆门（也不因为入口边就补一扇）。"""
    b = _building()
    cand = _cand_boxes(b, {2: [(4.0, 1.0, 1.0, 2.0)]})   # 门在背面
    doors = _doors_multi(b, cand=cand)
    assert len(doors) == 1
    assert float(doors[0][0][2]) > 0, "门应在 z=d 的那条边"


def test_boxes_reassigned_to_owning_segment():
    """正射边距里的框要按三维归属改挂到邻段，而不是信文件名。"""
    from recon.photo_doors import _reassign_by_3d

    # 两段墙：e0 沿 x 轴（z=0），e1 沿 z 轴（x=10）
    walls = [
        {"file": "e0.jpg", "a": [0.0, 0.0], "b": [10.0, 0.0], "building": 0},
        {"file": "e1.jpg", "a": [10.0, 0.0], "b": [10.0, 8.0], "building": 0},
    ]
    # e0 正射右端边距里（u=10.8 → x=10.8，超出 e0 的 0..10）
    k0 = edge_key(np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    boxes = {k0: [(10.8, 1.0, 1.0, 2.0)]}
    out = _reassign_by_3d(walls, boxes)
    assert k0 not in out, "不该还挂在 e0 上"
    k1 = edge_key(np.array([10.0, 0.0]), np.array([10.0, 8.0]))
    assert k1 in out and out[k1], "应改挂到 e1"
    assert 0.0 <= out[k1][0][0] <= 0.5, f"u 应落在 e1 起点附近，实际 {out[k1][0][0]}"


def test_boxes_stay_on_their_own_segment():
    from recon.photo_doors import _reassign_by_3d

    walls = [
        {"file": "e0.jpg", "a": [0.0, 0.0], "b": [10.0, 0.0], "building": 0},
        {"file": "e1.jpg", "a": [10.0, 0.0], "b": [10.0, 8.0], "building": 0},
    ]
    k0 = edge_key(np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    out = _reassign_by_3d(walls, {k0: [(3.0, 1.0, 1.0, 2.0)]})
    assert k0 in out and abs(out[k0][0][0] - 3.0) < 1e-6


def test_two_leaves_of_same_entrance_merge_into_one_door():
    """同一入口的两扇门扇（中间有小墙墩）应合成一扇，宽度取并集。"""
    from recon.lod_detail import _merge_door_candidates
    merged = _merge_door_candidates([(1.92, 1.371, 0.76, 2.742),
                                     (3.75, 1.321, 0.88, 2.642)])
    assert len(merged) == 1
    u, y, w, h = merged[0]
    assert abs(w - 2.65) < 0.05, f"宽度应≈2.65（并集），实际 {w}"
    assert abs((u - w / 2) - 1.54) < 0.05
    assert abs((u + w / 2) - 4.19) < 0.05
    assert abs(h - 2.742) < 0.05, "高度应取两者上沿的最大值"


def test_separate_doors_are_not_merged():
    """并起来会超过单扇门宽度上限的两扇门，不能合并。"""
    from recon.lod_detail import _merge_door_candidates
    merged = _merge_door_candidates([(1.55, 1.43, 1.49, 2.87),
                                     (4.11, 1.44, 1.51, 2.88)])
    assert len(merged) == 2


def test_merged_door_placed_once_on_that_edge():
    """合并后这条边上只摆一扇门，宽度覆盖并集。"""
    b = _building()
    cand = _cand_boxes(b, {0: [(2.0, 1.37, 0.8, 2.7), (3.6, 1.37, 0.9, 2.7)]})
    doors = _doors_multi(b, cand=cand)
    assert len(doors) == 1, f"应合成一扇，实际 {len(doors)}"
    c, pts = doors[0]
    assert abs(float(np.ptp(pts[:, 0])) - 2.3) < 0.2, "门宽应覆盖并集"


# ---- 候选通道（示意门）收紧：只有原始框本身贴地的开口才配当示意门 ----

def _wall_meta(scale=120.0, ground_row=800.0, eaves=6.9, ground=0.0):
    return {"scale_px_per_m": scale, "ground_row": ground_row,
            "eaves_y": eaves, "ground_y": ground}


def _doc(m1=None, m2=None, auto=None):
    return {"filtered": {"M1": list(m1 or []), "M2": list(m2 or [])},
            "auto_kept": list(auto or [])}


def _box(x0, x1, h_m, gap_m, scale=120.0, ground_row=800.0):
    """按米生成像素框：底边离地 gap_m，高 h_m。"""
    y2 = ground_row - gap_m * scale
    y1 = y2 - h_m * scale
    return [float(x0), float(y1), float(x1), float(y2)]


def test_extended_boxes_do_not_become_schematic_doors():
    """靠向下扩展才贴地的框不能当示意门：一面墙上两扇夹垛就是这么造出来的。"""
    from recon.photo_doors import _leftover_candidates
    # 两个 1.5 m 宽、2.8 m 高、扩展后才落到地面线的框（栅栏窗 + 其下方墙体）
    a = {"box_px": _box(100, 280, 2.8, 0.0), "score": 0.53, "extended": True}
    b = {"box_px": _box(100, 280, 2.87, 0.0), "score": 0.58, "extended": True}
    c = {"box_px": _box(420, 600, 2.86, 0.0), "score": 0.51, "extended": True}
    got = _leftover_candidates(_doc(m1=[a], m2=[b, c]), _wall_meta())
    assert got == [], f"扩展框不该变成示意门：{got}"


def test_low_score_consensus_is_not_a_candidate():
    """两法共识但分数都不到 0.5：既不是高置信门，也不当示意门。"""
    from recon.photo_doors import _leftover_candidates
    a = {"box_px": _box(300, 480, 2.4, 0.10), "score": 0.45, "extended": False}
    b = {"box_px": _box(302, 478, 2.42, 0.00), "score": 0.46, "extended": False}
    assert _leftover_candidates(_doc(m1=[a], m2=[b]), _wall_meta()) == []


def test_high_score_consensus_becomes_candidate():
    from recon.photo_doors import _leftover_candidates
    a = {"box_px": _box(300, 420, 2.2, 0.12), "score": 0.62, "extended": False}
    b = {"box_px": _box(298, 422, 2.25, 0.05), "score": 0.71, "extended": False}
    got = _leftover_candidates(_doc(m1=[a], m2=[b]), _wall_meta())
    assert len(got) == 1 and got[0]["src"] == "consensus"
    # 并集框：宽度覆盖两框
    assert got[0]["box_px"][0] <= 298 and got[0]["box_px"][2] >= 422


def test_tall_grounded_single_method_becomes_candidate():
    """单方法但原始框就高≥2.2 m 且贴地：可以作为示意门。"""
    from recon.photo_doors import _leftover_candidates
    b = {"box_px": _box(200, 340, 2.5, 0.10), "score": 0.42, "extended": False}
    got = _leftover_candidates(_doc(m2=[b]), _wall_meta())
    assert len(got) == 1 and got[0]["src"] == "single"


def test_short_grounded_single_method_dropped():
    """单方法、贴地但不够高（窗）：不当门。"""
    from recon.photo_doors import _leftover_candidates
    b = {"box_px": _box(200, 380, 1.9, 0.05), "score": 0.44, "extended": False}
    assert _leftover_candidates(_doc(m2=[b]), _wall_meta()) == []


def _landing_wall():
    return {"a": [0.0, 0.0], "b": [6.0, 0.0], "length_m": 6.0,
            "scale_px_per_m": 120.0, "ground_row": 800.0,
            "eaves_y": 6.9, "ground_y": 0.0, "u_offset_m": 0.0}


def _landing_cloud(step=(2.0, 4.0), step_h=0.20, flat=False):
    """墙 (0,0)->(6,0) 外侧（-z）：远处地面 + 近地平台/台阶。"""
    rng = np.random.default_rng(3)
    n = 4000
    far = np.column_stack([rng.uniform(0, 6, n),
                           rng.normal(0, 0.02, n),
                           -rng.uniform(1.9, 2.4, n)])
    u = rng.uniform(0, 6, n)
    h = np.zeros(n)
    if not flat:
        h[(u >= step[0]) & (u <= step[1])] = step_h
    near = np.column_stack([u, h + rng.normal(0, 0.02, n),
                            -rng.uniform(0.25, 1.3, n)])
    return np.vstack([far, near])


def test_landing_detected_in_front_of_opening():
    """门前有平台/台阶：抬升 0.1–0.45 m、台阶带占比高。"""
    from recon.photo_doors import _landing_profile
    p50, frac = _landing_profile(_landing_cloud(), _landing_wall(), 2.0, 4.0)
    assert 0.10 <= p50 <= 0.30 and frac >= 0.50


def test_no_landing_on_flat_paving():
    """门前是平铺地：抬升≈0、台阶带占比≈0（栅窗前的铺地不能算平台）。"""
    from recon.photo_doors import _landing_profile
    p50, frac = _landing_profile(_landing_cloud(flat=True), _landing_wall(), 1.0, 3.0)
    assert abs(p50) < 0.06 and frac < 0.10


def test_shallow_wide_landing_requires_support_across_the_opening():
    rng = np.random.default_rng(51)
    u = rng.uniform(0.0, 6.0, 18000)
    depth = rng.uniform(0.25, 2.4, len(u))
    wall = _landing_wall()
    for limit, expected in ((6.0, True), (2.8, False)):
        # The lower path is overrepresented near the front of the platform.
        high = (depth <= 0.82) & (u < limit)
        y = np.where(high, 0.20, 0.0) + rng.normal(0.0, 0.004, len(u))
        points = np.column_stack((u, y, -depth))
        points = np.vstack((points, np.repeat(points[(depth > 1.1) & (depth < 1.3)], 5, axis=0)))
        original = photo_doors._landing_profile(points, wall, 0.5, 5.5)
        assert not photo_doors._landing_is_raised(original)
        profile = photo_doors._wide_gate_landing(points, wall, 0.5, 5.5)
        assert photo_doors._landing_is_raised(profile) == expected


def test_landing_only_counts_its_own_span():
    """同一面墙上别的开口前的平台不会串到这一段。"""
    from recon.photo_doors import _landing_profile
    p50, frac = _landing_profile(_landing_cloud(step=(4.5, 6.0)), _landing_wall(), 0.2, 1.2)
    assert abs(p50) < 0.06 and frac < 0.10


def _wide_raw(x0=100, x1=610, h_m=2.45, gap_m=0.05, score=0.86):
    return [{"box_px": _box(x0, x1, h_m, gap_m), "score": score,
             "method": "M2", "class": "iron gate"}]


def test_wide_gate_with_landing_becomes_one_candidate():
    """比单扇上限宽的整樘门：门前确有台阶时收一扇示意门。"""
    from recon.photo_doors import _wide_gate_candidates
    got = _wide_gate_candidates(_wide_raw(), _landing_wall(),
                                landing=lambda u0, u1: (0.20, 0.70))
    assert len(got) == 1
    assert (got[0]["box_px"][2] - got[0]["box_px"][0]) / 120.0 > 3.0


def test_wide_opening_without_landing_is_not_a_door():
    """宽开口但门前就是平铺地（栅窗/门洞）：不当门。"""
    from recon.photo_doors import _wide_gate_candidates
    got = _wide_gate_candidates(_wide_raw(), _landing_wall(),
                                landing=lambda u0, u1: (0.02, 0.02))
    assert got == []


def test_wide_path_ignores_narrow_low_or_too_tall():
    """窄框、低分、过高的框都不走整樘门这条通道。"""
    from recon.photo_doors import _wide_gate_candidates
    ok = lambda u0, u1: (0.20, 0.70)
    assert _wide_gate_candidates(_wide_raw(x1=300), _landing_wall(), ok) == []
    assert _wide_gate_candidates(_wide_raw(score=0.30), _landing_wall(), ok) == []
    assert _wide_gate_candidates(_wide_raw(h_m=3.6), _landing_wall(), ok) == []
    assert _wide_gate_candidates(_wide_raw(gap_m=0.70), _landing_wall(), ok) == []


def test_raw_detections_reads_both_methods(tmp_path):
    """被几何判据挡掉的框也要读回来（整樘门就是先被宽度挡掉的）。"""
    import json as _json
    from recon.photo_doors import _raw_detections
    for sub, method in (("method1_archivision", "M1"),
                        ("method2_groundingdino", "M2")):
        d = tmp_path / sub / "json_filtered"
        d.mkdir(parents=True)
        (d / "b0_e1.json").write_text(_json.dumps({
            "image": "b0_e1.jpg", "method": method, "kept": 0,
            "detections": [{"class": "door", "score": 0.4,
                            "box_px": [1, 2, 3, 4], "kept": False,
                            "reason": "宽4.1m超过单扇门宽度上限"}]}),
            encoding="utf-8")
    got = _raw_detections(tmp_path, "b0_e1")
    assert len(got) == 2 and all(g["box_px"] == [1, 2, 3, 4] for g in got)


# ---- 门渲染宽度：整樘宽门按检出宽画（封顶 6.0），普通门仍 ≤3.0 ----

def _door_width_m(pts):
    return float(np.ptp(pts[:, 0]))


def test_wide_gate_candidate_drawn_at_detected_width():
    """候选通道里的整樘宽门按检出宽画（4.14 m），不再被截成 3.0。"""
    b = _building(w=12.0)
    cand = _cand_boxes(b, {0: [(6.0, 1.30, 4.14, 2.46)]})
    doors = _doors_multi(b, cand=cand)
    assert len(doors) == 1
    assert abs(_door_width_m(doors[0][1]) - 4.14) < 0.12


def test_auto_kept_door_still_capped_at_three():
    """auto_kept（照片高置信正门）仍是单樘上限 3.0 m，不跟着放宽。"""
    b = _building(w=12.0)
    auto = _edge_mid_boxes(b, 0, [(6.0, 1.30, 4.14, 2.46)])
    doors = _doors(b, auto)
    assert len(doors) == 1
    assert abs(_door_width_m(doors[0][1]) - 3.0) < 0.12


def test_narrow_candidate_keeps_its_own_width():
    """窄候选（1.45 m）按自己的宽度画，不会被放大到上限。"""
    b = _building(w=12.0)
    cand = _cand_boxes(b, {0: [(4.0, 1.30, 1.45, 2.40)]})
    doors = _doors_multi(b, cand=cand)
    assert len(doors) == 1
    assert abs(_door_width_m(doors[0][1]) - 1.45) < 0.10


def test_wide_candidate_capped_at_six():
    """更宽的检出也封顶 6.0 m。"""
    b = _building(w=16.0)
    cand = _cand_boxes(b, {0: [(8.0, 1.30, 7.20, 2.46)]})
    doors = _doors_multi(b, cand=cand)
    assert len(doors) == 1
    assert abs(_door_width_m(doors[0][1]) - 6.0) < 0.12


# ---- 影像目录：临时 job 清理后要回退用户选的目录 ----

def _p(tmp_path, name, make=True):
    p = tmp_path / name
    if make:
        p.mkdir(parents=True, exist_ok=True)
    return p


def test_image_dir_kept_when_sfm_dir_exists(tmp_path):
    """sfm 的目录还在就用它，不跟 settings 混。"""
    from recon.config import resolve_image_dir

    class S:
        image_dir = _p(tmp_path, "sfm_images")

    class C:
        image_dir = _p(tmp_path, "picked")

    assert resolve_image_dir(S(), C()) == S.image_dir


def test_image_dir_falls_back_when_sfm_dir_was_deleted(tmp_path):
    """sfm.image_dir 指向已删的临时 job → 回退 settings.image_dir。"""
    from recon.config import resolve_image_dir

    class S:
        image_dir = _p(tmp_path, "job_123/images", make=False)   # 已删

    class C:
        image_dir = _p(tmp_path, "picked")

    assert resolve_image_dir(S(), C()) == C.image_dir


def test_image_dir_none_when_both_missing(tmp_path):
    """两边都不在才返回 None（调用方据此跳过并说明原因）。"""
    from recon.config import resolve_image_dir

    class S:
        image_dir = _p(tmp_path, "a", make=False)

    class C:
        image_dir = _p(tmp_path, "b", make=False)

    assert resolve_image_dir(S(), C()) is None
    assert resolve_image_dir(None, None) is None


def test_image_dir_uses_settings_when_sfm_has_none(tmp_path):
    """sfm 没给目录（或为空）时用 settings 的。"""
    from recon.config import resolve_image_dir

    class C:
        image_dir = _p(tmp_path, "picked")

    assert resolve_image_dir(None, C()) == C.image_dir

    class S:
        image_dir = ""

    assert resolve_image_dir(S(), C()) == C.image_dir
