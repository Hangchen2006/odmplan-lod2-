# -*- coding: utf-8 -*-
"""照片检窗的纯几何/映射单测：不依赖 torch、不碰第三方仓库。"""
import numpy as np
import pytest

from recon import photo_windows as pw


def _cam(center_zup=(0, 0, 10), f=1000.0, w=2000, h=1500, k1=0.0):
    """造一个朝 -Z 看的相机（COLMAP Z-up 世界，相机 +Z 为前向）。"""
    R = np.diag([1.0, 1.0, -1.0])
    t = -R @ np.asarray(center_zup, float)
    K = [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]
    return {"name": "x.jpg", "width": w, "height": h, "model": "SIMPLE_RADIAL",
            "params": [f, w / 2, h / 2, k1], "K": K, "R": R.tolist(),
            "t": t.tolist()}


def test_project_uses_yup_to_zup():
    # Y-up 世界里的 (0, -3, 2) 对应 Z-up 的 (0, -2, -3)，相机在 (0,0,10) 看 -Z
    cam = _cam()
    K = np.asarray(cam["K"], float)
    R = np.asarray(cam["R"], float)
    t = np.asarray(cam["t"], float)
    uv, z = pw._project(K, R, t, 0.0, np.array([[0.0, -3.0, 2.0]]))
    assert z[0] == pytest.approx(13.0)          # 相机 z=10，点在 z=-3
    assert uv[0, 0] == pytest.approx(1000.0)    # 主点
    assert uv[0, 1] == pytest.approx(750.0 - 1000 * 2 / 13)


def test_rectify_wall_returns_none_without_cameras(tmp_path):
    fr = pw.rectify_wall([], tmp_path, (0, 0), (6, 0), 0.0, 6.0)
    assert fr is None


def test_boxes_from_windows_maps_pixels_to_meters():
    fr = {"scale": 40.0, "eaves_y": 7.0}
    wins = [{"position": [[100, 80], [100, 160], [180, 160], [180, 80]],
             "score": 0.9}]
    bx = pw._boxes_from_windows(wins, fr)
    assert len(bx) == 1
    u, y, w, h = bx[0]
    assert w == pytest.approx(2.0)
    assert h == pytest.approx(2.0)
    assert u == pytest.approx(3.5)
    assert y == pytest.approx(4.0)       # 7 - 3 = 4


def test_boxes_from_windows_offset_and_size_filter():
    fr = {"scale": 40.0, "eaves_y": 7.0}
    # 8 px = 0.2 m，小于最小窗宽，应被过滤
    tiny = [{"position": [[0, 0], [0, 8], [8, 8], [8, 0]], "score": 0.9}]
    assert pw._boxes_from_windows(tiny, fr) == []
    # u 偏移：整块在图里的 u0 要加到中心上
    ok = [{"position": [[100, 80], [100, 160], [180, 160], [180, 80]],
           "score": 0.9}]
    u, _y, _w, _h = pw._boxes_from_windows(ok, fr, u_offset=10.0)[0]
    assert u == pytest.approx(13.5)


def test_detect_for_buildings_falls_back_without_weights(monkeypatch):
    monkeypatch.setattr(pw, "WINDET_WEIGHTS", pw.Path("__nope__.tar"))
    assert pw.detect_for_buildings(None, None, [], None) is None


def _box_building():
    from recon import lod_buildings as lod
    poly = np.array([[0, 0], [12, 0], [12, 8], [0, 8]], np.float64)
    return lod.Building(
        footprint_xz=poly, ground_y=0.0, eaves_y=6.6,
        roof_planes=[(np.array([0.0, 1.0, 0.0]), -6.6)],
        roof_y_max=6.6, has_eaves=True, has_parapet=True,
        eaves_overhang_m=0.28, parapet_height_m=0.3,
        parapet_thickness_m=0.25)


def _count_glass(buildings, opt):
    from recon import lod_detail
    V, F, T = lod_detail.build_detail_mesh(buildings, opt)
    return int(sum(1 for t in T if t == "glass")) // 6, V


def test_wall_without_detection_falls_back_to_grid():
    from recon import lod_detail
    b = [_box_building()]
    base = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True)
    n_demo, _ = _count_glass(b, base)

    # 照片检窗给了空表（这面墙没检出）→ 默认仍退回等距窗
    opt = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True,
                                   window_boxes={})
    n_fb, _ = _count_glass(b, opt)
    assert n_fb == n_demo

    # 关掉回退 → 这面墙不摆窗
    opt2 = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True,
                                    window_boxes={}, window_grid_fallback=False)
    n_none, _ = _count_glass(b, opt2)
    assert n_none == 0


def test_detected_boxes_are_used_verbatim():
    from recon import lod_detail
    from recon.windows import edge_key
    b = _box_building()
    wall = [np.array([0.0, 0.0]), np.array([12.0, 0.0])]
    key = edge_key(*wall)
    boxes = {key: [(3.0, 2.0, 1.2, 1.5), (7.0, 5.0, 1.2, 1.5)]}
    opt = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True,
                                   window_boxes=boxes)
    V, F, T = lod_detail.build_detail_mesh([b], opt)
    glass = V[F[T == "glass"]].reshape(-1, 3)
    assert len(glass) > 0
    # 检出框 (u=7, y=5) 的玻璃顶点应落在 x∈[6.3,7.7]、y∈[4.1,5.9]、z≈0
    near = glass[(np.abs(glass[:, 0] - 7.0) < 0.8)
                 & (np.abs(glass[:, 1] - 5.0) < 0.9)
                 & (np.abs(glass[:, 2]) < 0.3)]
    assert len(near) > 0
    near2 = glass[(np.abs(glass[:, 0] - 3.0) < 0.8)
                  & (np.abs(glass[:, 1] - 2.0) < 0.9)
                  & (np.abs(glass[:, 2]) < 0.3)]
    assert len(near2) > 0


def test_rectify_wall_uses_only_the_front_side(monkeypatch, tmp_path):
    """墙的正面不能由它背后的相机来"上色"（更近的背面相机权重更高也不行）。

    这里造两台相机：一台在墙外侧 10 m，一台在墙内侧 5 m（权重更大）。
    整流结果必须整片是外侧那台的内容；否则正面会被背面影像盖掉一块，
    填色之后那道口子就消失了（南面正中的门就是这样丢的）。
    """
    a, b = (0.0, 0.0), (6.0, 0.0)
    front = {"name": "front.jpg", "width": 200, "height": 200,
             "model": "SIMPLE_RADIAL", "params": [300, 100, 100, 0.0],
             "K": [[300, 0, 100], [0, 300, 100], [0, 0, 1]],
             "R": np.eye(3).tolist(), "t": [-3.0, -10.0, -2.0]}
    back = {"name": "back.jpg", "width": 200, "height": 200,
            "model": "SIMPLE_RADIAL", "params": [300, 100, 100, 0.0],
            "K": [[300, 0, 100], [0, 300, 100], [0, 0, 1]],
            "R": np.eye(3).tolist(), "t": [-3.0, 5.0, -2.0]}

    def fake_project(K, R, t, k1, X):
        return np.full((len(X), 2), 100.0), np.ones(len(X))

    colors = {"front.jpg": np.full((200, 200, 3), 40, np.uint8),          # 灰
              "back.jpg": np.zeros((200, 200, 3), np.uint8)}
    colors["front.jpg"][..., 2] = 240                                     # 偏红
    colors["back.jpg"][..., 0] = 240                                      # 偏蓝

    monkeypatch.setattr(pw, "_project", fake_project)
    monkeypatch.setattr(pw, "_load_by_name",
                        lambda d, n: colors.get(str(n)))
    fr = pw.rectify_wall([front, back], tmp_path, a, b, 0.0, 6.0,
                         px_per_m=20.0, return_mask=True, keep_sides=True)
    assert fr is not None
    img = fr["image"].reshape(-1, 3).astype(int)
    assert float(img[:, 2].mean()) > 200.0        # 红通道高 → 外侧那台
    assert float(img[:, 0].mean()) < 80.0         # 蓝通道低 → 不是背面那台
    assert float(np.mean(fr["mask_strict"])) > 0.99
