import numpy as np
import pytest

from recon import lod_detail as detail, photo_windows as photos
from recon.lod_buildings import Building
from recon.windows import edge_key


def _buildings():
    host = Building(np.array([[0, 0], [8, 0], [8, 5], [0, 5]], float), 0, 6.8)
    shed = Building(np.array([[0, -3], [8, -3], [8, 0], [0, 0]], float),
                    0, 3.2, kind="shed")
    return host, shed


@pytest.mark.parametrize("detected", [False, True])
def test_keep_upper_windows_and_skip_obstructed_lower_windows(detected):
    host, shed = _buildings()
    options = detail.DetailOptions(building_demo_doors=False)
    if detected:
        key = edge_key(*host.footprint_xz[:2])
        options.window_boxes = {key: [(4, 1.8, .9, 1.4), (4, 5.2, .9, 1.4)]}
    v, f, t = detail.build_detail_mesh([host, shed], options)
    glass = v[f[t == "glass"]]
    front = glass[glass[:, :, 2].mean(axis=1) < 0]
    assert len(front) == (2 if detected else 4)
    assert front[:, :, 1].min() > shed.eaves_y
    if detected:
        assert front[:, :, 1].min() == pytest.approx(4.5)
        assert np.ptp(front[:, :, 0]) == pytest.approx(.9)


def test_local_gable_height_and_partial_sill_intersection():
    _, shed = _buildings()
    shed.roof_style = "gable"
    shed.roof_y_max = 5.2
    shed.roof_planes = [(np.array([-.5, 1, 0]), -3.2), (np.array([.5, 1, 0]), -7.2)]
    def blocked(x):
        return detail._shed_blocks_window([shed], np.array([x, 4.7, 0]),
                                          np.array([1, 0, 0]), 1.2)
    assert not blocked(1)
    assert blocked(4)
    assert blocked(2.6)  # 中心高于坡面，但窗台右端与屋顶相交


def test_multiview_dark_window_ignores_seams_and_lower_floor():
    views = []
    for dx in (-2, 0, 2):
        image = np.full((480, 640, 3), 200, np.uint8)
        image[40:160, 280+dx:360+dx] = 22
        image[40:42] = 15
        image[280:400, 280:360] = 22
        views.append(photos._dark_upper_windows(
            {"scale": 80, "height": 6., "image": image}, 3.2))
    assert photos._confirmed_windows(views[:2]) == []
    assert photos._confirmed_windows([views[0] * 3, [], []]) == []
    assert photos._confirmed_windows(views[:2] + [[(6., 4.75, 1., 1.5)]]) == []
    np.testing.assert_allclose(photos._confirmed_windows(views), [[4., 4.75, 1., 1.5]])
