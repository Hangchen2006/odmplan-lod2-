from types import SimpleNamespace

import numpy as np
import pytest

from recon.industrial_parallax import (
    Plane, aperture, check_apertures, estimate_plane, recover_lips,
)
from recon.industrial_awnings import separate


ROW = SimpleNamespace(center=8, height=3, width=1.6)


def test_apparent_storey_slope_is_removed_by_ray_intersection():
    boxes = []
    for x in range(5, 100, 8):
        y = 6.5+.018*x
        boxes.append(([x-.8, y-1.5, x+.8, y+1.5], None, None))
    station = np.array([150., 85., 42.])
    plane = estimate_plane(boxes, station, ROW, 100)
    assert plane is not None
    for x in (5, 30, 75):
        point = np.array([x, ROW.center, x])
        assert plane.project(point, 0)[1] == pytest.approx(6.5+.018*plane.project(point, 0)[0])
    assert estimate_plane(boxes[:5], station, ROW, 100) is None
    boxes[4][0][1] += 1
    boxes[4][0][3] += 1
    boxes[7][0][1] -= 1
    boxes[7][0][3] -= 1
    assert estimate_plane(boxes, station, ROW, 100) is None


def stereo(shift=0, bright=True, repeated=False, existing=()):
    lip = np.array([27., 5.6, 33.])
    planes = {}
    records = []
    for i, z in enumerate([65., 45., 25.]):
        cam = np.array([120., 90., z])
        plane = Plane(cam, .6, -.006, .01, (5., 95.))
        planes[str(i)] = plane
        projected = plane.project(lip, 1.25)
        if i < 2:
            records.append((projected, cam, dict(image=str(i))))
    image = np.full((420, 2000, 3), 62, np.uint8)
    y = round(20*(12-projected[1]))+shift
    if bright:
        image[y:y+7, round(20*projected[0]):round(20*projected[2])] = 160
    checks = {"1" if repeated else "2": (image, np.ones(image.shape[:2], bool), "test")}
    return recover_lips(records, planes, checks, ROW, 100, 12, 20, existing)


def test_third_camera_must_observe_the_predicted_edge():
    cap, = stereo()
    assert cap["bounds"] == pytest.approx([27, 5.44, 33, 5.6], abs=.015)
    assert cap["depth_m"] == pytest.approx(1.25, abs=.01)
    assert len(cap["views"]) == 3
    assert not stereo(shift=20)
    assert not stereo(bright=False)
    assert not stereo(repeated=True)
    assert not stereo(existing=[cap])


def approach():
    rgb = np.full((260, 320, 3), 185, np.uint8)
    rgb[80:120, 80:200] = 130
    rgb[120:240, 100:180] = 45
    rgb[190:, 122:158] = 110
    rgb[158:234, 175:210] = [43, 96, 30]
    return rgb, np.ones(rgb.shape[:2], bool), [4, 5.84, 10, 6]


def test_obscured_frame_needs_upper_jambs_and_open_ground_path():
    rgb, valid, bounds = approach()
    assert aperture(rgb, valid, bounds, 10, 20)[0] is not None
    rgb[160:210, 120:160] = [30, 110, 30]
    assert aperture(rgb, valid, bounds, 10, 20)[1] == "approach_obstructed"
    rgb[115:180, 170:] = 45
    assert aperture(rgb, valid, bounds, 10, 20)[0] is None
    assert aperture(rgb, ~valid, bounds, 10, 20)[0] is None


def test_three_distinct_positions_and_no_conflicting_window(tmp_path):
    rgb, valid, bounds = approach()
    images = [(rgb, valid, np.array([3*i, 80, 45]), str(i), str(i)) for i in range(3)]
    cap = dict(bounds=bounds)
    openings = []
    check_apertures([cap], openings, images[:2], 10, 20, tmp_path)
    assert not openings
    check_apertures([cap], openings, images[:2]+[images[0]], 10, 20, tmp_path)
    assert not openings
    window = dict(kind="window", bounds=[5.4, 2, 6.5, 3.4])
    check_apertures([cap], [window], images, 10, 20, tmp_path)
    assert "door_bounds" not in cap
    check_apertures([cap], openings, images, 10, 20, tmp_path)
    door, = openings
    assert door["partial"] and len(door["views"]) == 3
    assert door["bounds"] == cap["door_bounds"]
    assert not separate({0: openings}, {0: [cap]}, {}, tmp_path)
    assert len(openings) == 1
