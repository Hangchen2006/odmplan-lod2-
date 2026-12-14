"""Daytime RTK recovery and exterior-ground topology."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from recon import sfm
from recon.open_ground import _open_ground, split_open_component


def test_day_fixed_uses_worst_axis_and_preserves_night():
    m = dict(rtk_flag=50, is_rtk=True, rtk_std_lat=.003, rtk_std_lon=.004, rtk_std_hgt=.009)
    assert sfm._sigma_from_capture(m, 1, "day_fixed") == .02
    assert sfm._sigma_from_capture(m, 1, "auto") == .05
    m["rtk_std_hgt"] = .12
    assert sfm._sigma_from_capture(m, 1, "day_fixed") == .12
    for bad in (None, float("nan"), -1):
        m["rtk_std_hgt"] = bad
        assert sfm._sigma_from_capture(m, 1, "day_fixed") == 1
    assert sfm._sigma_from_capture(dict(m, rtk_flag=16, rtk_std_hgt=.01), 1, "day_fixed") == 1


@pytest.mark.parametrize("valid", [True, False])
def test_day_prior_recovery_requires_visual_and_rtk(monkeypatch, tmp_path, valid):
    def candidate(err, tracks=100):
        return SimpleNamespace(
            num_reg_images=lambda: 20,
            images={i: SimpleNamespace(has_pose=True, num_points3D=tracks) for i in range(20)},
            points3D={i: SimpleNamespace(error=.4) for i in range(100)},
            errors_m={str(i): err for i in range(20)})

    monkeypatch.setattr(sfm.dji, "align_reconstruction_to_gps",
                        lambda model, fixed, **kw: dict(errors_m=model.errors_m))
    calls = []
    def attempt(tag, **kw):
        calls.append(tag)
        if tag == "rtk_retry_sigma":
            return candidate(.2, 8)
        if tag == "rtk_retry_sigma_alt":
            return candidate(.2 if valid else 1.1)
        return candidate(2.)

    def solve():
        return sfm._validated_mapping(candidate(3.), [{}]*20, attempt, tmp_path,
                                      forced=True, night=False, fix_focal=True,
                                      log=None, cancel=None, adaptive=True)
    if valid:
        assert solve()[1]["tag"] == "rtk_retry_sigma_alt"
    else:
        with pytest.raises(RuntimeError, match="稠密重建前停止"):
            solve()
    assert calls == ["rtk_retry_auto", "rtk_retry_seed", "rtk_retry_sigma", "rtk_retry_sigma_alt"]
    r = json.loads((tmp_path / "rtk_review.json").read_text("utf8"))
    assert not r["attempts"][-2]["visual"]["passed"]
    assert bool(r["accepted"]) == valid


def test_ground_path_cannot_cross_gap_or_overhang():
    x, z = np.mgrid[-20:20:.12, -2:2:.12].reshape(2, -1)
    points = np.c_[x, x*0, z]
    outer = box(-14, -10, 14, 10)
    holes = [box(-3, -1, 3, 1)]
    assert _open_ground(points, outer, holes, 0) is not None
    strip = (abs(x) > 6) & (abs(x) < 9)
    assert _open_ground(points[~strip], outer, holes, 0) is None
    covered = np.vstack([points, points[strip] + [0, 6, 0]])
    assert _open_ground(covered, outer, holes, 0) is None


def test_split_requires_open_ground_and_keeps_it_clear():
    x, z = np.mgrid[-50:50:.16, -35:35:.16].reshape(2, -1)
    ground = (abs(z) < 5) | (abs(x) < 4)
    roof = (abs(z) > 7) & (abs(x) > 6) & (x*z > 0)
    u, h = np.mgrid[7:49:.12, 1:12:.25].reshape(2, -1)
    walls = np.c_[u, h, u*0+8]
    points = np.c_[x, np.where(roof, 12., 0.), z]
    cloud = np.vstack([points[ground | roof], walls, walls * [-1, 1, -1]])
    ring = np.array([[-46, -33], [6, -33], [6, -6], [46, -6],
                     [46, 33], [-6, 33], [-6, 6], [-46, 6]])
    hole = box(-5, -3, 5, 3)
    blocks = split_open_component(cloud, ring, [np.array(hole.exterior.coords)], 15, 1.5)
    assert len(blocks) == 2
    assert all(Polygon(b.footprint_xz).disjoint(hole) for b in blocks)
    assert not split_open_component(cloud, ring, [], 15, 1.5)

def test_measured_wing_needs_two_parallel_runs():
    from recon.open_ground import _supported_wing
    ring = np.array([[0., 0.], [38, 0], [38, 30], [0, 30]])
    u, v = np.mgrid[0:34:.2, 0:30:.2].reshape(2, -1)
    core = np.c_[u, v]
    a, b = np.mgrid[34:57:.1, 14:15:.1].reshape(2, -1)
    strip = np.c_[a, b]
    np.testing.assert_equal(_supported_wing(ring, np.vstack([core, strip])), ring)
    roof = np.vstack([core, strip, strip + [0, 15]])
    outline = Polygon(_supported_wing(ring, roof))
    assert outline.is_valid
    assert outline.equals(box(0, 0, 34, 30).union(box(34, 14, 57, 30)))


def test_long_low_wall_keeps_ground_boundary():
    from recon.large_roof import _block
    from recon.lod_buildings import build_mesh_from_buildings
    from shapely.geometry import LineString
    from shapely.ops import polygonize
    outline = box(0, 0, 28, 5)
    building = _block(np.array(outline.exterior.coords)[:-1], 1., 1.4)
    v, f, _, tags = build_mesh_from_buildings([building], use_default_envelope=False)
    edges = [LineString([a[[0,2]], b[[0,2]]]) for tri in v[f[tags == 'wall']]
             for a, b in zip(tri, np.roll(tri, -1, axis=0)) if a[1] == b[1] == 1.]
    loops = list(polygonize(edges))
    assert len(loops) == 1 and loops[0].equals(outline)


def test_crossing_repair_preserves_real_lobes_and_valid_concavity():
    from recon.lod_buildings import _resolve_crossed_outline
    tiny_tail = np.array([[0., 0.], [20., 0.], [20., 5.], [0., 5.], [1., -1.]])
    assert not Polygon(tiny_tail).is_valid
    result = _resolve_crossed_outline(tiny_tail, 15.)
    assert Polygon(result).is_valid and Polygon(result).area > 95
    np.testing.assert_equal(_resolve_crossed_outline(tiny_tail, .1), tiny_tail)
    equal = np.array([[0., 0.], [10., 10.], [10., 0.], [0., 10.]])
    valid = np.array([[0., 0.], [8., 0.], [4., 1.], [8., 5.], [0., 5.]])
    for outline in [equal, valid]:
        np.testing.assert_equal(_resolve_crossed_outline(outline, 15.), outline)
