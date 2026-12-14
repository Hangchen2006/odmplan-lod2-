"""Regression checks for measured stepped facades and partially visible windows."""
import numpy as np

from recon.stepped_facade import _profile, fit_pair
from recon.stepped_windows import paired_spans


def test_measured_steps_bridge_missing_observations_without_flattening_returns():
    rng = np.random.default_rng(25)
    x = np.repeat(np.arange(.125, 21, .25), 80)
    z = np.where((x >= 7) & (x < 13), 7.3, 6.) + rng.normal(0, .025, len(x))
    z[(x > 2) & (x < 2.7)] = 8.8
    keep = x < 17
    ring = _profile(x[keep], z[keep], 0, 21, 2., 1)
    np.testing.assert_allclose(ring, [[0, 6], [7, 6], [7, 7.3], [13, 7.3],
                                      [13, 6], [21, 6]], atol=.09)
    assert not _profile(x[~keep], z[~keep], 0, 21, 2., 1)


def test_no_split_without_low_roof():
    rng = np.random.default_rng(35)
    pts = rng.uniform([0., 6.1, 0.], [25., 6.2, 10.], (55000, 3))
    ring = np.array([[0, 0], [30, 0], [30, 10], [0, 10]])
    assert fit_pair(pts, ring, 0., 6., 15) is None


def test_window_pair_requires_two_views_and_both_floors():
    frames = np.full((3, 320, 300), 200., dtype=float)
    frames[:, 50:110, 35:105] = 55.
    frames[0, 205:265, 35:105] = 48.
    frames[1:, 205:265, 35:105] = np.nan
    assert paired_spans(frames, [80, 235], 50) == []
    frames[1, 205:265, 35:105] = 60.
    np.testing.assert_allclose(paired_spans(frames, [80, 235], 50), [[1.4, 1.4]])
    frames[:, 205:265, 180:260] = 0.
    assert len(paired_spans(frames, [80, 235], 50)) == 1

def test_precise_shed_boundary_does_not_swallow_neighboring_sill():
    from recon.lod_buildings import Building
    from recon.lod_detail import _shed_blocks_window

    shed = Building(np.array([[0, 0], [4, 0], [4, 5], [0, 5]], float),
                    0., 3., kind="shed")
    direction = np.array([1., 0., 0.])
    assert not _shed_blocks_window([shed], np.array([-1.18, 1., 2.]), direction, 1.64)
    assert _shed_blocks_window([shed], np.array([0., 1., 2.]), direction, 1.64)
    assert not _shed_blocks_window([shed], np.array([0., 4., 2.]), direction, 1.64)
