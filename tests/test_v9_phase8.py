"""Phase 8 geometry guards, independent of the acceptance sites."""
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon

from recon.industrial_facades import _wall_gradient
from recon.large_roof import _block, _strip_outline
from recon.lod_buildings import _supported_level_roof, extract_buildings
from recon.night_blocks import separate


def test_level_roof_counts_observed_span_only():
    poly = np.array([[0., 0], [20, 0], [20, 12], [0, 12]])
    planes = [(np.array([0., 1, 0]), -6.), (np.array([.6, .8, 0]), -5.)]
    x, z = np.mgrid[1.05:19:.2, 2.05:10:.2].reshape(2, -1)
    cloud = np.c_[x, np.full_like(x, 6.), z]
    assert _supported_level_roof(planes, cloud, poly)[0][1] == -6.
    cloud[:, 2] = np.floor(z) + .5
    assert _supported_level_roof(planes, cloud, poly) is None
    cloud[:, 2] = z
    cloud[:, 1] += x * .04
    assert _supported_level_roof(planes, cloud, poly) is None


def test_wall_projection_requires_consistent_drift():
    u = np.arange(0, 80, .02)
    points = np.c_[u, np.full_like(u, 5.), .5 - .012 * u]
    args = (np.zeros(2), np.array([1., 0]), 80, 0, 12)
    np.testing.assert_allclose(_wall_gradient(points, *args), [-.5, .012], atol=.02)
    assert _wall_gradient(points[:500], *args) is None
    points[:, 2] = .5
    assert _wall_gradient(points, *args) is None


def test_strip_requires_both_walls_and_gap():
    ring = np.array([[0., 0], [14, 0], [14, 64], [0, 64]])
    building = _block(ring, 0, 12)
    hall = _block(ring + [25, 0], 0, 14)
    z = np.arange(0, 64, .02)
    left = np.c_[1.2 + .01*z, z*0+5, z]
    right = left + [11., 0, 0]
    u, v = np.mgrid[.5:13.0:.15, .1:64:.15].reshape(2, -1)
    roof = np.c_[u + .01*v, u*0+12, v]
    points = np.vstack([left, right, roof])
    refined = _strip_outline(points, building, hall)
    assert .005 < (refined[3, 0] - refined[0, 0]) / 64 < .015
    np.testing.assert_equal(_strip_outline(points, building, building), ring)
    np.testing.assert_equal(_strip_outline(np.vstack([left, roof]), building, hall), ring)


def test_night_needs_observed_crossing_and_obeys_minimum_area():
    x, z = np.mgrid[-50:50:.2, -35:35:.2].reshape(2, -1)
    ground = (abs(z) < 5) | (abs(x) < 4)
    roof = (abs(z) > 7) & (abs(x) > 6) & (x*z > 0)
    points = np.c_[x, np.where(roof, 12., 0.), z]
    assert not separate(points[roof])
    # Facade returns give the grid a measurable direction.
    u, h = np.mgrid[7:49:.12, 1:12:.25].reshape(2, -1)
    walls = np.c_[u, h, u*0+8]
    cloud = np.vstack([points[ground | roof], walls, walls * [-1, 1, -1]])
    assert not separate(cloud, min_area=3000)
    logs = []
    blocks = extract_buildings(cloud, SimpleNamespace(night_mode=True), logs.append)
    assert any("夜景分栋" in line and "分离" in line for line in logs)
    assert len(blocks) == 2
    a, b = [Polygon(block.footprint_xz) for block in blocks]
    assert a.distance(b) > 10


