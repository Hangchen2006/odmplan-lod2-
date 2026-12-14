from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from recon.industrial_awnings import front_edges, jambs, separate, stereo_canopies
from recon.industrial_frames import consensus


def test_front_edge_rejects_cladding_joint_and_clipped_observations():
    rgb = np.full((240, 320, 3), 80, np.uint8)
    valid = np.ones(rgb.shape[:2], bool)
    rgb[153:159, 50:160] = 160

    def find():
        return list(front_edges(rgb, valid, 12, 20, np.zeros(3), "sample", "tile"))

    assert len(find()) == 1
    valid[152, 75] = False
    assert not find()
    valid[:] = True
    rgb[159:] = 185
    assert not find()


def test_parallax_requires_two_views_and_consistent_endpoints():
    row = SimpleNamespace(center=8, height=3)
    target = np.array([11., 5., 16.])

    def ray(name, z, shift=0):
        c = np.array([20., 60., z])
        projected = target+(target-c[[0, 1, 0]])*1.5/(z-1.5)
        projected[2] += shift
        return projected, c, dict(image=name)

    def recover(b):
        return stereo_canopies([ray("a", 30), b], row, 40)

    assert not recover(ray("a", 60))
    assert not recover(ray("b", 31))
    assert not recover(ray("b", 60, 1.2))
    cap, = recover(ray("b", 60))
    assert cap["depth_m"] == pytest.approx(1.5)
    assert cap["bounds"] == pytest.approx([11, 4.84, 16, 5])


def scene():
    g = np.full((180, 210), 175, np.uint8)
    g[20:65, 25:175] = 100
    g[65:140, 55:145] = 35
    g[140:, 55:145] = 96
    return g, [25, 20, 175, 140]


def test_no_jambs_no_approach_or_invalid_ground_reject():
    g, box = scene()
    valid = np.ones_like(g, bool)
    assert jambs(g, box, valid, 20) == pytest.approx([55, 65, 145, 140], abs=2)
    assert jambs(g, box, ~valid, 20) is None
    g[140:] = 35
    assert jambs(g, box, valid, 20) is None
    g, _ = scene()
    g[65:140, :55] = 35
    assert jambs(g, box, valid, 20) is None


@pytest.mark.parametrize("count", [0, 1, 2])
def test_awning_does_not_imply_a_door(tmp_path, count):
    g, box = scene()
    cap = dict(bounds=[2, 5, 8, 5.16])
    views = {}
    rows = []
    for i in range(count):
        tile = str(i)
        cv2.imencode(".jpg", g)[1].tofile(tmp_path/(tile+".jpg"))
        views[tile] = (None, i, 0, 7, .05, .05, np.ones_like(g, bool))
        rows.append(dict(image=tile, tile=tile, box_px=box))
    openings = {1: [dict(kind="door", bounds=[1., .03, 9., 6.], views=rows)] if count else []}
    rejected = separate(openings, {1: [cap]}, views, tmp_path)
    assert len(rejected) == int(count == 1)
    assert bool(openings[1]) == ("door_bounds" in cap) == (count == 2)
    if count == 2:
        assert cap["door_bounds"] == pytest.approx([2.75, .03, 7.25, 3.75], abs=.11)
        assert openings[1][0]["views"][0]["detector_px"] == box


def test_isolated_window_needs_two_existing_peers_and_two_distinct_views():
    anchors = [dict(kind="window", bounds=[x, 5, x+1.5, 8],
                    views=[dict(image="a"), dict(image="b")]) for x in (1, 5)]
    records = [(np.array([10., 5, 11.5, 8]), np.array([3*i, 0, 0]),
                dict(image=str(i), contrast=85)) for i in range(2)]
    assert not consensus(records[:1], anchors)
    assert not consensus(records, anchors[:1])
    assert len(consensus(records, anchors)) == 1
    anchors[0]["partial"] = True
    assert not consensus(records, anchors)


def test_standalone_awning_has_no_glass_or_door_cutout():
    from recon.large_roof import _block
    from recon.lod_buildings import build_mesh_from_buildings
    building = _block(np.array([[0,0],[40,0],[40,18],[0,18]], float), 0, 12)
    cap = dict(kind="canopy", bounds=[4, 5, 10, 5.16], depth_m=1.5)
    v, f, _, types = build_mesh_from_buildings([building], use_default_envelope=False,
                                              wall_openings={(0,0): [cap]})
    assert (types == "canopy").sum() == 12
    assert not np.isin(types, ["door", "glass"]).any()
    triangles = v[f[types == "canopy"]]
    assert np.ptp(triangles.reshape(-1, 3), axis=0) == pytest.approx([6, .16, 1.5], abs=1e-5)


def test_check_catches_clipping_and_duplicate_faces():
    from tools.v9_awnings_check import corners, check_slab
    from recon.large_roof import _block
    from recon.lod_buildings import build_mesh_from_buildings
    building = _block(np.array([[0,0],[40,0],[40,18],[0,18]], float), 0, 12)
    cap = dict(kind="canopy", bounds=[4, 5, 10, 5.16], depth_m=1.5)
    wall = dict(start_xz=[0,0], end_xz=[40,0], ground_y=0)
    expected = corners(wall, cap)
    v, f, _, types = build_mesh_from_buildings([building], use_default_envelope=False,
                                              wall_openings={(0,0): [cap]})
    slab = v[f[types == "canopy"]]
    check_slab(slab, expected)
    with pytest.raises(ValueError):
        check_slab(slab[:6], expected)
    slab[-1] = slab[0]
    with pytest.raises(ValueError):
        check_slab(slab, expected)
