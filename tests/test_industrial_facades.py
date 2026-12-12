import numpy as np
import pytest

from recon.industrial_facades import _confirm, _wall_offset
from recon.large_roof import _block
from recon.lod_buildings import build_mesh_from_buildings


def test_single_view_or_unobserved_pixels_do_not_create_openings():
    mask = np.ones((240, 240), dtype=bool)
    cut = mask.copy()
    cut[:, :100] = False
    views = {
        "one": ((0, 1), 0, 0., 10., 1/24, 1/24, mask),
        "repeat": ((0, 1), 0, 0., 10., 1/24, 1/24, mask),
        "blocked": ((0, 1), 1, 0., 10., 1/24, 1/24, cut),
        "two": ((0, 1), 1, 0., 10., 1/24, 1/24, mask),
    }
    box = {"window": [([42, 80, 87, 125], .7, "window")]}
    cameras = [{"name": "a.jpg", "center": [0, 0, 0]},
               {"name": "b.jpg", "center": [3, 1, 2]}]
    rejected, _ = _confirm(views, {name: box for name in ["one", "repeat", "blocked"]}, cameras)
    assert not any(rejected.values())
    confirmed, _ = _confirm(views, {"one": box, "two": box}, cameras)
    assert [view["image"] for view in confirmed[0, 1][0]["views"]] == ["a.jpg", "b.jpg"]


def test_door_requires_grounded_geometry_and_two_strong_enough_photos():
    mask = np.ones((240, 240), dtype=bool)
    cameras = [{"name": "a.jpg", "center": [0, 0, 0]},
               {"name": "b.jpg", "center": [3, 1, 2]}]
    views = {name: ((0, 1), index, 0., 8.5, 1/24, 1/24, mask)
             for index, name in enumerate(("one", "two"))}
    def detection(score, bottom=211):
        return {"door": [([45, 140, 92, bottom], score, "door")]}

    weak, _ = _confirm(views, {"one": detection(.7), "two": detection(.27)}, cameras)
    assert not any(weak.values())
    raised, _ = _confirm(views, {"one": detection(.7, 165), "two": detection(.6, 165)}, cameras)
    assert not raised
    confirmed, _ = _confirm(views, {"one": detection(.7), "two": detection(.58)}, cameras)
    opening, = confirmed[0, 1]
    assert opening["kind"] == "door"
    assert opening["observed_bounds"][1] < 0 < opening["bounds"][1]


def test_opening_cuts_wall_and_places_separate_recessed_panel():
    building = _block(np.array([[0., 0.], [12., 0.], [12., 8.], [0., 8.]]), 0, 6)
    openings = {(0, 0): [{"kind": "window", "bounds": [3., 2., 5., 4.]}]}
    v, f, _, types = build_mesh_from_buildings(
        [building], use_default_envelope=False, wall_openings=openings)
    glass = v[f[types == "glass"]]
    assert len(glass) == 2
    np.testing.assert_allclose(glass[..., 2], .14)
    assert len(f[types == "reveal"]) == 8
    walls = v[f[types == "wall"]]
    front = walls[np.all(walls[..., 2] == 0, axis=1)]
    normals = np.cross(front[:, 1] - front[:, 0], front[:, 2] - front[:, 0])
    assert normals[:, 2].max() < 0
    assert -normals[:, 2].sum() * .5 == pytest.approx(68.)
    assert len(f[types == "door"]) == 0


def test_measured_wall_requires_height_and_width_support():
    x, y = np.meshgrid(np.arange(3, 37), np.arange(3, 9))
    plane = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, -2.08)])
    a = np.array([0., 0.])
    along = np.array([1., 0.])
    assert _wall_offset(plane, a, along, 40, 0, 12) == pytest.approx(2.08, abs=.13)
    assert _wall_offset(plane[plane[:, 0] < 9], a, along, 40, 0, 12) is None


def test_measured_shutters_require_tighter_cross_view_alignment():
    visible = np.ones((330, 530), dtype=bool)
    cameras = [{"name": "a.jpg", "center": [0, 0, 0]},
               {"name": "b.jpg", "center": [3, 1, 2]}]
    views = {name: ((0, 1), i, 0., 10., 1/24, 1/24, visible)
             for i, name in enumerate(("shutter_a", "shutter_b"))}
    first = {"door": [([365, 104, 476, 214], .31, "shutter")]}
    loose = {"door": [([393, 101, 499, 210], .34, "shutter")]}
    tight = {"door": [([363, 101, 474, 210], .34, "shutter")]}
    assert not any(_confirm(views, {"shutter_a": first, "shutter_b": loose}, cameras)[0].values())
    assert len(_confirm(views, {"shutter_a": first, "shutter_b": tight}, cameras)[0][0, 1]) == 1
