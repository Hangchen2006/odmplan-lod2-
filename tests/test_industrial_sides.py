"""Side correction must generalize across directions and leave roof features fixed."""
from threading import Event

import numpy as np
import pytest

from recon import industrial_sides as sides
from recon.industrial_roof import SpanRoof


def span():
    angle = .73
    c, s = np.cos(angle), np.sin(angle)
    return SpanRoof(np.array([5., -9.]), np.array([[c,s], [-s,c]]), 90.,
                    np.arange(5)*20., np.array([12., 14., 12., 14., 12.]),
                    [(13., 19., 18., 54.)])


def samples(roof, distance, wall=None):
    x, t = np.meshgrid(np.arange(3, 78, .5), np.arange(.1, 2.6, .2)+distance)
    x, t = x.ravel(), t.ravel()
    y = np.interp(x, roof.knots, roof.levels)
    if wall is not None:
        along, high = np.meshgrid(np.arange(4., 76.), np.arange(3., 10., .5))
        x = np.r_[x, along.ravel()]
        y = np.r_[y, high.ravel()]
        t = np.r_[t, np.full(along.size, wall)]
    return x, t, y


def test_stable_boundary_not_stripe():
    offset = np.arange(-70, 71) * .1
    pixels = np.full((60, len(offset), 3), 180.)
    pixels[:, 65:67] = 20.
    assert sides._transition(pixels, offset)[0] == 0
    pixels[:, :49] = 25.
    strength, edge = sides._transition(pixels, offset)
    assert strength == 1
    assert edge == pytest.approx(-2.1, abs=.11)


def test_support_must_agree_across_distinct_stations():
    def vote(name, location, d):
        return name, d, .75, np.array([location, 0., 0.])
    v = vote("a", 0, 2)
    assert sides._consensus([v, vote("b", 0, 2)]) is None
    assert sides._consensus([v, vote("b", 8, -2)]) is None
    assert sides._consensus([v, vote("b", 8, 2.2), vote("c", 10, -2)])[0] == pytest.approx(2.1)


def test_weak_wall_only_allows_trimming_and_requires_roof_drop():
    roof = span()
    assert sides._measure(*samples(roof, 2), roof, 0., 2) == (2, "deck_boundary")
    assert sides._measure(*samples(roof, -2), roof, 0., -2) is None
    assert sides._measure(*samples(roof, 2, -1), roof, 0., 2) is None
    x, t, y = samples(roof, 2)
    assert sides._measure(np.tile(x, 2), np.r_[t, 4-t], np.tile(y, 2), roof, 0., 2) is None


@pytest.mark.parametrize("flip", [False, True])
def test_adjust_both_ends_preserves_raised_roof_world_coordinates(monkeypatch, flip):
    roof = span()
    if flip:
        roof.axes = roof.axes[::-1]
    original = roof.xyz(13., 19., 15.)
    a = samples(roof, -1.3, -1.35)
    b = samples(roof, 1.6)
    monkeypatch.setattr(sides, "_image_edge", lambda roof, side, *args:
                        ((-1.3, 1.6)[side], ["a", "b"]))
    shifts = sides.adjust_sides(roof, np.r_[a[0], b[0]], np.r_[a[1], 90-b[1]],
                                np.r_[a[2], b[2]], 0, [{}], ".", np.eye(3), None)
    assert shifts == pytest.approx([-1.375, 1.6])
    assert roof.width == pytest.approx(89.775)
    np.testing.assert_allclose(roof.xyz(*roof.boxes[0][:2], 15.), original)
    assert len(roof.side_evidence) == 2


def test_cut_through_raised_roof_rejected(monkeypatch):
    roof = span()
    roof.boxes = [(13., 1.9, 18., 54.)]
    monkeypatch.setattr(sides, "_image_edge", lambda *a: (2., ["a", "b"]))
    assert sides.adjust_sides(roof, *samples(roof, 2), 0., [{}], ".", np.eye(3), None) == [0, 0]
    assert roof.side_evidence[0]["reason"] == "clearance_or_scale"


def test_cancel_before_image_decode():
    cancel = Event()
    cancel.set()
    with pytest.raises(RuntimeError, match="用户取消"):
        sides._image_edge(span(), 0, [{}], ".", np.eye(3), cancel)
