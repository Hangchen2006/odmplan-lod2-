import numpy as np
import pytest

from recon.industrial_rows import dominant_row, lower_jambs, project_center, recover_row


def anchors():
    return [dict(kind="window", bounds=[x-1, 6, x+1, 9]) for x in (5, 10, 15, 20)]


def observations(name, cx, gap=None):
    station = np.array([cx, 32., 24.])
    # The rectification plane is offset from the actual glass.
    for x in (5, 10, 15, 25):
        u = x + .04*(x-cx)
        v = 7.5 + .04*(7.5-32)
        view = dict(image=name, contrast=60, box_px=[10, 20, 50, 80])
        if gap is not None:
            view.update(lower=([10, 80+gap, 50, 115], 55), contrast=50)
        yield [u-1, v-1.5, u+1, v+1.5], station, view


def recover(records, extras=()):
    return recover_row(dominant_row(anchors()), records, anchors()+list(extras), 35, 20)


def test_storey_requires_repeated_windows():
    assert dominant_row(anchors()[:3]) is None
    assert dominant_row(anchors()[:3]+[dict(kind="door", bounds=[22, 0, 25, 6])]) is None
    assert dominant_row(anchors()[:1]*4) is None
    assert project_center([5, 6, 7, 9], [6, 10, 10], dominant_row(anchors())) is None


def test_two_oblique_views_recover_only_observed_column():
    a, b = list(observations("a", 0)), list(observations("b", 40))
    assert abs(a[-1][0][0]-b[-1][0][0]) > 1
    only, = recover(a+b)
    assert only["bounds"] == pytest.approx([24, 6, 26, 9])
    assert len(only["views"]) == 2
    assert not recover(a+b, [dict(kind="door", bounds=[23, 0, 27, 6.5])])


def test_thresholds_and_nearby_stations_do_not_count_twice():
    a = list(observations("a", 0))
    assert not recover(a+list(observations("a", 40)))
    assert not recover(a+list(observations("b", 1)))
    assert not recover(a+list(observations("b", 40))[1:])


def test_lower_needs_independent_consistent_evidence_and_keeps_pixel_boxes():
    a = list(observations("a", 0, 12))
    b = list(observations("b", 40))
    assert len(recover(a+b)) == 1
    assert len(recover(a+list(observations("b", 40, 32)))) == 1
    lower = [dict(kind="window", bounds=[x-1, 2.5, x+1, 5.5]) for x in (5, 10, 15)]
    result = recover(a+b+list(observations("b", 40, 12)), lower)
    assert len(result) == 2
    pane = next(item for item in result if item["partial"])
    assert pane["bounds"] == pytest.approx([24, 2.5, 26, 5.5])
    assert [v["box_px"] for v in pane["views"]] == [[10, 92, 50, 115]]*2


def test_jambs_reject_foliage_missing_side_and_clipped_views():
    image = np.full((200, 100, 3), 190, dtype=np.uint8)
    visible = np.ones(image.shape[:2], dtype=bool)
    box = [30, 20, 70, 80]
    image[92:130, 30:70] = 50
    assert lower_jambs(image, visible, box, 20)[0] == [30, 92, 70, 130]
    assert lower_jambs(image, ~visible, box, 20) is None
    image[92:130, 30:70] = [30, 70, 30]
    assert lower_jambs(image, visible, box, 20) is None
    image[92:130, :70] = 50
    assert lower_jambs(image, visible, box, 20) is None
