from types import SimpleNamespace

import pytest

from recon import sfm


def test_night_pair_requires_fixed_positions_and_seed():
    config = SimpleNamespace(night_mode=True)
    fixed = [{"rtk_flag": 50}] * 16
    assert sfm._night_rtk_pair(config, {"id1": 2, "id2": 8}, fixed, 20)
    assert not sfm._night_rtk_pair(config, {}, fixed, 20)
    assert not sfm._night_rtk_pair(config, {"id1": 2}, fixed[:-1], 20)
    config.night_mode = False
    assert not sfm._night_rtk_pair(config, {"id1": 2, "id2": 8}, fixed, 20)


@pytest.mark.parametrize("n,inliers,rmse,accepted", [
    (21, 21, 0.234, True), (21, 14, 24.99, False), (14, 14, 0.024, False),
    (21, 21, float("nan"), False), (21, 21, 2.01, False), (21, 18, 0.5, False),
])
def test_night_review(n, inliers, rmse, accepted):
    fit = dict(registered=n, inliers=inliers, camera_rmse=rmse)
    assert sfm._night_rtk_ok(fit, 21) is accepted
    assert not sfm._night_rtk_ok(None, 21)
