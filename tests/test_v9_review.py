from copy import deepcopy

import numpy as np
import pytest

from tools import v9_review as audit


def ref(uid="r", x=0, **kwargs):
    row = dict(id=uid, wall="hall/front", kind="window", bounds=[x, 0, x+2, 2],
               origin=[0, 0, 0], axis=[1, 0], status="confirmed",
               reviewer="reviewer", evidence="a.jpg", notes="")
    return dict(row, **kwargs)


def pred(uid="p", **kwargs):
    return dict(dict(id=uid, kind="window", center=[1, 1, .14], axis=[1, 0],
                     width=2, height=2), **kwargs)


def seed_data():
    data = dict(dataset="test", tag="test", inputs={}, photos={"a.jpg": "path"},
                obj_sha256="hash", rows=[ref(status="pending", reviewer="")])
    data["seed"] = audit.fingerprint(data)
    return data


def test_assignment_prefers_maximum_count_then_iou():
    assert audit.match(np.array([[1., .5], [.5, .49]])) == {0: 1, 1: 0}
    assert audit.match(np.array([[.9, .7], [.8, .95]])) == {0: 0, 1: 1}


def test_wrong_wall_and_back_face_cannot_match():
    results = audit.evaluate([ref()], [pred("back", axis=[-1, 0]),
                                      pred("deep", center=[1, 1, 2]),
                                      pred("side", axis=[0, 1])])
    assert results["summary"]["window"]["counts"] == {"miss": 1, "extra": 3}


def test_local_frame_and_offsets():
    row = ref(origin=[5, -10, 30], axis=[0, 1])
    p = pred(center=[5.14, -9, 31], axis=[0, 1])
    assert audit.overlaps([row], [p])[0, 0] == pytest.approx(1)


def test_duplicates_wrong_kind_and_unverified_are_separate():
    rows = [ref(), ref("second", 5, status="inferred")]
    guesses = [pred(), pred("again"), pred("door", kind="door"), pred("hidden", center=[6, 1, 0])]
    result = audit.evaluate(rows, guesses)["summary"]
    assert result["window"]["counts"] == {"hit": 1, "duplicate": 1, "unverified": 1}
    assert result["window"]["precision"] == .5
    assert result["door"]["counts"]["wrong_kind"] == 1
    assert result["door"]["recall"] is None
    assert result["all"]["precision"] == pytest.approx(1/3)


def test_missing_and_empty_have_distinct_scores():
    assert audit.evaluate([ref()], [])["summary"]["window"]["recall"] == 0
    for predictions in ([], [pred()]):
        s = audit.evaluate([], predictions)["summary"]["all"]
        assert s["recall"] is None and s["recall_at_least_90_percent"] is None
    proxy = audit.evaluate([ref(status="pending")], [pred()], True)
    assert proxy["summary"]["all"]["candidate_overlap"] == 1
    assert "recall" not in proxy["summary"]["all"]


def test_recall_threshold_exact():
    rows = [ref(str(i), i*4) for i in range(10)]
    guesses = [pred(str(i), center=[i*4+1, 1, .1]) for i in range(9)]
    assert audit.evaluate(rows, guesses)["summary"]["window"]["recall_at_least_90_percent"]
    assert not audit.evaluate(rows, guesses[:-1])["summary"]["window"]["recall_at_least_90_percent"]


@pytest.mark.parametrize("rows", [[], [ref(status="pending")], [ref(reviewer="")],
                                  [ref(evidence="missing.jpg")], [ref(status="rejected")],
                                  [ref(bounds=[0, 0, 0, 1], notes="bad")],
                                  [ref(), ref("duplicate", notes="more")]])
def test_incomplete_review_blocked(rows):
    seed = seed_data()
    with pytest.raises(ValueError):
        audit.validate(seed, dict(seed, complete=True, reviewer="r", rows=rows))


def test_freeze_prevents_overwrite_and_detects_edits(tmp_path):
    seed = seed_data()
    data = dict(seed, complete=True, reviewer="r", rows=[ref()])
    path = tmp_path / "locked.json"
    audit.freeze(seed, data, path)
    with pytest.raises(FileExistsError):
        audit.freeze(seed, data, path)
    lock = audit.read(path)
    assert audit.verified(seed, lock) == data
    changed = deepcopy(lock)
    changed["review"]["rows"][0]["bounds"][2] += 1
    with pytest.raises(ValueError):
        audit.verified(seed, changed)
    lock["iou"] = .01
    with pytest.raises(ValueError):
        audit.verified(seed, lock)


def test_reads_final_obj_instead_of_detector_records(tmp_path):
    obj = tmp_path / "mesh.obj"
    obj.write_text("v 0 0 0\nv 0 2 0\nv 2 2 0\nv 2 0 0\nusemtl glass_b5\nf 1 2 3\nf 1 3 4\n")
    p, = audit.panels(obj)
    assert p["center"] == [1, 1, 0] and p["width"] == p["height"] == 2
    assert audit.evaluate([ref()], [p])["summary"]["all"]["recall"] == 1
