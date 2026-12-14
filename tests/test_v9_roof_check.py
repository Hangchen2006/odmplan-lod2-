import json
from tools.v9_wall_diagnostic import diagnose
from tools.v9_roof_check import footprint, iou
import numpy as np
import pytest


def test_ground_ring_iou_ignores_roof_overhang():
    vertices = np.array([[0,0,0],[4,0,0],[4,0,6],[0,0,6],[5,8,6],[0,8,0]])
    first = footprint(vertices)
    assert first.area == 24
    assert iou(first, footprint(vertices+[1,0,0])) == pytest.approx(3/5)


def test_wall_diagnostic_requires_corresponding_export(tmp_path):
    folder = tmp_path / "odm_texturing"
    evidence = folder / "facade_evidence"
    evidence.mkdir(parents=True)
    wall = dict(start_xz=[0., .7], end_xz=[5., .7], ground_y=0., building=3, edge=5,
                openings=[dict(kind="window", bounds=[0., 0., 2., 2.])])
    (evidence/"openings.json").write_text(json.dumps([wall]), encoding="utf8")
    obj = folder/"model_detailed.obj"
    obj.write_text("v 0 0 .84\nv 0 2 .84\nv 2 2 .84\nv 2 0 .84\nusemtl glass_b3\nf 1 2 3\nf 1 3 4\n")
    ref = dict(id="r", kind="window", wall="ref", bounds=[0,0,2,2], axis=[1,0], origin=[0,0,0])
    report = diagnose([ref], tmp_path)
    assert report["panels"][0]["inset_m"] == pytest.approx(.14)
    assert report["summary"]["window"]["candidate_overlap"] == 1
    assert "recall" not in report["summary"]["window"]
    obj.write_text("")
    with pytest.raises(ValueError, match="一一对应"):
        diagnose([ref], tmp_path)
