"""Photo-derived flat colors. Synthetic calibrated images exercise the actual projector."""
import json
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from recon import lod_materials as mat
from recon.config import Settings
from recon.large_roof import _block
from recon.lod_buildings import STANDARD_FACE_COLORS, run_mesh


def _camera(name, x):
    return dict(name=name, model="SIMPLE_PINHOLE", width=256, height=192,
                params=[128., 128., 96.], R=np.diag([1., -1., -1.]).tolist(),
                t=[-x, 0., 10.])


def _roofs(tmp_path):
    cameras = [_camera("left.png", -.3), _camera("right.png", .3)]
    image = np.empty((192, 256, 3), np.uint8)
    image[:, :128] = [170, 80, 55]
    image[:, 128:] = [45, 89, 177]
    for cam in cameras:
        Image.fromarray(image).save(tmp_path / cam["name"])
    v = np.array([[-6, -3, 0], [-1, -3, 0], [-1, 3, 0], [-6, 3, 0],
                  [1, -3, 0], [6, -3, 0], [6, 3, 0], [1, 3, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    return (v, f, np.array(["roof"] * 4, object), np.array([0, 0, 1, 1]),
            cameras, tmp_path, STANDARD_FACE_COLORS)


def test_separate_roofs_and_standard_palette_unchanged(tmp_path):
    args = _roofs(tmp_path)
    labels, palette, report = mat.estimate(*args)
    assert list(labels) == ["roof", "roof", "roof_b1", "roof_b1"]
    assert palette["roof"].tolist() == [170, 80, 55]
    assert palette["roof_b1"].tolist() == [45, 89, 177]
    assert len(report["roof"]["sources"]) == 2
    assert STANDARD_FACE_COLORS["roof"].tolist() == [98, 102, 106]


def test_foreground_cloud_blocks_one_building_without_color_leak(tmp_path):
    args = _roofs(tmp_path)
    x, y = np.meshgrid(np.linspace(.1, 4., 140), np.linspace(-2., 2., 140))
    cloud = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 5.)])
    _, palette, report = mat.estimate(*args, cloud=cloud)
    assert report["roof"]["source"] == "photos"
    assert report["roof_b1"]["source"] == "standard"
    assert np.array_equal(palette["roof_b1"], STANDARD_FACE_COLORS["roof"])


def test_missing_image_repeated_pose_and_cancellation(tmp_path):
    args = _roofs(tmp_path)
    args[4][1]["t"] = args[4][0]["t"]
    assert not mat.estimate(*args)[2]["roof"]["sources"]
    args[4][1] = _camera("missing.png", .5)
    assert not mat.estimate(*args)[2]["roof"]["sources"]
    stop = Event()
    stop.set()
    with pytest.raises(RuntimeError, match="用户取消"):
        mat.estimate(*args, cancel=stop)


def test_outliers_and_glare_do_not_control_palette():
    pixels = [[172, 183, 195]] * 30 + [[48, 75, 23]] * 40 + [[255]*3]*15 + [[8]*3]*12
    assert mat._view_color(pixels, "wall").tolist() == [172, 183, 195]
    views = [(str(i), np.array([i, 0., 0.]), rgb) for i, rgb in
             enumerate(([150., 160., 170.], [152., 158., 174.], [221., 227., 232.]))]
    assert mat._consensus(views)[0].tolist() == [151, 159, 172]
    assert mat._consensus(views[1:])[0] is None


def test_paving_requires_two_supported_connected_zones():
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    views = {i: [(str(x), np.array([x, 0., 0.]), [90 if i < 2 else 175]*3)
                 for x in (0, 1)] for i in range(4)}
    areas = np.full(4, 30.)
    zones = mat._paving_zones(f, areas, views)
    assert zones["pavement_dark"][0] == [0, 1]
    assert zones["pavement_light"][0] == [2, 3]
    del views[0]
    assert not mat._paving_zones(f, areas, views)


def test_start_mesh_exports_same_flat_colors_as_viewer(tmp_path):
    cameras = _roofs(tmp_path)[4]
    settings = Settings(image_dir=tmp_path, output_root=tmp_path)
    dense = SimpleNamespace(points=np.zeros((600, 3)), cameras=cameras)
    buildings = [_block(np.array([[x, -2.], [x+3, -2.], [x+3, 2.], [x, 2.]]), -3, 0)
                 for x in (-5., 2.)]
    mesh = run_mesh(SimpleNamespace(), tmp_path, dense, tmp_path, settings,
                    prepared_buildings=buildings)
    meta = json.loads((tmp_path / "mesh_meta.json").read_text(encoding="utf8"))
    assert meta["texture_backend"] == mesh.material_backend == "photo_colors"
    assert meta["face_types"]["roof"] == 4
    assert mesh.uvs is None and mesh.texture_path is None
    mtl = (tmp_path / "model_detailed.mtl").read_text()
    assert "map_Kd" not in mtl
    for name, color in [("roof", [170, 80, 55]), ("roof_b1", [45, 89, 177])]:
        assert meta["materials"][name]["rgb"] == color
        assert np.any(np.all(mesh.colors == color, axis=1))
        row = mtl.split("newmtl " + name + "\n")[1].split("Kd ")[1].splitlines()[0]
        assert np.allclose(np.fromstring(row, sep=" ") * 255, color, atol=.02)
