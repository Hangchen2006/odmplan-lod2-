# -*- coding: utf-8 -*-
"""LOD2 按面正射贴图：分组、装箱、投影、非法线为零。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from recon.lod2_ortho_tex import (
    choose_ppm,
    group_coplanar_faces,
    pack_atlas,
    split_groups_spatially,
    plane_basis,
    project_points,
    split_mesh_with_uvs,
    texture_lod2_ortho,
)


def _box_mesh(origin=(0, 0, 0), size=(4.0, 3.0, 2.5)):
    """ENU 盒子：x east, y north, z up。底面 z=0，顶面 z=height。"""
    ox, oy, oz = origin
    sx, sy, sz = size
    V = np.array([
        [ox, oy, oz], [ox + sx, oy, oz], [ox + sx, oy + sy, oz], [ox, oy + sy, oz],
        [ox, oy, oz + sz], [ox + sx, oy, oz + sz], [ox + sx, oy + sy, oz + sz], [ox, oy + sy, oz + sz],
    ], np.float64)
    # 12 三角形，外法向
    F = np.array([
        [0, 2, 1], [0, 3, 2],          # bottom -Z
        [4, 5, 6], [4, 6, 7],          # top +Z
        [0, 1, 5], [0, 5, 4],          # south -Y
        [3, 7, 6], [3, 6, 2],          # north +Y
        [0, 4, 7], [0, 7, 3],          # west -X
        [1, 2, 6], [1, 6, 5],          # east +X
    ], np.int32)
    return V, F


def test_group_merges_coplanar_quads():
    V, F = _box_mesh()
    groups = group_coplanar_faces(V, F)
    kinds = {g["kind"]: 0 for g in groups}
    # 6 个面：1 屋顶 + 1 底面(other/roof 朝上翻?) + 4 墙
    # 底面法向会被翻成朝上，可能与屋顶因平面距离（height=2.5）而不合并
    assert len(groups) == 6
    walls = [g for g in groups if g["kind"] == "wall"]
    roofs = [g for g in groups if g["kind"] == "roof"]
    assert len(walls) == 4
    assert len(roofs) >= 1
    # 每个外立面恰好 2 个三角形
    areas = sorted(g["area"] for g in walls)
    assert areas == pytest.approx([3.0 * 2.5, 3.0 * 2.5, 4.0 * 2.5, 4.0 * 2.5], rel=1e-6)
    for g in walls:
        assert len(g["face_indices"]) == 2


def test_group_separates_offset_parallel_walls():
    # 两堵平行墙（同一法向，平面相距 5m）
    V = np.array([
        [0, 0, 0], [4, 0, 0], [4, 0, 3], [0, 0, 3],
        [0, 5, 0], [4, 5, 0], [4, 5, 3], [0, 5, 3],
    ], np.float64)
    F = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
    ], np.int32)
    groups = group_coplanar_faces(V, F, dist_tol=0.18)
    assert len(groups) == 2
    assert all(len(g["face_indices"]) == 2 for g in groups)


def test_plane_basis_wall_v_goes_up():
    n = np.array([0.0, -1.0, 0.0])
    nn, u, v = plane_basis(n, "wall")
    assert v[2] == pytest.approx(1.0, abs=1e-6)
    assert abs(float(np.dot(u, n))) < 1e-6
    assert abs(float(np.dot(v, n))) < 1e-6


def test_project_pinhole_center():
    # 相机在原点，看向 +Z，焦距 100，主点 (50, 40)
    cam = {
        "model": "PINHOLE",
        "params": [100.0, 100.0, 50.0, 40.0],
        "K": [[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]],
        "R": np.eye(3).tolist(),
        "t": [0.0, 0.0, 0.0],
        "center": [0.0, 0.0, 0.0],
        "width": 100, "height": 80,
        "name": "cam0",
    }
    pts = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]])
    u, v, z, ok = project_points(pts, cam)
    assert ok.all()
    assert u[0] == pytest.approx(50.0)
    assert v[0] == pytest.approx(40.0)
    assert u[1] == pytest.approx(50.0 + 100.0 * 1.0 / 5.0)
    assert z[0] == pytest.approx(5.0)


def test_project_simple_radial_changes_offset():
    cam = {
        "model": "SIMPLE_RADIAL",
        "params": [100.0, 50.0, 40.0, -0.2],
        "K": [[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]],
        "R": np.eye(3).tolist(),
        "t": [0.0, 0.0, 0.0],
        "center": [0.0, 0.0, 0.0],
        "width": 100, "height": 80, "name": "c",
    }
    pts = np.array([[1.0, 0.0, 5.0]])
    u_d, _, _, _ = project_points(pts, cam)
    cam0 = dict(cam, params=[100.0, 50.0, 40.0, 0.0], model="SIMPLE_PINHOLE")
    u0, _, _, _ = project_points(pts, cam0)
    # k<0 桶形，边缘点向内收
    assert float(u_d[0]) < float(u0[0])


def test_visible_atlas_uses_second_photo_for_missing_roof_area(tmp_path: Path):
    from PIL import Image

    vertices = np.array([[-6, -1.5, 0], [6, -1.5, 0], [6, 1.5, 0], [-6, 1.5, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    rotation = np.diag([1, -1, -1])
    cameras = []
    for index, (x, color) in enumerate([(-3, (120, 75, 40)), (3, (55, 120, 180))]):
        center = np.array([x, 0, 5])
        name = f"part_{index}.png"
        Image.new("RGB", (128, 128), color).save(tmp_path / name)
        cameras.append(dict(name=name, center=center, R=rotation, t=-rotation @ center,
                            model="PINHOLE", params=[55, 55, 64, 64], width=128, height=128))
    first = texture_lod2_ortho(vertices, faces, cameras[:1], tmp_path, tmp_path / "one",
                               max_atlas=256, fill_visible=True)
    both = texture_lod2_ortho(vertices, faces, cameras, tmp_path, tmp_path / "two",
                              max_atlas=256, fill_visible=True)

    assert first["groups"][0]["coverage"] < 0.8
    assert both["groups"][0]["coverage"] > 0.98
    assert len(both["groups"][0]["sources"]) == 2
    assert len(both["faces"]) == len(faces)


def test_pack_atlas_no_overlap_and_uv_unit(tmp_path: Path):
    # 两块纯色补丁
    a = np.zeros((20, 30, 4), np.uint8)
    a[..., :3] = (255, 0, 0)
    a[..., 3] = 255
    b = np.zeros((10, 40, 4), np.uint8)
    b[..., :3] = (0, 255, 0)
    b[..., 3] = 255
    patches = [
        {"patch": a, "width_m": 1, "height_m": 1, "origin": np.zeros(3),
         "u": np.array([1.0, 0, 0]), "v": np.array([0, 1.0, 0]),
         "n": np.array([0, 0, 1.0]), "ppm": 20.0, "pad": 0},
        {"patch": b, "width_m": 1, "height_m": 1, "origin": np.zeros(3),
         "u": np.array([1.0, 0, 0]), "v": np.array([0, 1.0, 0]),
         "n": np.array([0, 0, 1.0]), "ppm": 20.0, "pad": 0},
    ]
    atlas, xy = pack_atlas(patches, atlas_cap=128)
    assert atlas.ndim == 3 and atlas.shape[2] == 3
    assert max(atlas.shape[0], atlas.shape[1]) <= 128
    assert len(xy) == 2
    # 轴对齐矩形不重叠
    boxes = []
    for (x, y), p in zip(xy, patches):
        h, w = p["patch"].shape[:2]
        tw, th = p.get("atlas_size", (w, h))
        boxes.append((x, y, x + tw, y + th))
    (x0, y0, x1, y1), (u0, v0, u1, v1) = boxes
    overlap = not (x1 <= u0 or u1 <= x0 or y1 <= v0 or v1 <= y0)
    assert not overlap
    assert atlas[xy[0][1] + 2, xy[0][0] + 2].tolist() == [255, 0, 0]
    assert atlas[xy[1][1] + 2, xy[1][0] + 2].tolist() == [0, 255, 0]


def test_texture_synthetic_box_nonzero_normals_and_uvs(tmp_path: Path):
    V, F = _box_mesh(size=(4.0, 3.0, 2.0))
    # 一张红图：相机在南墙外，看向 +Y
    # 南墙在 y=0，法向 -Y，相机应在 y<0
    # 世界 ENU，相机中心 (2, -6, 1)，看向 +Y
    # COLMAP: R 把世界转到相机，相机 +Z 为前
    # forward_world = [0,1,0], up_world=[0,0,1], right=[1,0,0]
    # R rows = camera axes in world: x_cam=right, y_cam=-up?
    # forward_world = R.T @ [0,0,1] => R's third column is forward?
    # sfm: "forward": (R.T @ [0,0,1]) so R.T columns... R.T @ e_z = third row of R?
    # (R.T @ [0,0,1]) = R's third row? No: R.T @ ez = third column of R.T = third row of R.
    # Wait: R.T @ ez is the third column of R.T, which is the third row of R.
    # Let's set R such that R @ X_world + t = X_cam, and camera looks at +Y world.
    # Camera axes (in world): x=[1,0,0], y=[0,0,-1] (cam y down), z=[0,1,0] (forward)
    # R maps world to camera: rows are camera axes in world.
    R = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])
    C = np.array([2.0, -6.0, 1.0])
    t = -R @ C
    cam = {
        "name": "south.jpg",
        "model": "SIMPLE_PINHOLE",
        "params": [800.0, 400.0, 300.0],
        "K": [[800.0, 0, 400.0], [0, 800.0, 300.0], [0, 0, 1]],
        "R": R.tolist(),
        "t": t.tolist(),
        "center": C.tolist(),
        "width": 800, "height": 600,
    }
    img = np.zeros((600, 800, 3), np.uint8)
    img[:] = (200, 40, 40)
    from PIL import Image
    Image.fromarray(img).save(tmp_path / "south.jpg")

    out = texture_lod2_ortho(
        V, F, [cam], tmp_path, tmp_path / "tex", max_atlas=1024)
    assert Path(out["texture"]).is_file()
    assert out["uvs"].shape[0] == out["vertices"].shape[0]
    assert out["faces"].shape[1] == 3
    assert len(out["faces"]) == len(F)
    lens = np.linalg.norm(np.asarray(out["normals"]), axis=1)
    assert float(lens.min()) > 0.5
    assert not bool(np.allclose(out["normals"], 0))
    uv = np.asarray(out["uvs"])
    assert np.isfinite(uv).all()
    assert uv.min() >= -0.05
    assert uv.max() <= 1.05
    # 南墙顶点应采到红色
    from PIL import Image as _I
    atlas = np.asarray(_I.open(out["texture"]).convert("RGB"))
    ah, aw = atlas.shape[:2]
    # 原始南墙顶点 0,1,5,4
    # 拆分后找 y≈0 的顶点
    V2 = np.asarray(out["vertices"])
    south = np.abs(V2[:, 1]) < 1e-8
    assert south.any()
    xs = np.clip((uv[south, 0] * (aw - 1)).astype(int), 0, aw - 1)
    ys = np.clip((uv[south, 1] * (ah - 1)).astype(int), 0, ah - 1)
    pix = atlas[ys, xs]
    # 至少大部分是红
    assert float(pix[:, 0].mean()) > 120
    assert float(pix[:, 0].mean()) > float(pix[:, 1].mean()) + 40
    assert out["uv_flip"] in (False, True)
    assert out["backend"] == "LOD2 ortho atlas"
    assert max(out["atlas_size"]) <= 1024


def test_split_groups_spatially_tiles_large_plane():
    # 一块 20m x 20m 水平屋顶，两个三角形，面积 400
    V = np.array([
        [0, 0, 2], [20, 0, 2], [20, 20, 2], [0, 20, 2],
    ], np.float64)
    F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    groups = group_coplanar_faces(V, F)
    assert len(groups) == 1
    tiles = split_groups_spatially(groups, V, F, max_extent=10.0, max_area=90.0)
    assert len(tiles) >= 2
    assert abs(sum(g["area"] for g in tiles) - 400.0) < 1e-6
    assert all(g["kind"] == "roof" for g in tiles)


def test_industrial_walls_keep_winding_across_a_passage():
    v, f = _box_mesh()
    vertices = np.vstack([v, v + [0, 9, 0]])
    faces = np.vstack([f[6:8], f[4:6] + len(v)])
    groups = group_coplanar_faces(vertices, faces, oriented=True)
    first, second = sorted(groups, key=lambda g: g["centroid"][1])
    np.testing.assert_allclose(first["normal"], [0, 1, 0])
    np.testing.assert_allclose(second["normal"], [0, -1, 0])


def test_nadir_photo_does_not_texture_industrial_wall(tmp_path):
    from PIL import Image

    vertices, faces = _box_mesh()
    rotation = np.diag([1, -1, -1])
    center = np.array([2, -5, 15])
    camera = dict(name="nadir.png", center=center, R=rotation, t=-rotation @ center,
                  model="PINHOLE", params=[55, 55, 64, 64], width=128, height=128)
    Image.new("RGB", (128, 128), "red").save(tmp_path / camera["name"])
    result = texture_lod2_ortho(vertices, faces[2:6], [camera], tmp_path,
                                tmp_path / "tex", max_atlas=256, fill_visible=True,
                                face_classes=["roof", "roof", "wall", "wall"])
    groups = {g["kind"]: g for g in result["groups"]}
    assert groups["roof"]["coverage"] > .9
    assert groups["wall"]["coverage"] == 0
    assert not groups["wall"]["sources"]


def test_oblique_roof_depth_uses_inverse_depth_for_occlusion():
    from recon.lod2_ortho_tex import _fill_depth_triangle

    depth = np.full((5, 5), np.inf)
    _fill_depth_triangle(depth, np.array([[0, 0], [4, 0], [0, 4]]),
                         np.array([2., 6., 6.]), perspective=True)
    assert depth[1, 1] == pytest.approx(3.)
    assert np.isinf(depth[4, 4])
