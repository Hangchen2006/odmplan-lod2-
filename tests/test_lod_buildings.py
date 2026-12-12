# -*- coding: utf-8 -*-
"""LOD2 足迹规则化 / 屋顶拟合 / 块体导出（无 CUDA）。"""
from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from recon.config import DenseResult, Settings
from recon import lod_buildings as lod


def _box_cloud(x0, x1, z0, z1, y0, y1, n=800, seed=0):
    rng = np.random.default_rng(seed)
    # walls + roof slab points
    pts = []
    # interior volume samples denser near roof
    xs = rng.uniform(x0, x1, n)
    zs = rng.uniform(z0, z1, n)
    ys = rng.uniform(y0 + 0.2, y1, n)
    pts.append(np.stack([xs, ys, zs], axis=1))
    # ground ring outside
    g = rng.uniform(-2, 12, (n // 2, 3))
    g[:, 1] = rng.uniform(y0 - 0.05, y0 + 0.15, len(g))
    pts.append(g)
    return np.concatenate(pts, axis=0)


def _l_shape_cloud(seed=1):
    """L 形建筑点云：两段矩形条。"""
    a = _box_cloud(0, 10, 0, 4, 0, 6, n=600, seed=seed)
    b = _box_cloud(0, 4, 0, 12, 0, 6, n=600, seed=seed + 1)
    ground = np.random.default_rng(seed + 2).uniform(-3, 15, (400, 3))
    ground[:, 1] = np.random.default_rng(seed + 3).uniform(-0.05, 0.1, 400)
    return np.concatenate([a, b, ground], axis=0)


class LodFootprintTests(unittest.TestCase):
    def test_regularize_keeps_l_not_aabb(self):
        # 手工 L 多边形（已近似正交）
        poly = np.array([
            [0, 0], [10, 0], [10, 4], [4, 4], [4, 12], [0, 12],
        ], np.float64)
        out = lod.regularize_footprint(poly, tol=0.3)
        self.assertGreaterEqual(len(out), 4)
        area = lod._poly_area(out)
        self.assertGreater(area, 70)   # 10*4 + 4*8 = 72
        self.assertLess(area, 130)    # 远小于外接矩形 10*12=120 仍可，但不应爆到更大乱形
        # 不应被收成单一 10x12 矩形（面积 120）；允许轻微膨胀，但顶点数应 >4
        self.assertGreaterEqual(len(out), 5)

    def test_regularize_rect_stays_rect(self):
        poly = np.array([[0, 0], [8, 0.1], [8.1, 5], [0.1, 5]], np.float64)
        out = lod.regularize_footprint(poly, tol=0.25)
        self.assertGreaterEqual(len(out), 4)
        self.assertGreater(lod._poly_area(out), 30)


    def test_cell_size_small_site_fine(self):
        # 对角线约 40 m 的小场地：格子应在 0.25–0.40 m，不能到 1–2 m
        xz = np.array([[0.0, 0.0], [36.0, 0.0], [36.0, 18.0], [0.0, 18.0]], np.float64)
        cell = lod._cell_size_m(xz)
        self.assertGreaterEqual(cell, 0.25)
        self.assertLessEqual(cell, 0.40)

    def test_collapse_stairs_straightens_wall(self):
        # 一条墙上的像素台阶应被收直
        poly = np.array([
            [0, 0], [5, 0], [5, 0.3], [5.3, 0.3], [5.3, 0.6], [5.6, 0.6],
            [5.6, 4], [0, 4],
        ], np.float64)
        out = lod._collapse_axis_stairs(poly, min_step=0.35)
        self.assertGreaterEqual(len(out), 4)
        self.assertLessEqual(len(out), len(poly))
        # 不应再保留多段 <0.35 的短台阶边
        n = len(out)
        short = 0
        for i in range(n):
            d = float(np.linalg.norm(out[(i + 1) % n] - out[i]))
            if 1e-6 < d < 0.34:
                short += 1
        self.assertLessEqual(short, 1)

    def test_collapse_one_meter_jog(self):
        # 长墙之间 1.2 m 错位应被收直，且保持正交
        poly = np.array([
            [0, 0], [10, 0], [10, 1.2], [22, 1.2], [22, 8], [0, 8],
        ], np.float64)
        out = lod._collapse_axis_stairs(poly, min_step=1.6)
        self.assertLessEqual(len(out), 5)
        n = len(out)
        jogs = 0
        for i in range(n):
            e = out[(i + 1) % n] - out[i]
            if 0.2 < min(abs(float(e[0])), abs(float(e[1]))) < 1.55:
                jogs += 1
            # 仍应正交
            self.assertFalse(abs(float(e[0])) > 0.2 and abs(float(e[1])) > 0.2)
        self.assertEqual(jogs, 0)
        # 面积变化应来自 1.2m 错位，而不是被收成无关形状
        self.assertGreater(lod._poly_area(out), 140)



class LodRoofTests(unittest.TestCase):
    def test_flat_roof_one_plane(self):
        rng = np.random.default_rng(0)
        xz = rng.uniform(0, 5, (200, 2))
        y = np.full(200, 8.0) + rng.normal(0, 0.05, 200)
        pts = np.column_stack([xz[:, 0], y, xz[:, 1]])
        planes = lod.fit_roof_planes(pts, max_planes=3)
        self.assertGreaterEqual(len(planes), 1)
        n, d = planes[0]
        self.assertGreater(abs(n[1]), 0.85)

    def test_gable_two_planes(self):
        rng = np.random.default_rng(1)
        pts = []
        for _ in range(150):
            x, z = rng.uniform(0, 8), rng.uniform(0, 4)
            # 人字：脊在 x=4
            y = 6.0 + 0.4 * (4.0 - abs(x - 4.0))
            pts.append([x, y + rng.normal(0, 0.03), z])
        planes = lod.fit_roof_planes(np.asarray(pts), max_planes=3)
        self.assertGreaterEqual(len(planes), 1)



    def test_steep_plane_rejected_no_spike(self):
        """近竖直平面不得把屋顶抬到异常高度。"""
        rng = np.random.default_rng(9)
        # 水平屋顶点 y≈8
        xz = rng.uniform(0, 6, (180, 2))
        flat = np.column_stack([xz[:, 0], np.full(180, 8.0) + rng.normal(0, 0.04, 180), xz[:, 1]])
        # 混入墙面点（近竖直），若被当成屋顶会外推尖刺
        wall = []
        for _ in range(120):
            x = rng.uniform(0, 0.15)
            y = rng.uniform(0, 8)
            z = rng.uniform(0, 6)
            wall.append([x, y, z])
        pts = np.concatenate([flat, np.asarray(wall)], axis=0)
        planes = lod.fit_roof_planes(pts, max_planes=3)
        for n, d in planes:
            self.assertGreaterEqual(abs(n[1]), 0.49, msg=f"steep plane leaked: n={n}")
        # 即使手工塞入近竖直平面，_roof_y 也必须夹紧
        steep = (np.array([0.98, 0.05, 0.0]), 0.0)  # nearly vertical
        y = lod._roof_y([steep], x=3.0, z=3.0, eaves_y=8.0, roof_y_max=9.5)
        self.assertLessEqual(y, 9.5 + 1e-6)
        self.assertGreaterEqual(y, 8.0 - 1e-6)
        # 无夹紧时 _plane_y_at 应对陡平面返回 nan
        self.assertFalse(np.isfinite(lod._plane_y_at(steep[0], steep[1], 3.0, 3.0)))



class LodMeshExportTests(unittest.TestCase):
    def test_build_mesh_box(self):
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 8.0
        s.lod_min_height_m = 1.0
        pts = _box_cloud(0, 8, 0, 6, 0.0, 5.0, n=1200)
        buildings = lod.extract_buildings(pts, s)
        self.assertGreaterEqual(len(buildings), 1)
        mesh = lod.build_mesh_from_buildings(buildings)
        V, F, N, types = mesh
        # 新做法不再单独生成檐口环：矩形盒 = 底环 4 + 屋面环 4
        self.assertGreaterEqual(len(V), 8)
        self.assertGreaterEqual(len(F), 10)  # 4 面墙 x2 + 2 屋面三角
        # 墙应接近竖直：部分法线 XZ 分量大
        self.assertEqual(V.shape[1], 3)
        self.assertEqual(len(types), len(F))
        self.assertIn("wall", set(types))
        self.assertIn("roof", set(types))

    def test_face_types_and_standard_colors_distinct(self):
        b = lod.Building(
            footprint_xz=np.array([[0, 0], [8, 0], [8, 6], [0, 6]], np.float64),
            ground_y=0.0, eaves_y=4.0,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -5.0)],
            roof_y_max=6.0)
        V, F, N, types = lod.build_mesh_from_buildings([b])
        self.assertEqual(len(types), len(F))
        self.assertIn("wall", set(types))
        self.assertIn("roof", set(types))
        pts = _box_cloud(0, 8, 0, 6, 0.0, 5.0, n=200)
        V2, F2, gy = lod.append_ground_quad(V, F, pts, [b])
        types2 = lod.classify_face_types(V2, F2, ground_y=gy)
        self.assertIn("ground", set(types2))
        V3, F3, C, T = lod.color_mesh_by_face_type(V2, F2, types2)
        self.assertEqual(len(C), len(V3))
        uniq = {tuple(c) for c in C}
        wall = tuple(lod.STANDARD_FACE_COLORS["wall"])
        roof = tuple(lod.STANDARD_FACE_COLORS["roof"])
        ground = tuple(lod.STANDARD_FACE_COLORS["ground"])
        self.assertIn(wall, uniq)
        self.assertIn(roof, uniq)
        self.assertIn(ground, uniq)
        # 墙/屋/地三色欧氏距离应足够大；挑檐/女儿墙可以有额外色
        def _dist(a, b):
            return float(np.linalg.norm(np.array(a, float) - np.array(b, float)))
        self.assertGreater(_dist(wall, roof), 80)
        self.assertGreater(_dist(roof, ground), 40)
        self.assertGreater(_dist(wall, ground), 40)

    def test_run_mesh_synthetic(self):
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 8.0
        s.lod_min_height_m = 1.0
        s.texture_mesh = False
        s.lod_detail = False  # 本测试只看 LOD2 纯体块标准色
        pts = _box_cloud(0, 8, 0, 6, 0.0, 5.0, n=1500, seed=4)
        cols = np.full((len(pts), 3), 140, np.uint8)
        dense = DenseResult(
            points=pts.astype(np.float32), colors=cols,
            point_count_raw=len(pts), point_count=len(pts),
            voxel_size=0.1, cameras=[], up_vector=[0.0, 0.0, 1.0])
        sfm = type("S", (), {"up_vector": [0.0, 0.0, 1.0]})()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            mesh = lod.run_mesh(sfm, td / "mvs", dense, td / "tex", s)
            self.assertIsNotNone(mesh)
            self.assertGreater(mesh.face_count, 4)
            self.assertTrue(mesh.ply_path.exists())
            self.assertEqual(len(mesh.colors), len(mesh.vertices))
            self.assertTrue(np.any(np.asarray(mesh.colors) > 0))
            # 默认标准色：墙/屋/地应能一眼分开
            uniq = {tuple(c) for c in np.asarray(mesh.colors, np.uint8)}
            self.assertGreaterEqual(len(uniq), 2)
            pal = {tuple(v) for v in lod.STANDARD_FACE_COLORS.values()}
            self.assertTrue(uniq <= pal)
            self.assertIsNone(getattr(mesh, "texture_path", None) or None)
            meta = (td / "tex" / "mesh_meta.json")
            self.assertTrue(meta.exists())
            body = meta.read_text(encoding="utf-8")
            self.assertIn("LOD2", body)
            self.assertIn("standard", body)

    def test_run_mesh_synthetic_detail(self):
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 8.0
        s.lod_min_height_m = 1.0
        s.texture_mesh = False
        s.lod_detail = True
        pts = _box_cloud(0, 8, 0, 6, 0.0, 6.6, n=1500, seed=5)
        cols = np.full((len(pts), 3), 140, np.uint8)
        dense = DenseResult(
            points=pts.astype(np.float32), colors=cols,
            point_count_raw=len(pts), point_count=len(pts),
            voxel_size=0.1, cameras=[], up_vector=[0.0, 0.0, 1.0])
        sfm = type("S", (), {"up_vector": [0.0, 0.0, 1.0]})()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            mesh = lod.run_mesh(sfm, td / "mvs", dense, td / "tex", s)
            self.assertIsNotNone(mesh)
            uniq = {tuple(c) for c in np.asarray(mesh.colors, np.uint8)}
            self.assertGreater(len(uniq), 3)
            obj = td / "tex" / "model_detailed.obj"
            mtl = td / "tex" / "model_detailed.mtl"
            self.assertTrue(obj.exists())
            self.assertTrue(mtl.exists())
            body = obj.read_text(encoding="utf-8")
            self.assertIn("usemtl glass", body)
            self.assertIn("usemtl parapet", body)
            self.assertIn("newmtl glass", mtl.read_text(encoding="utf-8"))
            meta = json.loads((td / "tex" / "mesh_meta.json").read_text(encoding="utf-8"))
            self.assertIn("trim", meta.get("face_types", {}))

    def test_detail_mesh_windows_and_parapet(self):
        from recon import lod_detail
        b = lod.Building(
            footprint_xz=np.array([[0, 0], [12, 0], [12, 8], [0, 8]], np.float64),
            ground_y=0.0, eaves_y=6.6,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -6.6)],
            roof_y_max=7.6)
        V, F, T = lod_detail.build_detail_mesh([b])
        self.assertGreater(len(F), 100)
        self.assertEqual(len(T), len(F))
        kinds = set(T)
        self.assertIn("glass", kinds)
        self.assertIn("trim", kinds)
        self.assertIn("parapet", kinds)
        self.assertIn("plinth", kinds)
        self.assertIn("door", kinds)
        # 两层、每边至少 1 扇窗：玻璃面数成对出现
        self.assertGreaterEqual(int(np.sum(T == "glass")), 16)
        # 细节不应把建筑撑到足迹外太远（最大出挑 0.2 m）
        self.assertLess(float(V[:, 0].max()), 12.3)
        self.assertLess(float(V[:, 2].max()), 8.3)

    def test_l_shape_not_single_aabb(self):
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 10.0
        s.lod_min_height_m = 1.0
        pts = _l_shape_cloud()
        buildings = lod.extract_buildings(pts, s)
        self.assertGreaterEqual(len(buildings), 1)
        # 至少一栋足迹面积应明显小于外接矩形（允许合并为一栋 L）
        b = max(buildings, key=lambda x: lod._poly_area(x.footprint_xz))
        poly = b.footprint_xz
        area = lod._poly_area(poly)
        aabb = (poly[:, 0].max() - poly[:, 0].min()) * (poly[:, 1].max() - poly[:, 1].min())
        self.assertLess(area, aabb * 0.95 + 1e-6)




class LodCleanupTests(unittest.TestCase):
    def test_one_meter_jog_merged_l_kept(self):
        # 真实 L 南墙加 1.2 m 错位：应收直墙，但凹角还在
        poly = np.array([
            [0, 0], [10, 0], [10, 1.2], [18, 1.2],
            [18, 6], [6, 6], [6, 16], [0, 16],
        ], np.float64)
        area0 = lod._poly_area(poly)
        aabb0 = (poly[:, 0].max() - poly[:, 0].min()) * (poly[:, 1].max() - poly[:, 1].min())
        self.assertLess(area0 / aabb0, 0.85)
        out = lod.clean_ortho_footprint(poly, min_step=1.6, min_width=1.15)
        self.assertGreaterEqual(len(out), 6)
        self.assertLessEqual(len(out), 8)
        area = lod._poly_area(out)
        aabb = (out[:, 0].max() - out[:, 0].min()) * (out[:, 1].max() - out[:, 1].min())
        self.assertLess(area / aabb, 0.85)
        self.assertGreater(area, 70)
        # 缺口中心仍在足迹外
        from recon.lod_buildings import _point_in_poly
        inside = _point_in_poly(np.array([[12.0, 12.0]]), out)
        self.assertFalse(bool(inside[0]))

    def test_remove_spike_and_keep_l(self):
        # L 加上 A-B-A 尖刺和 0.7m 台阶
        poly = np.array([
            [0, 0], [10, 0], [10, 0.7], [10, 0], [10, 4],
            [4, 4], [4, 12], [0, 12],
        ], np.float64)
        out = lod.clean_ortho_footprint(poly, min_step=1.0, min_width=1.15)
        self.assertGreaterEqual(len(out), 5)
        self.assertLessEqual(len(out), 8)
        area = lod._poly_area(out)
        self.assertGreater(area, 65)
        self.assertLess(area, 90)
        aabb = (out[:, 0].max() - out[:, 0].min()) * (out[:, 1].max() - out[:, 1].min())
        self.assertLess(area, aabb * 0.95 + 1e-6)

    def test_drop_skinny_bump_keeps_l(self):
        # L 南侧加一条 0.6m 宽的细凸出
        poly = np.array([
            [0, 0], [5, 0], [5, -0.6], [6, -0.6], [6, 0],
            [10, 0], [10, 4], [4, 4], [4, 12], [0, 12],
        ], np.float64)
        out = lod.drop_skinny_bumps(poly, min_width=1.15, max_area=8.0)
        out = lod._remove_spikes_and_backtracks(out)
        self.assertGreaterEqual(lod._poly_area(out), 68)
        self.assertLess(lod._poly_min_width(out) or lod._poly_area(out), 1e9)
        # 细凸出应被收掉：最低 z 不再明显低于 0
        self.assertGreaterEqual(out[:, 1].min(), -0.15)

    def test_wall_edges_orthogonal_after_clean(self):
        poly = np.array([
            [0, 0], [8, 0.05], [8.05, 5], [3.0, 5.02], [3.0, 9.0], [0.04, 9.0],
        ], np.float64)
        out = lod.regularize_footprint(poly, tol=0.3)
        out = lod.clean_ortho_footprint(out, min_step=0.8)
        n = len(out)
        self.assertGreaterEqual(n, 4)
        bad = 0
        for i in range(n):
            e = out[(i + 1) % n] - out[i]
            if abs(e[0]) > 0.2 and abs(e[1]) > 0.2:
                bad += 1
        self.assertEqual(bad, 0)

    def test_triangulate_l_stays_inside(self):
        poly = np.array([
            [0, 0], [10, 0], [10, 4], [4, 4], [4, 12], [0, 12],
        ], np.float64)
        faces = lod.triangulate_footprint(poly)
        self.assertGreaterEqual(len(faces), 4)
        # 缺口中心 (7, 8) 不应落在任何屋顶三角形内
        notch = np.array([7.0, 8.0])
        inside = 0
        for i0, i1, i2 in faces:
            if lod._point_in_tri(notch, poly[i0], poly[i1], poly[i2]):
                inside += 1
        self.assertEqual(inside, 0)
        # 主体内部 (2, 2) 应在某一三角形内
        core = np.array([2.0, 2.0])
        hit = any(lod._point_in_tri(core, poly[i0], poly[i1], poly[i2])
                  for i0, i1, i2 in faces)
        self.assertTrue(hit)

    def test_merge_near_flat_planes_keeps_gable(self):
        # 两块近水平噪声应合并
        y = 8.0
        p1 = (np.array([0.02, 0.9997, 0.0]), -y)
        p2 = (np.array([-0.01, 0.9999, 0.02]), -(y + 0.05))
        rng = np.random.default_rng(0)
        pts = np.column_stack([
            rng.uniform(0, 6, 80),
            np.full(80, y) + rng.normal(0, 0.04, 80),
            rng.uniform(0, 4, 80),
        ])
        merged = lod.merge_roof_planes([p1, p2], pts, ang_deg=10.0, y_tol=0.4)
        self.assertEqual(len(merged), 1)
        # 人字：两坡夹角大、中线两侧落差明显，应保留两块
        n_l = np.array([0.4, 0.9165, 0.0]); n_l = n_l / np.linalg.norm(n_l)
        n_r = np.array([-0.4, 0.9165, 0.0]); n_r = n_r / np.linalg.norm(n_r)
        # n·p + d = 0, 在 (2, 6.4, 0) / (6, 6.4, 0) 处
        d_l = -float(np.dot(n_l, np.array([2.0, 6.4, 0.0])))
        d_r = -float(np.dot(n_r, np.array([6.0, 6.4, 0.0])))
        gable_pts = []
        for _ in range(80):
            x = float(rng.uniform(0, 8)); z = float(rng.uniform(0, 4))
            yv = 6.0 + 0.4 * (4.0 - abs(x - 4.0))
            gable_pts.append([x, yv, z])
        kept = lod.merge_roof_planes([(n_l, d_l), (n_r, d_r)],
                                     np.asarray(gable_pts), ang_deg=10.0, y_tol=0.4)
        self.assertGreaterEqual(len(kept), 2)

    def test_sliver_faces_dropped(self):
        V = np.array([
            [0, 0, 0], [4, 0, 0], [0, 0, 4],
            [0, 0, 0.001], [0.001, 0, 0], [0, 0.001, 0],
        ], np.float64)
        F = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
        out = lod._drop_sliver_faces(V, F, min_area=0.025, max_aspect=40.0)
        self.assertEqual(len(out), 1)
        self.assertEqual(list(out[0]), [0, 1, 2])

    def test_ground_plane_is_simple_quad(self):
        pts = _box_cloud(0, 8, 0, 6, 0.0, 5.0, n=400)
        b = lod.Building(
            footprint_xz=np.array([[0, 0], [8, 0], [8, 6], [0, 6]], np.float64),
            ground_y=0.0, eaves_y=4.0,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -5.0)],
            roof_y_max=6.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            r_up = np.eye(3)
            g = lod.build_ground_plane(pts, [b], r_up, cameras=None,
                                       image_dir=None, tex_dir=td)
            self.assertIsNotNone(g)
            V, F = g["vertices"], g["faces"]
            self.assertEqual(len(V), 4)
            self.assertEqual(len(F), 2)
            self.assertLess(float(np.ptp(V[:, 1])), 1e-6)
            self.assertTrue(Path(g["texture"]).exists())
            self.assertEqual(g["uvs"].shape, (4, 2))


class LodHoleTests(unittest.TestCase):
    """院落内孔 / 多部件 / 无点数据洞 / 绕序 / 缓坡 / 坐标轴。"""

    OUTER = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float64)
    HOLE = np.array([[3, 3], [3, 7], [7, 7], [7, 3]], np.float64)  # CW

    def test_triangulate_polygon_with_hole(self):
        tris = lod.triangulate_polygon(self.OUTER, [self.HOLE])
        self.assertGreaterEqual(len(tris), 8)
        coords = np.vstack([self.OUTER, self.HOLE])
        self.assertLess(int(np.max(tris)), len(coords))
        area = 0.0
        for i0, i1, i2 in tris:
            a, b, c = coords[i0], coords[i1], coords[i2]
            area += 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) -
                              (b[1] - a[1]) * (c[0] - a[0]))
        self.assertAlmostEqual(area, 84.0, delta=0.02)

    def test_mask_loops_multipart_and_hole(self):
        m = np.zeros((24, 40), np.uint8)
        m[3:13, 3:13] = 1
        m[3:13, 22:32] = 1
        loops = lod._mask_boundary_loops(m, 0.0, 0.0, 1.0)
        outers = [p for p in loops if lod._poly_signed_area(p) > 0]
        self.assertEqual(len(outers), 2)
        parts = lod._footprint_parts_from_component(
            m > 0, 0.0, 0.0, 1.0, min_step=0.5)
        self.assertEqual(len(parts), 2)
        # 单个部件 + 封闭内孔：外环 CCW，孔 CW
        ring = np.ones((14, 14), np.uint8)
        ring[5:9, 5:9] = 0
        loops = lod._mask_boundary_loops(ring, 0.0, 0.0, 1.0)
        self.assertTrue(any(lod._poly_signed_area(p) > 0 for p in loops))
        self.assertTrue(any(lod._poly_signed_area(p) < 0 for p in loops))
        parts = lod._footprint_parts_from_component(
            ring > 0, 0.0, 0.0, 1.0, min_step=0.5)
        self.assertEqual(len(parts), 1)
        self.assertEqual(len(parts[0][1]), 1)

    def test_invalid_simplified_outline_preserves_raster_outline(self):
        mask = np.ones((2, 2), dtype=bool)
        crossing = np.array([[0, 0], [2, 0], [2, 1], [3, 1], [3, 2],
                             [2, 2], [2, 1], [1, 1], [1, 2], [0, 2]], float)
        with patch.object(lod, "_simplify_loop", return_value=crossing):
            parts = lod._footprint_parts_from_component(mask, 0, 0, 1, 0.7)
        self.assertEqual(len(parts), 1)
        self.assertAlmostEqual(lod._poly_area(parts[0][0]), 4.0)

    def test_fill_unsupported_data_hole_keeps_courtyard(self):
        # 封闭内孔但内部完全无点 -> 判为数据洞并补成实体
        comp = np.zeros((16, 16), np.uint8)
        comp[3:13, 3:13] = 1
        comp[5:11, 5:11] = 0
        max_h = np.full_like(comp, 6.0, dtype=np.float64)
        cnt = comp.astype(np.int32)
        ground = np.full_like(max_h, -6.0)
        cell = 0.35
        out, filled = lod._fill_unsupported_mask_holes(
            comp > 0, max_h, cnt, ground, cell)
        self.assertGreater(filled, 0.0)
        self.assertTrue(bool(out[7, 7]))
        # 真院落：孔内全是地面点，闭运算后仍应保留为孔
        comp2 = np.zeros((16, 16), np.uint8)
        comp2[3:13, 3:13] = 1
        comp2[5:11, 5:11] = 0
        max_h2 = np.full_like(comp2, 6.0, dtype=np.float64)
        cnt2 = comp2.astype(np.int32)
        ground2 = np.full_like(max_h2, -6.0)
        low = np.zeros_like(comp2, bool); low[5:11, 5:11] = True
        cnt2[low] = 400  # 地面点密（约 3265 点/m²）
        max_h2[low] = -5.4  # 地面附近点
        out2, filled2 = lod._fill_unsupported_mask_holes(
            comp2 > 0, max_h2, cnt2, ground2, cell)
        self.assertEqual(filled2, 0.0)
        self.assertFalse(bool(out2[7, 7]))
        # 大面积、地面点稀疏的孔：照片是完整屋顶，应补成连续屋面
        comp3 = np.zeros((22, 22), np.uint8)
        comp3[3:19, 3:19] = 1
        comp3[7:15, 7:15] = 0  # 8x8 cells, cell=1.0 -> 64m²
        max_h3 = np.full_like(comp3, 6.0, dtype=np.float64)
        cnt3 = comp3.astype(np.int32)
        ground3 = np.full_like(max_h3, -6.0)
        out3, filled3 = lod._fill_unsupported_mask_holes(
            comp3 > 0, max_h3, cnt3, ground3, 1.0)
        self.assertGreater(filled3, 0.0)
        self.assertTrue(bool(out3[11, 11]))
        self.assertTrue(bool(out3[4, 4]))
        # 大面积、地面点密集的孔：真实院落，应保留
        comp4 = comp3.copy()
        cnt4 = comp4.astype(np.int32)
        cnt4[7:15, 7:15] = 400
        max_h4 = np.full_like(comp4, 6.0, dtype=np.float64)
        max_h4[7:15, 7:15] = -5.4
        out4, filled4 = lod._fill_unsupported_mask_holes(
            comp4 > 0, max_h4, cnt4, np.full_like(max_h4, -6.0), 1.0)
        self.assertEqual(filled4, 0.0)
        self.assertFalse(bool(out4[11, 11]))

    def test_hole_walls_and_roof_winding(self):
        b = lod.Building(
            footprint_xz=self.OUTER, holes_xz=[self.HOLE],
            ground_y=0.0, eaves_y=4.0,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -4.0)],
            roof_y_max=5.0)
        V, F, N, types = lod.build_mesh_from_buildings([b])
        self.assertGreater(len(F), 8)
        tri = V[F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.maximum(ln, 1e-12)
        c = tri.mean(axis=1)
        roof = types == "roof"
        wall = types == "wall"
        self.assertGreater(int(roof.sum()), 0)
        self.assertTrue(bool(np.all(fn[roof, 1] > 0.9)))       # 屋面 +Y
        self.assertTrue(bool(np.all(np.abs(fn[wall, 1]) < 1e-6)))  # 墙竖直
        # 内孔南墙 (z=3) 法线应朝孔内 +Z；外环南墙 (z=0) 朝外 -Z
        south_outer = wall & (np.abs(c[:, 2]) < 1e-6)
        south_hole = wall & (np.abs(c[:, 2] - 3.0) < 1e-6) & (c[:, 0] > 3) & (c[:, 0] < 7)
        self.assertGreater(int(south_outer.sum()), 0)
        self.assertGreater(int(south_hole.sum()), 0)
        self.assertTrue(bool(np.all(fn[south_outer, 2] < 0)))
        self.assertTrue(bool(np.all(fn[south_hole, 2] > 0)))
        # 孔内 (5,5) 不得被任何屋面三角形覆盖
        tri_xz = tri[:, :, [0, 2]]
        for t in tri_xz[roof]:
            self.assertFalse(lod._point_in_tri(np.array([5.0, 5.0]),
                                               t[0], t[1], t[2]))

    def test_gentle_slope_kept(self):
        n = np.array([0.0, 1.0, 0.02]); n = n / np.linalg.norm(n)
        d = -4.0
        b = lod.Building(
            footprint_xz=self.OUTER, ground_y=0.0, eaves_y=3.9,
            roof_planes=[(n, d)], roof_y_max=6.0)
        V, F, N, types = lod.build_mesh_from_buildings([b])
        tri = V[F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        self.assertTrue(bool(np.all(fn[types == "roof", 1] > 0.9)))
        y = tri[types == "roof"][:, :, 1]
        self.assertGreater(float(np.ptp(y)), 0.1)  # 缓坡不能被压平

    def test_ground_quad_faces_up(self):
        pts = np.array([[0.0, -1.0, 0.0], [10.0, -1.0, 10.0],
                        [2.0, -1.0, 3.0], [4.0, -1.0, 5.0],
                        [1.0, -1.0, 2.0], [3.0, -1.0, 4.0],
                        [5.0, -1.0, 6.0], [6.0, -1.0, 7.0],
                        [7.0, -1.0, 8.0], [8.0, -1.0, 9.0]])
        gv, gf, gy = lod.build_ground_quad(pts, [])
        self.assertIsNotNone(gv)
        n = np.cross(gv[gf[0, 1]] - gv[gf[0, 0]],
                     gv[gf[0, 2]] - gv[gf[0, 0]])
        self.assertGreater(n[1], 0.0)

    def test_enu_view_axis_transform(self):
        R = lod._rot_align_up(np.array([0.0, 0.0, 1.0]))
        up_view = R @ np.array([0.0, 0.0, 1.0])
        self.assertTrue(np.allclose(up_view, [0.0, 1.0, 0.0], atol=1e-9))
        enu = np.array([[1.0, 2.0, 3.0], [-2.0, 0.5, 4.0]])
        view = enu @ R.T
        self.assertTrue(np.allclose(view @ R, enu, atol=1e-9))


class SettingsMeshStyleTests(unittest.TestCase):
    def test_default_lod2(self):
        s = Settings(image_dir=Path("."), output_root=Path("."))
        self.assertEqual(s.mesh_style, "lod2")
        self.assertEqual(s.lod_color_mode, "standard")
        self.assertTrue(s.lod_detail)
        self.assertAlmostEqual(s.lod_eaves_overhang_m, 0.28, places=4)
        self.assertAlmostEqual(s.lod_parapet_thickness_m, 0.25, places=4)

    def test_options_roundtrip(self):
        from odmcompat import options as odm_options
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.mesh_style = "organic"
        s.lod_min_building_area_m2 = 22.0
        s.lod_detail = False
        s.lod_color_mode = "photo"
        s.lod_eaves_overhang_m = 0.31
        s.lod_parapet_thickness_m = 0.22
        opt = odm_options.settings_to_options(s)
        self.assertEqual(opt["x_odmplan"]["mesh_style"], "organic")
        self.assertFalse(opt["x_odmplan"]["lod_detail"])
        self.assertEqual(opt["x_odmplan"]["lod_color_mode"], "photo")
        self.assertAlmostEqual(opt["x_odmplan"]["lod_eaves_overhang_m"], 0.31)
        self.assertAlmostEqual(opt["x_odmplan"]["lod_parapet_thickness_m"], 0.22)
        s2 = Settings(image_dir=Path("."), output_root=Path("."))
        odm_options.apply_options(s2, opt)
        self.assertEqual(s2.mesh_style, "organic")
        self.assertAlmostEqual(s2.lod_min_building_area_m2, 22.0)
        self.assertFalse(s2.lod_detail)
        self.assertEqual(s2.lod_color_mode, "photo")
        self.assertAlmostEqual(s2.lod_eaves_overhang_m, 0.31)
        self.assertAlmostEqual(s2.lod_parapet_thickness_m, 0.22)


class LodV15DefaultPathTests(unittest.TestCase):
    """分翼屋面、闭合挑檐、双坡雨棚、铺装/绿地：默认路径单测。"""

    def test_l_wings_keep_notch(self):
        poly = np.array([
            [0, 0], [18, 0], [18, 6], [6, 6], [6, 16], [0, 16],
        ], np.float64)
        wings = lod.decompose_rect_wings(poly)
        self.assertGreaterEqual(len(wings), 2)
        area = sum(lod._poly_area(w) for w in wings)
        self.assertGreater(area, 70)
        from recon.lod_buildings import _point_in_poly
        # L 缺口中心仍不在任一楼翼内
        for w in wings:
            self.assertFalse(bool(_point_in_poly(np.array([[12.0, 12.0]]), w)[0]))

    def test_flat_roof_no_invented_ridge(self):
        rng = np.random.default_rng(3)
        xs = rng.uniform(0, 10, 400)
        zs = rng.uniform(0, 8, 400)
        ys = np.full(400, 6.90) + rng.normal(0, 0.04, 400)
        # 少量离群高点，不应撑出虚高屋脊
        ys[:8] = 8.05
        pts = np.column_stack([xs, ys, zs])
        raw = lod.fit_roof_planes(pts, max_planes=3)
        ring = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], np.float64)
        planes = lod.supported_roof_planes(raw, pts, [ring])
        # 足迹内预测高度不得超过点云上界太多
        hi = []
        for n, d in planes:
            for x, z in ring:
                y = lod._plane_y_at(n, d, float(x), float(z))
                if np.isfinite(y):
                    hi.append(y)
        self.assertTrue(hi)
        self.assertLess(max(hi), 7.45)
        self.assertLess(max(lod._plane_tilt_deg(n) for n, _ in planes), 8.0)

    def test_eaves_and_parapet_closed(self):
        b = lod.Building(
            footprint_xz=np.array([[0, 0], [8, 0], [8, 6], [0, 6]], np.float64),
            ground_y=0.0, eaves_y=4.0,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -4.0)],
            roof_y_max=5.0,
            has_eaves=True, eaves_overhang_m=0.28,
            has_parapet=True, parapet_height_m=0.38, parapet_thickness_m=0.25,
            roof_style="flat")
        V, F, N, types = lod.build_mesh_from_buildings([b])
        kinds = set(types)
        self.assertIn("fascia", kinds)
        self.assertIn("soffit", kinds)
        self.assertIn("parapet", kinds)
        self.assertIn("roof", kinds)
        self.assertIn("wall", kinds)
        # 出挑后屋面外沿大约在足迹外 0.28 m
        roof = types == "roof"
        rxz = V[F[roof]].reshape(-1, 3)[:, [0, 2]]
        self.assertGreater(float(rxz[:, 0].max()), 8.2)
        self.assertLess(float(rxz[:, 0].max()), 8.45)
        # 女儿墙有厚度：压顶 x 向内侧收进
        parapet = types == "parapet"
        px = V[F[parapet]].reshape(-1, 3)[:, 0]
        self.assertGreater(float(px.max()) - float(px.min()), 8.2)
        # 墙顶与檐底板应衔接：墙最高点贴近 soffit
        wall = types == "wall"
        wy = V[F[wall]].reshape(-1, 3)[:, 1].max()
        sy = V[F[types == "soffit"]].reshape(-1, 3)[:, 1].max()
        self.assertLess(abs(float(wy) - float(sy)), 0.05)

    def test_double_pitch_canopy_planes(self):
        rect = np.array([[0, 0], [5, 0], [5, 2.4], [0, 2.4]], np.float64)
        # 入口墙沿 X，屋脊平行于入口
        planes = lod.double_pitch_planes(
            rect, np.array([1.0, 0.0]), eaves_y=2.6, ridge_y=3.2)
        self.assertEqual(len(planes), 2)
        tilts = [lod._plane_tilt_deg(n) for n, _ in planes]
        self.assertTrue(all(t > 8.0 for t in tilts))
        # 中线高、前后檐低
        mid = lod._plane_y_at(planes[0][0], planes[0][1], 2.5, 1.2)
        mid2 = lod._plane_y_at(planes[1][0], planes[1][1], 2.5, 1.2)
        front = lod._plane_y_at(planes[0][0], planes[0][1], 2.5, 0.0)
        self.assertGreater(max(float(mid), float(mid2)), 3.0)
        if np.isfinite(front):
            self.assertLess(float(front), 3.05)

    def test_recess_door_not_longest_wall(self):
        from recon import lod_detail
        # U 形：北墙最长，入口应在南凹廊后墙
        poly = np.array([
            [0, 0], [3, 0], [3, 3], [7, 3], [7, 0], [10, 0],
            [10, 8], [0, 8],
        ], np.float64)
        b = lod.Building(
            footprint_xz=poly, ground_y=0.0, eaves_y=6.6,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -6.6)],
            roof_y_max=7.2, has_eaves=True, has_parapet=True,
            eaves_overhang_m=0.28, parapet_height_m=0.38,
            parapet_thickness_m=0.25)
        opt = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True)
        V, F, T = lod_detail.build_detail_mesh([b], opt)
        self.assertIn("door", set(T))
        # 门扇中心应靠近凹廊后墙 z=3, x=5，而不是北墙 z=8
        door = V[F[T == "door"]].reshape(-1, 3).mean(axis=0)
        self.assertLess(abs(float(door[2]) - 3.0), 1.0)
        self.assertGreater(float(door[0]), 3.0)
        self.assertLess(float(door[0]), 7.0)
        # 主体已做挑檐/女儿墙时，细节层不再叠一层
        self.assertNotIn("parapet", set(T))

    def test_ground_blocks_pavement_and_grass(self):
        # 中央楼块 + 周围绿地色点 + 近楼灰色点
        rng = np.random.default_rng(9)
        b = lod.Building(
            footprint_xz=np.array([[0, 0], [8, 0], [8, 6], [0, 6]], np.float64),
            ground_y=0.0, eaves_y=4.0,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -4.0)],
            roof_y_max=5.0)
        near = rng.uniform([-3, 0, -3], [11, 0.2, 9], size=(400, 3))
        far = rng.uniform([-8, 0, -8], [16, 0.2, 14], size=(800, 3))
        pts = np.vstack([near, far])
        cols = np.zeros((len(pts), 3), np.uint8)
        cols[:400] = (150, 148, 145)
        cols[400:] = (70, 140, 80)
        V, F, T, gy = lod.build_ground_blocks(pts, [b], colors=cols, buffer_m=2.5)
        self.assertIsNotNone(V)
        kinds = set(T)
        self.assertIn("pavement", kinds)
        self.assertIn("grass", kinds)
        self.assertGreater(gy, -0.2)

    def test_detail_options_reads_thickness(self):
        from recon import lod_detail
        s = Settings(image_dir=Path("."), output_root=Path("."))
        opt = lod_detail.DetailOptions.from_settings(s)
        self.assertAlmostEqual(opt.parapet_thickness, 0.25, places=4)
        self.assertAlmostEqual(opt.eaves_overhang, 0.28, places=4)
        self.assertAlmostEqual(opt.parapet_height, 0.65, places=4)




class LodV16GeometryTests(unittest.TestCase):
    """双坡雨棚必须真正出斜面；压顶带；场地大块。"""

    def test_gable_canopy_mesh_has_sloped_normals(self):
        rect = np.array([[0, 0], [5, 0], [5, 2.4], [0, 2.4]], np.float64)
        planes = lod.double_pitch_planes(
            rect, np.array([1.0, 0.0]), eaves_y=2.6, ridge_y=3.4)
        self.assertEqual(len(planes), 2)
        b = lod.Building(
            footprint_xz=rect, ground_y=0.0, eaves_y=2.6,
            roof_planes=planes, roof_y_max=3.7,
            kind="canopy", roof_style="gable")
        V, F, N, types = lod.build_mesh_from_buildings([b])
        kinds = set(types)
        self.assertIn("canopy", kinds)
        self.assertIn("wall", kinds)
        canopy = np.asarray(types) == "canopy"
        self.assertGreaterEqual(int(canopy.sum()), 4)
        nys = []
        for tri in F[canopy]:
            p0, p1, p2 = V[tri]
            n = np.cross(p1 - p0, p2 - p0)
            ln = float(np.linalg.norm(n))
            if ln < 1e-10:
                continue
            nys.append(abs(float(n[1] / ln)))
        self.assertTrue(nys)
        sloped = [ny for ny in nys if 0.2 < ny < 0.95]
        self.assertGreaterEqual(len(sloped), 2, msg=f"canopy |ny|={nys}")
        self.assertFalse(all(ny > 0.98 for ny in nys), msg=f"all upright |ny|={nys}")
        # 主楼平屋面不得被改成坡顶：对照一块 flat 楼
        main = lod.Building(
            footprint_xz=np.array([[0, 8], [10, 8], [10, 16], [0, 16]], np.float64),
            ground_y=0.0, eaves_y=6.9,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -6.9)],
            roof_y_max=7.5, roof_style="flat",
            has_eaves=True, eaves_overhang_m=0.28,
            has_parapet=True, parapet_height_m=0.38, parapet_thickness_m=0.25)
        V2, F2, N2, T2 = lod.build_mesh_from_buildings([main, b])
        roof = np.asarray(T2) == "roof"
        self.assertTrue(np.any(roof))
        roof_nys = []
        for tri in F2[roof]:
            p0, p1, p2 = V2[tri]
            n = np.cross(p1 - p0, p2 - p0)
            ln = float(np.linalg.norm(n))
            if ln < 1e-10:
                continue
            roof_nys.append(abs(float(n[1] / ln)))
        self.assertTrue(roof_nys)
        self.assertTrue(all(ny > 0.98 for ny in roof_nys), msg=f"main roof pitched? {roof_nys}")

    def test_parapet_from_coping_band(self):
        rng = np.random.default_rng(4)
        poly = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], np.float64)
        # 内部屋面板 ~6.90
        xs = rng.uniform(0.8, 9.2, 500)
        zs = rng.uniform(0.8, 7.2, 500)
        ys = np.full(500, 6.90) + rng.normal(0, 0.03, 500)
        # 边缘上大量略高于屋面的点（会把旧 p80 拉低）加上压顶带 7.28
        rim = []
        for _ in range(160):
            edge = int(rng.integers(0, 4))
            t = float(rng.uniform(0.0, 1.0))
            if edge == 0:
                x, z = t * 10.0, rng.uniform(0.0, 0.35)
            elif edge == 1:
                x, z = 10.0 - rng.uniform(0.0, 0.35), t * 8.0
            elif edge == 2:
                x, z = t * 10.0, 8.0 - rng.uniform(0.0, 0.35)
            else:
                x, z = rng.uniform(0.0, 0.35), t * 8.0
            # 多数近 deck，少数压顶
            if rng.random() < 0.35:
                y = 7.28 + float(rng.normal(0, 0.025))
            else:
                y = 6.90 + float(rng.uniform(0.08, 0.18))
            rim.append([x, y, z])
        # 少量更高离群点（不得把压顶估计拉到 ~0.74）
        for _ in range(18):
            edge = int(rng.integers(0, 4))
            t0 = float(rng.uniform(0.0, 1.0))
            if edge == 0:
                x, z = t0 * 10.0, rng.uniform(0.0, 0.30)
            elif edge == 1:
                x, z = 10.0 - rng.uniform(0.0, 0.30), t0 * 8.0
            elif edge == 2:
                x, z = t0 * 10.0, 8.0 - rng.uniform(0.0, 0.30)
            else:
                x, z = rng.uniform(0.0, 0.30), t0 * 8.0
            rim.append([x, 7.64 + float(rng.normal(0, 0.03)), z])
        pts = np.vstack([np.column_stack([xs, ys, zs]), np.asarray(rim, np.float64)])
        h, src, *_ = lod._estimate_parapet_height(pts, poly, [], 6.90, 0.65)
        self.assertEqual(src, "cloud")
        self.assertGreater(float(h), 0.28)
        self.assertLess(float(h), 0.55)
        self.assertAlmostEqual(float(h), 0.38, delta=0.12)

    def test_ground_blocks_are_few_large_faces(self):
        rng = np.random.default_rng(9)
        b = lod.Building(
            footprint_xz=np.array([[0, 0], [8, 0], [8, 6], [0, 6]], np.float64),
            ground_y=0.0, eaves_y=4.0,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -4.0)],
            roof_y_max=5.0)
        near = rng.uniform([-3, 0, -3], [11, 0.2, 9], size=(400, 3))
        far = rng.uniform([-8, 0, -8], [16, 0.2, 14], size=(800, 3))
        pts = np.vstack([near, far])
        cols = np.zeros((len(pts), 3), np.uint8)
        cols[:400] = (150, 148, 145)
        cols[400:] = (70, 140, 80)
        V, F, T, gy = lod.build_ground_blocks(pts, [b], colors=cols, buffer_m=2.5)
        self.assertIsNotNone(V)
        kinds = set(T)
        self.assertIn("pavement", kinds)
        self.assertIn("grass", kinds)
        self.assertLessEqual(int(len(F)), 48)
        self.assertLessEqual(int((np.asarray(T) == "pavement").sum()), 28)
        self.assertLessEqual(int((np.asarray(T) == "grass").sum()), 28)


    def test_split_low_mass_keeps_lower_annex(self):
        """主楼平屋面旁的低附楼应被拆出，而不是整栋抬到主檐高。"""
        rng = np.random.default_rng(11)
        # 主楼 0..12 x 0..8, 高 6.6；东侧附楼 12..18 x 1..7, 高 3.0
        def box(x0, x1, z0, z1, y0, y1, n):
            xs = rng.uniform(x0, x1, n)
            zs = rng.uniform(z0, z1, n)
            ys = rng.uniform(y0, y1, n)
            # 加一层屋面点
            xr = rng.uniform(x0 + 0.1, x1 - 0.1, n // 2)
            zr = rng.uniform(z0 + 0.1, z1 - 0.1, n // 2)
            yr = np.full(n // 2, y1) + rng.normal(0, 0.04, n // 2)
            return np.column_stack([
                np.concatenate([xs, xr]),
                np.concatenate([ys, yr]),
                np.concatenate([zs, zr]),
            ])
        pts = np.vstack([
            box(0, 12, 0, 8, 0.0, 6.6, 800),
            box(12, 18, 1, 7, 0.0, 3.0, 400),
        ])
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 8.0
        s.lod_min_height_m = 1.0
        s.lod_detail = False
        logs = []
        bs = lod.extract_buildings(pts, s, log=logs.append)
        mains = [b for b in bs if str(getattr(b, "kind", "building")) != "canopy"]
        self.assertGreaterEqual(len(mains), 2, msg=str(logs))
        heights = sorted(float(b.eaves_y) - float(b.ground_y) for b in mains)
        self.assertGreater(heights[-1], 5.0)
        self.assertLess(heights[0], 4.2)
        # 附楼在东侧
        annex = min(mains, key=lambda b: float(b.eaves_y))
        self.assertGreater(float(np.mean(annex.footprint_xz[:, 0])), 11.0)


    def _overlap_area(self, a, b) -> float:
        try:
            from shapely.geometry import Polygon
            pa = Polygon(a.footprint_xz)
            pb = Polygon(b.footprint_xz)
            if not pa.is_valid:
                pa = pa.buffer(0)
            if not pb.is_valid:
                pb = pb.buffer(0)
            return float(pa.intersection(pb).area)
        except Exception:
            return -1.0

    def test_attached_shallow_gable_shed(self):
        """2F 平顶主楼 + 贴墙浅双坡棚（一端敞开）应得到 kind=shed。"""
        rng = np.random.default_rng(21)

        def box(x0, x1, z0, z1, y0, y1, n, *, open_east=False, gable=False):
            # 体量填充：保证与主楼连成同一连通域，便于低体量拆分
            if open_east:
                xs = rng.uniform(x0, x1 - 1.8, n)
            else:
                xs = rng.uniform(x0, x1, n)
            zs = rng.uniform(z0, z1, n)
            ys = rng.uniform(y0, y1, n)
            # 屋面点
            xr = rng.uniform(x0 + 0.1, x1 - 0.1, n // 2)
            zr = rng.uniform(z0 + 0.1, z1 - 0.1, n // 2)
            if gable:
                mid = 0.5 * (z0 + z1)
                rise = 0.32
                half = max(0.5 * (z1 - z0) - 0.1, 0.5)
                yr = y1 + rise * (1.0 - np.abs(zr - mid) / half) + rng.normal(0, 0.02, n // 2)
            else:
                yr = np.full(n // 2, y1) + rng.normal(0, 0.04, n // 2)
            return np.column_stack([
                np.concatenate([xs, xr]),
                np.concatenate([ys, yr]),
                np.concatenate([zs, zr]),
            ])

        main = box(0, 12, 0, 8, 0.0, 6.6, 800, gable=False)
        # 压顶
        cope = []
        for _ in range(200):
            if rng.random() < 0.5:
                x = rng.choice([0.15, 11.85]) + rng.normal(0, 0.05)
                z = rng.uniform(0.2, 7.8)
            else:
                x = rng.uniform(0.2, 11.8)
                z = rng.choice([0.15, 7.85]) + rng.normal(0, 0.05)
            cope.append([x, 6.96 + rng.normal(0, 0.025), z])
        shed = box(12, 18, 1, 7, 0.0, 2.80, 450, open_east=True, gable=True)
        # 东端廊下：加密屋面点、不加中段墙点，让足迹伸到敞口屋檐
        mid_z, rise, half = 4.0, 0.32, 2.9
        px = rng.uniform(16.2, 17.95, 280)
        pz = rng.uniform(1.15, 6.85, 280)
        py = 2.80 + rise * (1.0 - np.abs(pz - mid_z) / half) + rng.normal(0, 0.02, 280)
        porch_roof = np.column_stack([px, py, pz])
        g = rng.uniform(-2, 28, (400, 3))
        g[:, 1] = rng.uniform(-0.05, 0.12, 400)
        pts = np.vstack([main, np.asarray(cope), shed, porch_roof, g])

        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 8.0
        s.lod_min_height_m = 1.0
        s.lod_detail = False
        logs = []
        bs = lod.extract_buildings(pts, s, log=logs.append)
        sheds = [b for b in bs if str(getattr(b, "kind", "")) == "shed"]
        mains = [b for b in bs if str(getattr(b, "kind", "building")) == "building"]
        self.assertGreaterEqual(len(sheds), 1, msg="no shed: " + " | ".join(logs[-12:]))
        self.assertGreaterEqual(len(mains), 1, msg=str(logs[-8:]))
        shed_b = min(sheds, key=lambda b: float(b.eaves_y))
        main_b = max(mains, key=lambda b: float(b.eaves_y) - float(b.ground_y))
        self.assertIn(str(shed_b.roof_style), ("gable", "shed"))
        self.assertFalse(bool(shed_b.has_parapet))
        self.assertLess(float(shed_b.parapet_height_m or 0.0), 0.12)
        V, F, N, types = lod.build_mesh_from_buildings(bs, s)
        typ = np.asarray(types, dtype=object)
        shed_faces = typ == "shed_roof"
        self.assertGreaterEqual(int(shed_faces.sum()), 2, msg=f"types={set(map(str, typ))}")
        tri = V[F[shed_faces]]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        nys = np.abs(fn[:, 1])
        # 浅铁皮坡可低至 3–6°（|ny|≈0.995+），用屋面高差确认不是水平盒盖
        self.assertGreater(float(np.ptp(tri[:, :, 1])), 0.12,
                           msg=f"shed roof ptp={np.ptp(tri[:,:,1])} |ny|={nys}")
        self.assertTrue(bool(np.any(nys < 0.9995)), msg=f"shed |ny|={nys}")
        main_roof_f = typ == "roof"
        self.assertGreater(int(main_roof_f.sum()), 0)
        mtri = V[F[main_roof_f]]
        mfn = np.cross(mtri[:, 1] - mtri[:, 0], mtri[:, 2] - mtri[:, 0])
        mfn = mfn / np.maximum(np.linalg.norm(mfn, axis=1, keepdims=True), 1e-12)
        self.assertGreater(float(np.median(np.abs(mfn[:, 1]))), 0.98)
        # 敞口：东端不应被整面封成墙
        sx_max = float(np.max(shed_b.footprint_xz[:, 0]))
        wall = typ == "wall"
        wtri = V[F[wall]]
        wc = wtri.mean(axis=1)
        east = wc[:, 0] >= sx_max - 0.40
        if int(east.sum()):
            area = 0.5 * np.linalg.norm(np.cross(
                wtri[east, 1] - wtri[east, 0],
                wtri[east, 2] - wtri[east, 0],
            ), axis=1).sum()
            # 整面封墙约 16 m²；敞口只有柱时，四侧面合计也可到 5–6 m²
            self.assertLess(float(area), 8.0, msg=f"east wall area={area}")
        ov = self._overlap_area(main_b, shed_b)
        if ov >= 0:
            self.assertLess(ov, 2.0, msg=f"overlap={ov}")
        from recon import lod_detail
        opt = lod_detail.DetailOptions(skip_eaves=True, skip_parapet=True)
        dV, dF, dT = lod_detail.build_detail_mesh([shed_b], opt)
        dt = set(str(x) for x in np.asarray(dT, dtype=object)) if len(dT) else set()
        self.assertNotIn("glass", dt)
        self.assertNotIn("plinth", dt)
        self.assertNotIn("parapet", dt)
        self.assertNotIn("ledge", dt)

    def test_masonry_annex_not_classified_as_shed(self):
        """真 1F 砖混附楼（平顶、压顶、四壁密实）不得被标成 shed。"""
        rng = np.random.default_rng(22)

        def box(x0, x1, z0, z1, y0, y1, n):
            xs = rng.uniform(x0, x1, n)
            zs = rng.uniform(z0, z1, n)
            ys = rng.uniform(y0, y1, n)
            xr = rng.uniform(x0 + 0.1, x1 - 0.1, n // 2)
            zr = rng.uniform(z0 + 0.1, z1 - 0.1, n // 2)
            yr = np.full(n // 2, y1) + rng.normal(0, 0.04, n // 2)
            return np.column_stack([
                np.concatenate([xs, xr]),
                np.concatenate([ys, yr]),
                np.concatenate([zs, zr]),
            ])

        main = box(0, 12, 0, 8, 0.0, 6.6, 800)
        annex = box(12, 18, 1, 7, 0.0, 3.0, 400)
        cope = []
        for _ in range(180):
            if rng.random() < 0.5:
                x = rng.choice([12.15, 17.85]) + rng.normal(0, 0.04)
                z = rng.uniform(1.15, 6.85)
            else:
                x = rng.uniform(12.15, 17.85)
                z = rng.choice([1.15, 6.85]) + rng.normal(0, 0.04)
            cope.append([x, 3.36 + rng.normal(0, 0.025), z])
        pts = np.vstack([main, annex, np.asarray(cope)])
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 8.0
        s.lod_min_height_m = 1.0
        s.lod_detail = False
        logs = []
        bs = lod.extract_buildings(pts, s, log=logs.append)
        mains = [b for b in bs if str(getattr(b, "kind", "building")) != "canopy"]
        self.assertGreaterEqual(len(mains), 2, msg=str(logs))
        annex_b = min(mains, key=lambda b: float(b.eaves_y))
        self.assertEqual(str(annex_b.kind), "building",
                         msg="annex became " + str(annex_b.kind) + ": " + " | ".join(logs[-10:]))
        self.assertGreater(float(np.mean(annex_b.footprint_xz[:, 0])), 11.0)
        self.assertLess(float(annex_b.eaves_y) - float(annex_b.ground_y), 4.2)

    def test_rect_walls_fill_unsupported_l_notch(self):
        """外墙点在矩形上、足迹却是 L：无立面支撑的凹口应被收掉。"""
        lpoly = np.array([
            [0, 0], [12, 0], [12, 5], [5, 5], [5, 8], [0, 8],
        ], np.float64)
        rng = np.random.default_rng(11)
        walls = []
        # 只在外接矩形四边上铺立面点，L 内墙没有点
        for x0, z0, x1, z1 in ((0, 0, 12, 0), (12, 0, 12, 8),
                               (12, 8, 0, 8), (0, 8, 0, 0)):
            for _ in range(180):
                t0 = float(rng.uniform(0, 1))
                x = x0 + t0 * (x1 - x0) + float(rng.normal(0, 0.03))
                z = z0 + t0 * (z1 - z0) + float(rng.normal(0, 0.03))
                y = float(rng.uniform(0.6, 6.2))
                walls.append([x, y, z])
        pts = np.asarray(walls, np.float64)
        out = lod.clean_ortho_footprint(
            lpoly, min_step=1.6, min_width=1.15, wall_pts=pts,
            ground_y=0.0, eaves_y=6.8)
        area = lod._poly_area(out)
        aabb = ((out[:, 0].max() - out[:, 0].min())
                * (out[:, 1].max() - out[:, 1].min()))
        self.assertLessEqual(len(out), 6)
        self.assertGreater(area / aabb, 0.90)
        # 原 L 缺口中心现在应落在足迹内
        from recon.lod_buildings import _point_in_poly
        self.assertTrue(bool(_point_in_poly(np.array([[8.5, 6.5]]), out)[0]))

    def test_wall_supported_l_kept_by_clean(self):
        """真 L：内墙和外墙都有立面点，不得被收成 AABB。"""
        lpoly = np.array([
            [0, 0], [12, 0], [12, 5], [5, 5], [5, 8], [0, 8],
        ], np.float64)
        rng = np.random.default_rng(12)
        walls = []
        edges = ((0, 0, 12, 0), (12, 0, 12, 5), (12, 5, 5, 5),
                 (5, 5, 5, 8), (5, 8, 0, 8), (0, 8, 0, 0))
        for x0, z0, x1, z1 in edges:
            for _ in range(140):
                t0 = float(rng.uniform(0, 1))
                x = x0 + t0 * (x1 - x0) + float(rng.normal(0, 0.03))
                z = z0 + t0 * (z1 - z0) + float(rng.normal(0, 0.03))
                y = float(rng.uniform(0.6, 6.2))
                walls.append([x, y, z])
        pts = np.asarray(walls, np.float64)
        out = lod.clean_ortho_footprint(
            lpoly, min_step=1.6, min_width=1.15, wall_pts=pts,
            ground_y=0.0, eaves_y=6.8)
        area = lod._poly_area(out)
        aabb = ((out[:, 0].max() - out[:, 0].min())
                * (out[:, 1].max() - out[:, 1].min()))
        self.assertGreaterEqual(len(out), 6)
        self.assertLess(area / aabb, 0.90)
        from recon.lod_buildings import _point_in_poly
        self.assertFalse(bool(_point_in_poly(np.array([[8.5, 6.5]]), out)[0]))

    def test_rectangular_main_sparse_roof_shed_and_door_head(self):
        """两层矩形主楼 + 短边浅坡棚；中部屋面稀疏，不得挖出深凹口或大门棚。"""
        rng = np.random.default_rng(21)

        def box(x0, x1, z0, z1, y0, y1, n, *, open_east=False, gable=False):
            if open_east:
                xs = rng.uniform(x0, x1 - 1.8, n)
            else:
                xs = rng.uniform(x0, x1, n)
            zs = rng.uniform(z0, z1, n)
            ys = rng.uniform(y0, y1, n)
            xr = rng.uniform(x0 + 0.1, x1 - 0.1, n // 2)
            zr = rng.uniform(z0 + 0.1, z1 - 0.1, n // 2)
            if gable:
                mid = 0.5 * (z0 + z1)
                rise = 0.32
                half = max(0.5 * (z1 - z0) - 0.1, 0.5)
                yr = y1 + rise * (1.0 - np.abs(zr - mid) / half) + rng.normal(0, 0.02, n // 2)
            else:
                yr = np.full(n // 2, y1) + rng.normal(0, 0.04, n // 2)
            return np.column_stack([
                np.concatenate([xs, xr]),
                np.concatenate([ys, yr]),
                np.concatenate([zs, zr]),
            ])

        main = box(0, 16, 0, 8, 0.0, 6.90, 1800, gable=False)
        # 只抽稀中部屋面点（保留中段体量，避免掩膜被开运算掐断）
        mid_roof = (main[:, 1] > 6.7) & (main[:, 0] > 5.0) & (main[:, 0] < 11.0) & (main[:, 2] > 2.2) & (main[:, 2] < 5.8)
        keep = ~mid_roof | (rng.random(len(main)) > 0.40)
        main = main[keep]
        # 西短墙门洞：清掉墙带内侧 0.7 m 内的中段点，使门洞在占用率上可见
        door = ((main[:, 0] < 0.75) & (main[:, 2] > 3.15) & (main[:, 2] < 4.85)
                & (main[:, 1] > 0.30) & (main[:, 1] < 2.40))
        main = main[~door]
        # 门洞上方伸出的小门头
        ped = []
        for _ in range(80):
            ped.append([
                -float(rng.uniform(0.08, 0.55)),
                float(rng.uniform(2.25, 2.85)),
                float(rng.uniform(3.15, 4.85)),
            ])
        cope = []
        for _ in range(280):
            if rng.random() < 0.5:
                x = rng.choice([0.15, 15.85]) + rng.normal(0, 0.04)
                z = rng.uniform(0.2, 7.8)
            else:
                x = rng.uniform(0.2, 15.8)
                z = rng.choice([0.15, 7.85]) + rng.normal(0, 0.04)
            # 多数落在压顶带 7.28，少数近屋面
            y = 7.28 + rng.normal(0, 0.025) if rng.random() < 0.70 else 6.90 + rng.uniform(0.08, 0.16)
            cope.append([x, y, z])
        shed = box(16, 21, 1, 7, 0.0, 2.80, 450, open_east=True, gable=True)
        mid_z, rise, half = 4.0, 0.32, 2.9
        px = rng.uniform(19.2, 20.95, 280)
        pz = rng.uniform(1.15, 6.85, 280)
        py = 2.80 + rise * (1.0 - np.abs(pz - mid_z) / half) + rng.normal(0, 0.02, 280)
        porch_roof = np.column_stack([px, py, pz])
        g = rng.uniform(-3, 26, (400, 3))
        g[:, 1] = rng.uniform(-0.05, 0.12, 400)
        pts = np.vstack([main, np.asarray(ped), np.asarray(cope), shed, porch_roof, g])

        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 10.0
        s.lod_min_height_m = 1.0
        s.lod_detail = False
        logs = []
        buildings = lod.extract_buildings(pts, s, log=logs.append)
        self.assertGreaterEqual(len(buildings), 2, msg=" | ".join(logs[-12:]))
        mains = [b for b in buildings if str(getattr(b, "kind", "building")) == "building"]
        sheds = [b for b in buildings if str(getattr(b, "kind", "")) == "shed"]
        canopies = [b for b in buildings if str(getattr(b, "kind", "")) == "canopy"]
        self.assertTrue(mains, msg=" | ".join(logs[-12:]))
        self.assertTrue(sheds, msg="no shed: " + " | ".join(logs[-12:]))
        main_b = max(mains, key=lambda b: lod._poly_area(b.footprint_xz))
        poly = np.asarray(main_b.footprint_xz, np.float64)
        area = lod._poly_area(poly)
        aabb = ((poly[:, 0].max() - poly[:, 0].min())
                * (poly[:, 1].max() - poly[:, 1].min()))
        self.assertLessEqual(len(poly), 8)
        self.assertGreater(area / max(aabb, 1e-6), 0.85)
        self.assertEqual(str(main_b.roof_style), "flat")
        self.assertTrue(bool(main_b.has_parapet))
        self.assertGreater(float(main_b.parapet_height_m), 0.25)
        self.assertLess(float(main_b.parapet_height_m), 0.58)
        # 不得在凹口里放大型双坡雨棚
        for c in canopies:
            self.assertLess(lod._poly_area(c.footprint_xz), 4.0)
            self.assertEqual(str(getattr(c, "canopy_basis", "")), "door_head")
        self.assertTrue(canopies, msg="expected a small door-head on the gable wall")
        dh = canopies[0]
        cx = float(np.mean(dh.footprint_xz[:, 0]))
        self.assertLess(cx, 2.0, msg="door-head should sit on the west short wall")
        shed_b = max(sheds, key=lambda b: lod._poly_area(b.footprint_xz))
        self.assertEqual(str(shed_b.kind), "shed")
        self.assertFalse(bool(shed_b.has_parapet))
        sx = float(np.mean(shed_b.footprint_xz[:, 0]))
        self.assertGreater(sx, 14.5)

    def test_wall_supported_l_extract_not_forced_aabb(self):
        """extract：真 L（各边都有墙点）不得被强行收成矩形。"""
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 10.0
        s.lod_min_height_m = 1.0
        pts = _l_shape_cloud(seed=3)
        # 补密内墙，避免稀疏时被误判
        rng = np.random.default_rng(33)
        extra = []
        for x0, z0, x1, z1 in ((10, 0, 10, 4), (10, 4, 4, 4), (4, 4, 4, 12)):
            for _ in range(160):
                t0 = float(rng.uniform(0, 1))
                extra.append([
                    x0 + t0 * (x1 - x0) + float(rng.normal(0, 0.03)),
                    float(rng.uniform(0.5, 5.6)),
                    z0 + t0 * (z1 - z0) + float(rng.normal(0, 0.03)),
                ])
        pts = np.vstack([pts, np.asarray(extra, np.float64)])
        buildings = lod.extract_buildings(pts, s)
        self.assertGreaterEqual(len(buildings), 1)
        b = max(buildings, key=lambda x: lod._poly_area(x.footprint_xz)
                if str(getattr(x, "kind", "building")) == "building" else -1)
        poly = b.footprint_xz
        area = lod._poly_area(poly)
        aabb = ((poly[:, 0].max() - poly[:, 0].min())
                * (poly[:, 1].max() - poly[:, 1].min()))
        self.assertLess(area, aabb * 0.95 + 1e-6)
        self.assertGreaterEqual(len(poly), 5)


    def test_rotated_rect_main_unsupported_jog_and_shed(self):
        """旋转约 25° 的两层矩形主楼 + 短边棚 + 无立面支撑的长边凸出，应收成 4 顶点矩形。"""
        rng = np.random.default_rng(25)
        theta = np.deg2rad(25.0)
        c, s = np.cos(theta), np.sin(theta)
        # 局部框：主楼 x 0-16、z 0-8；棚屋在 x 16-21、z 1-7
        origin = np.array([8.0, 4.0], np.float64)

        def to_world(x, z):
            xl, zl = x - origin[0], z - origin[1]
            return origin[0] + xl * c - zl * s, origin[1] + xl * s + zl * c

        def sample_box(x0, x1, z0, z1, y0, y1, n, *, open_x1=False, gable=False, roof=False):
            if open_x1:
                xs = rng.uniform(x0, x1 - 1.8, n)
            else:
                xs = rng.uniform(x0, x1, n)
            zs = rng.uniform(z0, z1, n)
            if roof:
                ys = np.full(n, y1) + rng.normal(0, 0.03, n)
            else:
                ys = rng.uniform(y0, y1, n)
            if gable:
                mid = 0.5 * (z0 + z1)
                rise = 0.32
                half = max(0.5 * (z1 - z0) - 0.1, 0.5)
                ys = y1 + rise * (1.0 - np.abs(zs - mid) / half) + rng.normal(0, 0.02, n)
            wx, wz = to_world(xs, zs)
            return np.column_stack([wx, ys, wz])

        # 主体体量（含屋面）
        main = np.vstack([
            sample_box(0, 16, 0, 8, 0.0, 6.90, 1600),
            sample_box(0.15, 15.85, 0.15, 7.85, 6.90, 6.90, 700, roof=True),
        ])
        # 西短墙门洞
        door = []
        # 在世界坐标中清掉靠近西短边中段的点
        # 西边局部 (0, z)，z 3.15-4.85
        wx0, wz0 = to_world(np.full(1, 0.0), np.array([4.0]))
        # 用局部坐标过滤
        xl = (main[:, 0] - origin[0]) * c + (main[:, 2] - origin[1]) * s + origin[0]
        zl = -(main[:, 0] - origin[0]) * s + (main[:, 2] - origin[1]) * c + origin[1]
        # wait: inverse of to_world:
        # wx = ox + (x-ox)*c - (z-oz)*s
        # wz = oz + (x-ox)*s + (z-oz)*c
        # (x-ox) = (wx-ox)*c + (wz-oz)*s
        # (z-oz) = -(wx-ox)*s + (wz-oz)*c
        lx = (main[:, 0] - origin[0]) * c + (main[:, 2] - origin[1]) * s + origin[0]
        lz = -(main[:, 0] - origin[0]) * s + (main[:, 2] - origin[1]) * c + origin[1]
        # Actually origin[0] added at the end makes lx = (x-ox)*c + ... + ox, which equals x if rotation inverse is correct.
        door_m = ((lx < 0.75) & (lz > 3.15) & (lz < 4.85)
                  & (main[:, 1] > 0.30) & (main[:, 1] < 2.40))
        main = main[~door_m]
        # 伸出西短墙的山花点
        ped = []
        for _ in range(90):
            x = -float(rng.uniform(0.08, 0.55))
            z = float(rng.uniform(3.15, 4.85))
            y = float(rng.uniform(2.25, 2.85))
            wx, wz = to_world(x, z)
            ped.append([wx, y, wz])
        # 压顶带
        cope = []
        for _ in range(300):
            if rng.random() < 0.5:
                x = float(rng.choice([0.15, 15.85])) + float(rng.normal(0, 0.04))
                z = float(rng.uniform(0.2, 7.8))
            else:
                x = float(rng.uniform(0.2, 15.8))
                z = float(rng.choice([0.15, 7.85])) + float(rng.normal(0, 0.04))
            y = 7.28 + float(rng.normal(0, 0.025)) if rng.random() < 0.70 else 6.90 + float(rng.uniform(0.08, 0.16))
            wx, wz = to_world(x, z)
            cope.append([wx, y, wz])
        # 长边中段无立面支撑的外侧凸出：只有屋面点
        jog = sample_box(3.5, 13.5, 8.0, 10.4, 6.85, 6.95, 220, roof=True)
        # 短边浅坡棚（东）
        shed = np.vstack([
            sample_box(16, 21, 1, 7, 0.0, 2.80, 400, open_x1=True),
            sample_box(16.1, 20.9, 1.15, 6.85, 2.80, 2.80, 200, gable=True),
        ])
        # 地面
        g = rng.uniform(-6, 28, (400, 3))
        g[:, 1] = rng.uniform(-0.05, 0.12, 400)
        # 把地面也旋到附近
        pts = np.vstack([main, np.asarray(ped), np.asarray(cope), jog, shed, g])

        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.lod_min_building_area_m2 = 10.0
        s.lod_min_height_m = 1.0
        s.lod_detail = False
        logs = []
        buildings = lod.extract_buildings(pts, s, log=logs.append)
        self.assertGreaterEqual(len(buildings), 2, msg=" | ".join(logs[-12:]))
        mains = [b for b in buildings if str(getattr(b, "kind", "building")) == "building"]
        sheds = [b for b in buildings if str(getattr(b, "kind", "")) == "shed"]
        canopies = [b for b in buildings if str(getattr(b, "kind", "")) == "canopy"]
        self.assertTrue(mains, msg=" | ".join(logs[-12:]))
        self.assertTrue(sheds, msg="no shed: " + " | ".join(logs[-12:]))
        main_b = max(mains, key=lambda b: lod._poly_area(b.footprint_xz))
        poly = np.asarray(main_b.footprint_xz, np.float64)
        self.assertLessEqual(len(poly), 4, msg="rotated main should regularize to a 4-vertex rectangle")
        # 主方向框填充应接近矩形
        th = lod._dominant_edge_angle(poly)
        loc = lod._world_to_local(poly, th, poly.mean(axis=0))
        aabb = (float(np.ptp(loc[:, 0])) * float(np.ptp(loc[:, 1])))
        area = lod._poly_area(poly)
        self.assertGreater(area / max(aabb, 1e-6), 0.92)
        # 短边宽度应接近 8 m，不要被 2.4 m 凸出撑开
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertLess(short, 9.2)
        self.assertGreater(short, 6.8)
        self.assertGreater(longv, 14.0)
        self.assertLess(longv, 18.5)
        self.assertEqual(str(main_b.roof_style), "flat")
        # 主屋面不得盖住棚屋屋顶
        shed_b = max(sheds, key=lambda b: lod._poly_area(b.footprint_xz))
        try:
            from shapely.geometry import Polygon
            inter = Polygon(poly).intersection(Polygon(shed_b.footprint_xz)).area
        except Exception:
            inter = 99.0
        self.assertLess(float(inter), 1.5, msg=f"main∩shed plan overlap {inter:.2f} m2")
        self.assertEqual(str(shed_b.kind), "shed")
        self.assertFalse(bool(shed_b.has_parapet))
        # 门头：一部分在短墙外侧，并与山墙同向
        self.assertTrue(canopies, msg="expected a small door-head on the gable: " + " | ".join(logs[-12:]))
        dh = canopies[0]
        self.assertEqual(str(getattr(dh, "canopy_basis", "")), "door_head")
        self.assertLess(lod._poly_area(dh.footprint_xz), 4.0)
        try:
            from shapely.geometry import Polygon
            pc, pr = Polygon(dh.footprint_xz), Polygon(poly)
            outside = float(pc.difference(pr).area)
        except Exception:
            outside = 0.0
        self.assertGreater(outside, 0.20, msg="door-head should project outside the short gable")
        # 门头长边应与某条山墙平行（夹角 < 12° 或互补）
        def _edge_angles(ring):
            ring = np.asarray(ring, np.float64)
            out = []
            for i in range(len(ring)):
                d = ring[(i + 1) % len(ring)] - ring[i]
                ln = float(np.linalg.norm(d))
                if ln < 0.4:
                    continue
                out.append((ln, float(np.arctan2(d[1], d[0]))))
            return out
        main_edges = _edge_angles(poly)
        short_angs = [a for ln, a in main_edges if ln <= 0.72 * max(e[0] for e in main_edges)]
        dh_edges = _edge_angles(dh.footprint_xz)
        dh_long = max(dh_edges, key=lambda t: t[0])[1] if dh_edges else 0.0

        def _ang_diff(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)
        self.assertTrue(
            any(_ang_diff(dh_long, a) < np.deg2rad(12.0) for a in short_angs),
            msg="door-head should align with a short gable")





    def test_facade_frame_world_axis_jog_hexagon_regularizes(self):
        """约 26° 长立面 + 对边 2.1×10.4 m 世界轴凸出的 6 顶点足迹，应收成主立面矩形。

        对边凸出只有屋面点；立面点沿真正矩形四边（可空心）。不得留下六边形，
        也不得扩成吞掉凸出的外接矩形。门头在短山墙外且与立面同向。
        """
        rng = np.random.default_rng(26)
        theta = np.deg2rad(26.16)
        # 与实测残差同拓扑：一条 22.85 m / 26.16° 长边，其余边 0/90°，
        # 对边世界轴凸出 2.10 × 10.36；在 26° 框内填充约 0.61。
        B = np.array([0.0, 3.605], np.float64)
        C = B + 22.85 * np.array([np.cos(theta), np.sin(theta)], np.float64)
        D = np.array([C[0], 2.10], np.float64)
        E = np.array([D[0] - 10.36, 2.10], np.float64)
        F = np.array([E[0], 0.0], np.float64)
        A = np.array([0.0, 0.0], np.float64)
        hexagon = np.vstack([A, B, C, D, E, F])
        area_h = lod._poly_area(hexagon)
        loc_h = lod._world_to_local(hexagon, theta, hexagon.mean(0))
        aabb_h = float(np.ptp(loc_h[:, 0]) * np.ptp(loc_h[:, 1]))
        fill_h = area_h / max(aabb_h, 1e-9)
        self.assertEqual(len(hexagon), 6)
        self.assertGreater(fill_h, 0.58)
        self.assertLess(fill_h, 0.70)

        # 真正主体：沿 26° 长立面 BC、宽 7.80 m 的矩形（空心立面点）
        W = 7.80
        facade = C - B
        facade = facade / np.linalg.norm(facade)
        n = np.array([-facade[1], facade[0]], np.float64)
        if np.dot(n, hexagon.mean(0) - 0.5 * (B + C)) < 0:
            n = -n
        P0, P1, P2, P3 = B, C, C + W * n, B + W * n

        def along(p, q, t, jitter=0.06):
            m = p + t * (q - p)
            return m + rng.normal(0.0, jitter, 2)

        wall = []
        for a, b, n_pts in ((P0, P1, 280), (P1, P2, 160), (P2, P3, 280), (P3, P0, 160)):
            for _ in range(n_pts):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = along(a, b, t0)
                wall.append([xz[0], float(rng.uniform(3.2, 6.4)), xz[1]])
        # 少量内部点，保持空心
        for _ in range(80):
            u, v = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.05, 0.95))
            xz = P0 + u * (P1 - P0) + v * (P3 - P0)
            wall.append([xz[0], float(rng.uniform(3.2, 6.4)), xz[1]])
        wall = np.asarray(wall, np.float64)

        # 凸出只有屋面点
        roof_jog = []
        for _ in range(200):
            x = float(rng.uniform(min(E[0], D[0]), max(E[0], D[0])))
            z = float(rng.uniform(min(F[1], E[1]), max(D[1], F[1]) + 0.05))
            roof_jog.append([x, 6.90 + float(rng.normal(0, 0.03)), z])

        out = lod._rectify_unsupported_jogs(hexagon, wall, ground_y=0.2, eaves_y=6.9)
        self.assertLessEqual(len(out), 4, msg=f"hexagon should regularize, got {len(out)} verts")

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        th2 = lod._dominant_edge_angle(out)
        self.assertTrue(
            ad(th2, theta) < np.deg2rad(12.0) or ad(th2, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"theta={np.degrees(th2):.1f} not near 26")
        loc2 = lod._world_to_local(out, th2, out.mean(0))
        short = min(float(np.ptp(loc2[:, 0])), float(np.ptp(loc2[:, 1])))
        longv = max(float(np.ptp(loc2[:, 0])), float(np.ptp(loc2[:, 1])))
        self.assertGreater(lod._poly_area(out) / max(short * longv, 1e-6), 0.92)
        self.assertGreater(short, 6.4)
        self.assertLess(short, 9.2)
        self.assertGreater(longv, 20.0)
        self.assertLess(longv, 26.5)
        # 不得扩到含凸出的主方向 AABB
        self.assertLess(lod._poly_area(out), aabb_h * 0.92)

        # 门头在收口之后挂到短山墙上，应落在足迹外且与立面同向
        volume, ped = [], []
        for _ in range(400):
            u, v = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.05, 0.95))
            xz = P0 + u * (P1 - P0) + v * (P3 - P0)
            volume.append([xz[0], float(rng.uniform(0.2, 6.9)), xz[1]])
        short_dir = (P0 - P3) / np.linalg.norm(P0 - P3)
        west_n = facade * -1.0
        mid_w = 0.5 * (P0 + P3)
        for _ in range(80):
            along_s = mid_w + short_dir * float(rng.uniform(-0.9, 0.9))
            xz = along_s + west_n * float(rng.uniform(0.08, 0.55))
            ped.append([xz[0], float(rng.uniform(2.25, 2.85)), xz[1]])
        pts = np.vstack([wall, volume, ped])
        host = lod.Building(
            footprint_xz=np.asarray(out, np.float64),
            ground_y=0.2, eaves_y=6.9,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -6.9)],
            roof_y_max=7.2)
        logs = []
        buildings = lod._attach_door_heads([host], pts, log=logs.append)
        canopies = [b for b in buildings if str(getattr(b, "kind", "")) == "canopy"]
        self.assertTrue(canopies, msg="door-head should attach after rectify: " + " | ".join(logs[-8:]))
        dh = canopies[0]
        self.assertEqual(str(getattr(dh, "canopy_basis", "")), "door_head")
        poly = np.asarray(out, np.float64)
        try:
            from shapely.geometry import Polygon
            outside = float(Polygon(dh.footprint_xz).difference(Polygon(poly)).area)
        except Exception:
            outside = 0.0
        self.assertGreater(outside, 0.15, msg="door-head should project outside the short gable")

        def _edge_angles(ring):
            ring = np.asarray(ring, np.float64)
            out_e = []
            for i in range(len(ring)):
                d = ring[(i + 1) % len(ring)] - ring[i]
                ln = float(np.linalg.norm(d))
                if ln < 0.3:
                    continue
                out_e.append((ln, float(np.arctan2(d[1], d[0]))))
            return out_e

        main_edges = _edge_angles(poly)
        short_angs = [a for ln, a in main_edges if ln <= 0.72 * max(e[0] for e in main_edges)]
        dh_edges = _edge_angles(dh.footprint_xz)
        dh_long = max(dh_edges, key=lambda t: t[0])[1] if dh_edges else 0.0
        self.assertTrue(
            any(ad(dh_long, a) < np.deg2rad(12.0) for a in short_angs),
            msg="door-head should align with a short gable")




    def test_midheight_neighborhood_ignores_site_aabb_fill(self):
        """中段采样必须按足迹邻域，不能用世界 AABB 把场地角点灌进拟合。

        斜向矩形世界外接盒里、距足迹 >5 m 的场地块，旧 AABB 扩张会收进去，
        邻域采样必须丢掉，且 26° 立面包络仍在。
        """
        rng = np.random.default_rng(21)
        theta = np.deg2rad(26.0)
        L, W = 30.0, 6.0
        origin = np.array([2.0, 3.0], np.float64)
        c, s = np.cos(theta), np.sin(theta)

        def to_world(x, z):
            xl, zl = x - 0.5 * L, z - 0.5 * W
            return np.array([origin[0] + xl * c - zl * s,
                             origin[1] + xl * s + zl * c], np.float64)

        corners = np.vstack([to_world(x, z) for x, z in
                             ((0, 0), (L, 0), (L, W), (0, W))])
        wall = []
        for a, b in zip(corners, np.vstack([corners[1:], corners[:1]])):
            for _ in range(180):
                t0 = float(rng.uniform(0.0, 1.0))
                p = a + t0 * (b - a) + rng.normal(0.0, 0.04, 2)
                wall.append([p[0], float(rng.uniform(3.2, 6.4)), p[1]])
        wall = np.asarray(wall, np.float64)

        lo, hi = corners.min(0) - 4.5, corners.max(0) + 4.5
        cand = []
        for _ in range(20000):
            xz = np.array([float(rng.uniform(lo[0], hi[0])),
                           float(rng.uniform(lo[1], hi[1]))], np.float64)
            cand.append(xz)
        cand = np.asarray(cand, np.float64)
        dist = lod._dist_to_ring(cand, corners)
        far = cand[dist > 5.0]
        self.assertGreater(len(far), 400, msg="need AABB-pocket points far from the footprint")
        junk = np.column_stack([
            far[:, 0],
            rng.uniform(3.2, 6.4, len(far)),
            far[:, 1],
        ])
        cloud = np.vstack([wall, junk])

        mid_wall = lod._midheight_near_poly(wall, corners, 0.2, 6.9, band=4.5)
        mid = lod._midheight_near_poly(cloud, corners, 0.2, 6.9, band=4.5)
        self.assertGreater(len(mid_wall), 500)
        # 旧实现（世界 AABB+4.5）会把这些远角点全部留下
        self.assertLess(
            len(mid), len(mid_wall) + 80,
            msg=f"midheight crop kept {len(mid)} of {len(cloud)} "
                f"(wall-only {len(mid_wall)}, far-junk {len(junk)}); site AABB likely used")

        logs = []
        fit = lod._fit_wall_supported_rectangle(
            corners, cloud, 0.2, 6.9, log=logs.append)
        self.assertIsNotNone(fit, msg=" | ".join(logs[-6:]))
        self.assertLessEqual(len(fit), 4)
        th = lod._dominant_edge_angle(fit)

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 26; " + " | ".join(logs[-6:]))
        loc = lod._world_to_local(fit, th, fit.mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(lod._poly_area(fit) / max(short * longv, 1e-6), 0.90)
        self.assertGreater(short, 4.5)
        self.assertLess(short, 8.0)
        self.assertGreater(longv, 26.0)
        self.assertLess(longv, 34.0)
        aabb = lod._aabb_ring(np.vstack([corners, junk[:, [0, 2]]]))
        self.assertLess(lod._poly_area(fit), lod._poly_area(aabb) * 0.70)



    def test_bloated_aabb_seed_recovers_rotated_facade(self):
        """膨胀的世界轴 AABB 种子内含场地中段填充时，仍应收成 26° 四顶点矩形。

        不得用膨胀外轮廓的法向跨度当走廊宽度，把场地填充灌进拟合。
        """
        rng = np.random.default_rng(27)
        theta = np.deg2rad(26.0)
        c, s = np.cos(theta), np.sin(theta)
        # 主体 18 × 7.6 m，绕原点中心旋转
        L, W = 18.0, 7.6
        corners_l = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64)
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(corners_l)
        # 种子是该矩形的世界轴 AABB（只有 0/90° 边，面积大约是主体的 ~1.6 倍）
        seed = lod._aabb_ring(rect)
        self.assertGreater(lod._poly_area(seed) / lod._poly_area(rect), 1.25)

        def edge_pts(p, q, n, y0=3.2, y1=6.4):
            out = []
            for _ in range(n):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = p + t0 * (q - p) + rng.normal(0.0, 0.05, 2)
                out.append([xz[0], float(rng.uniform(y0, y1)), xz[1]])
            return out

        wall = []
        ring = np.vstack([rect, rect[0]])
        # 长边更密
        for i, n_pts in enumerate((260, 150, 260, 150)):
            wall.extend(edge_pts(ring[i], ring[i + 1], n_pts))
        wall = np.asarray(wall, np.float64)

        # 场地填充：落在种子 AABB 内、但离四条真墙 ≥ 2.4 m 的中段点
        xs = rng.uniform(seed[:, 0].min() + 0.2, seed[:, 0].max() - 0.2, 1800)
        zs = rng.uniform(seed[:, 1].min() + 0.2, seed[:, 1].max() - 0.2, 1800)
        fill_xz = np.column_stack([xs, zs])
        dists = []
        for i in range(4):
            a, b = rect[i], rect[(i + 1) % 4]
            ab = b - a
            ln = float(np.linalg.norm(ab))
            t = np.clip(((fill_xz - a) @ ab) / max(ln * ln, 1e-9), 0.0, 1.0)
            proj = a + t[:, None] * ab
            dists.append(np.linalg.norm(fill_xz - proj, axis=1))
        dmin = np.min(np.stack(dists, axis=0), axis=0)
        try:
            inside_seed = lod._point_in_poly(fill_xz, seed)
        except Exception:
            inside_seed = np.ones(len(fill_xz), dtype=bool)
        far = inside_seed & (dmin >= 2.4)
        junk = np.column_stack([
            fill_xz[far, 0],
            rng.uniform(3.2, 6.4, int(far.sum())),
            fill_xz[far, 1],
        ])
        self.assertGreater(len(junk), 200, msg="need interior site fill away from walls")
        cloud = np.vstack([wall, junk])

        mid = lod._midheight_in_supported_corridor(cloud, seed, 0.2, 6.9)
        self.assertLess(
            len(mid), len(wall) + 80,
            msg=f"wall-band mid={len(mid)} wall={len(wall)} junk={len(junk)}; "
                f"bloated-outline corridor likely used")

        logs = []
        fit = lod._fit_wall_supported_rectangle(
            seed, cloud, 0.2, 6.9, log=logs.append)
        self.assertIsNotNone(fit, msg=" | ".join(logs[-6:]))
        self.assertLessEqual(len(fit), 4)

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        th = lod._dominant_edge_angle(fit)
        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 26; " + " | ".join(logs[-6:]))
        loc = lod._world_to_local(fit, th, fit.mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(lod._poly_area(fit) / max(short * longv, 1e-6), 0.90)
        self.assertGreater(short, 6.2)
        self.assertLess(short, 9.2)
        self.assertGreater(longv, 16.0)
        self.assertLess(longv, 20.5)
        self.assertLess(lod._poly_area(fit), lod._poly_area(seed) * 0.85)



    def test_bloated_seed_world_axis_distractor_recovers_rotated_facade(self):
        """膨胀种子里再加一条更长更密的世界轴场地边，仍应收成 26° 四顶点矩形。

        平行有支撑墙对必须压过单条更长的世界轴场地边。
        """
        rng = np.random.default_rng(28)
        theta = np.deg2rad(26.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 18.0, 7.6
        corners_l = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64)
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(corners_l)
        seed = lod._aabb_ring(rect)

        def edge_pts(p, q, n, y0=3.2, y1=6.4):
            out = []
            for _ in range(n):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = p + t0 * (q - p) + rng.normal(0.0, 0.05, 2)
                out.append([xz[0], float(rng.uniform(y0, y1)), xz[1]])
            return out

        wall = []
        ring = np.vstack([rect, rect[0]])
        for i, n_pts in enumerate((260, 150, 260, 150)):
            wall.extend(edge_pts(ring[i], ring[i + 1], n_pts))
        wall = np.asarray(wall, np.float64)

        # 一条比真立面更长、更密的世界轴场地边，贴在种子 AABB 南缘内侧
        x0, x1 = float(seed[:, 0].min()) + 0.4, float(seed[:, 0].max()) + 6.0
        z_line = float(seed[:, 1].min()) + 0.35
        distractor = []
        for _ in range(450):
            distractor.append([
                float(rng.uniform(x0, x1)) + float(rng.normal(0, 0.04)),
                float(rng.uniform(3.2, 6.4)),
                z_line + float(rng.normal(0, 0.06)),
            ])
        distractor = np.asarray(distractor, np.float64)
        cloud = np.vstack([wall, distractor])

        logs = []
        fit = lod._fit_wall_supported_rectangle(
            seed, cloud, 0.2, 6.9, log=logs.append)
        self.assertIsNotNone(fit, msg=" | ".join(logs[-6:]))
        self.assertLessEqual(len(fit), 4)

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        th = lod._dominant_edge_angle(fit)
        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 26; " + " | ".join(logs[-6:]))
        loc = lod._world_to_local(fit, th, fit.mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(lod._poly_area(fit) / max(short * longv, 1e-6), 0.90)
        self.assertGreater(short, 6.2)
        self.assertLess(short, 9.2)
        self.assertGreater(longv, 16.0)
        self.assertLess(longv, 20.5)
        # 不得收成沿场地边的世界轴长条
        self.assertFalse(ad(th, 0.0) < np.deg2rad(8.0) and longv > 22.0,
                         msg=f"world-axis distractor won theta={np.degrees(th):.1f} long={longv:.1f}")



    def test_bloated_seed_filled_wide_pair_loses_to_tight_rotated_facade(self):
        """膨胀种子里再放一对间距约 12 m 的厚世界轴填面，仍应收成 26° 紧立面矩形。

        墙带中段点数必须接近真墙，不能把宽填面切片当成墙对留下数十倍的点。
        """
        rng = np.random.default_rng(29)
        theta = np.deg2rad(26.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 18.0, 7.6
        corners_l = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64)
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(corners_l)
        seed = lod._aabb_ring(rect)

        def edge_pts(p, q, n, y0=3.2, y1=6.4):
            out = []
            for _ in range(n):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = p + t0 * (q - p) + rng.normal(0.0, 0.05, 2)
                out.append([xz[0], float(rng.uniform(y0, y1)), xz[1]])
            return out

        wall = []
        ring = np.vstack([rect, rect[0]])
        for i, n_pts in enumerate((260, 150, 260, 150)):
            wall.extend(edge_pts(ring[i], ring[i + 1], n_pts))
        wall = np.asarray(wall, np.float64)

        # 两条 24 m、厚约 2.4 m、相距 12 m 的世界轴填面，比真立面更长更密
        x0 = float(seed[:, 0].min()) - 2.0
        x1 = float(seed[:, 0].max()) + 4.0
        z0 = float(seed[:, 1].min()) + 0.4
        slabs = []
        for zc in (z0, z0 + 12.0):
            n = 1600
            slabs.append(np.column_stack([
                rng.uniform(x0, x1, n),
                rng.uniform(3.2, 6.4, n),
                zc + rng.uniform(-1.2, 1.2, n),
            ]))
        cloud = np.vstack([wall, slabs[0], slabs[1]])

        logs = []
        mid = lod._midheight_in_supported_corridor(
            cloud, seed, 0.2, 6.9, log=logs.append)
        self.assertLess(
            len(mid), 2000,
            msg=f"wall-band mid={len(mid)} wall={len(wall)} slabs=3200; "
                f"wide filled pair likely used: " + " | ".join(logs[-6:]))
        self.assertGreater(len(mid), 400)

        fit = lod._fit_wall_supported_rectangle(
            seed, cloud, 0.2, 6.9, log=logs.append)
        self.assertIsNotNone(fit, msg=" | ".join(logs[-6:]))
        self.assertLessEqual(len(fit), 4)

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        th = lod._dominant_edge_angle(fit)
        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 26; " + " | ".join(logs[-6:]))
        loc = lod._world_to_local(fit, th, fit.mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(lod._poly_area(fit) / max(short * longv, 1e-6), 0.90)
        self.assertGreater(short, 6.2)
        self.assertLess(short, 9.2)
        self.assertGreater(longv, 16.0)
        self.assertLess(longv, 20.5)
        self.assertFalse(ad(th, 0.0) < np.deg2rad(8.0) and short > 10.0,
                         msg=f"12 m filled pair won theta={np.degrees(th):.1f} short={short:.1f}")


    def test_bloated_seed_long_world_axis_tight_slice_loses_to_rotated_facade(self):
        """膨胀种子里的世界轴紧长条（约 26×8）不得压过斜向真立面对。

        这是现场 179.9° / 25.6×7.75 填面切片的回归：一对更长的世界轴紧墙
        会在旧规则里被当成紧对，把稍短的斜向立面判成偏短或抢先拟合。
        不得收下 0° / 179.9° 矩形。
        """
        rng = np.random.default_rng(41)
        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 22.0, 7.8
        corners_l = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64)
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(corners_l)
        # 膨胀种子包进 26×8 世界轴切片，边是 0/90°
        pad = np.array([[-14.0, -1.5], [14.0, -1.5], [14.0, 12.0], [-14.0, 12.0]])
        seed = pad.copy()
        self.assertGreater(lod._poly_area(seed) / lod._poly_area(rect), 1.5)

        def edge_pts(p, q, n, y0=3.2, y1=6.4, jitter=0.05):
            out = []
            for _ in range(n):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = p + t0 * (q - p) + rng.normal(0.0, jitter, 2)
                out.append([xz[0], float(rng.uniform(y0, y1)), xz[1]])
            return out

        wall = []
        ring = np.vstack([rect, rect[0]])
        for i, n_pts in enumerate((320, 180, 320, 180)):
            wall.extend(edge_pts(ring[i], ring[i + 1], n_pts))
        wall = np.asarray(wall, np.float64)

        # 一对 26×8 的薄世界轴墙，比真立面更长，足以在旧规则里成为紧对参照
        distractor = []
        x0, x1 = -13.0, 13.0
        for zc in (-0.2, 7.8):
            p = np.array([x0, zc], np.float64)
            q = np.array([x1, zc], np.float64)
            distractor.extend(edge_pts(p, q, 420, jitter=0.04))
        distractor = np.asarray(distractor, np.float64)
        cloud = np.vstack([wall, distractor])

        def ad(a, b):
            d = abs(float(a) - float(b)) % np.pi
            return min(d, np.pi - d)

        mid = lod._midheight_y_mask(cloud, 0.2, 6.9)
        pairs = list(lod._iter_supported_wall_pairs(mid, seed))
        self.assertTrue(pairs, msg="expected wall pairs in bloated seed")
        first_th = float(pairs[0][0])
        first_ln = float(pairs[0][6])
        first_wd = float(pairs[0][7])
        self.assertTrue(
            ad(first_th, theta) < np.deg2rad(12.0)
            or ad(first_th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=(f"first pair theta={np.degrees(first_th):.1f} "
                 f"len={first_ln:.1f} opp={first_wd:.2f} is not the rotated facade"))
        self.assertFalse(
            ad(first_th, 0.0) < np.deg2rad(8.0),
            msg=(f"world-axis slice ranked first theta={np.degrees(first_th):.1f} "
                 f"len={first_ln:.1f} opp={first_wd:.2f}"))

        logs = []
        fit = lod._fit_wall_supported_rectangle(
            seed, cloud, 0.2, 6.9, log=logs.append)
        self.assertIsNotNone(fit, msg=" | ".join(logs[-8:]))
        self.assertLessEqual(len(fit), 4)
        th = lod._dominant_edge_angle(fit)
        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 32; " + " | ".join(logs[-8:]))
        self.assertFalse(
            ad(th, 0.0) < np.deg2rad(8.0),
            msg=f"cached/fitted a world-axis box theta={np.degrees(th):.1f}; "
                + " | ".join(logs[-8:]))
        loc = lod._world_to_local(fit, th, fit.mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(lod._poly_area(fit) / max(short * longv, 1e-6), 0.90)
        self.assertGreater(short, 6.4)
        self.assertLess(short, 9.4)
        self.assertGreater(longv, 19.5)
        self.assertLess(longv, 24.5)


    def test_partial_opposite_still_recovers_long_rotated_facade_pair(self):
        """一条够长的斜向薄立面，对侧只覆盖其中一段时，仍应进墙对池并收成长矩形。

        现场 26° 已找到约 17.5 m 薄脊，对侧只量到约 9.7 m（间距 8 m），
        0.60×长跨的重叠门槛把该对挡在池外。不得收成 10×8 短矩形或世界轴盒。
        """
        rng = np.random.default_rng(43)
        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 18.0, 7.8
        corners_l = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64)
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        def edge_pts(p, q, n, y0=3.2, y1=6.4, jitter=0.05, t0=None, t1=None):
            out = []
            for _ in range(n):
                tt = float(rng.uniform(0.0 if t0 is None else t0,
                                       1.0 if t1 is None else t1))
                xz = p + tt * (q - p) + rng.normal(0.0, jitter, 2)
                out.append([xz[0], float(rng.uniform(y0, y1)), xz[1]])
            return out

        rect = to_world(corners_l)
        # 膨胀世界轴种子
        seed = np.array([[-14.0, -1.5], [14.0, -1.5], [14.0, 12.0], [-14.0, 12.0]])
        ring = np.vstack([rect, rect[0]])
        # 长立面全长密采；对侧只在中段约 10 m 有点（门洞/遮挡）
        wall = []
        wall.extend(edge_pts(ring[0], ring[1], 360))          # long 0
        wall.extend(edge_pts(ring[1], ring[2], 80, t0=0.15, t1=0.85))  # short gable
        # 对侧约 10.1 m（18×0.56），低于旧 0.60×18=10.8 门槛，但占用仍 ≥0.50
        wall.extend(edge_pts(ring[2], ring[3], 220, t0=0.22, t1=0.78))
        wall.extend(edge_pts(ring[3], ring[0], 80, t0=0.15, t1=0.85))
        wall = np.asarray(wall, np.float64)

        mid = lod._midheight_y_mask(wall, 0.2, 6.9)
        pairs = list(lod._iter_supported_wall_pairs(mid, seed))
        self.assertTrue(pairs, msg="partial opposite should still yield a pair")

        def ad(a, b):
            d = abs(float(a) - float(b)) % np.pi
            return min(d, np.pi - d)

        rot = [pr for pr in pairs
               if (ad(pr[0], theta) < np.deg2rad(12.0)
                   or ad(pr[0], theta + 0.5 * np.pi) < np.deg2rad(12.0))
               and 6.5 <= float(pr[7]) <= 9.5]
        self.assertTrue(
            rot, msg="no rotated tight pair; " +
            ", ".join(f"{np.degrees(pr[0]):.1f}° {pr[6]:.1f}x{pr[7]:.2f}" for pr in pairs[:8]))
        best = max(rot, key=lambda pr: float(pr[6]))
        self.assertGreater(
            float(best[6]), 16.0,
            msg=f"pair length stayed short {best[6]:.1f} (overlap-only?); "
                f"theta={np.degrees(best[0]):.1f} opp={best[7]:.2f}")

        logs = []
        fit = lod._fit_wall_supported_rectangle(
            seed, wall, 0.2, 6.9, log=logs.append)
        self.assertIsNotNone(fit, msg=" | ".join(logs[-12:]))
        self.assertLessEqual(len(fit), 4)
        th = lod._dominant_edge_angle(fit)
        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 32; " + " | ".join(logs[-12:]))
        self.assertFalse(
            ad(th, 0.0) < np.deg2rad(8.0),
            msg=f"world-axis box theta={np.degrees(th):.1f}; " + " | ".join(logs[-12:]))
        loc = lod._world_to_local(fit, th, fit.mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(lod._poly_area(fit) / max(short * longv, 1e-6), 0.90)
        self.assertGreater(short, 6.4)
        self.assertLess(short, 9.4)
        self.assertGreater(longv, 16.0)
        self.assertLess(longv, 20.5)


    def test_bridged_span_joins_high_n_segments_not_isolated_points(self):
        """门洞空隙两侧的高占用段应拼成一条长立面；孤立点不得撑长 L 内墙。"""
        xs = np.concatenate([
            np.linspace(0.0, 10.0, 80),
            np.linspace(13.5, 23.5, 80),
        ])
        run = lod._longest_contiguous_run(xs)
        self.assertIsNotNone(run)
        self.assertAlmostEqual(run[1] - run[0], 10.0, delta=0.2)
        bridged = lod._bridged_facade_span(xs)
        self.assertIsNotNone(bridged)
        self.assertGreater(bridged[1] - bridged[0], 22.0)
        self.assertLess(bridged[1] - bridged[0], 24.5)

        xs_l = np.concatenate([
            np.linspace(0.0, 7.0, 80),
            np.array([11.5, 11.6, 11.7, 11.8, 12.0]),
            np.linspace(11.5, 12.0, 18),
        ])
        run_l = lod._longest_contiguous_run(xs_l)
        self.assertIsNotNone(run_l)
        self.assertAlmostEqual(run_l[1] - run_l[0], 7.0, delta=0.2)
        bridged_l = lod._bridged_facade_span(xs_l)
        self.assertIsNotNone(bridged_l)
        self.assertAlmostEqual(bridged_l[1] - bridged_l[0], 7.0, delta=0.3)

    def test_gapped_long_rotated_facade_still_recovers_pair(self):
        """旋转长立面中段有约 3.5 m 空隙时，仍应拼成长墙并收成四顶点矩形。"""
        rng = np.random.default_rng(31)
        theta = np.deg2rad(26.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 20.0, 7.6
        corners_l = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64)
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(corners_l)
        seed = lod._aabb_ring(rect)

        def edge_pts(p, q, n, y0=3.2, y1=6.4, skip=None):
            out = []
            for _ in range(n):
                t0 = float(rng.uniform(0.0, 1.0))
                if skip is not None and skip[0] <= t0 <= skip[1]:
                    continue
                xz = p + t0 * (q - p) + rng.normal(0.0, 0.05, 2)
                out.append([xz[0], float(rng.uniform(y0, y1)), xz[1]])
            return out

        wall = []
        ring = np.vstack([rect, rect[0]])
        # 长边中段留出门洞空隙；短边完整
        for i, n_pts in enumerate((360, 150, 360, 150)):
            skip = (0.40, 0.58) if i in (0, 2) else None
            wall.extend(edge_pts(ring[i], ring[i + 1], n_pts, skip=skip))
        wall = np.asarray(wall, np.float64)

        logs = []
        mid = lod._midheight_in_supported_corridor(
            wall, seed, 0.2, 6.9, log=logs.append)
        self.assertGreater(len(mid), 200, msg=" | ".join(logs[-6:]))

        fit = lod._fit_wall_supported_rectangle(
            seed, wall, 0.2, 6.9, log=logs.append)
        self.assertIsNotNone(fit, msg=" | ".join(logs[-6:]))
        self.assertLessEqual(len(fit), 4, msg=" | ".join(logs[-6:]))

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        th = lod._dominant_edge_angle(fit)
        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 26; " + " | ".join(logs[-6:]))
        loc = lod._world_to_local(fit, th, fit.mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(lod._poly_area(fit) / max(short * longv, 1e-6), 0.90)
        self.assertGreater(short, 6.2)
        self.assertLess(short, 9.2)
        self.assertGreater(longv, 17.0)
        self.assertLess(longv, 22.5)
        pair_logs = [ln for ln in logs if "立面墙带 mid=" in ln and "src=pair" in ln]
        if pair_logs:
            # 桥接后墙长应接近整面，而不是空隙一侧的 8–13 m
            self.assertTrue(
                any(("facade_len=" in ln) for ln in pair_logs))

    def test_refine_span_uses_long_facade_not_short_mate_overlap(self):
        """长立面配较短对侧时，refine 应取长立面跨度，不被重叠裁到 10 m。"""
        theta = 0.0
        origin = np.array([0.0, 0.0], np.float64)
        rng = np.random.default_rng(33)

        def wall_line(x0, x1, zc, n):
            xs = rng.uniform(x0, x1, n)
            zs = zc + rng.normal(0.0, 0.05, n)
            ys = rng.uniform(3.2, 6.4, n)
            return np.column_stack([xs, ys, zs])

        mid = np.vstack([
            wall_line(0.0, 20.0, 0.0, 240),
            wall_line(5.0, 15.0, 7.6, 160),
        ])
        rec = lod._refine_wall_pair_span(mid, theta, origin, 0.0, 7.6)
        self.assertIsNotNone(rec)
        lo, hi, n1, n2 = rec
        self.assertGreater(hi - lo, 18.0)
        self.assertLess(hi - lo, 22.0)
        self.assertGreater(n1, 100)
        self.assertGreater(n2, 80)

    def test_modal_ridge_keeps_sharp_peak_rejects_flat_fill(self):
        """法向直方图：尖峰只留墙核；宽平台填面应判为不尖锐并拒绝。"""
        rng = np.random.default_rng(41)
        # 长墙沿 x，法向 z；墙在 z=0，对侧 z=7.6
        def pts(xs, zs, n=None):
            if n is None:
                n = len(xs)
            ys = rng.uniform(3.2, 6.4, n)
            return np.column_stack([xs, ys, zs])

        xs_w = rng.uniform(0.0, 20.0, 3000)
        wall0 = pts(xs_w, rng.normal(0.0, 0.05, 3000))
        xs_o = rng.uniform(0.0, 20.0, 3000)
        wall1 = pts(xs_o, 7.6 + rng.normal(0.0, 0.05, 3000))
        # 贴墙 0.90 m 带里的填面
        nfill = 12000
        fill0 = pts(rng.uniform(0.0, 20.0, nfill), rng.uniform(-0.90, 0.90, nfill))
        fill1 = pts(rng.uniform(0.0, 20.0, nfill), 7.6 + rng.uniform(-0.90, 0.90, nfill))
        mid = np.vstack([wall0, wall1, fill0, fill1])
        a = np.array([0.0, 0.0], np.float64)
        tvec = np.array([1.0, 0.0], np.float64)
        nvec = np.array([0.0, 1.0], np.float64)
        rec = lod._modal_ridge_peak(mid[:, 2], 0.0, 0.90)
        self.assertIsNotNone(rec)
        peak, fwhm = rec
        self.assertLess(abs(peak - 0.0), 0.15)
        self.assertLess(fwhm, 0.50)
        kept, sharp = lod._thin_wall_core(
            mid, a, tvec, nvec, 20.0, 7.6, along_pad=2.5)
        self.assertTrue(sharp)
        self.assertGreater(len(kept), 2000)
        self.assertLess(len(kept), 16000)

        flat = pts(rng.uniform(0.0, 20.0, 15000), rng.uniform(-0.90, 0.90, 15000))
        flat2 = pts(rng.uniform(0.0, 20.0, 15000), 7.6 + rng.uniform(-0.90, 0.90, 15000))
        flat_mid = np.vstack([flat, flat2])
        self.assertIsNone(lod._modal_ridge_peak(flat[:, 2], 0.0, 0.90))
        kept_f, sharp_f = lod._thin_wall_core(
            flat_mid, a, tvec, nvec, 20.0, 7.6, along_pad=2.5)
        self.assertFalse(sharp_f)
        self.assertEqual(len(kept_f), 0)

        # packed mesa：大部分点堆在 ±0.25 m 厚皮里。旧 sharp（thin_band>=0.45
        # 或 FWHM<=0.50）会当成尖峰并留下整条厚皮。
        rng2 = np.random.default_rng(42)

        def pts2(xs, zs):
            return np.column_stack([xs, rng2.uniform(3.2, 6.4, len(xs)), zs])

        n_skin, n_rest = 16000, 4000
        skin0 = pts2(rng2.uniform(0.0, 20.0, n_skin), rng2.uniform(-0.25, 0.25, n_skin))
        rest0 = pts2(rng2.uniform(0.0, 20.0, n_rest), rng2.uniform(-0.90, 0.90, n_rest))
        skin1 = pts2(rng2.uniform(0.0, 20.0, n_skin), 7.6 + rng2.uniform(-0.25, 0.25, n_skin))
        rest1 = pts2(rng2.uniform(0.0, 20.0, n_rest), 7.6 + rng2.uniform(-0.90, 0.90, n_rest))
        mesa = np.vstack([skin0, rest0, skin1, rest1])
        self.assertIsNone(lod._modal_ridge_peak(
            np.vstack([skin0, rest0])[:, 2], 0.0, 0.90))
        kept_m, sharp_m = lod._thin_wall_core(
            mesa, a, tvec, nvec, 20.0, 7.6, along_pad=2.5)
        self.assertFalse(sharp_m)
        self.assertEqual(len(kept_m), 0)

        # 台地沿：窄峰在 z=0，内侧 0–0.90 m 仍是密填。FWHM 可能看起来窄，但不能当尖墙。
        rim = pts2(rng2.uniform(0.0, 20.0, 5000), rng2.normal(0.0, 0.04, 5000))
        inward = pts2(rng2.uniform(0.0, 20.0, 20000), rng2.uniform(0.0, 0.90, 20000))
        opp_r = pts2(rng2.uniform(0.0, 20.0, 5000), 7.6 + rng2.normal(0.0, 0.04, 5000))
        opp_i = pts2(rng2.uniform(0.0, 20.0, 20000), 7.6 - rng2.uniform(0.0, 0.90, 20000))
        edge = np.vstack([rim, inward, opp_r, opp_i])
        self.assertIsNone(lod._modal_ridge_peak(
            np.vstack([rim, inward])[:, 2], 0.0, 0.90))
        kept_e, sharp_e = lod._thin_wall_core(
            edge, a, tvec, nvec, 20.0, 7.6, along_pad=2.5)
        self.assertFalse(sharp_e)
        self.assertEqual(len(kept_e), 0)


    def test_isolate_midheight_keeps_vertical_wall_drops_filled_disk(self):
        """场地级中段填面先隔离；只留有竖直延续的立面，mid<8000 原样返回。"""
        rng = np.random.default_rng(33)
        tiny = rng.uniform(-2.0, 8.0, size=(4000, 3))
        tiny[:, 1] = rng.uniform(3.2, 6.4, 4000)
        same = lod._isolate_midheight_wall_support(
            tiny, wall_pts=tiny, ground_y=0.2, eaves_y=6.9)
        self.assertEqual(len(same), len(tiny))

        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 20.0, 8.0
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64))
        # 外扩种子（不是世界 AABB）：真矩形仍 >= 0.50×area0，考验的是填面隔离。
        seed = to_world(np.array([[-2.0, -2.0], [L + 2.0, -2.0],
                                  [L + 2.0, W + 2.0], [-2.0, W + 2.0]], np.float64))
        ring = np.vstack([rect, rect[0]])
        wall = []
        for i, n_pts in enumerate((5000, 2000, 5000, 2000)):
            a, b = ring[i], ring[i + 1]
            t0 = rng.uniform(0.0, 1.0, n_pts)
            xz = a + t0[:, None] * (b - a) + rng.normal(0.0, 0.05, (n_pts, 2))
            y = rng.uniform(0.4, 7.6, n_pts)
            wall.append(np.column_stack([xz[:, 0], y, xz[:, 1]]))
        wall = np.vstack(wall)
        nfill = 80000
        fill = np.column_stack([
            rng.uniform(seed[:, 0].min() - 1.0, seed[:, 0].max() + 1.0, nfill),
            rng.uniform(3.4, 6.8, nfill),
            rng.uniform(seed[:, 1].min() - 1.0, seed[:, 1].max() + 1.0, nfill),
        ])
        cloud = np.vstack([wall, fill])
        gy, ey = 0.2, 8.0
        mid0 = lod._midheight_y_mask(cloud, gy, ey)
        self.assertGreater(len(mid0), 40000)
        iso = lod._isolate_midheight_wall_support(
            mid0, wall_pts=cloud, ground_y=gy, eaves_y=ey)
        self.assertGreater(len(iso), 4000)
        self.assertLess(len(iso), 40000)

        def dist_ring(xz, corners):
            dmin = np.full(len(xz), 1e9)
            rr = np.vstack([corners, corners[0]])
            for i in range(4):
                a, b = rr[i], rr[i + 1]
                ab = b - a
                ln = float(np.linalg.norm(ab))
                tt = np.clip(((xz - a) @ ab) / max(ln * ln, 1e-9), 0.0, 1.0)
                proj = a + tt[:, None] * ab
                dmin = np.minimum(dmin, np.linalg.norm(xz - proj, axis=1))
            return dmin

        d = dist_ring(iso[:, [0, 2]], rect)
        self.assertGreater(float((d <= 1.0).mean()), 0.80)
        self.assertLess(int((d > 2.0).sum()), 0.08 * len(iso))

        logs = []
        mid = lod._midheight_in_supported_corridor(
            cloud, seed, gy, ey, log=logs.append)
        # 体量点已裁到栋内后，走廊不再对 <200k 中段做隔离（避免抹掉 21–25 m 脊）
        self.assertTrue(any("中段体量 mid=" in str(x) for x in logs),
                        msg=" | ".join(logs[:8]))
        self.assertFalse(any("中段立面隔离" in str(x) for x in logs),
                         msg="isolation should be gated: " + " | ".join(logs[:8]))
        self.assertGreater(len(mid), 400)
        self.assertLess(len(mid), 40000)
        # 走廊在 <200k 时不走隔离；这里只要求中段不是场地级。
        # 真立面脊由 test_bloated_* 与 test_rectify_uses_mass_points_not_site_cloud 覆盖。

        # 三维填实（所有高度都有点）不能单靠竖直延续把整块留下
        fill3 = np.column_stack([
            rng.uniform(seed[:, 0].min() - 1.0, seed[:, 0].max() + 1.0, 60000),
            rng.uniform(0.3, 7.6, 60000),
            rng.uniform(seed[:, 1].min() - 1.0, seed[:, 1].max() + 1.0, 60000),
        ])
        mid3 = lod._midheight_y_mask(fill3, gy, ey)
        self.assertGreater(len(mid3), 20000)
        iso3 = lod._isolate_midheight_wall_support(
            mid3, wall_pts=fill3, ground_y=gy, eaves_y=ey)
        self.assertLess(len(iso3), 0.10 * max(len(mid3), 1))


    def test_rectify_uses_mass_points_not_site_cloud(self):
        """收口必须用已拆分体量点，不能把整场点云当 wall_pts。"""
        rng = np.random.default_rng(34)
        theta = np.deg2rad(26.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 18.0, 7.6
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64))
        seed = lod._aabb_ring(rect)
        ring = np.vstack([rect, rect[0]])
        wall = []
        for i, n_pts in enumerate((260, 150, 260, 150)):
            a, b = ring[i], ring[i + 1]
            for _ in range(n_pts):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = a + t0 * (b - a) + rng.normal(0.0, 0.05, 2)
                wall.append([xz[0], float(rng.uniform(3.2, 6.4)), xz[1]])
        wall = np.asarray(wall, np.float64)
        far = np.column_stack([
            rng.uniform(40.0, 80.0, 30000),
            rng.uniform(3.2, 6.4, 30000),
            rng.uniform(-20.0, 20.0, 30000),
        ])
        cloud = np.vstack([wall, far])
        b = lod.Building(footprint_xz=seed, ground_y=0.2, eaves_y=6.9,
                         point_idx=np.arange(len(wall), dtype=np.int64))
        mass = lod._mass_points(b, cloud)
        self.assertLess(len(mass), len(wall) + 20)
        self.assertGreater(len(mass), 500)
        mid_mass = lod._midheight_y_mask(mass, 0.2, 6.9)
        mid_site = lod._midheight_y_mask(cloud, 0.2, 6.9)
        self.assertLess(len(mid_mass), 0.10 * len(mid_site))
        logs = []
        fit = lod._clean_ortho_footprint(
            seed, min_step=1.6, min_width=1.15,
            wall_pts=mass, ground_y=0.2, eaves_y=6.9, log=logs.append)
        self.assertIsNotNone(fit)
        self.assertLessEqual(len(fit), 4)
        self.assertTrue(any("中段体量 mid=" in str(x) for x in logs),
                        msg=" | ".join(logs[:8]))
        self.assertFalse(any("中段立面隔离" in str(x) for x in logs))

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        th = lod._dominant_edge_angle(fit)
        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 26; " + " | ".join(logs[-8:]))
        loc = lod._world_to_local(np.asarray(fit, np.float64), th, np.asarray(fit, np.float64).mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(short, 6.2)
        self.assertLess(short, 9.2)
        self.assertGreater(longv, 16.0)
        self.assertLess(longv, 20.5)


    def test_wall_tubes_keep_vertical_facade_not_packed_band(self):
        """已找到墙对后，拟合中段走墙线细管，不要 0.90 m 填实带的 70%。"""
        rng = np.random.default_rng(41)
        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 20.0, 7.8
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]], np.float64))
        seed = lod._aabb_ring(rect)
        ring = np.vstack([rect, rect[0]])
        wall = []
        for i, n_edge in enumerate((900, 450, 900, 450)):
            a, b = ring[i], ring[i + 1]
            for _ in range(n_edge):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = a + t0 * (b - a) + rng.normal(0.0, 0.04, 2)
                for ylo, yhi in ((0.4, 2.0), (3.2, 6.4), (7.2, 8.0)):
                    wall.append([xz[0], float(rng.uniform(ylo, yhi)), xz[1]])
        wall = np.asarray(wall, np.float64)
        n_fill = 60000
        fill = np.column_stack([
            rng.uniform(float(seed[:, 0].min()) - 1.0, float(seed[:, 0].max()) + 1.0, n_fill),
            rng.uniform(3.2, 6.4, n_fill),
            rng.uniform(float(seed[:, 1].min()) - 1.0, float(seed[:, 1].max()) + 1.0, n_fill),
        ])
        pts = np.vstack([wall, fill])
        gy, ey = 0.2, 8.2
        mid = lod._midheight_y_mask(pts, gy, ey)
        self.assertGreater(len(mid), 50000)

        a = rect[0]
        t = rect[1] - rect[0]
        t = t / float(np.linalg.norm(t))
        n = np.array([-t[1], t[0]], np.float64)
        if float(np.dot(rect.mean(0) - a, n)) < 0.0:
            n = -n
        tubes = lod._midheight_wall_tubes(pts, gy, ey, a, t, n, L, W)
        self.assertGreater(len(tubes), 400)
        self.assertLess(len(tubes), 8000)

        logs = []
        kept = lod._midheight_in_supported_corridor(
            pts, seed, gy, ey, log=logs.append)
        self.assertTrue(any("细管 mid=" in str(x) for x in logs),
                        msg=" | ".join(str(x) for x in logs[:12]))
        self.assertGreater(len(kept), 400)
        self.assertLess(len(kept), 20000)
        self.assertFalse(
            any(("过厚" in str(x) and "放弃" in str(x)) for x in logs),
            msg=" | ".join(str(x) for x in logs[-8:]))

        # mid<50000 仍走满 0.90 m 带，细管不介入
        mid_wall = lod._midheight_y_mask(wall, gy, ey)
        self.assertLess(len(mid_wall), 50000)
        logs_s = []
        kept_s = lod._midheight_in_supported_corridor(
            wall, seed, gy, ey, log=logs_s.append)
        self.assertFalse(any("细管" in str(x) for x in logs_s),
                         msg=" | ".join(str(x) for x in logs_s[:8]))
        self.assertGreater(len(kept_s), 200)

    def test_clip_annex_to_host_clears_small_overlap(self):
        """附属体与主体去重叠后剩余必须为 0（v19/v20）。"""
        if not lod._HAS_SHAPELY:
            self.skipTest("shapely")
        host_fp = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 8.0], [0.0, 8.0]], np.float64)
        annex_fp = np.array([[11.9, 0.0], [16.0, 0.0], [16.0, 5.0], [11.9, 5.0]], np.float64)
        host = lod.Building(footprint_xz=host_fp, ground_y=0.0, eaves_y=8.0)
        annex = lod.Building(footprint_xz=annex_fp, ground_y=0.0, eaves_y=3.2, kind="shed")
        rng = np.random.default_rng(7)
        pts = np.column_stack([
            rng.uniform(-1.0, 17.0, 2000),
            rng.uniform(0.5, 8.0, 2000),
            rng.uniform(-1.0, 9.0, 2000),
        ])
        inter0 = float(lod._shapely_poly(annex).intersection(lod._shapely_poly(host)).area)
        self.assertGreater(inter0, 0.40)
        self.assertLess(inter0, 0.80)
        logs = []
        lod._clip_annex_to_host(annex, host, pts, log=logs.append)
        left = float(lod._shapely_poly(annex).intersection(lod._shapely_poly(host)).area)
        self.assertLess(left, 0.02, msg=f"left={left:.3f} logs={' | '.join(logs)}")



    def test_shorter_wide_pair_yields_to_long_tight_facade(self):
        """已有更长紧对时，13×12 宽短对不得抢先成为拟合中段。"""
        rng = np.random.default_rng(43)
        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 20.0, 7.8
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]], np.float64))
        seed = lod._aabb_ring(rect)
        ring = np.vstack([rect, rect[0]])
        wall = []
        for i, n_edge in enumerate((900, 450, 900, 450)):
            a, b = ring[i], ring[i + 1]
            for _ in range(n_edge):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = a + t0 * (b - a) + rng.normal(0.0, 0.04, 2)
                for ylo, yhi in ((0.4, 2.0), (3.2, 6.4), (7.2, 8.0)):
                    wall.append([xz[0], float(rng.uniform(ylo, yhi)), xz[1]])
        # 一条与主体交叉的 13×12 世界轴宽对，故意比真立面更短更宽
        wide = []
        wrect = np.array([[3.0, -2.0], [16.0, -2.0], [16.0, 10.0], [3.0, 10.0]], np.float64)
        wring = np.vstack([wrect, wrect[0]])
        for i, n_edge in enumerate((400, 280, 400, 280)):
            a, b = wring[i], wring[i + 1]
            for _ in range(n_edge):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = a + t0 * (b - a) + rng.normal(0.0, 0.05, 2)
                wide.append([xz[0], float(rng.uniform(3.2, 6.4)), xz[1]])
        wall = np.asarray(wall, np.float64)
        wide = np.asarray(wide, np.float64)
        fill = np.column_stack([
            rng.uniform(float(seed[:, 0].min()) - 1.0, float(seed[:, 0].max()) + 1.0, 60000),
            rng.uniform(3.2, 6.4, 60000),
            rng.uniform(float(seed[:, 1].min()) - 1.0, float(seed[:, 1].max()) + 1.0, 60000),
        ])
        pts = np.vstack([wall, wide, fill])
        gy, ey = 0.2, 8.2
        mid = lod._midheight_y_mask(pts, gy, ey)
        self.assertGreater(len(mid), 50000)
        logs = []
        kept = lod._midheight_in_supported_corridor(
            pts, seed, gy, ey, log=logs.append)
        joined = " | ".join(str(x) for x in logs)
        self.assertGreater(len(kept), 400)
        accepted = [str(x) for x in logs if "立面墙带 mid=" in str(x) and "src=" in str(x)]
        self.assertTrue(accepted, msg=joined[:1500])
        import re
        lens = []
        for s in accepted:
            m = re.search(r"facade_len=([0-9.]+)", s)
            if m:
                lens.append(float(m.group(1)))
        self.assertTrue(lens, msg=joined[:1500])
        self.assertTrue(any(18.0 <= v <= 25.0 for v in lens), msg=joined[:1500])
        self.assertFalse(any(12.0 <= v <= 15.0 for v in lens), msg=joined[:1500])



    def test_wall_tubes_cap_packed_vertical_slab(self):
        """0.22 m 细管内的竖直填皮也要按格收到数万级，不能 70 万过厚。"""
        rng = np.random.default_rng(44)
        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 20.0, 7.8
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]], np.float64))
        a = rect[0]
        t = rect[1] - rect[0]
        t = t / float(np.linalg.norm(t))
        n = np.array([-t[1], t[0]], np.float64)
        if float(np.dot(rect.mean(0) - a, n)) < 0.0:
            n = -n
        # 沿四条墙的 0.20 m 竖直厚皮（下/中/上）约 9 万点
        slab = []
        ring = np.vstack([rect, rect[0]])
        for i in range(4):
            p, q = ring[i], ring[i + 1]
            ln = float(np.linalg.norm(q - p))
            n_edge = int(max(2000, 400 * ln))
            tangent = (q - p) / max(ln, 1e-6)
            normal = np.array([-tangent[1], tangent[0]], np.float64)
            for _ in range(n_edge):
                t0 = float(rng.uniform(0.0, 1.0))
                off = float(rng.uniform(-0.20, 0.20))
                xz = p + t0 * (q - p) + off * normal
                y = float(rng.choice((rng.uniform(0.4, 2.0),
                                      rng.uniform(3.2, 6.4),
                                      rng.uniform(7.2, 8.0))))
                slab.append([xz[0], y, xz[1]])
        fill = np.column_stack([
            rng.uniform(float(rect[:, 0].min()) - 2.0, float(rect[:, 0].max()) + 2.0, 60000),
            rng.uniform(3.2, 6.4, 60000),
            rng.uniform(float(rect[:, 1].min()) - 2.0, float(rect[:, 1].max()) + 2.0, 60000),
        ])
        pts = np.vstack([np.asarray(slab, np.float64), fill])
        gy, ey = 0.2, 8.2
        mid = lod._midheight_y_mask(pts, gy, ey)
        self.assertGreater(len(mid), 50000)
        tubes = lod._midheight_wall_tubes(pts, gy, ey, a, t, n, L, W)
        self.assertGreater(len(tubes), 400)
        self.assertLessEqual(len(tubes), 40000)

    def test_corridor_iter_keeps_later_pairs_after_first(self):
        """走廊迭代器在收下第一对后仍继续给出后续墙对，供真 L 后重试。"""
        rng = np.random.default_rng(43)
        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 20.0, 7.8
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]], np.float64))
        seed = lod._aabb_ring(rect)
        ring = np.vstack([rect, rect[0]])
        wall = []
        for i, n_edge in enumerate((900, 450, 900, 450)):
            a, b = ring[i], ring[i + 1]
            for _ in range(n_edge):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = a + t0 * (b - a) + rng.normal(0.0, 0.04, 2)
                for ylo, yhi in ((0.4, 2.0), (3.2, 6.4), (7.2, 8.0)):
                    wall.append([xz[0], float(rng.uniform(ylo, yhi)), xz[1]])
        wide = []
        wrect = np.array([[3.0, -2.0], [16.0, -2.0], [16.0, 10.0], [3.0, 10.0]], np.float64)
        wring = np.vstack([wrect, wrect[0]])
        for i, n_edge in enumerate((400, 280, 400, 280)):
            a, b = wring[i], wring[i + 1]
            for _ in range(n_edge):
                t0 = float(rng.uniform(0.0, 1.0))
                xz = a + t0 * (b - a) + rng.normal(0.0, 0.05, 2)
                wide.append([xz[0], float(rng.uniform(3.2, 6.4)), xz[1]])
        fill = np.column_stack([
            rng.uniform(float(seed[:, 0].min()) - 1.0, float(seed[:, 0].max()) + 1.0, 60000),
            rng.uniform(3.2, 6.4, 60000),
            rng.uniform(float(seed[:, 1].min()) - 1.0, float(seed[:, 1].max()) + 1.0, 60000),
        ])
        pts = np.vstack([np.asarray(wall, np.float64),
                         np.asarray(wide, np.float64), fill])
        gy, ey = 0.2, 8.2
        logs = []
        mids = list(lod._iter_supported_corridor_mids(
            pts, seed, gy, ey, log=logs.append))
        self.assertGreaterEqual(len(mids), 2, msg=" | ".join(str(x) for x in logs[:20]))
        self.assertTrue(all(len(m) >= 20 for m in mids))



    def test_fitter_uses_cached_rotated_pair_not_world_axis_envelope(self):
        """缓存的斜向墙对矩形必须被直接拟合，不能退成世界轴外包。

        山墙中间留门洞会把四边 min 占用拉到 0.50 以下，但仍应收下这对
        立面矩形，而不是放宽门限去接受 0° 包络。
        """
        rng = np.random.default_rng(47)
        theta = np.deg2rad(32.0)
        c, s = np.cos(theta), np.sin(theta)
        L, W = 20.0, 7.8
        origin = np.array([0.5 * L, 0.5 * W], np.float64)

        def to_world(xz):
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            d = xz - origin
            return np.column_stack([
                origin[0] + d[:, 0] * c - d[:, 1] * s,
                origin[1] + d[:, 0] * s + d[:, 1] * c,
            ])

        rect = to_world(np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]], np.float64))
        seed = lod._aabb_ring(rect)
        ring = np.vstack([rect, rect[0]])
        wall = []
        for i, n_edge in enumerate((900, 450, 900, 450)):
            a, b = ring[i], ring[i + 1]
            for _ in range(n_edge):
                t0 = float(rng.uniform(0.0, 1.0))
                # 一条短边上留门洞（中段 40% 无点）
                if i == 1 and 0.30 <= t0 <= 0.70:
                    continue
                xz = a + t0 * (b - a) + rng.normal(0.0, 0.04, 2)
                for ylo, yhi in ((0.4, 2.0), (3.2, 6.4), (7.2, 8.0)):
                    wall.append([xz[0], float(rng.uniform(ylo, yhi)), xz[1]])
        wall = np.asarray(wall, np.float64)
        gy, ey = 0.2, 8.2
        logs = []
        fit = lod._fit_wall_supported_rectangle(
            seed, wall, gy, ey, log=logs.append)
        joined = " | ".join(str(x) for x in logs)
        self.assertIsNotNone(fit, msg=joined[-1500:])
        self.assertLessEqual(len(fit), 4)
        th = lod._dominant_edge_angle(fit)

        def ad(a, b):
            d = abs(a - b) % np.pi
            return min(d, np.pi - d)

        self.assertTrue(
            ad(th, theta) < np.deg2rad(12.0) or ad(th, theta + 0.5 * np.pi) < np.deg2rad(12.0),
            msg=f"fit theta={np.degrees(th):.1f} not near 32; " + joined[-1500:])
        self.assertFalse(
            ad(th, 0.0) < np.deg2rad(8.0),
            msg=f"fit collapsed to world axis {np.degrees(th):.1f}; " + joined[-1500:])
        loc = lod._world_to_local(np.asarray(fit, np.float64), th,
                                  np.asarray(fit, np.float64).mean(0))
        short = min(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        longv = max(float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1])))
        self.assertGreater(short, 6.2)
        self.assertLess(short, 9.5)
        self.assertGreater(longv, 17.0)
        self.assertLess(longv, 23.0)
        self.assertTrue(any("墙对矩形 theta=" in str(x) for x in logs), msg=joined[:1200])


def _wall_band(edge0, edge1, y0, y1, n, rng, *, skip=None, jitter=0.03):
    """沿一段墙撒立面点；skip=(t0, t1) 可留出门洞/缺口。"""
    a = np.asarray(edge0, np.float64)
    b = np.asarray(edge1, np.float64)
    d = b - a
    ln = float(np.linalg.norm(d))
    if ln < 1e-6:
        return np.zeros((0, 3), np.float64)
    u = d / ln
    out = []
    for _ in range(int(n)):
        t = float(rng.uniform(0.0, 1.0))
        if skip is not None and skip[0] <= t <= skip[1]:
            continue
        p = a + t * ln * u
        out.append([float(p[0]) + float(rng.normal(0, jitter)),
                    float(rng.uniform(y0, y1)),
                    float(p[1]) + float(rng.normal(0, jitter))])
    return np.asarray(out, np.float64) if out else np.zeros((0, 3), np.float64)


def _ring_walls(edges, y0, y1, n, rng):
    """edges: [(x0, z0, x1, z1), ...] 每段墙撒点。"""
    chunks = [_wall_band((x0, z0), (x1, z1), y0, y1, n, rng) for x0, z0, x1, z1 in edges]
    return np.vstack([c for c in chunks if len(c)]) if chunks else np.zeros((0, 3), np.float64)


class LodSupportedStepTests(unittest.TestCase):
    """有立面支撑的台阶保留；无支撑锯齿仍合并；山墙门洞不当浅门廊。"""

    GY = 0.0
    EY = 6.8

    @contextlib.contextmanager
    def _no_rect_fit(self):
        """只测台阶/凸出收口：临时关掉墙对矩形拟合（另一条独立路径）。"""
        keeps = {}
        for name in ("_wall_line_rect", "_fit_wall_supported_rectangle",
                     "_core_width_in_frame"):
            keeps[name] = getattr(lod, name)
            setattr(lod, name, lambda *a, **k: None)
        try:
            yield
        finally:
            for name, fn in keeps.items():
                setattr(lod, name, fn)

    def test_facade_support_rejects_slope_but_keeps_wall(self):
        rng = np.random.default_rng(101)
        # 30% 边坡：一条沿 z 的线上，点的高度随 z 线性抬高
        # 沿向占用可以很高，但去趋势后的纵向跨度≈0，不能算立面
        n = 12000
        x = rng.uniform(-9.0, 9.0, n)
        z = rng.uniform(-9.5, 9.5, n)
        y = 0.30 * z + rng.normal(0, 0.10, n)
        slope = np.column_stack([x, y, z])
        occ, spread = lod._facade_support(slope, (0.0, -9.0), (0.0, 9.0),
                                          self.GY, self.EY)
        self.assertGreater(occ, 0.80)
        self.assertLess(spread, 0.35, msg=f"slope spread={spread}")
        self.assertFalse(lod._is_facade(slope, (0.0, -9.0), (0.0, 9.0),
                                        self.GY, self.EY))
        # 同一位置换成到檐口的墙：沿向满 + 去趋势纵向跨度接近层高
        wall = _wall_band((0.0, -9.0), (0.0, 9.0), 0.2, self.EY, 6000, rng)
        self.assertTrue(lod._is_facade(wall, (0.0, -9.0), (0.0, 9.0),
                                       self.GY, self.EY))

    def test_supported_step_kept_by_collapse(self):
        rng = np.random.default_rng(102)
        # 一条长墙中间 1.2 m 错位，两段墙都有到檐口的立面
        poly = np.array([
            [0, 0], [10, 0], [10, 1.2], [22, 1.2], [22, 8], [0, 8],
        ], np.float64)
        walls = _ring_walls([
            (0, 0, 10, 0), (10, 0, 10, 1.2), (10, 1.2, 22, 1.2),
            (22, 1.2, 22, 8), (22, 8, 0, 8), (0, 8, 0, 0),
        ], 0.2, self.EY, 900, rng)
        out = lod._collapse_axis_stairs(poly, min_step=1.6, wall_pts=walls,
                                        ground_y=self.GY, eaves_y=self.EY)
        self.assertGreaterEqual(len(out), 6,
                                msg="supported 1.2 m step must survive")
        self.assertAlmostEqual(lod._poly_area(out), lod._poly_area(poly), delta=2.0)
        # 无立面点时维持原合并行为
        flat = lod._collapse_axis_stairs(poly, min_step=1.6)
        self.assertLessEqual(len(flat), 5)

    def test_supported_one_meter_bump_kept_by_clean(self):
        rng = np.random.default_rng(103)
        # 主楼 0..20 x 0..8，北侧中段 1.15 m 深凸出（宽 5 m）
        poly = np.array([
            [0, 0], [20, 0], [20, 8], [12.5, 8], [12.5, 9.15],
            [7.5, 9.15], [7.5, 8], [0, 8],
        ], np.float64)
        walls = _ring_walls([
            (0, 0, 20, 0), (20, 0, 20, 8), (20, 8, 12.5, 8),
            (12.5, 8, 12.5, 9.15), (12.5, 9.15, 7.5, 9.15),
            (7.5, 9.15, 7.5, 8), (7.5, 8, 0, 8), (0, 8, 0, 0),
        ], 0.2, self.EY, 700, rng)
        with self._no_rect_fit():
            out = lod._clean_ortho_footprint(
                poly, min_step=1.6, min_width=1.15, wall_pts=walls,
                ground_y=self.GY, eaves_y=self.EY)
        area = lod._poly_area(out)
        self.assertGreaterEqual(len(out), 8, msg=f"bump lost: {out.tolist()}")
        self.assertGreater(float(np.max(out[:, 1])), 8.9, msg="bump top lost")
        self.assertGreater(area, lod._poly_area(poly) - 4.0)
        # 同一多边形但没有那三面墙：凸出无支撑，应被合并
        walls_no_bump = _ring_walls([
            (0, 0, 20, 0), (20, 0, 20, 8), (20, 8, 0, 8), (0, 8, 0, 0),
        ], 0.2, self.EY, 900, rng)
        with self._no_rect_fit():
            out2 = lod._clean_ortho_footprint(
                poly, min_step=1.6, min_width=1.15, wall_pts=walls_no_bump,
                ground_y=self.GY, eaves_y=self.EY)
        self.assertLessEqual(len(out2), 6)
        self.assertLess(float(np.max(out2[:, 1])), 8.4)

    def test_gable_short_wall_with_door_not_dropped(self):
        rng = np.random.default_rng(104)
        # 主楼 0..16 x 0..8（到檐口），西侧再接一段 3.2 m 深、6.5 m 宽的翼，
        # 翼的西短墙中间有门洞和门头；北侧多出一块无墙的坡地包络。
        poly = np.array([
            [-3.2, 0], [16, 0], [16, 9], [0, 9], [0, 6.5], [-3.2, 6.5],
        ], np.float64)
        walls = _ring_walls([
            (-3.2, 0, 16, 0), (16, 0, 16, 8), (16, 8, 0, 8),
            (0, 6.5, 0, 8),
        ], 0.2, self.EY, 900, rng)
        # 西翼：南墙、北墙、西短墙（中间留门洞）都到檐口
        walls = np.vstack([
            walls,
            _wall_band((-3.2, 6.5), (0, 6.5), 0.2, self.EY, 400, rng),
            _wall_band((-3.2, 0.0), (-3.2, 6.5), 0.2, self.EY, 900, rng,
                       skip=(0.36, 0.62)),
        ])
        # 门头：门洞前方一小块 2F 高门楣点
        head = _wall_band((-3.9, 2.3), (-3.9, 4.2), 5.4, self.EY, 200, rng)
        walls = np.vstack([walls, head])
        with self._no_rect_fit():
            out = lod._clean_ortho_footprint(
                poly, min_step=1.6, min_width=1.15, wall_pts=walls,
                ground_y=self.GY, eaves_y=self.EY)
        self.assertLess(float(np.min(out[:, 0])), -2.0,
                        msg=f"west wing cut: {out.tolist()}")
        # 北侧那圈无墙坡地应被收掉
        self.assertLess(float(np.max(out[:, 1])), 8.6)
        self.assertGreater(lod._poly_area(out), 130.0)

    def test_single_storey_porch_still_dropped(self):
        rng = np.random.default_rng(105)
        # 2F 主体 0..16 x 0..8；西侧贴墙单层雨棚 x -1.8..0, z 1..6（檐口 2.6）
        poly = np.array([
            [-1.8, 1.0], [0, 1.0], [0, 0], [16, 0], [16, 8], [0, 8],
            [0, 6.0], [-1.8, 6.0],
        ], np.float64)
        walls = _ring_walls([
            (0, 0, 16, 0), (16, 0, 16, 8), (16, 8, 0, 8), (0, 8, 0, 0),
        ], 0.2, self.EY, 1200, rng)
        # 雨棚只到半层多高 + 低屋面板，没有上层墙面
        walls = np.vstack([
            walls,
            _ring_walls([
                (-1.8, 1.0, -1.8, 6.0), (-1.8, 1.0, 0, 1.0),
                (-1.8, 6.0, 0, 6.0),
            ], 0.15, 2.2, 400, rng),
        ])
        with self._no_rect_fit():
            out = lod._clean_ortho_footprint(
                poly, min_step=1.6, min_width=1.15, wall_pts=walls,
                ground_y=self.GY, eaves_y=self.EY)
        self.assertGreater(float(np.min(out[:, 0])), -0.75,
                           msg=f"porch not dropped: {out.tolist()}")
        self.assertLess(lod._poly_area(out), 140.0)

    def test_supported_l_kept_unsupported_notch_filled(self):
        rng = np.random.default_rng(106)
        lpoly = np.array([
            [0, 0], [12, 0], [12, 5], [5, 5], [5, 8], [0, 8],
        ], np.float64)
        edges = [(0, 0, 12, 0), (12, 0, 12, 5), (12, 5, 5, 5),
                 (5, 5, 5, 8), (5, 8, 0, 8), (0, 8, 0, 0)]
        walls = _ring_walls(edges, 0.2, self.EY, 700, rng)
        with self._no_rect_fit():
            out = lod._clean_ortho_footprint(
                lpoly, min_step=1.6, min_width=1.15, wall_pts=walls,
                ground_y=self.GY, eaves_y=self.EY)
        self.assertGreaterEqual(len(out), 6, msg="supported L must stay L")
        # 只在外接矩形四边有墙：L 的内凹无支撑，应被收掉
        rect_walls = _ring_walls([
            (0, 0, 12, 0), (12, 0, 12, 8), (12, 8, 0, 8), (0, 8, 0, 0),
        ], 0.2, self.EY, 900, rng)
        with self._no_rect_fit():
            out2 = lod._clean_ortho_footprint(
                lpoly, min_step=1.6, min_width=1.15, wall_pts=rect_walls,
                ground_y=self.GY, eaves_y=self.EY)
        self.assertLessEqual(len(out2), 6)
        from recon.lod_buildings import _point_in_poly
        self.assertTrue(bool(_point_in_poly(np.array([[8.5, 6.5]]), out2)[0]))


class LodOuterTrimTests(unittest.TestCase):
    """无支撑外扩按边收到墙线：台地/灌木条带、室内填实、保留有支撑凸出。"""

    GY = 0.0
    EY = 6.8

    def _roof_slab(self, x0, x1, z0, z1, y, n, rng):
        xs = rng.uniform(x0, x1, n)
        zs = rng.uniform(z0, z1, n)
        ys = np.full(n, y) + rng.normal(0, 0.03, n)
        return np.column_stack([xs, ys, zs])

    def _walls(self, x0, x1, z0, z1, n, rng):
        return _ring_walls([
            (x0, z0, x1, z0), (x1, z0, x1, z1),
            (x1, z1, x0, z1), (x0, z1, x0, z0),
        ], 0.2, self.EY, n, rng)

    def test_roof_level_terrace_outside_wall_trimmed(self):
        """主体外侧有一条与檐口同高的台地：外扩要收到墙/屋面，凸出要保住。"""
        rng = np.random.default_rng(201)
        walls = self._walls(0, 12, 0, 8, 900, rng)
        roof = [self._roof_slab(0.1, 11.9, 0.1, 7.9, self.EY, 500, rng),
                self._roof_slab(-0.2, 12.2, 0.0, 8.2, self.EY, 400, rng)]
        # 北侧中段 1.2 m 凸出：三面到檐口的墙 + 自己的屋面
        bump = [self._walls(4.0, 9.0, 8.0, 9.2, 500, rng),
                self._roof_slab(4.0, 9.0, 8.0, 9.2, self.EY, 260, rng)]
        # 与檐口同高的台地/灌木条带：只有一层水平点，没有任何竖墙
        terrace = [self._roof_slab(-1.0, 13.0, 9.6, 14.0, self.EY - 0.05, 2200, rng),
                   self._roof_slab(-1.0, 13.0, 9.6, 14.0, 0.10, 1400, rng)]
        pts = np.vstack([walls] + list(roof) + list(bump) + list(terrace))
        mask = np.array([[0, 0], [12, 0], [12, 14], [0, 14]], np.float64)
        out = lod._trim_expansion_to_wall_staircase(mask, pts, self.GY, self.EY)
        area0 = lod._poly_area(mask)
        self.assertLess(lod._poly_area(out), area0 * 0.72,
                        msg=f"terrace not trimmed: {lod._poly_area(out):.1f}")
        self.assertLess(float(np.max(out[:, 1])), 10.5,
                        msg=f"zmax still {np.max(out[:, 1]):.2f}")
        # 凸出（x 4..9, z 8..9.2）仍在足迹内
        from recon.lod_buildings import _point_in_poly
        self.assertTrue(bool(_point_in_poly(np.array([[6.5, 9.05]]), out)[0]),
                        msg=f"bump cut: {out.tolist()}")

    def test_filled_interior_line_not_wall(self):
        """室内填实的点云：足迹内「线附近有点」不能单独把边撑在外面。"""
        rng = np.random.default_rng(202)
        walls = self._walls(0, 12, 0, 8, 900, rng)
        roof = self._roof_slab(0.1, 11.9, 0.1, 7.9, self.EY, 700, rng)
        # 室内体积点（各高度都填满）
        n_in = 4000
        interior = np.column_stack([
            rng.uniform(0.4, 11.6, n_in),
            rng.uniform(0.4, 6.6, n_in),
            rng.uniform(0.4, 7.6, n_in),
        ])
        pts = np.vstack([walls, roof, interior])
        # 掩膜在墙外多出 1 m 无点条带
        mask = np.array([[0, 0], [12, 0], [12, 9.0], [0, 9.0]], np.float64)
        out = lod._trim_expansion_to_wall_staircase(mask, pts, self.GY, self.EY)
        self.assertLess(float(np.max(out[:, 1])), 8.5,
                        msg=f"outer strip kept: {out.tolist()}")
        self.assertGreater(lod._poly_area(out), 80.0)
        self.assertLess(lod._poly_area(out), 106.0)

    def test_trim_keeps_supported_steps(self):
        """南侧两级退台都有到檐口立面：收口后台阶仍在。"""
        rng = np.random.default_rng(203)
        # 南侧两级：z=-2.5（x 0..6）与 z=-3.8（x 6..12）
        poly = np.array([
            [0, -2.5], [6, -2.5], [6, -3.8], [12, -3.8],
            [12, 8.0], [0, 8.0],
        ], np.float64)
        walls = np.vstack([
            _ring_walls([(0, -2.5, 6, -2.5), (6, -2.5, 6, -3.8),
                         (6, -3.8, 12, -3.8), (12, -3.8, 12, 8.0),
                         (12, 8.0, 0, 8.0), (0, 8.0, 0, -2.5)],
                        0.2, self.EY, 800, rng),
        ])
        roof = self._roof_slab(0.1, 11.9, -3.7, 7.9, self.EY, 900, rng)
        pts = np.vstack([walls, roof])
        out = lod._trim_expansion_to_wall_staircase(poly, pts, self.GY, self.EY)
        # 收口不应把退台抹平：zmin 仍在 -3.8 附近，且面积变化很小
        self.assertLess(float(np.min(out[:, 1])), -3.4,
                        msg=f"step flattened: {out.tolist()}")
        self.assertAlmostEqual(lod._poly_area(out), lod._poly_area(poly), delta=8.0)


class LodRoofStyleTests(unittest.TestCase):
    """浅反向坡不能压过平屋面；真双坡仍是 gable。"""

    @staticmethod
    def _pl(tilt_deg, gx, gz):
        a = np.radians(float(tilt_deg))
        n = np.array([np.sin(a) * gx, np.cos(a), np.sin(a) * gz], np.float64)
        return n, -1.0

    def test_shallow_pair_minority_stays_flat(self):
        planes = [
            (np.array([0.0, 1.0, 0.0]), -6.0),          # 主屋面 0°
            self._pl(6.0, 0.0, 1.0),                    # 北侧浅坡
            self._pl(8.0, 0.0, -1.0),                   # 南侧浅坡（反向）
        ]
        w = [0.86, 0.07, 0.07]
        self.assertEqual(lod._roof_style(planes, weights=w), "flat")
        # 没有份额信息时保持原判据行为（浅反向坡也算 gable）
        self.assertEqual(lod._roof_style(planes), "gable")

    def test_clear_gable_stays_gable(self):
        planes = [self._pl(22.0, 0.0, 1.0), self._pl(22.0, 0.0, -1.0)]
        self.assertEqual(lod._roof_style(planes, weights=[0.48, 0.52]), "gable")
        self.assertEqual(lod._roof_style(planes, loose=True), "gable")

    def test_single_slope_is_shed(self):
        planes = [self._pl(15.0, 0.0, 1.0)]
        self.assertEqual(lod._roof_style(planes, weights=[1.0]), "shed")

    def test_level_deck_uses_spatial_support_over_dense_edge(self):
        poly = np.array([[0, 0], [16, 0], [16, 10], [0, 10]], float)
        x, z = np.meshgrid(np.arange(16) + 0.5, np.arange(10) + 0.5)
        deck = np.repeat(np.column_stack((x.ravel(), np.full(x.size, 6.0),
                                          z.ravel())), 12, axis=0)
        edge = np.repeat([[0.05, 6.7, 1.0]], 3000, axis=0)
        planes = [self._pl(0.0, 0.0, 1.0), self._pl(18.0, 1.0, 0.0)]
        result = lod._supported_level_roof(planes, np.vstack((deck, edge)), poly)
        self.assertAlmostEqual(result[0][1], -6.0)

        shallow = [self._pl(1.3, 1.0, 0.0)]
        self.assertAlmostEqual(lod._supported_level_roof(shallow, deck, poly)[0][1], -6.0)
        inclined = deck.copy()
        inclined[:, 1] += np.tan(np.deg2rad(1.3)) * inclined[:, 0]
        self.assertIsNone(lod._supported_level_roof(shallow, inclined, poly))

        deck[:, 1] += 0.14 * (5.0 - np.abs(deck[:, 2] - 5.0))
        self.assertIsNone(lod._supported_level_roof(planes, deck, poly))

    def test_narrow_gap_annex_requires_pitch_evidence(self):
        host_poly = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], float)
        annex_poly = host_poly * [0.4, 1.0] + [10.9, 0.0]
        host = lod.Building(footprint_xz=host_poly, ground_y=0.0, eaves_y=6.0)
        x, z = np.meshgrid(np.linspace(10.95, 14.85, 50),
                           np.linspace(0.10, 7.90, 50))
        for slope, kind in ((0.0, "building"), (0.18, "shed")):
            y = 3.0 + slope * (2.0 - np.abs(x - 12.9))
            pts = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
            annex = lod.Building(footprint_xz=annex_poly.copy(),
                                 ground_y=0.0, eaves_y=3.0)
            lod._classify_and_clip_sheds([host, annex], pts)
            self.assertEqual(annex.kind, kind)
            if kind == "shed":
                self.assertEqual(annex.roof_style, "gable")
        short_host = lod.Building(footprint_xz=host_poly * [1.0, 0.2],
                                   ground_y=0.0, eaves_y=6.0)
        annex = lod.Building(footprint_xz=annex_poly.copy(),
                             ground_y=0.0, eaves_y=3.0)
        lod._classify_and_clip_sheds([short_host, annex], pts)
        self.assertEqual((annex.kind, annex.roof_style), ("shed", "gable"))

    def test_shed_refit_checks_for_ridge_after_preliminary_single_plane(self):
        poly = np.array([[0, 0], [4, 0], [4, 10], [0, 10]], float)
        x, z = np.meshgrid(np.linspace(0.05, 3.95, 65),
                           np.linspace(0.05, 9.95, 85))
        roof = 3.0 + 0.14 * (2.0 - np.abs(x - 2.0))
        cloud = np.column_stack((x.ravel(), roof.ravel(), z.ravel()))
        normal = np.array([0.0, 1.0, -0.055])
        initial = [(normal / np.linalg.norm(normal), -3.0 / np.linalg.norm(normal))]
        planes = lod._fit_shed_roof_planes(cloud, poly, initial, eaves_y=3.0)
        self.assertEqual(lod._roof_style(planes, loose=True), "gable")

        cloud[:, 1] = 3.0 + 0.055 * cloud[:, 2]
        planes = lod._fit_shed_roof_planes(cloud, poly, initial, eaves_y=3.0)
        self.assertEqual(len(planes), 1)
        np.testing.assert_allclose(planes[0][0], initial[0][0])


class LodDeckTierTests(unittest.TestCase):
    """按屋面高度分层：只用主体屋面板那一档的断崖定线。"""

    GY = 0.0
    EY = 6.8

    def _walls(self, x0, x1, z0, z1, n, rng):
        return _ring_walls([
            (x0, z0, x1, z0), (x1, z0, x1, z1),
            (x1, z1, x0, z1), (x0, z1, x0, z0),
        ], 0.2, self.EY, n, rng)

    def _slab(self, x0, x1, z0, z1, y, n, rng):
        xs = rng.uniform(x0, x1, n)
        zs = rng.uniform(z0, z1, n)
        ys = np.full(n, y) + rng.normal(0, 0.03, n)
        return np.column_stack([xs, ys, zs])

    def _interior(self, x0, x1, z0, z1, y0, y1, n, rng):
        """室内填实：让「往里 0.9 m 有墙或楼层中段材料」成立。"""
        return np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n),
                                rng.uniform(z0, z1, n)])

    def test_outer_deck_at_other_height_ignored(self):
        """外侧有一块更低的附属屋面（z 8..11），主体屋面板边沿在 z=8。

        定线要落在主体屋面板那道断崖上，不能被更外侧那块不同高度的屋面带出去。
        """
        rng = np.random.default_rng(401)
        walls = self._walls(0, 20, 0, 8, 900, rng)
        main_deck = self._slab(0.1, 19.9, 0.1, 7.9, self.EY, 6000, rng)
        inner = self._interior(0.5, 19.5, 0.5, 7.5, self.GY + 0.3, self.EY - 0.5,
                               12000, rng)
        # 更低的附属屋面：与檐口不同高，铺满外扩那一圈
        low_deck = self._slab(-0.5, 20.5, 8.2, 11.0, self.EY - 1.6, 1800, rng)
        pts = np.vstack([walls, main_deck, inner, low_deck])
        mask = np.array([[0, 0], [20, 0], [20, 11], [0, 11]], np.float64)
        out = lod._trim_expansion_to_wall_staircase(mask, pts, self.GY, self.EY)
        self.assertLess(float(np.max(out[:, 1])), 8.6,
                        msg=f"outer low deck held the edge: {out.tolist()}")
        self.assertGreater(lod._poly_area(out), 140.0)

    def test_bump_and_main_wall_stay_two_levels(self):
        """主墙 z=8 + 中段 1.15 m 有支撑凸出：0.30 m 量化后仍是两级。"""
        from recon.lod_buildings import _point_in_poly
        rng = np.random.default_rng(403)
        walls = self._walls(0, 20, 0, 8, 900, rng)
        bump = [
            _wall_band((8.0, 8.0), (13.0, 8.0), 0.2, self.EY, 260, rng),
            _wall_band((8.0, 8.0), (8.0, 9.15), 0.2, self.EY, 200, rng),
            _wall_band((13.0, 8.0), (13.0, 9.15), 0.2, self.EY, 200, rng),
            _wall_band((8.0, 9.15), (13.0, 9.15), 0.2, self.EY, 260, rng),
        ]
        main_deck = self._slab(0.1, 19.9, 0.1, 7.9, self.EY, 6000, rng)
        bump_deck = self._slab(8.1, 12.9, 8.1, 9.05, self.EY, 400, rng)
        inner = self._interior(0.5, 19.5, 0.5, 7.5, self.GY + 0.3, self.EY - 0.5,
                               12000, rng)
        inner_b = self._interior(8.3, 12.7, 8.1, 9.0, self.GY + 0.3, self.EY - 0.5,
                                 1500, rng)
        pts = np.vstack([walls] + bump + [main_deck, bump_deck, inner, inner_b])
        mask = np.array([[0, 0], [20, 0], [20, 8], [13, 8], [13, 9.15],
                         [8, 9.15], [8, 8], [0, 8]], np.float64)
        out = lod._trim_expansion_to_wall_staircase(mask, pts, self.GY, self.EY)
        zmax = float(np.max(out[:, 1]))
        self.assertGreater(zmax, 8.5, msg=f"bump lost: {out.tolist()}")
        # 主墙段（凸出之外）仍在 z=8：凸出中点在里面，主墙外侧点在足迹外
        self.assertTrue(bool(_point_in_poly(np.array([[10.5, 8.6]]), out)[0]),
                        msg=f"bump cut: {out.tolist()}")
        self.assertFalse(bool(_point_in_poly(np.array([[3.0, 8.3]]), out)[0]),
                         msg=f"main wall moved out: {out.tolist()}")
        self.assertGreaterEqual(zmax - 7.9, 0.75)


class LodEdgePullTests(unittest.TestCase):
    """屋面板外沿（含挑檐）整边收到托住它的墙线；有支撑凸出不会被并级。"""

    GY = 0.0
    EY = 6.8

    @staticmethod
    def _rings(edges, n, rng):
        return _ring_walls(edges, 0.2, LodEdgePullTests.EY, n, rng)

    @staticmethod
    def _north_at(poly, x):
        """竖向线 x=const 穿到的水平边里最靠北的 z（正交多边形）。"""
        best = -1e9
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            if abs(float(a[1]) - float(b[1])) > 1e-9:
                continue
            lo, hi = min(a[0], b[0]), max(a[0], b[0])
            if lo - 1e-6 <= x <= hi + 1e-6:
                best = max(best, float(a[1]))
        return float(best)

    def test_deck_overhang_pulled_to_wall(self):
        """挑檐 0.7 m：有墙的三条边收到墙线，没有墙的那条边不动。"""
        rng = np.random.default_rng(501)
        # 东侧敞开（没有墙）：那条边量不到墙，必须保持原位
        walls = self._rings([
            (0, 0, 20, 0), (0, 8, 0, 0), (20, 8, 0, 8),
        ], 900, rng)
        deck = np.array([[-0.7, -0.7], [20.7, -0.7],
                         [20.7, 8.7], [-0.7, 8.7]], np.float64)
        area0 = lod._poly_area(deck)
        out = lod._pull_edges_to_wall(deck, walls, self.GY, self.EY)
        self.assertTrue(lod._is_ortho_polygon(out), msg=f"not ortho: {out.tolist()}")
        self.assertEqual(len(out), 4, msg=f"rect broke: {out.tolist()}")
        # 西/南/北约 0.7 m 挑檐被收掉，落在墙线上（容差 0.25 m）
        moved = {
            "west": float(out[:, 0].min() - np.min(deck[:, 0])),
            "south": float(out[:, 1].min() - np.min(deck[:, 1])),
            "north": float(np.max(deck[:, 1]) - out[:, 1].max()),
        }
        for k, d in moved.items():
            self.assertGreater(d, 0.35, msg=f"{k} not pulled: {out.tolist()}")
            self.assertLess(d, 0.95, msg=f"{k} over-pulled: {out.tolist()}")
        self.assertAlmostEqual(float(out[:, 0].min()), 0.0, delta=0.25)
        self.assertAlmostEqual(float(out[:, 1].min()), 0.0, delta=0.25)
        self.assertAlmostEqual(float(out[:, 1].max()), 8.0, delta=0.25)
        # 没墙的东边：原样保留
        self.assertAlmostEqual(float(out[:, 0].max()), 20.7, delta=0.05)
        # 面积只按挑檐收，不会被收到墙里
        self.assertLess(lod._poly_area(out), area0 * 0.92)
        self.assertGreater(lod._poly_area(out), area0 * 0.70)

    def test_supported_bump_keeps_two_levels_after_pull(self):
        """主墙 + 1.15 m 有支撑凸出：整边内收之后仍是两级，不并成一级。"""
        from recon.lod_buildings import _point_in_poly
        rng = np.random.default_rng(502)
        # 主墙 z=8（x 0..20），中段 x 8..13 向北凸出 1.15 m 到 z=9.15
        walls = self._rings([
            (0, 0, 20, 0), (20, 0, 20, 8), (20, 8, 13, 8),
            (13, 8, 13, 9.15), (13, 9.15, 8, 9.15),
            (8, 9.15, 8, 8), (8, 8, 0, 8), (0, 8, 0, 0),
        ], 520, rng)
        # 输入是屋面板外沿：四周挑檐 0.6 m，凸出的三面也各有 0.6 m 挑檐
        deck = np.array([
            [-0.6, -0.6], [20.6, -0.6], [20.6, 8.6], [13.6, 8.6],
            [13.6, 9.75], [7.4, 9.75], [7.4, 8.6], [-0.6, 8.6],
        ], np.float64)
        out = lod._pull_edges_to_wall(deck, walls, self.GY, self.EY)
        self.assertTrue(lod._is_ortho_polygon(out), msg=f"not ortho: {out.tolist()}")
        zmax = float(np.max(out[:, 1]))
        self.assertGreater(zmax, 8.85, msg=f"bump front not kept: {out.tolist()}")
        # 主墙段（凸出之外，x<7）仍在 z≈8；凸出内部点在足迹里，主墙外侧点在外面
        self.assertAlmostEqual(self._north_at(out, 3.0), 8.0, delta=0.25)
        self.assertTrue(bool(_point_in_poly(np.array([[10.5, 8.7]]), out)[0]),
                        msg=f"bump lost: {out.tolist()}")
        self.assertFalse(bool(_point_in_poly(np.array([[3.0, 8.5]]), out)[0]),
                         msg=f"main wall pushed out: {out.tolist()}")
        # 内收之后不许再并级：两级之间的错位（1.15 m）仍在
        kept = lod._collapse_axis_stairs(
            out, min_step=1.6, wall_pts=walls,
            ground_y=self.GY, eaves_y=self.EY)
        self.assertGreaterEqual(len(kept), 8,
                                msg=f"two levels merged: {kept.tolist()}")
        self.assertAlmostEqual(float(np.max(kept[:, 1])), zmax, delta=0.05)
        self.assertAlmostEqual(self._north_at(kept, 3.0), 8.0, delta=0.25)


class LodRoofHoleFallbackTests(unittest.TestCase):
    """带孔三角化失败时仍要落下封闭屋面板（不能整块跳过、也不能挖穿天井）。"""

    @staticmethod
    def _flat_building(holes):
        return lod.Building(
            footprint_xz=np.array([[0, 0], [12, 0], [12, 8], [0, 8]], np.float64),
            holes_xz=list(holes), ground_y=0.0, eaves_y=6.0,
            roof_planes=[(np.array([0.0, 1.0, 0.0]), -6.0)], roof_y_max=6.0,
            roof_style="flat", has_eaves=True, eaves_overhang_m=0.28,
            has_parapet=True, parapet_height_m=0.45, parapet_thickness_m=0.25)

    @staticmethod
    def _roof_stats(V, F, types):
        """屋面三角的面积和法线朝上程度。"""
        idx = [k for k, t in enumerate(types) if t == "roof"]
        if not idx:
            return 0.0, 0.0, 0
        areas, nys = [], []
        for k in idx:
            f = F[k]
            a, b, c = V[f[0]], V[f[1]], V[f[2]]
            n = np.cross(b - a, c - a)
            areas.append(0.5 * float(np.linalg.norm(n)))
            nys.append(float(n[1] / (np.linalg.norm(n) + 1e-12)))
        return float(sum(areas)), float(np.mean(nys)), len(idx)

    def test_holed_triangulation_failure_still_caps_roof(self):
        """带孔三角化失败时 → 按无孔外环落下封闭屋面板（不跳过、不挖天井）。

        真实的失败形态（凹外环 + 落在环外的残留内孔）很难用简单形状复现，
        这里只把「带孔那一次」三角化打成失败，其余仍走真实实现。
        """
        hole = np.array([[4.0, 3.0], [6.0, 3.0], [6.0, 5.0], [4.0, 5.0]], np.float64)
        b = self._flat_building([hole])
        orig = lod.triangulate_polygon
        calls = []

        def fake(outer, holes=None):
            calls.append(len(holes or []))
            return [] if holes else orig(outer, [])

        lod.triangulate_polygon = fake
        try:
            V, F, N, types = lod.build_mesh_from_buildings([b])
        finally:
            lod.triangulate_polygon = orig
        self.assertTrue(calls and calls[0] >= 1, msg="没有走过带孔三角化")
        self.assertIn(0, calls, msg="带孔失败后没有退回无孔三角化")
        area, ny, nface = self._roof_stats(V, F, types)
        fp = lod._poly_area(b.footprint_xz)
        self.assertGreater(nface, 0, msg="整块屋面板被跳过（没有 roof 面）")
        # 屋面应盖住整圈出挑：面积不小于足迹本身（即没有把孔挖成天井）
        self.assertGreater(area, fp, msg=f"屋面被挖空 area={area:.1f} fp={fp:.1f}")
        self.assertLess(area, fp * 1.20, msg=f"屋面超出出挑太多 area={area:.1f}")
        self.assertGreater(ny, 0.90, msg=f"屋面法线没朝上 ny={ny:.2f}")
        # 足迹中心必须落在某个屋面三角里（俯视能封住）
        cx, cz = 6.0, 4.0
        covered = False
        for k, t in enumerate(types):
            if t != "roof":
                continue
            f = F[k]
            a, bb, c = V[f[0]], V[f[1]], V[f[2]]
            d1 = (bb[0]-a[0])*(cz-a[2]) - (bb[2]-a[2])*(cx-a[0])
            d2 = (c[0]-bb[0])*(cz-bb[2]) - (c[2]-bb[2])*(cx-bb[0])
            d3 = (a[0]-c[0])*(cz-c[2]) - (a[2]-c[2])*(cx-c[0])
            if (d1 >= -1e-9 and d2 >= -1e-9 and d3 >= -1e-9) or (
                    d1 <= 1e-9 and d2 <= 1e-9 and d3 <= 1e-9):
                covered = True
                break
        self.assertTrue(covered, msg="足迹中心上方没有屋面（俯视会看穿）")

    def test_inside_hole_still_drilled(self):
        """足迹内部的正常内孔仍然要挖掉，不能因为上面那条回退就一律封住。"""
        hole = np.array([[4.0, 3.0], [6.0, 3.0], [6.0, 5.0], [4.0, 5.0]], np.float64)
        b = self._flat_building([hole])
        V, F, N, types = lod.build_mesh_from_buildings([b])
        area, ny, nface = self._roof_stats(V, F, types)
        fp = lod._poly_area(b.footprint_xz)
        self.assertGreater(nface, 0)
        self.assertGreater(ny, 0.90)
        # 内孔 4 m² 应被挖掉：面积明显小于「足迹 + 出挑」
        self.assertLess(area, fp * 1.10, msg=f"孔被填死了 area={area:.1f}")
        self.assertGreater(area, fp - 8.0, msg=f"挖过头 area={area:.1f}")


class LodHolePruneTests(unittest.TestCase):
    """足迹收小后，落到最终足迹外的内孔必须被丢掉；真内孔照旧保留。"""

    @staticmethod
    def _b(fp, holes):
        return lod.Building(
            footprint_xz=np.asarray(fp, np.float64), ground_y=0.0, eaves_y=6.0,
            holes_xz=[np.asarray(h, np.float64) for h in holes])

    def test_hole_outside_final_footprint_dropped(self):
        """孔是大环上挑出来的、足迹按墙线收到 z<=8 之后整个落在外面。"""
        b = self._b([[0, 0], [30, 0], [30, 8], [0, 8]],
                    [[[10.0, 10.0], [12.0, 10.0], [12.0, 12.0], [10.0, 12.0]]])
        logs = []
        lod._prune_holes_outside_footprint([b], log=logs.append)
        self.assertEqual(len(b.holes_xz), 0, msg=f"外置孔没丢掉: {b.holes_xz}")
        self.assertTrue(any("残留内孔" in str(x) for x in logs),
                        msg=f"没走筛孔分支: {logs}")

    def test_inside_hole_kept(self):
        """仍在足迹内的合法内孔要原样保留（不能把真天井一起删掉）。"""
        hole = [[4.0, 3.0], [6.0, 3.0], [6.0, 5.0], [4.0, 5.0]]
        b = self._b([[0, 0], [12, 0], [12, 8], [0, 8]], [hole])
        logs = []
        lod._prune_holes_outside_footprint([b], log=logs.append)
        self.assertEqual(len(b.holes_xz), 1)
        self.assertAlmostEqual(lod._poly_area(b.holes_xz[0]), 4.0, delta=1e-6)
        self.assertFalse(any("残留内孔" in str(x) for x in logs))

    def test_straddling_hole_keeps_only_majority_inside(self):
        """跨在足迹边界上的孔：大半在里保留，大半在外丢掉。"""
        # z 6.5..9.0 对足迹 z<=8：内侧 1.5 / 2.5 = 60% → 保留
        b_in = self._b([[0, 0], [12, 0], [12, 8], [0, 8]],
                       [[[4.0, 6.5], [6.0, 6.5], [6.0, 9.0], [4.0, 9.0]]])
        lod._prune_holes_outside_footprint([b_in])
        self.assertEqual(len(b_in.holes_xz), 1, msg="大半在内的孔被误删")
        # z 7.0..9.5：内侧 1.0 / 2.5 = 40% → 丢弃
        b_out = self._b([[0, 0], [12, 0], [12, 8], [0, 8]],
                        [[[4.0, 7.0], [6.0, 7.0], [6.0, 9.5], [4.0, 9.5]]])
        lod._prune_holes_outside_footprint([b_out])
        self.assertEqual(len(b_out.holes_xz), 0, msg="大半在外的孔没丢掉")

    def test_no_holes_is_noop(self):
        b = self._b([[0, 0], [12, 0], [12, 8], [0, 8]], [])
        lod._prune_holes_outside_footprint([b])
        self.assertEqual(len(b.holes_xz), 0)


class OneClickDefaultsTests(unittest.TestCase):
    """一键默认：稠密三项与 densev3 对齐；门源默认照片检门。"""

    def test_standard_quality_densify_matches_dense_baseline(self):
        s = Settings.for_images(Path("."), Path("."), quality="standard")
        self.assertEqual(int(s.mvs_max_image_size), 2560)
        self.assertEqual(int(s.openmvs_views_fuse), 3)
        self.assertEqual(int(s.openmvs_resolution_level), 0)

    def test_fine_quality_not_below_standard(self):
        s = Settings.for_images(Path("."), Path("."), quality="high")
        self.assertGreaterEqual(int(s.mvs_max_image_size), 2560)
        self.assertGreaterEqual(int(s.openmvs_views_fuse), 3)
        self.assertEqual(int(s.openmvs_resolution_level), 0)

    def test_switch_quality_back_restores_baseline(self):
        """先切到快速再切回标准：三项必须回到基线，不能残留。"""
        s = Settings.for_images(Path("."), Path("."), quality="fast")
        self.assertLess(int(s.mvs_max_image_size), 2560)
        s.apply_quality("standard")
        self.assertEqual(int(s.mvs_max_image_size), 2560)
        self.assertEqual(int(s.openmvs_views_fuse), 3)
        self.assertEqual(int(s.openmvs_resolution_level), 0)

    def test_default_door_source_is_photo(self):
        s = Settings.for_images(Path("."), Path("."))
        self.assertEqual(str(s.lod_door_source).strip().lower(), "photo")
        self.assertTrue(bool(s.lod_detect_doors))

    def test_window_source_still_demo(self):
        s = Settings.for_images(Path("."), Path("."))
        self.assertEqual(str(s.lod_window_source).strip().lower(), "demo")


class BayReturnAlignTests(unittest.TestCase):
    """南北相对开间的短回墙共用墙线（不写死坐标/朝向/边号）。"""

    @staticmethod
    def _cloud(segments, gy=0.0, ey=6.0, per_m=200):
        """沿给定线段撒中段高度的墙点。"""
        rng = np.random.default_rng(7)
        out = []
        for (x0, z0), (x1, z1) in segments:
            n = int(max(4, per_m * float(np.hypot(x1 - x0, z1 - z0))))
            t = rng.uniform(0, 1, n)
            out.append(np.column_stack([
                x0 + t * (x1 - x0) + rng.normal(0, 0.03, n),
                rng.uniform(gy + 1.2, ey - 0.4, n),
                z0 + t * (z1 - z0) + rng.normal(0, 0.03, n),
            ]))
        return np.vstack(out)

    @staticmethod
    def _poly():
        # 北凸出（回墙 x=3）与南凹进（回墙 x=4.0，明显外扩 1 m）
        return np.array([
            (10.0, 5.0), (3.0, 5.0), (3.0, 6.2), (-1.0, 6.2), (-1.0, 5.0),
            (-8.0, 5.0), (-8.0, -1.0), (-1.0, -1.0), (-1.0, -3.0), (4.0, -3.0),
            (4.0, -1.0), (10.0, -1.0),
        ], np.float64)

    def test_opposing_returns_share_the_supported_line(self):
        """南凹进回墙外扩时，按另一侧/墙线证据对齐到 x=3。"""
        import recon.lod_buildings as lod
        poly = self._poly()
        # 真实墙：北凸出回墙 x=3（z 5..6.2）、南凹进回墙也在 x=3（z -3..-1）
        segs = [((3.0, 5.0), (3.0, 6.2)), ((3.0, -3.0), (3.0, -1.0)),
                ((-1.0, 6.2), (3.0, 6.2)), ((-8.0, 5.0), (-1.0, 5.0)),
                ((-1.0, -3.0), (3.0, -3.0)), ((-8.0, -1.0), (-1.0, -1.0))]
        pts = self._cloud(segs)
        out = lod._align_opposing_bay_returns(poly, pts, 0.0, 6.0, min_abs=200)
        xs = [float(v[0]) for v in out]
        self.assertIn(3.0, [round(x, 1) for x in xs], msg=f"南回墙没落到 x≈3: {out.tolist()}")
        self.assertNotIn(4.0, [round(x, 1) for x in xs], msg=f"南回墙还在 x=4: {out.tolist()}")
        self.assertTrue(lod._is_ortho_polygon(out))
        self.assertFalse(lod._poly_self_intersects(out))

    def test_no_supported_line_keeps_polygon(self):
        """两侧回墙都没有墙证据时不动（不能凭空对齐）。"""
        import recon.lod_buildings as lod
        poly = self._poly()
        # 只给前墙，不给任何回墙
        segs = [((-1.0, 6.2), (3.0, 6.2)), ((-8.0, 5.0), (-1.0, 5.0)),
                ((-1.0, -3.0), (3.0, -3.0)), ((-8.0, -1.0), (-1.0, -1.0))]
        pts = self._cloud(segs)
        out = lod._align_opposing_bay_returns(poly, pts, 0.0, 6.0, min_abs=200)
        self.assertTrue(np.allclose(out, poly), msg=f"不该动: {out.tolist()}")

    def test_single_return_without_partner_is_left_alone(self):
        """没有南北配对时不动（很多楼只有一个开间）。"""
        import recon.lod_buildings as lod
        poly = np.array([(10.0, 5.0), (3.0, 5.0), (3.0, 6.2), (-1.0, 6.2),
                         (-1.0, 5.0), (-8.0, 5.0), (-8.0, -3.0), (10.0, -3.0)], np.float64)
        segs = [((3.0, 5.0), (3.0, 6.2)), ((-1.0, 6.2), (3.0, 6.2)),
                ((-8.0, -3.0), (10.0, -3.0))]
        pts = self._cloud(segs)
        out = lod._align_opposing_bay_returns(poly, pts, 0.0, 6.0, min_abs=200)
        self.assertTrue(np.allclose(out, poly))


class FacadeMirrorAlignTests(unittest.TestCase):
    """同一立面成对短回墙镜像落边 + 退台前墙共深度（不写死坐标/朝向）。"""

    @staticmethod
    def _cloud(segments, gy=0.0, ey=6.0, per_m=200):
        rng = np.random.default_rng(11)
        out = []
        for (x0, z0), (x1, z1) in segments:
            n = int(max(4, per_m * float(np.hypot(x1 - x0, z1 - z0))))
            t = rng.uniform(0, 1, n)
            out.append(np.column_stack([
                x0 + t * (x1 - x0) + rng.normal(0, 0.03, n),
                rng.uniform(gy + 1.6, ey - 0.6, n),
                z0 + t * (z1 - z0) + rng.normal(0, 0.03, n),
            ]))
        return np.vstack(out)

    @staticmethod
    def _poly():
        """南面：两翼 + 中层 + 中间凸出。

        缺陷：外侧回墙在 x=-4.0 / 7.5（真墙在 ∓6）；西中层前墙在 z=-3.1
        （真墙在 z=-2.5，那一带几乎没有点）。
        """
        return np.array([
            (-11.0, 6.0), (11.0, 6.0), (11.0, -1.0), (7.5, -1.0), (7.5, -2.5),
            (1.0, -2.5), (1.0, -3.4), (-1.0, -3.4), (-1.0, -3.1), (-4.0, -3.1),
            (-4.0, -1.0), (-11.0, -1.0),
        ], np.float64)

    def test_paired_returns_become_mirror_and_middle_depths_meet(self):
        import recon.lod_buildings as lod
        poly = self._poly()
        # 真实墙：两翼前墙 z=-1、外侧回墙 x=∓6、中层前墙 z=-2.5、中间凸出 z=-3.4
        segs = [((-11.0, -1.0), (11.0, -1.0)),
                ((-6.0, -1.0), (-6.0, -2.5)), ((6.0, -1.0), (6.0, -2.5)),
                ((-6.0, -2.5), (-1.0, -2.5)), ((1.0, -2.5), (6.0, -2.5)),
                ((-1.0, -3.4), (1.0, -3.4)), ((-1.0, -3.4), (-1.0, -2.5)),
                ((1.0, -3.4), (1.0, -2.5)), ((-11.0, 6.0), (11.0, 6.0))]
        pts = self._cloud(segs)
        out = np.asarray(lod._align_facade_mirrors(poly, pts, 0.0, 6.0,
                                                  min_abs=200))
        self.assertTrue(lod._is_ortho_polygon(out))
        self.assertFalse(lod._poly_self_intersects(out))
        self.assertEqual(len(out), len(poly))
        xs, zs = out[:, 0], out[:, 1]
        # 外侧回墙落到 ∓6 附近，且左右镜像
        west_r = [x for x in xs if -8.0 < x < -4.5]
        east_r = [x for x in xs if 4.5 < x < 8.0]
        self.assertTrue(west_r and east_r, msg=f"回墙没落到墙线: {out.tolist()}")
        self.assertLess(abs(-float(np.mean(west_r)) - float(np.mean(east_r))), 0.2,
                        msg=f"两侧外侧回墙不镜像: {out.tolist()}")
        self.assertFalse(any(abs(x + 4.0) < 0.2 for x in xs),
                         msg=f"西外侧回墙还在 x=-4: {out.tolist()}")
        # 两侧中层前墙共用 z≈-2.5，不再落在空的 z=-3.1
        west_mid = [z for x, z in zip(xs, zs) if abs(x + 5.95) < 0.25]
        self.assertTrue(any(abs(z + 2.5) < 0.15 for z in west_mid),
                        msg=f"西中层没收到 z≈-2.5: {out.tolist()}")
        self.assertFalse(any(abs(z + 3.1) < 1e-6 for z in zs),
                         msg=f"西中层还在 z=-3.1: {out.tolist()}")
        # 北墙与中间凸出不动
        self.assertTrue(any(abs(z - 6.0) < 1e-6 for z in zs))
        self.assertTrue(any(abs(z + 3.4) < 1e-6 for z in zs))

    def test_no_evidence_leaves_polygon_alone(self):
        """外侧回墙只有一侧有点时不配对、不动。"""
        import recon.lod_buildings as lod
        poly = self._poly()
        segs = [((-11.0, -1.0), (11.0, -1.0)),
                ((6.0, -1.0), (6.0, -2.5)),
                ((1.0, -2.5), (6.0, -2.5)),
                ((-1.0, -3.4), (1.0, -3.4)), ((1.0, -3.4), (1.0, -2.5)),
                ((-11.0, 6.0), (11.0, 6.0))]
        pts = self._cloud(segs)
        out = lod._align_facade_mirrors(poly, pts, 0.0, 6.0, min_abs=200)
        xs = np.round(np.asarray(out)[:, 0], 1).tolist()
        self.assertIn(-4.0, xs, msg=f"西回墙不该动: {np.asarray(out).tolist()}")

    def test_lone_return_without_partner_is_left_alone(self):
        """只有一侧短回墙（没有同一立面另一侧可配）时不动。"""
        import recon.lod_buildings as lod
        poly = np.array([(-11.0, 6.0), (11.0, 6.0), (11.0, -1.0), (-4.0, -1.0),
                         (-4.0, -2.5), (-11.0, -2.5)], np.float64)
        segs = [((-11.0, -1.0), (11.0, -1.0)), ((-11.0, -2.5), (-4.0, -2.5)),
                ((-6.0, -1.0), (-6.0, -2.5)), ((-11.0, 6.0), (11.0, 6.0))]
        pts = self._cloud(segs)
        out = lod._align_facade_mirrors(poly, pts, 0.0, 6.0, min_abs=200)
        self.assertTrue(np.allclose(out, poly), msg=f"不该动: {np.asarray(out).tolist()}")

    def test_already_symmetric_polygon_is_unchanged(self):
        """两侧本来就镜像、中层深度一致时不动。"""
        import recon.lod_buildings as lod
        poly = np.array([(-11.0, 6.0), (11.0, 6.0), (11.0, -1.0), (6.0, -1.0),
                         (6.0, -2.5), (1.0, -2.5), (1.0, -3.4), (-1.0, -3.4),
                         (-1.0, -2.5), (-6.0, -2.5), (-6.0, -1.0)], np.float64)
        segs = [((-11.0, -1.0), (11.0, -1.0)),
                ((-6.0, -1.0), (-6.0, -2.5)), ((6.0, -1.0), (6.0, -2.5)),
                ((-6.0, -2.5), (-1.0, -2.5)), ((1.0, -2.5), (6.0, -2.5)),
                ((-1.0, -3.4), (1.0, -3.4)), ((-1.0, -3.4), (-1.0, -2.5)),
                ((1.0, -3.4), (1.0, -2.5)), ((-11.0, 6.0), (11.0, 6.0))]
        pts = self._cloud(segs)
        out = lod._align_facade_mirrors(poly, pts, 0.0, 6.0, min_abs=200)
        self.assertTrue(np.allclose(out, poly), msg=f"不该动: {np.asarray(out).tolist()}")


if __name__ == "__main__":
    unittest.main()


class TrimRetryTests(unittest.TestCase):
    """远距收口被否决时改近距重收：一条坏边不该让四条边的收口全部作废。"""

    @staticmethod
    def _poly():
        return np.array([(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)],
                        np.float64)

    def _patch(self, lod, first, near):
        calls = []

        def fake(pts, wall, gy, ey, **kw):
            calls.append(float(kw.get("max_in", 11.0)))
            return np.asarray(first if len(calls) == 1 else near, np.float64)

        orig = lod._trim_expansion_to_wall_staircase
        lod._trim_expansion_to_wall_staircase = fake
        return calls, orig

    def test_full_trim_ok_is_used_directly(self):
        import recon.lod_buildings as lod
        poly = self._poly()
        # "收得动、且留下大部分面积"才算远距收口成功（本轮起：留下 <55% 视为
        # 有一条边搜进了室内，改近距重收）。这里留 45/60 = 75%。
        trimmed = np.array([(0.5, 0.5), (9.5, 0.5), (9.5, 5.5), (0.5, 5.5)])
        calls, orig = self._patch(lod, trimmed, trimmed)
        try:
            out = lod._trim_with_retry(poly, np.zeros((0, 3)), 0.0, 6.0)
        finally:
            lod._trim_expansion_to_wall_staircase = orig
        self.assertTrue(np.allclose(out, trimmed))
        self.assertEqual(len(calls), 1, "远距收口成功时不该再跑近距")

    def test_rejected_full_trim_falls_back_to_near(self):
        """远距被面积守卫否决（原样返回）→ 用近距结果。"""
        import recon.lod_buildings as lod
        poly = self._poly()
        near = np.array([(0.5, 0.5), (9.5, 0.5), (9.5, 5.5), (0.5, 5.5)])
        calls, orig = self._patch(lod, poly, near)
        try:
            out = lod._trim_with_retry(poly, np.zeros((0, 3)), 0.0, 6.0)
        finally:
            lod._trim_expansion_to_wall_staircase = orig
        self.assertTrue(np.allclose(out, near))
        self.assertEqual(len(calls), 2)
        self.assertLess(calls[1], calls[0], "第二次应是限深搜索")

    def test_near_trim_too_aggressive_is_refused(self):
        """近距也把面积砍到一半以下 → 两版都不用，保持原样。"""
        import recon.lod_buildings as lod
        poly = self._poly()
        tiny = np.array([(4.0, 2.0), (6.0, 2.0), (6.0, 4.0), (4.0, 4.0)])
        calls, orig = self._patch(lod, poly, tiny)
        try:
            out = lod._trim_with_retry(poly, np.zeros((0, 3)), 0.0, 6.0)
        finally:
            lod._trim_expansion_to_wall_staircase = orig
        self.assertTrue(np.allclose(out, poly))


# ---- 外墙台阶按点云剖面重排（成对回墙 / 假退台） ----

def _plane(x0, x1, z, y0=0.2, y1=6.2, n=40000, sd=0.03, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n),
                            z + rng.normal(0.0, sd, n)])


def _rect_south(z_south, x0, x1, z_north=6.0):
    return np.array([[x1, z_south], [x0, z_south], [x0, z_north], [x1, z_north]],
                    np.float64)


def test_facade_profile_restores_two_levels_from_cloud():
    """轮廓被压成一条线，点云里却是「外墙 + 更靠外的中层前墙」两段：
    要按实测墙线把它拆回两段，拆点落在前墙实际终止处。"""
    import recon.lod_buildings as lod
    poly = _rect_south(-1.9, 4.0, 14.2)
    wall = np.vstack([_plane(4.3, 9.2, -2.5, seed=1),
                      _plane(9.0, 13.9, -1.4, seed=2)])
    out = lod._snap_facade_profile(poly, wall, 0.0, 6.5)
    south = [p for p in out if float(p[1]) < -0.5]
    depths = sorted(float(p[1]) for p in south)
    assert abs(depths[0] + 2.5) < 0.20, depths
    assert abs(depths[-1] + 1.4) < 0.20, depths
    assert sum(1 for d in depths if abs(d + 2.5) < 0.20) >= 2
    # 两段的交界（回墙）应落在点云里前墙终止处附近
    xs = [float(p[0]) for p in south if abs(float(p[1]) + 2.5) < 0.20]
    assert abs(max(xs) - 9.1) < 0.7, xs


def test_facade_profile_keeps_single_level_facade():
    """点云只有一档墙时不动（不凭空造台阶）。"""
    import recon.lod_buildings as lod
    poly = _rect_south(-1.4, 4.0, 14.2)
    wall = _plane(4.3, 13.9, -1.4)
    out = lod._snap_facade_profile(poly, wall, 0.0, 6.5)
    assert np.allclose(np.sort(out, axis=0), np.sort(poly, axis=0))


def test_opposite_return_requires_continuous_wall_across_step():
    poly = np.array([(0, 0), (3, 0), (3, -1), (8, -1), (8, 0),
                     (12, 0), (12, 5), (0, 5)], dtype=float)
    segs = [[6, 8, -1], [8, 12, 0]]
    wall = _plane(-1, 0, 2.1)[:, [2, 1, 0]]
    for axis in (0, 1):
        ring = poly if axis == 1 else poly[:, ::-1]
        pts = wall if axis == 1 else wall[:, [2, 1, 0]]
        for samples, expected in [(pts, 2.1), (pts[wall[:, 2] < -0.55], 3)]:
            out = lod._snap_opposite_return(ring, axis, segs, samples, 0, 6.5,
                                            1.2, 0.3, 0.25, None)
            assert np.allclose(out[1:3, 1-axis], expected, atol=0.1)
            assert np.array_equal(out[3:], ring[3:])


def test_existing_return_uses_unique_vertical_support_without_opposite_step():
    ring = np.array([(0, 0), (4, 0), (4, -1), (10, -1),
                     (10, 6), (0, 6)], dtype=float)
    wall = _plane(-1, 0, 6.7)[:, [2, 1, 0]]
    for rotated in (False, True):
        poly = ring[:, ::-1] if rotated else ring
        points = wall[:, ::-1] if rotated else wall
        along = int(rotated)
        moved = lod._locate_short_returns(poly, points, 0, 6.5)
        assert np.allclose(moved[1:3, along], 6.7, atol=0.10)
        assert np.array_equal(moved[[0, 3, 4, 5]], poly[[0, 3, 4, 5]])
        second = points.copy()
        second[:, 2 * along] -= 2.0
        for weak in (points[points[:, 1] < 2.0], np.vstack([points, second])):
            assert np.array_equal(lod._locate_short_returns(poly, weak, 0, 6.5), poly)


def test_facade_profile_leaves_whole_edge_offset_alone():
    """整条长边一起偏内/偏外不是这一步的事：不动。"""
    import recon.lod_buildings as lod
    poly = _rect_south(-2.9, 4.0, 14.2)
    wall = _plane(4.3, 13.9, -2.45)
    out = lod._snap_facade_profile(poly, wall, 0.0, 6.5)
    assert np.allclose(np.sort(out, axis=0), np.sort(poly, axis=0))


def test_short_front_depth_pulled_to_cloud():
    """假退台前墙（短、深度不对）：整段收到点云里的实测深度。"""
    import recon.lod_buildings as lod
    poly = _rect_south(-1.9, 0.0, 2.6)
    wall = _plane(0.1, 2.5, -2.5)
    out = lod._snap_facade_profile(poly, wall, 0.0, 6.5)
    south = [p for p in out if float(p[1]) < -0.5]
    assert south and all(abs(float(p[1]) + 2.5) < 0.15 for p in south), south


def test_facade_profile_ignores_volumetric_blob():
    """树冠/台地那种立体的点（沿深度很厚）不算墙面，不能据此造台阶。"""
    import recon.lod_buildings as lod
    poly = _rect_south(-1.4, 4.0, 14.2)
    wall = _plane(4.3, 13.9, -2.8, sd=0.45, n=60000)
    out = lod._snap_facade_profile(poly, wall, 0.0, 6.5)
    assert np.allclose(np.sort(out, axis=0), np.sort(poly, axis=0))


# ---- 收口稳健性：远距收口砍过半要改近距；浅台阶/假退台收到实测 ----


class TrimKeepTests(unittest.TestCase):
    """远距收口把整栋砍掉大半时不能直接接受，要改近距重收。"""

    @staticmethod
    def _poly():
        return np.array([(0.0, 0.0), (12.0, 0.0), (12.0, 8.0), (0.0, 8.0)],
                        np.float64)

    def _run(self, far, near):
        import recon.lod_buildings as lod
        calls = []

        def fake(pts, wall, gy, ey, **kw):
            calls.append(float(kw.get("max_in", 11.0)))
            out = far if len(calls) == 1 else near
            return np.asarray(out, np.float64)

        orig = lod._trim_expansion_to_wall_staircase
        lod._trim_expansion_to_wall_staircase = fake
        try:
            out = lod._trim_with_retry(self._poly(), np.zeros((0, 3)), 0.0, 6.0)
        finally:
            lod._trim_expansion_to_wall_staircase = orig
        return out, calls

    def test_far_trim_kept_when_it_keeps_most_of_the_area(self):
        p = self._poly()
        far = np.array([(0.5, 0.5), (11.5, 0.5), (11.5, 7.5), (0.5, 7.5)])
        out, calls = self._run(far, p)
        self.assertTrue(np.allclose(out, far))
        self.assertEqual(len(calls), 1)

    def test_far_trim_that_cuts_half_falls_back_to_near(self):
        """砍掉一半（这里 96→24 m²）不该被直接接受：用近距结果。"""
        p = self._poly()
        far = np.array([(3.0, 3.0), (9.0, 3.0), (9.0, 4.0), (3.0, 4.0)])
        near = np.array([(1.0, 1.0), (11.0, 1.0), (11.0, 7.0), (1.0, 7.0)])
        out, calls = self._run(far, near)
        self.assertTrue(np.allclose(out, near))
        self.assertEqual(len(calls), 2)
        self.assertLess(calls[1], calls[0])


class ShallowStepTests(unittest.TestCase):
    """同一立面上 3–5 dm 的浅错台（假退台）按点云收齐；真台阶不动。"""

    @staticmethod
    def _wall(x0, x1, z, n=40000, sd=0.03, seed=0):
        rng = np.random.default_rng(seed)
        return np.column_stack([rng.uniform(x0, x1, n), rng.uniform(0.3, 6.0, n),
                                z + rng.normal(0.0, sd, n)])

    @staticmethod
    def _poly(z_mid, z_out, x_split=5.0, x0=0.0, x1=10.0, z_north=6.0):
        """南面：x0..x_split 段在 z_mid，x_split..x1 段在 z_out（差一点）。"""
        return np.array([(x1, z_out), (x_split, z_out), (x_split, z_mid),
                         (x0, z_mid), (x0, z_north), (x1, z_north)], np.float64)

    def test_shallow_step_snapped_to_one_depth(self):
        import recon.lod_buildings as lod
        wall = self._wall(0.2, 9.8, -2.45)          # 点云里是一整条 -2.45 的墙
        poly = self._poly(z_mid=-2.45, z_out=-2.05)  # 轮廓上错开 0.4
        out = lod._snap_shallow_front_steps(poly, wall, 0.0, 6.5)
        south = [p for p in out if float(p[1]) < -0.5]
        self.assertTrue(south)
        self.assertLess(max(float(p[1]) for p in south)
                        - min(float(p[1]) for p in south), 0.12, south)

    def test_real_step_left_alone(self):
        import recon.lod_buildings as lod
        wall = np.vstack([self._wall(0.2, 4.9, -2.45, seed=1),
                          self._wall(5.1, 9.8, -1.35, seed=2)])
        poly = self._poly(z_mid=-2.45, z_out=-1.35)
        out = lod._snap_shallow_front_steps(poly, wall, 0.0, 6.5)
        south = sorted(float(p[1]) for p in out if float(p[1]) < -0.5)
        self.assertLess(south[0], -2.3)
        self.assertGreater(south[-1], -1.5)

    def test_thin_tab_sides_are_not_merged(self):
        """窄凸出的两侧（跨度重叠）不是"浅错台"，不能并成一条。"""
        import recon.lod_buildings as lod
        wall = self._wall(0.2, 9.8, -1.9)
        poly = np.array([(10.0, -0.9), (10.0, -1.9), (4.0, -1.9), (4.0, -0.9),
                         (4.0, 6.0), (10.0, 6.0)], np.float64)
        out = lod._snap_shallow_front_steps(poly, wall, 0.0, 6.5)
        self.assertEqual(len(out), len(poly))


class TrimSpanTests(unittest.TestCase):
    """远距收口"过了面积线但把楼砍半"也要否决：面积留一半不够，跨度也得在。

    173159 那次是留 57%、x 向从 27.3 m 砍到 15.7 m，四条边里两条短边搜进了室内，
    南面三段随之消失。
    """

    @staticmethod
    def _poly():
        # 27.3 x 15.05：与 173159 收口入口同量级（面积 411 m²）
        return np.array([(0.0, 0.0), (27.3, 0.0), (27.3, 15.05), (0.0, 15.05)],
                        np.float64)

    def _run(self, far, near, **kw):
        import recon.lod_buildings as lod
        calls = []

        def fake(pts, wall, gy, ey, **kw2):
            calls.append(float(kw2.get("max_in", 11.0)))
            out = far if len(calls) == 1 else near
            return np.asarray(out, np.float64)

        orig = lod._trim_expansion_to_wall_staircase
        lod._trim_expansion_to_wall_staircase = fake
        try:
            out = lod._trim_with_retry(self._poly(), np.zeros((0, 3)), 0.0, 6.0, **kw)
        finally:
            lod._trim_expansion_to_wall_staircase = orig
        return out, calls

    def test_far_trim_keeping_57pct_falls_back_to_near(self):
        """留 57%（x 跨度同时只剩 57%：两条短边被搜进室内）→ 改近距。

        这正是 173159 的形状：面积刚过 55% 的门槛，但楼被砍掉一半。
        """
        far = np.array([(5.83, 0.0), (21.47, 0.0), (21.47, 15.05), (5.83, 15.05)])
        near = np.array([(1.0, 0.0), (26.3, 0.0), (26.3, 11.7), (1.0, 11.7)])
        out, calls = self._run(far, near)
        self.assertTrue(np.allclose(out, near))
        self.assertEqual(len(calls), 2)

    def test_far_trim_keeping_area_but_collapsing_span_is_rejected(self):
        """面积留 70%、但 x 跨度只剩 70% → 仍否决（面积过线不代表形状对）。"""
        far = np.array([(4.1, 0.0), (23.2, 0.0), (23.2, 15.05), (4.1, 15.05)])
        near = np.array([(1.0, 0.0), (26.3, 0.0), (26.3, 11.7), (1.0, 11.7)])
        out, calls = self._run(far, near)
        self.assertTrue(np.allclose(out, near))
        self.assertEqual(len(calls), 2)

    def test_far_trim_with_area_and_spans_kept_is_used(self):
        """留 80%、两个跨度都基本不动 → 直接用远距，不跑近距。"""
        far = np.array([(1.0, 1.0), (26.3, 1.0), (26.3, 14.0), (1.0, 14.0)])
        out, calls = self._run(far, far)
        self.assertTrue(np.allclose(out, far))
        self.assertEqual(len(calls), 1)

    def test_when_near_is_also_too_aggressive_far_is_kept(self):
        """近距也把跨度/面积砍狠了 → 不换成更差的，保持远距结果。"""
        far = np.array([(7.0, 1.0), (21.0, 1.0), (21.0, 13.0), (7.0, 13.0)])
        near = np.array([(12.0, 5.0), (18.0, 5.0), (18.0, 9.0), (12.0, 9.0)])
        out, calls = self._run(far, near)
        self.assertTrue(np.allclose(out, far))
        self.assertEqual(len(calls), 2)


class RoofFitTests(unittest.TestCase):
    """足迹必须落在"屋面板铺开范围"里：被砍半、或把台地/树丛一起留下，都不算收口成功。"""

    POLY = np.array([(0.0, 0.0), (27.3, 0.0), (27.3, 15.05), (0.0, 15.05)],
                    np.float64)

    @staticmethod
    def _roof(x0, x1, z0, z1, ey, n=8000, seed=0):
        """檐口高度上的一片屋面板（只在 ey 附近有点）。"""
        rng = np.random.default_rng(seed)
        return np.column_stack([rng.uniform(x0, x1, n),
                                np.full(n, ey) + rng.normal(0.0, 0.02, n),
                                rng.uniform(z0, z1, n)])

    def _run(self, far, near, roof):
        import recon.lod_buildings as lod
        calls = []

        def fake(pts, wall, gy, ey, **kw):
            calls.append(float(kw.get("max_in", 11.0)))
            return np.asarray(far if len(calls) == 1 else near, np.float64)

        orig = lod._trim_expansion_to_wall_staircase
        lod._trim_expansion_to_wall_staircase = fake
        try:
            out = lod._trim_with_retry(self.POLY, np.zeros((0, 3)), 0.0, 6.0,
                                       near_pts=roof)
        finally:
            lod._trim_expansion_to_wall_staircase = orig
        return out, calls

    def test_footprint_smaller_than_roof_is_rejected(self):
        """面积留 57% 过关，但屋面铺到 27.3 m、足迹只有 15.7 m → 否决。"""
        roof = self._roof(0.0, 27.3, 0.5, 10.5, 6.0)
        far = np.array([(5.83, 0.0), (21.47, 0.0), (21.47, 10.9), (5.83, 10.9)])
        near = np.array([(0.3, 0.3), (27.0, 0.3), (27.0, 10.8), (0.3, 10.8)])
        out, calls = self._run(far, near, roof)
        self.assertTrue(np.allclose(out, near))
        self.assertEqual(len(calls), 2)

    def test_footprint_much_larger_than_roof_is_rejected(self):
        """足迹比屋面大出一大截（台地/树丛留着）→ 同样否决。"""
        roof = self._roof(2.0, 25.0, 1.0, 10.0, 6.0)
        # 远距只削掉一点面积（86%），但 z 向留下 13 m，比屋面 9 m 大四成
        far = np.array([(0.0, 0.0), (27.3, 0.0), (27.3, 13.0), (0.0, 13.0)])
        near = np.array([(1.0, 0.5), (26.5, 0.5), (26.5, 10.5), (1.0, 10.5)])
        out, calls = self._run(far, near, roof)
        self.assertTrue(np.allclose(out, near))
        self.assertEqual(len(calls), 2)
