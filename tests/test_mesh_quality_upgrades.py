# -*- coding: utf-8 -*-
"""Refine / 纹理分流 / 分块 Tiles / 补飞建议 单元测试（无 CUDA）。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from recon.b3dm import export, _should_tile
from recon.coverage_tips import _hole_clusters, build_suggestions
from recon.config import Settings


class B3dmTileTests(unittest.TestCase):
    def _fake_mesh(self, n=20):
        # 简单平面网格，跨约 100m（ENU），再旋到查看器 Y-up
        from recon.mvs import _rot_align_up
        xs = np.linspace(-50, 50, n)
        ys = np.linspace(-50, 50, n)
        xx, yy = np.meshgrid(xs, ys)
        enu = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1).astype(np.float64)
        r_up = _rot_align_up(np.array([0.0, 0.0, 1.0]))
        V = enu @ r_up.T
        faces = []
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i
                b = a + 1
                c = a + n
                d = c + 1
                faces.append([a, c, b])
                faces.append([b, c, d])
        F = np.asarray(faces, np.int64)
        colors = np.full((len(V), 3), 160, np.uint8)
        normals = (np.tile(np.array([0.0, 0.0, 1.0]), (len(V), 1)) @ r_up.T)
        return SimpleNamespace(
            vertices=V, triangles=F, colors=colors, normals=normals,
            uvs=None, texture_path=None)

    def _fake_sfm(self):
        return SimpleNamespace(
            up_vector=[0.0, 0.0, 1.0],
            geo={"origin": {"lat": 31.0, "lon": 121.0, "alt": 10.0},
                 "georeferenced": True})

    def test_should_tile_modes(self):
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.tiles_mode = "single"
        self.assertFalse(_should_tile(1_000_000, 200.0, s))
        s.tiles_mode = "grid"
        self.assertTrue(_should_tile(100, 10.0, s))
        s.tiles_mode = "auto"
        s.tiles_max_tris = 1000
        self.assertTrue(_should_tile(5000, 10.0, s))

    def test_export_tiled_writes_children(self):
        mesh = self._fake_mesh(16)
        sfm = self._fake_sfm()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            s = Settings(image_dir=Path("."), output_root=Path("."))
            s.tiles_mode = "grid"
            s.tiles_size_m = 40.0
            info = export(mesh, sfm, out, settings=s)
            self.assertTrue((out / "tileset.json").exists())
            self.assertTrue((out / "model.b3dm").exists())
            tileset = json.loads((out / "tileset.json").read_text(encoding="utf-8"))
            if info.get("mode") == "grid":
                self.assertIn("children", tileset["root"])
                self.assertGreaterEqual(int(info.get("tile_count") or 0), 2)
                self.assertTrue(any(out.glob("tile_*.b3dm")))
            else:
                self.assertEqual(tileset["root"]["content"]["uri"], "model.b3dm")


class CoverageTipsTests(unittest.TestCase):
    def test_hole_clusters(self):
        valid = np.ones((40, 40), bool)
        valid[5:15, 5:15] = False
        clusters = _hole_clusters(valid, x_lo=0.0, y_hi=40.0, res=1.0, min_cells=20)
        self.assertGreaterEqual(len(clusters), 1)
        self.assertGreater(clusters[0]["area_m2"], 50.0)

    def test_yaw_gap_suggestions(self):
        meta = []
        # 只覆盖一半偏航
        for yaw in (0, 10, 20, 30):
            meta.append({"gimbal_yaw": yaw, "gimbal_pitch": -45.0, "view_role": "oblique"})
        data = build_suggestions(ortho=None, sfm=None, selected_meta=meta)
        self.assertGreaterEqual(int(data.get("count") or 0), 1)
        self.assertTrue(any(t.get("kind") == "yaw_coverage_gap"
                            for t in data.get("suggestions") or []))


class SettingsPersistenceTests(unittest.TestCase):
    def test_options_roundtrip_new_fields(self):
        from odmcompat import options as odm_options
        s = Settings(image_dir=Path("."), output_root=Path("."))
        s.apply_quality("sandbox")
        s.openmvs_refine_mesh = True
        s.tiles_mode = "grid"
        d = odm_options.settings_to_options(s)
        ext = d["x_odmplan"]
        self.assertIn("openmvs_refine_mesh", ext)
        self.assertNotIn("texture_backend", ext)
        self.assertIn("tiles_mode", ext)
        s2 = Settings(image_dir=Path("."), output_root=Path("."))
        odm_options.apply_options(s2, d)
        self.assertTrue(s2.openmvs_refine_mesh)
        self.assertEqual(s2.tiles_mode, "grid")


if __name__ == "__main__":
    unittest.main()
