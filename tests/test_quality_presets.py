# -*- coding: utf-8 -*-
"""质量预设参数断言（标准/精细纹理与 OpenMVS 对齐沙盒思路）。"""
from __future__ import annotations

import unittest
from pathlib import Path

from recon.config import Settings


def _settings(quality: str) -> Settings:
    s = Settings(image_dir=Path("."), output_root=Path("."))
    s.apply_quality(quality)
    return s


class QualityPresetTests(unittest.TestCase):
    def test_fast_stays_light(self):
        s = _settings("fast")
        self.assertEqual(s.quality, "fast")
        self.assertEqual(s.max_images, 48)
        self.assertEqual(s.mvs_max_image_size, 800)
        self.assertEqual(s.texture_image_size, 2000)
        self.assertLessEqual(s.texture_max_size, 3072)
        # 稠密三项已收进共享基线（全预设 resolution-level=0），fast 不再单独调回 1
        self.assertEqual(s.openmvs_resolution_level, 0)
        self.assertEqual(s.texture_scale_factor, 1.0)

    def test_standard_sharper_openmvs_texture(self):
        s = _settings("standard")
        self.assertEqual(s.quality, "standard")
        self.assertEqual(s.max_images, 80)
        self.assertGreaterEqual(s.mvs_max_image_size, 1400)
        self.assertEqual(s.openmvs_resolution_level, 0)
        self.assertGreaterEqual(s.match_neighbors, 18)
        self.assertGreaterEqual(s.texture_image_size, 4000)
        self.assertGreaterEqual(s.texture_max_size, 5120)
        self.assertGreaterEqual(s.texture_scale_factor, 1.1)
        self.assertLessEqual(s.openmvs_mesh_smoothing, 12)

    def test_high_texture_not_below_sandbox(self):
        high = _settings("high")
        sandbox = _settings("sandbox")
        self.assertEqual(high.quality, "high")
        self.assertGreaterEqual(high.mvs_max_image_size, 1800)
        self.assertEqual(high.openmvs_resolution_level, 0)
        self.assertGreaterEqual(high.texture_image_size, sandbox.texture_image_size)
        self.assertGreaterEqual(high.texture_max_size, sandbox.texture_max_size)
        self.assertGreaterEqual(high.texture_scale_factor, sandbox.texture_scale_factor)
        self.assertLessEqual(high.openmvs_mesh_smoothing, sandbox.openmvs_mesh_smoothing)

    def test_sandbox_unchanged_core(self):
        s = _settings("sandbox")
        self.assertEqual(s.max_images, 36)
        self.assertEqual(s.mvs_max_image_size, 1800)
        self.assertEqual(s.texture_image_size, 5000)
        self.assertEqual(s.texture_max_size, 6144)
        self.assertEqual(s.texture_scale_factor, 1.25)
        self.assertEqual(s.openmvs_mesh_smoothing, 6)
        self.assertEqual(s.openmvs_resolution_level, 0)
        self.assertFalse(s.force_prior_position)

    def test_switch_sandbox_to_standard_resets_texture(self):
        s = _settings("sandbox")
        s.apply_quality("standard")
        self.assertLess(s.texture_scale_factor, 1.25)
        self.assertEqual(s.openmvs_resolution_level, 0)
        self.assertGreaterEqual(s.texture_image_size, 4000)


if __name__ == "__main__":
    unittest.main()
