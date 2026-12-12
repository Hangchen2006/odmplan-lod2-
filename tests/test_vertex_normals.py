# -*- coding: utf-8 -*-
import unittest
import numpy as np
from recon.meshing import compute_vertex_normals, ensure_vertex_normals


class VertexNormalsTests(unittest.TestCase):
    def test_compute_vertex_normals_unit_length_box(self):
        V = np.array([
            [0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1],
            [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1],
        ], np.float64)
        F = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 7, 6], [4, 6, 5],
            [0, 4, 5], [0, 5, 1],
            [3, 2, 6], [3, 6, 7],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ], np.int32)
        N = compute_vertex_normals(V, F)
        self.assertEqual(N.shape, (8, 3))
        lens = np.linalg.norm(N, axis=1)
        self.assertTrue(np.all(np.abs(lens - 1.0) < 1e-5))
        self.assertGreater(float(N[4:8, 1].mean()), 0.3)

    def test_ensure_heals_all_zero_normals(self):
        V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        F = np.array([[0, 1, 2]], np.int32)
        N = ensure_vertex_normals(V, F, np.zeros((3, 3), np.float32))
        self.assertEqual(N.shape, (3, 3))
        self.assertGreater(float(np.linalg.norm(N, axis=1).min()), 0.9)
        self.assertGreater(float(np.abs(N[:, 2]).mean()), 0.9)

    def test_ensure_keeps_good_normals(self):
        V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        F = np.array([[0, 1, 2]], np.int32)
        good = np.tile(np.array([0, 0, 1], np.float32), (3, 1))
        N = ensure_vertex_normals(V, F, good)
        self.assertTrue(np.allclose(N, good, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
