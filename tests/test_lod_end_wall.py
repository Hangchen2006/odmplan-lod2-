"""楼端屋面丢点、真实凹口和棚顶接缝。"""
import unittest

import numpy as np

from recon import lod_buildings as lod


class EndWallTests(unittest.TestCase):
    def setUp(self):
        self.ring = np.array([[0, 0], [18, 0], [18, .5], [15, .5],
                              [15, 7], [0, 7]], float)
        z = np.linspace(.5, 7, 200)
        self.wall = np.vstack([np.column_stack((z * 0 + 17.5, z * 0 + h, z))
                               for h in (3.8, 5.)])
        self.roof = np.vstack([np.column_stack((z * 0 + 18, z * 0 + 6, z)),
                               np.column_stack((np.linspace(15, 18, len(z)),
                                                z * 0 + 6, z * 0 + 7))])
        self.cloud = np.vstack((self.wall, self.roof))

    def test_restore_preserves_winding_and_works_on_both_axes(self):
        for direction in (1, -1):
            for axes in ([0, 1], [1, 0]):
                ring = self.ring[::direction, axes]
                cloud = self.cloud[:, [2 * axes[0], 1, 2 * axes[1]]]
                out = lod._restore_recessed_end_wall(ring, cloud, 0, 6)
                expected = np.array([[0, 0], [17.5, 0], [17.5, 7], [0, 7]])
                np.testing.assert_allclose(out, expected[::direction, axes])

    def test_keep_real_recess_and_insufficient_evidence(self):
        inner_wall = self.wall.copy()
        inner_wall[:, 0] = 15
        floor = self.wall.copy()
        floor[:, :2] = [16, 0]
        for pts in (self.wall, self.roof, np.vstack((self.cloud, inner_wall)),
                    np.vstack((self.cloud, floor)), self.cloud[200:]):
            np.testing.assert_equal(
                lod._restore_recessed_end_wall(self.ring, pts, 0, 6), self.ring)

    @unittest.skipUnless(lod._HAS_SHAPELY, "requires shapely")
    def test_join_only_with_roof_across_gap(self):
        host = lod.Building(np.array([[0, 0], [10, 0], [10, 7], [0, 7]]), 0, 6)
        ring = np.array([[10.9, 0], [15, 0], [15, 8], [10.9, 8]])
        shed = lod.Building(ring.copy(), 0, 3)
        x, z = np.meshgrid(np.linspace(10, 10.9, 20), np.linspace(0, 8, 100))
        roof = np.column_stack((x.ravel(), x.ravel() * 0 + 3, z.ravel()))
        for partial in (roof[roof[:, 2] < 3], roof[roof[:, 0] > 10.5],
                        roof - [0, 3, 0]):
            lod._join_supported_shed(shed, host, partial)
            np.testing.assert_equal(shed.footprint_xz, ring)
        lod._join_supported_shed(shed, host, roof)
        self.assertEqual(shed.footprint_xz[:, 0].min(), 10)
        self.assertEqual(lod._shapely_poly(shed).intersection(lod._shapely_poly(host)).area, 0)
