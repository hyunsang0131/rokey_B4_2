#!/usr/bin/env python3
import math
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ros_debug'))
from surface_geometry import (pixel_to_xyz, get_clicked_depth,
    local_plane_from_depth, robust_plane, signed_height_above_plane,
    relative_plane_angle_deg, two_point_optical_slope)

K = [600., 0, 160., 0, 600., 120., 0, 0, 1.]


def synthetic_depth(a=0.05, b=-0.11, z0=0.5, w=320, h=240):
    # z=z0+a*X+b*Y with pinhole deprojection X=(u-cx)*z/fx.
    u = np.arange(w)[None, :]
    v = np.arange(h)[:, None]
    return (z0/(1-a*(u-160)/600-b*(v-120)/600)).astype(np.float32)


class TestSurfaceGeometry(unittest.TestCase):
    def test_clicked_depth_changes_with_pixel(self):
        dep = synthetic_depth(a=0.2)
        mask = np.ones(dep.shape, np.uint16)
        left = get_clicked_depth(dep, mask, 75, 120, code=1)
        right = get_clicked_depth(dep, mask, 245, 120, code=1)
        self.assertNotAlmostEqual(left['selected_z_m'], right['selected_z_m'], places=3)
        self.assertEqual(left['depth_source'], 'raw_pixel')

    def test_deproject(self):
        xyz = pixel_to_xyz(160,120,0.5,K)
        np.testing.assert_allclose(xyz,[0,0,0.5])

    def test_fit_slope(self):
        dep = synthetic_depth()
        mask = np.ones(dep.shape, np.uint16)
        fit = local_plane_from_depth(dep, mask, 160,120,K,code=1,radius=45,
                                     anchor_z=0.5)
        self.assertIsNotNone(fit)
        self.assertGreater(fit['inliers'],150)
        self.assertLess(fit['rms_mm'],0.1)
        known_normal = np.array([0.05,-0.11,-1.])
        known_normal /= np.linalg.norm(known_normal)
        self.assertGreater(np.dot(fit['normal'],known_normal),0.999)

    def test_table_height(self):
        cloud = np.array([[x,y,0.55] for x in np.linspace(-.1,.1,20)
                                   for y in np.linspace(-.1,.1,20)])
        table = robust_plane(cloud, min_inliers=100)
        self.assertIsNotNone(table)
        self.assertAlmostEqual(signed_height_above_plane(np.array([0.,0.,.53]),
                                                        table),.02,places=5)
        self.assertAlmostEqual(relative_plane_angle_deg(table,table),0,places=6)

    def test_two_point_slope(self):
        out = two_point_optical_slope(np.array([0.,0.,.5]),
                                      np.array([.1,0.,.52]))
        self.assertAlmostEqual(out['delta_z_mm'],20,places=6)
        self.assertAlmostEqual(out['slope_deg_along_A_B'],math.degrees(math.atan(.2)),places=6)

    def test_line_rejected(self):
        pts = np.array([[x,0.,.5+.1*x] for x in np.linspace(-.1,.1,200)])
        self.assertIsNone(robust_plane(pts,min_inliers=70))

    def test_different_mask_is_rejected(self):
        dep = synthetic_depth()
        ids = np.ones(dep.shape, np.uint16)
        ids[120,160]=2
        with self.assertRaises(ValueError):
            get_clicked_depth(dep,ids,160,120,code=1)


if __name__ == '__main__':
    unittest.main()
