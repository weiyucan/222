import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from version2.diagnostics.geometry import (
    area, attitude, component_indices, coverage, missing_regions, sample_angles,
)
from version2.source_code.io_utils import load_image_paths, load_images
from version2.tests.test_spherical360 import cube


class PoseDiagnosticsTests(unittest.TestCase):
    def test_axis(self):
        rotation = np.array([[0,0,1],[0,1,0],[-1,0,0]])
        np.testing.assert_array_equal(attitude(rotation)[0],[1,0,0])

    def test_euler(self):
        parts = [cv2.Rodrigues(np.radians(a))[0] for a in
                 ([0.,33,0],[27.,0,0],[0.,0,-19])]
        np.testing.assert_allclose(attitude(parts[0]@parts[1]@parts[2])[1:],
                                   [33,27,-19],atol=1e-9)
        pole = cv2.Rodrigues(np.radians([90.,0,0]))[0]
        self.assertTrue(np.isnan(attitude(pole)[3]))

    def test_whole_sphere(self):
        images, cameras = cube()
        data = [(c.K(),c.R,image.shape[:2]) for c,image in zip(cameras,images)]
        _, mask = coverage(data,180)
        self.assertEqual(area(mask),1.)

    def test_hemisphere(self):
        mask=np.zeros((180,360),bool)
        mask[:90]=True
        self.assertAlmostEqual(area(mask),.5,places=12)

    def test_polar_cap(self):
        mask=np.zeros((180,360),bool)
        mask[:30]=True
        self.assertAlmostEqual(area(mask),(1-np.sin(np.pi/3))/2,places=12)
        self.assertGreater(mask.mean(),2*area(mask))

    def test_periodic_missing_components(self):
        mask=np.ones((12,24),bool)
        mask[4,0]=mask[5,-1]=mask[10,8]=False
        labels,biggest=missing_regions(mask)
        self.assertEqual(labels[4,0],labels[5,-1])
        self.assertNotEqual(labels[4,0],labels[10,8])
        self.assertEqual(np.count_nonzero(labels==biggest),2)

    def test_global_rotation_invariance(self):
        images,cameras=cube()
        c=cameras[0]
        first=[(c.K(),c.R,images[0].shape[:2])]
        turn=cv2.Rodrigues(np.radians([57.,20,15]))[0]
        second=[(c.K(),turn@c.R,images[0].shape[:2])]
        m1=coverage(first,360)[1]
        m2=coverage(second,360)[1]
        self.assertLess(abs(area(m1)-area(m2)),.001)
        self.assertGreater(abs(m1.mean()-m2.mean()),.015)

    def test_component_mapping(self):
        self.assertEqual(component_indices([2,0],[8,10,29]),[29,8])
        with self.assertRaises(ValueError):
            component_indices([0,0],[8,10])

    def test_black_vs_missing(self):
        images,cameras=cube()
        black=np.zeros_like(images[0])
        _,mask=coverage([(cameras[0].K(),cameras[0].R,black.shape[:2])],180)
        self.assertTrue(mask[90,180])
        self.assertFalse(mask[90,0])

    def test_chinese_paths_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/"照片"
            folder.mkdir()
            with self.assertRaises(ValueError):
                load_image_paths([folder])
            for name in ("1.jpg","2.jpg"):
                cv2.imencode(".jpg",np.zeros((10,12,3),np.uint8))[1].tofile(folder/name)
            paths=load_image_paths([folder])
            self.assertEqual(load_images(paths)[0].shape,(10,12,3))
            (folder/"2.jpg").write_bytes(b"invalid")
            with self.assertRaises(RuntimeError):
                load_images(paths)
        with self.assertRaises(ValueError):
            sample_angles(0)
