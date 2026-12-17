import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from version2.source_code.spherical360 import render_equirectangular


def cube():
    images, cameras = [], []
    # yaw 向右为正，pitch 向上为正。中心色块标方向，白点标局部上方。
    for i, (yaw, pitch) in enumerate([(0, 0), (90, 0), (-90, 0),
                                      (180, 0), (0, 90), (0, -90)]):
        cam = cv2.detail.CameraParams()
        cam.focal = 60.0
        cam.aspect = 1.0
        cam.ppx = cam.ppy = 64.0
        ry = cv2.Rodrigues(np.radians([0., yaw, 0.]))[0]
        rx = cv2.Rodrigues(np.radians([pitch, 0., 0.]))[0]
        cam.R = (ry @ rx).astype(np.float32)
        image = np.zeros((129, 129, 3), np.uint8)
        cv2.circle(image, (64, 64), 8, (30 * (i + 1), 80, 160), -1)
        cv2.circle(image, (64, 34), 5, (255, 255, 255), -1)
        images.append(image)
        cameras.append(cam)
    return images, cameras


class SphereTests(unittest.TestCase):
    def test_black_pixels_are_covered(self):
        images, cameras = cube()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.png"
            result = render_equirectangular(images, cameras, 1., 180, mask_path=path)
            mask = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(mask.shape, (180, 360))
            self.assertTrue(np.all(mask == 255))
            self.assertTrue(np.any(np.all(result == 0, axis=2)))

    def test_incomplete_sphere_rejected_with_mask(self):
        images, cameras = cube()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.png"
            with self.assertRaisesRegex(RuntimeError, "球面覆盖率"):
                render_equirectangular(images[:1], cameras[:1], 1., 180, mask_path=path)
            mask = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(mask[90, 180], 255)
            self.assertEqual(mask[90, 0], 0)

    def test_directions(self):
        images, cameras = cube()
        result = render_equirectangular(images, cameras, 1., 180)
        for i, (x, y) in enumerate([(180, 90), (270, 90), (90, 90),
                                     (0, 90), (180, 0), (180, 179)]):
            with self.subTest(face=i):
                np.testing.assert_allclose(result[y, x], images[i][64, 64], atol=1)
        # OpenCV 正投影独立校验每个白点，含两极和跨经度边界的背面。
        warper = cv2.PyRotationWarper("spherical", 180 / np.pi)
        for i, cam in enumerate(cameras):
            x, y = warper.warpPoint((64., 34.), cam.K().astype(np.float32), cam.R)
            with self.subTest(marker=i):
                self.assertGreater(result[int(y), int(x + 180) % 360].min(), 250)
