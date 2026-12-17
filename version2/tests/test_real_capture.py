import tempfile
import unittest
from pathlib import Path

from PIL import Image

from version2.experiments.real_capture import discover, load_work, reasons_for_gate


class RealCaptureTests(unittest.TestCase):
    def test_nested_capture_order_and_exif_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = [root/"水平"/"第一轮", root/"上方"]
            for folder in folders:
                folder.mkdir(parents=True)
            for i in reversed(range(8)):
                im = Image.new("RGB", (32, 16))
                exif = im.getexif()
                exif[274] = 6
                im.save(folders[i % 2]/f"IMG_20261216_2108{i:02}.jpg", exif=exif)
            paths = discover(root)
            self.assertEqual([p.name for p in paths], [f"IMG_20261216_2108{i:02}.jpg" for i in range(8)])
            images, rows = load_work(paths)
            self.assertEqual(images[0].shape[:2], (32, 16))
            self.assertTrue(all(row["expected_decoded_size_matches"] for row in rows))

    def test_full_coverage_cannot_override_unverified_geometry(self):
        self.assertTrue(reasons_for_gate(1.0, 0, 0, 31, 1))
        self.assertTrue(reasons_for_gate(.6999, 20, 2, 1, 0))
        self.assertFalse(reasons_for_gate(.70, 20, 2, 1, 0))
