import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image

from version2.experiments.stage7.inpaint import apply_fill
from version2.experiments.stage7.pipeline import generate_panorama, scan_inputs


class PanoramaStageSeven(unittest.TestCase):
    def test_content_ids_ignore_names_and_enumeration_order(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            initial=root/"input"
            renamed=root/"renamed"
            work=root/"work"
            for directory in (initial,renamed,work):
                directory.mkdir()
            rng=np.random.default_rng(172)
            for n,width in enumerate((480,640,560)):
                rgb=rng.integers(35,220,(330,width,3),dtype=np.uint8)
                src=initial/f"input_{n}.png"
                Image.fromarray(rgb).save(src)
                shutil.copyfile(src,renamed/f"{2-n}.png")
            first=scan_inputs(initial,work,{})
            second=scan_inputs(renamed,work,{})
            self.assertEqual([i["image_id"] for i in first],[i["image_id"] for i in reversed(second)])
            self.assertEqual({tuple(i["dimensions"]) for i in first},{(480,330),(640,330),(560,330)})
            (renamed/"0.png").unlink()
            self.assertEqual(len(scan_inputs(renamed,work,{})),2)

    def test_exif_orientation_normalized_original_unchanged(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            src=root/"input"
            work=root/"work"
            src.mkdir()
            work.mkdir()
            rgb=np.random.default_rng(4).integers(25,230,(211,361,3),dtype=np.uint8)
            original=src/"rotated.jpg"
            exif=Image.Exif()
            exif[274]=6
            Image.fromarray(rgb).save(original,exif=exif)
            before=original.read_bytes()
            entry,=scan_inputs(src,work,{})
            self.assertEqual(entry["dimensions"],[211,361])
            self.assertEqual(entry["exif_orientation"],6)
            self.assertEqual(original.read_bytes(),before)
            with Image.open(entry["render_path"]) as image:
                self.assertEqual(image.size,(211,361))
                self.assertNotIn(274,image.getexif())

    def test_nonoverlap_fails_before_hugin(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            src=root/"input"
            src.mkdir()
            for i in range(3):
                rng=np.random.default_rng(i+38)
                rgb=rng.integers(25,225,(600,640,3),dtype=np.uint8)
                Image.fromarray(rgb).save(src/f"{i}.jpg")
            out=generate_panorama(src,root/"output",resolution=512)
            self.assertEqual(out["input_count"],3)
            self.assertEqual(out["status"],"failed")
            self.assertIn("overlap",out["issues"][0])
            self.assertFalse((root/"output/panorama.pto").exists())
            manifest=json.loads((root/"output/images.json").read_text(encoding="utf-8"))
            self.assertIsNone(manifest["pose_transform_direction"])

    def test_wrapped_polar_repair_changes_only_missing_samples(self):
        class FakeLama:
            def run(self,image,hole,name):
                result=image.copy()
                result[hole]=(125,180,225)
                return result
        rgba=np.full((128,256,4),255,np.uint8)
        rgba[:,:,:3]=75
        rgba[12:23,:14,3]=0
        rgba[12:23,-14:,3]=0
        rgba[110:115,:26,3]=0
        with TemporaryDirectory() as folder:
            result,hole=apply_fill(rgba,FakeLama(),Path(folder),False)
        self.assertTrue(np.array_equal(result[~hole],rgba[~hole,:3]))
        self.assertTrue(np.any(result[hole]!=rgba[hole,:3]))
        self.assertTrue(np.array_equal(result[18,0],result[18,-1]))


if __name__=="__main__":
    unittest.main()
