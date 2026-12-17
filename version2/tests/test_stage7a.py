import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from PIL import Image
import numpy as np
from version2.experiments.stage7.integration import project_views
from version2.experiments.stage7.pipeline import select_mode,scan_inputs
from version2.panorama_engine import generate_panorama


class TestEngine(unittest.TestCase):
    def test_shared_project(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"images").mkdir()
            digest=hashlib.sha256(b"original").hexdigest()
            path=root/"images"/(digest+".jpg")
            path.write_bytes(b"original")
            row=dict(source="original_rgb",groups=["depth"],image_id=digest,
                     original_path="images/"+path.name,dimensions=[45,42],exif_orientation=1)
            manifest=root/"manifest.json"
            manifest.write_text(json.dumps(dict(schema_version=1,project_id="case",images=[
                row,dict(row,source="ai_visual_completion")])))
            self.assertEqual(len(project_views(manifest,"depth")),1)
            self.assertEqual(project_views(manifest,"reconstruction"),())
            path.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                project_views(manifest,"depth")

    def test_modes(self):
        ring=[dict(yaw=x,pitch=0) for x in range(0,360,45)]
        self.assertEqual(select_mode(ring[:3]),"normal")
        self.assertEqual(select_mode(ring),"horizontal360")
        self.assertEqual(select_mode(ring+[dict(yaw=40,pitch=80)]),"spherical360")

    def test_formats_cache_duplicates_corrupt(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            src=root/"中文文件夹"
            src.mkdir()
            for i,ext in enumerate(("png","jpeg","webp")):
                Image.fromarray(np.random.default_rng(i).integers(0,255,(220,310,3),dtype=np.uint8)).save(src/f"照片{i}.{ext}")
            (src/"bad.jpg").write_bytes(b"not a photo")
            (src/"duplicate.png").write_bytes((src/"照片0.png").read_bytes())
            rows=scan_inputs(src,root,{})
            self.assertEqual(sorted(r["validity"] for r in rows),["candidate"]*3+["decode_failed","duplicate"])
            self.assertEqual(len(list((root/"cache").glob("*.npz"))),3)
            self.assertEqual(len(list((root/"thumbnails").glob("*.jpg"))),3)

    def test_empty_no_template(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            result=generate_panorama(root/"missing",root/"out")
            self.assertEqual(result["status"],"failed")
            self.assertFalse(result["used_images"])
            self.assertFalse((root/"out"/"panorama.png").exists())

