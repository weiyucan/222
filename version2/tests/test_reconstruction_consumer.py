"""Isolated v1 reader checks using the standard library and tracked photos."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from examples.reconstruction_consumer import export
from version2.experiments.stage7.integration import project_views, project_summary

ROOT = Path(__file__).resolve().parents[2]
CLOCK = ROOT / "AI-Panorama-Lab" / "AI-Panorama-Lab" / "images" / "Clock"


class ConsumerChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name).resolve()
        self.file = self.project / "manifest.json"
        (self.project / "images").mkdir()
        self.rows = []
        for name in ("sol1.jpg", "sag1.jpg"):
            body = (CLOCK / name).read_bytes()
            ident = hashlib.sha256(body).hexdigest()
            relative = f"images/{ident}.jpg"
            (self.project / relative).write_bytes(body)
            self.rows.append(dict(image_id=ident, original_path=relative, source="original_rgb",
                                  dimensions=[1300, 867], exif_orientation=1, groups=["panorama"]))
        self.row = self.rows[0]
        self.row["groups"].append("reconstruction")
        self.original = self.project / self.row["original_path"]
        self.save()

    def save(self):
        self.file.write_text(json.dumps(dict(schema_version=1, project_id="a"*32,
                                             images=self.rows, jobs=[])), encoding="utf-8")

    def test_v1_without_sha256_or_panorama(self):
        self.assertIsNone(project_summary(self.file)["panorama"])
        self.assertEqual(len(project_views(self.file, "panorama")), 2)
        self.assertEqual(project_views(self.file, "depth"), ())
        views = project_views(self.file, "reconstruction")
        self.assertEqual([v.path for v in views], [self.original])
        result = export(self.file, self.project / "reconstruction")
        images = json.loads(result.read_text(encoding="utf-8"))["images"]
        self.assertEqual([i["image_id"] for i in images], [self.row["image_id"]])
        self.assertEqual(Path(images[0]["path"]), self.original)
        with self.assertRaises(FileExistsError):
            export(self.file, result.parent)

    def test_unassigned_and_generated(self):
        self.row.pop("groups")
        for source in ("ai", "remap", "panorama", "mesh", "ai_visual_completion"):
            self.rows.append(dict(source=source, groups=["reconstruction"]))
        self.save()
        with self.assertRaisesRegex(ValueError, "No reconstruction"):
            export(self.file, self.project / "reconstruction")

    def test_bad_paths_and_group(self):
        with self.assertRaises(ValueError):
            export(self.file, self.project / "images")
        for relative in (str(self.original), "panorama/presentation.png",
                         "images/../images/" + self.original.name, "../" + self.original.name):
            self.row["original_path"] = relative
            self.save()
            with self.assertRaises(ValueError):
                project_views(self.file, "reconstruction")
        self.row["original_path"] = "images/" + self.original.name
        self.row["groups"] = "not_reconstruction"
        self.save()
        with self.assertRaises(ValueError):
            project_views(self.file, "reconstruction")

    def test_modified_or_missing_copy(self):
        self.original.write_bytes(b"tampered test copy")
        with self.assertRaisesRegex(ValueError, "changed"):
            project_views(self.file, "reconstruction")
        self.original.unlink()
        with self.assertRaises(ValueError):
            project_views(self.file, "reconstruction")

    def test_documented_example(self):
        path = ROOT / "docs" / "project_stage7c.example.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        snap = data["panorama"]
        self.assertEqual(data["schema_version"], 1)
        self.assertRegex(data["project_id"], "^[a-f0-9]{32}$")
        self.assertIn(snap["job_id"], data["jobs"])
        self.assertFalse(snap["eligible_for_sfm"])
        self.assertEqual(snap["validation"]["state"], "unverified")
        self.assertEqual(snap["used_images"], [r["image_id"] for r in data["images"]])
        for row in data["images"]:
            self.assertEqual(row["source"], "original_rgb")
            self.assertEqual(row["sha256"], row["image_id"])
            self.assertEqual(row["original_path"], "images/" + row["image_id"] + ".jpg")
            self.assertIn("reconstruction", row["groups"])
            self.assertIn("panorama", row["groups"])
