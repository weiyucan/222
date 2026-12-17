from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from version2.experiments.stage7.integration import project_summary, project_views
from version2.experiments.stage7c.bridge import rank
from version2.experiments.stage7c.replay import filter_hold, opencv_errors
from version2.panorama_engine.evidence import graph, gaps, validation


class EvidenceTests(unittest.TestCase):
    def test_worker_publishes_mask_and_manifest_without_overwriting_v1(self):
        src = Path(__file__).resolve().parents[2]/"AI-Panorama-Lab"/"AI-Panorama-Lab"/"space_projects.py"
        spec = importlib.util.spec_from_file_location("web7c",src)
        web = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(web)
        with TemporaryDirectory() as tmp:
            web.ROOT = Path(tmp)
            pid,jid = "a"*32,"b"*32
            folder = web.ROOT/pid
            (folder/"logs").mkdir(parents=True)
            (web.ROOT/"_jobs").mkdir()
            manifest = folder/"manifest.json"
            web.save(manifest,dict(schema_version=1,project_id=pid,jobs=[jid],images=[],extra="keep"))
            result = dict(status="completed",selected_mode="normal",participants=["x","y"],
                          files={},excluded_images=[],coverage=dict(pixel=1,sphere=None),ai_area_sphere=0,
                          geometry_status="rejected",visual_status="pending_review",resources={},issues=[],
                          dimensions=[1200,500],timings={},backend="opencv",verified_edges=0)
            job = dict(project_id=pid,job_id=jid,requested_mode="auto",resolution=2048,profile="quality",ai_repair=False)
            with patch("version2.panorama_engine.generate_panorama",return_value=result), patch.object(web,"free"):
                web.work(folder,job,threading.Event(),threading.Semaphore(1))
            self.assertEqual(web.public_job(jid)["status"],"completed")
            display = project_summary(manifest)["panorama"]
            self.assertEqual(web.read(manifest)["extra"],"keep")
            self.assertEqual(display["validation"]["scope"],"pre_render_pto")
            self.assertEqual(display["valid_mask_url"],f"/api/jobs/{jid}/2048/valid.png")
            self.assertIsNone(display["ai_mask_url"])
            self.assertFalse(display["eligible_for_sfm"])

    def test_graph_is_simple_and_keeps_isolates_and_bridges(self):
        g = graph("abcde",["ab","ba","bc","ca","cd","dd","dz"])
        self.assertEqual((g["edges"],g["sizes"],g["isolated"],g["bridges"]),
                         (4,[4,1],["e"],[["c","d"]]))

    def test_mask_caps(self):
        mask = np.ones((100,200),bool)
        mask[:8] = False
        top = gaps(mask,"spherical360")
        self.assertTrue(top["zenith"])
        self.assertFalse(top["nadir"])
        mask[-8:] = False
        both = gaps(mask,"spherical360")
        self.assertTrue(both["nadir"])
        self.assertAlmostEqual(both["sphere_missing"],1-np.cos(.08*np.pi))
        self.assertIsNone(gaps(mask,"horizontal360"))
        self.assertIsNone(gaps(mask,"normal"))

    def test_seam_and_speck(self):
        mask = np.full((100,200),255,np.uint8)
        mask[31:44,:4] = mask[31:44,-6:] = mask[0,0] = 0
        result = gaps(mask,"spherical360")
        self.assertEqual((result["noise_pixels"],len(result["regions"])),(1,1))
        self.assertFalse(result["zenith"])
        self.assertTrue(result["regions"][0]["wraps"])
        self.assertAlmostEqual(result["regions"][0]["yaw"][0],169.2)

    def test_valid_black_and_ai_filled_pixels(self):
        rgba = np.zeros((100,200,4),np.uint8)
        rgba[:,:,3] = 255
        self.assertEqual(gaps(rgba[:,:,3],"spherical360")["regions"],[])
        rgba[-12:,:,3] = 0
        real = rgba[:,:,3]>0
        rgba[~real] = 255
        self.assertTrue(gaps(real,"spherical360")["nadir"])

    def test_project_has_no_automatic_signoff(self):
        d = dict(status="completed",participants=["a","b"],geometry_status="rejected",backend="opencv")
        self.assertEqual(validation(d,[])["scope"],"pre_render_pto")
        self.assertIn("no_passing_edges",validation(d,[])["reasons"])
        self.assertEqual(validation(d,[dict(pair=["a","b"],passed=True)])["state"],"unverified")
        self.assertIn("missing_holdout_log",validation(d)["reasons"])
        self.assertEqual(validation(dict(status="failed"))["state"],"not_applicable")

    def test_rank_excludes_scheduled_and_within_component(self):
        nodes = [str(i) for i in range(10)]
        candidates = rank(nodes,[nodes[:5],nodes[5:]],{("0","5")},{},[[50,50]]*10,
                          np.ones((10,100),bool))
        self.assertEqual(len(candidates),12)
        self.assertTrue(all(r["a"]<"5"<=r["b"] for r in candidates))
        self.assertFalse(any((r["a"],r["b"])==("0","5") for r in candidates))

    def test_native_exclusion_both_endpoints(self):
        a,b = np.array([[12,0],[30,0],[60,0]]),np.array([[24,0],[0,12],[13,0]])
        trees = {i:cKDTree([[0.,0.]]) for i in (0,1)}
        kept = filter_hold((0,1),[a,b],trees)
        np.testing.assert_equal(kept[0],a[2:])

    def test_opencv_fixed_camera_direction_and_scale(self):
        a = dict(dimensions=[3000,2000],render_camera=dict(
            K=np.eye(3),R=np.eye(3),direction="camera_to_panorama"))
        b = dict(dimensions=[1500,1000],render_camera=dict(
            K=np.eye(3),R=np.array([[0,1,0],[-1,0,0],[0,0,1]]),direction="camera_to_panorama"))
        s,t = opencv_errors(a,b,[np.array([[40,0]]),np.array([[0,45]])])
        self.assertEqual((s["median"],t["median"]),(5.,2.5))
        self.assertIsNone(opencv_errors({},b,[]))

    def test_v1_handoff_and_generated_exclusion(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"images").mkdir()
            manifest = root/"manifest.json"
            image_id = sha256(b"original").hexdigest()
            path = "images/"+image_id+".jpg"
            (root/path).write_bytes(b"original")
            row = dict(source="original_rgb",groups=["reconstruction"],image_id=image_id,
                       original_path=path,dimensions=[10,20],exif_orientation=1)
            d = dict(schema_version=1,project_id="p",images=[row,dict(source="ai")],jobs=["prev"])
            manifest.write_text(json.dumps(d))
            self.assertIsNone(project_summary(manifest)["panorama"])
            self.assertEqual(project_summary(manifest)["reconstruction"]["status"],"not_generated")
            self.assertEqual(len(project_views(manifest,"reconstruction")),1)
            d["panorama"] = {"output_url":"presentation.png","eligible_for_sfm":True}
            row["sha256"] = "invalid"
            manifest.write_text(json.dumps(d))
            self.assertFalse(project_summary(manifest)["panorama"]["eligible_for_sfm"])
            with self.assertRaises(ValueError):
                project_views(manifest,"reconstruction")
