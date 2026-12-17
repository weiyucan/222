"""Exercise the real HTTP handler, then simulate a worker writing its own input."""
from pathlib import Path
import json
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from version2.experiments.stage7.integration import project_views

WEB = Path(__file__).resolve().parents[2] / "AI-Panorama-Lab" / "AI-Panorama-Lab"
sys.path.insert(0, str(WEB))
import app
import space_projects as web


class UploadChecks(unittest.TestCase):
    def test_upload_and_failed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(web, "ROOT", Path(tmp)), \
                app.QuietThreadingHTTPServer(("127.0.0.1", 0), app.PanoramaHandler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.exercise(f"http://127.0.0.1:{server.server_port}")
            finally:
                server.shutdown()
                thread.join()

    def exercise(self, base):
        def post(route, body=b"{}", group="panorama"):
            req = Request(base + route, body, {"X-Panorama": "1", "X-Group": group})
            with urlopen(req, timeout=10) as response:
                return json.load(response)

        pid = post("/api/projects")["project_id"]
        folder = web.ROOT / pid
        manifest = folder / "manifest.json"
        path = "/api/projects/" + pid + "/images"
        body = (WEB / "images/Clock/sol1.jpg").read_bytes()
        row = post(path, body, "reconstruction")
        self.assertEqual(project_views(manifest, "panorama"), ())
        self.assertEqual(len(project_views(manifest, "reconstruction")), 1)
        self.assertTrue(post(path, body, "reconstruction")["duplicate"])
        self.assertEqual(post(path, body)["groups"], ["reconstruction", "panorama"])
        post(path, (WEB / "images/Clock/sag1.jpg").read_bytes())
        self.assertEqual(len(web.read(manifest)["images"]), 2)
        view, = project_views(manifest, "reconstruction")
        self.assertEqual(view.image_id, row["image_id"])
        self.assertEqual(view.upright_size, (1300, 867))
        self.assertEqual(view.exif_orientation, 1)
        self.assertEqual(project_views(manifest, "depth"), ())

        def fail(snapshot, *args):
            (snapshot / view.path.name).write_bytes(b"damaged snapshot")
            raise RuntimeError("simulated failure")

        jid = "b"*32
        web.state_path(jid).parent.mkdir()
        job = dict(job_id=jid, project_id=pid, resolution=2048, requested_mode="auto",
                   profile="quality", ai_repair=False)
        with patch("version2.panorama_engine.generate_panorama", side_effect=fail):
            web.work(folder, job, threading.Event(), threading.Semaphore(1))
        self.assertEqual(web.public_job(jid)["error"], "simulated failure")
        self.assertEqual(view.path.read_bytes(), body)
        self.assertEqual(project_views(manifest, "reconstruction"), (view,))
        view.path.write_bytes(b"damaged isolated copy")
        with self.assertRaises(HTTPError) as caught:
            post(path, body)
        self.assertEqual(caught.exception.code, 400)
