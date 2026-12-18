"""Exercise the live upload UI and the production worker, with passive hash/RSS probes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import psutil
from playwright.sync_api import sync_playwright

from version2.panorama_engine import adaptive_validation as av

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"AI-Panorama-Lab"/"AI-Panorama-Lab"))
import app
import space_projects as web


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(inputs, out):
    web.ROOT = out/"projects"
    web.ROOT.mkdir(parents=True)
    journal = {"source": "live upload", "errors": [], "probes": []}
    process = psutil.Process()
    original = av.attach

    def observe(root, result, *args):
        paths = [root/result["files"]["pto"], root/"panorama.png", root/"heldout.json"]
        before = [digest(p) for p in paths]
        stop = threading.Event()
        rss = [process.memory_info().rss]

        def sample():
            while not stop.wait(.01):
                rss.append(process.memory_info().rss)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        start = time.perf_counter()
        cpu = time.process_time()
        try:
            return original(root, result, *args)
        finally:
            stop.set()
            thread.join()
            journal["probes"].append(dict(width=root.name, wall=time.perf_counter()-start,
                cpu=time.process_time()-cpu, extra_mib=(max(rss)-rss[0])/2**20, sha256=before,
                unchanged=before == [digest(p) for p in paths]))

    av.attach = observe
    photos = sorted(p.resolve() for p in inputs.iterdir() if p.suffix.lower() in (".jpg",".png",".webp"))
    with app.QuietThreadingHTTPServer(("127.0.0.1", 0), app.PanoramaHandler) as server, sync_playwright() as pw:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width":1440,"height":1100})
        journal["browser"] = browser.version
        page.on("pageerror", lambda e: journal["errors"].append(str(e)))
        page.on("response", lambda r: journal["errors"].append([r.status,r.url]) if r.status>=400 else None)
        try:
            page.goto(base+"/spaces")
            page.wait_for_url("**/spaces?project=*")
            pid = journal["project_id"] = page.url.split("=")[-1]
            page.locator("#files").set_input_files(photos)
            page.wait_for_function("n=>document.querySelectorAll('#list img').length===n", arg=len(photos), timeout=120000)
            url = base+"/api/projects/"+pid
            data = page.request.get(url).json()
            assert {r["image_id"] for r in data["images"]} == {digest(p) for p in photos}
            journal["uploads"] = len(photos)
            response = page.request.post(url+"/panorama", headers={"X-Panorama":"1"},
                data=dict(mode="spherical360", resolution=4096, profile="fast", ai_repair=False))
            assert response.ok, response.text()
            jid = journal["job_id"] = response.json()["job_id"]
            page.reload()
            stage = None
            start = time.perf_counter()
            while time.perf_counter()-start < 1900:
                job = page.request.get(base+"/api/jobs/"+jid).json()
                current = job.get("stage"),job.get("current_width")
                if stage != current:
                    print(round(time.perf_counter()-start,1),current,job["status"],flush=True)
                    stage = current
                    web.save(out/"progress.json",job)
                if job["status"] not in ("queued","running"):
                    break
                page.wait_for_timeout(1000)
            journal["job"] = job
            assert job["status"] in ("completed","partial") and not job.get("error"), job.get("error")
            assert job["backend"] == "hugin" and job["mode"] == "spherical360"
            page.reload()
            page.locator("#geometry summary").click()
            page.frame_locator("iframe").locator('canvas[data-ready="true"]').wait_for()
            journal["details"] = page.locator("#diagnostics").inner_text()
            journal["info"] = page.locator("#info").inner_text()
            assert "几何未验证" in journal["info"]
            page.screenshot(path=out/"web.png", full_page=True)
            frame = page.frame_locator("iframe")
            frame.locator("#detail").click()
            frame.locator('canvas[data-texture-width="4096"]').wait_for()
            frame.locator("#sphere").press("ArrowRight")
            assert "方位 5.0°" in frame.locator("#view-state").inner_text()
            frame.locator("#reset").click()
            assert "方位 0.0°" in frame.locator("#view-state").inner_text()
            page.screenshot(path=out/"web_hd.png", full_page=True)
            journal["webgl_4096"] = True
            journal["snapshot"] = page.request.get(url).json()["panorama"]
            assert journal["snapshot"]["adaptive_validation"] == job["adaptive_validation"]
            assert job["validation"]["state"]=="unverified" and job["geometry_status"]=="rejected"
            assert len(journal["probes"])==2 and all(r["unchanged"] for r in journal["probes"])
            assert job["adaptive_validation"]["reused"] and job["adaptive_validation"]["attempted_pairs"]>0
            assert not journal["errors"], journal["errors"]
            journal["passed"] = True
        finally:
            av.attach = original
            web.save(out/"online_validation.json",journal)
            browser.close()
            server.shutdown()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("inputs",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(4)
    run(args.inputs,args.out.resolve())
