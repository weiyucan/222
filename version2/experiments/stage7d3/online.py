"""Real upload, live production worker, Edge WebGL and download verification."""
from pathlib import Path
import hashlib
import time
import sys
import json
import threading
import psutil
from playwright.sync_api import sync_playwright
from PIL import Image

sys.path.insert(0, str(Path("AI-Panorama-Lab/AI-Panorama-Lab").resolve()))
import app
import space_projects as web


def run(root, inputs, resume=None):
    web.ROOT = root/"browser/projects"
    web.ROOT.mkdir(parents=True, exist_ok=True)
    log = dict(errors=[], console=[], progress=[], peak_python=0, peak_hugin=0)
    photos = sorted(inputs.rglob("*.jpg"))
    def record():
        web.save(root/("reopen_validation.json" if resume else "online_validation.json"), log)
    with app.QuietThreadingHTTPServer(("127.0.0.1", 0), app.PanoramaHandler) as server, sync_playwright() as pw:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width":1500,"height":1150}, accept_downloads=True)
        log["browser"] = browser.version
        page.on("pageerror", lambda e: log["errors"].append(str(e)))
        page.on("console",lambda m:log["console"].append([m.type,m.text]) if m.type in ("warning","error") else None)
        page.on("response", lambda r: log["errors"].append([r.status,r.url]) if r.status>=400 else None)
        try:
            page.goto(base+"/spaces"+("?project="+resume if resume else ""))
            page.wait_for_url("**/spaces?project=*")
            pid = log["project_id"] = page.url.split("=")[-1]
            if not resume:
                page.locator("#files").set_input_files(photos)
            page.wait_for_function("n=>document.querySelectorAll('#list img').length===n", arg=len(photos), timeout=120000)
            url = base+"/api/projects/"+pid
            data = page.request.get(url).json()
            assert {r["image_id"] for r in data["images"]} == {hashlib.sha256(p.read_bytes()).hexdigest() for p in photos}
            log["uploads"] = len(photos)
            if not resume:
                page.select_option("#quality","quality")
                page.select_option("#mode","spherical360")
                page.select_option("#size","4096")
                page.screenshot(path=root/"browser/upload.png",full_page=True)
                with page.expect_response(lambda r:r.url==url+"/panorama") as response:
                    page.click("#go")
                jid = response.value.json()["job_id"]
            else:
                jid = data["jobs"][-1]
            log["job_id"] = jid
            proc = psutil.Process()
            while True:
                # Poll the production journal without opening a second HTTP connection
                # for every UI poll. The page still uses the real jobs endpoint.
                job = web.read(web.state_path(jid))
                current = [job.get("stage"),job.get("current_width")]
                if not log["progress"] or log["progress"][-1][:2]!=current:
                    log["progress"].append(current+[job.get("elapsed_seconds")])
                    print(log["progress"][-1],flush=True)
                    record()
                log["peak_python"] = max(log["peak_python"],proc.memory_info().rss)
                try:
                    log["peak_hugin"] = max(log["peak_hugin"],sum(p.memory_info().rss for p in proc.children(recursive=True)
                        if p.name().lower() in ("nona.exe","enblend.exe","hugin_executor.exe","cpfind.exe","autooptimiser.exe")))
                except psutil.Error:
                    pass
                if job["status"] not in ("queued","running"):
                    break
                page.wait_for_timeout(600)
            log["job"]=job
            record()
            assert job["status"] in ("completed","partial") and not job.get("error"),job.get("error")
            page.reload()
            frame = page.frame_locator("iframe")
            frame.locator('canvas[data-ready="true"]').wait_for()
            page.locator("#geometry summary").click()
            log["info"] = page.locator("#info").inner_text()
            log["warnings"] = page.locator("#warnings").inner_text()
            page.screenshot(path=root/"browser/preview.png",full_page=True)
            frame.locator("#detail").click()
            frame.locator('canvas[data-texture-width="4096"]').wait_for()
            log["hd"]=True
            sphere=frame.locator("#sphere")
            sphere.press("ArrowRight")
            sphere.press("ArrowDown")
            sphere.hover()
            page.mouse.wheel(0,-220)
            page.wait_for_timeout(200)
            state=frame.locator("#view-state")
            if job.get("optimized_url"):
                views=[]
                for name in ("original","optimized"):
                    frame.locator(f'[data-version="{name}"]').click()
                    frame.locator(f'canvas[data-version="{name}"]').wait_for()
                    views.append(state.inner_text())
                    page.screenshot(path=root/f"browser/{name}.png",full_page=True)
                assert views[0]==views[1]
                log["same_view"]=views
                frame.locator("#crop-pair").click()
                frame.locator("#pair").wait_for(state="visible")
                frame.locator("#pair").screenshot(path=root/"browser/pair.png")
            for name, yaw, pitch in (("desk",0,0),("chair",-130,-15),("seam",-180,0)):
                frame.locator("#reset").click()
                for _ in range(abs(yaw)//5):
                    sphere.press("ArrowLeft")
                for _ in range(abs(pitch)//5):
                    sphere.press("ArrowDown")
                sphere.screenshot(path=root/f"browser/{name}.png")
            with page.expect_download() as event:
                page.locator("#links a").first.click()
            saved=root/"browser/download.png"
            event.value.save_as(saved)
            log["download"]=Image.open(saved).size
            log["snapshot"]=page.request.get(url).json()["panorama"]
            log["passed"]=bool(log.get("same_view")) and not log["errors"] and log["download"]==(4096,2048)
        finally:
            record()
            browser.close()
            server.shutdown()


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), *sys.argv[3:])
