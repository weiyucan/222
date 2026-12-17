"""Exercise real file inputs, project isolation, cancellation and new 4K rendering in Edge."""
from pathlib import Path
from hashlib import sha256
import json,sys,time
from playwright.sync_api import sync_playwright
from PIL import Image

base=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8772"
out=Path(sys.argv[2] if len(sys.argv)>2 else "outputs/stage7b/browser")
out.mkdir(parents=True,exist_ok=True)
photos=sorted(Path("outputs/stage4/supplemented/input").rglob("*.jpg"))
assert len(photos)==39
events={"errors":[],"progress":[]}
def save():
    (out/"journal.json").write_text(json.dumps(events,indent=2),encoding="utf8")

with sync_playwright() as pw:
    edge=pw.chromium.launch(channel="msedge",headless=True)
    events["version"]=edge.version
    page=edge.new_page(viewport={"width":1440,"height":970},accept_downloads=True)
    page.on("pageerror",lambda e:events["errors"].append(str(e)))
    page.on("response",lambda r:events["errors"].append([r.url,r.status]) if r.status>=400 else None)
    page.set_default_timeout(90000)
    def project():
        page.goto(base+"/spaces")
        page.wait_for_url("**/spaces?project=*")
        page.wait_for_function("document.querySelector('#project').textContent.includes(location.search.split('=')[1].slice(0,10))")
        return page.url
    def upload(files,count):
        page.locator("#files").set_input_files([str(p.resolve()) for p in files])
        page.wait_for_function(f"document.querySelectorAll('figure').length==={count} && !document.querySelector('#files').disabled")
    def launch():
        with page.expect_response(lambda r:r.url.endswith("/panorama") and r.request.method=="POST") as req:
            page.click("#go")
        return req.value.json()["job_id"]
    def read(j):
        return page.request.get(base+"/api/jobs/"+j).json()
    def finish(j):
        page.wait_for_function("!document.querySelector('#go').disabled",timeout=360000)
        return read(j)
    def shot(name):
        page.screenshot(path=out/(name+".png"))
    first=events["project"]=project()
    for i in range(0,len(photos),6):
        upload(photos[i:i+6],min(len(photos),i+6))
    shot("uploaded")
    page.select_option("#mode","auto")
    page.select_option("#size","4096")
    page.check("#ai")
    j=events["job"]=launch()
    print(first,j,flush=True)
    save()
    start=time.monotonic()
    while time.monotonic()-start<2200:
        r=read(j)
        state=[r.get(k) for k in ("stage","current_width","progress")]
        if not events["progress"] or events["progress"][-1]!=state:
            events["progress"].append(state)
            if state[0]=="solve": shot("progress")
            save()
        if r.get("preview_url") and not events.get("preview"):
            page.wait_for_selector("#links a")
            if page.locator("iframe").count():
                page.frame_locator("iframe").locator('canvas[data-ready="true"]').wait_for()
            else: page.wait_for_function("document.querySelector('#screen img')?.naturalWidth>0")
            events["preview"]=r["preview_url"]
            shot("preview")
            save()
        if r["status"] not in ("queued","running"): break
        page.wait_for_timeout(800)
    events["result"]=r
    save()
    if r.get("output_url"):
        finish(j)
        page.wait_for_function("href => document.querySelector('#links a')?.getAttribute('href')===href",arg=r["output_url"])
        if page.locator("iframe").count():
            viewer=page.frame_locator("iframe")
            viewer.locator('canvas[data-ready="true"]').wait_for()
            if viewer.locator("#detail").is_enabled():
                viewer.locator("#detail").click()
                viewer.locator('canvas[data-texture-width="4096"]').wait_for()
            events["texture"]=viewer.locator("canvas").first.get_attribute("data-texture-width")
        shot("final")
        with page.expect_download() as d: page.locator("#links a").first.click()
        d.value.save_as(out/"download.png")
        assert list(Image.open(out/"download.png").size)==r["dimensions"]
        events["download_sha256"]=sha256((out/"download.png").read_bytes()).hexdigest()
        ids={sha256(p.read_bytes()).hexdigest() for p in photos}
        assert ids==set(r["used_images"])|{s["image_id"] for s in r["excluded_images"]}
        events["sources_verified"]=len(ids)
        save()
    second=events["second"]=project()
    assert second!=first
    small=sorted(Path("version2/raw1").glob("*.jpg"))
    upload([small[0],Path("AI-Panorama-Lab/AI-Panorama-Lab/images/Clock/sol1.jpg")],2)
    page.uncheck("#ai")
    cancel=launch()
    page.click("#cancel")
    events["cancel"]=finish(cancel)["status"]
    save()
    failed=launch()
    events["unrelated"]=finish(failed)
    shot("failed")
    save()
    upload(small[1:],len(small)+1)
    retry=launch()
    events["retry"]=finish(retry)
    assert events["cancel"]=="cancelled" and events["unrelated"]["status"]=="failed"
    assert len(events["retry"].get("used_images",[]))==len(small)
    shot("retry")
    save()
    page.goto(first)
    page.wait_for_function("document.querySelectorAll('figure').length===39")
    page.wait_for_selector("#links a")
    events["switch"]=page.locator("#links a").first.get_attribute("href")==r["output_url"]
    save()
    print(events["progress"],events["cancel"],events["switch"],events["errors"])
    edge.close()
