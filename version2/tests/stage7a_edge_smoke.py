"""Exercise the real local upload flow in installed Edge and save evidence."""
from pathlib import Path
from hashlib import sha256
import json,random,sys
from playwright.sync_api import sync_playwright
from PIL import Image

base=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8770"
out=Path("outputs/stage7a/browser")
out.mkdir(parents=True,exist_ok=True)
rng=random.Random(72)
files=list(Path("version2/raw1").glob("*.jpg"))
rng.shuffle(files)
uploads=[dict(name=f"样本_{rng.getrandbits(32)}.jpg",mimeType="image/jpeg",buffer=p.read_bytes()) for p in files]
errors=[]
with sync_playwright() as pw:
    edge=pw.chromium.launch(channel="msedge",headless=True)
    page=edge.new_page(viewport={"width":1440,"height":970},accept_downloads=True)
    page.on("response",lambda r:errors.append([r.url,r.status]) if r.status>=400 else None)
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("console",lambda m:errors.append(m.text) if m.type=="error" else None)
    page.set_default_timeout(20000)
    page.goto(base+"/spaces")
    page.wait_for_url("**/spaces?project=*")
    first=page.url
    print(first,flush=True)
    page.locator("#files").set_input_files(uploads[:2])
    page.wait_for_function("document.querySelectorAll('figure').length===2")
    page.locator("#files").set_input_files(uploads[1:])
    page.wait_for_function("document.querySelectorAll('figure').length===4")
    assert "重复" in page.locator("#warnings").inner_text()
    page.locator("figure button").first.click()
    page.wait_for_function("document.querySelectorAll('figure').length===3")
    page.locator("#files").set_input_files(uploads[0])
    page.wait_for_function("document.querySelectorAll('figure').length===4")
    page.select_option("#size","4096")
    page.click("#go")
    page.wait_for_function("document.querySelector('#screen img')?.naturalWidth>0",timeout=260000)
    page.screenshot(path=out/"preview.png")
    page.wait_for_function("!document.querySelector('#go').disabled",timeout=260000)
    page.screenshot(path=out/"upload_result.png")
    pid=first.split("=")[-1]
    job=page.request.get(base+"/api/projects/"+pid+"/results").json()["results"][-1]
    print(job,flush=True)
    assert set(job["used_images"])=={sha256(f["buffer"]).hexdigest() for f in uploads}
    with page.expect_download() as d:
        page.locator("#links a").first.click()
    d.value.save_as(out/"download.png")
    assert list(Image.open(out/"download.png").size)==job["dimensions"]
    page.click("#create")
    page.wait_for_function("location.search.includes('project=') && document.querySelector('#project').textContent")
    assert page.url!=first and not page.locator("figure").count()
    second=page.url
    page.goto(base+"/panorama360?capture=raw14-ai-4k")
    page.wait_for_selector('canvas[data-ready="true"]')
    page.click("#detail")
    page.wait_for_selector('canvas[data-texture-width="4096"]')
    page.click('[data-scene="chair"]')
    page.wait_for_timeout(450)
    page.screenshot(path=out/"final4k.png")
    page.click('[data-mode="overlay"]')
    page.wait_for_selector('[data-mode="overlay"][aria-pressed="true"]')
    page.screenshot(path=out/"overlay.png")
    (out/"evidence.json").write_text(json.dumps(dict(version=edge.version,first=first,second=second,job=job,errors=errors),indent=2))
    edge.close()

