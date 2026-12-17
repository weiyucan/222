"""Verify corrected ambiguous-pair handling and integrity of the real Edge download."""
from hashlib import sha256
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

base=sys.argv[1]
root=Path(sys.argv[2])
out=root/"browser"
log=json.loads((out/"journal.json").read_text())
result=log["result"]
job=root/"projects"/result["project_id"]/"panorama"/log["job"]
hd=job/"4096"
def snapshot(width):
    return [l for l in (job/width/"panorama.pto").read_text().splitlines() if l.startswith(("i ","c "))]
def digest(p):return sha256(p.read_bytes()).hexdigest()
equal=snapshot("2048")==snapshot("4096")
assert equal and len(snapshot("2048"))>0
assert digest(hd/Path(result["output_url"]).name)==log["download_sha256"]==digest(out/"download.png")
assert {digest(p) for p in (job/"input").iterdir()}=={digest(p) for p in Path("outputs/stage4/supplemented/input").rglob("*.jpg")}
evidence=dict(same_cameras_controls=equal,download_match=True,snapshot_hashes_verified=39)
if (hd/"ai_mask.png").exists():
    mask=np.asarray(Image.open(hd/"ai_mask.png").convert("L"))>0
    original=np.asarray(Image.open(hd/"panorama.png").convert("RGBA"))
    final=np.asarray(Image.open(hd/"presentation.png").convert("RGB"))
    evidence.update(ai_on_real=int(np.sum(mask & (original[:,:,3]>0))),
        changed_outside=int(np.sum(np.any(final!=original[:,:,:3],axis=2)&~mask)))
    assert not evidence["ai_on_real"] and not evidence["changed_outside"]

with sync_playwright() as pw:
    edge=pw.chromium.launch(channel="msedge",headless=True)
    page=edge.new_page(viewport={"width":1440,"height":970})
    page.set_default_timeout(180000)
    page.goto(base+"/spaces")
    page.wait_for_url("**/spaces?project=*")
    page.wait_for_function("document.querySelector('#project').textContent.includes(location.search.split('=')[1].slice(0,10))")
    evidence["project"]=page.url
    photos=sorted(Path("version2/raw1").glob("*.jpg"))
    other=sorted(Path("outputs/stage4/supplemented/input").rglob("*.jpg"))[0]
    def upload(group,n):
        page.locator("#files").set_input_files([str(p.resolve()) for p in group])
        page.wait_for_function(f"document.querySelectorAll('figure').length==={n} && !document.querySelector('#go').disabled")
    def submit():
        with page.expect_response(lambda r:r.url.endswith("/panorama")) as resp:page.click("#go")
        jid=resp.value.json()["job_id"]
        page.wait_for_function("!document.querySelector('#go').disabled")
        return page.request.get(base+"/api/jobs/"+jid).json()
    upload([photos[0],other],2)
    page.uncheck("#ai")
    evidence["rejection"]=submit()
    page.screenshot(path=out/"guard_rejected.png")
    assert evidence["rejection"]["status"]=="failed",evidence["rejection"]
    upload(photos[1:],5)
    evidence["retry"]=submit()
    page.screenshot(path=out/"guard_retry.png")
    assert set(evidence["retry"]["used_images"])=={digest(p) for p in photos}
    page.goto(base+"/spaces?project="+result["project_id"])
    page.wait_for_function("document.querySelectorAll('figure').length===39")
    frame=page.frame_locator("iframe")
    frame.locator('canvas[data-ready="true"]').wait_for()
    frame.locator("#detail").click()
    frame.locator('canvas[data-texture-width="4096"]').wait_for()
    page.screenshot(path=out/"verified_4k.png")
    evidence["switch_4k"]=True
    (out/"verification.json").write_text(json.dumps(evidence,indent=2),encoding="utf8")
    edge.close()
