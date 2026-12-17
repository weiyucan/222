"""Local Edge smoke test. Mount copies of cached outputs as isolated v1 projects."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from threading import Thread
import uuid

from playwright.sync_api import sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"AI-Panorama-Lab"/"AI-Panorama-Lab"))
import app
import space_projects as web


def fixture(src):
    pid, jid = uuid.uuid4().hex, uuid.uuid4().hex
    folder = web.ROOT/pid
    dst = folder/"panorama"/jid/"2048"
    dst.mkdir(parents=True)
    (folder/"thumbnails").mkdir()
    d = web.read(src/"result.json")
    rows = []
    for r in web.read(src/"images.json")["images"]:
        name = r["image_id"]+".jpg"
        shutil.copyfile(src/"thumbnails"/name,folder/"thumbnails"/name)
        rows.append(dict(image_id=r["image_id"],name=Path(r["original_path"]).name,
                         groups=["panorama"],thumbnail="thumbnails/"+name))
    # This read-only fixture omits originals. No POST, training, or generation.
    web.save(folder/"manifest.json",dict(schema_version=1,project_id=pid,images=rows,jobs=[jid]))
    job = dict(job_id=jid,project_id=pid,status=d["status"],progress=100,input_count=len(rows))
    if d["status"]=="failed":
        job.update(error=d["issues"][0],**web.quality_fields(dst,d))
    else:
        for name in ("result.json","heldout.json","valid.png","panorama.png",d["files"]["pto"]):
            shutil.copyfile(src/name,dst/name)
        url=f"/api/jobs/{jid}/2048/panorama.png"
        job.update(mode=d["selected_mode"],used_images=d["participants"],output_url=url,preview_url=url,
                   original_url=url,real_coverage=d["coverage"],ai_repaired_ratio=d["ai_area_sphere"],
                   warnings=d["issues"],missing_sectors=d.get("missing_sectors",[]),
                   **{k:d[k] for k in ("verified_edges","backend","dimensions","geometry_status","visual_status")})
    web.save(web.state_path(jid),job)
    return pid,jid


def run(bench,out):
    out.mkdir(parents=True,exist_ok=False)
    web.ROOT = out/"fixtures"
    (web.ROOT/"_jobs").mkdir(parents=True)
    events = dict(errors=[],cases={},source="cached Stage 7B, v1 job API")
    with app.QuietThreadingHTTPServer(("127.0.0.1",0),app.PanoramaHandler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever,daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        browser = pw.chromium.launch(channel="msedge",headless=True)
        events["edge"] = browser.version
        for key,expected in [("07","天顶、地底有缺口"),("06","无极区缺口"),("09","回退到局部全景"),
                             ("10","已拒绝拼接"),("uav","无通过边"),("flower","前序 Hugin")]:
            pid,jid = fixture(bench/key)
            page = browser.new_page(viewport={"width":1440,"height":1050})
            page.on("pageerror",lambda e:events["errors"].append(str(e)))
            page.on("response",lambda r:events["errors"].append([r.status,r.url]) if r.status>=400 else None)
            page.goto(base+"/spaces?project="+pid)
            page.get_by_text(expected,exact=False).first.wait_for()
            data = page.request.get(base+"/api/jobs/"+jid).json()
            assert "三维重建 未生成" in page.locator("#project").inner_text()
            if data.get("output_url"):
                info = page.locator("#info").inner_text()
                assert "几何未验证，仅供浏览" in info and "待复核" in info
                assert data["geometry_status"]=="rejected"
                assert page.request.get(base+data["valid_mask_url"]).ok
                if data["mode"]=="normal":
                    page.wait_for_function("document.querySelector('#screen img')?.naturalWidth>0")
                else:
                    page.frame_locator("iframe").locator('canvas[data-ready="true"]').wait_for()
                if key=="uav":
                    with page.expect_popup() as popup:
                        page.get_by_text("复核原始拼接").click()
                    popup.value.wait_for_load_state()
                    assert popup.value.url==base+data["original_url"]
                    popup.value.close()
            else:
                assert data["status"]=="failed" and data["validation"]["state"]=="not_applicable"
            page.screenshot(path=out/(key+".png"),full_page=True)
            events["cases"][key]=dict(status=data["status"],message=page.locator("#message").inner_text(),
                                      info=page.locator("#info").inner_text(),
                                      warnings=page.locator("#warnings").inner_text(),checked=expected)
            web.save(out/"journal.json",events)
            page.close()
        browser.close()
        server.shutdown()
    assert not events["errors"],events["errors"]
    print(events["edge"],list(events["cases"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("bench",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.bench.resolve(),args.out.resolve())
