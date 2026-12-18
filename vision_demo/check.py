"""Real browser walk-through. Block all browser requests except this loopback service."""
import json,sys,time,traceback,hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"outputs/demo_release"
def run(name,w,h,backup=False,video=False):
    url=((R/"backup/backup_url.txt" if backup else R/"demo_url.txt").read_text().strip())
    origin=url.split("/demo")[0]
    dest=R/"screens"/name
    dest.mkdir(parents=True,exist_ok=True)
    report=dict(size=[w,h],errors=[],console=[],external=[],cases=[],live={},timings={},blocked=True,base=url)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        report["version"]=browser.version
        options=dict(viewport=dict(width=w,height=h),accept_downloads=True,service_workers="block")
        context=browser.new_context(**options)
        context.add_init_script("""(() => {
          const proto = WebGLRenderingContext.prototype;
          const counts = window.textureStats = {created:0,uploads:0,peakPixels:0};
          const create = proto.createTexture, upload = proto.texImage2D;
          proto.createTexture = function(...args){ counts.created++; return create.apply(this,args) };
          proto.texImage2D = function(...args){
            const image = args[5];
            const pixels = args.length===6 ? image.width*image.height : args[3]*args[4];
            counts.peakPixels = Math.max(pixels,counts.peakPixels);
            counts.uploads++;
            return upload.apply(this,args);
          };
        })()""")
        def network(route):
            if route.request.url.startswith(origin+"/"):
                route.continue_()
            else:
                report["external"].append(route.request.url)
                route.abort()
        context.route("**/*",network)
        p=context.new_page()
        if video:
            import base64
            frames=R/"recording"/name
            frames.mkdir(parents=True,exist_ok=True)
            capture=context.new_cdp_session(p)
            timestamps=[]
            def frame(event):
                timestamp=event["metadata"]["timestamp"]
                if not timestamps or timestamp-timestamps[-1]>=.037:
                    (frames/f"{len(timestamps):06d}.jpg").write_bytes(base64.b64decode(event["data"]))
                    timestamps.append(timestamp)
                capture.send("Page.screencastFrameAck",{"sessionId":event["sessionId"]})
            capture.on("Page.screencastFrame",frame)
            capture.send("Page.startScreencast",{"format":"jpeg","quality":91,"maxWidth":w,"maxHeight":h})
        p.set_default_timeout(14000)
        p.on("pageerror",lambda e:report["errors"].append(str(e)))
        p.on("console",lambda m:report["console"].append([m.type,m.text][:2]) if m.type in ("warning","error") else None)
        p.on("response",lambda r:report["errors"].append([r.status,r.url]) if r.status>=400 else None)
        network_images=[]
        p.on("request",lambda r:network_images.append(r.url) if r.resource_type=="image" else None)
        def save():
            (dest/"acceptance.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
        start=time.perf_counter()
        def snap(label,full=False):
            p.wait_for_function("()=>Array.from(document.querySelectorAll('img')).filter(i=>i.offsetWidth>0 && i.hasAttribute('src')).every(i=>i.complete && i.naturalWidth>0)")
            p.wait_for_timeout(750 if video else 100)
            p.screenshot(path=dest/(label+".png"),full_page=full)
            print(name,label,round(time.perf_counter()-start,2),flush=True)
            save()
        def view(k):
            p.locator('#viewer[data-scene="'+k+'"]').wait_for()
            report["cases"].append(k)
        def click(sel):
            p.locator(sel).first.click()
        def change(k):
            p.select_option("#choose",k)
            view(k)
        def hd(width):
            click("#hd")
            p.locator(f'#sphere[data-width="{width}"][data-version="hd"]').wait_for(state="attached")
        def home():
            click("#vbar a")
            p.locator("#hero").wait_for()
        def nav(k):
            click(f'[data-route="{k}"]')
        def live(k):
            nav("create")
            click("#"+k)
            n=2 if k=="clock" else 4
            p.wait_for_function("n=>document.querySelectorAll('#thumbs img').length===n",arg=n)
            snap("input-"+k)
            t=time.perf_counter()
            with p.expect_response(lambda r:r.url.endswith("/api/stitch"),timeout=130000) as req:
                click("#start")
            p.wait_for_function("()=>document.querySelector('#result')?.naturalWidth>0||!!document.querySelector('#output .full')",timeout=130000)
            elapsed=time.perf_counter()-t
            data=[json.loads(line) for line in req.value.text().splitlines() if line]
            res=data[-1]
            print("stitch",k,res.get("ok"),elapsed,res.get("error"),flush=True)
            report["live"][k]=dict(elapsed=elapsed,stages=[v["stage"] for v in data if "stage" in v],response=res)
            snap("live-"+k)
            if not res["ok"]:return
            with p.expect_download() as dl: click("#output a[download]")
            result=dest/(k+"-live.jpg")
            dl.value.save_as(result)
            report["live"][k]["dimensions"]=Image.open(result).size
            report["live"][k]["sha256"]=hashlib.sha256(result.read_bytes()).hexdigest()
            click("#result")
            p.locator("#light[open]").wait_for()
            p.keyboard.press("Escape")
        try:
            p.goto(url)
            p.locator(".card").nth(5).wait_for()
            report["timings"]["home"]=time.perf_counter()-start
            snap("home")
            report["home_images"]=list(network_images)
            assert p.locator(".card").count()==6 and p.locator('[data-route="three"]').count()==0
            assert not p.evaluate("document.documentElement.scrollWidth>innerWidth")
            assert not any(u.endswith(("lab.png","ring.png","factory.png")) for u in network_images)
            click("#next");click("#prev")
            t=time.perf_counter()
            click('a[href="/demo#view/lab"]')
            view("lab");hd(4096)
            report["timings"]["lab_hd"]=time.perf_counter()-t
            snap("lab-hd")
            s=p.locator("#sphere")
            first=s.get_attribute("data-view")
            p.mouse.move(w*.63,h*.50);p.mouse.down();p.mouse.move(w*.35,h*.55,steps=25);p.mouse.up()
            p.mouse.wheel(0,-220);p.wait_for_timeout(250)
            assert s.get_attribute("data-view")!=first
            click("#spin");p.wait_for_timeout(1800 if video else 420)
            rotating=s.get_attribute("data-view")
            p.mouse.move(550,430);p.mouse.down();p.mouse.move(630,438,steps=10);p.mouse.up()
            stopped=s.get_attribute("data-view")
            p.wait_for_timeout(260)
            assert rotating!=stopped and s.get_attribute("data-view")==stopped and not p.locator("#spin.active").count()
            click("#spin");p.wait_for_timeout(330);assert s.get_attribute("data-view")!=stopped
            click("#reset");assert s.get_attribute("data-view")==first
            click("#full");p.wait_for_function("()=>!!document.fullscreenElement");click("#full")
            p.wait_for_function("()=>!document.fullscreenElement")
            click("#before");p.locator('[data-version="before"]').wait_for();snap("lab-original")
            click("#before");p.locator('[data-version="hd"]').wait_for()
            change("factory");hd(2048);snap("factory")
            p.reload();view("factory")
            for k in ("gallery","room","ring"):
                change(k);hd(7008 if k=="ring" else 2048);snap(k)
            p.mouse.move(600,310);p.mouse.down();p.mouse.move(w-70,310,steps=22);p.mouse.up()
            p.locator("#sphere").focus()
            def yaw():
                return float(p.locator("#sphere").get_attribute("data-view").split(",")[0])
            initial=previous=yaw()
            for i in range(72):
                p.keyboard.press("ArrowRight")
                current=yaw()
                if previous>current:
                    report["wrap"]=[previous,current]
                    snap("ring-seam")
                previous=current
            assert "wrap" in report and abs(initial-yaw())<.02
            snap("ring-rotate")
            change("clock");hd(1944);snap("flat")
            if not video:
                for k in ["factory","lab","gallery","room","ring"]*3:change(k)
            report["webgl"]=p.evaluate("""()=>{let c=document.querySelector('#sphere'),g=c.getContext('webgl');return {canvases:document.querySelectorAll('canvas').length,lost:g.isContextLost(),error:g.getError(),max:g.getParameter(g.MAX_TEXTURE_SIZE)}}""")
            report["texture"]=p.evaluate("window.textureStats")
            assert report["webgl"]["error"]==0 and report["texture"]["created"]==1
            home()
            if not backup:
                live("clock")
                if not video:live("raw1")
            else:
                assert not p.locator('[data-route="create"]').count()
            nav("labs")
            for i in ([0,3,4,5,6] if video else range(7)):
                click(f'[data-i="{i}"]')
                snap(f"module-{i}",True)
                if i in (3,5):
                    box=p.locator(".compare input").bounding_box()
                    x,y=box["x"],box["y"]+box["height"]/2
                    p.mouse.move(x+box["width"]*.5,y);p.mouse.down()
                    for f in (.12,.85,.46):p.mouse.move(x+box["width"]*f,y,steps=18)
                    p.mouse.up()
                    assert p.locator(".compare input").input_value()!="50"
                if not video:
                    for q in p.locator(".unit .shot").all():
                        q.click();p.locator("dialog[open]").wait_for();p.keyboard.press("Escape")
            nav("about");snap("about")
            nav("home");snap("end")
            report["passed"]=not report["errors"] and not report["external"] and not report["webgl"]["lost"] and all(v["response"]["ok"] for v in report["live"].values())
        except Exception as e:
            traceback.print_exc()
            report["failure"]=str(e)
            p.screenshot(path=dest/"failure.png")
        finally:
            report["timings"]["total"]=time.perf_counter()-start
            save()
            if video:
                capture.remove_listener("Page.screencastFrame",frame)
                capture.send("Page.stopScreencast")
                p.wait_for_timeout(100)
                (frames/"timestamps.json").write_text(json.dumps(timestamps+[time.time()]))
            context.close()
            browser.close()
            if video and timestamps:
                encode(frames)
        print("PASS",report.get("passed"),flush=True)
        if not report.get("passed"):sys.exit(1)

def encode(frames):
    """Hold the most recent Edge frame for its recorded duration, including processing waits."""
    import subprocess
    encoder=next((ROOT/"outputs/stage7b/pw-cache").glob("ffmpeg-*/ffmpeg-win64.exe"))
    timestamps=json.loads((frames/"timestamps.json").read_text())
    rate=20
    assert 0 < timestamps[-1]-timestamps[0] < 600
    with subprocess.Popen([str(encoder),"-loglevel","error","-y","-f","image2pipe","-r",str(rate),
                           "-vcodec","mjpeg","-i","pipe:0","-c:v","libvpx","-b:v","4M","-threads","4",
                           "-deadline","realtime","-cpu-used","5",str(R/"VisionSpace.webm")],stdin=subprocess.PIPE) as proc:
        for i,(a,b) in enumerate(zip(timestamps,timestamps[1:])):
            count=round(rate*(b-timestamps[0]))-round(rate*(a-timestamps[0]))
            if count>0:
                data=(frames/f"{i:06d}.jpg").read_bytes()
                for _ in range(count):
                    proc.stdin.write(data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")

if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),"backup" in sys.argv,"video" in sys.argv)
