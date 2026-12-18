"""Real Edge camera and lifecycle regression. Requires a running integrated server."""
import json
from pathlib import Path
import sys
from time import perf_counter
from playwright.sync_api import sync_playwright

out=Path(sys.argv[1])
shots=out/'screenshots'
shots.mkdir(exist_ok=True,parents=True)
base=(Path(__file__).resolve().parents[1]/'outputs/demo_release/demo_url.txt').read_text()
report=dict(url=base,cycles=[],errors=[],ply=[],external=[])
def record():
    (out/'cycles.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')

with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge')
    context=browser.new_context(viewport=dict(width=1366,height=768),service_workers='block')
    p=context.new_page()
    p.set_default_timeout(20000)
    report['browser']=browser.version
    p.on('request',lambda r:report['external'].append(r.url) if r.url.startswith(('http:','https:')) and not r.url.startswith(base.split('/demo')[0]+'/') else None)
    p.on('pageerror',lambda e:report['errors'].append(str(e)))
    p.on('console',lambda m:report['errors'].append(m.text[:250]) if m.type=='error' else None)
    def response(r):
        if r.url.endswith('.ply'):
            report['ply'].append([r.status,r.headers.get('content-length')])
    p.on("response",response)
    cdp=context.new_cdp_session(p)
    cdp.send('Performance.enable')
    def metrics():
        cdp.send('HeapProfiler.collectGarbage')
        counts=cdp.send('Memory.getDOMCounters')
        counts.update(cdp.send('Runtime.getHeapUsage'))
        counts.update(workers=len(p.workers),frames=len(p.frames))
        return counts
    def shot(name):
        p.screenshot(path=shots/(name+'.jpg'),quality=92)
    def click(selector):
        p.locator(selector).first.click()
    def ready(s):
        p.locator('#viewer[data-scene="'+s+'"]').wait_for(timeout=65000)
    def pose():
        return p.frames[1].evaluate('sceneAPI.pose()')
    def drag(button,x,y):
        p.mouse.move(620,371);p.mouse.down(button=button)
        p.mouse.move(620+x,371+y,steps=8);p.mouse.up(button=button);p.wait_for_timeout(460)
    def wait(q):
        p.locator(q).wait_for()
    def view():
        return p.get_attribute('#sphere','data-view')
    try:
        p.goto(base,wait_until='networkidle')
        report['home']=p.evaluate("""()=>{const r=performance.getEntriesByType('resource'),n=performance.getEntriesByType('navigation')[0];
        return {ms:Math.max(n.loadEventEnd,...r.map(x=>x.responseEnd)),bytes:r.reduce((a,e)=>a+e.transferSize,n.transferSize),resources:r.map(x=>x.name)}}""")
        report['initial']=metrics()
        for i in range(5):
            t=perf_counter()
            click('#enter');ready('lab')
            row={'iteration':i+1,'panorama_s':perf_counter()-t}
            if i==0:
                assert p.get_attribute('#sphere','data-width')=='2048'
                t=perf_counter();click('#hd');wait('#sphere[data-version=hd]');row['hd_s']=perf_counter()-t
                drag('left',114,51);p.mouse.wheel(0,-130);p.wait_for_timeout(230)
                shot('switch-before')
            before=view()
            t=perf_counter();click('#toThree');ready('room2')
            row['entry_s']=perf_counter()-t
            f=p.frames[1]
            row['stats']=f.evaluate('sceneAPI.stats')
            row['resource']=f.evaluate('''performance.getEntriesByType("resource").filter(x=>x.name.endsWith(".ply")).map(x=>[x.transferSize,x.duration,x.decodedBodySize])''')
            assert row['stats']['splats']==346155 and len(row['resource'])==1
            assert p.locator('iframe').count()==1
            row['loaded']=metrics()
            if i==0:
                a=pose();shot('default')
                drag('left',49,-8);b=pose();shot('rotate')
                assert a['q']!=b['q']
                click('#reset');p.wait_for_timeout(520);shot('pan-start');b=pose()
                drag('right',-114,0);c=pose();shot('pan')
                assert b['p']!=c['p']
                p.mouse.wheel(0,-200);p.wait_for_timeout(500);z=pose();shot('zoom')
                assert z['p']!=c['p']
                report['interactions']=[a,b,c,z]
                click('#full');p.wait_for_timeout(500);assert p.evaluate('!!document.fullscreenElement')
                shot('fullscreen');click('#full')
                click('#refs');p.evaluate('Promise.all([...document.querySelectorAll("#tray img")].map(x=>x.decode()))');shot('refs')
                click('[data-id="36"]');p.wait_for_timeout(500)
                assert pose()['index']==36
                drag('left',10,0);assert pose()['index']==36
                click('#tour');p.wait_for_timeout(790);shot('tour-1')
                report['cadence']=f.evaluate('''()=>new Promise(resolve=>{let n=0,t=performance.now(),start=roomViewer.renderer.info.render.frame;
                function tick(a){n++;if(a-t>=2400)resolve({ms:a-t,raf:n,draws:roomViewer.renderer.info.render.frame-start});else requestAnimationFrame(tick)}requestAnimationFrame(tick)})''')
                shot('tour-2');click('#tour');p.wait_for_timeout(180)
                paused=pose();p.wait_for_timeout(240);assert pose()==paused
                click('#tour');p.wait_for_timeout(440);drag('left',8,0)
                assert p.is_hidden('#stopTour')
                click('#reset');p.wait_for_timeout(420)
                assert max(abs(a-b) for a,b in zip(pose()['p'],a['p']))<.00001
                click('#refs');click('[data-id="39"]');p.wait_for_timeout(450)
                saved=pose()
            elif i==1:
                assert max(abs(a-b) for a,b in zip(pose()['p'],saved['p']))<.00001
                click('#reset');p.wait_for_timeout(500)
            elif i in (2,3,4):
                w,h=[(1600,900),(1920,1080),(390,844)][i-2]
                p.set_viewport_size(dict(width=w,height=h));p.wait_for_timeout(460);shot('model-'+str(w))
                p.set_viewport_size(dict(width=1366,height=768));p.wait_for_timeout(250)
            click('#toPano');ready('lab')
            assert view()==before and p.get_attribute('#sphere','data-version')=='hd'
            if i==0:shot('switch-after')
            click('#vbar a');wait('#enter');p.wait_for_timeout(400)
            row['after']=metrics()
            assert len(p.frames)==1 and not p.locator('#model').count()
            report['cycles'].append(row);record();print(i+1,row['entry_s'],row['after'],flush=True)
        click('#enter3');wait('#model');click('#vbar a');wait('#enter')
        assert not p.locator('iframe').count()
        p.go_back();ready('room2');p.reload();ready('room2');p.go_forward();wait('#enter')
        report['history']=True
        p.locator('#enter3').evaluate('(a)=>{a.click();a.click();a.click()}')
        ready('room2');assert p.locator('iframe').count()==1
        click('#vbar a');wait('#enter')
        report['normalErrors']=report['errors'][:]
        p.route('**/*.ply',lambda r:r.fulfill(status=404,body='missing'))
        click('#enter3');p.locator('#retry').wait_for(timeout=95000);shot('failed-model')
        click('#loading button:last-child');shot('static')
        p.unroute('**/*.ply')
        click('#retry');ready('room2');click('#vbar a');wait('#enter')
        report['retry']=True
    except Exception:
        shot('cycle-error');print(p.locator('body').inner_text()[-450:]);raise
    finally:
        record();browser.close()
