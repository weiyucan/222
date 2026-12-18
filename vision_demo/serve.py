"""Loopback-only VisionSpace entry. A copied standalone directory needs only Python."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import socket
import sys
from threading import Thread
from urllib.parse import urlsplit, unquote
import webbrowser
import shutil

HERE=Path(__file__).resolve().parent
STANDALONE=(HERE/"demo_manifest.json").exists()
ROOT=HERE.parent
WEB=ROOT/"AI-Panorama-Lab/AI-Panorama-Lab"
DATA=HERE if STANDALONE else ROOT/"outputs/demo_release"
UI=HERE/"ui" if STANDALONE else WEB/"static/demo"
HOST="127.0.0.1"
sys.path.insert(0,str(HERE))
from scenes import catalogue
MODELS = HERE/"space3d" if STANDALONE else ROOT/"outputs/visionspace_3d"
UI_FILES = {"demo.css","demo.js","viewer.js","spaces.js","integration.css",
            "shell.js","gaussian.js","render.html","render.mjs"}

def local_3d():
    url=os.environ.get("VISIONSPACE_3D","").strip()
    if not url:
        return None
    try:
        u=urlsplit(url)
        if u.scheme!="http" or u.hostname not in (HOST,"localhost") or u.username or not u.port:
            return None
        with socket.create_connection((HOST,u.port),timeout=.35):
            return url
    except (OSError,ValueError):
        return None

def recent():
    """Return only generated display assets. Never expose source paths or manifests."""
    rows=[]
    for root,kind in [(DATA/"live/projects","全景项目")]:
        for folder in root.glob("*"):
            if not re.fullmatch("[a-f0-9]{32}",folder.name) or folder.resolve()!=folder:
                continue
            try:
                path=folder/"manifest.json"
                if path.resolve()!=path:
                    continue
                url=json.loads(path.read_text(encoding="utf8"))["panorama"]["output_url"]
                if not re.fullmatch(r"/api/jobs/[a-f0-9]{32}/(2048|4096)/(panorama|presentation|optimized)\.png",url):
                    continue
                result=folder/"panorama"/url.split("/")[3]/url.split("/")[4]/url.split("/")[5]
                if result.resolve()!=result or not result.is_file():
                    continue
                if path.is_file() and path.resolve()==path:
                    date=datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                    rows.append(dict(date=date,id=folder.name,url=url,type=kind))
            except (ValueError,KeyError,TypeError,OSError):
                continue
    return sorted(rows,key=lambda r:r["date"],reverse=True)[:3]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8783)
    parser.add_argument("--no-browser",action="store_true")
    parser.add_argument("--readonly",action="store_true")
    parser.add_argument("--check-startup",action="store_true")
    args=parser.parse_args()
    readonly=STANDALONE or args.readonly
    manifest=json.loads((DATA/"demo_manifest.json").read_text(encoding="utf8"))
    for name, size in manifest["assets"].items():
        asset=DATA/"assets"/name
        if not asset.is_file() or not size or asset.stat().st_size!=size:
            raise ValueError(f"缺少文件或长度不符 {asset}")
    for scene in manifest["cases"]:
        for k in ("preview_path","thumbnail_path","full_path","banner"):
            p=DATA/scene[k]
            if not p.is_file() or p.stat().st_size==0:
                raise FileNotFoundError(p)
    for p in [UI/name for name in (UI_FILES | {"index.html"}) - {"render.html","render.mjs"}]:
        if not p.is_file():
            raise FileNotFoundError(p)
    base,server=BaseHTTPRequestHandler,ThreadingHTTPServer
    if not readonly:
        sys.path[:0]=[str(WEB),str(ROOT)]
        import cv2, numpy, PIL
        os.environ["PANORAMA_PROJECTS"]=str(DATA/"live/projects")
        import app
        # Keep the stitcher's temporary-job expiry away from historical demo jobs.
        app.OUTPUT_DIR=DATA/"integrated/jobs"
        app.UPLOAD_DIR=DATA/"integrated/uploads"
        for d in (app.OUTPUT_DIR,app.UPLOAD_DIR):
            d.mkdir(parents=True,exist_ok=True)
        base,server=app.PanoramaHandler,app.QuietThreadingHTTPServer
    scenes, resources, warnings=catalogue(MODELS)
    if not all((UI/name).is_file() for name in ("render.html","render.mjs")):
        scenes, resources, warnings = [], {}, ["缺少三维渲染页面或模块"]
    print("三维资源", [s["title"] for s in scenes], *warnings,flush=True)
    capability=dict(readonly=readonly,three=None if readonly else local_3d(),
                    scenes=scenes,warnings=warnings)
    if (MODELS/"lab.jpg").is_file() and (MODELS/"lab.jpg").resolve()==MODELS/"lab.jpg":
        resources["/demo/lab.jpg"]=MODELS/"lab.jpg"
        capability["labCover"]="/demo/lab.jpg"
    if (MODELS/"lab-2k.jpg").is_file():
        resources["/demo/lab-2k.jpg"]=MODELS/"lab-2k.jpg"
        capability["labPreview"]="/demo/lab-2k.jpg"
    class Handler(base):
        def log_message(self,fmt,*values):
            logging.info(fmt,*values)
        def do_GET(self):
            if self.headers.get("Host") not in (f"{HOST}:{self.server.server_port}",f"localhost:{self.server.server_port}"):
                return self.send_error(403)
            path=unquote(urlsplit(self.path).path)
            if path in ("/demo","/demo/") or (readonly and path=="/"):
                target=UI/"index.html"
            elif path=="/demo/recent" and not readonly:
                return self.emit(json.dumps(recent()).encode(),"application/json")
            elif path=="/demo/config":
                return self.emit(json.dumps(capability).encode(),"application/json")
            elif path=="/demo/demo_manifest.json":
                target=DATA/"demo_manifest.json"
            elif path in resources:
                target=resources[path]
            elif path.startswith("/demo/") and path[6:] in UI_FILES:
                target=UI/path.split("/")[-1]
            elif re.fullmatch(r"/demo/assets/[a-zA-Z0-9_-]+\.(jpg|jpeg|png|webp)",path):
                target=DATA/path[6:]
            elif path=="/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            elif path.startswith("/demo/"):
                return self.send_error(404)
            elif not readonly:
                return super().do_GET()
            else:
                return self.send_error(404)
            if not target.is_file() or target.resolve()!=target:
                return self.send_error(404)
            mime={".js":"text/javascript",".mjs":"text/javascript",".ply":"application/octet-stream",
                  ".json":"application/json",".html":"text/html; charset=utf-8"}.get(target.suffix)
            self.emit(target,mime or mimetypes.guess_type(str(target))[0] or "application/octet-stream",
                      path.startswith("/demo/assets/") or path in resources)
        def emit(self,body,mime,cache=False):
            file=isinstance(body,Path)
            size=body.stat().st_size if file else len(body)
            policy="no-store"
            if cache:
                etag=f'"{body.stat().st_mtime_ns}-{size}"'
                if self.headers.get("If-None-Match")==etag:
                    self.send_response(304)
                    self.send_header("ETag",etag)
                    self.end_headers()
                    return
                policy="private, no-cache"
                if body.suffix in (".ply",".json"):
                    policy="private, max-age=86400, immutable"
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(size))
            self.send_header("Cache-Control",policy)
            if cache:
                self.send_header("ETag",etag)
            self.send_header("X-Content-Type-Options","nosniff")
            csp="default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'; frame-src 'self'; frame-ancestors 'self'; base-uri 'self'"
            if body==UI/"render.html":
                csp+="; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:"
            self.send_header("Content-Security-Policy",csp)
            self.end_headers()
            try:
                if file:
                    with body.open("rb") as stream:
                        shutil.copyfileobj(stream,self.wfile,256*1024)
                else:
                    self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                pass

    class ExclusiveServer(server):
        allow_reuse_address=False
        def server_bind(self):
            if hasattr(socket,"SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            super().server_bind()

    for port in (args.port,0):
        try:
            httpd=ExclusiveServer((HOST,port),Handler)
            break
        except OSError:
            if not port:
                raise
            print("端口已占用，正在选择其他空闲端口。")
    with httpd:
        url=f"http://{HOST}:{httpd.server_port}/demo"
        label="backup" if readonly else "demo"
        if args.check_startup:
            from urllib.request import build_opener, ProxyHandler
            Thread(target=httpd.serve_forever,daemon=True).start()
            try:
                client=build_opener(ProxyHandler({}))
                for suffix in ("","/config","/demo_manifest.json","/viewer.js"):
                    with client.open(url+suffix,timeout=5) as response:
                        if response.status!=200 or not response.read():
                            raise RuntimeError(url+suffix)
                print("Startup OK", url, flush=True)
            finally:
                httpd.shutdown()
            return
        (DATA/f"{label}_url.txt").write_text(url,encoding="ascii")
        print(f"VisionSpace  {'只读展示' if readonly else '本机演示'}   {url}\n按 Ctrl+C 停止本次服务。",flush=True)
        if not args.no_browser:
            def launch():
                from urllib.request import build_opener, ProxyHandler
                with build_opener(ProxyHandler({})).open(url+"/config",timeout=10) as r:
                    if r.status==200:
                        webbrowser.open(url)
            Thread(target=launch,daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("演示已结束。")

if __name__=="__main__":
    logfile=DATA/"server.log"
    logging.basicConfig(filename=logfile,encoding="utf8",level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    print("日志",logfile,flush=True)
    try:
        main()
    except Exception as exc:
        logging.exception("Startup error")
        sys.exit(f"启动失败 {exc}\n请检查文件或启动备用版。")
