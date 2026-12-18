"""Loopback-only VisionSpace entry. A copied standalone directory needs only Python."""
import argparse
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

HERE=Path(__file__).resolve().parent
STANDALONE=(HERE/"demo_manifest.json").exists()
ROOT=HERE.parent
WEB=ROOT/"AI-Panorama-Lab/AI-Panorama-Lab"
DATA=HERE if STANDALONE else ROOT/"outputs/demo_release"
UI=HERE/"ui" if STANDALONE else WEB/"static/demo"
HOST="127.0.0.1"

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
    for p in [UI/"index.html",UI/"demo.js",UI/"demo.css",UI/"viewer.js"]:
        if not p.is_file():
            raise FileNotFoundError(p)
    base,server=BaseHTTPRequestHandler,ThreadingHTTPServer
    if not readonly:
        sys.path[:0]=[str(WEB),str(ROOT)]
        import cv2, numpy, PIL
        os.environ["PANORAMA_PROJECTS"]=str(DATA/"live/projects")
        import app
        app.OUTPUT_DIR=DATA/"live/jobs"
        app.UPLOAD_DIR=DATA/"live/uploads"
        for d in (app.OUTPUT_DIR,app.UPLOAD_DIR):
            d.mkdir(parents=True,exist_ok=True)
        base,server=app.PanoramaHandler,app.QuietThreadingHTTPServer
    capability=dict(readonly=readonly,three=None if readonly else local_3d())
    class Handler(base):
        def log_message(self,fmt,*values):
            logging.info(fmt,*values)
        def do_GET(self):
            if self.headers.get("Host") not in (f"{HOST}:{self.server.server_port}",f"localhost:{self.server.server_port}"):
                return self.send_error(403)
            path=unquote(urlsplit(self.path).path)
            if path in ("/demo","/demo/") or (readonly and path=="/"):
                target=UI/"index.html"
            elif path=="/demo/config":
                return self.emit(json.dumps(capability).encode(),"application/json")
            elif path=="/demo/demo_manifest.json":
                target=DATA/"demo_manifest.json"
            elif path in ("/demo/demo.css","/demo/demo.js","/demo/viewer.js"):
                target=UI/path.split("/")[-1]
            elif re.fullmatch(r"/demo/assets/[a-zA-Z0-9_-]+\.(jpg|jpeg|png|webp)",path):
                target=DATA/path[6:]
            elif path=="/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            elif not readonly:
                return super().do_GET()
            else:
                return self.send_error(404)
            if not target.is_file():
                return self.send_error(404)
            self.emit(target.read_bytes(),mimetypes.guess_type(str(target))[0] or "application/octet-stream",
                      path.startswith("/demo/assets/"))
        def emit(self,body,mime,cache=False):
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","private, max-age=3600" if cache else "no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'")
            self.end_headers()
            try:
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
            Thread(target=webbrowser.open,args=(url,),daemon=True).start()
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
