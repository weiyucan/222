"""Loopback-only project API. Opaque project/job IDs are local capability URLs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from urllib.parse import unquote
import uuid

from PIL import Image, ImageOps

BASE=Path(__file__).resolve().parents[2]
ROOT=Path(os.getenv("PANORAMA_PROJECTS",BASE/"outputs"/"stage7a"/"projects")).resolve()
LOCK=threading.RLock()
QUEUE=ThreadPoolExecutor(1,thread_name_prefix="pano")
ACTIVE={}
ID=r"[a-f0-9]{32}"
MAX_FILES=80
GROUPS=("panorama","depth","reconstruction")
EXT={"JPEG":"jpg","PNG":"png","WEBP":"webp"}


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def free():
    ROOT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(ROOT).free<3*1024**3:
        raise ValueError("磁盘剩余不足 3 GB")


def create():
    free()
    pid=uuid.uuid4().hex
    folder=ROOT/pid
    for name in ("images","thumbnails","panorama","depth","reconstruction","cache","logs"):
        (folder/name).mkdir(parents=True)
    data=dict(project_id=pid,schema_version=1,images=[],jobs=[])
    save(folder/"manifest.json",data)
    return data


def upload(folder,data,body,headers):
    group=headers.get("X-Group","panorama")
    if group not in GROUPS:
        raise ValueError("无效分组")
    ident=hashlib.sha256(body).hexdigest()
    for r in data["images"]:
        if r["image_id"]==ident:
            if group not in r["groups"]: r["groups"].append(group)
            return dict(**r,duplicate=True)
    if len(data["images"])>=MAX_FILES:
        raise ValueError("每项目最多 80 张")
    free()
    with Image.open(BytesIO(body)) as im:
        if im.format not in EXT or im.width*im.height>36000000 or getattr(im,"n_frames",1)!=1:
            raise ValueError("需要单帧 JPG、PNG 或 WebP，每张至多 3600 万像素")
        if sum(r["pixels"] for r in data["images"])+im.width*im.height>900000000:
            raise ValueError("项目像素总量超限")
        im.load()
        upright=ImageOps.exif_transpose(im)
        row=dict(image_id=ident,name=unquote(headers.get("X-Name","image"))[:180],
                 source="original_rgb",groups=[group],pixels=im.width*im.height,
                 dimensions=list(upright.size),exif_orientation=im.getexif().get(274,1),
                 original_path="images/"+ident+"."+EXT[im.format],thumbnail="thumbnails/"+ident+".jpg")
        upright.thumbnail((320,240))
        upright.convert("RGB").save(folder/row["thumbnail"],quality=85)
    (folder/row["original_path"]).write_bytes(body)
    data["images"].append(row)
    return row


def state_path(jid):
    return ROOT/"_jobs"/(jid+".json")


def work(folder,job,stop,slots):
    start=time.monotonic()
    jid=job["job_id"]
    def checkpoint():
        if stop.is_set(): raise InterruptedError("任务已取消")
        if time.monotonic()-start>1800: raise TimeoutError("任务超过 30 分钟")
    def publish(**updates):
        with LOCK:
            job.update(updates,elapsed_seconds=round(time.monotonic()-start,2))
            save(state_path(jid),job)
            save(folder/"logs"/(jid+".json"),job)
    try:
        checkpoint()
        if str(BASE) not in sys.path: sys.path.insert(0,str(BASE))
        from version2.panorama_engine import generate_panorama
        with slots:
            free()
            root=folder/"panorama"/jid
            snapshot=root/"input"
            snapshot.mkdir(parents=True)
            for row in read(folder/"manifest.json")["images"]:
                if "panorama" not in row["groups"]: continue
                source=folder/row["original_path"]
                target=snapshot/source.name
                try: target.hardlink_to(source)
                except OSError: shutil.copyfile(source,target)
            for width in ([2048,4096] if job["resolution"]==4096 else [2048]):
                checkpoint()
                def progress(stage):
                    checkpoint()
                    n=dict(scan=5,match=20,solve=40,render=60,repair=85)[stage]
                    if job["resolution"]==4096: n=n//2+(50 if width==4096 else 0)
                    publish(status="running",progress=n,stage=stage,current_width=width)
                options=dict(project_id=folder.name,feature_cache=folder/"cache",checkpoint=checkpoint,
                             progress=progress,lama_weights=os.getenv("LAMA_WEIGHTS",BASE/"models/lama/lama_fp32.onnx"))
                if job["profile"]=="fast":
                    options.update(full_search=False,exposure=False)
                dest=root/str(width)
                if width==4096:
                    options["reuse_preview"]=root/"2048"
                repair=job["ai_repair"] and width==job["resolution"]
                r=generate_panorama(snapshot,dest,job["requested_mode"],width,repair,options)
                checkpoint()
                if r["status"]=="failed":
                    raise ValueError(" / ".join(r["issues"]+r.get("suggestions",[])))
                files=r["files"]
                url="/api/jobs/"+jid+"/"+str(width)+"/"
                public=dict(mode=r["selected_mode"],used_images=r["participants"],excluded_images=r["excluded_images"],
                            real_coverage=r["coverage"],ai_repaired_ratio=r["ai_area_sphere"],
                            geometry_status=r["geometry_status"],visual_status=r["visual_status"],
                            cache=r.get("cache"),selected_candidate=r.get("selected_candidate"),
                            resources=r["resources"],warnings=r["issues"],dimensions=r["dimensions"],timings=r["timings"],
                            missing_sectors=r.get("missing_sectors",[]),backend=r["backend"],
                            output_url=url+files.get("presentation","panorama.png"),original_url=url+"panorama.png",
                            ai_mask_url=url+"ai_mask.png" if "ai_mask" in files else None,
                            result_status=r["status"],verified_edges=r["verified_edges"])
                if width==2048:
                    public["preview_timings"]=r["timings"]
                    public["preview_url"]=public["output_url"]
                publish(**public)
            publish(status=r["status"],progress=100,stage="done")
    except Exception as exc:
        status="cancelled" if stop.is_set() else "partial" if job.get("preview_url") else "failed"
        publish(status=status,error=str(exc)[:500],stage=status)
    finally:
        with LOCK: ACTIVE.pop(jid,None)


def dispatch(handler,path,respond,length=None):
    if handler.client_address[0] not in ("127.0.0.1","::1"):
        return respond(handler,{"error":"仅限本机"},403)
    post=length is not None
    try:
        if post:
            if handler.headers.get("X-Panorama")!="1" or length>24*1024**2:
                handler.close_connection=True
                return respond(handler,{"error":"请使用项目页面，单张上限 24 MB"},400)
            body=handler.rfile.read(length)
            if len(body)!=length: raise ValueError("上传不完整")
        with LOCK:
            result=route(handler,path,body if post else None)
        if isinstance(result,Path):
            return handler._serve_file(result,cache_control="no-store")
        return respond(handler,result)
    except FileNotFoundError:
        return handler._not_found()
    except (ValueError,OSError,Image.DecompressionBombError,TypeError,SyntaxError) as exc:
        return respond(handler,{"error":str(exc)[:240]},400)


def route(handler,path,body):
    if path=="/api/projects" and body is not None:
        return create()
    match=re.fullmatch("/api/jobs/("+ID+r")(?:/(cancel|(?:2048|4096)/(?:presentation|panorama|ai_mask)\.png))?",path)
    if match:
        jid,action=match.groups()
        job=read(state_path(jid))
        if action=="cancel" and body is not None:
            if jid in ACTIVE: ACTIVE[jid][1].set()
            return job
        if body is None and not action:
            if job["status"] in ("queued","running") and jid not in ACTIVE:
                job.update(status="failed",error="服务中断，请重试")
            return job
        if body is None and action and action!="cancel":
            return ROOT/job["project_id"]/"panorama"/jid/action
        raise FileNotFoundError
    match=re.fullmatch("/api/projects/("+ID+r")(?:/(images|panorama|results|remove|thumbnails/[a-f0-9]{64}\.jpg))?",path)
    if not match: raise FileNotFoundError
    pid,action=match.groups()
    folder=ROOT/pid
    data=read(folder/"manifest.json")
    if body is None:
        if not action: return data
        if action=="results": return {"results":[read(state_path(j)) for j in data["jobs"]]}
        if action.startswith("thumbnails/"): return folder/action
        raise FileNotFoundError
    if any(v[0]==pid for v in ACTIVE.values()): raise ValueError("任务运行中，请稍后再修改")
    if action=="images":
        result=upload(folder,data,body,handler.headers)
    else:
        opts=json.loads(body)
        if not isinstance(opts,dict): raise ValueError("需要 JSON 对象")
        if action=="remove":
            data["images"]=[r for r in data["images"] if r["image_id"]!=opts.get("image_id")]
            result=data
        elif action=="panorama":
            free()
            mode=opts.get("mode","auto")
            width=opts.get("resolution",2048)
            if mode not in ("auto","normal","horizontal360","spherical360") or width not in (2048,4096):
                raise ValueError("无效拼接参数")
            count=sum("panorama" in r["groups"] for r in data["images"])
            if count<2: raise ValueError("请至少上传两张不同的全景照片")
            profile=opts.get("profile","fast" if width==2048 and count>12 else "quality")
            if profile not in ("fast","quality"): raise ValueError("无效处理配置")
            if len(ACTIVE)>=4: raise ValueError("队列已满，请稍后重试")
            jid=uuid.uuid4().hex
            result=dict(job_id=jid,project_id=pid,requested_mode=mode,status="queued",
                        resolution=width,input_count=count,progress=0,profile=profile,ai_repair=opts.get("ai_repair") is True)
            state_path(jid).parent.mkdir(exist_ok=True)
            data["jobs"].append(jid)
            save(folder/"manifest.json",data)
            save(state_path(jid),result)
            stop=threading.Event()
            ACTIVE[jid]=(pid,stop)
            QUEUE.submit(work,folder,result.copy(),stop,handler.server.job_slots)
            return result
        else: raise FileNotFoundError
    save(folder/"manifest.json",data)
    return result

