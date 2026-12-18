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
if str(BASE) not in sys.path: sys.path.insert(0,str(BASE))
from version2.experiments.stage7.integration import checked_original, project_views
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
    data=dict(project_id=pid,schema_version=1,images=[],jobs=[],reconstruction={"status":"not_generated"})
    save(folder/"manifest.json",data)
    return data


def upload(folder,data,body,headers):
    group=headers.get("X-Group","panorama")
    if group not in GROUPS:
        raise ValueError("无效分组")
    ident=hashlib.sha256(body).hexdigest()
    for r in data["images"]:
        if r["image_id"]==ident:
            checked_original(folder,r)
            if group not in r.setdefault("groups",[]): r["groups"].append(group)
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
        row=dict(image_id=ident,sha256=ident,name=unquote(headers.get("X-Name","image"))[:180],
                 source="original_rgb",groups=[group],pixels=im.width*im.height,
                 dimensions=list(upright.size),exif_orientation=im.getexif().get(274,1),
                 original_path="images/"+ident+"."+EXT[im.format],thumbnail="thumbnails/"+ident+".jpg")
        upright.thumbnail((320,240))
        upright.convert("RGB").save(folder/row["thumbnail"],quality=85)
    # Removal only detaches a row. Never truncate a retained original on re-upload.
    path=folder/row["original_path"]
    if path.resolve() != path.absolute():
        raise ValueError("Invalid original storage path")
    try:
        with path.open("xb") as stream:
            stream.write(body)
    except FileExistsError:
        checked_original(folder,row)
    data["images"].append(row)
    return row


def state_path(jid):
    return ROOT/"_jobs"/(jid+".json")


def quality_fields(dest,r):
    """Support cached v1 outputs without rewriting their manifests or jobs."""
    if str(BASE) not in sys.path: sys.path.insert(0,str(BASE))
    from version2.panorama_engine.evidence import gaps,validation
    import numpy as np
    evidence=r.get("validation")
    if evidence is None:
        log=dest/"heldout.json"
        evidence=validation(r,read(log) if log.is_file() else None)
    missing=r.get("real_gaps")
    if missing is None and r.get("selected_mode")=="spherical360" and (dest/"valid.png").is_file():
        with Image.open(dest/"valid.png") as im:
            missing=gaps(np.asarray(im.convert("L"))>0,"spherical360")
    projection=None
    if r.get("backend")=="opencv":
        projection="spherical_crop"
    elif r.get("backend")=="hugin":
        path=dest/r["files"].get("pto","panorama.pto")
        if path.is_file():
            match=re.search(r"^p f(\d+)\b",path.read_text(encoding="utf-8-sig"),re.M)
            if match:
                projection={"0":"rectilinear","1":"cylindrical","2":"equirectangular"}.get(match[1])
    return dict(validation=evidence,real_gaps=missing,projection=projection,
                adaptive_validation=r.get("adaptive_validation"),
                geometry_status=r["geometry_status"],visual_status=r["visual_status"])


def public_job(jid):
    job=read(state_path(jid))
    if "validation" not in job and job.get("output_url"):
        width=job["output_url"].split("/")[-2]
        if width in ("2048","4096"):
            dest=ROOT/job["project_id"]/"panorama"/jid/width
            if (dest/"result.json").is_file():
                job.update(quality_fields(dest,read(dest/"result.json")))
                if (dest/"valid.png").is_file():
                    job["valid_mask_url"]=f"/api/jobs/{jid}/{width}/valid.png"
    return job


def record_panorama(folder,jid,width,public):
    with LOCK:
        manifest=read(folder/"manifest.json")
        manifest["panorama"]={k:public[k] for k in (
            "projection","original_url","output_url","valid_mask_url","ai_mask_url",
            "validation","geometry_status","visual_status","used_images")}
        if public.get("adaptive_validation") is not None:
            manifest["panorama"]["adaptive_validation"]=public["adaptive_validation"]
        if public.get("visual_optimization") is not None:
            manifest["panorama"].update(visual_optimization=public["visual_optimization"],
                                        optimized_url=public["optimized_url"])
        manifest["panorama"].update(job_id=jid,width_request=width,eligible_for_sfm=False)
        save(folder/"manifest.json",manifest)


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
            for view in project_views(folder/"manifest.json","panorama"):
                shutil.copyfile(view.path,snapshot/view.path.name)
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
                options.update(job.get("visual_options",{}))
                dest=root/str(width)
                if width==4096:
                    options["reuse_preview"]=root/"2048"
                repair=job["ai_repair"] and width==job["resolution"]
                r=generate_panorama(snapshot,dest,job["requested_mode"],width,repair,options)
                checkpoint()
                if r["status"]=="failed":
                    if not job.get("preview_url"):
                        publish(**quality_fields(dest,r))
                    raise ValueError(" / ".join(r["issues"]+r.get("suggestions",[])))
                files=r["files"]
                url="/api/jobs/"+jid+"/"+str(width)+"/"
                public=dict(mode=r["selected_mode"],used_images=r["participants"],excluded_images=r["excluded_images"],
                            real_coverage=r["coverage"],ai_repaired_ratio=r["ai_area_sphere"],
                            **quality_fields(dest,r),valid_mask_url=url+"valid.png",
                            cache=r.get("cache"),selected_candidate=r.get("selected_candidate"),
                            resources=r["resources"],warnings=r["issues"],dimensions=r["dimensions"],timings=r["timings"],
                            missing_sectors=r.get("missing_sectors",[]),backend=r["backend"],
                            output_url=url+files.get("presentation",files.get("optimized","panorama.png")),original_url=url+"panorama.png",
                            visual_optimization=r.get("visual_optimization"),
                            optimized_url=url+"optimized.png" if "optimized" in files else None,
                            ai_mask_url=url+"ai_mask.png" if "ai_mask" in files else None,
                            result_status=r["status"],verified_edges=r["verified_edges"])
                if width==2048:
                    public["preview_timings"]=r["timings"]
                    public["preview_url"]=public["output_url"]
                    public["preview_original_url"]=public["original_url"]
                    public["preview_optimized_url"]=public["optimized_url"]
                record_panorama(folder,jid,width,public)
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
    match=re.fullmatch("/api/jobs/("+ID+r")(?:/(cancel|(?:2048|4096)/(?:presentation|panorama|optimized|ai_mask|valid)\.png))?",path)
    if match:
        jid,action=match.groups()
        job=public_job(jid) if not action else read(state_path(jid))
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
        if action=="results": return {"results":[public_job(j) for j in data["jobs"]]}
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
            count=sum(r.get("source")=="original_rgb" and "panorama" in r.get("groups",[]) for r in data["images"])
            if count<2: raise ValueError("请至少上传两张不同的全景照片")
            profile=opts.get("profile","fast" if width==2048 and count>12 else "quality")
            if profile not in ("fast","quality"): raise ValueError("无效处理配置")
            if len(ACTIVE)>=4: raise ValueError("队列已满，请稍后重试")
            jid=uuid.uuid4().hex
            result=dict(job_id=jid,project_id=pid,requested_mode=mode,status="queued",
                        resolution=width,input_count=count,progress=0,profile=profile,ai_repair=opts.get("ai_repair") is True)
            visual=opts.get("visual_optimization","off")
            if visual not in ("off","auto","quality"): raise ValueError("无效增强配置")
            if visual!="off":
                result["visual_options"]=dict(visual_optimization=visual,
                    local_mesh=opts.get("local_mesh",visual=="quality") is True,
                    seam_strategy="adaptive" if opts.get("smart_seam",True) is True else "graphcut",
                    exposure_compensation=opts.get("exposure_compensation",True) is True)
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

