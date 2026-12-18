"""Portable RGB panorama entry point. The scene-specific demo is separate."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from version2.diagnostics.geometry import area
from .inpaint import Lama, apply_fill


MODES = ("normal", "horizontal360", "spherical360", "auto")
TYPES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
POSE_FIELDS = {p: re.compile(rf"(?<!\S){p}([-\d.eE+]+)(?=\s)") for p in "ypr"}


def json_file(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def hugin_tool(name, config):
    if config.get("hugin_bin"):
        path=Path(config["hugin_bin"]).resolve()/name
        return str(path.with_suffix(".exe") if path.with_suffix(".exe").exists() else path)
    tool=shutil.which(name)
    if not tool:
        raise FileNotFoundError(f"Configure hugin_bin; executable not found: {name}")
    return tool


def run_tool(root, config, name, args, *, stdin=None):
    config.get("checkpoint",lambda:None)()
    def local(arg):
        text=str(arg)
        if str(root).isascii():
            return text
        return text.replace(str(root)+"/","").replace(str(root)+chr(92),"")
    argv=[hugin_tool(name,config),*map(local,args)]
    result=subprocess.run(argv,cwd=root,input=stdin,text=True,encoding="utf-8",
                          errors="replace",capture_output=True,timeout=config.get("tool_timeout",900))
    if stdin is None or result.returncode:
        (root/f"{name}.log").write_text(result.stdout+result.stderr,encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{name} failed ({result.returncode}); see {name}.log")
    return result.stdout


def scan_inputs(input_dir, root, settings):
    cache=Path(settings.get("feature_cache",root/"cache")).resolve()
    cache.mkdir(parents=True,exist_ok=True)
    normalized=root/"oriented"
    paths=sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in TYPES and p.is_file())
    sift=cv2.SIFT_create(nfeatures=1400)
    items=[]
    seen={}
    thumbs=root/"thumbnails"
    thumbs.mkdir(exist_ok=True)
    for path in paths:
        settings.get("checkpoint",lambda:None)()
        with path.open("rb") as f:
            ident=hashlib.file_digest(f,"sha256").hexdigest()
        if ident in seen:
            items.append({**seen[ident],"original_path":str(path),"validity":"duplicate"})
            continue
        try:
            with Image.open(path) as original:
                exif=original.getexif()
                orientation=exif.get(274,1)
                timestamp=exif.get(306,"")
                upright=ImageOps.exif_transpose(original) if orientation!=1 else original
                w,h=upright.size
                encoded_size=list(original.size)
                if w*h>settings.get("max_pixels",36000000):
                    raise ValueError("Image exceeds pixel limit")
                render_path=path
                if orientation!=1:
                    normalized.mkdir(exist_ok=True)
                    render_path=normalized/(ident+".jpg")
                    if not render_path.exists():
                        upright.convert("RGB").save(render_path,quality=100,subsampling=0,
                                                    exif=upright.getexif())
                elif not str(path).isascii() or not str(root).isascii():
                    normalized.mkdir(exist_ok=True)
                    render_path=normalized/(ident+path.suffix.lower())
                    if not render_path.exists():
                        try:
                            render_path.hardlink_to(path)
                        except OSError:
                            shutil.copyfile(path,render_path)
                thumb=thumbs/(ident+".jpg")
                if not thumb.exists():
                    small=upright.convert("RGB")
                    small.thumbnail((320,240))
                    small.save(thumb)
                side=min(1,settings.get("feature_side",900)/max(w,h))
                thumb_size=(max(1,round(w*side)),max(1,round(h*side)))
                key=cache/f"sift_{ident}_{thumb_size[0]}x{thumb_size[1]}.npz"
                cache_hit=key.is_file()
                if cache_hit:
                    with np.load(key,allow_pickle=False) as z:
                        points,desc,hist,quality=[z[k] for k in ("points","desc","hist","quality")]
                else:
                    img=np.asarray(upright.convert("RGB").resize(thumb_size,Image.Resampling.LANCZOS))
                    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
                    points,desc=sift.detectAndCompute(gray,None)
                    points=np.asarray([p.pt for p in points],np.float32).reshape(-1,2)
                    if desc is None:
                        desc=np.empty((0,128),dtype=np.float32)
                    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
                    hist=cv2.calcHist([hsv],[0,1],None,[12,8],[0,180,0,256]).ravel()
                    hist/=max(np.linalg.norm(hist),1)
                    quality=np.array([cv2.Laplacian(gray,cv2.CV_32F).var(),
                                      np.mean((gray<8)|(gray>247))])
                    np.savez_compressed(key,points=points,desc=desc,hist=hist,quality=quality)
            valid=len(desc)>=12
            quality_flags=[]
            if quality[0]<settings.get("blur_floor",8): quality_flags.append("blur")
            if quality[1]>=.87: quality_flags.append("exposure")
            items.append(dict(image_id=ident,original_path=str(path),render_path=str(render_path),
                              dimensions=[w,h],encoded_size=encoded_size,exif_orientation=orientation,time=str(timestamp),
                              sharpness=float(quality[0]),clipping=float(quality[1]),
                              validity="candidate" if valid else "low_quality",
                              intrinsics=None,distortion=None,pose=None,source="original_rgb",
                              scale_state="unknown",points=points,desc=desc,hist=hist,
                              feature_cache_hit=cache_hit,quality_flags=quality_flags,feature_size=thumb_size))
        except (OSError,ValueError) as error:
            items.append(dict(image_id=ident,original_path=str(path),validity="decode_failed",
                              source="original_rgb",detail=str(error)))
        seen[ident]=items[-1]
    return items


def pair_candidates(items, neighbors):
    arrays=np.stack([i["hist"] for i in items])
    similarity=arrays@arrays.T
    order=sorted(range(len(items)),key=lambda i:(items[i]["time"],items[i]["image_id"]))
    pairs=set()
    for i in range(len(items)):
        nearest=np.argsort(-similarity[i],kind="stable")
        pairs.update(tuple(sorted((i,int(j)))) for j in nearest[nearest!=i][:neighbors])
    if len({i["time"] for i in items if i["time"]})>=2:
        pairs.update(tuple(sorted(p)) for p in zip(order,order[1:]))
    return sorted(pairs)


def match_pair(a,b,bf,trace=None):
    def ratio(x,y):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(x,y,k=2) if m.distance<.75*n.distance}
    p=ratio(a["desc"],b["desc"])
    q=ratio(b["desc"],a["desc"])
    pairs=[(i,j) for i,j in p.items() if q.get(j)==i]
    if trace is not None:
        trace.update(mutual=len(pairs),reason="mutual_lt16")
    if len(pairs)<16:
        return None
    i,j=np.asarray(pairs).T
    u,v=a["points"][i],b["points"][j]
    return split_fit(a,b,u,v,a["feature_size"],b["feature_size"],trace)


def split_fit(a,b,u,v,shape_a,shape_b,trace=None):
    if len(u)<16:
        return None
    tiles=(u/np.array(shape_a)*8).astype(int)
    test=(tiles[:,0]+2*tiles[:,1])%4==0
    if trace is not None:
        trace.update(hold=int(test.sum()),train=int((~test).sum()),reason="split_support")
    if test.sum()<5 or (~test).sum()<12:
        return None
    _,inliers=cv2.findHomography(u[~test],v[~test],cv2.RANSAC,3.0)
    if trace is not None:
        trace.update(inliers=0 if inliers is None else int(inliers.sum()),reason="inliers_lt10")
    if inliers is None or int(inliers.sum())<10:
        return None
    keep=inliers.ravel().astype(bool)
    if trace is not None:
        trace.update(reason="inlier_ratio_lt45pct" if keep.mean()<.45 else "matched")
    if keep.mean()<.45:
        return None
    train=[]
    hold=[]
    for pts,item,size in ((u,a,shape_a),(v,b,shape_b)):
        native=(pts+.5)*np.array(item["dimensions"])/size-.5
        train.append(native[~test][keep])
        hold.append(native[test])
    return train,hold


def distributed_support(train,a,b):
    """A narrow strip on a repeated object cannot support an isolated camera."""
    for points,image in zip(train,(a,b)):
        uv=np.asarray(points,np.float32)/np.asarray(image["dimensions"],np.float32)
        if np.ptp(uv,axis=0).min()<.08 or cv2.contourArea(cv2.convexHull(uv))<.01:
            return False
    return True


def retry_difficult_pairs(matching, candidates, usable, settings):
    """Optionally apply one shared Aliked/LightGlue matcher to a bounded shortlist."""
    limit=settings.get("lightglue_limit",0)
    if limit<=0:
        return 0
    from version2.experiments.stage6.benchmark import load_matcher

    few=[p for p in candidates if p not in matching]
    main=set(component(len(usable),matching))
    few.sort(key=lambda p: ((p[0] in main)==(p[1] in main),
                            -float(usable[p[0]]["hist"] @ usable[p[1]]["hist"])))
    if not few:
        return 0
    infer=settings.get("matcher") or settings.get("matcher_factory",load_matcher)("aliked",settings.get("device","cpu"),1024,offline=True)
    for i,j in few[:limit]:
        if "retry_trace" in settings:
            settings["retry_trace"].append((i,j))
        settings.get("checkpoint",lambda:None)()
        a,b=usable[i],usable[j]
        u,v,_=infer(a["image_id"],b["image_id"],Path(a["render_path"]),Path(b["render_path"]),1024)
        sizes=[tuple(round(n*1024/max(r["dimensions"])) for n in r["dimensions"]) for r in (a,b)]
        result=split_fit(a,b,u,v,*sizes)
        if result is not None and (settings.get("strategy")=="classic" or distributed_support(result[0],a,b)):
            matching[i,j]=result
    return min(limit,len(few))


def component(nodes, pairs):
    remain=set(range(nodes))
    graph=defaultdict(set)
    for i,j in pairs:
        graph[i].add(j)
        graph[j].add(i)
    groups=[]
    while remain:
        stack=[min(remain)]
        seen=set()
        while stack:
            item=stack.pop()
            if item not in seen:
                seen.add(item)
                stack.extend(graph[item]-seen)
        groups.append(sorted(seen))
        remain-=seen
    return max(groups,key=len)


def select_mode(poses):
    y=np.sort(np.mod([p["yaw"] for p in poses],360))
    gap=np.max(np.diff(np.r_[y, y[0]+360]))
    pitches=[p["pitch"] for p in poses]
    if len(poses)<5 or gap>95:
        return "normal"
    return "spherical360" if np.ptp(pitches)>=55 else "horizontal360"


def estimated_camera(image_lines,index,dimensions):
    def field(i,name):
        token=re.search(rf"(?<!\S){name}(=?)([-\d.eE+]+)(?=\s)",image_lines[i])
        if not token:
            return None
        if token[1]:
            return field(int(token[2]),name)
        return float(token[2])
    hfov,kind=field(index,"v"),field(index,"f")
    shifts={k:field(index,k) for k in ("d","e","g","t")}
    lens=dict(projection_id=kind,hfov_degrees=hfov,shift_and_shear=shifts,
              source="hugin_estimate",calibrated=False)
    if kind==0 and hfov and 0<hfov<179:
        width,height=dimensions
        fx=width/(2*np.tan(np.deg2rad(hfov)/2))
        lens["nominal_pinhole_K"]=[[fx,0,(width-1)/2+(shifts["d"] or 0)],
                                   [0,fx,(height-1)/2+(shifts["e"] or 0)],[0,0,1]]
    distortion=dict(model="hugin_panotools_radial",parameters={
        k:field(index,k) for k in ("a","b","c")},source="hugin_estimate")
    return lens,distortion


def independent_check(root,config,pto,links,mapping,items):
    def project(i,xy,inverse=False):
        args=["-r"] if inverse else []
        args.extend((pto,i))
        data="".join(f"{x:.8f} {y:.8f}\n" for x,y in xy)
        return np.loadtxt(run_tool(root,config,"pano_trafo",args,stdin=data).splitlines(),ndmin=2)
    results=[]
    for (i,j),(_,hold) in links.items():
        if i not in mapping or j not in mapping:
            continue
        scores=[]
        for src,dst,u,v in [(i,j,*hold),(j,i,*hold[::-1])]:
            point=project(mapping[dst],project(mapping[src],u),inverse=True)
            valid=np.isfinite(point).all(axis=1)&(point!=-1).any(axis=1)
            width=items[dst]["dimensions"][0]
            err=np.full(len(v),np.inf)
            err[valid]=np.linalg.norm(point[valid]-v[valid],axis=1)*1500/width
            med=np.median(err)
            scores.append(dict(median=float(med) if np.isfinite(med) else None,
                               outlier_fraction=float(np.mean(err>4)),sample_count=len(v)))
        results.append(dict(pair=[items[i]["image_id"],items[j]["image_id"]],directions=scores,
                            passed=all(r["sample_count"]>=9 and r["outlier_fraction"]<=.25
                                       for r in scores)))
    return results


def generate_panorama(input_dir,output_dir,mode="auto",resolution=4096,ai_repair=True,config=None):
    """Run without a prior PTO. Return paths, provenance and explicit validation status."""
    if mode not in MODES or resolution<512 or resolution%2:
        raise ValueError("Invalid panorama mode or even resolution below 512")
    source,root=Path(input_dir).resolve(),Path(output_dir).resolve()
    if root==source or source in root.parents:
        raise ValueError("Choose an output directory outside the original input tree")
    root.mkdir(parents=True,exist_ok=True)
    config=dict(config or {})
    t=perf_counter()
    out=dict(status="failed", input_count=0, participants=[], requested_mode=mode,
             selected_mode=None,files={}, coverage=None,ai_area_sphere=0.0,
             geometry_status="rejected",visual_status="unavailable", timings={}, issues=[],
             generation="automatic", eligible_for_sfm=False)
    items=[]
    try:
        progress=config.get("progress",lambda n:None)
        progress("scan")
        visual=config.get("visual_optimization","off")
        if visual not in ("off","auto","quality") or config.get("seam_strategy","adaptive") not in ("original","graphcut","adaptive"):
            raise ValueError("Invalid visual optimization settings")
        reuse=config.get("reuse_preview")
        if reuse:
            preview=Path(reuse).resolve()
            prev=json.loads((preview/"result.json").read_text(encoding="utf-8"))
            manifest=json.loads((preview/"images.json").read_text(encoding="utf-8"))
            if (prev["status"] not in ("partial","completed") or prev["requested_mode"]!=mode
                    or prev["project_id"]!=config.get("project_id",prev["project_id"])
                    or prev["project_id"]!=manifest["project_id"]):
                raise ValueError("Preview does not match project or mode")
            expected={r["original_path"]:r["image_id"] for r in manifest["images"]}
            actual={}
            for path in source.rglob("*"):
                if path.is_file() and path.suffix.lower() in TYPES:
                    config.get("checkpoint",lambda:None)()
                    with path.open("rb") as f:
                        actual[str(path)]=hashlib.file_digest(f,"sha256").hexdigest()
            old=preview/prev["files"]["pto"]
            if (expected!=actual or hashlib.sha256(old.read_bytes()).hexdigest()!=prev["pto_sha256"]
                    or hashlib.sha256((preview/"images.json").read_bytes()).hexdigest()!=prev["manifest_sha256"]):
                raise ValueError("Input or pose snapshot changed. Regenerate preview.")
            items=manifest["images"]
            registered={r["image_id"]:r for r in items if r["validity"]=="stitched"}
            selected=prev["participants"]
            participants=[registered[key] for key in selected]
            if any(not Path(r["render_path"]).is_file() for r in participants):
                raise ValueError("Missing normalized source. Regenerate preview.")
            for key in ("participants","input_count","selected_mode","verified_edges","issues",
                        "graph_edges","candidates","selected_candidate","loop_closed","loop_matches",
                        "adjacent_links","matched_pairs","candidate_pairs","lightglue_pairs"):
                if key in prev: out[key]=prev[key]
            chosen=out["selected_mode"]
            out["cache"]=dict(features=0,skipped_extraction=len(registered),pose=True,controls=True)
            pto=root/"panorama.pto"
            run_tool(root,config,"pano_modify",[f"--canvas={resolution}x{resolution//2}",
                     f"--crop=0,{resolution},0,{resolution//2}",f"--output={pto}",old])
            shutil.copyfile(preview/"heldout.json",root/"heldout.json")
            out["timings"]=dict(scan=perf_counter()-t,match=0,solve=0)
        else:
            items=scan_inputs(source,root,config)
            usable=sorted([i for i in items if i["validity"]=="candidate"],key=lambda i:i["image_id"])
            out["input_count"]=len(items)
            out["cache"]=dict(features=sum(r["feature_cache_hit"] for r in usable),pose=False,controls=False)
            out["timings"]["scan"]=perf_counter()-t
            if len(usable)<2:
                raise ValueError("Need at least two sharp, non-duplicate images")
            start=perf_counter()
            progress("match")
            for item in usable:
                if item.get("quality_flags"):
                    out["issues"].append(item["image_id"][:8]+" "+", ".join(item["quality_flags"]))
            cv2.setRNGSeed(13)
            bf=cv2.BFMatcher()
            candidates=pair_candidates(usable,config.get("neighbors",7))
            matching={}
            for i,j in candidates:
                config.get("checkpoint",lambda:None)()
                result=match_pair(usable[i],usable[j],bf)
                if result:
                    matching[i,j]=result
            try:
                out["lightglue_pairs"]=retry_difficult_pairs(matching,candidates,usable,config) if len(component(len(usable),matching))<len(usable) else 0
            except (ImportError,OSError,ValueError,RuntimeError) as error:
                out["issues"].append(f"Selective LightGlue unavailable: {error}")
            selected=component(len(usable),matching)
            out["candidate_pairs"]=len(candidates)
            out["matched_pairs"]=len(matching)
            out["timings"]["match"]=perf_counter()-start
            start=perf_counter()
            progress("solve")
            adaptive=config.get("strategy")=="adaptive" and len(usable)>=6 and mode!="normal"
            graph=matching
            def run(tool,args,**kwargs):
                return run_tool(root,config,tool,args,**kwargs)
            if adaptive:
                from version2.panorama_engine.candidates import solve
                try:
                    selected,graph,opt=solve(root,config,usable,matching,component,run,out)
                except (ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
                    out["issues"].append(f"Alternative solver failed: {error}")
                    adaptive=False
            if len(selected)<2:
                raise ValueError("No connected component with measurable overlap")
            mapping={old:i for i,old in enumerate(selected)}
            participants=[usable[i] for i in selected]
            out["participants"]=[r["image_id"] for r in participants]
            if not adaptive:
                seed=root/"seed.pto"
                run_tool(root,config,"pto_gen",["-o",seed,*[r["render_path"] for r in participants]])
                points=root/"points.pto"
                controls=[]
                for (i,j),(train,_) in matching.items():
                    if i not in mapping or j not in mapping:
                        continue
                    for (x,y),(X,Y) in zip(*train):
                        controls.append(f"c n{mapping[i]} N{mapping[j]} x{x:.6f} y{y:.6f} X{X:.6f} Y{Y:.6f} t0")
                points.write_text(seed.read_text(encoding="utf-8-sig")+"\n"+"\n".join(controls)+"\n",encoding="utf-8")
                opt=root/"optimized.pto"
                run_tool(root,config,"autooptimiser",["-a","-o",opt,points])
            image_lines=[l for l in opt.read_text(encoding="utf-8-sig").splitlines() if l.startswith("i ")]
            poses=[{k:float(POSE_FIELDS[p].search(l)[1]) for k,p in zip(("yaw","pitch","roll"),"ypr")}
                   for l in image_lines]
            if len(poses)!=len(participants):
                raise ValueError("Optimized PTO image count differs from participant count")
            for i,(item,pose) in enumerate(zip(participants,poses)):
                lens,distortion=estimated_camera(image_lines,i,item["dimensions"])
                item.update(panorama_orientation=dict(**pose,convention="hugin_ypr_degrees",
                            validity="display_only_rotation"),validity="stitched",
                            intrinsics=lens,distortion=distortion)
            if any(abs(p["pitch"])>90.01 or not all(np.isfinite(list(p.values()))) for p in poses):
                raise ValueError("Unstable Hugin orientation. Add overlap or remove ambiguous repeated views.")
            chosen=select_mode(poses) if mode=="auto" else mode
            ordered=sorted(selected,key=lambda i:poses[mapping[i]]["yaw"])
            ring=list(zip(ordered,ordered[1:]+ordered[:1]))
            links=sum(tuple(sorted(pair)) in graph for pair in ring)
            out["adjacent_links"]=links
            out["loop_closed"]=len(ordered)>=4 and links==len(ring)
            if chosen=="horizontal360":
                from version2.source_code.matching import match_first_last
                ends=[cv2.imdecode(np.fromfile(root/"thumbnails"/(usable[i]["image_id"]+".jpg"),np.uint8),cv2.IMREAD_COLOR) for i in (ordered[0],ordered[-1])]
                out["loop_matches"]=int(match_first_last(ends))
                if not out["loop_closed"] or out["loop_matches"]<8:
                    out["issues"].append("Horizontal loop not confirmed. Showing a local panorama.")
                    chosen="normal"
            out["selected_mode"]=chosen
            pto=root/"panorama.pto"
            proj={"normal":0,"horizontal360":1,"spherical360":2}[chosen]
            fov="AUTO" if chosen=="normal" else "360" if chosen=="horizontal360" else "360x180"
            canvas=f"{resolution}x{resolution//2}"
            run_tool(root,config,"pano_modify",[f"--projection={proj}",f"--fov={fov}",
                     f"--canvas={canvas}","--output-type=NORMAL","--ldr-file=PNG",f"--output={pto}",opt])
            if adaptive:
                from version2.panorama_engine.geometry import score
                heldout=score(run,pto,matching,mapping,usable)
            else:
                heldout=independent_check(root,config,pto,matching,mapping,usable)
            json_file(root/"heldout.json",heldout)
            out["verified_edges"]=sum(r["passed"] for r in heldout)
            if not out["verified_edges"]:
                out["issues"].append("No edge met the held-out check. Inspect the diagnostic preview.")
            if mode=="auto" and chosen=="horizontal360" and not out["verified_edges"]:
                chosen=out["selected_mode"]="normal"
                run_tool(root,config,"pano_modify",["--projection=0","--fov=AUTO",f"--canvas={canvas}",
                         "--output-type=NORMAL","--ldr-file=PNG",f"--output={pto}",opt])
            if chosen=="normal":
                line=next(l for l in pto.read_text(encoding="utf-8-sig").splitlines() if l.startswith("p "))
                if float(re.search(r"\bv([0-9.]+)",line)[1])>150:
                    run_tool(root,config,"pano_modify",["--projection=1","--fov=AUTO",f"--canvas={canvas}",
                             "--output-type=NORMAL","--ldr-file=PNG",f"--output={pto}",opt])
                    out["issues"].append("Wide local Hugin canvas uses cylindrical projection to avoid extreme stretching.")
            out["timings"]["solve"]=perf_counter()-start
        progress("render")
        start=perf_counter()
        out["backend"]="hugin"
        if chosen=="normal" and (prev["backend"]=="opencv" if reuse else config.get("prefer_opencv")):
            try:
                from version2.panorama_engine.opencv_backend import render
                render(participants,resolution,root/"panorama.png",reuse=bool(reuse))
                out["backend"]="opencv"
            except (ValueError,RuntimeError,cv2.error) as error:
                out["issues"].append(f"OpenCV fallback to Hugin: {error}")
        try:
            if out["backend"]=="hugin":
                run_tool(root,config,"hugin_executor",["--stitching",f"--prefix={root/'panorama'}",pto])
        except RuntimeError:
            failed_log=root/"hugin_executor.log"
            log=failed_log.read_text(encoding="utf-8")
            no_seam=visual!="off" and "failed to detect any seam" in log and "mask is entirely black" in log
            if "excessive image overlap" not in log and not no_seam:
                raise
            shutil.copyfile(failed_log,root/"enblend_failure.log")
            fallback=root/"panorama_internal.pto"
            run_tool(root,config,"pano_modify",["--blender=INTERNAL",f"--output={fallback}",pto])
            run_tool(root,config,"hugin_executor",["--stitching",f"--prefix={root/'panorama'}",fallback])
            pto=fallback
            out["issues"].append("Enblend returned an empty seam. Internal blending generated a diagnostic preview."
                if no_seam else "Enblend rejected excessive overlap. Internal blending generated a diagnostic preview.")
        with Image.open(root/"panorama.png") as im:
            arr=np.asarray(im.convert("RGBA"))
        valid=arr[:,:,3]>0
        if not valid.any():
            raise ValueError("No valid projected pixels")
        out["dimensions"]=[int(arr.shape[1]),int(arr.shape[0])]
        from version2.panorama_engine.evidence import gaps
        out["real_gaps"]=gaps(valid,chosen)
        if chosen!="normal":
            out["missing_sectors"]=[dict(yaw=[-180+30*j,-150+30*j],band=band)
                for band,strip in zip(("upper","middle","lower"),np.array_split(valid,3))
                for j,region in enumerate(np.array_split(strip,12,axis=1)) if region.mean()<.65]
        Image.fromarray(valid.astype(np.uint8)*255).save(root/"valid.png")
        out["files"].update(panorama="panorama.png",valid_mask="valid.png",pto=pto.name,holdout="heldout.json")
        out["pto_sha256"]=hashlib.sha256(pto.read_bytes()).hexdigest()
        out["coverage"]=dict(pixel=float(valid.mean()),sphere=area(valid) if chosen=="spherical360" else None)
        out["status"]="completed" if len(selected)==len(items) else "partial"
        out["visual_status"]="pending_review"
        if len(selected)<len(items):
            out["issues"].append("Some inputs were excluded by quality or connectivity; consult image records.")
        if chosen=="spherical360" and not valid.all():
            out["status"]="partial"
            out["issues"].append("Real sphere coverage is incomplete. See missing_sectors.")
        if chosen!=mode and mode!="auto":
            out["status"]="partial"
        if ai_repair and chosen!="spherical360":
            out["issues"].append("LaMa is available only for spherical polar gaps.")
        out["timings"]["render"]=perf_counter()-start
        if visual!="off":
            from version2.panorama_engine.visual import enhance
            arr=enhance(root,pto,out,arr,config,run_tool)
        if ai_repair and chosen=="spherical360" and not valid.all():
            start=perf_counter()
            progress("repair")
            weights=config.get("lama_weights")
            from .inpaint import CAP_RADIUS_DEG
            rows=np.where(~valid)[0]
            unsupported=np.any(np.minimum(rows+.5,len(valid)-rows-.5)*180/len(valid)>=CAP_RADIUS_DEG-1)
            if unsupported:
                out["issues"].append("Gaps extend beyond polar support. Add overlapping photos instead.")
            elif not weights and config.get("lama_session") is None:
                out["issues"].append("No LaMa weights configured; preserve real coverage mask.")
            else:
                try:
                    model=config.get("lama_session") or config.get("lama_factory",Lama)(Path(weights),config.get("cpu_threads",3))
                    presentation,hole=apply_fill(arr,model,root,resolution>2048)
                    Image.fromarray(presentation).save(root/"presentation.png")
                    Image.fromarray(hole.astype(np.uint8)*255).save(root/"ai_mask.png")
                    out["ai_area_sphere"]=area(hole)
                    out["files"].update(presentation="presentation.png",ai_mask="ai_mask.png")
                    out["presentation_provenance"]="ai_visual_completion"
                except (OSError,ValueError,RuntimeError,ImportError) as error:
                    out["issues"].append(f"LaMa unavailable for this input: {error}")
            out["timings"]["repair"]=perf_counter()-start
    except (OSError,ValueError,RuntimeError,cv2.error,subprocess.TimeoutExpired) as error:
        out["issues"].append(str(error))
        out["suggestions"]=["Check image overlap and exposure, input paths, and the Hugin binary directory."]
    from version2.panorama_engine.evidence import validation
    rows=json.loads((root/"heldout.json").read_text(encoding="utf-8")) if out["status"]!="failed" else None
    if rows is not None and out.get("backend")=="hugin" and chosen=="spherical360":
        from version2.panorama_engine.adaptive_validation import attach
        def timed_tool(name,args,timeout,**kwargs):
            opts = dict(config,tool_timeout=min(timeout,config.get("tool_timeout",900)))
            return run_tool(root,opts,name,args,**kwargs)
        scheduled = [] if reuse else [(usable[i]["image_id"],usable[j]["image_id"]) for i,j in candidates]
        out["verified_edges"] = sum(r["passed"] for r in rows)
        rows = attach(root,out,participants,scheduled,rows,config,preview if reuse else None,
                      timed_tool,lambda a,b,trace: match_pair(a,b,bf,trace))
    out["validation"]=validation(out,rows)
    image_records=[{k:v for k,v in r.items() if k not in {"points","desc","hist"}} for r in items]
    project_id=config.get("project_id") or hashlib.sha256(
        "\n".join(sorted({r["image_id"] for r in items})).encode()).hexdigest()[:24]
    for row in image_records:
        row["K"]=(row.get("intrinsics") or {}).get("nominal_pinhole_K")
        row.update(R=None,t=None,translation_valid=False,scale_state="unknown",
                   pose_valid=False,parameter_source="hugin_estimate" if row.get("intrinsics") else None)
        if row.get("validity")=="candidate": row["validity"]="unconnected"
    if out["status"]=="failed":
        out["attempted_component"]=out["participants"]
        out["participants"]=[]
        for row in image_records:
            if row["validity"]=="stitched": row["validity"]="render_failed"
    out["used_images"]=out["participants"]
    out["excluded_images"]=[dict(image_id=r["image_id"],reason=r["validity"]) for r in image_records if r["validity"]!="stitched"]
    out["project_id"]=project_id
    json_file(root/"images.json",dict(schema_version=1, project_id=project_id,
              coordinate_convention="image x right, image y down, EXIF-upright pixel centers",
              pose_transform_direction=None, images=image_records))
    out["files"]["camera_manifest"]="images.json"
    out["manifest_sha256"]=hashlib.sha256((root/"images.json").read_bytes()).hexdigest()
    out["issues"]=list(dict.fromkeys(out["issues"]))
    out["resources"]={"output_bytes":sum(f.stat().st_size for f in root.rglob("*") if f.is_file())}
    try:
        import psutil
        info=psutil.Process().memory_info()
        out["resources"]["worker_rss_bytes"]=info.rss
        out["resources"]["worker_peak_bytes"]=getattr(info,"peak_wset",None)
    except (ImportError,OSError):
        pass
    out["timings"]["total"]=perf_counter()-t
    json_file(root/"result.json",out)
    return out


def preview_and_submit(executor, input_dir, output_dir, *, preview_width=1024,
                       resolution=4096, mode="auto", ai_repair=True, config=None):
    """Return the preview result and a Future owned by the caller's executor."""
    root=Path(output_dir)
    options=dict(config or {})
    options.setdefault("feature_cache",root/"features")
    preview=generate_panorama(input_dir,root/"preview",mode,preview_width,False,options)
    if preview["status"]=="failed":
        return preview,None
    options["reuse_preview"]=root/"preview"
    return preview,executor.submit(generate_panorama,input_dir,root/"hd",mode,
                                   resolution,ai_repair,options)


if __name__=="__main__":
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir",type=Path)
    parser.add_argument("output_dir",type=Path)
    parser.add_argument("--mode",choices=MODES,default="auto")
    parser.add_argument("--resolution",type=int,default=4096)
    parser.add_argument("--hugin-bin",type=Path)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--lama-weights",type=Path)
    args=parser.parse_args()
    options={k:v for k,v in {"hugin_bin":args.hugin_bin,"feature_cache":args.cache,
              "lama_weights":args.lama_weights}.items() if v is not None}
    output=generate_panorama(args.input_dir,args.output_dir,args.mode,args.resolution,bool(args.lama_weights),options)
    print(json.dumps(output,ensure_ascii=False,indent=2))
