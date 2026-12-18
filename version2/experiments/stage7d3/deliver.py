"""Build comparison sheets from exact recorded renders. ROIs are evaluation-only."""
from pathlib import Path
import sys, csv, shutil, hashlib, json
import cv2
import numpy as np
from PIL import Image
from version2.tests.test_stage7d3 import synthetic, known, tracks, solve

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

def view(im, yaw, pitch, size=600):
    y,x=np.indices((size,size),dtype=np.float32)
    x,y=[(v+.5)*2/size-1 for v in (x,y)]
    a,b=np.radians([yaw,pitch])
    z=np.cos(b)+y*np.sin(b)
    v=np.cos(b)*y-np.sin(b)
    u=(np.arctan2(x,z)+a)/(2*np.pi)+.5
    v=np.arctan2(v,np.sqrt(x*x+z*z))/np.pi+.5
    return cv2.remap(im, ((u%1)*im.shape[1]-.5).astype('float32'),
                     (v*im.shape[0]-.5).clip(0,len(im)-1).astype('float32'),
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

def sheet(images, path, columns=2, quality=97):
    rows=[np.hstack(images[i:i+columns]) for i in range(0,len(images),columns)]
    Image.fromarray(np.vstack(rows)).save(path,quality=quality)

def controlled(root):
    a,b=synthetic()
    _,ok=known()
    p=tracks(a[:,:,0],b[:,:,0],ok)
    field,log=solve(p,ok,np.zeros(ok.shape,np.float32))
    if field is None:
        raise ValueError(log)
    y,x=np.indices(ok.shape,np.float32)
    fixed=cv2.remap(b,x+field[:,:,0],y+field[:,:,1],cv2.INTER_LINEAR)
    mix=[cv2.addWeighted(a,.5,im,.5,0) for im in (b,fixed)]
    sheet([a,b,*mix],root/"comparison/synthetic.png")
    log.update(region="x195:289 y95:158", foreground_mae=[float(cv2.absdiff(a,im)[95:158,195:289].mean()) for im in mix],
               background_modified=int(np.any(b[~ok]!=fixed[~ok],axis=1).sum()), actual_shift=[2,0])
    (root/"metrics/synthetic.json").write_text(json.dumps(log,indent=2))

def deliver(root):
    comparison=root/"comparison"
    controlled(root)
    results, coverage, runtimes, reasons, algorithms=[],[],[],[],[]
    for d in sorted((root/"metrics/final").iterdir()):
        key=d.name
        log=read(d/"visual.json")
        meta=read(d/"resource.json")
        pr=read(root/"layers"/key/"projection.json")
        probes=read(d/"probes.json")["probes"]
        errors={}
        for stage in ("before","after"):
            err=np.array([v for p in probes for v in p.get(stage,[])])*pr["width"]/log["work"]
            if len(err):
                errors.update({stage+"_median":np.median(err),stage+"_p90":np.percentile(err,90),
                               stage+"_over2_at2048":(err>2*pr["width"]/2048).mean(), "held":len(err)})
        coverage.append(dict(group=key,inputs=meta["inputs"],registered=meta["used"],projection=meta["projection"],
                             **{k:v for k,v in pr.items() if k not in ("layers","mapping")}))
        native={line.split()[1]:float(line.split()[3]) for line in (root/"prepare.log").read_text(encoding="utf-16").splitlines() if line.startswith("nona ")}
        native.update({line.split()[0]:float(line.split()[1]) for line in (root/"ext.log").read_text().splitlines()})
        if key in ("2048","4096"):
            meta["pto"]=hashlib.sha256((root/"layers"/key/"panorama.pto").read_bytes()).hexdigest()
        runtimes.append(dict(group=key,nona=native[key],**meta,**log["timings"]))
        results.append(dict(group=key,selected=log["selected"],work=log["work"],fields=log["accepted_fields"],
              used=log["used_fields"],maximum=log["max_displacement"],folds=sum(p["folds"] for p in probes if p["applied"]),
              **errors,**log["variants"]["F"]["original" if log["selected"]=="A" else "candidate"]))
        for name, row in log["variants"].items():
            reasons.append(dict(group=key,method=name,reason=row["rejection"] or "",fields=row["fields"]))
            if name=="E":
                algorithms.append(dict(group=key,method="A",**row["original"]))
            algorithms.append(dict(group=key,method=name,**row["candidate"],matched_A_gradient=row["original"]["seam_gradient"],
                                   matched_A_color=row["original"]["seam_color"],reason=row["rejection"] or ""))
        if key not in ("2048","4096"):
            continue
        shutil.copyfile(d/"F.png",root/"final"/f"optimized_{key}.png")
        a,b=[np.array(Image.open(file).convert("RGBA")) for file in
            (root/"baseline"/f"baseline_{key}.png",d/"F.png")]
        assert np.array_equal(a[:,:,3],b[:,:,3])
        valid=a[:,:,3]>0
        for im in (a,b):
            im[~valid]=0
        a,b=a[:,:,:3],b[:,:,:3]
        changed=np.any(a!=b,axis=2)
        Image.fromarray(changed.astype("uint8")*255).save(root/"diagnostics"/f"changed_{key}.png")
        if key=="2048":
            for file in ("overlap_map","overlap_preview","parallax_map","edge_disagreement_map","residual_map",
                         "confidence_map","correction_candidate_mask","occlusion_risk_map","seam_map","source_index","candidate_weight"):
                shutil.copyfile(d/(file+".png"),root/"diagnostics"/(file+".png"))
            shutil.copyfile(root/"diagnostics/changed_2048.png",root/"diagnostics/changed_region_mask.png")
            fields=np.load(d/"inverse_fields.npz")
            mesh=cv2.resize(a,(1536,768))
            for label in log["used_fields"]:
                f=fields[str(label)]
                for y,x in zip(*np.nonzero(np.linalg.norm(f,axis=2)>.04)):
                    if x%5 or y%5:
                        continue
                    end=np.rint(2*np.array([x,y])+30*f[y,x]).astype(int)
                    cv2.arrowedLine(mesh,(2*x,2*y),tuple(end),(255,55,0),1,cv2.LINE_AA,tipLength=.25)
            cv2.putText(mesh,"Accepted inverse field / arrows x15",(20,42),0,.8,(255,80,10),2)
            Image.fromarray(mesh).save(root/"warping/mesh_visualization.png")
            sheet([cv2.resize(im,(1400,700),interpolation=cv2.INTER_AREA) for im in (a,b)],
                  comparison/"comparison_overview.jpg",1)
            sheet([a[360:840,46:466],*[np.array(Image.open(d/(n+".png")).convert("RGB"))[360:840,46:466] for n in "BCDEF"]],
                  comparison/"chair_A_to_F.jpg",3)
        else:
            for name,im in zip(["before","after"],[a,b]):
                sheet([view(im,y,p) for y,p in [(0,0),(90,0),(180,0),(-90,0),(0,90),(0,-90)]],
                      comparison/("six_views_"+name+".png"),3)
            for name,(x,y,w,h) in dict(chair=(46,360,420,480),desk=(697,416,610,390),window=(353,278,380,290),
                door=(1410,358,244,296),ceiling=(950,85,640,314),seam=(-185,340,370,420),near=(1230,480,400,330)).items():
                sheet([np.roll(im,-2*x,axis=1)[2*y:2*(y+h),:2*w] for im in (a,b)],comparison/(name+"_before_after.jpg"))
    for name,rows in (("algorithm_comparison",algorithms),("coverage_audit",coverage),("visual_metrics",results),
                      ("runtime_comparison",runtimes),("fallback_reasons",reasons)):
        table(root/(name+".csv"),rows)
    for f in (root/"comparison").glob("*before_after.jpg"):
        im=Image.open(f)
        im.thumbnail((1120,530))
        im.save(root/"diagnostics"/f.name,quality=94)
    for key in ("2048","4096"):
        pto=root/"layers"/key/"panorama.pto"
        layers=read(pto.parent/"projection.json")["layers"]
        images=read(Path("outputs/stage7b/sets/quick39/images.json"))["images"]
        sources={r["image_id"]:r for r in images}
        params=[s for s in pto.read_text().splitlines() if s.startswith("i ")]
        assert len(params)==len(layers)
        for s,row in zip(params,layers):
            item=sources[row["image_id"]]
            assert Path(s.rsplit(' n"',1)[1].rstrip('"')).resolve()==Path(item["render_path"]).resolve()
            assert hashlib.sha256(Path(item["original_path"]).read_bytes()).hexdigest()==row["image_id"]
        if key=="2048":
            old=params
        else:
            assert old==params
    print("Native identity and alpha OK")


if __name__=="__main__":
    deliver(Path(sys.argv[1]))
