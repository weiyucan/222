"""External evaluation only. Benchmark paths never enter the upload solver."""
import argparse,csv,json,os,re
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from version2.diagnostics.geometry import area
from version2.experiments.stage6.benchmark import EVAL_SIZE,convert
from version2.experiments.stage7.pipeline import run_tool,json_file
from version2.panorama_engine.geometry import exclusion,controls,stats,evaluate


def read(p):
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


def table(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def cameras(pto):
    return {Path(re.search(' n"(.*)"',l)[1]).name:i for i,l in enumerate(
        l for l in pto.read_text(encoding="utf-8-sig").splitlines() if l.startswith("i "))}


def run(root):
    root=root.resolve()
    base=Path("outputs/stage7").resolve()
    bench=Path("outputs/stage6b/benchmark")
    cfg={"hugin_bin":os.getenv("HUGIN_BIN") or Path(os.environ["ProgramFiles"])/"Hugin/bin"}
    def tool(t,args,**kw):return run_tool(root,cfg,t,args,**kw)
    groups={k:root/k for k in ("B","C","D")}
    groups["E"]=root/"E2"
    hashes=read(root/"B"/"inputs.json")
    assert len(hashes)==len(set(hashes.values()))==39 and all(read(f/"inputs.json")==hashes for f in groups.values())
    a=base/"baseline"/"baseline_4096.pto"
    ptos={"A":a}
    src={Path(f).name:s for f,s in hashes.items()}
    assert set(cameras(a))<=set(src)
    for k,f in groups.items():
        result=read(f/"result.json")
        p=f/result.get("files",{}).get("pto","panorama.pto")
        if p.exists() and (f/"panorama.png").exists():ptos[k]=p
    # Uniformly exclude any native endpoint neighbourhood used in a fit.
    # Also exclude unused attempts to avoid favouring models with fewer controls.
    train={}
    paths=set(ptos.values())
    for f in groups.values():
        for pat in ("*_points.pto","points.pto","clean.pto"):
            paths.update(f.glob(pat))
    for p in sorted(paths):
        idx=cameras(p)
        reverse={v:k for k,v in idx.items()}
        for i,t in exclusion(p).items(): train.setdefault(reverse[i],[]).append(t)
    pairs={}
    with (bench/"benchmark_pairs.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            names=tuple(Path(row[k]).name for k in ("source","target"))
            with np.load(bench/"cache"/f"reference_{row['pair']}.npz") as ref:
                uv=[convert(ref[k],EVAL_SIZE,(4000,3000)) for k in ("u","v")]
            mask=np.ones(len(uv[0]),bool)
            for name,xy in zip(names,uv):
                for tree in train.get(name,[]):mask &= tree.query(xy)[0]>12
            pairs[names]=(int(row["pair"]),[xy[mask] for xy in uv])
    common=set.intersection(*(set(cameras(p)) for p in ptos.values()))
    details=[]
    rows=[]
    comparison=[]
    for label in "ABCDE":
        folder=groups.get(label,base)
        r=read(folder/"result.json") if label!="A" else {}
        info=dict(arm=label,inputs=39,registered=0,status=r.get("status","historical" if label=="A" else "failed"),
                  graph_edges=None,verified_common_edges=None,erp=None,sphere=None,common_pairs=None,
                  points=None,median_px=None,p90_px=None,ai_sphere=None,**(read(folder/"cost.json") if label!="A" else {}))
        rows.append(info)
        if label not in ptos:
            info.update(reason=" ".join(r.get("issues",[])),attempted=len(r.get("attempted_component",[])) or r.get("groups",[0])[0])
            continue
        p=ptos[label]
        idx=cameras(p)
        data={(idx[x],idx[y]):uv for (x,y),(i,uv) in pairs.items() if x in idx and y in idx and len(uv[0])}
        errs=evaluate(tool,p,data,[4000]*len(idx))
        valid_errors=[]
        passed=count=0
        for (x,y),(i,uv) in pairs.items():
            record=dict(arm=label,pair=i,source=x,target=y,n=len(uv[0]),common=x in common and y in common)
            details.append(record)
            e=errs.get((idx.get(x),idx.get(y)))
            if e is None: continue
            ok=True
            for name,values in zip(("forward","reverse"),e.T):
                s=stats(values)
                record.update({name+"_"+k:v for k,v in s.items()})
                ok &= s["sample_count"]>=9 and s["outlier_fraction"]<=.25
            record["passed"]=ok
            if record["common"]:
                valid_errors.extend(e.ravel())
                passed+=int(ok)
                count+=1
        original=base/"final/panorama_original_4096.png" if label=="A" else folder/"panorama.png"
        with Image.open(original) as im:
            assert im.size==(4096,2048)
            mask=np.asarray(im.convert("RGBA"))[:,:,3]>0
            comparison.append((label,im.convert("RGB").resize((1024,512))))
        ai=area(np.asarray(Image.open(base/"final/ai_fill_mask_4096.png").convert("L"))>0) if label=="A" else r.get("ai_area_sphere",0)
        def quantile(q):
            if not valid_errors:return None
            v=float(np.quantile(valid_errors,q,method="nearest"))
            return v if np.isfinite(v) else None
        info.update(registered=len(idx),graph_edges=len(controls(p)),verified_common_edges=passed,erp=float(mask.mean()),
                    sphere=area(mask),points=len(valid_errors)//2,common_pairs=count,invalid=int((~np.isfinite(valid_errors)).sum()),
                    median_px=quantile(.5),p90_px=quantile(.9),ai_sphere=ai,geometry="rejected")
    table(root/"fair.csv",rows)
    table(root/"fixed_pairs.csv",details)
    json_file(root/"fair.json",rows)
    sheet=Image.new("RGB",(1024,540*len(comparison)))
    draw=ImageDraw.Draw(sheet)
    for i,(label,im) in enumerate(comparison):
        draw.text((8,540*i+6),label+" | actual pixels before AI",fill="white")
        sheet.paste(im,(0,540*i+28))
    sheet.save(root/"actual_comparison.jpg",quality=94)
    sets=[]
    for folder in sorted([*list((root/"sets").iterdir()),*groups.values(),root/"E",root/"reuse_hd"]):
        r=read(folder/"result.json")
        if not r: continue
        sets.append(dict(name=folder.name,status=r["status"],mode=r.get("selected_mode"),inputs=r.get("input_count",len(read(folder/"inputs.json"))),
                         used=len(r.get("participants",[])),strategy=r.get("selected_candidate"),passed=r.get("verified_edges"),
                         adjacent=r.get("adjacent_links"),loop=r.get("loop_closed"),**(r.get("coverage") or {}),
                         **r.get("timings",{}),**read(folder/"cost.json"),issues=" | ".join(r.get("issues",[]))))
    table(root/"scenes.csv",sets)
    print(json.dumps(rows,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
