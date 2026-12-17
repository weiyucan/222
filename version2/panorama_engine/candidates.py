"""Construct fresh Hugin candidates, using only the current upload."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import re
import numpy as np
from .geometry import controls,score


def native_graph(root,opts,items,run):
    order=sorted(range(len(items)),key=lambda i:(items[i]["time"],items[i]["image_id"]))
    run("pto_gen",["-o","discovery.pto",*[items[i]["render_path"] for i in order]])
    raw=root/"discovered.pto"
    args=["--multirow",f"--ncores={opts.get('cp_threads',6)}",
          *([] if opts.get("full_search",True) else ["--sieve1size=32","--kdtreesteps=90"]),
          "-o",raw,root/"discovery.pto"]
    run("cpfind",args)
    run("cpclean",["-o","clean.pto",raw])
    graph={}
    for (i,j),uv in controls(root/"clean.pto").items():
        if len(uv)<4: continue
        a,b=order[i],order[j]
        if a>b: a,b,uv=b,a,uv[:,::-1]
        graph[a,b]=(uv[:,0],uv[:,1])
    return graph


def horizontal_edges(graph,items):
    """Reject weak matches between repeating objects and large vertical shifts."""
    result={}
    for (i,j),(u,v) in graph.items():
        if len(u)<9: continue
        x=u/np.asarray(items[i]["dimensions"])
        y=v/np.asarray(items[j]["dimensions"])
        d=x-y
        shift=np.median(d,axis=0)
        if abs(shift[1])>.12 or abs(shift[0])<.025: continue
        if np.median(np.abs(d[:,0]-shift[0]))>.06: continue
        if min(np.ptp(x[:,1]),np.ptp(y[:,1]))<.12: continue
        result[i,j]=(u,v)
    return result


def optimize(root,run,items,edges,order,label,exposure=False):
    idx={v:i for i,v in enumerate(order)}
    seed=root/(label+"_seed.pto")
    run("pto_gen",["-o",seed,*[items[i]["render_path"] for i in order]])
    controls=[]
    for (i,j),(u,v) in edges.items():
        if i in idx and j in idx:
            for (x,y),(X,Y) in zip(u,v):
                controls.append(f"c n{idx[i]} N{idx[j]} x{x:.7f} y{y:.7f} X{X:.7f} Y{Y:.7f} t0")
    points=root/(label+"_points.pto")
    points.write_text(seed.read_text(encoding="utf-8-sig")+"\n"+"\n".join(controls)+"\n",encoding="utf-8")
    opt=root/(label+".pto")
    run("autooptimiser",["-a",*(["-m"] if exposure else []),"-o",opt,points])
    level=root/(label+"_level.pto")
    run("pano_modify",["--straighten",f"--output={level}",opt])
    return level


def solve(root,config,items,matching,component,run,report):
    from version2.experiments.stage7.pipeline import estimated_camera,json_file
    native=native_graph(root,config,items,run)
    # A second, spatially balanced SIFT candidate prevents dense textured pairs
    # from dominating pose optimisation. Selection never uses the test benchmark.
    balanced={}
    for ij,((u,v),_) in matching.items():
        cells=np.floor(12*u/np.asarray(items[ij[0]]["dimensions"])).astype(int)
        ids=np.unique(cells,axis=0,return_index=True)[1]
        if len(ids)>=5: balanced[ij]=(u[ids],v[ids])
    trials=[]
    valid=[]
    horizontal=horizontal_edges(native,items)
    ring_size=len(component(len(items),horizontal))
    candidates=[("native",native),("combined",{**balanced,**native})]
    if not (balanced.keys()-native.keys()):
        candidates=candidates[:1]
    if ring_size>=.85*len(items) and len(horizontal)>=ring_size:
        candidates=[("horizontal",horizontal),("native",native)]
    for name,graph in candidates:
        group=component(len(items),graph)
        if len(group)<2:continue
        order=sorted(group,key=lambda i:(items[i]["time"],items[i]["image_id"]))
        mapping={v:k for k,v in enumerate(order)}
        meta=dict(name=name,count=len(group),links=sum(i in mapping and j in mapping for i,j in graph))
        trials.append(meta)
        t0=perf_counter()
        try:
            opt=optimize(root,run,items,graph,order,name,config.get("exposure",True))
            lines=[l for l in opt.read_text(encoding="utf-8-sig").splitlines() if l.startswith("i ")]
            if len(lines)!=len(order): raise ValueError("Camera count changed")
            ypr=np.array([[float(re.search(rf"\b{k}([-0-9.eE+]+)",l)[1]) for k in "ypr"] for l in lines])
            fovs=[estimated_camera(lines,k,items[i]["dimensions"])[0]["hfov_degrees"] for k,i in enumerate(order)]
            if not np.isfinite(ypr).all() or np.abs(ypr[:,1]).max()>90.01 or not all(f and 5<f<175 for f in fovs):
                raise ValueError("Unstable orientation or field of view")
            chart=root/(name+"_check.pto")
            run("pano_modify",["--projection=2","--fov=360x180","--canvas=1024x512",f"--output={chart}",opt])
            rows=score(run,chart,matching,mapping,items)
            json_file(root/(name+"_checks.json"),rows)
            residuals=[max(a["median"] if a["median"] is not None else 1000 for a in row["directions"]) for row in rows]
            median=float(np.median(residuals)) if residuals else 1000.
            passed=sum(row["passed"] for row in rows)
            gaps=np.diff(np.r_[np.sort(ypr[:,0]),np.min(ypr[:,0])+360])
            # Connectivity around the equator is checked independently of angular extent.
            band=np.where(np.abs(ypr[:,1]-np.median(ypr[:,1]))<18)[0]
            seq=[order[k] for k in band[np.argsort(ypr[band,0])]]
            loop=len(seq)>=4 and gaps.max()<95 and all(tuple(sorted(p)) in graph for p in zip(seq,seq[1:]+seq[:1]))
            meta.update(median_pair_error=median,passed=passed,tested=len(rows),max_gap=float(gaps.max()),
                        loop=bool(loop),hfov=[min(fovs),max(fovs)])
            value=(len(order)/len(items)+.35*passed/max(len(rows),1)+.2*loop
                   +.15*(1-gaps.max()/360)-.18*np.log1p(median/4))
            meta["score"]=float(value)
            valid.append((value,name,order,graph,opt))
        except (ValueError,RuntimeError) as err:
            meta["failure"]=str(err)
        meta["seconds"]=perf_counter()-t0
    json_file(root/"candidates.json",trials)
    if not valid: raise ValueError("No stable camera candidate")
    _,name,order,graph,opt=max(valid,key=lambda r:r[0])
    report["selected_candidate"]=name
    report["candidates"]=trials
    report["graph_edges"]=sum(a in order and b in order for a,b in graph)
    return order,graph,opt

