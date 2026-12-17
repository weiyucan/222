"""One fixed-budget experiment on disconnected logged graphs. No re-optimization."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import time

import cv2
import numpy as np

from .replay import read, table, inputs, filter_hold, graph, p, geo


def footprints(run, pto, dims, shape):
    # Equal-area bins on the final ERP. Use pano_trafo to include distortion and shift.
    w, h = shape
    y, x = np.mgrid[:48,:96]
    grid = np.column_stack(((x.ravel()+.5)*w/96-.5,
                            h*np.arccos(1-2*(y.ravel()+.5)/48)/np.pi-.5))
    rays = geo.project(run,pto,np.repeat(np.arange(len(dims)),len(grid)),
                       np.tile(grid,(len(dims),1)),True).reshape(len(dims),-1,2)
    return ((rays>=0)&(rays<np.asarray(dims)[:,None,:])).all(axis=2)


def rank(nodes, components, scheduled, ctrl, dims, masks, budget=12):
    labels = {k:i for i,g in enumerate(components) for k in g}
    pool = []
    for i,j in combinations(range(len(nodes)),2):
        a,b = nodes[i],nodes[j]
        if labels[a]==labels[b] or tuple(sorted((a,b))) in scheduled:
            continue
        overlap = np.count_nonzero(masks[i]&masks[j])/max(1,min(masks[i].sum(),masks[j].sum()))
        pts = ctrl.get((i,j))
        if pts is None and not overlap:
            continue
        spread = 0.
        if pts is not None:
            spread = min(cv2.contourArea(cv2.convexHull(
                (pts[:,k]/dims[q]).astype(np.float32))) for k,q in enumerate((i,j)))
        pool.append(dict(a=a,b=b,overlap=float(overlap),cp_hull=spread,
                         controls=len(pts) if pts is not None else 0,score=float(overlap)+spread))
    return sorted(pool,key=lambda x:(-x["score"],x["a"],x["b"]))[:min(12,budget)]


def bridge(src, dst, graphs, hugin):
    d, items = inputs(src)
    nodes = d["participants"]
    a = graphs["logged"]
    old = read(src/"heldout.json") if nodes else []
    rows = []
    def summary():
        return {k: graph(nodes,[r["pair"] for r in old+rows if r["directions"] and (k=="logged" or r["passed"])])
                for k in ("logged","passing")}
    cost = dict(python_cpu_s=0.,wall_s=0.)
    if (dst/"attempts.json").is_file():
        cached = read(dst/"attempts.json")
        rows = cached["attempts"]
        cost = {key:cached[key] for key in cost}
    elif len(a["sizes"])>1 and d.get("backend")=="hugin" and d["selected_mode"]=="spherical360":
        start,cpu = time.perf_counter(),time.process_time()
        byid = {r["image_id"]:r for r in items}
        idx = {k:i for i,k in enumerate(nodes)}
        dims = [byid[k]["dimensions"] for k in nodes]
        pto = (src/d["files"]["pto"]).resolve()
        def run(tool,args,**kwargs):
            return p.run_tool(dst,dict(hugin_bin=hugin),tool,args,**kwargs)
        masks = footprints(run,pto,dims,d["dimensions"])
        scheduled = {(items[i]["image_id"],items[j]["image_id"]) for i,j in
                     p.pair_candidates(items,9 if d["requested_mode"]=="horizontal360" else 7)}
        plan = rank(nodes,a["components"],scheduled,geo.controls(pto),dims,masks)
        p.json_file(dst/"plan.json",plan)
        trees = geo.exclusion(pto)
        pairs = {}
        bf = cv2.BFMatcher()
        cv2.setRNGSeed(13)
        for spec in plan:
            u,v = sorted((spec["a"],spec["b"]))
            pair = idx[u],idx[v]
            row = dict(pair=[u,v],passed=False,directions=[],**spec)
            rows.append(row)
            t = time.process_time()
            match = p.match_pair(byid[u],byid[v],bf,row)
            row["match_cpu_s"] = time.process_time()-t
            if match is None:
                continue
            filtered = filter_hold(pair,match[1],trees)
            row["remaining"] = len(filtered[0])
            if not row["remaining"]:
                row["reason"] = "cp_excluded_all"
                continue
            pairs[pair] = filtered
        errors = geo.evaluate(run,pto,pairs,[w for w,h in dims])
        for r in rows:
            pair = tuple(idx[k] for k in r["pair"])
            if pair not in errors:
                continue
            r["directions"] = [geo.stats(e) for e in errors[pair].T]
            r["reason"] = ("too_few" if r["remaining"]<9 else "excess_error" if
                           any(s["outlier_fraction"]>.25 for s in r["directions"]) else "pass")
            r["passed"] = r["reason"]=="pass"
        cost.update(python_cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-start)
    if not (dst/"attempts.json").exists():
        p.json_file(dst/"attempts.json",dict(attempts=rows,**cost))
    after = summary()
    if not (dst/"result.json").exists():
        p.json_file(dst/"result.json",dict(attempts=rows,after=after,**cost))
    return dict(group=src.name,attempts=len(rows),new_logged=sum(bool(r["directions"]) for r in rows),
                new_pass=sum(r["passed"] for r in rows),**cost,**{
                    f"{stage}_{k}_{metric}":g[k]["sizes"] if metric=="sizes" else len(g[k][metric])
                    for stage,g in (("A",graphs),("B",after)) for k in after
                    for metric in ("sizes","isolated","bridges")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bench",type=Path)
    parser.add_argument("replay",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--hugin-bin",default=os.getenv("HUGIN_BIN",str(Path(os.getenv("ProgramFiles",""))/"Hugin/bin")))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    results = []
    args.out.mkdir(parents=True,exist_ok=args.resume)
    for path in sorted(args.replay.glob("*/graphs.json")):
        dst = (args.out/path.parent.name).resolve()
        dst.mkdir(exist_ok=args.resume)
        result = bridge(args.bench/dst.name,dst,read(path),args.hugin_bin)
        results.append(result)
        if result["attempts"]:
            print(result,flush=True)
    table(args.out/"ab.csv",results)


if __name__ == "__main__":
    main()
