"""Reproduce A/B from immutable records, run matched-pool C/D/E and E12."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from threading import Event, Thread

import cv2
import psutil

from version2.experiments.stage7 import pipeline
from version2.experiments.stage7c.replay import inputs, read, table, digest
from version2.panorama_engine import adaptive_validation as av
from version2.panorama_engine.evidence import validation

CONFIG = dict(validation_pair_budget=12, validation_time_budget_seconds=30)
SEEDS = (13, 37, 71, 101, 173)
GROUPS = ("06", "07", "08", "11")
HUGIN = os.getenv("HUGIN_BIN", str(Path(os.environ.get("ProgramFiles", ""))/"Hugin/bin"))


def freeze(out):
    files = [*Path("version2/panorama_engine").glob("*.py"),
             Path("version2/experiments/stage7/pipeline.py"), Path(__file__),
             Path(__file__).with_name("rotation.py")]
    config = dict(**CONFIG, seeds=SEEDS, groups=GROUPS, batch=3, threads=4,
                  rotation=dict(camera_index=0, angles=[0,.5,1,2,5,10], axes=["yaw","pitch","roll"]),
                  files={str(p.relative_to(Path.cwd()) if p.is_absolute() else p):digest(p)
                         for p in files if p.is_file()})
    path = out/"frozen.json"
    if path.exists():
        assert read(path)==json.loads(json.dumps(config)), "frozen config changed"
    else:
        pipeline.json_file(path,config)


def prepare(src):
    result, all_items = inputs(src)
    ids = [r["image_id"] for r in all_items]
    byid = dict(zip(ids, all_items))
    items = [byid[k] for k in result["participants"]]
    assert all(digest(r["original_path"])==r["image_id"] for r in items)
    pto = (src/result["files"]["pto"]).resolve()
    assert digest(pto)==result["pto_sha256"] and digest(src/"images.json")==result["manifest_sha256"]
    av.camera_signature(pto, items, result["dimensions"])
    pairs = pipeline.pair_candidates(all_items, 7)
    assert len(pairs)==result["candidate_pairs"]
    scheduled = {(ids[i],ids[j]) for i,j in pairs}
    base = read(src/"heldout.json")
    assert len({av.key(r["pair"]) for r in base})==len(base)
    assert all(av.key(r["pair"]) in scheduled for r in base)
    return result, items, pto, scheduled, base


def tools(dst):
    def run(name,args,timeout=30,**kwargs):
        return pipeline.run_tool(dst,dict(hugin_bin=HUGIN,tool_timeout=timeout),name,args,**kwargs)
    return run


def policy(method, seed):
    if method=="E":
        return av.rank_validation_candidates

    def rank(pool, state, rows):
        order = sorted(pool)
        if method=="C":
            random.Random(seed).shuffle(order)
            # Preserve a single pre-registered permutation across batches.
            if not hasattr(rank,"order"):
                rank.order = order
            order = [p for p in rank.order if p in pool]
        if method=="D":
            order.sort(key=lambda p:-pool[p]["overlap"])
        if method=="E12":
            chosen=av.rank_validation_candidates(pool,state,rows)
            keys={tuple(r["pair"]) for r in chosen}
            rest=sorted((k for k in order if k not in keys),key=lambda k:-pool[k]["score"])
            return chosen+[dict(pool[k],priority="extra_score") for k in rest]
        return [dict(pool[p],priority=method) for p in order]
    return rank


def measured(dst, case, method, seed):
    result,items,pto,scheduled,base = case
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = Event()

    def sample():
        while not stop.wait(.01):
            rss.append(process.memory_info().rss)

    thread=Thread(target=sample,daemon=True)
    thread.start()
    cv2.setRNGSeed(13)
    matcher=cv2.BFMatcher()
    try:
        d=av.run_validation(items,pto,result["dimensions"],base,scheduled,tools(dst),
            lambda a,b,t:pipeline.match_pair(a,b,matcher,t),CONFIG,policy(method,seed))
    finally:
        stop.set()
        thread.join()
    d["extra_mib"]=(max(rss)-rss[0])/2**20
    return d


def summary(group, method, seed, d, result, base):
    rows=d["attempts"]
    added=[r for r in rows if r["directions"]]
    counts=[av.key(r["pair"]) for r in rows]
    assert len(set(counts))==len(rows)<=12 and not set(counts).intersection(map(tuple,d["scheduled"]))
    before=d["before"]["passing"]
    after=d["after"]["passing"]
    assert validation(result,base+added)["state"]=="unverified"
    assert result["geometry_status"]=="rejected"
    passed=sum(r["passed"] for r in added)
    old={tuple(b) for b in before["bridges"]}
    new={tuple(b) for b in after["bridges"]}
    return dict(group=group,method=method,seed=seed,registered=len(result["participants"]),
        base_logged=len(base),base_passed=before["edges"],pool=len(d["pool"]) if "pool" in d else None,
        attempts=len(rows),new_logged=len(added),new_passed=passed,pass_rate=passed/len(rows) if rows else None,
        logged_components=d["after"]["logged"]["component_count"],components_before=before["component_count"],
        components_after=after["component_count"],largest_before=before["largest_ratio"],
        largest_after=after["largest_ratio"],isolated_before=len(before["isolated"]),isolated_after=len(after["isolated"]),
        isolates_removed=len(before["isolated"])-len(after["isolated"]),bridges_before=len(old),bridges_after=len(new),
        bypassed=len(old-new),new_bridges=len(new-old),cycles=after["cycle_rank"],cpu_s=d["cpu_seconds"],
        wall_s=d["elapsed_seconds"],extra_mib=d.get("extra_mib"),reason=d["termination_reason"],
        status=d["status"],geometry_promoted=False)


def run(bench, archive, out):
    cv2.setNumThreads(4)
    out.mkdir(parents=True,exist_ok=True)
    freeze(out)
    comparisons, attempts, graphs, checks = [], [], [], []
    for name in (*GROUPS,"quick39"):
        src=bench/name if name!="quick39" else bench.parent/"sets"/name
        group="S"+name if name!="quick39" else "Lab"
        dst=out/"replay"/name
        dst.mkdir(exist_ok=True,parents=True)
        case=prepare(src)
        result,items,pto,scheduled,base=case
        original=[digest(p) for p in [pto,src/"panorama.png",src/"heldout.json"]]
        before=av.graphs(result["participants"],base)
        plan=[("A",None)]
        if name in GROUPS:
            plan += [("B",None)]+[("C",s) for s in SEEDS]+[("D",None),("E12",None)]
        plan.append(("E",None))
        pool_hash=None
        for method,seed in plan:
            path=dst/(method+str(seed or "")+".json")
            if method in ("A","B"):
                b=read(archive/"ab"/name/"attempts.json") if method=="B" else {}
                rows=b.get("attempts",[])
                d=dict(before=before,after=av.graphs(result["participants"],base+rows),attempts=rows,
                    scheduled=sorted(scheduled),status="archived",termination_reason="archived",
                    cpu_seconds=b.get("python_cpu_s",0),elapsed_seconds=b.get("wall_s",0))
            elif path.exists():
                d=read(path)
            else:
                d=measured(dst,case,method,seed)
                if d["status"]!="completed":
                    raise RuntimeError((name,method,d.get("error"),d["termination_reason"]))
            if not path.exists():
                pipeline.json_file(path,d)
            if "pool" in d:
                h=sha256(json.dumps(d["pool"],sort_keys=True).encode()).hexdigest()
                assert pool_hash is None or h==pool_hash
                pool_hash=h
            data=summary(group,method,seed,d,result,base)
            data["archive_unchanged"]=original==[digest(p) for p in [pto,src/"panorama.png",src/"heldout.json"]]
            assert data["archive_unchanged"]
            comparisons.append(data)
            print(group,method,seed,data["attempts"],data["new_passed"],d["after"]["passing"]["sizes"],
                  round(data["wall_s"],2),flush=True)
            for k,g in {**d["after"],**{k:d[k] for k in ("control","registered") if k in d}}.items():
                graphs.append(dict(group=group,method=method,seed=seed,graph=k,**g))
            attempts.extend(dict(group=group,method=method,seed=seed,**r) for r in d["attempts"])
    for path in sorted(bench.glob("*/result.json")):
        r=read(path)
        base=read(path.parent/"heldout.json") if r["participants"] else []
        v=validation(r,base)
        eligible=av.supported(r)
        assert eligible==(path.parent.name in (*GROUPS,"06_forced"))
        assert v["state"] in ("not_applicable","unverified")
        checks.append(dict(group=path.parent.name,backend=r.get("backend"),mode=r.get("selected_mode"),
            status=r["status"],registered=len(r["participants"]),scope=v["scope"],eligible=eligible,
            geometry_status=r["geometry_status"],base_logged=len(base),base_passed=sum(x["passed"] for x in base)))
    table(out/"strategy_comparison.csv",comparisons)
    table(out/"baseline_comparison.csv",[r for r in comparisons if r["method"] in ("A","B","E")])
    table(out/"graph_statistics.csv",graphs)
    table(out/"new_validation_pairs.csv",attempts)
    table(out/"scope_regression.csv",checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("bench","archive","out"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    run(args.bench,args.archive,args.out.resolve())
