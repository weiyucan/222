"""Audit published results and aggregate statistics without modifying measurements."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from .compare import GROUPS, av, digest, freeze, read, table
from version2.panorama_engine import geometry as geo


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(src,detail):
    result=read(src/"result.json")
    pto=src/result["files"]["pto"]
    controls=geo.controls(pto)
    solver=geo.controls(src/(result["selected_candidate"]+"_points.pto"))
    names=result["participants"]
    assert set(controls)==set(solver)
    delta=max(np.max(np.abs(controls[k]-v)) for k,v in solver.items())
    assert delta<.0001
    assert digest(pto)==result["pto_sha256"]
    existing={av.key(pair) for pair in detail["scheduled"]}
    extras=[av.key(r["pair"]) for r in detail["attempts"]]
    assert len(set(extras))==len(extras) and not existing.intersection(extras)
    assert all([names[i] for i in r["pto_indices"]]==r["pair"] for r in detail["attempts"])
    for r in detail["attempts"]:
        if r["directions"]:
            assert r["passed"]==geo.passes(r["directions"])
    return dict(registered=len(names),solver_edges=len(solver),max_cp_delta=float(delta),
                previous_pairs=len(existing),duplicate_attempts=0,index_mismatches=0,
                pto_sha256=digest(pto),panorama_sha256=digest(src/"panorama.png"))


def run(bench,out):
    freeze(out)
    data=records(out/"strategy_comparison.csv")
    totals=[]
    metrics=("attempts","new_logged","new_passed","components_after","largest_after","bridges_after",
             "isolated_after","cpu_s","wall_s","extra_mib","pass_rate")
    for group in ["S"+k for k in GROUPS]+["Lab"]:
        for method in ("A","B","C","D","E12","E"):
            rows=[r for r in data if r["group"]==group and r["method"]==method]
            if not rows:
                continue
            row=dict(group=group,method=method,runs=len(rows))
            for k in metrics:
                values=[float(r[k]) for r in rows if r[k]]
                row[k]=mean(values) if values else None
                row[k+"_sd"]=stdev(values) if len(values)>1 else None
            totals.append(row)
    evidence=[]
    runtime=[dict(source="archive" if r["method"] in ("A","B") else "replay",
                  **{k:r[k] for k in ("group","method","seed","attempts","new_passed","cpu_s","wall_s","extra_mib")})
             for r in data]
    for k in (*GROUPS,"quick39"):
        src=bench/k if k in GROUPS else bench.parent/"sets"/k
        evidence.append(dict(group=k,**audit(src,read(out/"replay"/k/"E.json"))))
    online=read(out/"online_validation.json")
    assert online["passed"]
    folder=out/"projects"/online["project_id"]/"panorama"/online["job_id"]
    for probe in online["probes"]:
        root=folder/probe["width"]
        result=read(root/"result.json")
        summary=result["adaptive_validation"]
        detail=read(root/"adaptive_validation.json")
        assert probe["unchanged"] and probe["sha256"]==[digest(root/f) for f in
               (result["files"]["pto"],"panorama.png","heldout.json")]
        assert summary["after"]["passing"]["edges"]==result["verified_edges"]
        assert result["geometry_status"]=="rejected" and result["validation"]["state"]=="unverified"
        if not summary["reused"]:
            evidence.append(dict(group="online",**audit(root,detail)))
        else:
            prev=read(folder/"2048"/"adaptive_validation.json")
            assert detail["attempts"]==prev["attempts"] and detail["binding"]==prev["binding"]
            assert detail["reused_from"]==prev["pto_sha256"]
        runtime.append(dict(source="online",group=probe["width"],method="reuse" if summary["reused"] else "E",
            attempts=0 if summary["reused"] else summary["attempted_pairs"],
            new_passed=0 if summary["reused"] else summary["passed_pairs"],
            cpu_s=probe["cpu"],wall_s=probe["wall"],extra_mib=probe["extra_mib"]))
    for name,rows in (("runtime_comparison",runtime),("strategy_summary",totals),("snapshot_audit",evidence)):
        table(out/(name+".csv"),rows)
    for r in totals:
        if r["method"]=="C":
            print(r["group"],*(f'{r[k]:.3f} +/- {r[k+"_sd"]:.3f}' for k in
                               ("new_passed","largest_after","bridges_after","wall_s")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("bench",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.bench,args.out.resolve())
