"""Post-hoc tables. This is the only stage reading pose reference data."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import subprocess

import numpy as np
from .replay import digest, read, table, geo


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def summarize(bench,run,out):
    out.mkdir(parents=True,exist_ok=False)
    versions = []
    for name,expected in read(bench/"frozen.json").items():
        path = Path(name.replace("\\","/"))
        import hashlib
        blob = subprocess.check_output(["git","show","HEAD:"+path.as_posix()])
        versions.append(dict(path=path,frozen=expected,working=digest(path),
            head_matches=any(hashlib.sha256(data).hexdigest()==expected for data in
                             (blob,blob.replace(b"\n",b"\r\n")))))
    table(out/"versions.csv",versions)
    audit = {}
    for row in rows(bench/"edge_audit.csv"):
        group,a,b,n,rate,verdict = row.values()
        audit[group,*sorted((a,b))] = (int(n),float(rate),verdict)
    mapping = {Path(r["输出"]).parent.name:r["组别"] for r in rows(bench/"group_results.csv") if r["输出"]}
    for r in rows(bench/"group_results.csv"):
        if not r["输出"] and r["组别"].startswith("S"):
            mapping[r["组别"][1:]] = r["组别"]
    angles = defaultdict(list)
    for row in rows(bench/"pose_pairs.csv"):
        angles[row["group"]].append(row)
    stages,loss,overview,added,opencvs,post = [],[],[],[],[],[]
    for record in rows(run/"replay/replay.csv"):
        key = record["group"]
        src = bench/key
        old = run/"replay"/key
        group = mapping.get(key,key)
        d = read(src/"result.json")
        nodes = d["participants"]
        if record.get("error"):
            raise ValueError(record)
        byid = {r["image_id"]:r for r in read(src/"images.json")["images"]}
        assert digest(src/"images.json")==d["manifest_sha256"]
        assert set(read(src/"inputs.json").values())==set(byid)
        graphs = read(old/"graphs.json")
        final = read(run/"ab"/key/"result.json")
        if nodes:
            name = d.get("selected_candidate")
            if name:
                assert read(src/"candidates.json")==d["candidates"]
            solve = geo.controls(src/(name+"_points.pto" if name else "points.pto"))
            assert set(solve)==set(geo.controls(src/d["files"]["pto"]))
            for r in read(src/"heldout.json"):
                n,rate,verdict = audit.pop((group,*sorted(r["pair"])))
                assert n==min(s["sample_count"] for s in r["directions"])
                assert abs(rate-max(s["outlier_fraction"] for s in r["directions"]))<1e-6
                assert r["passed"]==(verdict=="通过")
        for stage,g in {**graphs,**{"B_"+k:v for k,v in final["after"].items()}}.items():
            source = dict(candidate="histogram+time replay",pto_controls="optimized PTO" if
                          d.get("backend")!="opencv" else "preceding PTO only, OpenCV internal graph unknown",
                          attempted="matching replay",logged="heldout.json",passing="heldout.json passed")
            stages.append(dict(group=group,stage=stage,source=source.get(stage,"A + new measured"),
                               registered=g["nodes"],edges=g["edges"],sizes=g["sizes"],
                               isolates=len(g["isolated"]),bridges=len(g["bridges"])))
        arms = {k:i for i,c in enumerate(graphs["logged"]["components"]) for k in c}
        original = rows(old/"edges.csv")
        cuts = Counter()
        for r in original:
            r["group"] = group
            r["scope"] = "pre_render_pto" if d.get("backend")=="opencv" else "hugin"
            if r["outcome"]=="outside_registered":
                r["cross_logged"] = ""
            if r["cross_logged"]=="True" and int(r["cp_count"]):
                cuts[r["outcome"]]+=1
            loss.append(r)
        if nodes:
            for r in original:
                if r["outcome"]=="outside_registered":
                    continue
                r["a_file"] = Path(byid[r["a"]]["original_path"]).name
                r["b_file"] = Path(byid[r["b"]]["original_path"]).name
        for r in final["attempts"]:
            assert arms[r["a"]]!=arms[r["b"]]
            assert not any(e["scheduled"]=="True" and [e["a"],e["b"]]==r["pair"] for e in original)
            z = {k:v for k,v in r.items() if k not in ("pair","directions","a","b")}
            for side,s in zip(("ab","ba"),r["directions"]):
                z.update({side+"_"+k:v for k,v in s.items()})
            added.append(dict(group=group,a=r["pair"][0],b=r["pair"][1],**z))
        q = read(old/"quality.json") if nodes else {}
        gap = q.get("real_gaps") or {}
        cross = [float(r["abs_error_deg"]) for r in angles[group] if r["image_id_a"] in arms
                 and r["image_id_b"] in arms and arms[r["image_id_a"]]!=arms[r["image_id_b"]]]
        if cross:
            post.append(dict(group=group,cross_pairs=len(cross),p90_deg=np.percentile(cross,90)))
        if (old/"opencv_diagnostic.json").exists():
            for r in read(old/"opencv_diagnostic.json"):
                if r["directions"]:
                    u,v=r["directions"]
                    opencvs.append(dict(group=group,a=r["pair"][0],b=r["pair"][1],independent=False,
                        n=u["sample_count"],ab=u["median"],ba=v["median"],
                        outlier_ab=u["outlier_fraction"],outlier_ba=v["outlier_fraction"]))
        b_pass=final["after"]["passing"]
        cross_bridges=sum(arms[a]!=arms[b] for a,b in b_pass["bridges"])
        overview.append(dict(group=group,backend=d.get("backend"),mode=d["selected_mode"],registered=len(nodes),
            cp_cross=sum(cuts.values()),cp_not_scheduled=cuts["not_scheduled"],cp_match_rejected=cuts["match_rejected"],
            cp_excluded=cuts["cp_excluded_all"],logged_A=graphs["logged"]["sizes"],passing_A=graphs["passing"]["sizes"],
            attempts=len(final["attempts"]),new_logged=sum(bool(r["directions"]) for r in final["attempts"]),
            new_pass=sum(r["passed"] for r in final["attempts"]),logged_B=final["after"]["logged"]["sizes"],
            passing_B=b_pass["sizes"],passing_cross_bridges=cross_bridges,
            zenith=gap.get("zenith"),nadir=gap.get("nadir"),sphere_missing=gap.get("sphere_missing"),
            cpu_s=final["python_cpu_s"],wall_s=final["wall_s"]))
    assert not audit
    for name,data in [("graph_stages",stages),("edge_reasons",loss),("comparison",overview),
                      ("new_pairs",added),("posthoc_angles",post),("opencv_render",opencvs)]:
        table(out/(name+".csv"),data)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("bench",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    summarize(args.bench,args.run,args.out)
