"""Reconstruct selection using frozen caches. Never write to the benchmark."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
from version2.experiments.stage7 import pipeline as p
from version2.panorama_engine import geometry as geo
from version2.panorama_engine.engine import offline_matcher
from version2.panorama_engine.evidence import graph, gaps, validation


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(src):
    result = read(src/"result.json")
    rows = read(src/"images.json")["images"]
    usable = sorted((r for r in rows if r.get("feature_size") and r["validity"]
                     not in ("low_quality", "duplicate")), key=lambda r:r["image_id"])
    for r in usable:
        w, h = r["feature_size"]
        with np.load(src/"cache"/f"sift_{r['image_id']}_{w}x{h}.npz", allow_pickle=False) as z:
            r.update({k:z[k] for k in ("points","desc","hist")})
    return result, usable


def filter_hold(pair, hold, trees):
    keep = np.ones(len(hold[0]), bool)
    for i, xy in zip(pair,hold):
        if i in trees:
            keep &= trees[i].query(xy)[0] > 12
    return [xy[keep] for xy in hold]


def cameras(src, d, byid, pto):
    lines = [l for l in pto.read_text(encoding="utf-8-sig").splitlines() if l.startswith("i ")]
    assert digest(pto) == d["pto_sha256"] and len(lines) == len(d["participants"])
    frames = []
    for i, ident in enumerate(d["participants"]):
        r = byid[ident]
        line = lines[i]
        path = (src/re.search(r' n"([^"]+)"',line)[1]).resolve()
        dims = [int(re.search(rf" {k}(\d+)",line)[1]) for k in "wh"]
        lens = p.estimated_camera(lines,i,dims)[0]
        assert path == Path(r["render_path"]).resolve() and dims == r["dimensions"]
        assert digest(r["original_path"]) == ident
        assert np.isclose(lens["hfov_degrees"],r["intrinsics"]["hfov_degrees"])
        assert all(np.isclose(float(p.POSE_FIELDS[k].search(line)[1]),r["panorama_orientation"][name])
                   for k,name in zip("ypr",("yaw","pitch","roll")))
        if lens.get("nominal_pinhole_K"):
            assert np.allclose(lens["nominal_pinhole_K"],r["K"])
        frames.append(dict(pto_index=i,image_id=ident,file=Path(r["original_path"]).name,
                           dimensions=dims,feature_size=r["feature_size"],hash_and_pose_checked=True,
                           hfov_deg=lens["hfov_degrees"],fx_native_px=r["K"][0][0] if r["K"] else None,
                           render_fx_px=r.get("render_camera",{}).get("K",[[None]])[0][0]))
    return frames


def opencv_errors(a,b,hold):
    """Display model only. Stitcher's internal training samples are unavailable."""
    if any(r.get("render_camera",{}).get("direction")!="camera_to_panorama" for r in (a,b)):
        return None
    stats = []
    for src,dst,u,v in ((a,b,*hold),(b,a,*hold[::-1])):
        s,t = src["render_camera"],dst["render_camera"]
        H = np.array(t["K"]) @ np.array(t["R"]).T @ s["R"] @ np.linalg.inv(s["K"])
        q = np.c_[u,np.ones(len(u))] @ H.T
        e = np.full(len(u),np.inf)
        ok = q[:,2]>0
        e[ok] = np.linalg.norm(q[ok,:2]/q[ok,2:]-v[ok],axis=1)*1500/dst["dimensions"][0]
        stats.append(geo.stats(e))
    return stats


def replay(src, dst):
    d, items = inputs(src)
    ids = [r["image_id"] for r in items]
    nodes = d["participants"]
    idx = {k:i for i,k in enumerate(nodes)}
    byid = dict(zip(ids,items))
    old = read(src/"heldout.json") if nodes else []
    logged = {tuple(sorted(r["pair"])):r for r in old}
    passing = {k for k,r in logged.items() if r["passed"]}
    cp, trees, frames = {}, {}, []
    if nodes:
        pto = src/d["files"]["pto"]
        frames = cameras(src,d,byid,pto)
        cp = {tuple(sorted((nodes[i],nodes[j]))):len(pts) for (i,j),pts in geo.controls(pto).items()}
        trees = geo.exclusion(pto)
        mask = np.asarray(Image.open(src/"valid.png")) > 0
        p.json_file(dst/"quality.json",dict(validation=validation(d,old),real_gaps=gaps(mask,d["selected_mode"])))
    cv2.setRNGSeed(13)
    candidates = p.pair_candidates(items,9 if d["requested_mode"]=="horizontal360" else 7)
    assert len(candidates)==d["candidate_pairs"]
    bf = cv2.BFMatcher()
    matching, trace, retries = {}, {}, []
    for i,j in candidates:
        row = trace[ids[i],ids[j]] = {}
        m = p.match_pair(items[i],items[j],bf,row)
        if m:
            matching[i,j] = m
    if d.get("lightglue_pairs"):
        p.retry_difficult_pairs(matching,candidates,items,dict(
            matcher_factory=offline_matcher, lightglue_limit=d["lightglue_pairs"],
            retry_trace=retries, strategy="adaptive"))
        for i,j in retries:
            trace[ids[i],ids[j]]["deep_retry"] = "accepted" if (i,j) in matching else "rejected"
    attempted = {(ids[i],ids[j]):hold for (i,j),(_,hold) in matching.items()
                 if ids[i] in idx and ids[j] in idx}
    layers = dict(candidate=trace,pto_controls=cp,attempted=attempted,logged=logged,passing=passing)
    graphs = {k:graph(nodes,v) for k,v in layers.items()}
    p.json_file(dst/"graphs.json",graphs)
    groups = {k:i for i,g in enumerate(graphs["logged"]["components"]) for k in g}
    for r in frames:
        r["logged_component"] = groups[r["image_id"]]
        r["isolated"] = r["image_id"] in graphs["logged"]["isolated"]
    table(dst/"frames.csv",frames)
    edges, diagnostic = [], []
    for key in sorted(set(trace)|set(cp)|set(logged)):
        a,b = key
        t = trace.get(key,{})
        record = logged.get(key)
        row = dict(a=a,b=b,cp_count=cp.get(key,0),scheduled=key in trace,
                   attempted=key in attempted,logged=bool(record),passed=key in passing,
                   cross_logged=groups.get(a)!=groups.get(b),sift=t.get("reason"),**{
                       k:v for k,v in t.items() if k!="reason"})
        if a not in idx or b not in idx:
            reason = "outside_registered"
        elif key not in trace:
            reason = "not_scheduled"
        elif key not in attempted:
            reason = "match_rejected"
        else:
            hold = attempted[key]
            filtered = filter_hold((idx[a],idx[b]),hold,trees)
            n = len(filtered[0])
            row.update(raw_hold=len(hold[0]),after_exclusion=n)
            expected = n if d.get("selected_candidate") else len(hold[0])
            reason = "cp_excluded_all" if not expected else "unknown_missing_log"
            if record and expected!=record["directions"][0]["sample_count"]:
                row["replay_disagreement"] = True
            if d.get("backend")=="opencv" and n:
                diagnostic.append(dict(pair=key,directions=opencv_errors(byid[a],byid[b],filtered),
                                       independent=False,scope="final_render_camera"))
        if record:
            reason = "pass" if record["passed"] else ("too_few" if min(
                x["sample_count"] for x in record["directions"])<9 else "excess_error")
            if key not in attempted:
                row["replay_disagreement"] = True
        row["outcome"] = reason
        edges.append(row)
    table(dst/"edges.csv",edges)
    if diagnostic:
        p.json_file(dst/"opencv_diagnostic.json",diagnostic)
    return dict(group=src.name, registered=len(nodes),reported_matches=d["matched_pairs"],
                replay_matches=len(matching),reported_solver_links=d.get("graph_edges"),
                disagreement=sum(bool(r.get("replay_disagreement")) for r in edges),
                unknown=sum(r["outcome"].startswith("unknown") for r in edges),
                **{k:g["edges"] for k,g in graphs.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bench",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(4)
    results = []
    for path in sorted(args.bench.glob("*/result.json")):
        dst = args.out/path.parent.name
        dst.mkdir()
        try:
            result = replay(path.parent,dst)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result = dict(group=path.parent.name,error=repr(exc))
        print(result,flush=True)
        results.append(result)
    table(args.out/"replay.csv",results)


if __name__ == "__main__":
    main()
