"""Replay Stage 4 acceptance and audit calibrated pair geometry."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from version2.calibration.calibrate import scale_intrinsics
from version2.diagnostics.dataset import inspect
from version2.diagnostics.run_diagnostics import save
from version2.experiments.real_capture import discover, load_work
from version2.experiments.stage3.geometry import graph
from version2.experiments.stage3.matching import scan
from version2.experiments.stage3.run_stage3 import CONFIG
from .protocol import assess, controls


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def n(row,key,fallback=0):
    return float(row.get(key) or fallback)


def overlap(p):
    return n(p,"M3_median",9999)<=6 and n(p,"M3_outliers",1)<=.45 and min(
        n(p,"homography_hull_i"),n(p,"homography_hull_j"))>=.005


def audit(previous):
    """Decompose the exact original gate from preserved independent metrics."""
    out=[]
    for row in previous:
        if not overlap(row):
            continue
        failures=[]
        if n(row,"mutual_unique")<CONFIG["minimum_matches"] or n(row,"holdout")<CONFIG["minimum_holdout"]:
            failures.append("match or holdout count")
        if n(row,"rotation_inliers")<CONFIG["minimum_inliers"]:
            failures.append("training rotation inlier count")
        if n(row,"rotation_inlier_rate")<.5:
            failures.append("training rotation inlier rate")
        if min(n(row,key) for key in ("rotation_hull_i","rotation_hull_j","holdout_hull_i","holdout_hull_j"))<.005:
            failures.append("spatial distribution")
        if n(row,"M2_median",9999)>4:
            failures.append("forward holdout median >4")
        if n(row,"M2_outliers",1)>.25:
            failures.append("forward holdout outlier fraction >25%")
        global_fail=[]
        if not row.get("M1_valid"):
            global_fail.append("missing global pose or evaluation")
        else:
            if n(row,"M1_median",9999)>4:
                global_fail.append("global forward median >4")
            if n(row,"M1_outliers",1)>.25:
                global_fail.append("global forward outlier fraction >25%")
        out.append(dict(**row,local_pass=not failures,global_pass=not global_fail,
                        local_rejection="; ".join(failures),global_rejection="; ".join(global_fail),
                        loop="not reached: no verified graph",
                        M2_native_median=n(row,"M2_median")*4000/1500,
                        M2_native_p90=n(row,"M2_p90")*4000/1500,
                        M1_native_median=n(row,"M1_median")*4000/1500))
    return out


def representative(rows):
    """Stratify by capture layer; force inclusion of the documented bottom pair."""
    def tag(row):
        return tuple(sorted((row["source"].split("/")[0],row["target"].split("/")[0])))
    special=[r for r in rows if any("215045" in r[k] for k in ("source","target"))
             and any("211055" in r[k] for k in ("source","target"))]
    pools={}
    for row in sorted(rows,key=lambda r:(n(r,"M3_median",9999),-n(r,"holdout"))):
        pools.setdefault(tag(row),[]).append(row)
    selected=list(special)
    while len(selected)<12 and any(pools.values()):
        for pool in pools.values():
            if pool and len(selected)<12:
                candidate=pool.pop(0)
                if candidate not in selected:
                    selected.append(candidate)
    return {(int(p["i"]),int(p["j"])) for p in selected}


def run(source,root):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(13)
    history=audit(read_csv(source/"pair_geometry.csv"))
    save(root,"acceptance_audit.csv",history)
    save(root,"synthetic_control_results.csv",controls())
    source_summary=json.loads((source/"summary.json").read_text(encoding="utf-8"))
    paths=discover(source/"input")
    ids=[p.relative_to(source/"input").as_posix() for p in paths]
    images,_=load_work(paths)
    _,features,_=inspect(paths,images,CONFIG["side"],CONFIG["features"])
    shapes=[im.shape[:2] for im in images]
    previous=json.loads((source/"camera_matrices.json").read_text(encoding="utf-8"))
    assert all(ids[p["index"]]==p["id"] for p in previous)
    automatic={p["index"]:np.asarray(p["K"],dtype=float) for p in previous}
    rotations={p["index"]:np.asarray(p["R"],dtype=float) for p in previous}
    print("Rebuilding fixed Stage 4 train/holdout splits",flush=True)
    recalculated,_,splits=scan(features,shapes,ids,automatic,CONFIG)
    check={(p["i"],p["j"]):p for p in recalculated}
    calibration=root/"camera_matrix.json"
    models={}
    if calibration.exists():
        cal=json.loads(calibration.read_text(encoding="utf-8"))
        dist=np.asarray(json.loads((root/"distortion_coefficients.json").read_text())["coefficients"])
        scaled={i:scale_intrinsics(np.asarray(cal["K"]),cal["native_size"],shapes[i][::-1]) for i in range(len(ids))}
        models.update(P2=(scaled,None),P3=(scaled,dist))
    models={"P1":(automatic,None),**models}
    evaluations,all_rows=[],[]
    picked=representative(history)
    pair_keys=[(int(p["i"]),int(p["j"])) for p in history]
    reports={}
    for label,(intr,dist) in models.items():
        local,verified={},{}
        for i,j in pair_keys:
            p=splits[i,j]
            current=check[i,j]
            relative=rotations[j].T@rotations[i]
            # In P2/P3 the comparison uses the old pose only as a diagnostic control.
            result=assess((p["ut"],p["vt"]),(p["u"],p["v"]),intr[i],intr[j],(shapes[i],shapes[j]),
                          dist,dist,relative)
            if result["local_ok"]:
                local[i,j]=np.asarray(result["relative_rotation"])
                if result["global_ok"]:
                    verified[i,j]=local[i,j]
            row=dict(condition=label,i=i,j=j,source=ids[i],target=ids[j],homography_median=current["M3_median"],
                     homography_p90=current["M3_p90"],holdout_count=current["holdout"],
                     holdout_hull_i=current["holdout_hull_i"],holdout_hull_j=current["holdout_hull_j"],
                     native_median=(result["median"]*4000/1500 if result.get("median") is not None else None),
                     native_p90=(result["p90"]*4000/1500 if result.get("p90") is not None else None),**result)
            all_rows.append(row)
            if (i,j) in picked:
                evaluations.append(row)
        topology=graph(list(range(len(ids))),local)
        reports[label]=dict(local_edges=len(local),agrees_with_original_pose=len(verified),
                            **topology,edges=[(ids[i],ids[j]) for i,j in local],
                            relative_rotations=[dict(source=ids[i],target=ids[j],R=r.tolist())
                                                for (i,j),r in local.items()])
    save(root,"pairwise_intrinsics_ablation.csv",evaluations)
    save(root,"all_overlap_intrinsics_ablation.csv",all_rows)
    save(root,"rotation_graph_comparison.json",reports)
    counts=Counter(part.strip() for p in history for part in p["local_rejection"].split(";") if part.strip())
    global_counts=Counter(part.strip() for p in history for part in p["global_rejection"].split(";") if part.strip())
    rec=[r for r in all_rows if r["condition"]=="P1"]
    agreement=max(abs(r["median"]-n(check[r["i"],r["j"]],"M2_median")) for r in rec if r["median"] is not None)
    historical_agreement=max(abs(n(p,"M2_median")-n(check[int(p["i"]),int(p["j"])],"M2_median")) for p in history)
    save(root,"geometry_comparison.csv",[dict(group="G0",status="historical rejected",
        erp=source_summary["coverage"]["pixel"],sphere=source_summary["coverage"]["sphere"]),
        dict(group="G1",status="not run",reason="One calibrated local edge cannot establish verified panorama poses"),
        dict(group="G2",status="not run",reason="No validated connected rotation graph")])
    out=root/"six_views"
    out.mkdir(exist_ok=True)
    with Image.open(source/"six_views.png") as im:
        im.save(out/"G0_historical_rejected.png")
    summary=dict(audited=len(history),historical_local_pass=sum(p["local_pass"] for p in history),
                 historical_global_pass=sum(p["global_pass"] for p in history),
                 rejection_counts=dict(counts),global_rejection_counts=dict(global_counts),
                 replay_max_median_delta_px=historical_agreement,
                 protocol_max_median_delta_px=agreement,representative_pairs=len(picked),models=reports)
    save(root,"summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("outputs/stage4/supplemented"))
    parser.add_argument("--output",type=Path,default=Path("outputs/stage5"))
    args=parser.parse_args()
    run(args.source,args.output)
