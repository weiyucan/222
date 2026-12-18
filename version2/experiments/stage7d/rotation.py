"""Immutable correspondences on a reliable simulated capture. No fitting on perturbed poses."""
import argparse
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

from .compare import av, CONFIG, digest, freeze, pipeline, prepare, read, table, tools
from version2.panorama_engine import geometry as geo


def perturb(src, dst, axis, angle, global_rotation, run):
    if not angle:
        shutil.copyfile(src,dst)
    elif global_rotation:
        angles = [str(angle if a==axis else 0) for a in ("yaw","pitch","roll")]
        run("pano_modify",["--rotate="+",".join(angles),f"--output={dst}",src])
    else:
        lines=src.read_text(encoding="utf-8-sig").splitlines()
        i=next(i for i,l in enumerate(lines) if l.startswith("i "))
        field=axis[0]
        pattern=pipeline.POSE_FIELDS[field]
        lines[i]=pattern.sub(lambda m: field+str(float(m[1])+angle),lines[i],count=1)
        dst.write_text("\n".join(lines)+"\n",encoding="utf-8")


def run(src,out):
    freeze(out)
    config=read(out/"frozen.json")["rotation"]
    cv2.setNumThreads(4)
    cv2.setRNGSeed(13)
    root=out/"rotations"
    root.mkdir(exist_ok=True)
    result,items,pto,scheduled,old=prepare(src)
    nodes=result["participants"]
    index={node:i for i,node in enumerate(nodes)}
    widths=[r["dimensions"][0] for r in items]
    trees=geo.exclusion(pto)
    bf=cv2.BFMatcher()
    project=tools(root)
    memo={}

    def match(a,b,row):
        key=a["image_id"],b["image_id"]
        if key not in memo:
            trace={}
            memo[key]=pipeline.match_pair(a,b,bf,trace),trace
        data,trace=memo[key]
        row.update(trace)
        return data

    def held(pair):
        i,j=map(index.get,pair)
        data=match(items[i],items[j],{})
        return geo.filter_hold((i,j),data[1],trees)

    original={tuple(r["pair"]):held(r["pair"]) for r in old}
    assert all(len(original[tuple(r["pair"])][0])==r["directions"][0]["sample_count"] for r in old)

    def score(path,points):
        pairs={(index[a],index[b]):xy for (a,b),xy in points.items()}
        rows=[]
        for (i,j),errors in geo.evaluate(project,path,pairs,widths).items():
            directions=[geo.stats(e) for e in errors.T]
            rows.append(dict(pair=[nodes[i],nodes[j]],passed=geo.passes(directions),directions=directions))
        return rows

    def passes(rows):
        return {av.key(r["pair"]) for r in rows if r["passed"]}

    check=score(pto,original)
    assert passes(check)==passes(old)
    for a,b in zip(old,check):
        assert a["pair"]==b["pair"]
        for x,y in zip(a["directions"],b["directions"]):
            assert x["outlier_fraction"]==y["outlier_fraction"]
    point_hash=digest(pto)
    reference=None
    records=[]
    for global_rotation in (False,True):
        kind="global" if global_rotation else "local"
        for axis in config["axes"]:
            for angle in config["angles"]:
                name=f"{kind}_{axis}_{angle}"
                path=root/(name+".pto")
                perturb(pto,path,axis,angle,global_rotation,project)
                cp=geo.controls(path)
                assert cp.keys()==geo.controls(pto).keys()
                assert all(np.allclose(v,cp[k],rtol=0,atol=.00001) for k,v in geo.controls(pto).items())
                base=score(path,original)
                detail=av.run_validation(items,path,result["dimensions"],base,scheduled,project,match,CONFIG)
                assert detail["status"]=="completed",detail.get("error")
                extras=[r for r in detail["attempts"] if r["directions"]]
                dynamic=base+extras
                if reference is None:
                    reference=passes(dynamic)
                    fixed={tuple(r["pair"]):held(r["pair"]) for r in extras}
                    selected={av.key(r["pair"]) for r in detail["attempts"]}
                attempted={av.key(r["pair"]) for r in detail["attempts"]}
                static=base+score(path,fixed)
                pipeline.json_file(root/(name+".json"),dict(fixed=static,base=base,adaptive=detail))
                for policy,rows in (("fixed",static),("adaptive",dynamic)):
                    observed={av.key(r["pair"]) for r in rows}
                    affected={k for k in reference if nodes[0] in k} if not global_rotation else set()
                    unaffected=reference-affected
                    detected=(affected & observed)-passes(rows)
                    rejected=(unaffected & observed)-passes(rows)
                    graph=av.graphs(nodes,rows)["passing"]
                    def ratio(a,b):
                        return len(a)/len(b) if b else None
                    records.append(dict(kind=kind,axis=axis,degrees=angle,policy=policy,
                        affected=len(affected),detected=len(detected),detection_rate=ratio(detected,affected),
                        affected_missing=len(affected-observed),unaffected=len(unaffected),
                        false_rejects=len(rejected),false_reject_rate=ratio(rejected,unaffected & observed),
                        unaffected_missing=len(unaffected-observed),baseline_attempts_missed=(
                            len(selected-attempted) if policy=="adaptive" else 0),
                        attempts=len(attempted if policy=="adaptive" else selected),
                        logged=len(observed),passing=len(passes(rows)),components=graph["component_count"],
                        largest=graph["largest_ratio"],bridges=len(graph["bridges"]),isolated=len(graph["isolated"])))
                print(name,records[-1]["detected"],records[-1]["false_rejects"],flush=True)
    assert digest(pto)==point_hash
    table(out/"rotation_negative_controls.csv",records)
    np.savez_compressed(root/"fixed_points.npz",**{f"{index[a]}_{index[b]}":np.stack(xy)
                        for (a,b),xy in {**original,**fixed}.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("src",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.src,args.out.resolve())
