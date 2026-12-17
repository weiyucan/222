"""Run independent cross-capture geometry experiments for raw5/raw6."""
import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from version2.diagnostics.dataset import inspect
from version2.diagnostics.geometry import area, attitude, coverage, missing_regions
from version2.diagnostics.run_diagnostics import estimate, metrics, png, save
from version2.source_code.io_utils import load_image_paths, load_images
from .geometry import bearings, evaluate, fusion_ready, graph, optimize_rotations, robust_rotation, rotation_angle
from .matching import scan
from .visualization import dataset_sheet, evidence_figures, model_figures, comparison_figure


CONFIG = dict(seed=13,threads=1,stitcher_confidence=.5,side=960,features=1100,
              ratio=.75,minimum_matches=21,minimum_holdout=8,minimum_inliers=10,
              minimum_hull=.005,bearing_cutoff=.22,pixel_cutoff=4.,gate=.70,
              height=1706,focal_factors=[.8,.9,1.,1.1,1.2])


def image_id(path: Path) -> str:
    """Use a qualified identifier that is stable for same-named images."""
    return f"{path.parent.name}/{path.name}"


def load(input_root: Path):
    paths = [p for group in ("raw5","raw6") for p in load_image_paths([input_root/group])]
    ids = [image_id(p) for p in paths]
    layers = {i:("horizontal" if p.parent.name=="raw5" else
                "floor" if p.name in {f"{j}.jpg" for j in range(1,9)} else
                "transition" if p.name=="9.jpg" else "ceiling") for i,p in enumerate(paths)}
    return paths,ids,layers


def feature_inventory(paths, images, root):
    """Reuse the Stage 2 extraction and persist a checksum-keyed descriptor cache."""
    from hashlib import sha256
    hashes = [sha256(p.read_bytes()).hexdigest() for p in paths]
    config = [cv2.__version__,CONFIG["side"],CONFIG["features"],hashes,[image_id(p) for p in paths]]
    cache = root/"dataset/features.npz"
    metadata = root/"dataset/cache_metadata.json"
    if cache.is_file() and metadata.is_file():
        data = json.loads(metadata.read_text(encoding="utf-8"))
        if data["key"]==config:
            with np.load(cache,allow_pickle=False) as archive:
                features = [(archive[f"p{i}"],archive[f"d{i}"]) for i in range(len(paths))]
            return data["inventory"], [(p,d if len(d) else None) for p,d in features], data["duplicates"]
    inventory, features, duplicates = inspect(paths,images,CONFIG["side"],CONFIG["features"])
    for i,row in enumerate(inventory):
        row.update(id=image_id(paths[i]), capture=paths[i].parent.name)
    for row in duplicates:
        row.update(id_i=inventory[row["i"]]["id"],id_j=inventory[row["j"]]["id"],
                   candidate=bool(row["candidate"]))
    save(root,"dataset/cache_metadata.json",dict(key=config,inventory=inventory,duplicates=duplicates))
    np.savez_compressed(cache,**{key:arr for i,(p,d) in enumerate(features) for key,arr in
                      ((f"p{i}",p),(f"d{i}",d if d is not None else np.empty((0,128),np.float32)))})
    return inventory,features,duplicates


@dataclass
class Camera:
    """Adapter for the existing spherical renderer."""
    matrix: np.ndarray
    R: np.ndarray

    def K(self):
        return self.matrix


def reconstruction(root, cams, images, names, height, facts):
    """Export ERP evidence with Stage 1's renderer and the unchanged gate."""
    from version2.source_code.spherical360 import render_equirectangular

    count,mask = coverage(list(cams.values()),height)
    labels,largest = missing_regions(mask)
    result = metrics(count,mask)
    result["largest_gap"] = area(labels==largest) if largest else 0.
    result["passes_erp"] = result["pixel"]>=CONFIG["gate"]
    result["accepted"] = bool(result["passes_erp"] and facts)
    stem = "accepted" if result["accepted"] else "rejected"
    png(root/f"{stem}_mask.png",mask.astype(np.uint8)*255)
    del labels
    np.save(root/"coverage_count.npy",count)
    poses = []
    for index,(k,r,shape) in cams.items():
        axis,yaw,pitch,roll = attitude(r)
        poses.append(dict(id=names[index],index=index,yaw=float(yaw),pitch=float(pitch),
                          roll=float(roll) if np.isfinite(roll) else None,axis=axis.tolist(),K=k.tolist(),R=r.tolist()))
    save(root,"poses.json",poses)
    try:
        rendered = render_equirectangular([images[i] for i in cams],
                   [Camera(k,r) for k,r,_ in cams.values()],1.,height,
                   mask_path=root/f"{stem}_render_mask.png")
        png(root/f"{stem}_erp.png",cv2.cvtColor(rendered,cv2.COLOR_BGR2RGB))
    except RuntimeError as error:
        path = root/f"{stem}_render_mask_rejected.png"
        if not path.exists():
            raise
        rendered = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        result["render_status"]=str(error)
    model_figures(root,rendered,count,poses,accepted=result["accepted"])
    fx = [float(k[0,0]) for k,_,_ in cams.values()]
    return dict(**result,focal_min=min(fx),focal_median=float(np.median(fx)),focal_max=max(fx))


def base_estimate(images, ids):
    """Use the Stage 2 fixed Stitcher factory and component mapping."""
    return estimate(images,ids,seed=CONFIG["seed"])[0]


def run(input_root: Path, root: Path, selection: str, height: int) -> None:
    previous = root/"summary.json"
    if previous.exists() and selection!="ABCDEFG":
        old = json.loads(previous.read_text(encoding="utf-8"))
        if old["height"]!=height:
            raise ValueError("Use a separate output directory for a different ERP resolution")
    cv2.setNumThreads(CONFIG["threads"])
    cv2.setRNGSeed(CONFIG["seed"])
    paths,names,layers = load(input_root)
    images = load_images(paths)
    stages = dict(A=[i for i in layers if layers[i]!="horizontal"],
                  B=[i for i in layers if layers[i]=="horizontal"],C=list(layers))
    stages.update(D=stages["B"]+[i for i in layers if layers[i]=="floor"],
                  E=stages["B"]+[i for i in layers if layers[i]=="ceiling"])
    save(root,"config.json",dict(**(CONFIG | {"height":height}),opencv=cv2.__version__,
         numpy=np.__version__,python=sys.version,groups={k:[names[i] for i in v] for k,v in stages.items()},
         holdout="unique sites, shuffled split; no model-specific validation inliers",
         m4="not run: no independently calibrated K or verified translation baseline"))
    inventory,features,duplicates = feature_inventory(paths,images,root)
    save(root,"dataset/inventory.csv",inventory)
    save(root,"dataset/duplicates.csv",duplicates)
    dataset_sheet(root,images,inventory)
    cached, elapsed, errors = {},{},{}
    for g in ("A","B"):
        t=perf_counter()
        try:
            cached[g]=base_estimate(images,stages[g])
        except (RuntimeError,cv2.error) as error:
            errors[g]=str(error)
        elapsed[g]=perf_counter()-t
        print(f"{g} intrinsics reference: {len(cached.get(g,{}))} cameras",flush=True)
    intrinsics={}
    for g in ("A","B"):
        # Median from the independently estimated same-capture reference; no cross-fit.
        candidates = [k for k,_,_ in cached.get(g,{}).values()]
        if not candidates:
            raise RuntimeError(f"Could not estimate provisional intrinsics for {g}: {errors[g]}")
        median = np.median(candidates,axis=0)
        intrinsics.update({i:median.copy() for i in stages[g]})
    shapes = [im.shape[:2] for im in images]
    print("Checking all within-capture and cross-capture image pairs",flush=True)
    rows,edges,pairs=scan(features,shapes,names,intrinsics,CONFIG)
    save(root,"cross_matching/pairs.csv",rows)
    cross=[r for r in rows if r["cross"]]
    save(root,"cross_matching/cross_pairs.csv",cross)
    topology=graph(list(layers),edges)
    save(root,"rotation_graph/graph.json",topology)
    ring = stages["B"]
    ring_pairs = list(zip(ring,ring[1:]))+[(ring[-1],ring[0])]
    ring_rows, product, complete = [],np.eye(3),True
    indexed = {(p["i"],p["j"]):p for p in rows}
    for i,j in ring_pairs:
        key = tuple(sorted((i,j)))
        r = edges.get(key)
        entry = dict(source=names[i],target=names[j],independent_rotation=r is not None,
                     reciprocal=indexed[key]["mutual_unique"],reason=indexed[key]["reason"])
        if i in cached.get("B",{}) and j in cached["B"]:
            ri,rj=cached["B"][i][1],cached["B"][j][1]
            entry["stitcher_relative_deg"]=rotation_angle(rj.T@ri)
        if r is None:
            complete=False
        else:
            oriented = r if i<j else r.T
            product=oriented@product
            entry["independent_relative_deg"]=rotation_angle(oriented)
        ring_rows.append(entry)
    save(root,"rotation_graph/horizontal_ring.json",
         dict(sequence=ring_rows,independent_closure_deg=rotation_angle(product) if complete else None,
              available=sum(p["independent_rotation"] for p in ring_rows)))
    save(root,"rotation_graph/edges.json",[
        dict(source=names[i],target=names[j],R_ij=r.tolist(),
             training_indices=pairs[i,j]["train_indices"].tolist(),
             training_inlier_rows=np.flatnonzero(pairs[i,j]["rotation_keep"]).tolist(),
             holdout_indices=pairs[i,j]["validation_indices"].tolist()) for (i,j),r in edges.items()])
    evidence_figures(root,images,names,layers,rows,pairs,edges)
    sensitivity=[]
    priority = {("raw5/17.jpg","raw6/9.jpg"),("raw5/18.jpg","raw6/9.jpg"),
                ("raw6/9.jpg","raw6/12.jpg")}
    for row in rows:
        i,j=row["i"],row["j"]
        if (i,j) not in pairs or not (row["cross"] or (names[i],names[j]) in priority):
            continue
        p=pairs[i,j]
        for factor in CONFIG["focal_factors"]:
            ki,kj=(intrinsics[q].copy() for q in (i,j))
            for k in (ki,kj):
                k[0,0]*=factor
                k[1,1]*=factor
            r,keep=robust_rotation(bearings(ki,p["ut"]),bearings(kj,p["vt"]),CONFIG["seed"],CONFIG["bearing_cutoff"])
            sensitivity.append(dict(source=names[i],target=names[j],focal_factor=factor,train_inliers=int(keep.sum()),
                  **evaluate(kj@r@np.linalg.inv(ki),kj,p["u"],p["v"],(bearings(ki,p["u"])@r.T)[:,2]>0)))
    save(root,"geometry/focal_sensitivity.csv",sensitivity)
    available={i for i in layers if topology["degrees"][i]>0}
    # Limit F/G to a single supported component containing all required layers.
    supported = [c for c in topology["components"] if len(c)>=3 and
                 fusion_ready(c,{e:r for e,r in edges.items() if set(e)<=set(c)},layers)]
    trustworthy=bool(supported)
    controls=[]
    known = dict(A="A_raw6",B="B_raw5",C="C_combined",D="D_horizontal_ground",E="E_horizontal_ceiling",
                 F="F_filtered",G="G_optimized")
    for g in selection:
        start=perf_counter()
        if g in ("F","G") and not trustworthy:
            controls.append(dict(group=g,status="N/A",reason="No verified component with independent cycle-supported floor and ceiling connections to horizontal images"))
            continue
        ids=stages.get(g)
        if g in ("F","G"):
            ids=max(supported,key=len)
        selected=set(ids)
        subedges={e:r for e,r in edges.items() if set(e)<=selected}
        subgraph=graph(ids,subedges)
        dest=root/"experiments"/known[g]
        row=dict(group=g,input=len(ids),components=len(subgraph["components"]),
                 cross_edges=sum(layers[i]=="horizontal" and layers[j]!="horizontal" for i,j in subedges),
                 triangles=len(subgraph["triangles"]),
                 triangle_median=float(np.median([p["deg"] for p in subgraph["triangles"]])) if subgraph["triangles"] else None)
        try:
            if g in errors:
                raise RuntimeError(errors[g])
            before = None
            if g=="G":
                before,cams=layered(ids,layers,subedges,pairs,intrinsics,shapes)
            else:
                cams=cached[g] if g in cached else base_estimate(images,ids)
            validation=[]
            for pair in rows:
                i,j=pair["i"],pair["j"]
                if i not in cams or j not in cams or (i,j) not in pairs:
                    continue
                ki,ri,_=cams[i]
                kj,rj,_=cams[j]
                r=rj.T@ri
                p=pairs[i,j]
                error=evaluate(kj@r@np.linalg.inv(ki),kj,p["u"],p["v"],(bearings(ki,p["u"])@r.T)[:,2]>0)
                prior={}
                if before is not None and (i,j) in subedges:
                    relative=before[j][1].T@before[i][1]
                    prior={f"initial_{k}":v for k,v in evaluate(kj@relative@np.linalg.inv(ki),kj,
                           p["u"],p["v"],(bearings(ki,p["u"])@relative.T)[:,2]>0).items()}
                validation.append(dict(source=names[i],target=names[j],holdout=pair["holdout"],
                                  hull_i=pair["holdout_hull_i"],hull_j=pair["holdout_hull_j"],cross=pair["cross"],
                                  trusted=pair["accepted"],**prior,**{f"M1_{k}":v for k,v in error.items()},
                                  **{k:v for k,v in pair.items() if k.startswith(("M2_","M3_"))}))
            save(dest,"holdout.csv",validation)
            comparable=[v for v in validation if v["M1_median"] is not None]
            med=lambda key: float(np.median([v[key] for v in comparable if v.get(key) is not None])) if any(
                v.get(key) is not None for v in comparable) else None
            trusted_cross=[v for v in validation if v["cross"] and v["trusted"]]
            evidence_ok=g in ("F","G") and bool(trusted_cross) and all(
                v["M1_median"] is not None and v["M1_median"]<=4 and v["M1_outliers"]<=.25 for v in trusted_cross)
            if g=="G":
                measured=[v for v in validation if v.get("initial_median") is not None and v["M1_median"] is not None]
                evidence_ok &= bool(measured) and np.median([v["M1_median"] for v in measured]) <= np.median(
                    [v["initial_median"] for v in measured])
            row.update(status="estimated",used=len(cams),excluded=" | ".join(names[i] for i in ids if i not in cams),
                       heldout_pairs=len(validation),m1_valid_pairs=len(comparable),
                       m1_median=med("M1_median"),m2_median=med("M2_median"),m3_median=med("M3_median"),
                       **reconstruction(dest,cams,images,names,height,evidence_ok))
        except (RuntimeError,cv2.error,ValueError,np.linalg.LinAlgError) as error:
            row.update(status="failed",reason=str(error))
        row["seconds"]=perf_counter()-start+elapsed.get(g,0.)
        controls.append(row)
        print(row,flush=True)
    if selection!="ABCDEFG" and (root/"summary.json").exists():
        old=json.loads((root/"summary.json").read_text(encoding="utf-8"))
        controls=sorted(controls+[r for r in old["groups"] if r["group"] not in selection],key=lambda r:r["group"])
    summary=dict(groups=controls,cross_candidates=len(cross),cross_verified=sum(r["accepted"] for r in cross),
                 qualified_components=len(supported),prior_independent_intrinsics={
                     "A_fx":float(intrinsics[stages["A"][0]][0,0]),"B_fx":float(intrinsics[stages["B"][0]][0,0])},
                 auxiliary_components=[[names[i] for i in c] for c in topology["components"]],
                 nonisolated=len(available),height=height)
    save(root,"comparison.csv",controls)
    comparison_figure(root,controls)
    save(root,"summary.json",summary)


def layered(ids,layers,edges,pairs,intrinsics,shapes):
    """Anchor a horizontal camera, initialize through redundant supported links, then refine."""
    anchor=next(i for i in ids if layers[i]=="horizontal")
    init={anchor:np.eye(3)}
    pending=set(ids)-{anchor}
    while pending:
        proposals=[]
        for i in sorted(pending):
            candidates=[]
            for j,rj in init.items():
                if (i,j) in edges:
                    candidates.append(rj@edges[i,j])
                elif (j,i) in edges:
                    candidates.append(rj@edges[j,i].T)
            if candidates and (layers[i]=="horizontal" or len(candidates)>=2):
                representative=min(candidates,key=lambda r:sum(rotation_angle(r.T@p) for p in candidates))
                if sum(rotation_angle(representative.T@p)<=3 for p in candidates)>=(1 if layers[i]=="horizontal" else 2):
                    proposals.append((layers[i]!="horizontal",-len(candidates),i,representative))
        if not proposals:
            raise RuntimeError("Layered initialization lacks multiple consistent initialized neighbors")
        _,_,i,r=min(proposals,key=lambda p:p[:3])
        init[i]=r
        pending.remove(i)
    ordered=list(init)
    index={i:k for k,i in enumerate(ordered)}
    observations=[]
    for i,j in edges:
        p=pairs[i,j]
        keep=p["rotation_keep"]
        observations.append((index[i],index[j],bearings(intrinsics[i],p["ut"][keep]),
                             bearings(intrinsics[j],p["vt"][keep])))
    optimized=optimize_rotations(list(init.values()),observations)
    before={i:(intrinsics[i],r,shapes[i]) for i,r in init.items()}
    after={i:(intrinsics[i],r,shapes[i]) for i,r in zip(ordered,optimized)}
    return before,after


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root",type=Path,default=Path("version2"))
    parser.add_argument("--output",type=Path,default=Path("outputs/stage3"))
    parser.add_argument("--groups",default="ABCDEFG",help="Letters of groups to run")
    parser.add_argument("--height",type=int,default=CONFIG["height"])
    ns=parser.parse_args()
    if not ns.groups or any(g not in "ABCDEFG" for g in ns.groups) or ns.height<16:
        parser.error("Supply groups A–G and a height of at least 16")
    run(ns.input_root,ns.output,"".join(dict.fromkeys(ns.groups)),ns.height)


if __name__=="__main__":
    main()
