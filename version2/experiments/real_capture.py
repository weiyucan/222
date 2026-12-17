"""Validate a layered real capture and export gated spherical panorama artifacts."""
import argparse
import re
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from version2.diagnostics.dataset import inspect
from version2.diagnostics.geometry import area, attitude, coverage, missing_regions, sample_angles
from version2.diagnostics.run_diagnostics import estimate, metrics, png, save
from version2.experiments.stage3.geometry import bearings, evaluate, graph, rotation_angle
from version2.experiments.stage3.matching import scan
from version2.experiments.stage3.run_stage3 import CONFIG, Camera
from version2.experiments.stage3.visualization import dataset_sheet, model_figures, font
from version2.source_code.config import IMAGE_EXTENSIONS
from version2.source_code.io_utils import natural_sort_key, read_image
from version2.source_code.spherical360 import render_equirectangular


WORK_SIDE = 1500
QUICK_HEIGHT = 360
PREVIEW_HEIGHT = 1024
FINAL_HEIGHT = 2048


def discover(root: Path) -> list[Path]:
    """Read nested capture folders, sorting shot timestamps where available."""
    records = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        with Image.open(path) as image:
            exif = image.getexif()
            shot = str(exif.get_ifd(34665).get(36867, ""))
        timestamp = re.search(r"(\d{8})[_-](\d{6})",path.name)
        key = (re.sub(r"\D","",shot)[:14] or ("".join(timestamp.groups()) if timestamp else ""))
        records.append(((not bool(key),key,natural_sort_key(path.relative_to(root))),path))
    if len(records)<8:
        raise ValueError("At least eight readable source photos are required")
    return [p for _,p in sorted(records,key=lambda row:row[0])]


def load_work(paths: list[Path]) -> tuple[list, list]:
    """Decode with the repo reader and bound retained image memory."""
    images, original = [], []
    for path in paths:
        image=read_image(path)
        if image is None:
            raise RuntimeError(f"Could not decode {path}")
        h,w=image.shape[:2]
        factor=min(1.,WORK_SIDE/max(h,w))
        with Image.open(path) as raw:
            orient=raw.getexif().get(274)
            expected=raw.size[::-1] if orient in (5,6,7,8) else raw.size
            original.append(dict(raw_width=raw.width,raw_height=raw.height,decoded_width=w,decoded_height=h,
                                 expected_decoded_size_matches=(w,h)==expected,
                                 exif_transform=orient if orient else "unknown"))
        images.append(cv2.resize(image,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA))
    return images,original


def draw_graph(root, ids, layers, edges, audit):
    from PIL import ImageDraw
    canvas=Image.new("RGB",(900,820),"white")
    d=ImageDraw.Draw(canvas)
    n=len(ids)
    xy=[(450+360*np.cos(t),430+345*np.sin(t)) for t in np.arange(n)*2*np.pi/n]
    colors=dict(horizontal="#1767aa",upper="#bd5825",lower="#167b58",zenith="#871a82",nadir="#222222")
    d.text((20,10),"Verified pure-rotation edges (green), homography-supported overlap (gray)",fill="black",font=font())
    d.text((20,31),"Blue horizontal, orange upper, green lower, purple zenith, black nadir",fill="black",font=font())
    for i,j in audit:
        d.line((xy[i],xy[j]),fill="#c1c3c8",width=1)
    for i,j in edges:
        d.line((xy[i],xy[j]),fill="#16895a",width=3)
    for i,(x,y) in enumerate(xy):
        d.ellipse((x-10,y-10,x+10,y+10),fill=colors.get(layers[i],"#555"))
        d.text((x,y),str(i),fill="white",font=font(),anchor="mm")
    canvas.save(root/"match_graph.png")


def reasons_for_gate(erp: float, pose_edges: int, layer_links: int,
                     validated_components: int, missing: int) -> list[str]:
    """Expose separate coverage and independent geometry failure reasons."""
    return ([f"ERP {erp:.4%} is below 70%"] if erp<.70 else []) + (
        ["Fewer than two verified links across one or more neighboring capture layers"] if layer_links<2 else []) + (
        ["The validated pose graph does not connect all participating cameras"] if validated_components!=1 else []) + (
        ["Fewer than eight independently verified pose edges"] if pose_edges<8 else []) + (
        [f"{missing} input images excluded by Stitcher"] if missing else [])


def run(source: Path, root: Path) -> None:
    start=perf_counter()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(CONFIG["seed"])
    paths=discover(source)
    ids=[p.relative_to(source).as_posix() for p in paths]
    layers=[Path(i).parts[0] if len(Path(i).parts)>1 else "unknown" for i in ids]
    images,sizes=load_work(paths)
    inventory,features,duplicates=inspect(paths,images,CONFIG["side"],CONFIG["features"])
    for i,row in enumerate(inventory):
        row.update(id=ids[i],layer=layers[i],**sizes[i])
    save(root,"dataset_inventory.csv",inventory)
    save(root,"duplicates.csv",duplicates)
    (root/"dataset").mkdir(exist_ok=True)
    dataset_sheet(root,images,[dict(row,id=row["id"] if "/" in row["id"] else "unknown/"+row["id"])
                               for row in inventory])
    (root/"dataset/contact_sheet.jpg").replace(root/"input_contact_sheet.jpg")
    print(f"Decoded {len(images)} source images; estimating automatic cameras",flush=True)
    cameras,scale,component=estimate(images,list(range(len(images))))
    pose=[]
    for i,(k,r,shape) in cameras.items():
        axis,y,p,b=attitude(r)
        pose.append(dict(index=i,id=ids[i],layer=layers[i],yaw=float(y),pitch=float(p),
                         roll=float(b) if np.isfinite(b) else None,axis=axis.tolist(),
                         fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2]),
                         rotation_error=float(np.linalg.norm(r.T@r-np.eye(3))),
                         det_R=float(np.linalg.det(r)),workScale=scale))
    save(root,"camera_poses.csv",pose)
    save(root,"camera_matrices.json",[dict(index=i,id=ids[i],K=k.tolist(),R=r.tolist(),shape=shape)
                                      for i,(k,r,shape) in cameras.items()])
    count,mask=coverage(list(cameras.values()),QUICK_HEIGHT)
    quick=metrics(count,mask)
    print(f"Quick ERP {quick['pixel']:.2%}; checking held-out geometry",flush=True)
    prior=np.median([k for k,_,_ in cameras.values()],axis=0)
    intr={i:cameras[i][0] if i in cameras else prior for i in range(len(images))}
    # Stage 3 matcher uses qualified IDs to identify groups.
    names=[p if "/" in p else f"unknown/{p}" for p in ids]
    pairs,edges,holdouts=scan(features,[im.shape[:2] for im in images],names,intr,CONFIG)
    accepted,overlap={},{}
    for row in pairs:
        i,j=row["i"],row["j"]
        if (i,j) not in holdouts:
            continue
        pair=holdouts[i,j]
        if row.get("M3_median") is not None and row["M3_median"]<=6 and row.get("M3_outliers",1)<=.45 and (
                min(row["homography_hull_i"],row["homography_hull_j"])>=.005):
            overlap[i,j]=np.eye(3)
        if i not in cameras or j not in cameras:
            continue
        ki,ri,_=cameras[i]
        kj,rj,_=cameras[j]
        r=rj.T@ri
        e=evaluate(kj@r@np.linalg.inv(ki),kj,pair["u"],pair["v"],(bearings(ki,pair["u"])@r.T)[:,2]>0)
        row.update({f"M1_{k}":v for k,v in e.items()})
        if (i,j) in edges and e["median"] is not None and e["median"]<=4 and e["outliers"]<=.25:
            accepted[i,j]=edges[i,j]
    save(root,"pair_geometry.csv",pairs)
    draw_graph(root,ids,layers,accepted,overlap)
    topology=graph(list(cameras),accepted)
    save(root,"match_graph.json",topology)
    chain=("nadir","lower","horizontal","upper","zenith")
    crossings=[]
    for a,b in zip(chain,chain[1:]):
        keys=[(i,j) for i,j in accepted if {layers[i],layers[j]}=={a,b}]
        weak=[(i,j) for i,j in overlap if {layers[i],layers[j]}=={a,b}]
        crossings.append(dict(source=a,target=b,verified=len(keys),overlap=len(weak),
                              edges=[[ids[i],ids[j]] for i,j in keys]))
    save(root,"layer_connections.csv",crossings)
    horizontal=[i for i,v in enumerate(layers) if v=="horizontal"]
    ring,product=[],np.eye(3)
    for i,j in zip(horizontal,horizontal[1:]+horizontal[:1]):
        key=tuple(sorted((i,j)))
        row=next(p for p in pairs if (p["i"],p["j"])==key)
        if key in accepted:
            q=accepted[key]
            product=(q if i<j else q.T)@product
        ring.append(dict(source=ids[i],target=ids[j],verified=key in accepted,
                         reciprocal=row["mutual_unique"],M1_median=row.get("M1_median")))
    save(root,"horizontal_ring.json",dict(edges=ring,closure_deg=rotation_angle(product)
         if ring and all(r["verified"] for r in ring) else None))
    count,mask=coverage(list(cameras.values()),PREVIEW_HEIGHT)
    measured=metrics(count,mask)
    lat,lon=sample_angles(PREVIEW_HEIGHT)
    direction={}
    for label,rows,cols in [
        ("top",lat>=np.pi/4,np.ones(len(lon),bool)),("bottom",lat<=-np.pi/4,np.ones(len(lon),bool)),
        *((label,np.abs(lat)<np.pi/4, np.abs((lon-angle+np.pi)%(2*np.pi)-np.pi)<np.pi/4)
          for label,angle in (("front",0),("right",np.pi/2),("back",np.pi),("left",-np.pi/2))),
    ]:
        direction[label]=float(mask[np.ix_(rows,cols)].mean())
    labels,largest=missing_regions(mask)
    measured["largest_gap"]=area(labels==largest) if largest else 0.
    reasons=reasons_for_gate(measured["pixel"],len(accepted),min(c["verified"] for c in crossings),
                             len(topology["components"]),len(images)-len(cameras))
    # Keep the 2K artifact diagnostic until real image continuity has been visually reviewed.
    png(root/"coverage_mask.png",mask.astype(np.uint8)*255)
    np.save(root/"coverage_count.npy",count)
    target=root/"rejected_panorama_2048.png" if reasons else root/"pending_visual_review_2048.png"
    try:
        image=render_equirectangular([images[i] for i in cameras],
              [Camera(k,r) for k,r,_ in cameras.values()],1.,PREVIEW_HEIGHT,
              mask_path=root/"render_mask.png")
    except RuntimeError:
        rejected=root/"render_mask_rejected.png"
        if not rejected.exists():
            raise
        image=cv2.imdecode(np.fromfile(rejected,np.uint8),cv2.IMREAD_COLOR)
    png(target,cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    model_figures(root,image,count,pose,accepted=False)
    pose_errors=[p["M1_median"] for p in pairs if p.get("M1_median") is not None and
                 (p["i"],p["j"]) in overlap]
    summary=dict(status="rejected" if reasons else "pending_visual_review",image=target.name,
        width=2*PREVIEW_HEIGHT,height=PREVIEW_HEIGHT,input=len(images),used=len(component),
        excluded=[ids[i] for i in range(len(images)) if i not in cameras],quick=quick,coverage=measured,
        direction_coverage=direction,reasons=reasons,verified_edges=len(accepted),overlap_edges=len(overlap),
        independent_rotation_edges=len(edges),verified_components=len(topology["components"]),
        M1_overlap_pair_median=float(np.median(pose_errors)) if pose_errors else None,
        layers={layer:layers.count(layer) for layer in sorted(set(layers))},crossings=crossings,
        focal_median=float(np.median([p["fx"] for p in pose])),work_side=WORK_SIDE,
        seconds=perf_counter()-start,opencv=cv2.__version__,seed=CONFIG["seed"],threads=1)
    save(root,"summary.json",summary)
    save(root,"comparison.csv",[
        dict(group="A",status=summary["status"],input=len(images),used=len(component),
             erp=measured["pixel"],sphere=measured["sphere"],reason="; ".join(reasons)),
        dict(group="B",status="N/A",reason="No verified camera calibration"),
        dict(group="C",status="N/A",reason="No measured camera angles"),
    ])
    print(summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("version2/raw14"))
    parser.add_argument("--output",type=Path,default=Path("outputs/stage4/real"))
    args=parser.parse_args()
    run(args.input,args.output)
