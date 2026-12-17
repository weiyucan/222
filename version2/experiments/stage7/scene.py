"""Rebuild a manually configured scene from native, fixed-pose Hugin rasters."""
import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from version2.diagnostics.geometry import area


def read(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA")).copy()


def png(path,data):
    Image.fromarray(data).save(path)


def records(path, original_root):
    rows=[]
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("i "):
            continue
        p=Path(re.search(r' n"(.*)"',line)[1])
        if not p.is_absolute():
            p=(path.parent/p).resolve()
        with Image.open(p) as img:
            declared=tuple(int(re.search(rf"\b{k}(\d+)",line)[1]) for k in ("w","h"))
            if img.size!=declared:
                raise ValueError(f"PTO photo size differs: {p}")
            rows.append(dict(index=len(rows), path=str(p), size=list(img.size),
                             orientation=img.getexif().get(274), file=p.name,
                             relative=p.relative_to(original_root).as_posix()))
    return rows


def source_index(folder, shape, total):
    h,w=shape
    best=np.zeros(shape,np.float32)
    owner=np.full(shape,65535,np.uint16)
    for i,p in enumerate(sorted(folder.glob("layer_*.tif"))):
        with Image.open(p) as img:
            t=img.tag_v2
            x,y=(round(float(t.get(k,0))*float(t.get(r,1))) for k,r in ((286,282),(287,283)))
            valid=np.asarray(img.getchannel("A"))>0
        sy,sx=slice(y,y+valid.shape[0]),slice(x,x+valid.shape[1])
        quality=cv2.distanceTransform(np.pad(valid.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
        q=best[sy,sx]
        wins=valid&(quality>q)
        q[wins]=quality[wins]
        owner[sy,sx][wins]=i
    if i+1!=total:
        raise ValueError("Native remap input count differs from the PTO")
    return owner


def similarity(a,b):
    """Estimate a pixel-center registration from two overlapping RGB images."""
    sift=cv2.SIFT_create(nfeatures=3600)
    pa,da=sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),None)
    pb,db=sift.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_RGB2GRAY),None)
    pairs=[(m.queryIdx,m.trainIdx) for m,n in cv2.BFMatcher().knnMatch(da,db,k=2)
           if m.distance<.72*n.distance]
    u,v=[np.array([kp[p[i]].pt for p in pairs],np.float32) for i,kp in enumerate((pa,pb))]
    mat,ok=cv2.estimateAffinePartial2D(u,v,method=cv2.RANSAC,ransacReprojThreshold=2.5)
    if mat is None or int(ok.sum())<30:
        raise ValueError("Reference registration has too few inliers")
    err=np.linalg.norm(cv2.transform(u[None],mat)[0]-v,axis=1)[ok.ravel()>0]
    return mat,dict(inliers=int(ok.sum()),median_px=float(np.median(err)),matrix=mat.tolist())


def warp_local(base, raw, cfg, sheet, reference_to_target, scene, black):
    """Map dense inverse samples from this scene's reference mesh to original pixels."""
    # Reference contact sheets are color guides only. Register the left pane's
    # actual pixels to a native image proxy, accounting for its title and margins.
    resized=cv2.resize(raw,(600,round(raw.shape[0]*600/raw.shape[1])),interpolation=cv2.INTER_AREA)
    sheet_to_small,fit=similarity(sheet[:,:scene["sheet_crop_width"],:3],resized)
    scale_raw=np.array(raw.shape[1::-1])/np.array(resized.shape[1::-1])
    inv=cv2.invertAffineTransform(reference_to_target)
    target_corners=cv2.transform(np.array(scene["reference_crop"],np.float32).reshape(1,2,2),
                                 reference_to_target)[0]
    (x0,y0),(x1,y1)=np.int32([np.floor(target_corners.min(axis=0)),
                             np.ceil(target_corners.max(axis=0))])
    target=base[y0:y1,x0:x1]
    gy,gx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
    rx=inv[0,0]*gx+inv[0,1]*gy+inv[0,2]
    ry=inv[1,0]*gx+inv[1,1]*gy+inv[1,2]-cfg["vertical_offset"]
    if black:
        rows=cfg["rows"]
        ys=np.array([r[0] for r in rows])
        edges,ux,uy=[np.stack([np.interp(ry,ys,[r[k][j] for r in rows])
                               for j in range(6)],axis=-1) for k in (1,2,3)]
        k=np.sum(rx[:,:,None]>edges,axis=-1).clip(1,5)-1
        def pick(a,delta):
            return np.take_along_axis(a,(k+delta)[:,:,None],axis=-1)[:,:,0]
        t=(rx-pick(edges,0))/(pick(edges,1)-pick(edges,0))
        sx=pick(ux,0)+t*(pick(ux,1)-pick(ux,0))
        sy=pick(uy,0)+t*(pick(uy,1)-pick(uy,0))
        top=cfg["minimum_reference_y"]-cfg["vertical_offset"]
        start_x,end_y,slope=cfg["slope"]
        end=np.minimum(cfg["maximum_reference_y"]-cfg["vertical_offset"],
                       end_y-slope*np.maximum(0,rx-start_x))
        weight=np.clip((ry-top)/12,0,1)*np.clip((end-ry)/19,0,1)
        weight*=np.clip((rx-edges[:,:,0]+2)/7,0,1)*np.clip((edges[:,:,-1]+1-rx)/7,0,1)
    else:
        origin=cfg["target_origin"]
        source=cfg["source_origin"]
        step=cfg["scale"]
        v=(ry-origin[1])/step[1]
        u=(rx-origin[0]-cfg["shear"]*v)/step[0]
        sx,sy=source[0]+u,source[1]+v
        shape=np.zeros(cfg["mask_shape"],np.uint8)
        cv2.fillPoly(shape,[np.asarray(cfg["polygon"],dtype=np.int32)],1)
        dist=distance_transform_edt(shape)
        weight=cv2.remap(dist.astype(np.float32),rx.astype(np.float32),ry.astype(np.float32),
                         cv2.INTER_LINEAR).clip(0,5)/5
    nx=(sheet_to_small[0,0]*sx+sheet_to_small[0,1]*sy+sheet_to_small[0,2]+0.5)*scale_raw[0]-0.5
    ny=(sheet_to_small[1,0]*sx+sheet_to_small[1,1]*sy+sheet_to_small[1,2]+0.5)*scale_raw[1]-0.5
    # Reject inverted triangles, degenerate samples and padding.
    j=(np.gradient(nx,axis=1)*np.gradient(ny,axis=0)
       -np.gradient(nx,axis=0)*np.gradient(ny,axis=1))
    valid=(nx>=0)&(ny>=0)&(nx<raw.shape[1]-1)&(ny<raw.shape[0]-1)&(target[:,:,3]>0)
    flagged=int(np.count_nonzero((weight>0)&(j<=0)))
    weight=np.where(valid&(j>0),weight,0)
    texture=cv2.remap(raw,nx.astype(np.float32),ny.astype(np.float32),cv2.INTER_LINEAR)
    w=weight[:,:,None]
    target[:,:,:3]=np.rint(target[:,:,:3]*(1-w)+texture*w).astype(np.uint8)
    fit.update(box=[int(i) for i in (x0,y0,x1,y1)], warped_pixels=int(np.count_nonzero(weight)),
               rejected_nonpositive_jacobian=flagged)
    return fit


def render_scene(root, config, original_root):
    raw_pto=root/"baseline/baseline_4096.pto"
    all_rows=records(raw_pto,original_root.resolve())
    masked_pto=root/"chair_repair/chair_masked_4096.pto"
    def pose_lines(p):
        return [l for l in p.read_text(encoding="utf-8-sig").splitlines() if l.startswith(("i ","c "))]
    if pose_lines(raw_pto)!=pose_lines(masked_pto):
        raise ValueError("The mask variant changed camera parameters or control points")
    a=read(root/"baseline/hugin_4096.png")
    d=read(root/"chair_repair/hugin_masked_4096.png")
    h,w=a.shape[:2]
    if (w,h)!=(4096,2048):
        raise ValueError("Expected the native 4K scene render")
    history=Path(config["history"])
    old=read(history/"A_baseline.png")
    old_final=read(history/"preview_2048.png")
    y,x=np.ogrid[:h,:w]
    # Warp the observed 6C change support to the native raster. The canvas uses
    # the same ERP camera geometry, so half-pixel center mapping is exact.
    changed=np.any(old_final[:,:,:3]!=old[:,:,:3],axis=2)
    support=cv2.resize(changed.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
    sx=(x+.5)*old.shape[1]/w-.5
    sy=(y+.5)*old.shape[0]/h-.5
    x0,y0,x1,y1=config["inherited_seam_roi"]
    left,top,right,bottom=config["inherited_seam_feather"]
    wm=np.minimum.reduce(np.broadcast_arrays((sx-x0)/left,(x1-sx)/right,(sy-y0)/top,(y1-sy)/bottom))
    wm=np.clip(wm,0,1)
    wm=wm*wm*(3-2*wm)*support*(a[:,:,3]>0)*(d[:,:,3]>0)
    baseline=a.copy()
    baseline[:,:,:3]=np.rint(a[:,:,:3]*(1-wm[:,:,None])+d[:,:,:3]*wm[:,:,None]).astype(np.uint8)
    png(root/"final/panorama_original_4096.png",baseline)
    png(root/"baseline/native_stage6c_mask.png",np.any(a!=baseline,axis=2).astype(np.uint8)*255)
    png(root/"baseline/baseline_valid_mask.png",np.where(baseline[:,:,3]>0,255,0).astype(np.uint8))
    owner=source_index(root/"baseline/remap",(h,w),len(all_rows))
    np.save(root/"baseline/source_index.npy",owner)
    rng=np.random.default_rng(61)
    palette=rng.integers(50,255,(len(all_rows)+1,3),dtype=np.uint8)
    palette[-1]=0
    png(root/"baseline/source_index.png",palette[np.minimum(owner,len(all_rows))])
    config_dir=Path(config["reference"])
    ref=read(config_dir/"source.webp")
    proxy=cv2.resize(a[:,:,:3],(ref.shape[1],ref.shape[0]),interpolation=cv2.INTER_AREA)
    fit,report=similarity(ref[:,:,:3],proxy)
    if not np.allclose(fit,np.eye(2,3),atol=.75):
        raise ValueError(f"Reference ERP no longer aligns with the native camera layout: {fit}")
    ref_target=fit*2
    ref_target[:,2]+=.5
    result=baseline.copy()
    maps={}
    for key,options in [(k,config[k]) for k in ("black","red")]:
        row,=[r for r in all_rows if options["frame"] in r["file"]]
        raw=read(Path(row["path"]))[:,:,:3]
        maps[key]=warp_local(result,raw,options,read(config_dir/options["reference_sheet"]),
                             ref_target,config,key=="black")
        maps[key]["file"]=row["path"]
    png(root/"chair_repair/real_texture_4096.png",result)
    png(root/"chair_repair/real_repair_mask_4096.png",np.any(result!=baseline,axis=2).astype(np.uint8)*255)
    (root/"chair_repair/grid_mapping.json").write_text(json.dumps(dict(erp=report,local=maps),indent=2))
    (root/"baseline/input_manifest.json").write_text(json.dumps(all_rows,indent=2))
    print("native coverage",float((baseline[:,:,3]>0).mean()),area(baseline[:,:,3]>0),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True)
    args=parser.parse_args()
    render_scene(args.output,json.loads(args.config.read_text()),args.input)
