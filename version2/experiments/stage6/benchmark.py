"""Benchmark pretrained and SIFT correspondences in one reproducible protocol."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from urllib.parse import urlparse

import cv2
import numpy as np

from version2.calibration.calibrate import scale_intrinsics
from version2.diagnostics.dataset import project
from version2.diagnostics.run_diagnostics import save
from version2.experiments.stage3.matching import hull, ratio_matches
from version2.experiments.stage5.protocol import assess
from version2.source_code.io_utils import read_image


METHODS=("sift","superpoint","aliked","loftr")
EVAL_SIZE=(1500,1125)


def frame(path, side):
    img=read_image(path)
    if img is None:
        raise ValueError(f"Could not decode {path}")
    h,w=img.shape[:2]
    factor=side/max(h,w)
    return cv2.resize(img,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA),(w,h)


def convert(points, source, destination):
    """Use pixel centers consistently when transferring matching coordinates."""
    return (np.asarray(points,dtype=np.float64)+.5)*(np.asarray(destination)/source)-.5


def pair_list(source, all_candidates=False):
    """Freeze a small stratified set from the already measured Stage 4 graph."""
    with (source/"pair_geometry.csv").open(encoding="utf-8-sig") as stream:
        rows=list(csv.DictReader(stream))
    chosen=[]
    def pick(predicate, n):
        options=[p for p in rows if predicate(p) and p not in chosen]
        options.sort(key=lambda p:int(p["mutual_unique"]),reverse=True)
        chosen.extend(options[:n])
    def both(a,b):
        return lambda p: {p["source"].split("/")[0],p["target"].split("/")[0]}=={a,b}
    for a,b in (("215045","211055"),("213742","213746"),("210904","210816")):
        pick(lambda p:any(a in p[k] for k in ("source","target")) and
             any(b in p[k] for k in ("source","target")),1)
    for a,b,n in (("horizontal","upper",2),("horizontal","lower",2),("upper","zenith",1),
                  ("lower","nadir",1),("lower","lower",1)):
        pick(both(a,b),n)
    if len(chosen)!=10:
        raise ValueError(f"Expected 10 distinct benchmark pairs, selected {len(chosen)}")
    if all_candidates:
        chosen.extend(row for row in rows if row not in chosen)
    return [(p["source"],p["target"]) for p in chosen]


def load_matcher(method, device, max_features, offline=False):
    """Load upstream models lazily so each missing dependency is recorded."""
    if method=="sift":
        sift=cv2.SIFT_create(nfeatures=max_features)

        @lru_cache(maxsize=40)
        def extract(token, image_path, side):
            im,_=frame(Path(image_path),side)
            kp,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None)
            return np.array([p.pt for p in kp]).reshape(-1,2),desc

        def matching(a,b,im_a,im_b,side):
            pa,da=extract(a,str(im_a),side)
            pb,db=extract(b,str(im_b),side)
            bf=cv2.BFMatcher()
            refs,_=ratio_matches(bf,da,db,.75)
            back,_=ratio_matches(bf,db,da,.75)
            pairs=[(i,j) for i,j in refs.items() if back.get(j)==i]
            if not pairs:
                return np.empty((0,2)),np.empty((0,2)),np.empty(0)
            i,j=np.asarray(pairs).T
            return pa[i],pb[j],np.ones(len(i))
        return matching

    import torch
    torch.set_num_threads(4)
    if method in ("superpoint","aliked"):
        from lightglue import ALIKED, LightGlue, SuperPoint
        from lightglue.utils import rbd
        cls={"superpoint":SuperPoint,"aliked":ALIKED}[method]
        def cached_weight(url, model_dir=None, map_location=None, file_name=None, **kwargs):
            folder=Path(model_dir or Path(torch.hub.get_dir())/"checkpoints")
            return torch.load(folder/(file_name or Path(urlparse(url).path).name),
                              weights_only=True,map_location=map_location or "cpu")

        if offline:
            with patch.object(torch.hub,"load_state_dict_from_url",cached_weight):
                extractor=cls(max_num_keypoints=max_features).eval().to(device)
                matcher=LightGlue(features=method,flash=False).eval().to(device)
        else:
            extractor=cls(max_num_keypoints=max_features).eval().to(device)
            matcher=LightGlue(features=method,flash=False).eval().to(device)

        @lru_cache(maxsize=40)
        @torch.inference_mode()
        def extract(token, image_path, side):
            im,_=frame(Path(image_path),side)
            x=torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).float().permute(2,0,1)/255
            return extractor.extract(x.to(device),resize=None)

        @torch.inference_mode()
        def matching(a,b,im_a,im_b,side):
            fa,fb=extract(a,str(im_a),side),extract(b,str(im_b),side)
            m=matcher({"image0":fa,"image1":fb})
            fa,fb,m=[rbd(x) for x in (fa,fb,m)]
            ij=m["matches"]
            return (fa["keypoints"][ij[:,0]].cpu().numpy(),fb["keypoints"][ij[:,1]].cpu().numpy(),
                    m["scores"].cpu().numpy())
        return matching

    # Kornia's implementation loads the original authors' Indoor checkpoint.
    from kornia.feature import LoFTR
    if offline:
        checkpoint=Path(torch.hub.get_dir())/"checkpoints"/"loftr_indoor.ckpt"
        state=torch.load(checkpoint,weights_only=True,map_location="cpu")
        matcher=LoFTR(pretrained=None)
        matcher.load_state_dict(state["state_dict"])
        matcher=matcher.eval().to(device)
    else:
        matcher=LoFTR(pretrained="indoor").eval().to(device)

    @torch.inference_mode()
    def matching(a,b,im_a,im_b,side):
        tensors=[]
        shapes=[]
        for path in (im_a,im_b):
            im,_=frame(path,side)
            gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            h,w=gray.shape
            resized=cv2.resize(gray,(w//8*8,h//8*8))
            tensors.append(torch.from_numpy(resized).float()[None,None].to(device)/255)
            shapes.append((resized.shape[::-1],(w,h)))
        out=matcher(dict(image0=tensors[0],image1=tensors[1]))
        u,v=(convert(out[f"keypoints{i}"].cpu().numpy(),*shapes[i]) for i in range(2))
        return u,v,out["confidence"].cpu().numpy()
    return matching


def heldout_region(points):
    """Withhold fixed interleaved source tiles from every method's training."""
    tile=(points//125).astype(int)
    return (tile[:,0]+2*tile[:,1])%4==0


def benchmark(source,root,methods,device,side,cache_version,offline=False,all_candidates=False,
              max_features=1200,pair_ids=None):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(13)
    paths={p.relative_to(source/"input").as_posix():p for p in (source/"input").rglob("*.jpg")}
    pairs=list(enumerate(pair_list(source,all_candidates)))
    if pair_ids is not None:
        if set(pair_ids)-{i for i,_ in pairs}:
            raise ValueError("Pair ID outside the selected benchmark")
        pairs=[pair for pair in pairs if pair[0] in pair_ids]
    save(root,"benchmark_pairs.csv",[dict(pair=i,source=a,target=b) for i,(a,b) in pairs])
    cal=json.loads(Path("outputs/stage5/camera_matrix.json").read_text(encoding="utf-8"))
    k=scale_intrinsics(np.array(cal["K"]),cal["native_size"],EVAL_SIZE)
    available={}
    results=[]
    if "sift" not in methods:
        methods=["sift",*methods]
    for method in methods:
        start=perf_counter()
        try:
            match=load_matcher(method,device,max_features,offline)
        except (ImportError,RuntimeError,ValueError,OSError,KeyError) as e:
            available[method]={"status":"blocked","detail":str(e)}
            for index,(a,b) in pairs:
                results.append(dict(pair=index,source=a,target=b,method=method,status="blocked",detail=str(e)))
            continue
        available[method]={"status":"loaded","seconds":perf_counter()-start}
        for index,(a,b) in pairs:
            start=perf_counter()
            stats=dict(pair=index,source=a,target=b,method=method)
            key=hashlib.sha256((f"{method}:{side}:{max_features}:{cache_version}:{a}:{b}:"+
                      hashlib.sha256(paths[a].read_bytes()).hexdigest()+
                      hashlib.sha256(paths[b].read_bytes()).hexdigest()).encode()).hexdigest()[:20]
            cache=root/"cache"/f"{method}_{index}_{key}.npz"
            stats["cache_file"]=cache.name
            try:
                cached=cache.exists()
                if cached:
                    with np.load(cache,allow_pickle=False) as z:
                        u,v,c=z["u"],z["v"],z["confidence"]
                else:
                    match_start=perf_counter()
                    u,v,c=match(a,b,paths[a],paths[b],side)
                    stats["inference_seconds"]=perf_counter()-match_start
                    u,v=(convert(pts,frame(paths[name],side)[0].shape[:2][::-1],EVAL_SIZE)
                         for pts,name in ((u,a),(v,b)))
                    # One match per source and target site, ordered by confidence.
                    seen_a,seen_b,keep=set(),set(),[]
                    for i in np.argsort(-c,kind="stable"):
                        x,y=tuple(np.round(u[i],1)),tuple(np.round(v[i],1))
                        if x not in seen_a and y not in seen_b and np.isfinite([*x,*y,c[i]]).all():
                            seen_a.add(x)
                            seen_b.add(y)
                            keep.append(i)
                    u,v,c=u[keep],v[keep],c[keep]
                    cache.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(cache,u=u,v=v,confidence=c)
                elapsed=perf_counter()-start
                test=heldout_region(u)
                shape=EVAL_SIZE[::-1]
                stats.update(status="measured",unique=len(u),train=int((~test).sum()),holdout=int(test.sum()),
                             matcher_seconds=elapsed,cached=cached,source_hull=hull(u,shape),target_hull=hull(v,shape))
                if method=="sift":
                    ref=u[test],v[test]
                    ref_path=root/"cache"/f"reference_{index}.npz"
                    np.savez_compressed(ref_path,u=ref[0],v=ref[1])
                else:
                    with np.load(root/"cache"/f"reference_{index}.npz",allow_pickle=False) as z:
                        ref=z["u"],z["v"]
                for label,points in (("own",(u[test],v[test])),("common",ref)):
                    val=assess((u[~test],v[~test]),points,k,k,(shape,shape))
                    stats.update({f"{label}_{p}":x for p,x in val.items() if p!="relative_rotation"})
                    if len(points[0])>=8 and (~test).sum()>=4:
                        cv2.setRNGSeed(13)
                        h,_=cv2.findHomography(u[~test],v[~test],cv2.RANSAC,4.)
                        if h is not None:
                            err=np.linalg.norm(project(h,points[0])-points[1],axis=1)
                            if np.isfinite(err).all():
                                stats[f"{label}_homography_median"]=float(np.median(err))
                                stats[f"{label}_homography_p90"]=float(np.quantile(err,.9))
            except (RuntimeError,ValueError,OSError,cv2.error) as e:
                stats.update(status="failed",detail=str(e))
            results.append(stats)
            print(method,index,stats["status"],stats.get("unique"),stats.get("common_median"),flush=True)
        save(root,"matcher_comparison.csv",results)
    save(root,"matcher_comparison.csv",results)
    save(root,"matcher_status.json",available)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("outputs/stage4/supplemented"))
    parser.add_argument("--output",type=Path,default=Path("outputs/stage6"))
    parser.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--side",type=int,default=960)
    parser.add_argument("--max-features",type=int,default=1200)
    parser.add_argument("--pairs",nargs="+",type=int,help="Run only the requested benchmark pair IDs")
    parser.add_argument("--cache-version",default="v1")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--all-candidates",action="store_true")
    args=parser.parse_args()
    benchmark(args.source,args.output,args.methods,args.device,args.side,args.cache_version,
              args.offline,args.all_candidates,args.max_features,args.pairs)
