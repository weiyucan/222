"""Run reproducible raw6 diagnostics from the repository root."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from version2.source_code.blending import create_panorama_stitcher
from version2.source_code.io_utils import load_image_paths, load_images
from .dataset import inspect, match_pairs, residuals
from .geometry import area, attitude, component_indices, coverage, footprints, missing_regions, sample_angles
from .visualization import visualize


CONF = dict(seed=13, threads=1, pano_confidence=.5, height=1706, diagnostic_height=360,
            gate=.70, feature_side=960, features=1100, ratio=.75, ransac_px=4.,
            minimum_inliers=15, auxiliary_confidence=.5, minimum_hull_fraction=.005, repeats=3)


def save(root: Path, name: str, data) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
            writer.writeheader()
            writer.writerows(data)
    else:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def png(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def estimate(images: list, ids: list[int], *, seed: int | None = CONF["seed"]) -> tuple[dict, float, list[int]]:
    """Reuse Stage 1's Stitcher factory and retain the actual component mapping."""
    if seed is not None:
        cv2.setRNGSeed(seed)
    stitcher = create_panorama_stitcher(CONF["pano_confidence"])
    status = stitcher.estimateTransform([images[i] for i in ids])
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"estimateTransform status={status}")
    scale = stitcher.workScale()
    component = [int(i) for i in stitcher.component()]
    mapped = component_indices(component, ids)
    cameras = stitcher.cameras()
    if len(cameras) != len(mapped) or scale <= 0 or not np.isfinite(scale):
        raise RuntimeError("Invalid camera count or work scale")
    result = {}
    for i, camera in zip(mapped, cameras):
        matrix = camera.K().astype(np.float32)
        matrix[:2] *= 1 / scale
        rotation = camera.R
        if not np.isfinite(matrix).all() or not np.isfinite(rotation).all() or min(matrix[0,0], matrix[1,1]) <= 0:
            raise RuntimeError(f"Nonfinite camera parameters or nonpositive focal at image {i}")
        result[i] = (matrix, rotation, images[i].shape[:2])
    return result, scale, component


def metrics(count: np.ndarray, mask: np.ndarray) -> dict:
    """Compute area fractions over the full sphere and conditional overlap count."""
    sphere = area(mask)
    return dict(pixel=float(mask.mean()), sphere=sphere, missing=1-sphere,
                single=area(mask & (count == 1)), overlap=area(mask & (count >= 2)),
                mean_views=area(count * mask) / sphere if sphere else 0.)


def run(input_dir: Path, root: Path) -> None:
    paths = load_image_paths([input_dir])
    cv2.setNumThreads(CONF["threads"])
    cv2.setRNGSeed(CONF["seed"])
    images = load_images(paths)
    save(root,"experiments/experiment_config.json",dict(**CONF, input=str(input_dir),
         python=sys.version, executable=sys.executable, opencv=cv2.__version__, numpy=np.__version__,
         coverage_threshold="sum of depth squared > 1e-6", loader="version2.source_code.io_utils"))
    inventory, features, duplicates = inspect(paths, images, CONF["feature_side"], CONF["features"])
    for name, rows in (("dataset_inventory",inventory),("duplicate_analysis",duplicates)):
        save(root,f"dataset/{name}.csv",rows)
    dataset = dict(count=len(paths),numeric=sum(r["group"]=="numeric" for r in inventory),
                   identical=[d for d in duplicates if d["identical"]],
                   near_candidates=[d for d in duplicates if d["candidate"]],
                   metadata_known={key:sum(r[key]!="unknown" for r in inventory) for key in
                                   ("Orientation","Model","DateTimeOriginal","FocalLength","LensModel")})
    save(root,"dataset/dataset_summary.json",dataset)
    print("Inventory complete; fitting auxiliary SIFT homographies",flush=True)
    pairs, evidence = match_pairs(features, images, CONF["ratio"], CONF["ransac_px"])
    for row in pairs:
        row["edge"] = (row["inliers"] >= CONF["minimum_inliers"]
                       and row["confidence"] >= CONF["auxiliary_confidence"]
                       and min(row["hull_i"],row["hull_j"]) >= CONF["minimum_hull_fraction"])
    save(root,"matching/pairwise_matches.csv",pairs)
    ids = list(range(len(paths)))
    distinct = [i for i in ids if not any(d["identical"] and d["j"]==i for d in duplicates)]
    groups = dict(A=ids,B=[i for i in ids if inventory[i]["group"]=="numeric"],
                  C=[i for i in ids if inventory[i]["group"]!="numeric"],
                  D=distinct if distinct!=ids else [],E=[])
    results, main, main_residuals = [], None, []
    for group, selected in groups.items():
        if not selected:
            results.append(dict(group=group,status="N/A",reason="no verified exact duplicates" if group=="D"
                                else "no independently verified scene/sequence subset"))
            continue
        for repeat in range(1, (CONF["repeats"] if group=="A" else 1)+1):
            start = perf_counter()
            row = dict(group=group,repeat=repeat,input=len(selected))
            try:
                cameras, work_scale, component = estimate(images, selected)
                count, mask = coverage(list(cameras.values()),CONF["height"])
                rs = residuals(cameras,pairs,evidence,CONF["minimum_inliers"],CONF["ransac_px"])
                fx = [float(k[0,0]) for k,_,_ in cameras.values()]
                errs = [r["rotation_median"] for r in rs if r["rotation_median"] is not None]
                row.update(status="ok",used=len(cameras),participation=len(cameras)/len(selected),
                           excluded=" | ".join(paths[i].name for i in selected if i not in cameras),
                           focal_min=min(fx),focal_median=float(np.median(fx)),focal_max=max(fx),
                           median_pair_rotation_error=float(np.median(errs)) if errs else None,
                           passes_gate=float(mask.mean())>=CONF["gate"],**metrics(count,mask))
                if group=="A" and main is None:
                    main = cameras, work_scale, component, count, mask
                    main_residuals = rs
            except (cv2.error, RuntimeError, np.linalg.LinAlgError) as error:
                row.update(status="failed",reason=str(error))
            row["seconds"] = perf_counter()-start
            results.append(row)
            print(row,flush=True)
    save(root,"experiments/group_comparison.csv",results)
    if main is None:
        raise RuntimeError("No valid full dataset pose estimate; see group_comparison.csv")
    cameras, scale, component, count, mask = main
    poses, intrinsics, rotations = [], [], []
    for slot,(i,(k,r,(h,w))) in enumerate(cameras.items()):
        axis,yaw,pitch,roll = attitude(r)
        fx,fy,cx,cy = map(float,(k[0,0],k[1,1],k[0,2],k[1,2]))
        key = dict(index=i,name=paths[i].name,component_slot=slot,component_index=component[slot])
        poses.append(dict(**key,yaw=yaw,pitch=pitch,roll=roll if np.isfinite(roll) else None,
                          dx=axis[0].item(),dy=axis[1].item(),dz=axis[2].item(),
                          orthogonality=float(np.linalg.norm(r.T@r-np.eye(3))),
                          det_error=float(abs(np.linalg.det(r)-1))))
        intrinsics.append(dict(**key,workScale=scale,fx=fx,fy=fy,cx=cx,cy=cy,
                               hfov=float(np.degrees(np.arctan(cx/fx)+np.arctan((w-1-cx)/fx))),
                               vfov=float(np.degrees(np.arctan(cy/fy)+np.arctan((h-1-cy)/fy))),
                               center_offset=float(np.hypot(cx-w/2,cy-h/2))))
        rotations.append(dict(**key,K=k.tolist(),K_work=(k * [[scale],[scale],[1]]).tolist(),R=r.tolist()))
    save(root,"poses/camera_poses.csv",poses)
    save(root,"poses/camera_intrinsics.csv",intrinsics)
    save(root,"poses/camera_rotations.json",rotations)
    save(root,"poses/camera_validation.json",dict(nonfinite=0,nonpositive_focal=0,
         orthogonality_max=max(p["orthogonality"] for p in poses),det_error_max=max(p["det_error"] for p in poses),
         fx_std=float(np.std([p["fx"] for p in intrinsics])),
         center_max=max(p["center_offset"] for p in intrinsics),
         convention="R camera->world (columns); rows inverse world@R; X right, Y down, Z forward; "
                    "R=Ry(yaw) Rx(pitch) Rz(roll); yaw right, pitch up, roll right hand; pole roll undefined"))
    labels, biggest = missing_regions(mask)
    overall = metrics(count,mask)
    overall["max_missing_area"] = area(labels==biggest) if biggest else 0.
    overall["max_missing_pixels"] = int((labels==biggest).sum()) if biggest else 0
    save(root,"coverage/coverage_metrics.json",overall)
    np.save(root/"coverage/coverage_count.npy",count)
    png(root/"coverage/coverage_mask.png",mask.astype(np.uint8)*255)
    png(root/"coverage/missing_regions.png",np.where(mask,0,np.where(labels==biggest,255,100)).astype(np.uint8))
    lat,lon = sample_angles(CONF["height"])
    sector = np.floor((lon+np.pi)/(np.pi/2)+.5).astype(int)%4
    middle = abs(lat)<np.pi/4
    regions = [(name,middle,sector==j) for j,name in enumerate(("back","left","front","right"))]
    regions.extend((name,rows,np.ones(len(lon),bool)) for name,rows in
                   (("top",lat>=np.pi/4),("bottom",lat<=-np.pi/4)))
    save(root,"coverage/coverage_by_direction.csv",[
        dict(direction=name,pixel=float(mask[np.ix_(rows,cols)].mean()),
             sphere=float(np.average(mask[np.ix_(rows,cols)].mean(axis=1),weights=np.cos(lat[rows]))))
        for name,rows,cols in regions])
    contributions, small = [], {}
    for i, weight in zip(cameras,footprints(list(cameras.values()),CONF["height"])):
        hit = weight>0
        contributions.append(dict(index=i,name=paths[i].name,total=area(hit),unique=area(hit & mask & (count==1))))
        small[i] = cv2.resize(hit.astype(np.uint8),(720,360),interpolation=cv2.INTER_NEAREST)
        png(root/f"coverage/individual_coverage/{i:03}.png",small[i]*255)
    save(root,"coverage/image_contribution.csv",contributions)
    invariance = []
    for angles in ([0,0,0],[45,0,0],[0,71,0],[38,24,29]):
        transform = cv2.Rodrigues(np.radians(angles).astype(float))[0]
        cc,mm = coverage([(k,transform@r,shape) for k,r,shape in cameras.values()],CONF["diagnostic_height"])
        invariance.append(dict(rotvec_deg=str(angles),**metrics(cc,mm)))
    save(root,"coverage/rotation_invariance.csv",invariance)
    save(root,"matching/rotation_residuals.csv",main_residuals)
    excluded = sorted(set(ids)-cameras.keys())
    targets = sorted(set(excluded) | {i for i,p in enumerate(paths) if p.name == "9.jpg"})
    candidates = {i:sorted((p for p in pairs if i in (p["i"],p["j"])),
                           key=lambda p:(p["confidence"],p["inliers"]),reverse=True)[:5] for i in targets}
    adjacency = {i:set() for i in ids}
    for p in pairs:
        if p["edge"]:
            adjacency[p["i"]].add(p["j"])
            adjacency[p["j"]].add(p["i"])
    remaining, components = set(ids), []
    while remaining:
        seen, pending = set(), [min(remaining)]
        while pending:
            i = pending.pop()
            if i not in seen:
                seen.add(i)
                pending.extend(adjacency[i]-seen)
        components.append(sorted(seen))
        remaining -= seen
    cross = [p for p in pairs if p["edge"] and inventory[p["i"]]["group"] != inventory[p["j"]]["group"]]
    save(root,"matching/matching_summary.json",dict(stitcher_component=list(cameras),excluded=excluded,
         candidates=candidates,auxiliary_components=components,auxiliary_edge_count=sum(p["edge"] for p in pairs),
         cross_group_edges=len(cross), method="Independent reciprocal SIFT ratio test and RANSAC, not Stitcher internals"))
    visualize(root,images,inventory,poses,intrinsics,contributions,small,count,pairs,evidence,candidates,results)
    save(root,"summary.json",dict(dataset=dataset,coverage=overall,groups=results,excluded=excluded,
                                 camera_count=len(cameras),rotation_invariance=invariance))
    print(f"Artifacts saved to {root}",flush=True)


def reference(input_dir: Path, root: Path) -> None:
    """Reproduce Stage 1 process defaults in a fresh interpreter."""
    from .visualization import excluded_matches

    paths = load_image_paths([input_dir])
    start = perf_counter()
    images = load_images(paths)
    cams, scale, _ = estimate(images, list(range(len(paths))), seed=None)
    count, mask = coverage(list(cams.values()), CONF["height"])
    elapsed = perf_counter()-start
    excluded = [i for i in range(len(paths)) if i not in cams]
    targets = sorted(set(excluded) | {i for i,p in enumerate(paths) if p.name == "9.jpg"})
    inventory, descriptors, _ = inspect(paths,images,CONF["feature_side"],CONF["features"])
    pairs, evidence = match_pairs(descriptors,images,CONF["ratio"],CONF["ransac_px"],targets=targets)
    candidates = {i:sorted((p for p in pairs if i in (p["i"],p["j"])),
                           key=lambda p:(p["confidence"],p["inliers"]),reverse=True)[:5] for i in targets}
    save(root,"matching/stage1_default_reference.json",dict(threads=cv2.getNumThreads(),seed="process default",
         included=list(cams),excluded=[dict(index=i,name=paths[i].name) for i in excluded],
         target_candidates=candidates,workScale=scale,seconds=elapsed,**metrics(count,mask)))
    png(root/"coverage/stage1_default_mask.png",mask.astype(np.uint8)*255)
    excluded_matches(root,images,inventory,evidence,candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--stage1-defaults",action="store_true",help="Compare the original process defaults")
    args = parser.parse_args()
    try:
        (reference if args.stage1_defaults else run)(args.input,args.output)
    except (ValueError,RuntimeError,OSError,cv2.error) as error:
        parser.exit(1,f"{error}\n")


if __name__ == "__main__":
    main()
