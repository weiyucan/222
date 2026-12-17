"""Reciprocal correspondence matching and a shared holdout protocol."""
from itertools import combinations

import cv2
import numpy as np

from .geometry import bearings, evaluate, robust_rotation, rotation_angle


def hull(points: np.ndarray, shape: tuple) -> float:
    """Return convex hull fraction in original resolution."""
    return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))) /
                 np.prod(shape)) if len(points)>=3 else 0.


def ratio_matches(matcher, a, b, ratio):
    """Apply a Lowe two-neighbor filter."""
    if a is None or b is None or len(b)<2:
        return {}, 0
    matches = matcher.knnMatch(a,b,k=2)
    return {m.queryIdx:m.trainIdx for pair in matches if len(pair)==2
            for m,n in [pair] if m.distance < ratio*n.distance}, len(matches)


def scan(features, shapes, names, intrinsics, config):
    """Fit M2/M3 with disjoint training points; retain common holdout for M1."""
    matcher = cv2.BFMatcher()
    rows, edges, pairs = [], {}, {}
    for i,j in combinations(range(len(names)),2):
        x,a = features[i]
        y,b = features[j]
        forward,raw = ratio_matches(matcher,a,b,config["ratio"])
        backward,_ = ratio_matches(matcher,b,a,config["ratio"])
        unique, used_i, used_j = [],set(),set()
        reciprocal = [(u,v) for u,v in forward.items() if backward.get(v)==u]
        for u,v in reciprocal:
            p,q = tuple(np.round(x[u],1)),tuple(np.round(y[v],1))
            if p not in used_i and q not in used_j:
                used_i.add(p)
                used_j.add(q)
                unique.append((u,v))
        row = dict(i=i,j=j,source=names[i],target=names[j],raw=raw,ratio_pass=len(forward),
                   reciprocal=len(reciprocal),mutual_unique=len(unique),
                   cross=names[i].split("/")[0]!=names[j].split("/")[0],accepted=False)
        if len(unique)<config["minimum_matches"]:
            row["reason"]="insufficient reciprocal unique matches"
            rows.append(row)
            continue
        a_indices,b_indices = np.asarray(unique).T
        u,v = x[a_indices],y[b_indices]
        order = np.random.default_rng(config["seed"]+i*len(names)+j).permutation(len(u))
        nval = max(config["minimum_holdout"],len(u)//3)
        validation,train = order[:nval],order[nval:]
        ut,vt,uv,vv = u[train],v[train],u[validation],v[validation]
        ki,kj = intrinsics[i],intrinsics[j]
        at,bt = bearings(ki,ut),bearings(kj,vt)
        m2,keep = robust_rotation(at,bt,config["seed"],config["bearing_cutoff"])
        h3,inlier = cv2.findHomography(ut,vt,cv2.RANSAC,config["pixel_cutoff"])
        hkeep = inlier.ravel().astype(bool) if h3 is not None else np.zeros(len(ut),bool)
        row.update(train=len(train),holdout=nval,ransac_inliers=int(hkeep.sum()),
                   homography_inlier_rate=float(hkeep.mean()),rotation_inliers=int(keep.sum()),
                   rotation_inlier_rate=float(keep.mean()),rotation_hull_i=hull(ut[keep],shapes[i]),
                   rotation_hull_j=hull(vt[keep],shapes[j]),homography_hull_i=hull(ut[hkeep],shapes[i]),
                   homography_hull_j=hull(vt[hkeep],shapes[j]),
                   holdout_hull_i=hull(uv,shapes[i]),holdout_hull_j=hull(vv,shapes[j]),
                   rotation_deg=rotation_angle(m2),
                   confidence=float(keep.sum()/(8+.3*len(train))))
        e2=evaluate(kj@m2@np.linalg.inv(ki),kj,uv,vv,(bearings(ki,uv)@m2.T)[:,2]>0)
        e3=evaluate(h3,kj,uv,vv) if h3 is not None else {}
        row.update({f"M{k}_{key}":value for k,error in ((2,e2),(3,e3)) for key,value in error.items()})
        reason = []
        if keep.sum()<config["minimum_inliers"] or keep.mean()<.5:
            reason.append("weak training rotation")
        if min(row[key] for key in ("rotation_hull_i","rotation_hull_j","holdout_hull_i","holdout_hull_j"))<config["minimum_hull"]:
            reason.append("localized correspondences")
        if e2["median"] is None or e2["median"]>4 or e2["outliers"]>.25:
            reason.append("rotation fails holdout")
        row.update(accepted=not reason,reason="; ".join(reason))
        pairs[i,j] = dict(u=uv,v=vv,ut=ut,vt=vt,train_indices=np.c_[a_indices[train],b_indices[train]],
                          validation_indices=np.c_[a_indices[validation],b_indices[validation]],
                          m2=m2,rotation_keep=keep)
        if not reason:
            edges[i,j]=m2
        rows.append(row)
    return rows, edges, pairs
