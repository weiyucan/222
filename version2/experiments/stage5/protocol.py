"""Shared real/synthetic two-stage validation in the Stage 4 pixel coordinates."""
import cv2
import numpy as np

from version2.experiments.stage3.geometry import angle, bearings, robust_rotation
from version2.experiments.stage3.matching import hull
from version2.experiments.stage3.run_stage3 import CONFIG


def rays(k, points, dist=None):
    if dist is None:
        return bearings(k,points)
    p=cv2.undistortPoints(np.asarray(points,np.float64).reshape(-1,1,2),k,dist).reshape(-1,2)
    return bearings(np.eye(3),p)


def scores(predicted, observed, points, k, dist=None):
    """Score forward-positive rays in the common observed pixel grid."""
    valid=np.isfinite(predicted).all(axis=1)&(predicted[:,2]>1e-8)
    p=cv2.projectPoints(predicted[valid],np.zeros(3),np.zeros(3),k,dist)[0].reshape(-1,2) if valid.any() else np.zeros((0,2))
    indices=np.flatnonzero(valid)
    finite=np.isfinite(p).all(axis=1)
    valid[indices[~finite]]=False
    p=p[finite]
    err=np.linalg.norm(p-points[valid],axis=1)
    ae=angle(predicted[valid],observed[valid])
    return dict(valid=int(valid.sum()),median=float(np.median(err)) if len(err) else None,
                p90=float(np.quantile(err,.9)) if len(err) else None,
                angular_median=float(np.median(ae)) if len(ae) else None,
                angular_p90=float(np.quantile(ae,.9)) if len(ae) else None,
                outliers=float((np.count_nonzero(err>CONFIG["pixel_cutoff"])+np.count_nonzero(~valid))/len(points)))


def passes(result):
    return (result["median"] is not None and result["median"]<=CONFIG["pixel_cutoff"]
            and result["outliers"]<=.25)


def assess(train, holdout, ki, kj, shapes, di=None, dj=None, global_rotation=None):
    """Fit only training correspondences and evaluate both directions on one fixed holdout."""
    ut,vt=train
    u,v=holdout
    if len(ut)+len(u)<CONFIG["minimum_matches"] or len(u)<CONFIG["minimum_holdout"] or len(ut)<3:
        return dict(local_ok=False,local_failures="match count",global_checked=False)
    a,b=rays(ki,ut,di),rays(kj,vt,dj)
    r,keep=robust_rotation(a,b,CONFIG["seed"],CONFIG["bearing_cutoff"])
    uv,vv=rays(ki,u,di),rays(kj,v,dj)
    f=scores(uv@r.T,vv,v,kj,dj)
    rev=scores(vv@r,uv,u,ki,di)
    distribution=[hull(points,shape) for points,shape in
                  ((ut[keep],shapes[0]),(vt[keep],shapes[1]),(u,shapes[0]),(v,shapes[1]))]
    fail=[]
    if keep.sum()<CONFIG["minimum_inliers"]:
        fail.append("training rotation inlier count")
    if keep.mean()<.5:
        fail.append("training rotation inlier rate")
    if min(distribution)<CONFIG["minimum_hull"]:
        fail.append("spatial distribution")
    if not passes(f):
        fail.append("forward holdout")
    row=dict(local_ok=not fail,local_failures="; ".join(fail),training=len(ut),
             holdout=len(u),train_rotation_inliers=int(keep.sum()),train_rotation_rate=float(keep.mean()),
             train_angle_median=float(np.median(angle(a@r.T,b))),min_hull=min(distribution),
             reverse_pass=passes(rev),relative_rotation=r.tolist(),**f)
    row.update({f"reverse_{k}":v for k,v in rev.items()})
    if global_rotation is not None:
        glob=scores(uv@global_rotation.T,vv,v,kj,dj)
        reverse=scores(vv@global_rotation,uv,u,ki,di)
        row.update(global_checked=True,global_ok=passes(glob),global_reverse_ok=passes(reverse),
                   **{f"global_{k}":v for k,v in glob.items()},
                   **{f"global_reverse_{k}":v for k,v in reverse.items()})
    else:
        row["global_checked"]=False
    return row


def controls() -> list:
    """Test the same gate against known physical changes and designed matching failures."""
    rng=np.random.default_rng(934)
    k=np.array([[875.,0,749.5],[0,877.,562.],[0,0,1.]])
    r=cv2.Rodrigues(np.radians([6,13,-3]).astype(float))[0]
    pts=rng.uniform([180,155],[1250,980],(140,2))
    a=bearings(k,pts)
    shape=(1125,1500)
    distortion=np.array([-.24,.085,.001,-.001,-.02])

    def px(x,d=None):
        return cv2.projectPoints(x,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)

    results=[]
    for name,opts in (
        ("T1_exact",{}),("T2_noise_0.5",{"noise":.5}),("T2_noise_1.5",{"noise":1.5}),
        ("T2_noise_3",{"noise":3.}),("T3_outliers_10pct",{"bad":14}),
        ("T3_outliers_40pct",{"bad":56}),("T4_focal_20pct",{"fx":1.2}),
        ("T5_distortion_uncorrected",{"dist":True}),("T5_distortion_corrected",{"dist":True,"correct":True}),
        ("T6_translation_near_far",{"shift":True}),("T7_low_overlap",{"patch":True}),
        ("T7_repeated_texture_alias",{"repeat":True}),("T7_coherent_wrong_rotation",{"coherent":True}),
    ):
        source=a.copy()
        if opts.get("patch"):
            source=bearings(k,rng.uniform([700,510],[710,526],(140,2)))
        target=source@r.T
        if opts.get("shift"):
            depth=np.resize([.7,2.,8.],len(a))
            target=target*depth[:,None]+[.10,.035,0]
        if opts.get("coherent"):
            target=source@cv2.Rodrigues(np.radians([0,25,0]).astype(float))[0].T
        d=distortion if opts.get("dist") else None
        u,v=px(source,d),px(target,d)
        if opts.get("noise"):
            u+=rng.normal(0,opts["noise"],u.shape)
            v+=rng.normal(0,opts["noise"],v.shape)
        if opts.get("bad"):
            idx=rng.choice(len(v),opts["bad"],replace=False)
            v[idx]=v[idx[::-1]]
        if opts.get("repeat"):
            v[::2,0]+=35
        kk=k.copy()
        kk[0,0]*=opts.get("fx",1.)
        kk[1,1]*=opts.get("fx",1.)
        calibrated=d if opts.get("correct") else None
        good=(v[:,0]>=0)&(v[:,0]<shape[1])&(v[:,1]>=0)&(v[:,1]<shape[0])
        u,v=u[good],v[good]
        perm=np.random.default_rng(13).permutation(len(u))
        train,test=perm[:len(u)*2//3],perm[len(u)*2//3:]
        result=assess((u[train],v[train]),(u[test],v[test]),kk,kk,(shape,shape),
                      calibrated,calibrated,r)
        if opts.get("shift"):
            projected=rays(kk,u[test])@np.asarray(result["relative_rotation"]).T
            dtest=depth[good][test]
            for name_depth,value in (("near",.7),("mid",2.),("far",8.)):
                in_band=dtest==value
                if in_band.any():
                    a_band=projected[in_band]
                    b_band=rays(kk,v[test][in_band])
                    e=scores(a_band,b_band,v[test][in_band],kk)
                    result[f"{name_depth}_holdout_n"]=int(in_band.sum())
                    result[f"{name_depth}_median_px"]=e["median"]
        results.append(dict(test=name,**result))
    return results
