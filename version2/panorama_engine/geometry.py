"""Batched bidirectional holdout scoring. Coordinates are upright native pixels."""
import re
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree

CONTROL=re.compile(r"^c n(\d+) N(\d+) x(\S+) y(\S+) X(\S+) Y(\S+) t0\b",re.M)


def controls(pto):
    pairs=defaultdict(list)
    for a,b,x,y,X,Y in CONTROL.findall(pto.read_text(encoding="utf-8-sig")):
        i,j=int(a),int(b)
        if i!=j:
            u,v=(float(x),float(y)),(float(X),float(Y))
            pairs[min(i,j),max(i,j)].append((u,v) if i<j else (v,u))
    return {pair:np.asarray(value) for pair,value in pairs.items()}


def exclusion(pto):
    train=defaultdict(list)
    for (i,j),xy in controls(pto).items():
        train[i].extend(xy[:,0])
        train[j].extend(xy[:,1])
    return {k:cKDTree(v) for k,v in train.items()}


def project(run,pto,indices,points,inverse=False):
    args=["-r"] if inverse else []
    text="".join(f"{i} {x:.8f} {y:.8f}\n" for i,(x,y) in zip(indices,points))
    result=run("pano_trafo",[*args,pto],stdin=text)
    arr=np.loadtxt(result.splitlines(),ndmin=2)
    if arr.shape!=points.shape:
        raise ValueError("Unexpected pano_trafo point count")
    return arr


def evaluate(run,pto,pairs,widths):
    """Map each endpoint through the panorama into the opposite camera."""
    if not pairs: return {}
    ids=np.concatenate([np.tile([i,j],(len(uv[0]),1)) for (i,j),uv in pairs.items()])
    xy=np.concatenate([np.stack(uv,axis=1) for uv in pairs.values()])
    erp=project(run,pto,ids.ravel(),xy.reshape(-1,2))
    target=ids[:,::-1].ravel()
    pred=project(run,pto,target,erp,True)
    valid=np.isfinite(erp).all(1)&np.isfinite(pred).all(1)&(erp!=-1).any(1)&(pred!=-1).any(1)
    errors=np.linalg.norm(pred-xy[:,::-1].reshape(-1,2),axis=1)*1500/np.asarray(widths)[target]
    errors[~valid]=np.inf
    split=np.cumsum([len(u) for u,v in pairs.values()])[:-1]
    return dict(zip(pairs,np.split(errors.reshape(-1,2),split)))


def stats(e):
    med=np.median(e)
    return dict(sample_count=len(e),median=float(med) if np.isfinite(med) else None,
                outlier_fraction=float(np.mean(e>4)),invalid=int((~np.isfinite(e)).sum()))


def filter_hold(pair, hold, trees):
    """Exclude training neighbourhoods in both native image coordinate systems."""
    keep = np.ones(len(hold[0]), bool)
    for idx, xy in zip(pair, hold):
        if idx in trees:
            keep &= trees[idx].query(xy)[0] > 12
    return [u[keep] for u in hold]


def passes(directions):
    return len(directions) == 2 and all(
        x["sample_count"] >= 9 and x["outlier_fraction"] <= .25 for x in directions)


def score(run,pto,matching,mapping,items,remove_controls=True):
    trees=exclusion(pto) if remove_controls else {}
    pairs={}
    reverse={j:i for i,j in mapping.items()}
    widths=[items[reverse[i]]["dimensions"][0] for i in range(len(mapping))]
    for (i,j),(_,hold) in matching.items():
        if i not in mapping or j not in mapping: continue
        a,b=mapping[i],mapping[j]
        filtered=filter_hold((a,b),hold,trees)
        if len(filtered[0]): pairs[a,b]=filtered
    rows=[]
    for (i,j),e in evaluate(run,pto,pairs,widths).items():
        directions=[stats(x) for x in e.T]
        rows.append(dict(pair=[items[reverse[k]]["image_id"] for k in (i,j)],directions=directions,
                         passed=passes(directions)))
    return rows

