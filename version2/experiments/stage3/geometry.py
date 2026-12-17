"""Independent bearing alignment and rotation graph checks."""
from itertools import combinations

import cv2
import numpy as np

from version2.diagnostics.dataset import project


def bearings(k: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Convert pixels to unit camera rays."""
    rays = np.c_[points, np.ones(len(points))] @ np.linalg.inv(k).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute the angle between unit rays, in degrees."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))


def rotation_angle(r: np.ndarray) -> float:
    """SO(3) geodesic distance from identity in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def fit_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Find the proper rotation mapping source rays to target rays."""
    u, _, vt = np.linalg.svd(b.T @ a)
    sign = np.linalg.det(u @ vt)
    return u @ np.diag([1., 1., sign]) @ vt


def robust_rotation(a: np.ndarray, b: np.ndarray, seed: int, cutoff: float,
                    trials: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC on training bearings, followed by inlier-only SO(3) refinement."""
    if len(a) < 3:
        raise ValueError("At least three training correspondences are required")
    rng = np.random.default_rng(seed)
    best = np.zeros(len(a), bool)
    result = np.eye(3)
    for _ in range(trials):
        sample = rng.choice(len(a), 3, replace=False)
        estimate = fit_rotation(a[sample], b[sample])
        inliers = angle(a @ estimate.T, b) <= cutoff
        if inliers.sum() > best.sum():
            result, best = estimate, inliers
    if best.sum() >= 3:
        result = fit_rotation(a[best], b[best])
    return result, angle(a @ result.T, b) <= cutoff


def evaluate(h: np.ndarray, kj: np.ndarray, u: np.ndarray, v: np.ndarray,
             front: np.ndarray | None = None) -> dict:
    """Score a mapping on shared holdout pixels, counting invalid rays as outliers."""
    p = project(h, u)
    ok = np.isfinite(p).all(axis=1)
    if front is not None:
        ok &= front
    e = np.linalg.norm(p[ok] - v[ok], axis=1)
    a = angle(bearings(kj, p[ok]), bearings(kj, v[ok]))
    return dict(valid=int(ok.sum()), median=float(np.median(e)) if len(e) else None,
                p90=float(np.quantile(e, .9)) if len(e) else None,
                angular_median=float(np.median(a)) if len(a) else None,
                angular_p90=float(np.quantile(a, .9)) if len(a) else None,
                outliers=float((np.count_nonzero(e > 4) + np.count_nonzero(~ok)) / len(u)))


def graph(nodes: list[int], edges: dict) -> dict:
    """Compute components, cut vertices, graph bridges and SO(3) cycles."""
    neighbors = {i: set() for i in nodes}
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)

    def components(skip_node=None, skip_edge=None):
        remaining = set(nodes) - {skip_node}
        groups = []
        while remaining:
            pending, seen = [min(remaining)], set()
            while pending:
                i = pending.pop()
                if i in seen:
                    continue
                seen.add(i)
                pending.extend(j for j in neighbors[i] if j != skip_node and
                               frozenset((i, j)) != skip_edge and j not in seen)
            groups.append(sorted(seen))
            remaining -= seen
        return groups

    groups = components()
    bridges = [(i,j) for i,j in edges if len(components(skip_edge=frozenset((i,j))))>len(groups)]
    cuts = [i for i in nodes if len(components(skip_node=i))>len(groups)]
    triangles = []
    for i in nodes:
        for j, k in combinations(sorted(x for x in neighbors[i] if x > i), 2):
            if (j,k) in edges:
                triangles.append(dict(i=i,j=j,k=k,deg=rotation_angle(
                    edges[i,k].T @ edges[j,k] @ edges[i,j])))
    paths = []
    for i,j in edges:
        seen = {i}
        queue = [(i,np.eye(3),[i])]
        for u,r,path in queue:
            if u==j:
                paths.append(dict(i=i,j=j,path=path,deg=rotation_angle(edges[i,j].T @ r)))
                break
            for v in sorted(neighbors[u]-seen):
                if {u,v}=={i,j}:
                    continue
                seen.add(v)
                relative = edges[u,v] if u<v else edges[v,u].T
                queue.append((v,relative @ r,path+[v]))
    return dict(components=groups,degrees={i:len(v) for i,v in neighbors.items()},
                bridges=bridges,cut_vertices=cuts,triangles=triangles,alternate_paths=paths)


def fusion_ready(nodes: list[int], edges: dict, layers: dict) -> bool:
    """Require a connected image graph and independently supported layer crossings."""
    g = graph(nodes, edges)
    if len(g["components"]) != 1:
        return False
    alternate = {(p["i"],p["j"]) for p in g["alternate_paths"] if p["deg"] <= 3.0}
    horizontal = {i for i in nodes if layers[i]=="horizontal"}
    for layer in ("floor", "ceiling"):
        other = {i for i in nodes if layers[i]==layer}
        links = [(i,j) for i,j in alternate if
                 (i in horizontal and j in other) or (j in horizontal and i in other)]
        if not any(len({*a,*b})==4 for a,b in combinations(links,2)):
            return False
    return True


def optimize_rotations(initial: list, observations: list,
                       max_steps: int = 100) -> list[np.ndarray]:
    """Fix camera zero and robustly minimize angular bearing disagreement."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    initial = np.asarray(initial)

    def poses(x):
        return np.concatenate((initial[:1], Rotation.from_rotvec(x.reshape(-1,3)).as_matrix() @ initial[1:]))

    def residual(x):
        rotations = poses(x)
        errors = []
        for i,j,a,b in observations:
            wi,wj = a @ rotations[i].T, b @ rotations[j].T
            delta = wi-wj
            chord = np.linalg.norm(delta,axis=1,keepdims=True)
            radians = 2*np.arcsin(np.clip(chord/2,0,1))
            errors.append((delta * np.divide(radians,chord,out=np.ones_like(chord),where=chord>0)).ravel())
        return np.concatenate(errors)

    solved = least_squares(residual, np.zeros(3*(len(initial)-1)), loss="soft_l1",
                           f_scale=np.radians(.35), max_nfev=max_steps)
    if not solved.success:
        raise RuntimeError(solved.message)
    return list(poses(solved.x))
