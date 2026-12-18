"""Read-only evidence summaries. No camera fitting or project certification."""
from collections import defaultdict

import cv2
import numpy as np


def graph(nodes, edges):
    """Undirected simple graph, including registered images absent from all edges."""
    adj = {i: set() for i in nodes}
    for a, b in edges:
        if a != b and a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    seen, low, groups, bridges = {}, {}, [], []

    cuts = set()

    def visit(i, parent, group):
        children = 0
        seen[i] = low[i] = len(seen)
        group.append(i)
        for j in sorted(adj[i]):
            if j == parent:
                continue
            if j not in seen:
                children += 1
                visit(j, i, group)
                if parent is not None and low[j] >= seen[i]:
                    cuts.add(i)
                low[i] = min(low[i], low[j])
                if low[j] > seen[i]:
                    bridges.append(sorted((i, j)))
            else:
                low[i] = min(low[i], seen[j])

        if parent is None and children > 1:
            cuts.add(i)

    for i in sorted(adj):
        if i not in seen:
            group = []
            visit(i, None, group)
            groups.append(sorted(group))
    groups.sort(key=lambda g: (-len(g), g))
    edges = sum(map(len, adj.values())) // 2
    largest = len(groups[0]) if groups else 0
    return dict(nodes=len(adj), edges=edges, component_count=len(groups), largest=largest,
                largest_ratio=largest/max(len(adj), 1), articulation_points=sorted(cuts),
                cycle_rank=edges-len(adj)+len(groups),
                sizes=list(map(len, groups)), components=groups,
                isolated=sorted(i for i in adj if not adj[i]), bridges=sorted(bridges))


def gaps(valid, mode):
    """ERP pixel edges in degrees. Never infer validity from colour or presentation."""
    if mode != "spherical360":
        return None
    hole = np.logical_not(valid).astype(np.uint8)
    h, w = hole.shape
    if w != 2*h:
        return None
    weights = np.sin((np.arange(h)+.5)*np.pi/h)
    denom = weights.sum()*w
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    parent = list(range(count))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y in np.flatnonzero(labels[:, 0]):
        for j in labels[max(0, y-1):y+2, -1]:
            if j:
                parent[root(j)] = root(labels[y, 0])
    groups = defaultdict(list)
    for i in range(1, count):
        groups[root(i)].append(i)
    regions, noise = [], 0
    for ids in groups.values():
        pixels = int(stats[ids, 4].sum())
        if pixels < max(5, round(h*w*1e-5)):
            noise += pixels
            continue
        rows = np.zeros(h, np.int64)
        cols = np.zeros(w, bool)
        for i in ids:
            x, y, dx, dy = stats[i, :4]
            rows[y:y+dy] += (labels[y:y+dy, x:x+dx] == i).sum(1)
            cols[x:x+dx] = True
        xx = np.flatnonzero(cols)
        cut = np.diff(np.r_[xx, xx[0]+w]).argmax()
        start, end = (0, w) if cols.all() else (int(xx[(cut+1) % len(xx)]), int(xx[cut])+1)
        top, bottom = map(int, np.flatnonzero(rows)[[0, -1]])
        regions.append(dict(pixels=pixels, sphere=float(rows @ weights / denom),
                            yaw=[360*start/w-180, 360*end/w-180], wraps=start > end,
                            pitch=[90-180*(bottom+1)/h, 90-180*top/h],
                            zenith=top == 0, nadir=bottom == h-1))
    return dict(source="valid_mask_before_ai", sphere_missing=float(hole.sum(1) @ weights / denom),
                noise_pixels=noise, zenith=any(r["zenith"] for r in regions),
                nadir=any(r["nadir"] for r in regions),
                regions=sorted(regions, key=lambda r: -r["sphere"]))


def validation(result, rows=None):
    """The legacy rejected default has no sign-off semantics."""
    nodes = result.get("participants", [])
    scope = "pre_render_pto" if result.get("backend") == "opencv" else "hugin_camera_edges"
    if result.get("status") == "failed" or not nodes:
        return dict(state="not_applicable", scope="none", reasons=["no_registered_output"])
    reasons = []
    if scope == "pre_render_pto":
        reasons.append("different_render_model")
    info = {}
    if rows is None:
        reasons.append("missing_holdout_log")
    else:
        for key, subset in (("logged", rows), ("passing", [r for r in rows if r["passed"]])):
            g = graph(nodes, [r["pair"] for r in subset])
            info[key] = dict(edges=g["edges"], sizes=g["sizes"], isolates=len(g["isolated"]),
                             bridges=len(g["bridges"]))
        if not info["passing"]["edges"]:
            reasons.append("no_passing_edges")
        elif len(info["passing"]["sizes"]) > 1:
            reasons.append("fragmented_evidence")
        elif info["passing"]["bridges"]:
            reasons.append("single_bridge_dependency")
    return dict(state="unverified", scope=scope, reasons=reasons+["no_project_signoff"], **info)
