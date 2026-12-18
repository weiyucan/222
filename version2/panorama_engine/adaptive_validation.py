"""Bounded, read-only follow-up checks on a fixed Hugin ERP camera snapshot."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np

from . import geometry as geo
from .evidence import graph


def key(pair):
    return tuple(sorted(pair))


def graphs(nodes, rows):
    logged = [r for r in rows if r.get("directions")]
    return {name: graph(nodes, [r["pair"] for r in logged if name == "logged" or r["passed"]])
            for name in ("logged", "passing")}


def supported(result):
    return (result.get("backend") == "hugin" and result.get("selected_mode") == "spherical360"
            and result.get("status") in ("partial", "completed"))


def camera_signature(pto, items, shape):
    """PTO order is authoritative. Canvas scale and relative path spelling may change."""
    lines = pto.read_text(encoding="utf-8-sig").splitlines()
    projection = next(s for s in lines if s.startswith("p "))
    w, h = shape
    if not (w == 2*h and re.match(rf"^p f2 w{w} h{h} v360(?:\.0+)?\s", projection)):
        raise ValueError("expected full ERP")
    cameras = [s for s in lines if s.startswith("i ")]
    if len(cameras) != len(items) or len({r["image_id"] for r in items}) != len(items):
        raise ValueError("inconsistent camera count")
    model = []
    for line, item in zip(cameras, items):
        params, name = line.rsplit(' n"', 1)
        path = (pto.parent / name.rstrip('"')).resolve()
        width, height = item["dimensions"]
        if (path != Path(item["render_path"]).resolve() or not path.is_file()
                or not params.startswith(f"i w{width} h{height} ")):
            raise ValueError("PTO identity or dimensions changed")
        model.append((item["image_id"], params, item["feature_size"]))
    model.extend(s for s in lines if s.startswith("c "))
    return sha256(json.dumps(model).encode()).hexdigest()


def estimate_view_overlap(run, pto, dims, shape):
    """96 x 48 equal-solid-angle cell centres, mapped through actual PTO lenses."""
    y, x = np.mgrid[:48, :96]
    w, h = shape
    grid = np.column_stack(((x.ravel()+.5)*w/96-.5,
                            h*np.arccos(1-2*(y.ravel()+.5)/48)/np.pi-.5))
    rays = geo.project(run, pto, np.repeat(np.arange(len(dims)), len(grid)),
                       np.tile(grid, (len(dims), 1)), True).reshape(len(dims), -1, 2)
    return ((rays >= 0) & (rays < np.asarray(dims)[:, None, :])).all(axis=2)


def candidate_pool(items, masks, controls, scheduled):
    """Vectorized visibility intersections; no exhaustive descriptor matching."""
    visible = masks.astype(np.float32)
    counts = visible @ visible.T
    pairs = set(zip(*np.nonzero(np.triu(counts, 1)))) | set(controls)
    excluded = {key(p) for p in scheduled}
    pool = {}
    for i, j in sorted(pairs):
        a, b = items[i], items[j]
        ids = key((a["image_id"], b["image_id"]))
        if ids in excluded:
            continue
        overlap = float(counts[i, j]/max(1, min(counts[i, i], counts[j, j])))
        pts = controls.get((i, j), ())
        hull = 0.
        if len(pts):
            hull = min(cv2.contourArea(cv2.convexHull(
                (pts[:, n]/item["dimensions"]).astype(np.float32))) for n, item in enumerate((a, b)))
        count = min(1., math.log1p(len(pts))/math.log(33))
        spread = min(1., hull/.2)
        similarity = float(np.clip(a["hist"] @ b["hist"], 0, 1))
        score = .55*overlap + .2*spread + .15*count + .1*similarity
        pool[ids] = dict(pair=list(ids), overlap=overlap, controls=len(pts), cp_hull=hull,
                         count_norm=count, spread_norm=spread, similarity=similarity, score=score)
    return pool


def labels(g):
    return {k: i for i, group in enumerate(g["components"]) for k in group}


def rank_validation_candidates(pool, state, rows):
    """Try direct missing links first. A bypass must cross a bridge cut."""
    logged, passing = state["logged"], state["passing"]
    log_label, pass_label = labels(logged), labels(passing)
    isolated = set(logged["isolated"])
    bridges = {key(p) for p in passing["bridges"]}
    blocks = labels(graph(pass_label, [r["pair"] for r in rows
                                      if r["passed"] and key(r["pair"]) not in bridges]))
    ranked = []
    for (a, b), spec in pool.items():
        if a in isolated or b in isolated:
            tier = "A_isolated"
        elif log_label[a] != log_label[b]:
            tier = "B_logged_cut"
        elif pass_label[a] != pass_label[b]:
            tier = "C_passing_cut"
        elif blocks[a] != blocks[b]:
            tier = "D_bridge_bypass"
        else:
            continue
        ranked.append(dict(spec, priority=tier))
    ranked.sort(key=lambda r: (r["priority"], -r["score"], r["pair"]))
    return ranked


def verify_additional_pairs(items, pto, shape, base, scheduled, run, match, check, budget,
                            detail, rank=rank_validation_candidates):
    """Rebuild components after each batch. Mutate only the diagnostic journal."""
    nodes = [item["image_id"] for item in items]
    index = {node: i for i, node in enumerate(nodes)}
    dims = [item["dimensions"] for item in items]
    widths = [d[0] for d in dims]
    check()
    controls = geo.controls(pto)
    detail["registered"] = graph(nodes, [])
    detail["control"] = graph(nodes, [(nodes[i], nodes[j]) for i, j in controls])
    trees = geo.exclusion(pto)
    used = {key(pair) for pair in scheduled} | {key(r["pair"]) for r in base}
    detail["scheduled"] = sorted(used)
    rows = list(base)
    state = detail["before"] = graphs(nodes, rows)
    detail["after"] = state
    if budget == 0:
        return "zero_budget"
    if (rank is rank_validation_candidates and state["passing"]["component_count"] == 1
            and not state["passing"]["bridges"]):
        return "already_redundant"
    masks = estimate_view_overlap(run, pto, dims, shape)
    check()
    pool = candidate_pool(items, masks, controls, used)
    detail["pool"] = [pool[k] for k in sorted(pool)]
    attempts = detail["attempts"]
    while len(attempts) < budget:
        check()
        order = rank(pool, state, rows)
        if not order:
            return "no_candidates" if not pool else "no_remaining_cut"
        detail["rounds"].append([(r["pair"], r["priority"]) for r in order])
        batch = {}
        pending = {}
        for position, spec in enumerate(order[:min(3, budget-len(attempts))], 1):
            check()
            ids = tuple(spec["pair"])
            del pool[ids]
            i, j = (index[k] for k in ids)
            row = dict(spec, rank=position, batch=len(detail["rounds"]), pto_indices=[i, j],
                       directions=[], passed=False, reason="interrupted")
            attempts.append(row)
            matched = match(items[i], items[j], row)
            check()
            if matched is None:
                continue
            held = geo.filter_hold((i, j), matched[1], trees)
            row.update(remaining=len(held[0]), reason="cp_excluded_all")
            if row["remaining"]:
                row["reason"] = "projection_incomplete"
                batch[i, j] = held
                pending[i, j] = row
        errors = geo.evaluate(run, pto, batch, widths)
        check()
        for pair, e in errors.items():
            row = pending[pair]
            stats = [geo.stats(x) for x in e.T]
            passed = geo.passes(stats)
            row.update(directions=stats, passed=passed,
                       reason="pass" if passed else "too_few" if len(e) < 9 else "excess_error")
            rows.append(row)
        state = detail["after"] = graphs(nodes, rows)
    return "pair_budget"


def compact(g):
    return {k: g[k] for k in ("nodes", "edges", "component_count", "largest", "largest_ratio",
                              "isolated", "bridges", "articulation_points", "cycle_rank")}


def summarize(detail):
    attempted = detail["attempts"]
    summary = dict(enabled=True, status=detail["status"], termination_reason=detail["termination_reason"],
                   validation_scope="fixed_hugin_erp", candidate_count=len(detail.get("pool", [])),
                   attempted_pairs=len(attempted), logged_pairs=sum(bool(r["directions"]) for r in attempted),
                   passed_pairs=sum(r["passed"] for r in attempted),
                   elapsed_seconds=detail["elapsed_seconds"], cpu_seconds=detail["cpu_seconds"])
    for phase in ("before", "after"):
        if phase in detail:
            summary[phase] = {k: compact(g) for k, g in detail[phase].items()}
    return summary


def run_validation(items, pto, shape, base, scheduled, tool, match, config,
                   rank=rank_validation_candidates):
    start, cpu = time.perf_counter(), time.process_time()
    detail = dict(attempts=[], rounds=[], status="completed")
    deadline = start + float(config.get("validation_time_budget_seconds", 30))
    budget = int(config.get("validation_pair_budget", 12))

    def check():
        config.get("checkpoint", lambda: None)()
        if time.perf_counter() >= deadline:
            raise subprocess.TimeoutExpired("adaptive_validation", deadline-start)

    def run(name, args, **kwargs):
        check()
        result = tool(name, args, timeout=max(.001, deadline-time.perf_counter()), **kwargs)
        check()
        return result

    try:
        if not math.isfinite(deadline) or budget < 0:
            raise ValueError("invalid validation budget")
        detail["termination_reason"] = verify_additional_pairs(
            items, pto, shape, base, scheduled, run, match, check, budget, detail, rank)
    except subprocess.TimeoutExpired:
        detail.update(status="timeout", termination_reason="time_budget")
    except (InterruptedError, TimeoutError):
        raise
    except Exception as exc:
        detail.update(status="degraded", termination_reason=type(exc).__name__, error=str(exc)[:400])
    detail.update(elapsed_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    return detail


def attach(root, result, items, scheduled, base, config, preview, tool, match):
    """Bind evidence to final cameras, original IDs, controls, settings and base log."""
    if not supported(result):
        return base
    if not config.get("adaptive_validation", True):
        result["adaptive_validation"] = dict(enabled=False, status="disabled",
                                             termination_reason="disabled")
        return base
    try:
        pto = root/result["files"]["pto"]
        shape = result["dimensions"]
        signature = camera_signature(pto, items, shape)
        settings = {k: config.get(k, default) for k, default in (
            ("validation_pair_budget", 12), ("validation_time_budget_seconds", 30),
            ("neighbors", 7), ("feature_side", 900), ("lightglue_limit", 2), ("strategy", "adaptive"))}
        binding = dict(camera=signature, settings=settings, opencv=cv2.__version__,
                       protocol="erp-sift-v1", base=sha256((root/"heldout.json").read_bytes()).hexdigest())
        if preview:
            previous = json.loads((preview/"result.json").read_text(encoding="utf-8"))
            raw = (preview/"adaptive_validation.json").read_bytes()
            detail = json.loads(raw)
            if (sha256(raw).hexdigest() != previous.get("adaptive_sha256")
                    or detail["pto_sha256"] != previous["pto_sha256"] or detail["binding"] != binding):
                raise ValueError("preview evidence mismatch")
            detail.update(reused_from=detail["pto_sha256"], source_elapsed_seconds=detail["elapsed_seconds"],
                          elapsed_seconds=0., cpu_seconds=0.)
        else:
            detail = run_validation(items, pto, shape, base, scheduled, tool, match, config)
            detail["binding"] = binding
        detail["pto_sha256"] = result["pto_sha256"]
        path = root/"adaptive_validation.json"
        path.write_text(json.dumps(detail, indent=2, allow_nan=False), encoding="utf-8")
        summary = summarize(detail)
        summary["reused"] = bool(preview)
        result["adaptive_sha256"] = sha256(path.read_bytes()).hexdigest()
        result["files"]["adaptive_validation"] = path.name
        result["adaptive_validation"] = summary
        combined = base + [r for r in detail["attempts"] if r["directions"]]
        result["verified_edges"] = graphs(result["participants"], combined)["passing"]["edges"]
        return combined
    except (InterruptedError, TimeoutError):
        raise
    except Exception as exc:
        result["adaptive_validation"] = dict(enabled=True, status="degraded",
                                             termination_reason=str(exc)[:240] or type(exc).__name__)
        return base
