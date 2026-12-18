"""Optional local display renderer. All enhanced files are derived artifacts."""
import json
import shutil
import subprocess
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
import cv2
from .layer_projection import project
from .parallax import analyze
from .seams import compensate, select
from .blending import render
from .visual_quality import guard, boundaries, metrics, protect


def available():
    try:
        import psutil
        return psutil.virtual_memory().available/2**20
    except ImportError:
        return 2048


def save(path, array):
    Image.fromarray(array).save(path, compress_level=2)


def optimize(dest, folder, ids, arr, opts, check, experiment=False):
    start = perf_counter()
    valid = arr[:, :, 3]>0
    original = arr[:, :, :3]
    h, w = valid.shape
    if w != 2*h or w>4096 or available()<350+w*h/9500:
        raise ValueError("canvas or memory budget")
    work = min(768 if available()>1500 else 512, w//16*16)
    layers, count = project(folder, ids, valid, work, check)
    timings = dict(read_projected=perf_counter()-start)
    fields, maps, pairs, probes, times = analyze(layers, check, 80 if work>=768 else 48)
    timings.update(times)
    t = perf_counter()
    gains = compensate(layers, opts.get("exposure_compensation", True))
    timings["exposure"] = perf_counter()-t
    strategy = opts.get("seam_strategy", "adaptive")
    mesh = opts.get("local_mesh", False)
    variants = (("B", "graphcut", False, False), ("C", "adaptive", False, False),
                ("D", "graphcut", True, False), ("E", "adaptive", True, True)) if experiment else (
                    ("E", strategy, mesh, opts.get("adaptive_blending", True)),)
    report = dict(work=work, pairs=len(pairs), accepted_fields=len(fields), timings=timings,
                  variants={}, max_displacement=max((p["maximum"] for p in probes if p["applied"]), default=0)*w/work)
    (dest/"probes.json").write_text(json.dumps(dict(pairs=pairs, probes=probes)), encoding="utf8")
    if experiment:
        for name, m in maps.items():
            save(dest/(name+".png"), m.clip(0, 255).astype('uint8'))
        save(dest/"overlap_map.png", count)
        save(dest/"overlap_preview.png", (count*min(40, 255//int(count.max()))).astype('uint8'))
        if fields:
            np.savez_compressed(dest/"inverse_fields.npz", **{str(i+1):f for i, f in fields.items()})
    chosen = "A"
    for name, method, deform, adaptive in variants:
        check()
        t = perf_counter()
        active = fields if deform else {}
        coarse = select(layers, gains, active, maps, method, check, original)
        timings["seam_"+name] = perf_counter()-t
        t = perf_counter()
        weights = dest/("weights_"+name) if experiment and name in ("C", "E") else None
        rgb, owner = render(layers, coarse, valid, maps, gains, active, adaptive, check, weights)
        timings["blend_"+name] = perf_counter()-t
        check()
        seam = boundaries(owner)
        before, after = (metrics(im, valid, seam, original) for im in (original, rgb))
        reason = guard(before, after)
        if not any(p["held"]>=5 for p in probes):
            reason = "insufficient reliable tracks"
        report["variants"][name] = dict(original=before, candidate=after, rejection=reason, fields=len(active))
        t = perf_counter()
        if experiment:
            rgba = np.dstack((rgb, arr[:, :, 3]))
            save(dest/(name+".png"), rgba)
            save(dest/("owner_"+name+".png"), owner)
        timings["encode_"+name] = perf_counter()-t
        if name=="E":
            t = perf_counter()
            safe, weight = protect(original, rgb, valid, seam, maps["parallax_map"])
            final = metrics(safe, valid, seam, original)
            failure = guard(before, final)
            if not any(p["held"]>=5 for p in probes):
                failure = "insufficient reliable tracks"
            held = [v for p in probes for v in p.get("before", [])]
            if held and np.percentile(held, 90)<.3*work/1024 and not fields:
                failure = "already aligned"
            if not final["changed"]:
                failure = "no supported changes"
            if not failure:
                chosen = "F"
                save(dest/("F.png" if experiment else "optimized.png"), np.dstack((safe,arr[:,:,3])))
                if not experiment:
                    save(dest/"owner_E.png", owner)
                save(dest/"candidate_weight.png", weight)
                save(dest/"source_index.png", np.where(valid & (weight<128),255,owner).astype('uint8'))
                save(dest/"seam_map.png",seam.astype('uint8')*255)
            elif experiment:
                save(dest/"F.png",arr)
            report["variants"]["F"] = dict(original=before,candidate=final,rejection=failure,fields=len(active))
            timings["protection"] = perf_counter()-t
        del rgb
    used_fields = []
    for i, f in active.items():
        affected = (weight>0) & (owner==i+1)
        if np.any((cv2.resize(affected.astype('float32'),(work,work//2),interpolation=cv2.INTER_AREA)>0)
                  & (np.linalg.norm(f,axis=2)>.05)):
            used_fields.append(i+1)
    report.update(selected=chosen, applied=chosen!="A", mesh_applied=bool(chosen=="F" and used_fields), used_fields=used_fields,
                  reason=report["variants"]["F"]["rejection"], elapsed=perf_counter()-start)
    (dest/"visual.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def enhance(root, pto, out, arr, config, run):
    start = perf_counter()
    budget = float(config.get("visual_optimization_time_budget_seconds", 150 if arr.shape[1]>2048 else 75))
    def check():
        config.get("checkpoint", lambda: None)()
        if perf_counter()-start >= budget:
            raise TimeoutError("visual time budget")
    try:
        check()
        if (out["backend"]!="hugin" or out["selected_mode"] not in ("spherical360", "horizontal360")
                or config.get("seam_strategy")=="original"):
            raise ValueError("unsupported projection or original seam requested")
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp)
            run(root, dict(config, tool_timeout=min(config.get("tool_timeout", 900), budget)),
                "nona", ["-m", "TIFF_m", "-o", folder/"layer_", pto])
            check()
            projection = perf_counter()-start
            report = optimize(folder, folder, out["participants"], arr, config, check)
            check()
            report["timings"]["nona"] = projection
            for name in ("projection.json", "probes.json", "visual.json"):
                shutil.copyfile(folder/name,root/name)
            if report["applied"]:
                with Image.open(folder/"optimized.png") as im:
                    enhanced = np.array(im)
                check()
                for name in ("owner_E.png","source_index.png","candidate_weight.png","seam_map.png","optimized.png"):
                    # Inherit project permissions, not the private temporary directory ACL.
                    pending = root/(name+".pending")
                    shutil.copyfile(folder/name,pending)
                    pending.replace(root/name)
                arr = enhanced
                out["files"].update(optimized="optimized.png", source_index="source_index.png",
                                    candidate_weight="candidate_weight.png", candidate_owner="owner_E.png")
            out["visual_optimization"] = {k:v for k, v in report.items() if k!="variants"}
    except InterruptedError:
        raise
    except (OSError, RuntimeError, ValueError, MemoryError, cv2.error, subprocess.TimeoutExpired, ImportError) as error:
        out["visual_optimization"] = dict(applied=False, mesh_applied=False, reason=str(error)[:200])
    out["timings"]["visual"] = out["visual_optimization"]["elapsed"] = perf_counter()-start
    return arr
