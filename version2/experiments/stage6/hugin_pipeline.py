"""Invoke Hugin's native workflow or export validated model control points."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from version2.calibration.calibrate import scale_intrinsics
from version2.diagnostics.run_diagnostics import save
from version2.experiments.real_capture import discover
from version2.experiments.stage3.geometry import angle, graph
from version2.experiments.stage5.protocol import rays
from .benchmark import EVAL_SIZE, convert, heldout_region


TOOLS=("pto_gen","cpfind","cpclean","autooptimiser","pano_modify","hugin_executor")


def command(tool, args, root, folder, label):
    exe=(folder/f"{tool}.exe") if folder else shutil.which(tool)
    if not exe or not Path(exe).is_file():
        raise FileNotFoundError(f"Hugin executable unavailable: {tool}")
    argv=[str(Path(exe).resolve()),*[str(a) for a in args]]
    with (root/f"{label}.log").open("wb") as logfile:
        logfile.write((subprocess.list2cmdline(argv)+"\n").encode("utf-8"))
        logfile.flush()
        subprocess.run(argv,cwd=root,stdout=logfile,stderr=subprocess.STDOUT,check=True)


def control_line(i,j,p,q):
    """Hugin control points in original-image coordinates, normal point type."""
    return f"c n{i} N{j} x{p[0]:.5f} y{p[1]:.5f} X{q[0]:.5f} Y{q[1]:.5f} t0"


def connected_pto(path, expected):
    """Check that the actual control points connect the full requested set."""
    edges={}
    lines=path.read_text(encoding="utf-8-sig",errors="replace").splitlines()
    if sum(line.startswith("i ") for line in lines)!=expected:
        raise RuntimeError("PTO image count differs from the input manifest")
    for line in lines:
        if not line.startswith("c "):
            continue
        a=re.search(r"\bn(\d+)",line)
        b=re.search(r"\bN(\d+)",line)
        if a and b and not re.search(r"\bt[1-9]\d*",line):
            i,j=sorted((int(a[1]),int(b[1])))
            if i!=j and min(i,j)>=0 and max(i,j)<expected:
                edges[i,j]=np.eye(3)
    return graph(list(range(expected)),edges)["components"]


def validated_controls(source,bench,method,root):
    """Export training inliers from edges verified on fixed independent points."""
    file=bench/"matcher_comparison.csv"
    if not file.exists():
        raise FileNotFoundError(file)
    with file.open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["method"]==method]
    paths=discover(source/"input")
    index={p.relative_to(source/"input").as_posix():i for i,p in enumerate(paths)}
    calibration=json.loads(Path("outputs/stage5/camera_matrix.json").read_text())
    native=calibration["native_size"]
    k=scale_intrinsics(np.asarray(calibration["K"]),native,EVAL_SIZE)
    controls=[]
    edges={}
    admitted=[]
    from version2.experiments.stage5.protocol import assess
    for row in rows:
        if any(row.get(key)!="True" for key in (
            "own_local_ok","common_local_ok","own_reverse_pass","common_reverse_pass"
        )):
            continue
        cache_dir=bench/"cache"
        cache_name=row.get("cache_file")
        caches=[cache_dir/Path(cache_name).name] if cache_name else list(
            cache_dir.glob(f"{method}_{row['pair']}_*.npz"))
        if len(caches)!=1:
            raise RuntimeError(f"Ambiguous cached match provenance for pair {row['pair']}")
        with np.load(caches[0],allow_pickle=False) as z:
            u,v=z["u"],z["v"]
        hold=heldout_region(u)
        fitted=assess((u[~hold],v[~hold]),(u[hold],v[hold]),k,k,(EVAL_SIZE[::-1],)*2)
        r=np.asarray(fitted["relative_rotation"])
        idx=np.flatnonzero(~hold)
        keep=angle(rays(k,u[idx])@r.T,rays(k,v[idx]))<=.22
        i,j=index[row["source"]],index[row["target"]]
        if not keep.any():
            continue
        for p,q in zip(convert(u[idx][keep],EVAL_SIZE,native),convert(v[idx][keep],EVAL_SIZE,native)):
            controls.append(control_line(i,j,p,q))
        if i>j:
            i,j,r=j,i,r.T
        edges[i,j]=r
        admitted.append(dict(pair=row["pair"],source=row["source"],target=row["target"],points=int(keep.sum())))
    structure=graph(list(range(len(paths))),edges)
    # Require independent support for connecting all 39; a bridge alone cannot certify fusion.
    ready=len(structure["components"])==1 and not structure["bridges"] and all(
        t["deg"]<=3 for t in structure["triangles"])
    save(root,"hybrid_graph.json",dict(method=method,admitted=admitted,ready=ready,**structure))
    (root/"verified_controls.txt").write_text("\n".join(controls)+("\n" if controls else ""),encoding="utf-8")
    return controls,ready


def pipeline(source,root,folder,bench,method,width,approved):
    root=root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    paths=[p.resolve() for p in discover(source/"input")]
    if width>2048 and not approved:
        raise ValueError("Inspect and accept the 2048 preview before a higher-resolution run")
    if method:
        controls,ready=validated_controls(source,bench,method,root)
        if not ready:
            raise RuntimeError("Hybrid graph did not supply independent connections for every frame")
    seed=root/"00_seed.pto"
    command("pto_gen",["-o",seed,*paths],root,folder,"00_pto_gen")
    points=root/"01_points.pto"
    if method:
        seed_text=seed.read_text(encoding="utf-8-sig")
        points.write_text(seed_text+"\n"+"\n".join(controls)+"\n",encoding="utf-8")
    else:
        command("cpfind",["--multirow","-o",points,seed],root,folder,"01_cpfind")
    cleaned=root/"02_cleaned.pto"
    command("cpclean",["-o",cleaned,points],root,folder,"02_cpclean")
    groups=connected_pto(cleaned,len(paths))
    save(root,"hugin_components.json",dict(components=groups))
    if len(groups)!=1:
        raise RuntimeError(f"Hugin control points form {len(groups)} components; see hugin_components.json")
    render_project(root,folder,cleaned,width)


def render_project(root,folder,cleaned,width):
    """Optimize and stitch a connected, cleaned Hugin project."""
    optimized=root/"03_optimized.pto"
    command("autooptimiser",["-a","-m","-o",optimized,cleaned],root,folder,"03_optimize")
    stitch_project(root,folder,optimized,width)


def stitch_project(root,folder,optimized,width):
    """Render an existing pose solution at the requested 2:1 resolution."""
    final=root/f"erp_{width}.pto"
    command("pano_modify",["--projection=2","--fov=360x180",f"--canvas={width}x{width//2}",
                           f"--crop=0,{width},0,{width//2}","--output-type=NORMAL",
                           "--ldr-file=PNG",f"--output={final}",optimized],root,folder,"04_projection")
    command("hugin_executor",["--stitching",f"--prefix={root/f'preview_{width}'}",final],root,folder,"05_stitch")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("outputs/stage4/supplemented"))
    parser.add_argument("--output",type=Path,default=Path("outputs/stage6/hugin"))
    parser.add_argument("--benchmark",type=Path,default=Path("outputs/stage6"))
    parser.add_argument("--bin",type=Path)
    parser.add_argument("--matcher",choices=("superpoint","aliked","loftr"))
    parser.add_argument("--width",type=int,choices=(2048,4096,8192),default=2048)
    parser.add_argument("--preview-approved",action="store_true")
    args=parser.parse_args()
    try:
        pipeline(args.source,args.output,args.bin,args.benchmark,args.matcher,args.width,args.preview_approved)
    except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError) as e:
        save(args.output,"status.json",dict(status="blocked",detail=str(e)))
        parser.exit(1,f"{e}\n")
