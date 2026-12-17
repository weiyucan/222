"""Measured, isolated stage 7B experiments. No scene-specific settings in engine."""
import argparse,hashlib,json,os,sys,threading,time,traceback
from pathlib import Path
import psutil

def measure(folder,fn):
    start=time.perf_counter()
    stop=threading.Event()
    peak=[0]
    def monitor():
        root=psutil.Process()
        while not stop.wait(.25):
            total=0
            for proc in [root,*root.children(recursive=True)]:
                try: total+=proc.memory_info().rss
                except psutil.Error: pass
            peak[0]=max(peak[0],total)
    thread=threading.Thread(target=monitor,daemon=True)
    thread.start()
    try:
        fn()
    except Exception:
        (folder/"failure.log").write_text(traceback.format_exc(),encoding="utf8")
        traceback.print_exc()
    finally:
        stop.set()
        thread.join()
        stats=dict(wall_s=time.perf_counter()-start,peak_tree_rss_mib=peak[0]/2**20)
        (folder/"cost.json").write_text(json.dumps(stats,indent=2))
        print(folder,stats,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("arm",choices=["B","C","D","E","auto","horizontal360","spherical360","normal"])
    p.add_argument("--width",type=int,default=4096)
    p.add_argument("--fast",action="store_true",help="Bound keypoint search and omit joint photometric fit")
    a=p.parse_args()
    folder=a.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    source=a.source.resolve()
    def run():
        from version2.panorama_engine import generate_panorama
        from version2.experiments.stage7.pipeline import TYPES,run_tool,json_file
        photos=sorted(q for q in source.rglob("*") if q.suffix.lower() in TYPES)
        manifest={}
        for path in photos:
            with path.open("rb") as f: manifest[str(path)]=hashlib.file_digest(f,"sha256").hexdigest()
        json_file(folder/"inputs.json",manifest)
        if a.arm=="D":
            from version2.experiments.stage6.hugin_pipeline import connected_pto
            cfg={"hugin_bin":os.getenv("HUGIN_BIN") or Path(os.environ["ProgramFiles"])/"Hugin/bin"}
            for tool,args in [
                ("pto_gen",["-o","seed.pto",*photos]),
                ("cpfind",["-o","points.pto","seed.pto"]),
                ("cpclean",["-o","clean.pto","points.pto"])]:
                run_tool(folder,cfg,tool,args)
            groups=connected_pto(folder/"clean.pto",len(photos))
            json_file(folder/"components.json",groups)
            if len(groups)>1:
                json_file(folder/"result.json",dict(status="failed",issues=["Disconnected default Hugin graph"],groups=list(map(len,groups))))
                return
            run_tool(folder,cfg,"autooptimiser",["-a","-m","-o","optimized.pto","clean.pto"])
            run_tool(folder,cfg,"pano_modify",["--projection=2","--fov=360x180",f"--canvas={a.width}x{a.width//2}","--output-type=NORMAL","--ldr-file=PNG","--output=panorama.pto","optimized.pto"])
            run_tool(folder,cfg,"hugin_executor",["--stitching","--prefix=panorama","panorama.pto"])
            json_file(folder/"result.json",dict(status="completed",selected_mode="spherical360",participants=list(manifest.values())))
        else:
            mode={"B":"auto","C":"spherical360","E":"spherical360"}.get(a.arm,a.arm)
            opts={"strategy":"classic" if a.arm in ("B","C") else "adaptive","progress":lambda phase: print(a.arm,phase,flush=True)}
            if a.fast: opts.update(full_search=False,exposure=False)
            result=generate_panorama(source,folder,mode,a.width,False,opts)
            print(result["status"],result["issues"],flush=True)
    measure(folder,run)

if __name__=="__main__":
    main()

