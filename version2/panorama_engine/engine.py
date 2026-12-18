"""Public entry point. Does not import any scene configuration."""
import os
from pathlib import Path
import shutil
from functools import lru_cache
from version2.experiments.stage7.pipeline import generate_panorama as process
from version2.experiments.stage7.inpaint import Lama


@lru_cache(maxsize=1)
def cached_lama(path,threads):
    return Lama(Path(path),threads)


@lru_cache(maxsize=1)
def offline_matcher(*args,**kwargs):
    from version2.experiments.stage6.benchmark import load_matcher
    return load_matcher(*args,**kwargs)


def generate_panorama(input_dir, output_dir, mode="auto", resolution=2048, ai_repair=False, config=None):
    if not isinstance(resolution,int) or not 512<=resolution<=8192:
        raise ValueError("Resolution must be an even width between 512 and 8192")
    options=dict(config or {})
    options.setdefault("visual_optimization","off")
    options.setdefault("local_mesh",options["visual_optimization"]=="quality")
    options.setdefault("strategy","adaptive")
    options.setdefault("adaptive_validation",True)
    options.setdefault("validation_pair_budget",12)
    options.setdefault("validation_time_budget_seconds",30)
    if mode=="horizontal360":
        options.setdefault("feature_side",1500)
        options.setdefault("neighbors",9)
        options.setdefault("lightglue_limit",4)
    if not options.get("hugin_bin") and not shutil.which("pto_gen"):
        folder=os.getenv("HUGIN_BIN")
        if not folder and os.getenv("ProgramFiles"):
            folder=Path(os.environ["ProgramFiles"])/"Hugin"/"bin"
        if folder:
            options["hugin_bin"]=folder
    options.setdefault("lama_weights",os.getenv("LAMA_WEIGHTS"))
    options.setdefault("lama_factory",cached_lama)
    options.setdefault("lightglue_limit",2)
    options.setdefault("matcher_factory",offline_matcher)
    options.setdefault("prefer_opencv",True)
    return process(input_dir,output_dir,mode,resolution,ai_repair,options)

