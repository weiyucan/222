"""Deterministic file perturbations, never mutate originals."""
from pathlib import Path
import argparse,json,random,shutil,hashlib
from PIL import Image,ImageOps
from .compare import measure
from version2.panorama_engine import generate_panorama


def run(source,unrelated,out):
    rng=random.Random(74)
    files=sorted(p for p in source.rglob("*") if p.suffix.lower() in (".jpg",".jpeg",".png",".webp"))
    rng.shuffle(files)
    records={}
    for key in ("renamed_shuffled","missing","duplicate","mixed_resolution","unrelated","mixed_content"):
        path=out/"uploads"/key
        path.mkdir(parents=True,exist_ok=False)
        group={"missing":files[:-1],"duplicate":files+files[:1],"unrelated":[files[0],unrelated],
               "mixed_content":files+[unrelated]}.get(key,files)
        for i,p in enumerate(group):
            dest=path/(f"{rng.getrandbits(48):012x}"+p.suffix)
            if key=="mixed_resolution" and i%2==0:
                with Image.open(p) as im:
                    upright=ImageOps.exif_transpose(im)
                    upright.thumbnail((880,880))
                    upright.save(dest,quality=94)
            else: shutil.copyfile(p,dest)
        dst=out/"sets"/key
        dst.mkdir(parents=True)
        def trial():
            r=generate_panorama(path,dst,config={"feature_cache":out/"variants_cache"})
            hashes={hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
            assert set(r["participants"])<=hashes
            records[key]=dict(status=r["status"],inputs=len(group),registered=len(r["participants"]),
                              sources=sorted(hashes),hits=r["cache"]["features"],issues=r["issues"])
            if key=="renamed_shuffled":
                hi=generate_panorama(path,out/"reuse_hd",resolution=4096,config={"reuse_preview":dst})
                records[key]["hd_reused"]=hi.get("cache")
                assert hi["status"]!="failed" and hi["participants"]==r["participants"],hi
            if key=="unrelated": assert not r["participants"]
            (out/"variants.json").write_text(json.dumps(records,indent=2))
        measure(dst,trial)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","unrelated","out"): p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
