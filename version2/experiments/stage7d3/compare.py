"""Replay fixed native projections. Pass the run root and one or more data keys."""
import json
import sys
from pathlib import Path
import traceback
import time
from threading import Event, Thread
import cv2
import numpy as np
import psutil
from PIL import Image
from version2.panorama_engine.visual import optimize


def run(root, key):
    src = Path("outputs/stage7b")
    lab = key in ("2048", "4096")
    src = src/"sets/quick39" if lab else src/("sets" if key.startswith("raw") else "bench")/key
    dest = root/"metrics"/"final"/key
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src/"result.json").read_text(encoding="utf8"))
    path = root/"baseline"/f"baseline_{key}.png" if lab else src/"panorama.png"
    arr = np.array(Image.open(path).convert("RGBA"))
    if key!="4096":
        assert np.array_equal(arr[:, :, 3]>0, np.array(Image.open(src/"valid.png"))>0)
    stop, proc, rss = Event(), psutil.Process(), []
    def sample():
        while not stop.wait(.1):
            rss.append(proc.memory_info().rss)
    thread = Thread(target=sample, daemon=True)
    thread.start()
    t = time.perf_counter()
    try:
        r = optimize(dest, root/"layers"/key, meta["participants"], arr,
                     dict(local_mesh=True), lambda:None, experiment=lab)
        print(key, r["selected"], r["reason"], r["accepted_fields"], r["timings"], flush=True)
    finally:
        stop.set()
        thread.join()
        (dest/"resource.json").write_text(json.dumps(dict(seconds=time.perf_counter()-t,
             peak_mib=max(rss, default=0)/2**20, inputs=meta["input_count"], used=len(meta["participants"]),
             projection=meta["selected_mode"], pto=meta.get("pto_sha256"))))


if __name__=="__main__":
    cv2.setNumThreads(3)
    for key in sys.argv[2:]:
        try:
            run(Path(sys.argv[1]), key)
        except Exception:
            traceback.print_exc()
