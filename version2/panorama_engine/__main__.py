from argparse import ArgumentParser
import json
from . import generate_panorama
from version2.experiments.stage7.pipeline import MODES

p=ArgumentParser()
p.add_argument("input_dir")
p.add_argument("output_dir")
p.add_argument("--mode",choices=MODES,default="auto")
p.add_argument("--resolution",type=int,default=2048)
p.add_argument("--ai-repair",action="store_true")
p.add_argument("--hugin-bin")
p.add_argument("--lama-weights")
args=vars(p.parse_args())
opts={k:args.pop(k) for k in ("hugin_bin","lama_weights")}
r=generate_panorama(**args,config={k:v for k,v in opts.items() if v})
print(json.dumps(r,ensure_ascii=False,indent=2))
raise SystemExit(int(r["status"]=="failed"))

