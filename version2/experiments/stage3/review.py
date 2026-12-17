"""Summarize common-pair A/C M1 residuals after the full Stage 3 run."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from version2.diagnostics.geometry import coverage
from version2.diagnostics.run_diagnostics import metrics, png, save
from .visualization import font


def review(root: Path) -> dict:
    """Compare exactly the same raw6 pair holdouts in both direct estimates."""
    def load(group):
        with (root/"experiments"/group/"holdout.csv").open(encoding="utf-8-sig",newline="") as stream:
            return {(row["source"],row["target"]):row for row in csv.DictReader(stream)}

    a,c=load("A_raw6"),load("C_combined")
    common=sorted(a.keys()&c.keys())
    score=np.array([[float(group[p]["M1_median"]) if group[p]["M1_median"] else np.inf
                     for p in common] for group in (a,c)])
    finite=np.isfinite(score).all(axis=0)
    paired=score[:,finite]
    cross=[r for key,r in c.items() if key[0].split("/")[0]!=key[1].split("/")[0]]
    result=dict(common_pairs=len(common),finite_in_both=int(finite.sum()),
                A_px_median=float(np.median(paired[0])) if paired.size else None,
                C_px_median=float(np.median(paired[1])) if paired.size else None,
                paired_delta_C_minus_A_px=float(np.median(paired[1]-paired[0])) if paired.size else None,
                improved=int((paired[1]<paired[0]).sum()),worsened=int((paired[1]>paired[0]).sum()),
                C_cross_holdout_pairs=len(cross))
    (root/"geometry/paired_A_C.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    canvas=Image.new("RGB",(790,475),"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((22,10),"Common raw6 holdouts | CDF of pair median M1 reprojection error",
              fill="black",font=font())
    draw.text((22,34),"A raw6 blue / C direct combination orange | invalid pairs never counted as passing",
              fill="black",font=font())
    if common:
        xvalues=np.geomspace(1,10000,250)
        for i,color in ((0,"#1260aa"),(1,"#c24223")):
            yvalues=(score[i,:,None]<=xvalues).mean(axis=0)
            points=list(zip(62+166*np.log10(xvalues),416-350*yvalues))
            draw.line(points,width=3,fill=color)
    draw.rectangle((62,66,726,416),outline="#a1a1a1")
    for exponent in range(5):
        draw.text((54+166*exponent,424),str(10**exponent),fill="black",font=font())
    for fraction in (0,.25,.5,.75,1):
        draw.text((9,406-350*fraction),f"{fraction:.0%}",fill="black",font=font())
    draw.text((315,448),"Pixel error (log scale)",fill="black",font=font())
    canvas.save(root/"geometry/paired_A_C.png")
    # Keep the directly combined orientations fixed and change only focal lengths.
    def poses(group):
        return json.loads((root/"experiments"/group/"poses.json").read_text(encoding="utf-8"))

    base = {g:np.median([p["K"][0][0] for p in poses(folder)]) for g,folder in
            (("raw5","B_raw5"),("raw6","A_raw6"))}
    with (root/"dataset/inventory.csv").open(encoding="utf-8-sig",newline="") as stream:
        shapes={p["id"]:(int(p["height"]),int(p["width"])) for p in csv.DictReader(stream)}
    changed=[]
    for p in poses("C_combined"):
        k=np.asarray(p["K"])
        ratio=base[p["id"].split("/")[0]]/k[0,0]
        k[0,0]*=ratio
        k[1,1]*=ratio
        changed.append((k,np.asarray(p["R"]),shapes[p["id"]]))
    height=json.loads((root/"config.json").read_text(encoding="utf-8"))["height"]
    count,mask=coverage(changed,height)
    save(root,"geometry/combined_intrinsics_ablation.json",dict(
        description="C poses fixed; only focal scale changed to per-capture prior",**metrics(count,mask)))
    png(root/"geometry/rejected_combined_fixed_focal_mask.png",mask.astype(np.uint8)*255)
    return result


def seam_review(root: Path) -> None:
    """Quantify the photometric jump where both meridian columns are covered."""
    result = []
    for folder in sorted((root/"experiments").iterdir()):
        mask_path = folder/"rejected_mask.png"
        candidates = (folder/"rejected_erp.png", folder/"rejected_render_mask_rejected.png")
        image_path = next((p for p in candidates if p.exists()), None)
        if not mask_path.exists() or image_path is None:
            continue
        mask = np.asarray(Image.open(mask_path),dtype=bool)
        image = np.asarray(Image.open(image_path).convert("RGB"),dtype=np.int16)
        valid = mask[:,0] & mask[:,-1]
        difference = np.abs(image[valid,0]-image[valid,-1]).mean(axis=1)
        result.append(dict(group=folder.name,rows=int(valid.sum()),total_rows=int(len(valid)),
                           median_rgb_jump=float(np.median(difference)) if len(difference) else None))
    save(root,"geometry/meridian_seam.csv",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/stage3"))
    args = parser.parse_args()
    print(review(args.output))
    seam_review(args.output)
