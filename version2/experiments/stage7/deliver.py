"""Package scene variants and audit changes in decoded RGB."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from version2.diagnostics.geometry import area
from version2.experiments.stage3.visualization import model_figures
from .scene import png,read


def assemble(root):
    final=root/"final"
    report=root/"comparison"
    a=read(final/"panorama_original_4096.png")
    b=read(root/"chair_repair/real_texture_4096.png")
    hole=a[:,:,3]==0
    chair=np.any(a[:,:,:3]!=b[:,:,:3],axis=2)
    assert not np.any(chair&hole) and np.array_equal(a[:,:,3],b[:,:,3])
    variants=[("A original",a),("B local textures",b)]
    panel=root/"inpainting/4k/caps.png"
    ai=panel.is_file()
    repair=b.copy()
    if ai:
        c=read(panel)
        with Image.open(root/"inpainting/4k/ai_mask.png") as f:
            assert np.array_equal(np.asarray(f)>0,hole)
        assert np.array_equal(a[~hole,:3],c[~hole,:3])
        repair[hole]=c[hole]
        png(final/"panorama_inpainted_only_4096.png",c)
        png(final/"panorama_repaired_4096.png",repair)
        variants.extend([("C LaMa only",c),("D local textures + LaMa",repair)])
    modified=chair|(hole if ai else False)
    assert np.array_equal(a[~modified,:3],repair[~modified,:3])
    png(final/"repair_mask_4096.png",modified.astype(np.uint8)*255)
    png(final/"ai_fill_mask_4096.png",(hole&ai).astype(np.uint8)*255)
    h,w=hole.shape
    overlay=repair[:,:,:3].copy()
    overlay[modified]=np.rint(overlay[modified]*.42+np.array([255,105,12])*.58).astype(np.uint8)
    photo=repair[:,:,:3].copy()
    photo[repair[:,:,3]==0]=0
    orig=a[:,:,:3].copy()
    orig[hole]=0
    assets=final/"web"
    assets.mkdir(exist_ok=True)
    for name,data in [("original",orig),("presentation",photo),("overlay",overlay)]:
        for size in (2048,4096):
            raster=cv2.resize(data,(size,size//2),interpolation=cv2.INTER_AREA) if size<w else data
            Image.fromarray(raster).save(assets/f"{name}_{size}.jpg",quality=93,subsampling=0)
    Image.fromarray(photo).save(final/"panorama_web_4096.jpg",quality=93,subsampling=0)
    Image.fromarray(cv2.resize(photo,(2048,1024),interpolation=cv2.INTER_AREA)).save(
        final/"panorama_preview_2048.jpg",quality=93,subsampling=0)
    sheet=Image.new("RGB",(1230,660),"white")
    draw=ImageDraw.Draw(sheet)
    for i,(name,value) in enumerate(variants):
        folder=report/name[0]
        folder.mkdir(exist_ok=True)
        reduced=cv2.resize(value,(2048,1024),interpolation=cv2.INTER_AREA)
        model_figures(folder,reduced[:,:,:3][:,:,::-1],(reduced[:,:,3]>0).astype(np.uint8),[],accepted=False)
        x,y=(i%2)*615,(i//2)*330
        draw.text((x+5,y+5),name,fill="black")
        sheet.paste(Image.fromarray(reduced[:,:,:3]).resize((600,300)),(x+5,y+24))
    sheet.crop((0,0,1230,660 if ai else 330)).save(report/"comparison.png")
    (report/"six_views.png").write_bytes((report/("D" if ai else "B")/"six_views.png").read_bytes())
    stats=dict(status="rejected",visual_status="pending_review" if ai else "partial_real_texture_preview",
               production="manual_scene_config",frame_count=len(json.loads(
                   (root/"baseline/input_manifest.json").read_text(encoding="utf-8"))),
               coverage=dict(pixel=float((~hole).mean()),sphere=area(~hole)), verified_edges=0,
               real_texture_added_sphere=0.0, real_texture_replaced_sphere=area(chair),
               ai_complete=ai, ai_area_sphere=area(hole) if ai else 0.0,
               all_modified_sphere=area(modified), changed_pixels=int(modified.sum()),
               changed_pixels_outside_mask=0, width=w,height=h)
    (root/"metrics.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    assemble(parser.parse_args().output)
