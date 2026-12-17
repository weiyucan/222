"""LaMa CPU repair of missing samples in equidistant polar charts."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image


SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
TILE = 512
CAP_RADIUS_DEG = 59.0


def polar_maps(height, width, size, south):
    center = (size-1)/2
    pixels_per_rad = center / np.deg2rad(CAP_RADIUS_DEG)
    y,x = np.mgrid[:size,:size].astype(np.float32) - center
    longitude = np.arctan2(y,x)
    distance = np.hypot(x,y) / pixels_per_rad
    map_x = width * (0.5 + longitude/(2*np.pi)) - 0.5
    map_y = height * distance/np.pi - 0.5
    if south:
        map_y = height-1-map_y
    return map_x.astype(np.float32), map_y.clip(0,height-1).astype(np.float32), pixels_per_rad


def remap_erp(image, x, y, interpolation):
    padded = np.concatenate((image[:,-1:],image,image[:,:1]),axis=1)
    return cv2.remap(padded,x+1,y,interpolation,borderMode=cv2.BORDER_REPLICATE)


class Lama:
    def __init__(self, weights, threads):
        import onnxruntime as ort

        with weights.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        if digest != SHA256:
            raise ValueError(f"Unexpected SHA-256 for {weights}: {digest}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        start = perf_counter()
        self.session = ort.InferenceSession(str(weights),options,providers=["CPUExecutionProvider"])
        self.log = dict(digest=digest, provider=self.session.get_providers(),
                        load_seconds=perf_counter()-start, inference=[])
        inputs = {i.name:i.shape for i in self.session.get_inputs()}
        if set(inputs) != {"image","mask"} or any(
            inputs[k][0] not in (1,"batch") or inputs[k][1:] != [c,TILE,TILE]
            for k,c in (("image",3),("mask",1))):
            raise ValueError(f"Unexpected model input contract: {inputs}")
        self.output = self.session.get_outputs()[0].name
        self.log["inputs"] = inputs
        self.log["output"] = self.output

    def run(self, image, hole, name):
        start = perf_counter()
        image_tensor = np.ascontiguousarray(image.transpose(2,0,1)[None],dtype=np.float32)/255
        mask_tensor = np.ascontiguousarray(hole[None,None],dtype=np.float32)
        out, = self.session.run([self.output],{"image":image_tensor,"mask":mask_tensor})
        if out.shape != image_tensor.shape or not np.isfinite(out).all():
            raise ValueError(f"Invalid {name} inference output")
        lo,hi = float(out.min()),float(out.max())
        self.log["inference"].append(dict(tile=name, seconds=perf_counter()-start, min=lo,max=hi))
        print(name, round(self.log["inference"][-1]["seconds"],2), (lo,hi), flush=True)
        return np.uint8(np.clip(np.rint(out[0].transpose(1,2,0)*(255 if hi<=2 else 1)),0,255))


def complete_chart(model, photo, hole, name, refine):
    size = len(hole)
    coarse_img=cv2.resize(photo,(TILE,TILE),interpolation=cv2.INTER_AREA)
    coarse_mask=cv2.resize(hole.astype(np.float32),(TILE,TILE),interpolation=cv2.INTER_AREA)>0
    coarse_mask=cv2.dilate(coarse_mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
    coarse=model.run(coarse_img,coarse_mask,name+"_context")
    result=cv2.resize(coarse,(size,size),interpolation=cv2.INTER_CUBIC)
    if refine and size>TILE:
        num=np.zeros((size,size,3),np.float32)
        denom=np.zeros((size,size),np.float32)
        taper=np.maximum(0.02,np.hanning(TILE).astype(np.float32))
        weight=np.outer(taper,taper)
        starts=range(0,size-TILE+1,TILE//2)
        for j in starts:
            for i in starts:
                sy,sx=slice(j,j+TILE),slice(i,i+TILE)
                h=hole[sy,sx]
                if h.mean()<0.015 or h.mean()>0.84:
                    continue
                enlarged=cv2.dilate(h.astype(np.uint8),np.ones((5,5),np.uint8))>0
                tile=model.run(photo[sy,sx],enlarged,f"{name}_{i}_{j}")
                w=h*weight
                num[sy,sx]+=tile*w[:,:,None]
                denom[sy,sx]+=w
        both=denom>1e-4
        local=num[both]/denom[both,None]
        # Keep low-frequency structure from the whole-cap prediction.
        result[both]=np.uint8(np.clip(np.rint(0.60*local+0.40*result[both]),0,255))
    result[~hole]=photo[~hole]
    return result


def apply_fill(rgba, model, folder, refine):
    height,width=rgba.shape[:2]
    assert width==2*height
    alpha=rgba[:,:,3]>0
    hole=~alpha
    rgb=rgba[:,:,:3].copy()
    chart_size=1024 if refine else 512
    for south in (False,True):
        name="south" if south else "north"
        x,y,scale=polar_maps(height,width,chart_size,south)
        photo=remap_erp(rgb,x,y,cv2.INTER_LINEAR)
        # Treat any interpolation footprint touching transparent pixels as missing.
        cap=remap_erp(hole.astype(np.float32),x,y,cv2.INTER_LINEAR)>0
        repaired=complete_chart(model,photo,cap,name,refine)
        Image.fromarray(repaired).save(folder/f"{name}_chart.png")
        Image.fromarray(cap.astype(np.uint8)*255).save(folder/f"{name}_chart_mask.png")
        row,col=np.where(hole & ((np.arange(height)[:,None]>=height//2)==south))
        if not len(row):
            continue
        theta=2*np.pi*((col+0.5)/width-0.5)
        polar_rad=(height-row-0.5 if south else row+0.5)*np.pi/height
        radius=polar_rad*scale
        center=(chart_size-1)/2
        if radius.max()>=center-2:
            raise ValueError(f"Missing pixels extend outside the {name} chart")
        u=center+radius*np.cos(theta)
        v=center+radius*np.sin(theta)
        # Remap in small rows to respect OpenCV's map-size limit.
        for i in range(0,len(u),16_384):
            s=slice(i,i+16_384)
            values=cv2.remap(repaired,u[s].astype(np.float32)[None],
                             v[s].astype(np.float32)[None],cv2.INTER_LINEAR)[0]
            rgb[row[s],col[s]]=values
    if not np.array_equal(rgb[alpha],rgba[:,:,:3][alpha]):
        raise RuntimeError("LaMa changed an observed pixel")
    return rgb,hole


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path("models/lama/lama_fp32.onnx"))
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--refine",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    model=Lama(args.model,args.threads)
    with Image.open(args.input) as image:
        result,mask=apply_fill(np.asarray(image.convert("RGBA")),model,args.output,args.refine)
    Image.fromarray(result).save(args.output/"caps.png")
    Image.fromarray(mask.astype(np.uint8)*255).save(args.output/"ai_mask.png")
    (args.output/"inference.json").write_text(json.dumps(model.log,indent=2))


if __name__=="__main__":
    main()
