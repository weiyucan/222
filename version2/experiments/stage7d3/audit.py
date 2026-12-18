"""Independent checks of lineage, order sensitivity and rectilinear edge support."""
from pathlib import Path
import sys, json
import numpy as np
import cv2
from PIL import Image
from version2.panorama_engine.layer_projection import project, crop
from version2.panorama_engine.seams import compensate, select
from version2.panorama_engine.blending import region
from .deliver import view, read, table


def lines(a,b):
    """Fraction of reference long-segment samples still close to a Canny edge."""
    values=[]
    for yaw in range(-180,180,60):
        x,y=[cv2.Canny(cv2.cvtColor(view(im,yaw,0),cv2.COLOR_RGB2GRAY),60,140) for im in (a,b)]
        segments=cv2.HoughLinesP(x,1,np.pi/180,80,minLineLength=85,maxLineGap=5)
        if segments is None:
            continue
        distances=[cv2.distanceTransform(255-edge,cv2.DIST_L2,3) for edge in (x,y)]
        for x0,y0,x1,y1 in segments.reshape(-1,4):
            u=np.rint(np.linspace(x0,x1,80)).astype(int)
            v=np.rint(np.linspace(y0,y1,80)).astype(int)
            values.append([np.mean(distance[v,u]<=2) for distance in distances])
    return dict(lines=len(values),support_a=float(np.mean(values,axis=0)[0]),support_f=float(np.mean(values,axis=0)[1]))


def audit(root):
    audits=[]
    cv2.setNumThreads(3)
    for width in (2048,4096):
        folder=root/"layers"/str(width)
        dest=root/"metrics/final"/str(width)
        a=np.array(Image.open(root/"baseline"/f"baseline_{width}.png"))
        b=np.array(Image.open(dest/"F.png"))
        valid=a[:,:,3]>0
        ref=read(folder/"projection.json")
        fields=np.load(dest/"inverse_fields.npz")
        src=np.array(Image.open(dest/"owner_E.png"))
        weight=np.array(Image.open(dest/"candidate_weight.png"))
        m=np.array(Image.open(dest/"source_index.png"))
        claim=np.zeros_like(src)
        for row in ref["layers"]:
            label=row["label"]
            _,_,rgba=crop(folder/f"layer_{label-1:04}.tif")
            r=region(row["crop"])
            claim[r]+=((src[r]==label)&(rgba[:,:,3]>0))
        assert np.array_equal(claim,valid)
        assert np.array_equal(m,np.where(valid&(weight<128),255,src))
        assert np.array_equal(a[weight==0],b[weight==0])
        assert np.array_equal(a[:,:,3],b[:,:,3])
        different=(np.any(a[:,:,:3]!=b[:,:,:3],axis=2)&valid)
        cross=np.zeros_like(src)
        for y,x in ((0,1),(1,0),(-1,0),(0,-1)):
            cross+=(src!=np.roll(src,(y,x),(0,1)))
        cross[[0,-1]]=0
        r=dict(width=width,unknown=int((valid&(claim==0)).sum()),conflicts=int((claim>1).sum()),
            junction_proxy=int(((cross>=3)&valid).sum()),changed=int(different.sum()),
            original_only=int((valid&(weight==0)).sum()),partial=int(((weight>0)&(weight<255)).sum()),
            candidate_only=int((weight==255).sum()),**lines(a[:,:,:3],b[:,:,:3]))
        if width==2048:
            layers,_=project(folder,[f["image_id"] for f in ref["layers"]],valid,ref["work"],lambda:None)
            maps=dict(parallax_map=np.array(Image.open(dest/"parallax_map.png")).astype('float32'))
            gains=compensate(layers,True)
            normal=select(layers,gains,{},maps,"adaptive",lambda:None,a[:,:,:3])
            n=len(layers)
            reverse=select(layers[::-1],{n-1-i:v for i,v in gains.items()},{},maps,"adaptive",lambda:None,a[:,:,:3])
            ok=(normal>0)&(reverse>0)
            r["order_disagreement"]=float((normal[ok]!=reverse[ok]).mean())
            Image.fromarray((normal!=reverse).astype('uint8')*255).save(root/"seams/order_difference.png")
        audits.append(r)
    table(root/"metrics/lineage_audit.csv",audits)
    print(audits)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
