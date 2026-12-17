"""Local panoramas use the original OpenCV stitcher and an explicit validity mask."""
import cv2
import numpy as np
from PIL import Image
from version2.source_code.blending import create_panorama_stitcher, crop_to_content


def render(rows, width, target, reuse=False):
    if len(rows)>12:
        raise ValueError("Use tiled Hugin for large groups")
    images=[]
    for row in rows:
        with Image.open(row["render_path"]) as photo:
            photo.thumbnail((width,width))
            images.append(cv2.cvtColor(np.asarray(photo.convert("RGB")),cv2.COLOR_RGB2BGR))
    params=[]
    if reuse:
        for idx,row in enumerate(rows):
            saved=row["render_camera"]
            ratios=np.array(images[idx].shape[:2][::-1])/row["dimensions"]
            K=np.array(saved["K"])
            K[:2]*=ratios[:,None]
            K[:2,2]+=(ratios-1)/2
            params.append((idx,K,np.array(saved["R"],np.float32)))
    else:
        s=create_panorama_stitcher()
        if s.estimateTransform(images)!=cv2.Stitcher_OK or len(s.component())!=len(rows):
            raise ValueError("OpenCV could not register the full selected component")
        for idx,c in zip(s.component(),s.cameras()):
            K=c.K().copy()
            K[:2]/=s.workScale()
            params.append((int(idx),K,c.R))
    focal=float(np.median([K[0,0] for _,K,_ in params]))
    if not np.isfinite(focal) or focal<=0 or focal>width*10:
        raise ValueError("Unstable OpenCV focal length")
    warper=cv2.PyRotationWarper("spherical",focal)
    corners,warped,masks=[],[],[]
    for idx,K,R in params:
        im=images[int(idx)]
        K=K.astype("float32")
        x,y,w,h=warper.warpRoi((im.shape[1],im.shape[0]),K,R)
        if w*h>18000000 or w<=0 or h<=0:
            raise ValueError("Unsafe local warp")
        pt,layer=warper.warp(im,K,R,cv2.INTER_LINEAR,cv2.BORDER_REFLECT)
        _,mask=warper.warp(np.full(im.shape[:2],255,np.uint8),K,R,cv2.INTER_NEAREST,cv2.BORDER_CONSTANT)
        corners.append(pt)
        warped.append(layer)
        masks.append(mask)
    roi=cv2.detail.resultRoi(corners,warped)
    if roi[2]*roi[3]>18000000 or sum(m.size for m in masks)>42000000:
        raise ValueError("Local blend exceeds memory budget")
    gain=cv2.detail.ExposureCompensator_createDefault(cv2.detail.ExposureCompensator_GAIN)
    gain.feed(corners,warped,masks)
    for i,im in enumerate(warped):
        gain.apply(i,corners[i],im,masks[i])
    # Solve seams on small rasters, then feed original projected pixels to the blender.
    factor=min(1.,640/max(max(m.shape) for m in masks))
    small=[cv2.resize(im,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA).astype(np.float32) for im in warped]
    coarse=[cv2.resize(m,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST) for im,m in zip(small,masks)]
    cuts=cv2.detail.GraphCutSeamFinder("COST_COLOR_GRAD").find(
        small,[(round(x*factor),round(y*factor)) for x,y in corners],coarse)
    seam=[]
    for m,cut in zip(masks,cuts):
        low=cut.get() if hasattr(cut,"get") else cut
        expanded=cv2.dilate(low,np.ones((3,3),np.uint8))
        seam.append(cv2.bitwise_and(m,cv2.resize(expanded,(m.shape[1],m.shape[0]),interpolation=cv2.INTER_NEAREST)))
    blend=cv2.detail.MultiBandBlender()
    blend.setNumBands(4)
    blend.prepare(roi)
    for im,m,pt in zip(warped,seam,corners):
        blend.feed(im.astype(np.int16),m.get() if hasattr(m,"get") else m,pt)
    rgb,alpha=blend.blend(None,None)
    rgba=np.dstack((np.clip(rgb[:,:,::-1],0,255).astype(np.uint8),alpha))
    output=Image.fromarray(crop_to_content(rgba,alpha))
    output.thumbnail((width,width),Image.Resampling.LANCZOS)
    output.save(target)
    for index,matrix,R in params:
        row=rows[int(index)]
        K=matrix.copy()
        w,h=row["dimensions"]
        ih,iw=images[int(index)].shape[:2]
        ratio=np.array([w/iw,h/ih])
        K[:2]*=ratio[:,None]
        K[:2,2]+=(ratio-1)/2
        row["render_camera"]={"K":K.tolist(),"R":R.tolist(),
            "direction":"camera_to_panorama","source":"opencv_stitcher","translation_valid":False}

