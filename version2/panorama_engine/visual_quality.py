"""No-reference display proxies. These numbers never enter geometry evidence."""
import cv2
import numpy as np
from .parallax import gray, edges


def boundaries(owner):
    seam = (owner != np.roll(owner, 1, 1)) & (np.roll(owner, 1, 1)>0)
    seam[1:] |= (owner[1:] != owner[:-1]) & (owner[:-1]>0)
    return seam & (owner>0)


def metrics(rgb, valid, seam, baseline):
    g = gray(rgb)
    grad = edges(g)
    interior = cv2.erode(valid.astype('uint8'), np.ones((7, 7), np.uint8))>0
    band = (cv2.dilate(seam.astype('uint8'), np.ones((3, 3), np.uint8))>0) & interior
    edge = (cv2.Canny(g, 55, 125)>0) & interior
    jump = cv2.absdiff(rgb[:, 0], rgb[:, -1]).mean(1)
    both = valid[:, 0] & valid[:, -1]
    paired = np.zeros_like(edge)
    coherence = np.zeros_like(edge)
    for axis in (0, 1):
        d = cv2.Sobel(g, cv2.CV_32F, 1-axis, axis)
        for k in range(3, 8):
            paired |= (d*np.roll(d, k, axis)<-10000) & np.roll(edge, k, axis)
        coherence |= np.roll(edge, 1, axis) & np.roll(edge, -1, axis)
    def mean(a):
        return float(a.mean()) if a.size else 0.
    return dict(sharpness=mean(grad[interior]), seam_gradient=mean(grad[band]),
                seam_color=mean(cv2.absdiff(rgb, cv2.blur(rgb, (5, 5)))[band]),
                repeated=mean(paired[edge]), straight=mean(coherence[edge]),
                wrap=mean(jump[both]), changed=mean(np.any(rgb[valid]!=baseline[valid], axis=1)),
                seam_pixels=int(seam.sum()), valid=int(valid.sum()))


def guard(a, b):
    if a["valid"] != b["valid"]:
        return "coverage"
    if b["sharpness"] < .94*a["sharpness"]:
        return "sharpness"
    if b["seam_gradient"] > 1.22*a["seam_gradient"]+1 or b["seam_color"] > 1.22*a["seam_color"]+1:
        return "edge discontinuity"
    if b["wrap"] > a["wrap"]*1.3+2:
        return "longitude discontinuity"
    if b["straight"]+.035 < a["straight"] or b["repeated"] > 1.2*a["repeated"]+.015:
        return "structure"
    return None


def protect(original, candidate, valid, seam, risk):
    """Restore the original in unsafe neighbourhoods, including a periodic seam."""
    h, w = valid.shape
    scale = w/2048
    r = max(3, round(9*scale))
    delta = cv2.absdiff(candidate, original).max(2)
    a, b = [edges(gray(im)) for im in (original, candidate)]
    local = lambda x: cv2.blur(x, (2*r+1, 2*r+1))
    bad = (seam & ((b>a+16) | (delta>22))) | (delta>56) | ~valid
    bad |= (local(b)+2 < .8*local(a))
    pad = 4*r
    danger = np.pad(bad.astype('uint8'), ((0,0),(pad,pad)), 'wrap')
    d = cv2.distanceTransform(1-danger, cv2.DIST_L2, 3)[:, pad:-pad]
    strength = np.clip((d-.5*r)/r, 0, 1)
    strength *= np.clip((cv2.resize(risk,(w,h))-12)/70, 0, 1)
    # Veto abrupt block gain changes and broad colour changes. The reference
    # supplies the original pixels here, never a blurred version of either image.
    offset = cv2.blur(candidate.astype('float32')-original, (4*r+1,4*r+1))
    strength *= np.clip((10-np.max(abs(offset),axis=2))/7, 0, 1)
    strength *= np.clip((26-local(delta.astype('float32')))/16, 0, 1)
    strength *= np.clip((d-r)/r, 0, 1)
    # Avoid creating a transition across the longitude cut or the unstable caps.
    strength *= np.clip((np.minimum(np.arange(w),np.arange(w)[::-1])-r)/r,0,1)[None,:]
    strength *= np.clip((np.minimum(np.arange(h),np.arange(h)[::-1])-h*.1)/r,0,1)[:,None]
    weight = np.rint(255*strength).astype('uint8')
    strength = weight.astype('float32')/255
    out = original.copy()
    for k in range(3):
        out[:,:,k] = np.rint(original[:,:,k]*(1-strength)+candidate[:,:,k]*strength).astype('uint8')
    return out, weight
