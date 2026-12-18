"""Native nona crops. A label is one plus its PTO line index, zero is transparent."""
from dataclasses import dataclass
import json
import cv2
import numpy as np
from PIL import Image


@dataclass
class Layer:
    path: object
    label: int
    rect: tuple
    rgb: np.ndarray
    distance: np.ndarray

    @property
    def mask(self):
        return self.distance > 0


def crop(path):
    with Image.open(path) as im:
        if im.mode != "RGBA":
            raise ValueError("Expected RGBA TIFF from nona")
        x, y = (round(float(im.tag_v2.get(k+4, 0))*float(im.tag_v2[k])) for k in (282, 283))
        return x, y, np.array(im)


def distance(mask):
    # Longitude is periodic. Latitude is never periodic.
    p = min(96, mask.shape[1])
    pad = np.pad(mask.astype('uint8'), ((0, 0), (p, p)), mode='wrap')
    depth = cv2.distanceTransform(pad, cv2.DIST_L2, 3)[:, p:-p]
    return depth.clip(0, 96).astype('uint8') + mask.astype('uint8')


def project(folder, ids, valid, width, check):
    h, w = valid.shape
    scale = width / w
    layers, records = [], []
    count = np.zeros_like(valid, np.uint8)
    for i, key in enumerate(ids):
        check()
        path = folder/f"layer_{i:04}.tif"
        x, y, rgba = crop(path)
        a, b = rgba.shape[:2]
        if min(x, y) < 0 or x+b > w or y+a > h:
            raise ValueError("Unexpected nona crop outside canvas")
        count[y:y+a, x:x+b] += rgba[:, :, 3] > 0
        transform = np.float32([[scale, 0, (x+.5)*scale-.5], [0, scale, (y+.5)*scale-.5]])
        small = cv2.warpAffine(rgba, transform, (width, width//2))
        mask = small[:, :, 3] == 255
        rect = (x, y, b, a)
        layers.append(Layer(path, i+1, rect, small[:, :, :3].copy(), distance(mask)))
        records.append(dict(label=i+1, image_id=key, crop=rect, pixels=int((rgba[:, :, 3]>0).sum())))
    audit = dict(width=w, work=width, layers=records, valid=int(valid.sum()),
                 lost=int((valid & (count == 0)).sum()), extra=int((~valid & (count > 0)).sum()),
                 mapping="PTO index=label-1, geometry.project inverse=False/True, EXIF-upright",
                 overlap_pixels=int((count > 1).sum()))
    (folder/"projection.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    if audit["lost"] or audit["extra"]:
        raise ValueError("nona alpha union differs from Hugin")
    return layers, count
