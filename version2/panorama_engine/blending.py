"""One native crop at a time. Preserve exact alpha, including valid black samples."""
import numpy as np
import cv2
from .layer_projection import crop


def region(rect):
    x, y, w, h = rect
    return np.s_[y:y+h, x:x+w]


def scaled(array, rect, width, nearest=False):
    x, y, w, h = rect
    sx, sy = array.shape[1]/width, 2*array.shape[0]/width
    matrix = np.float32([[sx, 0, (x+.5)*sx-.5], [0, sy, (y+.5)*sy-.5]])
    return cv2.warpAffine(array, matrix, (w, h), flags=cv2.WARP_INVERSE_MAP |
                          (cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR),
                          borderMode=cv2.BORDER_REPLICATE)


def sample(layer, field, width):
    x, y, rgba = crop(layer.path)
    if field is not None:
        f = scaled(field, layer.rect, width)*(width/field.shape[1])
        yy, xx = np.indices(rgba.shape[:2], dtype=np.float32)
        a = cv2.remap(rgba, xx+f[..., 0], yy+f[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_WRAP if rgba.shape[1]==width else cv2.BORDER_CONSTANT)
        ok = (a[..., 3]==255) & (rgba[..., 3]>0)
        rgba[ok] = a[ok]
    return rgba


def blur(a, radius, wrap):
    p = radius if wrap else 0
    if p:
        a = cv2.copyMakeBorder(a, 0, 0, p, p, cv2.BORDER_WRAP)
    result = cv2.boxFilter(a, -1, (2*radius+1,)*2, borderType=cv2.BORDER_CONSTANT)
    return result[:, p:-p] if p else result


def render(layers, coarse, valid, maps, gains, fields, adaptive, check, weights=None):
    h, w = valid.shape
    owner = scaled(coarse, (0, 0, w, h), w, True)
    owner[~valid] = 0
    found = np.zeros_like(owner)
    fallback = np.zeros_like(owner)
    for layer in layers:
        check()
        r = region(layer.rect)
        mask = crop(layer.path)[2][:, :, 3]>0
        found[r][mask & (owner[r]==layer.label)] = 1
        fallback[r][mask] = layer.label
    missing = valid & (found==0)
    owner[missing] = fallback[missing]
    if np.any((owner>0) != valid):
        raise ValueError("Missing primary source")
    high, low = [np.zeros((h, w, 4), np.float32) for _ in range(2)]
    if weights:
        weights.mkdir(exist_ok=True)
    for i, layer in enumerate(layers):
        check()
        r = region(layer.rect)
        primary = (owner[r]==layer.label).astype(np.float32)
        if not primary.any():
            continue
        rgba = sample(layer, fields.get(i), w)
        mask = (rgba[:, :, 3]>0).astype(np.float32)
        rgb = rgba[:, :, :3].astype(np.float32)
        if i in gains:
            rgb *= scaled(gains[i], layer.rect, w)
        periodic = primary.shape[1]==w
        risk = scaled(maps["parallax_map"], layer.rect, w)/255
        detail = blur(primary, max(1, w//1024), periodic)
        base = blur(primary, max(3, w//128), periodic)
        if adaptive:
            lock = np.clip((risk-.12)*2.5, 0, 1)
            detail += lock*(primary-detail)
            base += .85*lock*(primary-base)
        detail *= mask
        base *= mask
        rad = max(2, w//384)
        smooth = blur(rgb*mask[..., None], rad, periodic)/np.maximum(
            .00001, blur(mask, rad, periodic)[..., None])
        for acc, pixels, weight in ((high, rgb-smooth, detail), (low, smooth, base)):
            acc[r][:, :, :3] += pixels*weight[:, :, None]
            acc[r][:, :, 3] += weight
        if weights:
            np.savez_compressed(weights/f"{layer.label}.npz", detail=detail, base=base)
    if np.any(valid & ((high[..., 3]<=0) | (low[..., 3]<=0))):
        raise ValueError("Uncovered blend")
    if weights:
        np.savez_compressed(weights/"sum.npz", detail=high[..., 3], base=low[..., 3])
    result = np.zeros((h, w, 3), np.uint8)
    for y in range(0, h, 256):
        r = slice(y, y+256)
        pixels = sum(a[r, :, :3]/np.maximum(.00001, a[r, :, 3:]) for a in (high, low))
        result[r] = np.rint(pixels).clip(0, 255).astype(np.uint8)
    return result, owner
