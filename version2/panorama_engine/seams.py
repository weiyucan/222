"""Periodic binary expansion cuts. The basic branch calls OpenCV, the other uses SciPy."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from .parallax import edges, gray


def compensate(layers, enabled):
    """Residual RGB gains after nona. Reference is the fixed, unmodified stack mean."""
    if not enabled:
        return {}
    h, w = layers[0].distance.shape
    avg = np.zeros((h, w, 3), np.float32)
    count = np.zeros((h, w), np.float32)
    for layer in layers:
        m = layer.distance > 5
        avg[m] += layer.rgb[m]
        count += m
    avg /= np.maximum(1, count[:, :, None])
    ref = avg.astype('uint8')
    grad = edges(gray(ref))
    gains = {}
    for i, layer in enumerate(layers):
        rgb = layer.rgb
        ok = (layer.distance>5) & (count>1) & (grad<18) & (edges(gray(rgb))<18)
        ok &= (rgb.min(2)>25) & (rgb.max(2)<235) & (cv2.absdiff(ref, rgb).max(2)<24)
        if ok.sum() < 150:
            continue
        delta = avg/(rgb.astype('float32')+1e-3)-1
        global_rgb = np.median(delta[ok], axis=0).clip(-.06, .06)
        size = (w//48, h//48)
        mass = cv2.resize(ok.astype('float32'), size, interpolation=cv2.INTER_AREA)
        blocks = cv2.resize(delta*ok[:, :, None], size, interpolation=cv2.INTER_AREA)
        local = (blocks+.15*global_rgb)/(mass[:, :, None]+.15)
        gains[i] = (1+.5*global_rgb+.5*local).clip(.92, 1.08).astype('float32')
    return gains


def custom_cut(old, new, a, b, risk, reference=None):
    """s-t min cut on the overlap with periodic x neighbours and fixed exterior labels."""
    mask = (a>0) & (b>0)
    y, x = np.nonzero(mask)
    n = len(x)
    if not n:
        return b>0
    node = np.full(a.shape, -1, np.int32)
    node[y, x] = np.arange(n)
    ga, gb = edges(gray(old)), edges(gray(new))
    cost = 2 + 42*np.minimum(1, cv2.absdiff(old, new).mean(2)/42)
    cost += 24*np.minimum(1, abs(ga-gb)/45)+15*np.minimum(1, (ga+gb)/80)+14*risk
    # Terminal costs penalize selecting a source close to its own border.
    ca, cb = [np.rint(30/(d[y, x].astype('float32')+3)).astype('int32') for d in (a, b)]
    if reference is not None:
        for c, im in ((ca, old), (cb, new)):
            delta = cv2.absdiff(im, reference).mean(2)
            c += np.minimum(12, delta[y,x]/3).astype('int32')
    ids = np.arange(n, dtype=np.int32)
    rows, cols, values = [], [], []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        yy, xx = (y+dy).clip(0, len(a)-1), (x+dx)%a.shape[1]
        other = node[yy, xx]
        inner = other >= 0
        rows.append(ids[inner])
        cols.append(other[inner])
        values.append(((cost[y, x]+cost[yy, xx])*.5)[inner])
        ca += 150*((~inner) & (b[yy, xx]>0))
        cb += 150*((~inner) & (a[yy, xx]>0))
    graph = csr_matrix((np.concatenate(values+[ca, cb]).astype(np.int32),
                        (np.concatenate(rows+[ids*0+n, ids]), np.concatenate(cols+[ids, ids*0+n+1]))),
                       shape=(n+2, n+2))
    residual = graph-maximum_flow(graph, n, n+1).flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, n, return_predecessors=False)
    use = (b>0) & ~mask
    take = reachable[reachable<n]
    use[y[take], x[take]] = True
    return use


def select(layers, gains, fields, maps, strategy, check, reference=None):
    h, w = layers[0].distance.shape
    # Common seam sampling grid for native 2K and 4K renders.
    size = (min(512, w), min(256, h))
    risk = cv2.resize(maps["parallax_map"], size)/255
    if reference is not None:
        reference = cv2.resize(reference, size, interpolation=cv2.INTER_AREA)
    owner = np.zeros(risk.shape, np.uint8)
    prior = np.zeros_like(owner)
    old = np.zeros((*owner.shape, 3), np.uint8)
    yy, xx = np.indices((h, w), dtype=np.float32)
    for i, layer in enumerate(layers):
        check()
        im = layer.rgb
        if i in fields:
            f = fields[i]
            im = cv2.remap(im, xx+f[..., 0], yy+f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        if i in gains:
            im = np.clip(im*cv2.resize(gains[i], (w, h)), 0, 255).astype('uint8')
        new = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        b = cv2.resize(layer.distance, size, interpolation=cv2.INTER_NEAREST)
        if not np.any((prior>0) & (b>0)):
            use = b>0
        elif strategy == "graphcut":
            # Place the circular cut opposite the new layer's centre.
            xs = np.nonzero(b)[1]
            shift = int(size[0]*(.5-np.angle(np.exp(2j*np.pi*xs/size[0]).mean())/(2*np.pi)))
            ims = [np.roll(z, shift, 1).astype(np.float32) for z in (old, new)]
            masks = [np.roll((z>0).astype('uint8')*255, shift, 1) for z in (prior, b)]
            cuts = cv2.detail.GraphCutSeamFinder("COST_COLOR_GRAD").find(ims, [(0, 0)]*2, masks)
            use = (np.roll(cuts[1].get(), -shift, 1)>0) & (b>0)
            use |= (prior==0) & (b>0)
        else:
            use = custom_cut(old, new, prior, b, risk, reference)
        owner[use], prior[use], old[use] = layer.label, b[use], new[use]
    return owner
