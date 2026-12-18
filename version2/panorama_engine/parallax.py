"""Display-only inverse sampling fields and independent LK probes."""
from time import perf_counter
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def edges(g):
    return cv2.magnitude(*(cv2.Sobel(g, cv2.CV_32F, i, 1-i, scale=.25) for i in (0, 1)))


def tracks(a, b, mask):
    # Track corners on a periodic extension. Disallow points with poor reverse fit.
    p = 24
    u, v = [np.pad(im, ((0, 0), (p, p)), mode='wrap') for im in (a, b)]
    points = cv2.goodFeaturesToTrack(a, 500, .015, 4, mask=mask.astype('uint8'))
    if points is None:
        return np.empty((0, 4), np.float32)
    points[:, 0, 0] += p
    opts = dict(winSize=(13, 13), maxLevel=2)
    q, ok, err = cv2.calcOpticalFlowPyrLK(u, v, points, None, **opts)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(v, u, q, None, **opts)
    good = (ok & reverse).ravel().astype(bool) & (err.ravel() < 14)
    good &= np.linalg.norm((back-points)[:, 0], axis=1) < .55
    delta = (q-points)[:, 0]
    good &= np.linalg.norm(delta, axis=1) < 10*a.shape[1]/1024
    points[:, 0, 0] -= p
    return np.column_stack((points[:, 0], delta))[good]


def jacobian(field):
    dy = np.gradient(field, axis=0)
    dx = (np.roll(field, -1, 1)-np.roll(field, 1, 1))*.5
    det = (1+dx[..., 0])*(1+dy[..., 1])-dy[..., 0]*dx[..., 1]
    # Frobenius norm bounds the change of either singular value.
    stretch = np.sqrt((dx*dx+dy*dy).sum(2))
    return int((det <= 0).sum()), float(det.min()), float(stretch.max())


def solve(points, support, edge):
    h, w = support.shape
    step = 8
    train, test = points[np.arange(len(points)) % 4 != 0], points[::4]
    info = dict(train=len(train), held=len(test), applied=False)
    if len(test) < 5:
        return None, info
    before = np.linalg.norm(test[:, 2:], axis=1)
    info.update(before=before.tolist(), after=before.tolist())
    if np.percentile(np.linalg.norm(train[:, 2:], axis=1), 80) < .65*w/1024:
        return None, info
    # Normalized Gaussian regression on nodes, anchored to zero outside measured support.
    grid = np.zeros((h//step, w//step, 4), np.float32)
    x, y, u, v = train.T
    ix, iy = (x//step).astype(int), (y//step).astype(int)
    np.add.at(grid, (iy, ix), np.column_stack((u, v, u*u+v*v, np.ones(len(x)))))
    g = gaussian_filter(grid, (1.25, 1.25, 0), mode=('constant', 'wrap', 'nearest'))
    mass = g[:, :, 3:]
    mean = g[:, :, :2]/(mass+.0001)
    variance = np.maximum(0, g[:, :, 2:3]/(mass+.0001)-(mean**2).sum(2, keepdims=True))
    field = mean*(mass/(mass+.09))*np.exp(-variance/2)
    field = cv2.resize(np.pad(field, ((0, 0), (1, 1), (0, 0)), 'wrap'),
                       (w+2*step, h))[:, step:-step]
    confidence = np.minimum(1, cv2.blur(support.astype('float32'), (11, 11)))
    confidence *= support
    field *= (confidence/(1+cv2.blur(edge, (15, 15))/55))[:, :, None]
    field = gaussian_filter(field, (3, 3, 0), mode=('constant', 'wrap', 'nearest'))
    field *= np.clip(distance_to_invalid(support)/7, 0, 1)[:, :, None]
    length = np.linalg.norm(field, axis=2)
    field *= np.minimum(1, (4*w/1024)/(length+.0001))[:, :, None]
    length = np.linalg.norm(field, axis=2)
    folds, det, stretch = jacobian(field)
    info.update(folds=folds, min_det=det, max_strain=stretch)
    if folds or det < .6 or stretch > .32:
        return None, info
    x, y = test[:, :2].astype(int).T
    after = np.linalg.norm(test[:, 2:]-field[y, x], axis=1)
    if after.mean() >= .95*before.mean() or np.percentile(after, 90) > np.percentile(before, 90):
        return None, info
    info.update(applied=True, after=after.tolist(), maximum=float(length.max()),
                mean=float(length.mean()))
    return field, info


def distance_to_invalid(mask):
    from .layer_projection import distance
    return distance(mask).astype('float32')-1


def analyze(layers, check, limit=80):
    start = perf_counter()
    shape = layers[0].distance.shape
    h, w = shape
    graylist = [gray(a.rgb) for a in layers]
    gradients = [edges(g).clip(0, 255).astype('uint8') for g in graylist]
    risk, edge, conf, residual = [np.zeros(shape, np.float32) for _ in range(4)]
    pairs, queue, reports, fields = [], [], [], {}
    for j, b in enumerate(layers):
        check()
        for i in range(j):
            a = layers[i]
            mask = (a.distance > 3) & (b.distance > 3)
            n = int(mask.sum())
            if not n:
                continue
            x, y, dx, dy = cv2.boundingRect(mask.astype('uint8'))
            roi = np.s_[y:y+dy, x:x+dx]
            m = mask[roi]
            d = graylist[i][roi].astype('float32')-graylist[j][roi]
            shift = np.median(d[m][::5])
            diff = abs(d-shift)
            grad = cv2.absdiff(gradients[i][roi], gradients[j][roi])
            r = np.minimum(1, .55*diff/48+.45*grad/44)*m
            np.maximum(risk[roi], r, out=risk[roi])
            np.maximum(edge[roi], grad*m, out=edge[roi])
            np.maximum(residual[roi], diff*m, out=residual[roi])
            pairs.append(dict(a=i+1, b=j+1, interior=n, brightness=float(shift), risk=float(r.sum()/n)))
            if n > 450:
                queue.append((n, i, j))
    mid = perf_counter()
    # Never warp either endpoint twice or move a reference used by another fit.
    anchors = set()
    for n, i, j in sorted(queue, reverse=True)[:limit]:
        check()
        a, b = layers[i], layers[j]
        valid = (a.distance > 8) & (b.distance > 8)
        valid[:h//5] = valid[-h//5:] = False
        p = tracks(graylist[i], graylist[j], valid)
        if len(p):
            x, y = p[:, :2].astype(int).T
            conf[y, x] = 1
        if j in anchors or j in fields or i in fields:
            continue
        # Suppress gross disagreement and unsupported occlusion boundaries.
        support = valid & (cv2.absdiff(graylist[i], graylist[j]) < 90)
        f, row = solve(p, support, gradients[i].astype('float32'))
        reports.append(dict(a=i+1, b=j+1, **row))
        if f is not None:
            fields[j] = f
            anchors.add(i)
    conf = cv2.GaussianBlur(conf, (0, 0), 5)
    conf = np.minimum(1, conf*90)
    maps = dict(residual_map=residual, edge_disagreement_map=edge, confidence_map=255*conf,
                parallax_map=255*risk, occlusion_risk_map=255*risk*(1-conf),
                correction_candidate_mask=255*((conf>.25) & (risk>.35)))
    return fields, maps, pairs, reports, dict(detection=mid-start, tracking_mesh=perf_counter()-mid)
