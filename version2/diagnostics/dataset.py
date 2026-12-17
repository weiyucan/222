"""Dataset inventory and independent feature matching."""
import hashlib
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ExifTags


def inspect(paths: list[Path], images: list, side: int, features: int) -> tuple[list, list, list]:
    """Extract metadata and cache SIFT descriptors on a fixed-size working image."""
    rows, descriptors, hashes = [], [], []
    sift = cv2.SIFT_create(nfeatures=features)
    for i, (path, image) in enumerate(zip(paths, images)):
        h, w = image.shape[:2]
        with Image.open(path) as photo:
            exif = photo.getexif()
            fields = dict(exif)
            fields.update(exif.get_ifd(34665))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        w1, h1 = (max(1, round(d * min(1, side / max(h, w)))) for d in (w, h))
        work = cv2.resize(gray, (w1, h1), interpolation=cv2.INTER_AREA)
        keypoints, desc = sift.detectAndCompute(work, None)
        low = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].ravel()[1:]
        phash = low > np.median(low)
        hashes.append(phash)
        points = np.array([k.pt for k in keypoints]).reshape(-1, 2) * [w / w1, h / h1]
        descriptors.append((points, desc))
        row = dict(index=i, name=path.name, group="numeric" if path.stem.isdecimal() else "other",
                   width=w, height=h, aspect=w/h, bytes=path.stat().st_size,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   phash="".join(map(str, phash.astype(int))),
                   sharpness=float(cv2.Laplacian(work, cv2.CV_32F).var()),
                   brightness=float(gray.mean()), dark=float((gray < 10).mean()),
                   bright=float((gray > 245).mean()), features=len(points))
        for tag in (274, 272, 36867, 37386, 41989, 42036):
            row[ExifTags.TAGS[tag]] = str(fields.get(tag, "unknown"))
        rows.append(row)
    duplicates = [dict(i=i, j=j, name_i=rows[i]["name"], name_j=rows[j]["name"],
                       identical=rows[i]["sha256"] == rows[j]["sha256"],
                       hamming=int(np.count_nonzero(hashes[i] != hashes[j])),
                       candidate=np.count_nonzero(hashes[i] != hashes[j]) <= 8)
                  for i, j in combinations(range(len(rows)), 2)]
    return rows, descriptors, duplicates


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply homogeneous 2D transform."""
    q = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:]


def match_pairs(descriptors: list, images: list, ratio: float, threshold: float,
                *, targets: list[int] | None = None) -> tuple[list, dict]:
    """Fit independent pair homographies. Retain inlier points for pose comparisons."""
    matcher = cv2.BFMatcher()
    rows, evidence = [], {}
    for (i, (p, a)), (j, (q, b)) in combinations(enumerate(descriptors), 2):
        if targets is not None and i not in targets and j not in targets:
            continue
        matches = []
        if a is not None and b is not None and min(len(a),len(b)) >= 2:
            backward = {pair[0].queryIdx:pair[0].trainIdx
                        for pair in matcher.knnMatch(b,a,k=2)
                        if len(pair)==2 and pair[0].distance < ratio * pair[1].distance}
            matches = [pair[0] for pair in matcher.knnMatch(a,b,k=2)
                       if len(pair)==2 and pair[0].distance < ratio * pair[1].distance
                       and backward.get(pair[0].trainIdx)==pair[0].queryIdx]
        u = p[[m.queryIdx for m in matches]]
        v = q[[m.trainIdx for m in matches]]
        matrix, mask = cv2.findHomography(u, v, cv2.RANSAC, threshold) if len(u) >= 4 else (None, None)
        keep = mask.ravel().astype(bool) if matrix is not None else np.zeros(len(u), bool)
        n = int(keep.sum())
        hull = [float(cv2.contourArea(cv2.convexHull(points[keep].astype(np.float32))) /
                      np.prod(images[k].shape[:2])) if n >= 3 else 0.
                for points, k in ((u, i), (v, j))]
        conf = n / (8 + .3 * len(u))
        rows.append(dict(i=i, j=j, matches=len(u), inliers=n, inlier_ratio=n/max(1,len(u)),
                         hull_i=hull[0], hull_j=hull[1], confidence=conf,
                         median_h=float(np.median(np.linalg.norm(project(matrix,u[keep])-v[keep],axis=1))) if n else None))
        if n:
            evidence[i,j] = (u[keep], v[keep], matrix)
    return rows, evidence


def residuals(cameras: dict, pairs: list, evidence: dict, minimum: int, threshold: float) -> list:
    """Compare fitted homography with the Stitcher rotation on the same inliers."""
    rows = []
    for pair in pairs:
        i, j = pair["i"], pair["j"]
        if i not in cameras or j not in cameras or pair["inliers"] < minimum:
            continue
        ki, ri, _ = cameras[i]
        kj, rj, _ = cameras[j]
        u, v, fitted = evidence[i,j]
        relative = rj.T @ ri
        rotation_h = kj @ relative @ np.linalg.inv(ki)
        row = dict(i=i, j=j, n=len(u), rotation_deg=float(np.degrees(
            np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))))
        for name, matrix in (("rotation",rotation_h),("homography",fitted)):
            error = np.linalg.norm(project(matrix,u)-v, axis=1)
            finite = error[np.isfinite(error)]
            row.update({f"{name}_median":float(np.median(finite)) if finite.size else None,
                        f"{name}_mean":float(finite.mean()) if finite.size else None,
                        f"{name}_p90":float(np.quantile(finite,.9)) if finite.size else None,
                        f"{name}_outliers":float(np.mean(~np.isfinite(error) | (error > threshold)))})
        rows.append(row)
    return rows
