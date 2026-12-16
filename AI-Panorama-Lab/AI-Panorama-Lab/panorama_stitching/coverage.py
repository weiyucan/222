"""Experimental bilateral coverage measures for homography inliers."""

import math

import cv2
import numpy as np

from .confidence import GRID_SIZE

MODES = ("overlap_grid", "spatial_entropy")


def _rectangle(left, top, right, bottom):
    return np.float32([(left, top), (right, top), (right, bottom), (left, bottom)])


def _overlap_polygon(shape, other_shape, other_to_image):
    height, width = shape[:2]
    other_height, other_width = other_shape[:2]
    corners = _rectangle(0, 0, other_width, other_height)
    mapped = np.column_stack((corners, np.ones(4))) @ other_to_image.T
    z = mapped[:, 2]
    # A view crossing the projective horizon has no bounded corner polygon.
    if not (np.all(z > 0) or np.all(z < 0)):
        return None
    polygon = (mapped[:, :2] / z[:, None]).astype(np.float32)
    if not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon):
        return None
    area, overlap = cv2.intersectConvexConvex(_rectangle(0, 0, width, height), polygon)
    if not math.isfinite(area) or area <= 1e-6 or overlap is None:
        return None
    return overlap.reshape(-1, 2)


def _cell_ids(points, low, high):
    inside = np.isfinite(points).all(axis=1) & ((points >= low) & (points <= high)).all(axis=1)
    cells = ((points[inside] - low) / (high - low) * GRID_SIZE).astype(np.intp)
    cells = np.minimum(cells, GRID_SIZE - 1)
    return inside, cells[:, 1] * GRID_SIZE + cells[:, 0]


def _overlap_grid(points, polygon):
    if polygon is None:
        return 0.0
    low = polygon.min(axis=0)
    high = polygon.max(axis=0)
    if np.any(high <= low):
        return 0.0
    inside, labels = _cell_ids(points, low, high)
    on_polygon = np.array(
        [
            cv2.pointPolygonTest(polygon, tuple(map(float, point)), False) >= 0
            for point in points[inside]
        ],
        dtype=bool,
    )
    step_x, step_y = (high - low) / GRID_SIZE
    covered = 0.0
    for cell in np.unique(labels[on_polygon]):
        row, col = divmod(cell, GRID_SIZE)
        left, top = low + (col * step_x, row * step_y)
        rect = _rectangle(left, top, left + step_x, top + step_y)
        area, _ = cv2.intersectConvexConvex(polygon, rect)
        covered += max(0.0, area)
    return min(1.0, covered / cv2.contourArea(polygon))


def _entropy(points, shape):
    height, width = shape[:2]
    _, labels = _cell_ids(points, np.zeros(2), np.array([width, height]))
    if not len(labels):
        return 0.0
    counts = np.unique(labels, return_counts=True)[1]
    probabilities = counts / len(labels)
    entropy = -float(probabilities @ np.log(probabilities)) / math.log(GRID_SIZE**2)
    return min(1.0, max(0.0, entropy))


def measure_coverage(mode, source, target, H, shape1, shape2):
    """Return two directional coverage values and their geometric mean."""
    if mode == "spatial_entropy":
        first = _entropy(source, shape1)
        second = _entropy(target, shape2)
    elif mode == "overlap_grid":
        matrix = np.asarray(H, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            return 0.0, 0.0, 0.0
        scale = np.max(np.abs(matrix))
        if not scale:
            return 0.0, 0.0, 0.0
        matrix = matrix / scale
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return 0.0, 0.0, 0.0
        first = _overlap_grid(source, _overlap_polygon(shape1, shape2, inverse))
        second = _overlap_grid(target, _overlap_polygon(shape2, shape1, matrix))
    else:
        raise ValueError(f"Unknown coverage mode: {mode}")
    return first, second, math.sqrt(first * second)
