"""Score RANSAC correspondences in the coordinates used for registration."""

import math
from dataclasses import dataclass

import numpy as np

GRID_SIZE = 4
DEFAULT_TAU = 3.0


@dataclass(frozen=True)
class MatchConfidence:
    good_matches: int
    inliers: int = 0
    inlier_ratio: float = 0.0
    coverage1: float = 0.0
    coverage2: float = 0.0
    coverage: float = 0.0
    rmse_px: float | None = None
    weight: float = 0.0


def _grid_coverage(points, shape):
    height, width = shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Grid coverage requires positive image dimensions.")

    dimensions = np.array([width, height])
    inside = ((points >= 0) & (points < dimensions)).all(axis=1)
    cells = (points[inside] / dimensions * GRID_SIZE).astype(np.intp)
    cells = np.minimum(cells, GRID_SIZE - 1)
    occupied = np.unique(cells[:, 1] * GRID_SIZE + cells[:, 0])
    return len(occupied) / GRID_SIZE**2


def _reprojection_rmse(source, target, H):
    matrix = np.asarray(H, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    scale = np.max(np.abs(matrix))
    if scale == 0:
        return None
    matrix = matrix / scale
    if np.linalg.matrix_rank(matrix) < 3:
        return None

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        projected = np.column_stack((source, np.ones(len(source)))) @ matrix.T
        residuals = projected[:, :2] / projected[:, 2, None] - target
        distances = np.hypot(residuals[:, 0], residuals[:, 1])
    if not np.isfinite(projected).all() or not np.isfinite(distances).all():
        return None

    # Scaling before squaring also handles very large but finite residuals.
    peak = float(distances.max())
    return peak * math.sqrt(float(np.mean((distances / peak) ** 2))) if peak else 0.0


def score_matches(points1, points2, mask, H, shape1, shape2, *, tau=DEFAULT_TAU):
    """Return both images' grid coverage, inlier RMSE and the composite weight.

    Points are the Lowe-filtered matches in query/train order. The RANSAC mask
    aligns with both arrays and H maps points1 to points2. Shapes are (H, W, ...).
    An absent or unusable model has no RMSE and a zero composite weight.
    """
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive and finite.")

    first = np.asarray(points1, dtype=np.float64).reshape(-1, 2)
    second = np.asarray(points2, dtype=np.float64).reshape(-1, 2)
    count = len(first)
    if count != len(second):
        raise ValueError("The two point arrays must contain the same number of matches.")
    if count == 0 or mask is None:
        return MatchConfidence(count)

    mask = np.asarray(mask).ravel()
    if len(mask) != count or not np.isin(mask, (0, 1)).all():
        return MatchConfidence(count)
    inliers = mask == 1
    support = int(np.count_nonzero(inliers))
    if support == 0:
        return MatchConfidence(count)

    source, target = first[inliers], second[inliers]
    ratio = support / count
    coverage1 = _grid_coverage(source, shape1)
    coverage2 = _grid_coverage(target, shape2)
    coverage = math.sqrt(coverage1 * coverage2)
    rmse = _reprojection_rmse(source, target, H)
    weight = (
        math.log1p(support) * ratio * coverage * math.exp(-rmse / tau) if rmse is not None else 0.0
    )
    return MatchConfidence(count, support, ratio, coverage1, coverage2, coverage, rmse, weight)
