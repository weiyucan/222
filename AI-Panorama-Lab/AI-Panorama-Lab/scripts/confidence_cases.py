"""Controlled correspondences and known adjacency for the scoring experiment."""

import numpy as np

from panorama_stitching.confidence import score_matches

IMAGE_SHAPE = (160, 160, 3)
OVERLAP_COLUMNS = [(x, y) for x in (60, 100, 140) for y in (20, 60, 100, 140)]
NARROW_COLUMN = [(140, y) for y in (20, 60, 100, 140)]
FULL_GRID = OVERLAP_COLUMNS + [(20, y) for y in (20, 60, 100, 140)]


def _edge(i, j, support, total, centres, dx, error, correct):
    """Set the inlier mask and forward H explicitly to isolate edge weighting."""
    matches = np.arange(total)
    source = np.asarray(centres)[matches % len(centres)].astype(float)
    source[:, 0] += (matches // len(centres) % 11 - 5) * 0.5
    source[:, 1] += (matches // len(centres) // 11) * 0.5
    target = source + (dx, 0)
    target[:, 1] += np.where(matches % 2 == 0, error, -error)
    target[support:] = (target[support:] + (30, 25)) % IMAGE_SHAPE[0]
    H = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    stats = score_matches(source, target, matches < support, H, IMAGE_SHAPE, IMAGE_SHAPE)
    return {
        "i": i,
        "j": j,
        "H": H,
        "stats": stats,
        "rejection": None,
        "correct": correct,
        "inlierPoints": (source[:support], target[:support]),
    }


def synthetic_cases():
    """Each scene has two true neighbours, 1–2 and 2–3, and a false 1–3 link."""
    first = _edge(0, 1, 48, 60, OVERLAP_COLUMNS, -40, 0.5, True)
    second = _edge(1, 2, 40, 50, OVERLAP_COLUMNS, -40, 0.5, True)
    return {
        "A_distributed": [
            first,
            second,
            _edge(0, 2, 12, 24, [(100, 100)], 0, 2.0, False),
        ],
        "B_clustered": [
            first,
            second,
            _edge(0, 2, 72, 80, [(100, 100)], 0, 0.1, False),
        ],
        "B_high_error": [
            first,
            second,
            _edge(0, 2, 72, 80, FULL_GRID, 0, 4.5, False),
        ],
        "narrow_counterexample": [
            _edge(0, 1, 70, 80, OVERLAP_COLUMNS, -40, 0.5, True),
            _edge(1, 2, 45, 50, NARROW_COLUMN, -120, 0.5, True),
            _edge(0, 2, 32, 42, FULL_GRID, 0, 1.5, False),
        ],
    }
