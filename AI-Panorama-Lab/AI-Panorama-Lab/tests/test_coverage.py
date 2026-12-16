"""Geometry, entropy and public scoring-mode regression tests."""

import math

import numpy as np
import pytest

from panorama_stitching import coverage, pipeline

SHAPE = (100, 100, 3)


def test_overlap_grid_scores_true_strip_in_its_own_coordinates():
    source = np.array([(x, y) for y in (12, 37, 62, 87) for x in (82, 87, 92, 97)])
    target = source - [80, 0]
    H = np.array([[1.0, 0, -80], [0, 1, 0], [0, 0, 1]])
    expected = H.copy()
    assert coverage.measure_coverage("overlap_grid", source, target, H, SHAPE, SHAPE) == (1, 1, 1)
    assert np.array_equal(H, expected)
    assert coverage.measure_coverage(
        "overlap_grid", target, source, np.linalg.inv(H), SHAPE, SHAPE
    ) == (1, 1, 1)


def test_overlap_grid_clips_a_rotated_footprint_and_excludes_outside_points():
    angle = math.radians(30)
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.array([[c, -s, 35], [s, c, -10], [0, 0, 1]])
    source = np.array([[20, 20], [30, 40], [40, 50]], dtype=float)
    target = source @ matrix[:2, :2].T + matrix[:2, 2]
    result = coverage.measure_coverage("overlap_grid", source, target, matrix, SHAPE, SHAPE)
    assert all(0 < item < 1 for item in result)
    augmented = coverage.measure_coverage(
        "overlap_grid",
        np.vstack([source, [-1, -1]]),
        np.vstack([target, [101, 101]]),
        matrix,
        SHAPE,
        SHAPE,
    )
    assert result == augmented


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([1, 1, 0]),
        np.array([[1, 0, 200], [0, 1, 0], [0, 0, 1]]),
        np.array([[1, 0, 0], [0, 1, 0], [1, 0, -50]]),
    ],
)
def test_overlap_grid_rejects_invalid_or_empty_intersections(matrix):
    points = np.array([[50, 50], [80, 80]])
    result = coverage.measure_coverage("overlap_grid", points, points, matrix, SHAPE, SHAPE)
    assert result == (0, 0, 0)


def test_entropy_penalizes_unequal_cell_counts_at_same_occupancy():
    broad = np.array([(x, y) for y in (12, 37, 62, 87) for x in (12, 37, 62, 87)])
    dense = np.vstack([broad, np.repeat(broad[:1], 100, axis=0)])
    first, second, combined = coverage.measure_coverage(
        "spatial_entropy", broad, dense, np.eye(3), SHAPE, SHAPE
    )
    assert first == pytest.approx(1)
    assert 0 < second < first
    assert combined == pytest.approx(math.sqrt(second))
    assert coverage.measure_coverage(
        "spatial_entropy", dense[:1], dense[:1], np.eye(3), SHAPE, SHAPE
    ) == (0, 0, 0)


@pytest.mark.parametrize("scoring", coverage.MODES)
def test_experimental_mode_runs_public_stitch_set(tmp_path, crop_set_paths, scoring):
    paths = [crop_set_paths[index] for index in (2, 0, 1)]
    result = pipeline.stitch_set(paths, tmp_path, projection="planar", scoring=scoring)
    metrics = result["metrics"]
    assert metrics["scoring"] == scoring
    assert metrics["order"] in ([2, 3, 1], [1, 3, 2])
    assert metrics["projectionFallbackCode"] is None
    chosen = [pair for pair in metrics["candidatePairs"] if pair["selected"]]
    assert len(chosen) == 2
    assert all(pair["selectedModeWeight"] > 0 for pair in chosen)
