"""Composite confidence and its integration with the original stitching stages."""

import hashlib
import logging
import math

import numpy as np
import pytest

from panorama_stitching import PanoramaError, pipeline
from panorama_stitching.confidence import score_matches
from scripts.confidence_cases import synthetic_cases

SHAPE = (80, 80, 3)
POINTS = np.array([[10, 10], [30, 10], [10, 30], [30, 30], [70, 70]], dtype=float)


def test_confidence_formula():
    target = POINTS + (0, 3)
    score = score_matches(POINTS, target, [1, 1, 1, 1, 0], np.eye(3), SHAPE, SHAPE)

    assert score.good_matches == 5
    assert score.inliers == 4
    assert score.inlier_ratio == 4 / 5
    assert score.coverage == 4 / 16
    assert score.rmse_px == pytest.approx(3)
    assert score.weight == pytest.approx(math.log(5) * (4 / 5) * (4 / 16) / math.e)


def test_inlier_ratio_uses_all_lowe_matches_as_denominator():
    mask = np.array([[1], [0], [1], [0], [0]])
    score = score_matches(POINTS, POINTS, mask, np.eye(3), SHAPE, SHAPE)
    assert score.inliers == 2
    assert score.inlier_ratio == 2 / len(POINTS)


def test_grid_coverage_uses_distinct_cells_and_each_images_dimensions():
    source = [[0, 0], [0, 0], [19.9, 19.9], [20, 20], [79.9, 79.9], [60, 0]]
    target = [[0, 0], [0, 0], [15.9, 9], [16, 9], [31.9, 39.9], [0, 39]]
    score = score_matches(source, target, [1, 1, 1, 1, 1, 0], np.eye(3), SHAPE, (40, 32))

    assert score.coverage1 == 3 / 16
    assert score.coverage2 == 4 / 16
    assert score.coverage == pytest.approx(math.sqrt(3 * 4) / 16)


def test_reprojection_rmse_uses_forward_projective_map_and_only_inliers():
    H = np.array([[1, 0, 2], [0, 1, -3], [0.01, 0, 1]])
    source = POINTS[:3]
    x, y = source.T
    prediction = np.column_stack(((x + 2) / (1 + x / 100), (y - 3) / (1 + x / 100)))
    target = prediction + [[3, 4], [0, 0], [1000, 1000]]
    for matrix in (H, -1e-120 * H):
        score = score_matches(source, target, [1, 1, 0], matrix, SHAPE, SHAPE)
        assert score.rmse_px == pytest.approx(math.sqrt(25 / 2))


def test_resized_coordinates_keep_grid_coverage_and_scale_error_in_pixels():
    H = np.array([[1, 0, 10], [0, 1, 0], [0, 0, 1]])
    target = POINTS[:4] + (10, 2)
    original = score_matches(POINTS[:4], target, [1] * 4, H, SHAPE, SHAPE)
    scale = np.diag([0.5, 0.5, 1])
    reduced = score_matches(
        POINTS[:4] / 2, target / 2, [1] * 4, scale @ H @ np.linalg.inv(scale), (40, 40), (40, 40)
    )
    assert reduced.coverage == original.coverage
    assert reduced.rmse_px == pytest.approx(original.rmse_px / 2)


@pytest.mark.parametrize("mask", [None, [0] * 5, [1], [1, 0, np.nan, 0, 0]])
def test_missing_or_unusable_inlier_mask_yields_zero_weight(mask):
    score = score_matches(POINTS, POINTS, mask, np.eye(3), SHAPE, SHAPE)
    assert score.good_matches == 5
    assert score.inliers == 0
    assert score.rmse_px is None
    assert score.weight == 0


def test_zero_matches_and_empty_mask():
    score = score_matches([], [], [], None, SHAPE, SHAPE)
    assert score.good_matches == score.inliers == score.coverage == score.weight == 0
    assert score.rmse_px is None


@pytest.mark.parametrize(
    "H",
    [
        None,
        np.eye(2),
        np.zeros((3, 3)),
        np.diag([1, 1, 0]),
        np.diag([1, np.inf, 1]),
        np.array([[1, 0, 0], [0, 1, 0], [1, 0, -10]]),
    ],
    ids=["absent", "wrong_shape", "zero_matrix", "singular", "nonfinite", "horizon"],
)
def test_unusable_homography_is_neutral_without_losing_inlier_count(H):
    score = score_matches(POINTS, POINTS, np.ones(5), H, SHAPE, SHAPE)
    assert score.inliers == 5
    assert score.rmse_px is None
    assert score.weight == 0


def test_nonfinite_residual_and_large_finite_residual():
    target = POINTS.copy()
    target[0] = (np.inf, 0)
    bad = score_matches(POINTS, target, [1] * 5, np.eye(3), SHAPE, SHAPE)
    assert bad.rmse_px is None and bad.weight == 0

    target[0] = (1e300, 0)
    large = score_matches(POINTS, target, [1] * 5, np.eye(3), SHAPE, SHAPE)
    assert large.rmse_px == pytest.approx(1e300 / math.sqrt(5))
    assert large.weight == 0


@pytest.mark.parametrize("tau", [0, -1, np.nan, np.inf])
def test_tau_must_be_finite_and_positive(tau):
    with pytest.raises(ValueError, match="tau"):
        score_matches(POINTS, POINTS, [1] * 5, np.eye(3), SHAPE, SHAPE, tau=tau)


def _edge_indices(edges):
    return {(edge["i"], edge["j"]) for edge in edges}


@pytest.mark.parametrize(
    ("case", "expected_correct"),
    [
        ("A_distributed", (2, 2)),
        ("B_clustered", (1, 2)),
        ("B_high_error", (1, 2)),
        ("narrow_counterexample", (2, 1)),
    ],
)
def test_known_correspondences_change_the_maximum_tree(case, expected_correct):
    candidates = synthetic_cases()[case]
    for scoring, correct_count in zip(("original", "improved"), expected_correct, strict=True):
        tree = pipeline._maximum_spanning_tree(3, candidates, scoring)
        pipeline._require_connected(3, tree)
        correct = sum(edge["correct"] for edge in tree)
        assert correct == correct_count
        weights = [
            edge["stats"].inliers if scoring == "original" else edge["stats"].weight
            for edge in candidates
        ]
        # A triangle's maximum spanning tree must have its top two edge weights.
        selected_pairs = _edge_indices(tree)
        selected = [
            weight
            for edge, weight in zip(candidates, weights, strict=True)
            if (edge["i"], edge["j"]) in selected_pairs
        ]
        assert sorted(selected) == sorted(weights)[-2:]


def test_narrow_true_overlap_can_still_connect_the_graph():
    eligible = [edge for edge in synthetic_cases()["narrow_counterexample"] if edge["correct"]]
    narrow = eligible[1]["stats"]
    assert narrow.coverage == 1 / 4
    assert narrow.weight > 0
    assert _edge_indices(pipeline._maximum_spanning_tree(3, eligible, "improved")) == {
        (0, 1),
        (1, 2),
    }


def test_kruskal_skips_cycle_and_breaks_equal_weights_by_indices():
    stats = synthetic_cases()["A_distributed"][0]["stats"]
    candidates = [{"i": i, "j": j, "stats": stats} for i, j in [(2, 3), (1, 2), (0, 2), (0, 1)]]
    for scoring in pipeline.SCORING_MODES:
        tree = pipeline._maximum_spanning_tree(4, candidates, scoring)
        assert [(edge["i"], edge["j"]) for edge in tree] == [(0, 1), (0, 2), (2, 3)]


def _panorama_bytes(folder, result):
    return (folder / result["files"]["panorama"]).read_bytes()


def test_default_matches_explicit_original(tmp_path, crop_set_paths):
    default, explicit = tmp_path / "default", tmp_path / "explicit"
    first = pipeline.stitch_set(crop_set_paths, default, projection="planar")
    second = pipeline.stitch_set(crop_set_paths, explicit, projection="planar", scoring="original")
    assert first == second
    assert first["metrics"]["scoring"] == "original"
    assert _panorama_bytes(default, first) == _panorama_bytes(explicit, second)


def test_improved_shuffled_input_and_reproducibility(tmp_path, crop_set_paths):
    permutation = [2, 0, 1]
    paths = [crop_set_paths[index] for index in permutation]
    first_dir, second_dir = tmp_path / "one", tmp_path / "two"
    first = pipeline.stitch_set(paths, first_dir, projection="planar", scoring="improved")
    second = pipeline.stitch_set(paths, second_dir, projection="planar", scoring="improved")

    metrics = first["metrics"]
    assert first == second
    assert metrics["scoring"] == "improved"
    assert [permutation[index - 1] for index in metrics["order"]] == [0, 1, 2]
    selected = [pair["images"] for pair in metrics["candidatePairs"] if pair["selected"]]
    assert len(metrics["candidatePairs"]) == 3
    assert selected == first["files"]["pairs"]
    assert all(pair["improvedWeight"] > 0 for pair in metrics["candidatePairs"] if pair["selected"])
    assert (
        hashlib.sha256(_panorama_bytes(first_dir, first)).digest()
        == hashlib.sha256(_panorama_bytes(second_dir, second)).digest()
    )


def test_public_pipeline_can_change_tree_reference_and_order(tmp_path, crop_set_paths, monkeypatch):
    candidates = synthetic_cases()["B_clustered"]

    def no_match_previews(_images, _keypoints, tree, _output_dir):
        pairs = [[edge["i"] + 1, edge["j"] + 1] for edge in tree]
        return [], [], pairs, []

    # Inject known correspondences at the registration boundary. The pipeline
    # still selects and composes the tree, computes the order, and blends.
    monkeypatch.setattr(pipeline, "_evaluate_pairs", lambda *_args: candidates)
    monkeypatch.setattr(pipeline, "_write_pair_previews", no_match_previews)
    original = pipeline.stitch_set(crop_set_paths, tmp_path / "original", projection="planar")
    improved = pipeline.stitch_set(
        crop_set_paths, tmp_path / "improved", projection="planar", scoring="improved"
    )
    assert original["files"]["pairs"] == [[1, 2], [1, 3]]
    assert improved["files"]["pairs"] == [[1, 2], [2, 3]]
    assert (original["metrics"]["reference"], improved["metrics"]["reference"]) == (1, 2)
    assert original["metrics"]["order"] == [1, 3, 2]
    assert improved["metrics"]["order"] == [1, 2, 3]


@pytest.mark.slow
def test_improved_cylindrical_balcony_recovers_shuffled_capture_order(tmp_path):
    paths = pipeline.example_paths("balcony")
    permutation = [5, 1, 3, 0, 4, 2]
    result = pipeline.stitch_set(
        [paths[index] for index in permutation], tmp_path, max_side=500, scoring="improved"
    )
    metrics = result["metrics"]
    assert metrics["projection"] == "cylindrical"
    assert [permutation[index - 1] for index in metrics["order"]] == list(range(len(paths)))
    assert sum(pair["selected"] for pair in metrics["candidatePairs"]) == len(paths) - 1


def test_improved_disconnected_graph_logs_rejected_candidates(
    tmp_path, crop_set_paths, unrelated_image_path, caplog
):
    paths = [*crop_set_paths, unrelated_image_path]
    with (
        caplog.at_level(logging.INFO, logger=pipeline.__name__),
        pytest.raises(PanoramaError) as raised,
    ):
        pipeline.stitch_set(paths, tmp_path, scoring="improved")
    assert raised.value.code == "image_not_connected"
    assert raised.value.details == {"image": 4}
    log = [
        item.getMessage() for item in caplog.records if item.getMessage().startswith("Candidate ")
    ]
    assert len(log) == 6
    rejected = [line for line in log if "+4 [improved]" in line]
    assert len(rejected) == 3
    assert all("'selected': False" in line and "'rejection': None" not in line for line in rejected)


def test_invalid_scoring_mode_has_stable_error(tmp_path, crop_set_paths):
    with pytest.raises(PanoramaError) as raised:
        pipeline.stitch_set(crop_set_paths, tmp_path, scoring="unknown")
    assert raised.value.code == "form_invalid"
