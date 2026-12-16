"""Evaluate horizontal order, independently annotated alignment and output reliability."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_photos import save_json


def expected_order(photos):
    if not all(row.get("capture_order") for row in photos):
        return None
    if any(row.get("direction") not in ("left_to_right", "right_to_left") for row in photos):
        return None
    if len({row["direction"] for row in photos}) != 1:
        return None
    return [row["filename"] for row in sorted(photos, key=lambda row: int(row["capture_order"]))]


def evaluate_order(order, expected):
    if not expected or order is None:
        return {"complete": None, "adjacent_accuracy": None, "adjacent_pairs_correct": None}
    if not order or len(order) != len(expected) or set(order) != set(expected):
        return {"complete": False, "adjacent_accuracy": 0.0, "adjacent_pairs_correct": 0}
    positions = {name: i for i, name in enumerate(order)}
    forward = sum(positions[a] < positions[b] for a, b in zip(expected, expected[1:], strict=False))
    correct = max(forward, len(expected) - 1 - forward)
    return {
        "complete": order in (expected, expected[::-1]),
        "adjacent_accuracy": correct / (len(expected) - 1),
        "adjacent_pairs_correct": correct,
    }


def _points(data, minimum):
    points = np.asarray(data, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < minimum:
        raise ValueError(f"At least {minimum} (x, y) points are required.")
    if not np.isfinite(points).all():
        raise ValueError("Annotation points must be finite.")
    return points


def load_truth(path, photos, minimum):
    if path is None:
        return None
    truth = json.loads(path.read_text(encoding="utf-8-sig"))
    sizes = {row["filename"]: row["oriented_size"] for row in photos}
    kind = truth.get("kind")
    if kind == "synthetic_translation":
        offsets = truth["offsets"]
        if set(offsets) != set(sizes) or any(
            np.asarray(offset).shape != (2,) or not np.isfinite(offset).all()
            for offset in offsets.values()
        ):
            raise ValueError("Synthetic offsets must cover every filename with finite [x,y].")
    elif kind == "manual_correspondences":
        seen = set()
        for item in truth["pairs"]:
            first, second = item["images"]
            key = frozenset((first, second))
            if len(key) != 2 or not key <= sizes.keys() or key in seen:
                raise ValueError(
                    "Each annotated pair must be distinct and refer to input filenames."
                )
            seen.add(key)
            relation = item.get("relation")
            if relation == "no_overlap":
                continue
            if relation != "overlap":
                raise ValueError("Annotated relation must be overlap or no_overlap.")
            p1, p2 = (_points(item[field], minimum) for field in ("points1", "points2"))
            if len(p1) != len(p2):
                raise ValueError("Corresponding point arrays must have the same length.")
            for points, name in ((p1, first), (p2, second)):
                if (points < 0).any() or (points >= sizes[name]).any():
                    raise ValueError(f"Points for {name} must be within its EXIF-oriented image.")
    else:
        raise ValueError("Unknown truth kind.")
    return truth


def _truth_points(truth, n1, n2, size1, size2):
    if truth["kind"] == "synthetic_translation":
        offset1 = np.array(truth["offsets"][n1])
        offset2 = np.array(truth["offsets"][n2])
        low = np.maximum(offset1, offset2)
        high = np.minimum(offset1 + size1, offset2 + size2)
        if (high <= low).any():
            return "no_overlap", None, None
        x, y = [a + (b - a) * np.array([0.15, 0.5, 0.85]) for a, b in zip(low, high, strict=True)]
        points = np.array([(col, row) for col in x for row in y])
        return "overlap", points - offset1, points - offset2
    for item in truth["pairs"]:
        if item["images"] == [n1, n2]:
            return item["relation"], item.get("points1"), item.get("points2")
        if item["images"] == [n2, n1]:
            return item["relation"], item.get("points2"), item.get("points1")
    return None, None, None


def _project(points, transform):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ np.asarray(transform).T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pixels = homogeneous[:, :2] / homogeneous[:, 2, None]
    return pixels if np.isfinite(pixels).all() else None


def evaluate_geometry(candidates, photos, work_sizes, truth, tolerance):
    labelled = []
    for candidate in candidates:
        i, j = (value - 1 for value in candidate["images"])
        first, second = photos[i], photos[j]
        n1, n2 = first["filename"], second["filename"]
        relation = None
        max_error = None
        correct = None
        if truth:
            relation, p1, p2 = _truth_points(
                truth, n1, n2, first["oriented_size"], second["oriented_size"]
            )
            transform = candidate["homography"]
            if relation == "no_overlap":
                correct = False
            elif relation == "overlap" and transform is not None:
                p1 = np.asarray(p1) * (np.array(work_sizes[i]) / first["oriented_size"])
                p2 = np.asarray(p2) * (np.array(work_sizes[j]) / second["oriented_size"])
                aligned = _project(p1, transform)
                max_error = (
                    float(np.linalg.norm(aligned - p2, axis=1).max())
                    if aligned is not None
                    else None
                )
                if max_error is not None and not math.isfinite(max_error):
                    max_error = None
                correct = max_error is not None and max_error <= tolerance
        labelled.append(
            {
                **candidate,
                "filename_i": n1,
                "filename_j": n2,
                "truth_relation": relation,
                "geometry_max_error_px": max_error,
                "geometry_correct": correct,
            }
        )
    selected = [row for row in labelled if row["selected"]]
    known = [row for row in selected if row["geometry_correct"] is not None]
    correct_count = sum(row["geometry_correct"] for row in known)
    ratio = correct_count / len(selected) if selected and len(known) == len(selected) else None
    return {
        "truth_kind": truth["kind"] if truth else None,
        "selected_edges": len(selected),
        "required_edges": len(photos) - 1 if photos else None,
        "tree_complete": len(photos) >= 2 and len(selected) == len(photos) - 1,
        "evaluated_selected_edges": len(known),
        "correct_edge_ratio": ratio,
        "correct_required_edge_ratio": correct_count / (len(photos) - 1)
        if ratio is not None
        else None,
        "incorrect_edges": len(known) - correct_count if known else None,
        "unknown_selected_edges": len(selected) - len(known),
        "mean_selected_inlier_ratio": sum(row["inlierRatio"] for row in selected) / len(selected)
        if selected
        else None,
        "mean_selected_inlier_rmse_px": (
            sum(row["rmsePx"] for row in selected) / len(selected)
            if selected and all(row["rmsePx"] is not None for row in selected)
            else None
        ),
        "candidates": labelled,
    }


def evaluate_run(record, photos, truth, tolerance):
    return {
        "order": evaluate_order(
            record.get("spatial_order", record.get("preblend_order")), expected_order(photos)
        ),
        "geometry": evaluate_geometry(
            record.get("candidates", []), photos, record.get("workingSizes", []), truth, tolerance
        ),
    }


def distortion_evidence(record, photos):
    """Report per-image projective shape and edge-scale changes within one output frame."""
    footprints = []
    for photo, size, matrix in zip(
        photos, record.get("projectionSizes", []), record.get("toReference", []), strict=False
    ):
        w, h = size
        corners = np.array([[0.0, 0.0], [w, 0], [w, h], [0, h]])
        mapped = _project(corners, matrix)
        if mapped is None:
            continue
        lengths = np.linalg.norm(np.roll(mapped, -1, axis=0) - mapped, axis=1)
        scales = lengths / [w, h, w, h]
        if not np.isfinite(scales).all():
            continue
        footprints.append(
            {
                "filename": photo["filename"],
                "corners_in_reference_px": mapped.tolist(),
                "edge_scale": scales.tolist(),
                "max_over_min_edge_scale": float(scales.max() / scales.min())
                if scales.min() > 0
                else None,
            }
        )
    return footprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = json.loads((args.run_dir / "experiment.json").read_text(encoding="utf-8"))
    photos = run["photos"]
    config = run["configuration"]["evaluation"]
    truth = (
        load_truth(args.truth, photos, config["minimum_manual_points"])
        if args.truth
        else run["geometry_truth"]
    )
    outcome = [
        {"id": record["id"], **evaluate_run(record, photos, truth, config["geometry_tolerance_px"])}
        for record in run["runs"]
        if record["status"] != "input_rejected"
    ]
    save_json(args.out, {"evaluations": outcome})


if __name__ == "__main__":
    main()
