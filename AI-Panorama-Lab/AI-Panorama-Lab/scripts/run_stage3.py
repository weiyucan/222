"""Run the controlled comparison and export one CSV row per trial or candidate."""

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import time
from collections import defaultdict
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from panorama_stitching import PanoramaError, coverage, pipeline
from panorama_stitching.features import detect_features
from scripts.confidence_cases import IMAGE_SHAPE, synthetic_cases
from scripts.run_upstream_windows import adapt_opencv_paths
from scripts.stage3_scenes import (
    CROP_HEIGHT,
    CROP_WIDTH,
    OVERLAPS,
    PERMUTATION_SEEDS,
    SEEDS,
    TEXTURES,
    bundled_scenes,
    crop_scene,
    input_orders,
    rotating_scene,
)

LOG = logging.getLogger(__name__)
MAX_SIDE = 800
SEED = 0
TAUS = (1, 2, 3, 5, 8)
MODES = ("original", "improved", *coverage.MODES)
ABLATION = ("original", "n_r", "n_r_c", "n_r_e", "improved", *coverage.MODES)
GEOMETRY_TOLERANCE = 5


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def _tree_pairs(pairs, order):
    return sorted(tuple(sorted((order[i] + 1, order[j] + 1))) for i, j in pairs)


def _map_order(indices, order):
    return tuple(order[index - 1] + 1 for index in indices)


def _correct_order(indices):
    forward = tuple(range(1, len(indices) + 1))
    return indices in (forward, forward[::-1])


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _FallbackCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.message = ""
        self.candidates = []

    def emit(self, record):
        if record.getMessage().startswith("Cylindrical projection failed ("):
            self.message = record.getMessage()
        elif record.msg == "Candidate %d+%d [%s]: %s":
            self.candidates.append(record.args[-1])


@contextmanager
def _fallback_log():
    capture = _FallbackCapture()
    logger = logging.getLogger(pipeline.__name__)
    logger.addHandler(capture)
    try:
        yield capture
    finally:
        logger.removeHandler(capture)


def _factorial(out, scenes, rows):
    definitions = (
        ("A", "original", "planar"),
        ("B", "original", "cylindrical"),
        ("C", "improved", "planar"),
        ("D", "improved", "cylindrical"),
    )
    for scene, paths in scenes.items():
        for p, order in enumerate(input_orders(len(paths))):
            files = [paths[i] for i in order]
            folder = out / "panoramas" / scene / f"p{p}"
            for group, mode, projection in definitions:
                row = {
                    "scene": scene,
                    "permutation": p,
                    "inputs": _json(_map_order(range(1, len(order) + 1), order)),
                    "group": group,
                    "scoring": mode,
                    "requested_projection": projection,
                    "max_side": MAX_SIDE,
                    "rng_seed": SEED,
                    "success": 0,
                    "native_projection_success": 0,
                }
                LOG.info("Factorial %s p%d %s (%s, %s)", scene, p, group, mode, projection)
                cv2.setRNGSeed(SEED)
                with _fallback_log() as capture:
                    start = time.perf_counter()
                    try:
                        result = pipeline.stitch_set(
                            files,
                            folder / group,
                            max_side=MAX_SIDE,
                            projection=projection,
                            scoring=mode,
                        )
                    except (PanoramaError, cv2.error, np.linalg.LinAlgError) as error:
                        row["error_code"] = getattr(error, "code", type(error).__name__)
                        row["error"] = str(error)
                        selected = [
                            {"i": pair["images"][0] - 1, "j": pair["images"][1] - 1}
                            for pair in capture.candidates
                            if pair["selected"]
                        ]
                        row["edges"] = _json(
                            _tree_pairs([(edge["i"], edge["j"]) for edge in selected], order)
                        )
                        if len(selected) == len(order) - 1:
                            adjacency = pipeline._tree_adjacency(len(order), selected)
                            row["reference"] = (
                                order[pipeline._tree_centre(len(order), adjacency)] + 1
                            )
                        LOG.exception("Factorial failed %s p%d %s", scene, p, group)
                    else:
                        metrics = result["metrics"]
                        pairs = [(i - 1, j - 1) for i, j in result["files"]["pairs"]]
                        indices = _map_order(metrics["order"], order)
                        path = folder / group / result["files"]["panorama"]
                        row.update(
                            success=1,
                            native_projection_success=int(metrics["projection"] == projection),
                            actual_projection=metrics["projection"],
                            fallback_code=metrics["projectionFallbackCode"],
                            edges=_json(_tree_pairs(pairs, order)),
                            reference=order[metrics["reference"] - 1] + 1,
                            spatial_order=_json(indices),
                            sort_correct=int(_correct_order(indices)),
                            width=metrics["panoramaWidth"],
                            height=metrics["panoramaHeight"],
                            focal_px=metrics["focalPx"],
                            scale=metrics["inputScale"],
                            panorama=path.relative_to(out).as_posix(),
                            sha256=_sha(path),
                        )
                    for candidate in capture.candidates:
                        i, j = candidate["images"]
                        rows["candidate_edges"].append(
                            {
                                "source": "factorial",
                                "scene": scene,
                                "permutation": p,
                                "group": group,
                                "image_i": order[i - 1] + 1,
                                "image_j": order[j - 1] + 1,
                                **candidate,
                            }
                        )
                    row["fallback"] = int(bool(capture.message))
                    row["fallback_message"] = capture.message
                    row["seconds"] = round(time.perf_counter() - start, 6)
                rows["factorial_comparison"].append(row)


def _known_geometry(edge, order, starts):
    a, b = order[edge["i"]], order[edge["j"]]
    delta = starts[b] - starts[a]
    if abs(delta) >= CROP_WIDTH:
        return False, None
    if edge["rejection"] is not None:
        return True, None
    left, right = max(0, delta), min(CROP_WIDTH, CROP_WIDTH + delta)
    x = left + (right - left) * np.linspace(0.15, 0.85, 3)
    samples = np.float64(
        [(col, row) for col in x for row in (35, CROP_HEIGHT / 2, CROP_HEIGHT - 35)]
    )
    mapped = cv2.perspectiveTransform(samples[:, None, :], edge["H"]).reshape(-1, 2)
    error = float(np.linalg.norm(mapped - (samples - [delta, 0]), axis=1).max())
    return True, error


def _add_weights(edges):
    for edge in edges:
        stats = edge["stats"]
        support = stats.inliers
        e = stats.rmse_px
        # The three log variants separate the compression of N from the added factors.
        ratio = stats.inlier_ratio
        error_factor = math.exp(-e / 3) if e is not None else 0.0
        partial = math.log1p(support) * ratio
        edge["experimentalWeights"] = {
            "n_r": support * ratio,
            "n_r_c": support * ratio * stats.coverage,
            "n_r_e": support * ratio * error_factor,
            "log_n_r": partial,
            "log_n_r_c": partial * stats.coverage,
            "log_n_r_e": partial * error_factor,
            **{
                f"tau_{tau}": partial
                * stats.coverage
                * (math.exp(-e / tau) if e is not None else 0.0)
                for tau in TAUS
            },
        }


def _graph_result(edges, images, order, mode):
    eligible = [edge for edge in edges if edge["rejection"] is None]
    tree = pipeline._maximum_spanning_tree(len(order), eligible, mode)
    selected = [(edge["i"], edge["j"]) for edge in tree]
    pairs = _tree_pairs(selected, order)
    total = len(order) - 1
    correct = sum(edge["correct"] for edge in tree)
    connected = len(tree) == total
    ref = ""
    indices = ()
    if connected:
        ref_index = pipeline._tree_centre(len(order), pipeline._tree_adjacency(len(order), tree))
        tree.sort(key=lambda edge: pipeline._edge_sort_key(edge, "original"))
        transforms, _ = pipeline._compose_to_reference(len(order), tree, ref_index)
        indices = _map_order(pipeline._left_to_right(images, transforms), order)
        ref = order[ref_index] + 1
    known = [edge for edge in edges if edge["true_overlap"]]
    return {
        "scoring": mode,
        "connected": int(connected),
        "sort_correct": int(connected and _correct_order(indices)),
        "all_tree_correct": int(connected and correct == total),
        "correct_edges": correct,
        "selected_edges": len(tree),
        "needed_edges": total,
        "true_links": len(known),
        "true_links_selected": correct / len(known),
        "tree_edge_accuracy": correct / total,
        "selected_edge_precision": correct / len(tree) if tree else None,
        "wrong_edges": len(tree) - correct,
        "reference": ref,
        "edges": _json(pairs),
        "spatial_order": _json(indices),
    }


def _edge_rows(edges, metadata, order, keypoints):
    for edge in edges:
        stats = edge["stats"]
        e = stats.rmse_px
        i, j = edge["i"], edge["j"]
        yield {
            **metadata,
            "image_i": order[i] + 1,
            "image_j": order[j] + 1,
            "sift_i": None if keypoints is None else len(keypoints[i]),
            "sift_j": None if keypoints is None else len(keypoints[j]),
            "flann_queries": None if keypoints is None else len(keypoints[i]),
            "lowe_matches": stats.good_matches,
            "support": stats.inliers,
            "ratio": stats.inlier_ratio,
            "coverage1": stats.coverage1,
            "coverage2": stats.coverage2,
            "coverage": stats.coverage,
            "rmse_px": e,
            "log_support": math.log1p(stats.inliers),
            "error_factor_tau3": None if e is None else math.exp(-e / 3),
            "original_weight": stats.inliers,
            "improved_weight": stats.weight,
            "overlap_grid": edge.get("alternativeCoverage", {}).get("overlap_grid", (None,) * 3)[2],
            "spatial_entropy": edge.get("alternativeCoverage", {}).get(
                "spatial_entropy", (None,) * 3
            )[2],
            **{f"weight_{mode}": pipeline._edge_weight(edge, mode) for mode in coverage.MODES},
            "geometry_error_px": edge.get("geometry_error"),
            "true_overlap": int(edge["true_overlap"]),
            "correct_model": int(edge["correct"]),
            "rejection": edge["rejection"],
        }


def _assess_graph(edges, images, order, meta, keypoints, rows):
    _add_weights(edges)
    strategies = (*ABLATION, "log_n_r", "log_n_r_c", "log_n_r_e")
    results = {mode: _graph_result(edges, images, order, mode) for mode in strategies}
    selected_pairs = {mode: set(map(tuple, json.loads(results[mode]["edges"]))) for mode in MODES}
    for row in _edge_rows(edges, meta, order, keypoints):
        pair = tuple(sorted((row["image_i"], row["image_j"])))
        row.update({f"selected_{mode}": int(pair in selected_pairs[mode]) for mode in MODES})
        rows["candidate_edges"].append(row)
    for mode in strategies:
        rows["ablation"].append({**meta, **results[mode]})
    for tau in TAUS:
        result = _graph_result(edges, images, order, f"tau_{tau}")
        rows["parameter_sensitivity"].append({**meta, **result, "tau_px": tau})
        if tau == 3:
            assert all(
                result[key] == results["improved"][key] for key in result if key != "scoring"
            )
    return results


def _crop_studies(crops, rows):
    for (overlap, texture, seed), (name, paths, starts) in crops.items():
        ordered_images = [pipeline.read_image(path) for path in paths]
        cv2.setRNGSeed(SEED)
        features = [detect_features(image)[:2] for image in ordered_images]
        baseline = {}
        LOG.info("Graph sweep %s", name)
        for p, order in enumerate(input_orders(len(paths))):
            images = [ordered_images[i] for i in order]
            points, descriptors = zip(*(features[i] for i in order), strict=True)
            edges = pipeline._evaluate_pairs(
                images, points, descriptors, lambda _: None, coverage_modes=coverage.MODES
            )
            for edge in edges:
                truth, error = _known_geometry(edge, order, starts)
                edge.update(
                    true_overlap=truth,
                    geometry_error=error,
                    correct=error is not None and error <= GEOMETRY_TOLERANCE,
                )
            meta = {
                "source": "crops",
                "scene": name,
                "overlap_pct": overlap,
                "texture": texture,
                "seed": seed,
                "permutation": p,
                "inputs": _json([i + 1 for i in order]),
            }
            results = _assess_graph(edges, images, order, meta, points, rows)
            for mode in MODES:
                result = {**meta, **results[mode]}
                if texture in ("natural", "high"):
                    rows["overlap_sweep"].append(result)
                if overlap == 30:
                    rows["texture_sweep"].append(result)
                if p == 0:
                    baseline[mode] = result
                rows["permutation_stability"].append(_stability(result, baseline[mode]))


def _stability(current, baseline):
    edges, base_edges = (set(map(tuple, json.loads(row["edges"]))) for row in (current, baseline))
    order, base_order = (json.loads(row["spatial_order"]) for row in (current, baseline))
    union = edges | base_edges
    both_connected = current.get("connected", current.get("success")) and baseline.get(
        "connected", baseline.get("success")
    )
    return {
        **current,
        "tree_jaccard": len(edges & base_edges) / len(union) if union else None,
        "tree_exact": int(bool(both_connected and edges == base_edges)),
        "order_consistent": int(bool(both_connected and order in (base_order, base_order[::-1]))),
        "reference_consistent": int(
            bool(both_connected and current.get("reference") == baseline.get("reference"))
        ),
    }


def _controlled_cases(rows):
    for name, edges in synthetic_cases().items():
        for edge in edges:
            edge["true_overlap"] = edge["correct"]
            source, target = edge["inlierPoints"]
            edge["alternativeCoverage"] = {
                mode: coverage.measure_coverage(
                    mode, source, target, edge["H"], IMAGE_SHAPE, IMAGE_SHAPE
                )
                for mode in coverage.MODES
            }
        meta = {"source": "controlled", "scene": name, "permutation": 0, "inputs": "[1,2,3]"}
        _assess_graph(edges, [np.empty(IMAGE_SHAPE)] * 3, (0, 1, 2), meta, None, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new output directory.")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8")],
    )
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    rows = defaultdict(list)
    with adapt_opencv_paths():
        scenes = bundled_scenes()
        scenes = {name: scenes[name] for name in ("balcony", "clock")}
        inputs = out / "inputs"
        scenes["rotating_sweep"] = rotating_scene(inputs)
        configurations = [
            (overlap, texture) for overlap, texture in product(OVERLAPS, ("natural", "high"))
        ]
        configurations.extend((30, texture) for texture in ("low", "medium"))
        crops = {
            (overlap, texture, seed): crop_scene(inputs, overlap, texture, seed)
            for (overlap, texture), seed in product(configurations, SEEDS)
        }
        for overlap in (15, 30):
            name, paths, _ = crops[overlap, "natural", SEEDS[0]]
            scenes[name] = paths
        manifest = {**{name: paths for name, paths, _ in crops.values()}, **scenes}
        config = {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "opencv_rng_seed": SEED,
            "crop_seeds": SEEDS,
            "permutation_seeds": PERMUTATION_SEEDS,
            "overlaps": OVERLAPS,
            "texture_amplitudes": TEXTURES,
            "tau_px": TAUS,
            "max_side_factorial": MAX_SIDE,
            "crop_size": [CROP_WIDTH, CROP_HEIGHT],
            "geometry_max_error_px": GEOMETRY_TOLERANCE,
            "permutations_by_count": {n: input_orders(n) for n in (2, 4, 6)},
            "inputs": {
                name: [{"file": path.as_posix(), "sha256": _sha(path)} for path in paths]
                for name, paths in manifest.items()
            },
        }
        (out / "parameters.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        _factorial(out, scenes, rows)
        baselines = {}
        for row in rows["factorial_comparison"]:
            key = row["scene"], row["group"]
            if row["permutation"] == 0:
                baselines[key] = row
            prepared = {
                **row,
                "source": "factorial",
                "edges": row.get("edges", "[]"),
                "spatial_order": row.get("spatial_order", "[]"),
            }
            base = baselines[key]
            rows["permutation_stability"].append(
                _stability(
                    prepared,
                    {
                        **base,
                        "edges": base.get("edges", "[]"),
                        "spatial_order": base.get("spatial_order", "[]"),
                    },
                )
            )
        _crop_studies(crops, rows)
        _controlled_cases(rows)
    for file, records in rows.items():
        _csv(out / f"{file}.csv", records)
    LOG.info("Finished %s", {name: len(records) for name, records in rows.items()})


if __name__ == "__main__":
    main()
