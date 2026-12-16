"""Run both scoring modes on bundled demos and controlled correspondence graphs."""

import argparse
import csv
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from panorama_stitching import pipeline
from scripts.confidence_cases import IMAGE_SHAPE, synthetic_cases
from scripts.run_upstream_windows import adapt_opencv_paths

FIELDS = (
    "source",
    "dataset",
    "scoring",
    "image_i",
    "image_j",
    "file_i",
    "file_j",
    "goodMatches",
    "inliers",
    "inlierRatio",
    "coverage1",
    "coverage2",
    "coverage",
    "rmsePx",
    "originalWeight",
    "improvedWeight",
    "selected",
    "rejection",
    "known_correct",
)
MODES = ("original", "improved")


def _demo_result(dataset, scoring, out):
    paths = pipeline.example_paths(dataset)
    folder = out / "panoramas" / scoring / dataset
    result = pipeline.stitch_set(paths, folder, scoring=scoring)
    metrics = result["metrics"]
    panorama = folder / result["files"]["panorama"]
    with Image.open(panorama) as picture:
        picture.load()
        assert picture.size == (metrics["panoramaWidth"], metrics["panoramaHeight"])
    summary = {
        "edges": result["files"]["pairs"],
        "reference": metrics["reference"],
        "order": metrics["order"],
        "projection": metrics["projection"],
        "focalPx": metrics["focalPx"],
        "inputScale": metrics["inputScale"],
        "panoramaSize": [metrics["panoramaWidth"], metrics["panoramaHeight"]],
        "panoramaSha256": hashlib.sha256(panorama.read_bytes()).hexdigest(),
    }
    return [path.name for path in paths], summary, metrics["candidatePairs"]


def _synthetic_result(candidates, scoring):
    count = 3
    tree = pipeline._maximum_spanning_tree(count, candidates, scoring)
    pipeline._require_connected(count, tree)
    reference = pipeline._tree_centre(count, pipeline._tree_adjacency(count, tree))
    tree.sort(key=lambda edge: pipeline._edge_sort_key(edge, "original"))
    transforms, _ = pipeline._compose_to_reference(count, tree, reference)
    order = pipeline._left_to_right([np.empty(IMAGE_SHAPE)] * count, transforms)
    summary = {
        "edges": sorted([edge["i"] + 1, edge["j"] + 1] for edge in tree),
        "reference": reference + 1,
        "order": order,
        "correctEdges": sum(edge["correct"] for edge in tree),
    }
    return (
        [f"image_{i}" for i in range(1, 4)],
        summary,
        pipeline._pair_diagnostics(candidates, tree, scoring),
    )


def _graph(path, dataset, inputs, modes):
    image = Image.new("RGB", (940, 470), "#f5f7fa")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=24)
    body = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    draw.text((25, 16), dataset.replace("_", " "), font=title, fill="#102030")

    for panel, (scoring, (summary, candidates)) in enumerate(modes.items()):
        left = 20 + panel * 460
        draw.rounded_rectangle((left, 54, left + 440, 407), 12, fill="white", outline="#d1dae7")
        draw.text((left + 18, 67), scoring.capitalize(), font=body, fill="#102030")
        colour = "#174f9e" if scoring == "original" else "#067c5e"
        nodes = [
            (
                left + 220 + 128 * math.cos(angle),
                229 + 111 * math.sin(angle),
            )
            for angle in (-math.pi / 2 + n * 2 * math.pi / len(inputs) for n in range(len(inputs)))
        ]
        for pair in sorted(candidates, key=lambda pair: pair["selected"]):
            i, j = pair["images"]
            stroke = "#d3a0a0" if pair["rejection"] else "#b9c6d5"
            draw.line(
                (nodes[i - 1], nodes[j - 1]),
                fill=colour if pair["selected"] else stroke,
                width=6 if pair["selected"] else 2 if pair["rejection"] is None else 1,
            )
        for number, (x, y) in enumerate(nodes, start=1):
            fill = "#ffe5a3" if number == summary["reference"] else "#edf3fb"
            draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill=fill, outline="#304762", width=2)
            draw.text((x, y), str(number), font=body, fill="#102030", anchor="mm")
        order = " > ".join(map(str, summary["order"]))
        draw.text(
            (left + 18, 375),
            f"Reference {summary['reference']}   |   Order {order}",
            font=small,
            fill="#304762",
        )

    draw.text(
        (25, 425),
        "Thick = selected   Grey = eligible   Pink = rejected   Yellow node = reference",
        font=small,
        fill="#304762",
    )
    draw.text(
        (25, 446),
        "Nodes are input indices. Positions show graph layout.",
        font=small,
        fill="#304762",
    )
    image.save(path)


def _compare(dataset, source, run, out, writer, truth=None):
    modes = {}
    preselection = None
    for scoring in MODES:
        logging.info("=== %s / %s / %s ===", source, dataset, scoring)
        inputs, summary, candidates = run(scoring)
        assert len(candidates) == math.comb(len(inputs), 2)
        assert len(summary["edges"]) == len(inputs) - 1
        unselected = [
            {k: v for k, v in candidate.items() if k != "selected"} for candidate in candidates
        ]
        if preselection is None:
            preselection = unselected
        else:
            assert unselected == preselection, f"{dataset}: pair statistics changed across modes"

        for candidate in candidates:
            i, j = candidate["images"]
            writer.writerow(
                {
                    "source": source,
                    "dataset": dataset,
                    "scoring": scoring,
                    "image_i": i,
                    "image_j": j,
                    "file_i": inputs[i - 1],
                    "file_j": inputs[j - 1],
                    "known_correct": None if truth is None else truth[i, j],
                    **{k: v for k, v in candidate.items() if k != "images"},
                }
            )
        logging.info("Selection %s", summary)
        modes[scoring] = summary, candidates

    original, improved = (modes[mode][0] for mode in MODES)
    _graph(out / "graphs" / f"{dataset}.png", dataset, inputs, modes)
    return {
        "inputs": inputs,
        "original": original,
        "improved": improved,
        "changed": {
            field: original[field] != improved[field] for field in ("edges", "reference", "order")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for all results.")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "graphs").mkdir()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary = {"demos": {}, "synthetic": {}}
    with (
        (args.out / "edge_scores.csv").open("x", encoding="utf-8-sig", newline="") as handle,
        adapt_opencv_paths(),
    ):
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for example in pipeline.EXAMPLES:
            dataset = example["id"]

            def run_demo(scoring, dataset=dataset):
                return _demo_result(dataset, scoring, args.out)

            summary["demos"][dataset] = _compare(dataset, "demo", run_demo, args.out, writer)
        for dataset, candidates in synthetic_cases().items():
            truth = {(edge["i"] + 1, edge["j"] + 1): edge["correct"] for edge in candidates}

            def run_synthetic(scoring, candidates=candidates):
                return _synthetic_result(candidates, scoring)

            summary["synthetic"][dataset] = _compare(
                dataset, "synthetic", run_synthetic, args.out, writer, truth=truth
            )
    with (args.out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
