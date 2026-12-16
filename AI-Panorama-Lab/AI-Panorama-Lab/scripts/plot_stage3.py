"""Render stage 3 figures from the exported per-trial CSV records."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from PIL import Image, ImageDraw, ImageFont

PALETTE = ("#2171b5", "#c34d35", "#138568", "#8052aa", "#9a6b18", "#375e72", "#687727")
MODE_LABELS = {
    "original": "Original",
    "improved": "Full-image grid",
    "overlap_grid": "Overlap grid",
    "spatial_entropy": "Spatial entropy",
    "n_r": "N * R",
    "n_r_c": "N * R * C",
    "n_r_e": "N * R * error",
}
MODES = tuple(MODE_LABELS)[:4]
ABLATION = ("original", "n_r", "n_r_c", "n_r_e", "improved", "overlap_grid", "spatial_entropy")
TICKS = (0, 25, 50, 75, 100)


def _rows(root, name):
    with (root / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _values(rows, field):
    return [float(row[field]) for row in rows if row.get(field, "") != ""]


def _mean(rows, field):
    values = _values(rows, field)
    return mean(values) if values else None


def _filtered(rows, **conditions):
    return [row for row in rows if all(row[key] == str(value) for key, value in conditions.items())]


def _series(rows, modes, bins, bin_key, field, mode_key="scoring"):
    return {
        MODE_LABELS.get(mode, mode): [
            _mean(_filtered(rows, **{bin_key: key, mode_key: mode}), field) for key in bins
        ]
        for mode in modes
    }


def _chart(path, title, subtitle, panels, *, bars=False):
    image = Image.new("RGB", (1280, 550), "#f6f8fb")
    draw = ImageDraw.Draw(image)
    big = ImageFont.load_default(size=29)
    normal = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    ink = "#21354a"
    draw.text((26, 18), title, font=big, fill=ink)
    draw.text((26, 54), subtitle, font=normal, fill="#53647a")
    span = 1216 / len(panels)
    legend = {}
    for index, (heading, labels, series) in enumerate(panels):
        left, top = round(28 + span * index), 91
        right = round(left + span - 17)
        draw.rounded_rectangle((left, top, right, 457), 14, fill="white", outline="#d2dce9")
        draw.text((left + 18, top + 12), heading, font=normal, fill=ink)
        x0, x1 = left + 55, right - 22
        y0, y1 = 145, 411
        step = (x1 - x0) / len(labels)
        centers = [x0 + (i + 0.5) * step for i in range(len(labels))]
        for tick in TICKS:
            y = y1 - tick / 100 * (y1 - y0)
            draw.line((x0, y, x1, y), fill="#dce4ee")
            draw.text((x0 - 7, y), f"{tick}%", anchor="rm", font=small, fill="#53647a")
        for x, label in zip(centers, labels, strict=True):
            draw.text((x, y1 + 13), label, anchor="mt", font=small, fill=ink)
        for j, (name, values) in enumerate(series.items()):
            colour = PALETTE[j]
            legend[name] = colour
            if bars:
                width = step * 0.77 / len(series)
                for x, value in zip(centers, values, strict=True):
                    if value is None:
                        continue
                    x += (j - (len(series) - 1) / 2) * width
                    height = max(2, value * (y1 - y0))
                    draw.rectangle(
                        (x - width * 0.44, y1 - height, x + width * 0.44, y1), fill=colour
                    )
            else:
                # Offset series by a few pixels so tied results remain visible.
                coords = [
                    (x + (j - (len(series) - 1) / 2) * 3, y1 - val * (y1 - y0))
                    if val is not None
                    else None
                    for x, val in zip(centers, values, strict=True)
                ]
                for first, second in zip(coords, coords[1:], strict=False):
                    if first is not None and second is not None:
                        draw.line((first, second), fill=colour, width=2)
                for point in (item for item in coords if item is not None):
                    x, y = point
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colour, outline="white")
    x, y = 29, 489
    for name, colour in legend.items():
        width = draw.textlength(name, font=small) + 62
        if x + width > image.width - 20:
            x, y = 29, y + 25
        draw.line((x, y + 8, x + 21, y + 8), fill=colour, width=4)
        draw.text((x + 27, y), name, font=small, fill=ink)
        x += width
    image.save(path)


def _factorial(out, rows):
    scenes = list(dict.fromkeys(row["scene"] for row in rows))
    labels = ["Balcony", "Clock", "Synthetic yaw", "15% strip", "30% strip"]
    groups = ("A", "B", "C", "D")
    _chart(
        out / "factorial_comparison.png",
        "Scoring x projection",
        "A original/planar   B original/cylinder   C improved/planar   D improved/cylinder",
        [
            (header, labels, _series(rows, groups, scenes, "scene", field, "group"))
            for header, field in (
                ("Panorama written", "success"),
                ("Requested projection used", "native_projection_success"),
            )
        ],
        bars=True,
    )


def _coverage_strata(rows):
    return {
        "Normal": [
            row for row in rows if row["texture"] == "natural" and int(row["overlap_pct"]) >= 20
        ],
        "Narrow": [
            row for row in rows if row["texture"] == "natural" and int(row["overlap_pct"]) < 20
        ],
        "Repeated": [row for row in rows if row["texture"] == "high"],
    }


def _stratified(strata, modes, field):
    return {
        MODE_LABELS.get(mode, mode): [
            _mean(_filtered(rows, scoring=mode), field) for rows in strata.values()
        ]
        for mode in modes
    }


def _summary(data, out):
    overlap = data["overlap_sweep"]
    texture = data["texture_sweep"]
    crops = [row for row in data["ablation"] if row["source"] == "crops"]
    params = [row for row in data["parameter_sensitivity"] if row["source"] == "crops"]
    stability = [
        row
        for row in data["permutation_stability"]
        if row["source"] == "crops" and row["permutation"] != "0"
    ]
    strata = _coverage_strata(crops)
    overlaps = (10, 15, 20, 30, 40, 50)
    levels = ("natural", "low", "medium", "high")
    measures = (
        "sort_correct",
        "all_tree_correct",
        "tree_edge_accuracy",
        "connected",
        "wrong_edges",
    )

    def rates(rows, fields=measures):
        return {"trials": len(rows), **{field: _mean(rows, field) for field in fields}}

    def per_mode(rows, modes=MODES):
        return {mode: rates(_filtered(rows, scoring=mode)) for mode in modes}

    factorial = data["factorial_comparison"]
    report = {
        "factorial": {
            scene: {
                group: {
                    **rates(subset, ("success", "native_projection_success", "fallback")),
                    "median_seconds": median(_values(subset, "seconds")),
                    "identity": _filtered(subset, permutation=0)[0],
                }
                for group in ("A", "B", "C", "D")
                if (subset := _filtered(factorial, scene=scene, group=group))
            }
            for scene in dict.fromkeys(row["scene"] for row in factorial)
        },
        "overlap": {
            texture: {
                str(value): per_mode(_filtered(overlap, texture=texture, overlap_pct=value))
                for value in overlaps
            }
            for texture in ("natural", "high")
        },
        "texture": {level: per_mode(_filtered(texture, texture=level)) for level in levels},
        "coverage": {label: per_mode(rows) for label, rows in strata.items()},
        "ablation": {
            label: per_mode(rows, (*ABLATION, "log_n_r", "log_n_r_c", "log_n_r_e"))
            for label, rows in strata.items()
        },
        "tau": {
            label: {str(tau): rates(_filtered(rows, tau_px=tau)) for tau in (1, 2, 3, 5, 8)}
            for label, rows in _coverage_strata(params).items()
        },
        "stability": {
            mode: rates(
                _filtered(stability, scoring=mode),
                ("tree_jaccard", "tree_exact", "order_consistent", "reference_consistent"),
            )
            for mode in MODES
        },
    }
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    target = args.out
    target.mkdir(parents=True, exist_ok=False)
    names = (
        "factorial_comparison",
        "overlap_sweep",
        "texture_sweep",
        "ablation",
        "parameter_sensitivity",
        "permutation_stability",
    )
    data = {name: _rows(args.data, name) for name in names}
    _factorial(target, data["factorial_comparison"])
    overlaps = (10, 15, 20, 30, 40, 50)
    _chart(
        target / "overlap_accuracy.png",
        "Ordering accuracy vs. true overlap",
        "Synthetic crops | forward or reverse accepted | disconnections count as failures",
        [
            (
                label,
                [str(o) + "%" for o in overlaps],
                _series(
                    _filtered(data["overlap_sweep"], texture=texture),
                    MODES,
                    overlaps,
                    "overlap_pct",
                    "sort_correct",
                ),
            )
            for label, texture in (("Non-periodic texture", "natural"), ("High repetition", "high"))
        ],
    )
    levels = ("natural", "low", "medium", "high")
    _chart(
        target / "texture_robustness.png",
        "Robustness to periodic texture",
        "30% true overlap | 5 fixed image seeds and all fixed permutations per level",
        [
            (
                label,
                [x.title() for x in levels],
                _series(data["texture_sweep"], MODES, levels, "texture", field),
            )
            for label, field in (
                ("Entire tree geometrically correct", "all_tree_correct"),
                ("Forward/reverse order correct", "sort_correct"),
            )
        ],
    )
    crops = [row for row in data["ablation"] if row["source"] == "crops"]
    strata = _coverage_strata(crops)
    _chart(
        target / "coverage_comparison.png",
        "Bilateral coverage methods",
        "Normal: non-periodic >=20% | narrow: non-periodic <20% | repeated: high repetition",
        [
            (label, list(strata), _stratified(strata, MODES[1:], field))
            for label, field in (
                ("Correct links / required tree edges", "tree_edge_accuracy"),
                ("Correct order", "sort_correct"),
            )
        ],
        bars=True,
    )
    _chart(
        target / "ablation_comparison.png",
        "Confidence factor ablation",
        "Error term uses tau = 3 px | full-image grid uses log1p(N) | synthetic crop trials",
        [
            (label, list(strata), _stratified(strata, ABLATION, field))
            for label, field in (
                ("Entire tree geometrically correct", "all_tree_correct"),
                ("Correct order", "sort_correct"),
            )
        ],
        bars=True,
    )
    taus = (1, 2, 3, 5, 8)
    params = [row for row in data["parameter_sensitivity"] if row["source"] == "crops"]
    _chart(
        target / "tau_sensitivity.png",
        "Sensitivity to reprojection penalty",
        "Full-image grid | separate tree for each tau | pixels in matching coordinates",
        [
            (
                label,
                [f"{t} px" for t in taus],
                {
                    name: [_mean(_filtered(rows, tau_px=t), field) for t in taus]
                    for name, rows in _coverage_strata(params).items()
                },
            )
            for label, field in (
                ("Entire tree geometrically correct", "all_tree_correct"),
                ("Correct order", "sort_correct"),
            )
        ],
    )
    stability = [row for row in data["permutation_stability"] if row["source"] == "crops"]
    permutations = sorted({row["permutation"] for row in stability} - {"0"})
    _chart(
        target / "tree_stability.png",
        "Stability under shuffled input",
        "The same image IDs are compared with capture-order input (p0) | all crop scenarios",
        [
            (
                label,
                [f"p{p}" for p in permutations],
                _series(stability, MODES, permutations, "permutation", field),
            )
            for label, field in (
                ("Exact undirected tree agreement", "tree_exact"),
                ("Order agreement up to reversal", "order_consistent"),
            )
        ],
        bars=True,
    )
    _summary(data, args.data)


if __name__ == "__main__":
    main()
