"""Create labelled, aspect-preserving evidence sheets from an experiment run."""

import argparse
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.check_photos import save_json

CORE = (
    "original__planar",
    "original__cylindrical",
    "improved__planar",
    "improved__cylindrical",
)
COLORS = ("#1265a0", "#07806c", "#bc6031", "#7551a5", "#a53c61", "#657f35")
INK = "#18334b"
MUTED = "#4f6479"
BACKGROUND = "#eff3f8"


def _font(size):
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    return (
        ImageFont.truetype(str(windows), size)
        if windows.is_file()
        else ImageFont.load_default(size=size)
    )


def _text(draw, at, value, size=17, *, color=INK, width=None):
    font = _font(size)
    value = str(value)
    if width:
        while draw.textlength(value, font=font) > width and len(value) > 2:
            value = value[:-2] + "…"
    draw.text(at, value, font=font, fill=color)


def _sheet(width, height, title, source):
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    _text(draw, (24, 11), title, 27, width=width - 48)
    _text(draw, (26, 49), source, 15, color=MUTED, width=width - 52)
    return image, draw


def _save(image, path):
    with path.open("xb") as handle:
        image.save(handle, format="PNG")


def _paste(canvas, source, area):
    x, y, w, h = area
    with Image.open(source) as picture:
        tile = ImageOps.contain(picture.convert("RGB"), (w, h), Image.Resampling.LANCZOS)
    canvas.paste(tile, (x + (w - tile.width) // 2, y + (h - tile.height) // 2))


def _source(experiment):
    return f"{experiment['dataset']} | {experiment['source_kind']}"


def _inputs(root, exp, target):
    photos = exp["photos"]
    cols = min(3, len(photos))
    if not cols:
        return
    image, draw = _sheet(
        1000, 81 + math.ceil(len(photos) / cols) * 245, "1  Input photographs", _source(exp)
    )
    for index, photo in enumerate(photos):
        row, col = divmod(index, cols)
        x, y = 24 + 320 * col, 81 + 245 * row
        _paste(image, root / "working_inputs" / photo["working_file"], (x, y, 310, 195))
        _text(
            draw,
            (x + 4, y + 196),
            f"Input {index + 1} | capture {photo.get('capture_order') or '?'}",
        )
        _text(draw, (x + 4, y + 218), photo["filename"], 15, width=300)
    _save(image, target / "01_inputs.png")


def _projection_card(image, draw, root, run, left, top, width):
    draw.rounded_rectangle(
        (left, top, left + width, top + 314), 10, fill="white", outline="#c6d2df"
    )
    _text(draw, (left + 12, top + 9), run["id"], 18)
    if run["output_generated"]:
        _paste(image, root / run["output"], (left + 10, top + 42, width - 20, 234))
        w, h = run["size"]
        label = f"{run['actual_projection']} | {w} x {h} | {run['seconds']:.2f}s"
        if run["fallback_occurred"]:
            label += " | FALLBACK"
        _text(draw, (left + 12, top + 283), label, 16, width=width - 24)
    else:
        _text(draw, (left + 15, top + 96), "No panorama written", 21, color="#a73026")
        _text(draw, (left + 15, top + 130), run.get("error_code", ""), 17)
        _text(draw, (left + 15, top + 164), run.get("error_message", ""), 15, width=width - 33)
        _text(draw, (left + 15, top + 197), f"Fallback: {run.get('fallback_occurred', False)}", 16)


def _panoramas(root, experiment, target, *, core):
    runs = experiment["runs"]
    if core:
        by_id = {run["id"]: run for run in runs}
        runs = [by_id[identifier] for identifier in CORE if identifier in by_id]
        if not runs:
            return
    number, title = (
        ("02", "Core scoring x projection") if core else ("03", "All configured results")
    )
    image, draw = _sheet(
        1200, 80 + math.ceil(len(runs) / 2) * 331, f"{int(number)}  {title}", _source(experiment)
    )
    for index, run in enumerate(runs):
        row, col = divmod(index, 2)
        _projection_card(image, draw, root, run, 20 + col * 590, 79 + row * 331, 570)
    _save(image, target / f"{number}_{'core' if core else 'all_configurations'}.png")


def _tree_panel(draw, run, count, left, top):
    _text(draw, (left + 12, top + 10), run["id"], 17)
    nodes = [
        (left + 191 + 106 * math.cos(angle), top + 160 + 87 * math.sin(angle))
        for angle in (-math.pi / 2 + i * 2 * math.pi / count for i in range(count))
    ]
    for candidate in sorted(run.get("candidates", []), key=lambda row: row["selected"]):
        i, j = candidate["images"]
        color = "#a02d21" if candidate.get("geometry_correct") is False else COLORS[0]
        if not candidate["selected"]:
            color = "#dec0bf" if candidate["rejection"] else "#b5c2d0"
        draw.line((nodes[i - 1], nodes[j - 1]), fill=color, width=5 if candidate["selected"] else 2)
    for i, (x, y) in enumerate(nodes, 1):
        color = "#ffe392" if i == run.get("reference") else "#d9e9f7"
        draw.ellipse((x - 15, y - 15, x + 15, y + 15), fill=color, outline=INK, width=2)
        _text(draw, (x - 5, y - 10), i, 15)
    _text(
        draw,
        (left + 12, top + 270),
        f"Selected: {sum(c['selected'] for c in run.get('candidates', []))}",
    )


def _trees(experiment, target):
    runs = [run for run in experiment["runs"] if run.get("candidates")]
    if not runs:
        return
    image, draw = _sheet(
        1200,
        76 + math.ceil(len(runs) / 3) * 308,
        "4  Candidate graphs and selected trees",
        _source(experiment)
        + " | thick = selected | red = labelled geometry error | yellow = reference",
    )
    for index, run in enumerate(runs):
        row, col = divmod(index, 3)
        left, top = 20 + col * 394, 75 + row * 308
        draw.rounded_rectangle(
            (left, top, left + 380, top + 294), 10, fill="white", outline="#c6d2df"
        )
        _tree_panel(draw, run, len(experiment["photos"]), left, top)
    _save(image, target / "04_trees.png")


def _comparison(exp, target):
    labels = (
        "Configuration",
        "Actual projection",
        "Output",
        "Order",
        "Geometry",
        "Valid area",
        "Time",
    )
    x = (30, 310, 500, 675, 805, 925, 1050)
    image, draw = _sheet(
        1200, 120 + len(exp["runs"]) * 35, "5  Independent evaluation dimensions", _source(exp)
    )
    for name, offset in zip(labels, x, strict=True):
        _text(draw, (offset, 82), name, 17)
    for index, run in enumerate(exp["runs"]):
        y = 112 + index * 35
        draw.rectangle((22, y - 2, 1177, y + 29), fill="white" if index % 2 else "#e2ebf5")
        metrics = run.get("evaluation", {})
        order = metrics.get("order", {}).get("complete")
        geom = metrics.get("geometry", {}).get("correct_edge_ratio")
        valid = run.get("valid_fraction")
        values = (
            run["id"],
            (run["actual_projection"] or "—") + (" / fallback" if run["fallback_occurred"] else ""),
            "Written" if run["output_generated"] else run.get("error_code", "Failed"),
            "Unlabelled" if order is None else "Correct" if order else "Failed",
            "Unlabelled" if geom is None else f"{geom:.0%}",
            "—" if valid is None else f"{valid:.1%}",
            f"{run['seconds']:.2f} s" if "seconds" in run else "—",
        )
        for col, (value, offset) in enumerate(zip(values, x, strict=True)):
            next_x = x[col + 1] if col + 1 < len(x) else 1175
            _text(draw, (offset, y + 3), value, 15, width=next_x - offset - 7)
    _save(image, target / "05_score_table.png")


def _matches(root, exp, target):
    for run in exp["runs"]:
        folder = root / "runs" / run["id"]
        pairs = sorted(folder.glob("matches_*.jpg"))
        if not pairs:
            continue
        image, draw = _sheet(
            1200, 79 + len(pairs) * 223, f"6  Match evidence | {run['id']}", _source(exp)
        )
        for index, match in enumerate(pairs):
            suffix = match.stem.removeprefix("matches_")
            inliers = folder / f"ransac_{suffix}.jpg"
            y = 78 + index * 223
            for idx, (label, path) in enumerate(
                (("Lowe-filtered SIFT", match), ("RANSAC inliers", inliers))
            ):
                x = 22 + idx * 585
                _text(draw, (x + 5, y + 3), f"{label} | inputs {suffix.replace('_', ' and ')}", 16)
                if path.is_file():
                    _paste(image, path, (x, y + 29, 568, 184))
                else:
                    _text(draw, (x + 5, y + 65), "Preview unavailable", 16, color=MUTED)
        _save(image, target / f"06_matches_{run['id']}.png")


def _footprints(experiment, target):
    runs = [run for run in experiment["runs"] if run.get("footprints")]
    if not runs:
        return
    image, draw = _sheet(
        1200,
        80 + math.ceil(len(runs) / 2) * 282,
        "7  Reference-frame geometry",
        _source(experiment) + " | each panel has its own uniform display scale",
    )
    for index, run in enumerate(runs):
        row, col = divmod(index, 2)
        x, y = 22 + col * 586, 80 + row * 282
        draw.rounded_rectangle((x, y, x + 568, y + 263), 10, fill="white", outline="#c6d2df")
        _text(draw, (x + 12, y + 10), run["id"])
        points = [tuple(p) for item in run["footprints"] for p in item["corners_in_reference_px"]]
        xs, ys = zip(*points, strict=True)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        width, height = max(1.0, right - left), max(1.0, bottom - top)
        scale = min(530 / width, 177 / height)
        center_x = x + 284 - width * scale / 2
        center_y = y + 132 - height * scale / 2
        for i, item in enumerate(run["footprints"]):
            coords = [
                (center_x + (a - left) * scale, center_y + (b - top) * scale)
                for a, b in item["corners_in_reference_px"]
            ]
            draw.line(coords + coords[:1], fill=COLORS[i], width=3)
        _text(
            draw,
            (x + 12, y + 234),
            f"Reference span: {width:.1f} x {height:.1f} px"
            + (" | no panorama" if not run["output_generated"] else ""),
            15,
        )
    _save(image, target / "07_footprints.png")


def _failures(experiment, target):
    runs = [
        run for run in experiment["runs"] if not run["output_generated"] or run["fallback_occurred"]
    ]
    if not runs:
        return
    image, draw = _sheet(
        1200, 85 + 112 * len(runs), "8  Failures and projection fallbacks", _source(experiment)
    )
    for index, run in enumerate(runs):
        y = 77 + index * 112
        draw.rounded_rectangle((23, y, 1177, y + 101), 10, fill="white", outline="#d6b9b7")
        error = (
            run.get("fallback", {})
            if run["output_generated"]
            else {
                "code": run.get("error_code"),
                "message": run.get("error_message"),
            }
        )
        _text(
            draw,
            (40, y + 9),
            f"{run['id']} | {error.get('code')} | {run.get('failure_class', 'fallback')}",
            18,
        )
        _text(draw, (40, y + 38), error.get("message", ""), 16, width=1090)
        _text(draw, (40, y + 66), f"{run['log']} | panorama written: {run['output_generated']}", 15)
    _save(image, target / "08_failures.png")


def generate_figures(root, experiment, target):
    target.mkdir(parents=True)
    _inputs(root, experiment, target)
    _panoramas(root, experiment, target, core=True)
    _panoramas(root, experiment, target, core=False)
    _trees(experiment, target)
    _comparison(experiment, target)
    _matches(root, experiment, target)
    _footprints(experiment, target)
    _failures(experiment, target)
    save_json(
        target / "index.json",
        {
            "dataset": experiment["dataset"],
            "source": experiment["source_kind"],
            "input_order": [row["filename"] for row in experiment["photos"]],
            "captures": {row["filename"]: row.get("capture_order") for row in experiment["photos"]},
            "figures": [path.name for path in sorted(target.glob("*.png"))],
            "configuration_ids": [run["id"] for run in experiment["runs"]],
        },
    )


def make_zoom(root, experiment, spec, output):
    """Compose user-selected corresponding regions using one common display scale."""
    regions = []
    by_id = {run["id"]: run for run in experiment["runs"]}
    for item in spec:
        run = by_id[item["id"]]
        if not run["output_generated"]:
            raise ValueError(f"{item['id']} has no panorama to crop.")
        with Image.open(root / run["output"]) as picture:
            left, top, right, bottom = item["box"]
            if not (0 <= left < right <= picture.width and 0 <= top < bottom <= picture.height):
                raise ValueError(f"Invalid in-bounds crop for {item['id']}.")
            regions.append((item["id"], picture.crop(item["box"]).convert("RGB"), item["box"]))
    if not regions:
        raise ValueError("Choose at least one crop region.")
    image, draw = _sheet(
        1000, 83 + len(regions) * 263, "9  Corresponding local regions", _source(experiment)
    )
    scale = min(min(945 / region.width, 211 / region.height) for _, region, _ in regions)
    for i, (identifier, region, box) in enumerate(regions):
        y = 77 + i * 263
        _text(draw, (25, y + 3), f"{identifier} | {box} | display scale {scale:.3f}", 16)
        size = tuple(max(1, round(n * scale)) for n in region.size)
        image.paste(region.resize(size, Image.Resampling.LANCZOS), (25, y + 31))
    _save(image, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zoom-spec", type=Path)
    args = parser.parse_args()
    run = json.loads((args.run_dir / "experiment.json").read_text(encoding="utf-8"))
    if args.zoom_spec:
        spec = json.loads(args.zoom_spec.read_text(encoding="utf-8-sig"))
        make_zoom(args.run_dir, run, spec, args.out)
    else:
        generate_figures(args.run_dir, run, args.out)


if __name__ == "__main__":
    main()
