"""Check JPG/JPEG/PNG inputs and write an optional, EXIF-oriented PNG copy."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from panorama_stitching import PanoramaError, pipeline
from panorama_stitching.features import detect_features

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/experiment.json"
FORMATS = {".jpg", ".jpeg", ".png"}
HEIF = {".heic", ".heif", ".hif"}
FIELDS = (
    "filename",
    "dataset",
    "camera_model",
    "capture_order",
    "resolution",
    "estimated_overlap_pct",
    "direction",
    "scene",
    "notes",
)


def save_json(path, content):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def save_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def photo_paths(directory):
    if not directory.is_dir():
        raise PanoramaError(f"Input directory does not exist: {directory}", code="file_missing")
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in FORMATS | HEIF
        ),
        key=lambda path: (path.name.casefold(), path.name),
    )


def _manifest(directory, manifest):
    inventory = {path.name: path for path in photo_paths(directory)}
    if manifest is None:
        entries = [{"filename": name} for name in inventory]
    else:
        if not manifest.is_file():
            raise PanoramaError(f"Metadata file does not exist: {manifest}", code="file_missing")
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "filename" not in (reader.fieldnames or ()):
                raise PanoramaError(
                    "Metadata CSV requires a filename column.", code="metadata_invalid"
                )
            entries = [{key: (row.get(key) or "").strip() for key in FIELDS} for row in reader]
        names = [row["filename"] for row in entries]
        if any(not name or Path(name).name != name or name in (".", "..") for name in names):
            raise PanoramaError(
                "CSV filenames must be non-empty basenames.", code="metadata_invalid"
            )
        if len({name.casefold() for name in names}) != len(names):
            raise PanoramaError("Duplicate CSV image filenames.", code="metadata_invalid")
        missing = [name for name in names if name not in inventory]
        if missing:
            raise PanoramaError(
                f"CSV image files missing or unsupported: {missing}", code="file_missing"
            )
        extra = sorted(set(inventory) - set(names))
        if extra:
            raise PanoramaError(f"Input images absent from CSV: {extra}", code="metadata_invalid")
    if not pipeline.MIN_IMAGES <= len(entries) <= pipeline.MAX_IMAGES:
        code = "too_few_images" if len(entries) < pipeline.MIN_IMAGES else "too_many_images"
        raise PanoramaError(
            f"Expected 2–6 supported input images, found {len(entries)}.", code=code
        )
    try:
        order = [int(row["capture_order"]) for row in entries if row.get("capture_order")]
    except ValueError as error:
        raise PanoramaError("capture_order must use integers.", code="metadata_invalid") from error
    if order and (len(set(order)) != len(order) or min(order) < 1 or max(order) > len(entries)):
        raise PanoramaError(
            "capture_order must be distinct indices from 1 to N.", code="metadata_invalid"
        )
    datasets = {row["dataset"] for row in entries if row.get("dataset")}
    if len(datasets) > 1:
        raise PanoramaError("Use one dataset per run.", code="metadata_invalid")
    return entries, inventory


def _read_photo(path, meta, quality, work):
    if path.suffix.lower() in HEIF:
        raise PanoramaError(
            "Export HEIC to EXIF-oriented JPEG/PNG before using the formal importer.",
            code="heic_unsupported",
        )
    try:
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in ("JPEG", "PNG"):
                raise PanoramaError(
                    "Decoded format is neither JPEG nor PNG.", code="image_unreadable"
                )
            exif = original.getexif()
            orientation = exif.get(274, 1)
            camera = " ".join(str(exif.get(tag, "")).strip() for tag in (271, 272)).strip()
            raw_resolution = list(original.size)
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as error:
        raise PanoramaError(
            f"Cannot decode {path.name}: {error}", code="image_unreadable"
        ) from error
    gray = np.asarray(ImageOps.contain(image.convert("L"), (quality["blur_side_px"],) * 2))
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    warnings = []
    if min(image.size) < quality["minimum_side_warning_px"]:
        warnings.append("small_dimensions")
    if blur < quality["laplacian_variance_warning"]:
        warnings.append("possible_blur_or_low_texture")
    if orientation not in range(1, 9):
        warnings.append("unknown_exif_orientation")
    row = {
        **meta,
        "filename": path.name,
        "original_path": str(path.resolve()),
        "sha256": hashlib.sha256(data).hexdigest(),
        "camera_exif": camera,
        "camera_model": meta.get("camera_model") or camera,
        "resolution": f"{image.width}x{image.height}",
        "declared_resolution": meta.get("resolution", ""),
        "raw_size": raw_resolution,
        "oriented_size": list(image.size),
        "exif_orientation": orientation,
        "laplacian_variance": blur,
        "warnings": warnings,
    }
    if row["declared_resolution"] and row["resolution"] != row[
        "declared_resolution"
    ].lower().replace(" ", "").replace("×", "x"):
        warnings.append("declared_resolution_differs")
    if work is not None:
        with work.open("xb") as handle:
            image.info.clear()
            image.save(handle, format="PNG")
        row["working_file"] = work.name
    return row, cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _feature_overlap(rows, images, max_side):
    images, scale = pipeline._scale_images(images, max_side)
    features = []
    for row, image in zip(rows, images, strict=True):
        try:
            keypoints, descriptors, _ = detect_features(image)
        except PanoramaError:
            row["warnings"].append("not_enough_features")
            keypoints, descriptors = [], None
        row["sift_keypoints"] = len(keypoints)
        features.append((keypoints, descriptors))
    if any(not row.get("capture_order") for row in rows):
        indices = range(len(rows))
        order_source = "filename_or_csv_row_order_only"
    else:
        indices = sorted(range(len(rows)), key=lambda i: int(rows[i]["capture_order"]))
        order_source = "capture_order"
    checks = []
    for i, j in zip(indices, list(indices)[1:], strict=False):
        subset = [images[i], images[j]]
        keypoints, descriptors = zip(features[i], features[j], strict=True)
        edge = pipeline._evaluate_pairs(subset, keypoints, descriptors, lambda _stage: None)[0]
        stats = edge["stats"]
        checks.append(
            {
                "pair": [rows[i]["filename"], rows[j]["filename"]],
                "good_matches": stats.good_matches,
                "inliers": stats.inliers,
                "inlier_ratio": stats.inlier_ratio,
                "rmse_px": stats.rmse_px,
                "rejection": edge["rejection"],
            }
        )
    return {"scale": scale, "order_source": order_source, "adjacent": checks}


def inspect_dataset(directory, manifest, config, max_side, *, staging=None):
    report = {"checks": [], "errors": [], "overlap_probe": None}
    try:
        entries, inventory = _manifest(directory, manifest)
    except (PanoramaError, OSError, UnicodeError, csv.Error) as error:
        report["errors"].append(
            {"code": getattr(error, "code", "metadata_invalid"), "message": str(error)}
        )
        return report
    if staging is not None:
        staging.mkdir()
    arrays = []
    hashes = set()
    for index, meta in enumerate(entries, start=1):
        path = inventory[meta["filename"]]
        work = None if staging is None else staging / f"input_{index}.png"
        try:
            row, image = _read_photo(path, meta, config["quality"], work)
        except (PanoramaError, OSError) as error:
            report["errors"].append(
                {
                    "filename": path.name,
                    "code": getattr(error, "code", "output_write_failed"),
                    "message": str(error),
                }
            )
            continue
        if row["sha256"] in hashes:
            row["warnings"].append("duplicate_bytes")
        hashes.add(row["sha256"])
        arrays.append(image)
        report["checks"].append(row)
    if not report["errors"]:
        report["overlap_probe"] = _feature_overlap(report["checks"], arrays, max_side)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-side", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.max_side is not None and args.max_side <= 0:
        parser.error("--max-side must be positive")
    report = inspect_dataset(
        args.input_dir, args.metadata, config, args.max_side or config["run"]["max_side"]
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.report, report)
    print(f"{len(report['checks'])} readable images, {len(report['errors'])} errors: {args.report}")
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
