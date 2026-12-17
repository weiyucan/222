"""Run paired panorama experiments on one checked photo directory."""

import argparse
import hashlib
import itertools
import json
import logging
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from panorama_stitching import PanoramaError, pipeline
from scripts.check_photos import CONFIG, ROOT, inspect_dataset, save_csv, save_json
from scripts.evaluate_results import distortion_evidence, evaluate_run, load_truth
from scripts.generate_figures import generate_figures

PROTECTED = {
    "too_few_images",
    "too_many_images",
    "not_enough_features",
    "not_enough_matches",
    "image_not_connected",
    "homography_failed",
    "degenerate_homography",
    "image_unreadable",
}
INPUT_SOURCES = ("repository_example", "synthetic", "self_captured")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_version():
    for package in ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
                    "opencv-contrib-python-headless"):
        try:
            opencv = {package: version(package)}
            break
        except PackageNotFoundError:
            continue
    else:
        opencv = {"cv2": cv2.__version__}
    files = sorted(ROOT.glob("panorama_stitching/*.py"))
    files.extend(
        ROOT / "scripts" / name
        for name in (
            "run_all_experiments.py",
            "check_photos.py",
            "evaluate_results.py",
            "generate_figures.py",
        )
    )
    files.append(CONFIG)
    hashes = {path.relative_to(ROOT).as_posix(): _sha(path) for path in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()

    def git(*args):
        if not (ROOT / ".git").exists():
            return None
        try:
            run = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True)
        except FileNotFoundError:
            return None
        return run.stdout.decode("utf-8").strip() if run.returncode == 0 else None

    return {
        "git_head": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "worktree_sha256": digest,
        "file_sha256": hashes,
        "python": platform.python_version(),
        "os": platform.platform(),
        "dependencies": {**opencv, "numpy": version("numpy"), "pillow": version("pillow")},
    }


def _imread(path, flags=cv2.IMREAD_COLOR):
    try:
        data = Path(path).read_bytes()
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags) if data else None
    except (OSError, cv2.error):
        return None


def _imwrite(path, image, params=()):
    try:
        path = Path(path)
        ok, data = cv2.imencode(path.suffix, image, params)
        if not ok:
            return False
        with path.open("xb") as handle:
            handle.write(data.tobytes())
        return True
    except (OSError, cv2.error):
        return False


@contextmanager
def _run_log(path):
    logger = logging.getLogger()
    old_level = logger.level
    handler = logging.FileHandler(path, mode="x", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield logging.getLogger(__name__)
    finally:
        logger.setLevel(old_level)
        logger.removeHandler(handler)
        handler.close()


def _run_one(out, identifier, mode, projection, photos, settings, truth, config, provenance):
    folder = out / "runs" / identifier
    folder.mkdir(parents=True)
    record = {
        "id": identifier,
        "scoring": mode,
        "requested_projection": projection,
        "actual_projection": None,
        "status": "failed",
        "output_generated": False,
        "inputs": [row["filename"] for row in photos],
        "input_sha256": [row["sha256"] for row in photos],
        "settings": settings,
        "git_head": provenance["git_head"],
        "source_sha256": provenance["worktree_sha256"],
        "algorithm": config["algorithm"],
        "log": f"runs/{identifier}/run.log",
    }
    evidence = {}
    log_path = out / record["log"]
    stage = "initializing"
    start = time.perf_counter()
    with _run_log(log_path) as logger:
        logger.info("Configuration %s: %s %s", identifier, mode, projection)
        logger.info("Input sequence: %s", record["inputs"])

        def progress(name, step, total):
            nonlocal stage
            stage = name
            logger.info("Stage %s (%d/%d)", name, step, total)

        try:
            cv2.setRNGSeed(config["algorithm"]["internal_opencv_seed"])
            paths = [out / "working_inputs" / row["working_file"] for row in photos]
            with patch.object(cv2, "imread", _imread), patch.object(cv2, "imwrite", _imwrite):
                result = pipeline.stitch_set(
                    paths,
                    folder,
                    max_side=settings["max_side"],
                    progress=progress,
                    projection=projection,
                    scoring=mode,
                    save_previews=settings["details"],
                    evidence=evidence,
                )
        except (PanoramaError, OSError, cv2.error, np.linalg.LinAlgError) as error:
            code = getattr(
                error,
                "code",
                "output_write_failed" if isinstance(error, OSError) else type(error).__name__,
            )
            record.update(
                error_code=code,
                error_message=str(error),
                error_details=getattr(error, "details", None),
                failure_class=(
                    "protected_rejection"
                    if code in PROTECTED
                    else "output_error"
                    if code == "output_write_failed"
                    else "runtime_error"
                ),
                stopped_at=stage,
            )
            logger.error("%s: %s", code, error, exc_info=True)
        else:
            metrics = result["metrics"]
            panorama = folder / result["files"]["panorama"]
            record.update(
                status="success",
                output_generated=True,
                output=panorama.relative_to(out).as_posix(),
                output_sha256=_sha(panorama),
                actual_projection=metrics["projection"],
                spatial_order=[photos[i - 1]["filename"] for i in metrics["order"]],
                focal_px=metrics["focalPx"],
                size=[metrics["panoramaWidth"], metrics["panoramaHeight"]],
                input_scale=metrics["inputScale"],
                preview_files=result["files"],
            )
        record["seconds"] = round(time.perf_counter() - start, 6)
        valid = evidence.pop("validMask", None)
        record.update(evidence)
        if "preblendOrder" in evidence:
            record["preblend_order"] = [
                photos[idx - 1]["filename"] for idx in evidence["preblendOrder"]
            ]
        record["fallback_occurred"] = "fallback" in evidence
        if "reference" in evidence:
            record["reference_filename"] = photos[evidence["reference"] - 1]["filename"]
        if valid is not None and record["output_generated"]:
            count = int(np.count_nonzero(valid))
            record.update(valid_pixels=count, valid_fraction=count / valid.size)
            if settings["details"]:
                mask = folder / "valid_mask.png"
                if _imwrite(mask, valid):
                    record["valid_mask"] = mask.relative_to(out).as_posix()
                else:
                    logger.error("output_write_failed: cannot save validity mask")
                    record["artifact_errors"] = [
                        {"code": "output_write_failed", "file": "valid_mask.png"}
                    ]
        record["footprints"] = distortion_evidence(record, photos)
        evaluation = evaluate_run(
            record, photos, truth, config["evaluation"]["geometry_tolerance_px"]
        )
        record["candidates"] = evaluation["geometry"].pop("candidates")
        record["evaluation"] = evaluation
    save_json(folder / "run.json", record)
    return record


def _summary(runs):
    successful = [row for row in runs if row["output_generated"]]
    ordering = [
        row["evaluation"]["order"]["complete"]
        for row in runs
        if "evaluation" in row and row["evaluation"]["order"]["complete"] is not None
    ]
    geometry = [
        row["evaluation"]["geometry"]["correct_edge_ratio"]
        for row in runs
        if "evaluation" in row and row["evaluation"]["geometry"]["correct_edge_ratio"] is not None
    ]
    return {
        "configurations": len(runs),
        "successful": len(successful),
        "success_rate": len(successful) / len(runs) if runs else None,
        "fallbacks": sum(row.get("fallback_occurred", False) for row in runs),
        "order_trials_with_truth": len(ordering),
        "complete_order_accuracy": sum(ordering) / len(ordering) if ordering else None,
        "geometrically_evaluated_trials": len(geometry),
        "mean_correct_tree_edge_ratio": sum(geometry) / len(geometry) if geometry else None,
        "failures": [
            {
                key: row.get(key)
                for key in ("id", "failure_class", "error_code", "error_message", "log")
            }
            for row in runs
            if not row["output_generated"]
        ],
    }


def _write_tables(out, runs):
    fields = (
        "id",
        "scoring",
        "requested_projection",
        "actual_projection",
        "status",
        "output_generated",
        "fallback_occurred",
        "reference_filename",
        "seconds",
        "valid_pixels",
        "valid_fraction",
        "error_code",
        "failure_class",
        "output",
    )
    summaries, candidates = [], []
    for run in runs:
        evaluation = run.get("evaluation", {})
        rows = {key: run.get(key) for key in fields}
        rows.update(
            width=run.get("size", [None, None])[0],
            height=run.get("size", [None, None])[1],
            spatial_order=json.dumps(run.get("spatial_order"), ensure_ascii=False),
            **evaluation.get("order", {}),
            **evaluation.get("geometry", {}),
        )
        summaries.append(rows)
        candidates.extend(
            {
                "run_id": run["id"],
                "scoring": run["scoring"],
                "requested_projection": run["requested_projection"],
                **{k: v for k, v in row.items() if k not in ("images", "homography")},
            }
            for row in run.get("candidates", [])
        )
    save_csv(out / "comparison.csv", summaries)
    if candidates:
        save_csv(out / "candidate_edges.csv", candidates)


def run_experiments(args, config, combinations):
    out = args.out.resolve()
    source = args.input_dir.resolve()
    if out.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the input photo directory.")
    out.mkdir(parents=True)
    settings = {
        "shuffle_seed": args.seed,
        "shuffle": args.shuffle,
        "max_side": args.max_side,
        "opencv_threads": config["run"]["opencv_threads"],
        "details": args.details,
    }
    provenance = source_version()
    cv2.setNumThreads(settings["opencv_threads"])
    check = inspect_dataset(
        source, args.metadata, config, args.max_side, staging=out / "working_inputs"
    )
    photos = check["checks"]
    if not check["errors"]:
        try:
            truth = load_truth(args.truth, photos, config["evaluation"]["minimum_manual_points"])
            if truth and truth["kind"] == "synthetic_translation" and args.source != "synthetic":
                raise ValueError("synthetic_translation truth requires --source synthetic.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            check["errors"].append({"code": "truth_invalid", "message": str(error)})
            truth = None
    else:
        truth = None
    save_json(out / "photo_check.json", check)
    photos.sort(key=lambda row: (row["filename"].casefold(), row["filename"]))
    if args.shuffle:
        random.Random(args.seed).shuffle(photos)
    runs = []
    for mode, projection in combinations:
        identifier = f"{mode}__{projection}"
        if check["errors"]:
            first = check["errors"][0]
            runs.append(
                {
                    "id": identifier,
                    "scoring": mode,
                    "requested_projection": projection,
                    "actual_projection": None,
                    "status": "input_rejected",
                    "failure_class": "input_rejection",
                    "output_generated": False,
                    "fallback_occurred": False,
                    "error_code": first["code"],
                    "error_message": first["message"],
                    "log": "photo_check.json",
                    "inputs": [row["filename"] for row in photos],
                    "settings": settings,
                    "git_head": provenance["git_head"],
                    "source_sha256": provenance["worktree_sha256"],
                }
            )
        else:
            runs.append(
                _run_one(
                    out, identifier, mode, projection, photos, settings, truth, config, provenance
                )
            )
    experiment = {
        "source_kind": args.source,
        "dataset": next((r["dataset"] for r in photos if r.get("dataset")), source.name),
        "input_dir": str(source),
        "metadata_file": str(args.metadata.resolve()) if args.metadata else None,
        "truth_file": str(args.truth.resolve()) if args.truth else None,
        "configuration": config,
        "settings": settings,
        "provenance": provenance,
        "photos": photos,
        "geometry_truth": truth,
        "runs": runs,
        "summary": _summary(runs),
    }
    save_json(out / "experiment.json", experiment)
    save_json(out / "summary.json", experiment["summary"])
    _write_tables(out, runs)
    generate_figures(out, experiment, out / "figures")
    return experiment["summary"]


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--source", choices=INPUT_SOURCES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scoring", nargs="+", choices=pipeline.SCORING_MODES)
    parser.add_argument("--projection", nargs="+", choices=pipeline.PROJECTIONS)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--core", action="store_true", help="Original/improved x planar/cylindrical."
    )
    suite.add_argument("--all", action="store_true", help="All four scores x planar/cylindrical.")
    parser.add_argument("--seed", type=int, default=config["run"]["shuffle_seed"])
    parser.add_argument("--max-side", type=int, default=config["run"]["max_side"])
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--details", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_side <= 0:
        parser.error("--max-side must be positive")
    if (args.all or args.core) and (args.scoring or args.projection):
        parser.error("Use --all or --core alone, or give explicit scoring and projection lists.")
    if args.all or args.core:
        modes = pipeline.SCORING_MODES if args.all else ("original", "improved")
        projections = ("planar", "cylindrical")
    else:
        modes = args.scoring or (config["algorithm"]["default_scoring"],)
        projections = args.projection or ("auto",)
    combinations = list(itertools.product(dict.fromkeys(modes), dict.fromkeys(projections)))
    try:
        summary = run_experiments(args, config, combinations)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Experiment setup/output failed: {error}\n")
    print(f"{summary['successful']}/{summary['configurations']} panoramas. Evidence: {args.out}")
    return 0 if summary["successful"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
