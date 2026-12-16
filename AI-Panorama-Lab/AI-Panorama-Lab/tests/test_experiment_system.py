"""Formal importer, independent metrics, and end-to-end failure evidence."""

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from panorama_stitching import PanoramaError, blending, homography, pipeline
from scripts import run_all_experiments as runner
from scripts.check_photos import CONFIG, FIELDS, inspect_dataset, save_csv, save_json
from scripts.evaluate_results import evaluate_geometry, evaluate_order, load_truth
from scripts.generate_figures import make_zoom


@pytest.fixture
def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _input_folder(tmp_path, sources):
    folder = tmp_path / "中文 照片"
    folder.mkdir()
    for index, source in enumerate(sources, start=1):
        shutil.copy2(source, folder / f"照片 {index}{source.suffix}")
    return folder


def _manifest(tmp_path, folder):
    manifest = tmp_path / "中文 表.csv"
    rows = [
        {
            "filename": path.name,
            "capture_order": index,
            "direction": "left_to_right",
            "camera_model": "Hand entered",
            "dataset": "synthetic test",
        }
        for index, path in enumerate(sorted(folder.iterdir()), start=1)
    ]
    save_csv(manifest, rows, FIELDS)
    return manifest


def _run(tmp_path, folder, config, *, metadata=None, scoring="original", projection="planar"):
    args = SimpleNamespace(
        input_dir=folder,
        out=tmp_path / "中文 结果",
        shuffle=True,
        seed=19,
        max_side=420,
        details=True,
        metadata=metadata,
        truth=None,
        source="synthetic",
    )
    summary = runner.run_experiments(args, config, [(scoring, projection)])
    experiment = json.loads((args.out / "experiment.json").read_text(encoding="utf-8"))
    return args.out, summary, experiment["runs"][0]


def test_unicode_jpeg_png_exif_and_manual_camera_preserve_originals(
    tmp_path, crop_set_paths, config
):
    folder = tmp_path / "中文 照片"
    folder.mkdir()
    first, second = folder / "旋转 01.JPEG", folder / "图 02.png"
    with Image.open(crop_set_paths[0]) as picture:
        exif = Image.Exif()
        exif[274], exif[271], exif[272] = 6, "Example", "Camera"
        picture.save(first, exif=exif)
    with Image.open(crop_set_paths[1]) as picture:
        picture.save(second)
    original = {path: hashlib.sha256(path.read_bytes()).digest() for path in (first, second)}
    metadata = _manifest(tmp_path, folder)
    report = inspect_dataset(folder, metadata, config, 420, staging=tmp_path / "working")
    assert not report["errors"]
    checks = {item["filename"]: item for item in report["checks"]}
    rotated = checks[first.name]
    assert rotated["exif_orientation"] == 6
    assert rotated["raw_size"] == rotated["oriented_size"][::-1]
    assert rotated["camera_exif"] == "Example Camera"
    assert rotated["camera_model"] == "Hand entered"
    assert checks[second.name]["camera_exif"] == ""
    assert report["overlap_probe"]["order_source"] == "capture_order"
    for path, digest in original.items():
        assert hashlib.sha256(path.read_bytes()).digest() == digest
    with Image.open(tmp_path / "working" / rotated["working_file"]) as output:
        assert list(output.size) == rotated["oriented_size"]
        assert 274 not in output.getexif()


@pytest.mark.parametrize(("count", "code"), [(1, "too_few_images"), (7, "too_many_images")])
def test_photo_count_limits_have_explicit_errors(tmp_path, config, count, code):
    for i in range(count):
        Image.new("RGB", (2, 2)).save(tmp_path / f"{i}.png")
    report = inspect_dataset(tmp_path, None, config, 420)
    assert report["errors"][0]["code"] == code


def test_manifest_references_missing_file(tmp_path, config):
    manifest = tmp_path / "manifest.csv"
    save_csv(manifest, [{"filename": "missing.jpg"}, {"filename": "other.png"}], FIELDS)
    result = inspect_dataset(tmp_path, manifest, config, 420)
    assert result["errors"][0]["code"] == "file_missing"


def test_corrupt_and_heic_inputs_are_rejected_with_distinct_codes(tmp_path, config):
    (tmp_path / "坏文件.jpg").write_bytes(b"corrupt")
    (tmp_path / "heic.heic").write_bytes(b"not a native decoding test")
    report = inspect_dataset(tmp_path, None, config, 420)
    assert {row["code"] for row in report["errors"]} == {"image_unreadable", "heic_unsupported"}


def test_corrupt_input_writes_configuration_rejection(tmp_path, config):
    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "corrupt.jpg").write_bytes(b"not a jpeg")
    Image.new("RGB", (10, 10)).save(folder / "intact.png")
    out, summary, run = _run(tmp_path, folder, config)
    assert summary["successful"] == 0
    assert run["status"] == "input_rejected"
    assert run["error_code"] == "image_unreadable"
    assert not run["output_generated"]
    assert (out / "figures/08_failures.png").is_file()


def test_small_smooth_photo_warns_and_stitch_reports_feature_rejection(tmp_path, config):
    folder = tmp_path / "input"
    folder.mkdir()
    for i in range(2):
        Image.new("RGB", (60, 60), (i * 15, 90, 50)).save(folder / f"{i}.png")
    out, _, run = _run(tmp_path, folder, config)
    report = json.loads((out / "photo_check.json").read_text(encoding="utf-8"))
    assert set(report["checks"][0]["warnings"]) >= {
        "possible_blur_or_low_texture",
        "small_dimensions",
        "not_enough_features",
    }
    assert run["error_code"] == "not_enough_features"
    assert run["failure_class"] == "protected_rejection"


def test_disconnected_records_candidate_graph(
    tmp_path, crop_set_paths, unrelated_image_path, config
):
    folder = _input_folder(tmp_path, [*crop_set_paths, unrelated_image_path])
    out, _, run = _run(tmp_path, folder, config, scoring="improved")
    assert run["error_code"] == "image_not_connected"
    assert len(run["candidates"]) == 6
    assert any(pair["rejection"] for pair in run["candidates"])
    assert not run["evaluation"]["geometry"]["tree_complete"]
    assert (out / run["log"]).is_file()
    assert (out / "figures/04_trees.png").is_file()


def test_failed_ransac_surfaces_candidate_reason(tmp_path, crop_set_paths, config, monkeypatch):
    folder = _input_folder(tmp_path, crop_set_paths)
    monkeypatch.setattr(cv2, "findHomography", lambda *_args: (None, None))
    _, _, run = _run(tmp_path, folder, config)
    assert run["error_code"] == "image_not_connected"
    assert {pair["rejection"] for pair in run["candidates"]} >= {"homography_failed"}


def test_wide_planar_canvas_is_a_protected_rejection(tmp_path, rotating_sweep, config):
    folder = _input_folder(tmp_path, rotating_sweep["paths"])
    out, _, run = _run(tmp_path, folder, config, metadata=_manifest(tmp_path, folder))
    assert run["error_code"] == "degenerate_homography"
    assert run["failure_class"] == "protected_rejection"
    assert run["stopped_at"] == "blending"
    assert run["projectionAttempted"] == "planar"
    assert run["actual_projection"] is None
    assert run["preblend_order"]
    assert (out / "figures/07_footprints.png").is_file()


@pytest.mark.parametrize("fallback_succeeds", [True, False])
def test_cylindrical_failure_retains_fallback_when_planar_fails_or_succeeds(
    tmp_path, crop_set_paths, config, monkeypatch, fallback_succeeds
):
    folder = _input_folder(tmp_path, crop_set_paths)

    def refuse_cylinder(*_args):
        raise PanoramaError("Injected cylindrical fit failure", code="homography_failed")

    monkeypatch.setattr(pipeline, "_cylindrical_chain", refuse_cylinder)
    if not fallback_succeeds:
        monkeypatch.setattr(blending, "MAX_CANVAS_FACTOR", 0.01)
    out, summary, run = _run(tmp_path, folder, config, projection="cylindrical")
    assert summary["fallbacks"] == 1
    assert run["fallback_occurred"]
    assert run["fallback"]["code"] == "homography_failed"
    assert run["projectionAttempted"] == "planar"
    assert run["output_generated"] == fallback_succeeds
    assert (out / run["log"]).is_file()
    if fallback_succeeds:
        assert run["actual_projection"] == "planar"
    else:
        assert run["actual_projection"] is None
        assert run["error_code"] == "degenerate_homography"


def test_panorama_write_failure_records_settings_and_never_reports_success(
    tmp_path, crop_set_paths, config, monkeypatch
):
    folder = _input_folder(tmp_path, crop_set_paths)
    original = runner._imwrite

    def block_panorama(path, image, params=()):
        return Path(path).name != "panorama.jpg" and original(path, image, params)

    monkeypatch.setattr(runner, "_imwrite", block_panorama)
    out, summary, run = _run(tmp_path, folder, config, scoring="overlap_grid")
    assert summary["successful"] == 0
    assert run["error_code"] == "output_write_failed"
    assert run["failure_class"] == "output_error"
    assert run["scoring"] == "overlap_grid"
    assert run["stopped_at"] == "saving"
    assert not (out / "runs" / run["id"] / "panorama.jpg").exists()


def test_ransac_preview_write_failure_is_no_longer_silent(
    overlapping_pair, sift_descriptors, tmp_path, monkeypatch
):
    left, right = overlapping_pair["left"], overlapping_pair["right"]
    kp1, desc1 = sift_descriptors
    kp2, desc2, _ = pipeline.detect_features(right)
    good = pipeline.matching.match_features(kp1, desc1, kp2, desc2)
    monkeypatch.setattr(cv2, "imwrite", lambda *_args: False)
    with pytest.raises(PanoramaError) as caught:
        homography.estimate_homography(kp1, kp2, good, left, right, str(tmp_path / "missing.jpg"))
    assert caught.value.code == "output_write_failed"


def test_sorting_accepts_reverse_and_checks_adjacent_direction():
    expected = ["a", "b", "c", "d"]
    assert evaluate_order(expected[::-1], expected)["complete"]
    partial = evaluate_order(["a", "c", "b", "d"], expected)
    assert partial["adjacent_accuracy"] == pytest.approx(2 / 3)
    assert not partial["complete"]
    assert evaluate_order(["a", "c"], expected)["adjacent_accuracy"] == 0
    assert evaluate_order(None, expected)["complete"] is None


def test_known_geometry_distinguishes_adjacent_but_misregistered():
    photos = [{"filename": name, "oriented_size": [100, 100]} for name in ("a", "b", "c")]
    truth = {"kind": "synthetic_translation", "offsets": {"a": [0, 0], "b": [70, 0], "c": [140, 0]}}
    candidates = [
        {
            "images": [1, 2],
            "selected": True,
            "inlierRatio": 0.9,
            "rmsePx": 0.1,
            "homography": [[1, 0, -35], [0, 1, 0], [0, 0, 1]],
        },
        {
            "images": [2, 3],
            "selected": True,
            "inlierRatio": 1.0,
            "rmsePx": 0,
            "homography": [[1, 0, -30], [0, 1, 0], [0, 0, 1]],
        },
    ]
    evaluation = evaluate_geometry(candidates, photos, [[50, 50]] * 3, truth, 2)
    assert evaluation["correct_edge_ratio"] == 0.5
    assert evaluation["incorrect_edges"] == 1
    assert evaluation["candidates"][1]["geometry_max_error_px"] == pytest.approx(5)
    unresolved = evaluate_geometry(candidates, photos, [[50, 50]] * 3, None, 2)
    assert unresolved["correct_edge_ratio"] is None
    assert unresolved["unknown_selected_edges"] == 2


def test_manual_geometry_accepts_reversed_pair_annotations(tmp_path):
    photos = [{"filename": name, "oriented_size": [100, 100]} for name in ("a", "b")]
    points = [[6, 10], [20, 30], [10, 55], [14, 62]]
    annotation = tmp_path / "manual.json"
    save_json(
        annotation,
        {
            "kind": "manual_correspondences",
            "pairs": [
                {
                    "images": ["b", "a"],
                    "relation": "overlap",
                    "points1": points,
                    "points2": [[x + 20, y] for x, y in points],
                }
            ],
        },
    )
    truth = load_truth(annotation, photos, 4)
    candidate = {
        "images": [1, 2],
        "selected": True,
        "inlierRatio": 1.0,
        "rmsePx": 0.0,
        "homography": [[1, 0, -10], [0, 1, 0], [0, 0, 1]],
    }
    assessment = evaluate_geometry([candidate], photos, [[50, 50]] * 2, truth, 2)
    assert assessment["correct_edge_ratio"] == 1.0


def test_details_switch_keeps_panorama_byte_identical(tmp_path, crop_set_paths):
    evidence = {}
    normal = tmp_path / "normal"
    compact = tmp_path / "compact"
    pipeline.stitch_set(crop_set_paths, normal, projection="planar")
    result = pipeline.stitch_set(
        crop_set_paths, compact, projection="planar", save_previews=False, evidence=evidence
    )
    assert (normal / "panorama.jpg").read_bytes() == (compact / "panorama.jpg").read_bytes()
    assert [path.name for path in compact.glob("*.jpg")] == ["panorama.jpg"]
    assert not result["files"]["matches"]
    assert tuple(evidence["validMask"].shape) == (
        result["metrics"]["panoramaHeight"],
        result["metrics"]["panoramaWidth"],
    )
    assert np.count_nonzero(evidence["validMask"]) > 0


def test_zoom_checks_coordinates_without_overwriting(tmp_path):
    output = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 40)).save(output)
    exp = {
        "dataset": "test",
        "source_kind": "synthetic",
        "runs": [
            {"id": "x", "output_generated": True, "output": output.name},
        ],
    }
    zoom = tmp_path / "zoom.png"
    spec = [{"id": "x", "box": [5, 10, 65, 30]}]
    make_zoom(tmp_path, exp, spec, zoom)
    assert zoom.is_file()
    with pytest.raises(FileExistsError):
        make_zoom(tmp_path, exp, spec, zoom)
    with pytest.raises(ValueError):
        make_zoom(tmp_path, exp, [{"id": "x", "box": [0, 0, 101, 40]}], zoom)
