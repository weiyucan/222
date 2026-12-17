"""Decode uploads once and run panorama workflows in an isolated process."""

import hashlib
import multiprocessing
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from image_stitching import (
    StitcherError,
    crop_standard_panorama,
    stitch_with_local_seam,
    stitch_with_opencv,
)
from panorama_stitching import blending
from panorama_stitching.errors import PanoramaError
from panorama_stitching.pipeline import _scale_images, stitch_set

FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "HEIF")
OPENCV_METHODS = {"baseline": stitch_with_opencv, "local-seam": stitch_with_local_seam}
SAFE_MESSAGES = {
    "image_unreadable": "An input image could not be read.",
    "output_write_failed": "The result could not be saved.",
    "job_timeout": "The task exceeded the time limit.",
    "unexpected": "The local stitching worker could not complete the task.",
}


def public_error(error):
    if isinstance(error, PanoramaError):
        return {
            "ok": False,
            "code": error.code,
            "error": SAFE_MESSAGES.get(error.code, str(error)),
            "details": error.details,
        }
    code = "output_write_failed" if isinstance(error, OSError) else "unexpected"
    return {"ok": False, "code": code, "error": SAFE_MESSAGES[code], "details": None}


def _read_image(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
        return cv2.imdecode(data, flags) if data.size else None
    except (OSError, cv2.error):
        return None


def _write_image(path, image, params=()):
    try:
        path = Path(path)
        ok, encoded = cv2.imencode(path.suffix, image, params)
        if not ok:
            return False
        with path.open("xb") as handle:
            handle.write(encoded.tobytes())
        return True
    except (OSError, cv2.error):
        return False


def _prepare_uploads(spec):
    paths = spec["paths"]
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        heif_available = False
    else:
        register_heif_opener()
        heif_available = True

    images, metadata = [], []
    total = 0
    for index, path in enumerate(paths, 1):
        details = {"image": index}
        with path.open("rb") as handle:
            try:
                formats = FORMATS if heif_available else tuple(f for f in FORMATS if f != "HEIF")
                with Image.open(handle, formats=formats) as original:
                    width, height = original.size
                    pixels = width * height
                    total += pixels
                    if pixels > spec["image_pixels"] or total > spec["total_pixels"]:
                        raise PanoramaError(
                            "Decoded images exceed the pixel limit.",
                            code="upload_pixel_limit",
                            details=details,
                        )
                    if original.format not in FORMATS or getattr(original, "is_animated", False):
                        raise PanoramaError(
                            "Choose a supported still image.",
                            code="upload_not_image",
                            details=details,
                        )
                    model = original.format
                    rgb = np.asarray(ImageOps.exif_transpose(original).convert("RGB"))
            except Image.DecompressionBombError as error:
                raise PanoramaError(
                    "Decoded images exceed the pixel limit.",
                    code="upload_pixel_limit",
                    details=details,
                ) from error
            except (UnidentifiedImageError, OSError, ValueError, EOFError, SyntaxError) as error:
                handle.seek(0)
                header = handle.read(16)
                if not heif_available and header[4:8] == b"ftyp":
                    raise PanoramaError(
                        "HEIC decoding needs pillow-heif or conversion to JPG/PNG.",
                        code="heic_unsupported",
                        details=details,
                    ) from error
                raise PanoramaError(
                    "The uploaded file could not be decoded as an image.",
                    code="upload_not_image",
                    details=details,
                ) from error
        images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        metadata.append({"index": index, "format": model, "size": [width, height]})

    images, scale = _scale_images(images, spec["max_side"])
    working = []
    for index, (image, item) in enumerate(zip(images, metadata, strict=True), 1):
        path = spec["upload_dir"] / f"image_{index}.png"
        if not _write_image(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise PanoramaError("Could not stage the upload.", code="output_write_failed")
        item["workingSize"] = [image.shape[1], image.shape[0]]
        item["workingSha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        working.append(path)
    return working, metadata, scale


def _run_opencv(paths, folder, spec, method, progress, check_canvas):
    progress("opencv", 1, 2)
    images = [_read_image(path) for path in paths]
    if any(image is None for image in images):
        raise PanoramaError("An input image could not be read.", code="image_unreadable")
    images, scale = _scale_images(images, spec["max_side"])
    cv2.setRNGSeed(0)
    try:
        panorama = OPENCV_METHODS[method](images, check_canvas=check_canvas, require_all=True)
    except (StitcherError, cv2.error) as error:
        raise PanoramaError(
            "OpenCV could not align the full image set.",
            code="opencv_stitch_failed",
            details={"opencvStatus": error.status} if isinstance(error, StitcherError) else None,
        ) from error
    check_canvas(panorama.shape[1], panorama.shape[0])
    if method == "baseline":
        panorama = crop_standard_panorama(panorama)
    progress("saving", 2, 2)
    folder.mkdir(parents=True, exist_ok=True)
    if not _write_image(folder / "panorama.jpg", panorama, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise PanoramaError("The result could not be saved.", code="output_write_failed")
    return {
        "files": {"panorama": "panorama.jpg"},
        "metrics": {
            "imageCount": len(images),
            "panoramaWidth": panorama.shape[1],
            "panoramaHeight": panorama.shape[0],
            "inputScale": round(scale, 4),
            "workflow": "opencv",
            "method": method,
            "projection": "spherical",
        },
    }


def run_job(spec, publish):
    """Publish stage and per-configuration result messages from the stitch process."""
    started = time.perf_counter()
    if spec["mode"] == "upload":
        paths, photos, scale = _prepare_uploads(spec)
    else:
        paths, photos, scale = spec["paths"], [], 1.0
    publish({"type": "prepared", "photos": photos, "seconds": time.perf_counter() - started})
    compute_canvas = blending._canvas_from_points

    def check_canvas(width, height, code="degenerate_homography"):
        if (
            min(width, height) < 1
            or width * height > spec["canvas_pixels"]
            or max(width, height) > 12000
        ):
            raise PanoramaError(
                "The output canvas exceeds the web limit.", code=code
            )

    def limited_canvas(*args):
        width, height, translate = compute_canvas(*args)
        check_canvas(width, height)
        return width, height, translate

    for index, method in enumerate(spec["modes"], 1):
        opencv = method in OPENCV_METHODS
        workflow = "opencv" if opencv else "matching"
        config = {
            "workflow": workflow,
            "method": method,
            "scoring": None if opencv else method,
            "requestedProjection": None if opencv else spec["projection"],
            "maxInputSide": spec["max_side"],
        }

        def progress(stage, step, total, config=config, index=index):
            publish(
                {
                    "type": "stage",
                    **config,
                    "run": index,
                    "runs": len(spec["modes"]),
                    "stage": stage,
                    "step": step,
                    "total": total,
                }
            )

        evidence = {}
        started = time.perf_counter()
        try:
            folder = spec["job_dir"] / method if spec["compare"] else spec["job_dir"]
            if opencv:
                def check_spherical_canvas(width, height):
                    check_canvas(width, height, "opencv_canvas_limit")

                result = _run_opencv(paths, folder, spec, method, progress, check_spherical_canvas)
            else:
                with (
                    patch.object(cv2, "imread", _read_image),
                    patch.object(cv2, "imwrite", _write_image),
                    patch.object(blending, "_canvas_from_points", limited_canvas),
                ):
                    result = stitch_set(
                        paths,
                        folder,
                        max_side=spec["max_side"],
                        scoring=method,
                        projection=spec["projection"],
                        progress=progress,
                        evidence=evidence,
                    )
        except (PanoramaError, OSError, cv2.error, np.linalg.LinAlgError) as error:
            result = public_error(error)
        else:
            metrics = result["metrics"]
            if spec["mode"] == "upload":
                metrics["inputScale"] = round(scale, 4)
            mask = evidence.get("validMask")
            if mask is not None:
                metrics["validPixels"] = int(np.count_nonzero(mask))
                metrics["validFraction"] = metrics["validPixels"] / mask.size
            result["ok"] = True
        fallback = evidence.get("fallback")
        if fallback:
            fallback = fallback["code"]
        resolved = "spherical" if opencv else evidence.get("resolvedProjection")
        publish(
            {
                "type": "run",
                "result": {
                    **result,
                    **config,
                    "resolvedProjection": resolved,
                    "actualProjection": result.get("metrics", {}).get("projection"),
                    "fallbackCode": fallback,
                    "elapsedSeconds": round(time.perf_counter() - started, 6),
                    "status": ("fallback" if fallback else "success") if result["ok"] else "failed",
                },
            }
        )


def _worker(spec, pipe):
    try:
        cv2.setNumThreads(1)
        run_job(spec, pipe.send)
        pipe.send({"type": "done"})
    except Exception as error:
        pipe.send({"type": "fatal", "error": public_error(error)})
    finally:
        pipe.close()


def run_isolated(spec, publish, timeout):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    child = context.Process(target=_worker, args=(spec, send), daemon=True)
    deadline = time.monotonic() + timeout
    try:
        child.start()
        send.close()
        while True:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0 or not receive.poll(remaining):
                    raise PanoramaError(SAFE_MESSAGES["job_timeout"], code="job_timeout")
                message = receive.recv()
            except (EOFError, OSError) as error:
                raise PanoramaError(SAFE_MESSAGES["unexpected"], code="unexpected") from error
            if message["type"] == "done":
                break
            if message["type"] == "fatal":
                error = message["error"]
                raise PanoramaError(error["error"], code=error["code"], details=error["details"])
            publish(message)
        child.join(timeout=max(0, deadline - time.monotonic()))
        if child.exitcode != 0:
            raise PanoramaError(SAFE_MESSAGES["unexpected"], code="unexpected")
    finally:
        send.close()
        receive.close()
        if child.pid is not None and child.is_alive():
            child.kill()
            child.join()
        child.close()
