import argparse
import hashlib
import hmac
import json
import logging
import mimetypes
import re
import secrets
import shutil
import socket
import sys
import threading
import time
import uuid
from http.client import HTTPException, HTTPMessage
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from panorama_stitching.errors import PanoramaError
from panorama_stitching.pipeline import (
    EXAMPLES,
    MAX_IMAGES,
    MIN_IMAGES,
    PROJECT_DIR,
    PROJECTIONS,
    SCORING_MODES,
    example_paths,
)
from scripts.lan_qr import (
    SERVER_HEADER,
    SERVER_ID,
    discover_lan_address,
    private_ipv4,
    save_verified_qr,
)
from web_jobs import OPENCV_METHODS, public_error, run_isolated

STATIC_DIR = PROJECT_DIR / "static"
OUTPUT_DIR = PROJECT_DIR / "web_outputs"
UPLOAD_DIR = PROJECT_DIR / "web_uploads"

MEDIA_ROOTS = {
    "images": PROJECT_DIR / "images",
}

MAX_UPLOAD_BYTES = 40 * 1024 * 1024  # 40 MB, enough for a set of phone photos
JOB_TTL_HOURS = 24
MAX_IMAGE_PIXELS = 36_000_000
MAX_TOTAL_PIXELS = 84_000_000
MAX_CANVAS_PIXELS = 18_000_000
MAX_CONCURRENT_JOBS = 1
MAX_CONNECTIONS = 24
JOB_TIMEOUT_SECONDS = 120
UPLOAD_TIMEOUT_SECONDS = 30
CLEANUP_INTERVAL_SECONDS = 600
JOB_ID = re.compile(r"[a-f0-9]{32}")
RESULT_FILE = re.compile(r"(?:panorama|keypoints_[1-6]|(?:matches|ransac)_[1-6]_[1-6])\.jpg")
SCALAR_FIELDS = {"mode", "example", "workflow", "opencv_method", "scoring", "projection", "compare"}
LOGGER = logging.getLogger(__name__)

# Longest side (in pixels) the web pipeline works on. Larger inputs are
# downscaled by a common factor before detection: phone photos of 4000 px or
# more would otherwise cost many seconds of SIFT time and hundreds of MB per
# request for no visible gain in the browser.
MAX_INPUT_SIDE = 2400

CONNECTION_ERRORS = (ConnectionAbortedError, BrokenPipeError, ConnectionResetError)


def _safe_join(root, relative_path):
    root = root.resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError("Invalid path") from None
    if candidate.is_dir():
        raise ValueError("Invalid path")
    return candidate


def _sweep_job_dirs(active=()):
    """Best-effort removal of job directories older than JOB_TTL_HOURS."""
    cutoff = time.time() - JOB_TTL_HOURS * 3600
    for base in (OUTPUT_DIR, UPLOAD_DIR):
        try:
            entries = list(base.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if (
                    JOB_ID.fullmatch(entry.name)
                    and entry.name not in active
                    and entry.is_dir()
                    and entry.resolve().parent == base.resolve()
                    and entry.resolve().name == entry.name
                    and entry.stat().st_mtime < cutoff
                ):
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                continue


def _json_response(handler, payload, status=200):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header(SERVER_HEADER, SERVER_ID)
        handler.send_header("Cache-Control", "no-store")
        if getattr(handler, "job_cookie", None):
            handler.send_header("Set-Cookie", handler.job_cookie)
        handler.end_headers()
        handler.wfile.write(body)
    except CONNECTION_ERRORS:
        handler.close_connection = True


def _job_urls(job_id, files, method=None):
    """Map the pipeline's output file names onto /generated/<job>/ URLs.

    "panorama" is a single name, "keypoints"/"matches"/"ransac" are lists, and
    "pairs" is not a file list at all but the [i, j] labels belonging to them.
    """
    urls = {}
    prefix = f"/generated/{job_id}" + (f"/{method}" if method else "")
    for name, value in files.items():
        if name == "pairs":
            urls[name] = value
        elif isinstance(value, list):
            urls[name] = [f"{prefix}/{item}" for item in value]
        else:
            urls[name] = f"{prefix}/{value}"
    return urls


class PanoramaHandler(BaseHTTPRequestHandler):
    # Socket-level timeout so a client that opens a connection and stalls
    # (e.g. lying Content-Length, never sends the rest of the body) cannot
    # pin a worker thread forever.
    timeout = 30

    def _trusted_host(self):
        hosts = self.headers.get_all("Host", [])
        if not hosts:
            return self.request_version == "HTTP/1.0"
        if len(hosts) != 1:
            return False
        address, colon, port = hosts[0].lower().partition(":")
        valid_port = (
            port == str(self.server.server_port) if colon else self.server.server_port == 80
        )
        local_address = self.connection.getsockname()[0]
        return valid_port and (
            address in ("127.0.0.1", "localhost")
            or (private_ipv4(address) and address == local_address)
        )

    def _deny_host(self):
        self.close_connection = True
        return _json_response(
            self,
            {"ok": False, "code": "form_invalid", "error": "Invalid local service address."},
            403,
        )

    def do_GET(self):
        if not self._trusted_host():
            return self._deny_host()
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path=="/spaces":
            return self._serve_file(STATIC_DIR/"spaces.html",cache_control="no-store")
        if path.startswith(("/api/projects/","/api/jobs/")):
            from space_projects import dispatch
            return dispatch(self,path,_json_response)
        if path == "/":
            page = (
                (PROJECT_DIR / "index.html")
                .read_bytes()
                .replace(b"<head>", b'<head><meta name="panorama-backend" content="server">')
                .replace(b'<div class="lang-toggle"', b'<a href="/spaces">Studio</a><a href="/panorama360">360&deg;</a><div class="lang-toggle"', 1)
            )
            return self._send_file_bytes(page, "text/html; charset=utf-8", "no-store", False)
        if path in ("/lan", "/lan/qr.png"):
            return self._serve_lan(path)

        if path == "/api/examples":
            return _json_response(self, {"examples": self._examples_payload()})
        if path == "/panorama360":
            return self._serve_file(STATIC_DIR / "panorama360.html")
        if path in ("/api/panorama360", "/panorama360/image"):
            query = parse_qs(parsed.query)
            capture = query.get("capture", ["real"])
            if capture == ["raw14-ai-4k"]:
                root = PROJECT_DIR.parents[1] / "outputs" / "stage7"
                try:
                    report = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return self._not_found()
                mode = query.get("mode", ["presentation"])
                detail = query.get("detail", ["preview"])
                if mode not in (["original"], ["presentation"], ["overlay"]) or detail not in (["preview"], ["high"]):
                    return self._not_found()
                web = root / "final" / "web"
                target = web / f"{mode[0]}_{4096 if detail == ['high'] else 2048}.jpg"
                if path == "/panorama360/image":
                    return self._serve_file(target, cache_control="no-store")
                return _json_response(self, {**report, "status": "rejected",
                     "label": "AI 局部修补 · 仅供展示" if report["ai_complete"] else "4K 实拍局部修复 · 上下缺口未补全",
                     "high_available": (web / "presentation_4096.jpg").is_file()})
            if capture in (["stage6c"], ["stage6c-baseline"]):
                root = PROJECT_DIR.parents[1] / "outputs" / "stage6c"
                baseline = capture == ["stage6c-baseline"]
                image = root / ("A_baseline.png" if baseline else "preview_2048.png")
                try:
                    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
                    coverage = report["baseline_coverage" if baseline else "coverage"]
                except (OSError, ValueError, KeyError, TypeError):
                    return self._not_found()
                if not image.is_file():
                    return self._not_found()
                if path == "/panorama360/image":
                    return self._serve_file(image, cache_control="no-store")
                return _json_response(self, {"status": "rejected", "projection": "equirectangular",
                     "width": 2048, "height": 1024, "coverage": coverage, "verified_edges": 0,
                     "label": "Hugin 38 张基线" if baseline else "Hugin 38 张局部接缝优化"})
            if capture == ["raw14-horizontal"]:
                root = PROJECT_DIR.parents[1] / "outputs" / "stage6" / "partial"
                assets = {"preview": "web_preview.png", "high": "raw14_horizontal.png"}
                detail = query.get("detail", ["preview"])
                if len(detail) != 1 or detail[0] not in assets:
                    return self._not_found()
                target = root / assets[detail[0]]
                if not target.is_file():
                    return self._not_found()
                if path == "/panorama360/image":
                    return self._serve_file(target, cache_control="no-store")
                return _json_response(self, {"status": "partial", "projection": "cylindrical",
                     "vertical_scale": 1500 / 1268, "width": 7008, "height": 1268,
                     "high_available": (root / assets["high"]).is_file()})
            if capture not in (["real"], ["supplemented"]):
                return self._not_found()
            root = PROJECT_DIR.parents[1] / "outputs" / "stage4" / capture[0]
            try:
                report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
                filename = {
                    "accepted": "panorama_360.png",
                    "rejected": "rejected_panorama_2048.png",
                    "pending_visual_review": "pending_visual_review_2048.png",
                }[report["status"]]
                if report["image"] != filename or not (root / filename).is_file():
                    return self._not_found()
            except (ValueError, OSError, KeyError, TypeError):
                return self._not_found()
            if path == "/panorama360/image":
                return self._serve_file(root / filename, cache_control="no-store")
            return _json_response(self, {k: report.get(k) for k in
                  ("status", "width", "height", "coverage", "reasons", "verified_edges")})
        if path == "/api/health":
            with self.server.jobs_lock:
                active = len(self.server.active_jobs)
            return _json_response(self, {"ok": True, "status": "ready", "activeJobs": active})

        if path.startswith("/static/"):
            try:
                target = _safe_join(STATIC_DIR, path.removeprefix("/static/"))
            except ValueError:
                return self._not_found()
            return self._serve_file(target)

        if path.startswith("/media/"):
            return self._serve_media(path.removeprefix("/media/"))

        # The page uses site-relative image paths so it can also be served as a
        # static site (GitHub Pages); map them onto the images media root.
        if path.startswith("/images/"):
            return self._serve_media(path.removeprefix("/"))

        if path.startswith("/generated/"):
            download = parse_qs(parsed.query).get("download") == ["1"]
            return self._serve_job(path.removeprefix("/generated/"), download)

        return self._not_found()

    def _serve_media(self, rel_path):
        root_name, _sep, rest = rel_path.partition("/")
        root = MEDIA_ROOTS.get(root_name) if root_name == "images" else None
        if root is None:
            return self._not_found()
        try:
            target = _safe_join(root, rest)
        except ValueError:
            return self._not_found()
        return self._serve_file(target)

    def _serve_lan(self, path):
        if not self.client_address[0].startswith("127.") or not self.server.lan_qr:
            return self._not_found()
        url, png = self.server.lan_qr
        if path == "/lan/qr.png":
            return self._serve_file(png, cache_control="no-store")
        html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>手机扫码连接 · AI Panorama Lab</title>
<link rel="stylesheet" href="/static/styles.css">
<main class="shell"><section class="results"><h1>手机扫码连接</h1>
<p>电脑已验证下方首页。请用连接同一 Wi‑Fi 的手机扫码验证。</p>
<p><a href="{url}">{url}</a></p>
<img src="/lan/qr.png" width="348" height="348" style="width:min(100%,348px);height:auto"
alt="局域网首页二维码"><p><a href="/lan/qr.png" download="panorama-lan.png">下载二维码 PNG</a></p>
<p class="hint">如果无法打开，检查 Wi‑Fi、Windows 私有网络防火墙及访客网络隔离。</p>
</section></main></html>"""
        self._send_file_bytes(html.encode("utf-8"), "text/html; charset=utf-8", "no-store", False)

    def _serve_job(self, relative, download=False):
        job_id, _, tail = relative.partition("/")
        if not JOB_ID.fullmatch(job_id):
            return self._not_found()
        parts = tail.split("/")
        preview = len(parts) == 1 and re.fullmatch(r"image_[1-6]\.png", tail)
        output = len(parts) in (1, 2) and RESULT_FILE.fullmatch(parts[-1])
        methods = (*SCORING_MODES, *OPENCV_METHODS)
        if not preview and (not output or (len(parts) == 2 and parts[0] not in methods)):
            return self._not_found()
        try:
            cookies = SimpleCookie(self.headers.get("Cookie", ""))
            token = cookies[f"pano_{job_id}"].value
            job_dir = _safe_join(OUTPUT_DIR, f"{job_id}/job.json")
            record = json.loads(job_dir.read_text(encoding="utf-8"))
            if not hmac.compare_digest(record["owner"], hashlib.sha256(token.encode()).hexdigest()):
                return self._not_found()
            if time.time() >= record["expiresAt"]:
                return self._not_found()
            base = UPLOAD_DIR if preview else OUTPUT_DIR
            target = _safe_join(base, f"{job_id}/{tail}")
        except (CookieError, KeyError, OSError, ValueError):
            return self._not_found()
        return self._serve_file(
            target, cache_control="no-store", download=download and parts[-1] == "panorama.jpg"
        )

    def do_POST(self):
        if not self._trusted_host():
            return self._deny_host()
        path=urlparse(self.path).path
        project_route=path=="/api/projects" or path.startswith(("/api/projects/","/api/jobs/"))
        if not project_route and path != "/api/stitch":
            return self._not_found()
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin and origin not in (f"http://{host}", f"https://{host}"):
            return _json_response(
                self, {"ok": False, "code": "form_invalid", "error": "Invalid request origin."}, 403
            )

        content_length_header = self.headers.get("Content-Length")
        try:
            if len(self.headers.get_all("Content-Length", [])) != 1 or self.headers.get(
                "Transfer-Encoding"
            ):
                raise ValueError("ambiguous content length")
            content_length = int(content_length_header)
            if content_length <= 0:
                raise ValueError("empty content length")
        except (TypeError, ValueError):
            self.close_connection = True
            return _json_response(
                self,
                {
                    "ok": False,
                    "error": "The content length header is missing or invalid.",
                    "code": "form_invalid",
                },
                status=400,
            )

        if content_length > MAX_UPLOAD_BYTES:
            self.close_connection = True
            _json_response(
                self,
                {
                    "ok": False,
                    "error": (
                        "The uploaded data is too large "
                        f"({MAX_UPLOAD_BYTES // (1024 * 1024)} MB maximum)."
                    ),
                    "code": "upload_too_large",
                },
                status=413,
            )
            return self._finish_rejected_upload(content_length)

        if project_route:
            from space_projects import dispatch
            return dispatch(self,path,_json_response,content_length)
        if not self.server.job_slots.acquire(blocking=False):
            self.close_connection = True
            _json_response(
                self,
                {"ok": False, "code": "server_busy", "error": "The local service is busy."},
                503,
            )
            return self._finish_rejected_upload(content_length)
        try:
            return self._process_stitch(content_length)
        finally:
            self.server.job_slots.release()

    def _finish_rejected_upload(self, content_length):
        # On Windows, closing with unread upload bytes can reset the socket
        # before the browser consumes the error response. Deliver EOF and drain boundedly.
        try:
            self.connection.shutdown(socket.SHUT_WR)
            remaining = min(content_length, MAX_UPLOAD_BYTES + 8 * 1024 * 1024)
            deadline = time.monotonic() + 2
            while remaining and time.monotonic() < deadline:
                self.connection.settimeout(max(0.001, deadline - time.monotonic()))
                chunk = self.rfile.read1(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass

    def _process_stitch(self, content_length):
        streaming = False

        def send(payload, status=200):
            if not streaming:
                return _json_response(self, payload, status=status)
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()
            return None

        started = time.perf_counter()
        job_id = uuid.uuid4().hex
        job_dir = OUTPUT_DIR / job_id
        upload_dir = UPLOAD_DIR / job_id
        token = secrets.token_hex(32)
        record = {
            "jobId": job_id,
            "owner": hashlib.sha256(token.encode()).hexdigest(),
            "expiresAt": time.time() + JOB_TTL_HOURS * 3600,
            "runs": [],
            "status": "failed",
        }
        raw_paths = []
        payload = None
        status = 200
        with self.server.jobs_lock:
            self.server.active_jobs.add(job_id)
        try:
            job_dir.mkdir(parents=True)
            fields, uploads = self._read_multipart(content_length)
            scoring = fields.get("scoring", "original")
            projection = fields.get("projection", "auto")
            workflow = fields.get("workflow", "matching")
            opencv_method = fields.get("opencv_method", "local-seam")
            implicit_upload = uploads or (
                "example" not in fields
                and {"scoring", "compare", "workflow", "opencv_method"}.intersection(fields)
            )
            mode = fields.get("mode", "upload" if implicit_upload else "example")
            compare = fields.get("compare", "0")
            matching = workflow == "matching" or compare == "workflows"
            opencv = workflow == "opencv" or compare == "workflows"
            record.update(
                workflow=workflow,
                scoring=scoring if matching else None,
                requestedProjection=projection if matching else None,
                opencvMethod=opencv_method if opencv else None,
                mode=mode,
            )
            if (
                workflow not in ("matching", "opencv")
                or opencv_method not in OPENCV_METHODS
                or scoring not in SCORING_MODES
                or projection not in PROJECTIONS
            ):
                raise PanoramaError(
                    "Unknown workflow, method, scoring or projection.", code="form_invalid"
                )
            if (
                mode not in ("upload", "example")
                or compare not in ("0", "1", "workflows")
                or (mode == "example" and uploads)
                or (not matching and ("scoring" in fields or "projection" in fields))
                or (not opencv and "opencv_method" in fields)
            ):
                raise PanoramaError("Invalid input or comparison options.", code="form_invalid")
            if compare == "workflows":
                modes = (scoring, opencv_method)
            elif workflow == "opencv":
                modes = tuple(OPENCV_METHODS) if compare == "1" else (opencv_method,)
            else:
                modes = ("original", "improved") if compare == "1" else (scoring,)
            self.job_cookie = (
                f"pano_{job_id}={token}; Path=/generated/{job_id}/; HttpOnly; SameSite=Strict; "
                f"Max-Age={JOB_TTL_HOURS * 3600}"
            )
            if "application/x-ndjson" in self.headers.get("Accept", ""):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Set-Cookie", self.job_cookie)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                streaming = True
                send({"type": "stage", "stage": "inputs", "step": 1, "total": 1})
            if mode == "example":
                image_paths = list(example_paths(fields.get("example", "clock")))
                source = [
                    f"/media/{path.relative_to(PROJECT_DIR).as_posix()}" for path in image_paths
                ]
            else:
                raw_paths, source = self._save_uploads(uploads, upload_dir, job_id)
                image_paths = raw_paths
            record.update(imageCount=len(image_paths), source=source, comparison=compare != "0")
            spec = {
                "mode": mode,
                "paths": image_paths,
                "job_dir": job_dir,
                "upload_dir": upload_dir,
                "modes": modes,
                "compare": compare != "0",
                "projection": projection,
                "max_side": MAX_INPUT_SIDE,
                "image_pixels": MAX_IMAGE_PIXELS,
                "total_pixels": MAX_TOTAL_PIXELS,
                "canvas_pixels": MAX_CANVAS_PIXELS,
            }

            def publish(message):
                kind = message["type"]
                if kind == "stage" and streaming:
                    send(message)
                elif kind == "prepared":
                    record.update(inputs=message["photos"], preparationSeconds=message["seconds"])
                elif kind == "run":
                    run = message["result"]
                    if run["ok"]:
                        run["files"] = _job_urls(
                            job_id, run["files"], run["method"] if spec["compare"] else None
                        )
                    record["runs"].append(run)

            run_isolated(spec, publish, JOB_TIMEOUT_SECONDS)
            runs = record["runs"]
            if spec["compare"]:
                record["status"] = (
                    ("fallback" if any(run["fallbackCode"] for run in runs) else "success")
                    if all(run["ok"] for run in runs)
                    else "partial_failure"
                    if any(run["ok"] for run in runs)
                    else "failed"
                )
                payload = {
                    "ok": True,
                    "comparison": True,
                    "runs": runs,
                    "requestedProjection": projection if matching else None,
                }
            else:
                payload = runs[0].copy()
                status = 200 if payload["ok"] else 422
                record["status"] = payload["status"]
            payload.update(jobId=job_id, source=source)
        except CONNECTION_ERRORS:
            record["status"] = "client_disconnected"
            return None
        except (TimeoutError, PanoramaError, OSError) as error:
            if isinstance(error, TimeoutError):
                error = PanoramaError("Upload timed out.", code="upload_timeout")
            payload = {
                **public_error(error),
                "jobId": job_id,
                "requestedProjection": record.get("requestedProjection"),
            }
            status = {
                "upload_timeout": 408,
                "job_timeout": 504,
                "unexpected": 500,
                "output_write_failed": 500,
            }.get(payload["code"], 422)
            record["error"] = payload
        except Exception:
            LOGGER.exception("Unexpected local stitching error for job %s", job_id)
            payload = {**public_error(RuntimeError()), "jobId": job_id}
            status = 500
            record["error"] = payload
        finally:
            try:
                for path in raw_paths:
                    path.unlink(missing_ok=True)
                record["elapsedSeconds"] = round(time.perf_counter() - started, 6)
                record["expiresAt"] = time.time() + JOB_TTL_HOURS * 3600
                if job_dir.is_dir():
                    (job_dir / "job.json").write_text(
                        json.dumps(record, ensure_ascii=False), encoding="utf-8"
                    )
                LOGGER.info(
                    "job=%s status=%s seconds=%s code=%s",
                    job_id,
                    record["status"],
                    record["elapsedSeconds"],
                    record.get("error", {}).get("code") or (payload or {}).get("code"),
                )
            except OSError:
                LOGGER.exception("Could not finalize job %s", job_id)
                payload = {**public_error(OSError()), "jobId": job_id}
                status = 500
            finally:
                with self.server.jobs_lock:
                    self.server.active_jobs.discard(job_id)
        try:
            return send(payload, status)
        except CONNECTION_ERRORS:
            return None

    def _serve_file(self, path, cache_control=None, download=False):
        if not path.exists() or not path.is_file():
            return self._not_found()

        try:
            body = path.read_bytes()
        except OSError:
            return self._not_found()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return self._send_file_bytes(body, content_type, cache_control, download)

    def _send_file_bytes(self, body, content_type, cache_control, download):
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(SERVER_HEADER, SERVER_ID)
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="panorama.jpg"')
            if cache_control:
                self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)
        except CONNECTION_ERRORS:
            self.close_connection = True

    def _not_found(self):
        try:
            self.send_response(404)
            self.end_headers()
        except CONNECTION_ERRORS:
            self.close_connection = True

    def _examples_payload(self):
        payload = []
        for example in EXAMPLES:
            payload.append(
                {
                    "id": example["id"],
                    "title": example["title"],
                    "files": [
                        f"/media/{path.relative_to(PROJECT_DIR).as_posix()}"
                        for path in example_paths(example["id"])
                    ],
                }
            )
        return payload

    def _read_multipart(self, content_length):
        header = self.headers
        boundary = header.get_boundary()
        if (
            header.get_content_type() != "multipart/form-data"
            or not boundary
            or not re.fullmatch(r"[ -~]{1,70}", boundary)
            or boundary.endswith(" ")
        ):
            raise PanoramaError("Invalid multipart form.", code="form_invalid")
        marker = b"--" + boundary.encode("ascii")
        body = bytearray()
        deadline = time.monotonic() + UPLOAD_TIMEOUT_SECONDS
        while len(body) < content_length:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            self.connection.settimeout(remaining)
            chunk = self.rfile.read1(min(65536, content_length - len(body)))
            if not chunk:
                raise PanoramaError("Incomplete request body.", code="form_invalid")
            body.extend(chunk)
        self.connection.settimeout(self.timeout)

        if not body.startswith(marker + b"\r\n"):
            if body in (marker + b"--", marker + b"--\r\n"):
                return {}, []
            raise PanoramaError("Invalid multipart form.", code="form_invalid")
        fields, uploads = {}, []
        separator = re.compile(rb"\r\n" + re.escape(marker) + rb"(?=\r\n|--(?:\r\n|$))")
        offset = len(marker) + 2
        for delimiter in separator.finditer(body, offset):
            part_end = delimiter.start()
            header_end = body.find(b"\r\n\r\n", offset, min(part_end, offset + 8192))
            if header_end < 0:
                raise PanoramaError("Invalid multipart headers.", code="form_invalid")
            part_headers = HTTPMessage()
            for line in body[offset:header_end].decode("utf-8", "replace").split("\r\n"):
                key, colon, value = line.partition(":")
                if colon:
                    part_headers[key.strip()] = value.strip()
            disposition = part_headers.get_param("name", header="content-disposition")
            is_file = part_headers.get_filename() is not None
            if part_headers.get_content_disposition() != "form-data":
                raise PanoramaError("Invalid multipart part.", code="form_invalid")
            content = memoryview(body)[header_end + 4 : part_end]
            if disposition == "images" and is_file:
                uploads.append(content)
                if len(uploads) > MAX_IMAGES:
                    raise PanoramaError("Choose at most six images.", code="too_many_images")
            elif disposition in SCALAR_FIELDS and not is_file and len(content) <= 100:
                if disposition in fields:
                    raise PanoramaError("Duplicate multipart field.", code="form_invalid")
                fields[disposition] = bytes(content).decode("utf-8", "replace")
            else:
                raise PanoramaError("Unsupported multipart field.", code="form_invalid")
            offset = delimiter.end()
            if body[offset : offset + 2] == b"--":
                if body[offset + 2 :] not in (b"", b"\r\n"):
                    raise PanoramaError("Invalid closing boundary.", code="form_invalid")
                return fields, uploads
            offset += 2
        raise PanoramaError("Multipart form has no closing boundary.", code="form_invalid")

    def _save_uploads(self, uploads, upload_dir, job_id):
        if not uploads:
            raise PanoramaError("Please upload the photos to stitch.", code="upload_missing")
        if len(uploads) < MIN_IMAGES:
            raise PanoramaError("Choose at least two images.", code="too_few_images")
        for index, data in enumerate(uploads, 1):
            if not data:
                raise PanoramaError(
                    "An uploaded file is empty.", code="upload_not_image", details={"image": index}
                )
        upload_dir.mkdir(parents=True)
        paths = [upload_dir / f"source_{i}.bin" for i in range(1, len(uploads) + 1)]
        try:
            for path, data in zip(paths, uploads, strict=True):
                with path.open("xb") as handle:
                    handle.write(data)
        except OSError:
            for path in paths:
                path.unlink(missing_ok=True)
            raise
        return paths, [f"/generated/{job_id}/image_{i}.png" for i in range(1, len(paths) + 1)]

    def log_message(self, format, *args):
        print(f"[web] {self.address_string()} - {format % args}")


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.connection_slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.job_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)
        self.jobs_lock = threading.Lock()
        self.active_jobs = set()
        self.next_cleanup = 0
        self.lan_qr = None

    def verify_request(self, request, client_address):
        peer = client_address[0]
        return peer.startswith("127.") or (
            self.server_address[0] == "0.0.0.0" and private_ipv4(peer)
        )

    def process_request(self, request, client_address):
        if not self.connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connection_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connection_slots.release()

    def service_actions(self):
        now = time.monotonic()
        if now >= self.next_cleanup:
            self.next_cleanup = now + CLEANUP_INTERVAL_SECONDS
            with self.jobs_lock:
                _sweep_job_dirs(self.active_jobs)

    def handle_error(self, request, client_address):
        # A client that aborts mid-request (RST) can trip an exception in
        # socketserver's own request-reading loop, before our handler code
        # ever runs (e.g. while reading the next request line). That is a
        # normal client disconnect, not a bug, so keep it out of the log.
        exc = sys.exc_info()[1]
        if isinstance(exc, CONNECTION_ERRORS):
            return
        super().handle_error(request, client_address)


def main():
    parser = argparse.ArgumentParser(
        description="Run Panorama Lab on this computer or a private LAN."
    )
    parser.add_argument("legacy_port", nargs="?", type=int)
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--lan-ip", help="Wi-Fi IPv4 to advertise, overriding automatic selection.")
    parser.add_argument(
        "--no-qr", action="store_true", help="Print the LAN address without saving a QR."
    )
    args = parser.parse_args()
    if args.port is not None and args.legacy_port is not None:
        parser.error("Specify the port once.")
    port = args.port if args.port is not None else args.legacy_port
    port = 8000 if port is None else port
    if not 1 <= port <= 65535:
        parser.error("The port must be between 1 and 65535.")
    if args.lan_ip and (args.host != "0.0.0.0" or not private_ipv4(args.lan_ip)):
        parser.error("--lan-ip requires --host 0.0.0.0 and a private IPv4 address.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with QuietThreadingHTTPServer((args.host, port), PanoramaHandler) as server:
        print(f"Local homepage: http://127.0.0.1:{port}/")
        if args.host == "0.0.0.0":
            try:
                address = args.lan_ip or discover_lan_address()
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    probe.bind((address, 0))
            except (OSError, ValueError) as error:
                LOGGER.warning(
                    "LAN address not selected: %s. Restart with the Wi-Fi --lan-ip.", error
                )
            else:
                url = f"http://{address}:{port}/"
                print(f"LAN homepage: {url}")
                print("Use trusted Wi-Fi only. Phone access must be checked from the phone.")
                if not args.no_qr:

                    def announce_qr():
                        try:
                            png = save_verified_qr(url)
                        except (OSError, ValueError, HTTPException) as error:
                            LOGGER.warning("QR not generated: %s", error)
                        else:
                            server.lan_qr = (url, png)
                            print(f"LAN homepage verified on this computer. QR PNG: {png}")
                            print(f"Display the QR on this PC: http://127.0.0.1:{port}/lan")

                    threading.Thread(target=announce_qr, daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Panorama Lab stopped.")


if __name__ == "__main__":
    main()
