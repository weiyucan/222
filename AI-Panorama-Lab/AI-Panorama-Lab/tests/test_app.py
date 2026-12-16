import http.client
import http.cookiejar
import json
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import pytest

import app
from panorama_stitching.pipeline import MAX_IMAGES, example_paths


def _upload_body(multipart_body, paths):
    """A multipart upload carrying one `images` field per photo."""
    return multipart_body(
        {"mode": "upload"},
        {"images": [(path.name, path.read_bytes()) for path in paths]},
    )


def _post(live_server, body, content_type, opener=None):
    request = urllib.request.Request(
        f"{live_server}/api/stitch", data=body, headers={"Content-Type": content_type}
    )
    open_request = opener.open if opener else urllib.request.urlopen
    with open_request(request) as resp:
        return resp.status, json.loads(resp.read())


def _post_expecting_error(live_server, body, content_type):
    request = urllib.request.Request(
        f"{live_server}/api/stitch", data=body, headers={"Content-Type": content_type}
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(request)
    return exc_info.value.code, json.loads(exc_info.value.read())


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    output_dir = tmp_path / "web_outputs"
    upload_dir = tmp_path / "web_uploads"
    output_dir.mkdir()
    upload_dir.mkdir()

    # Keep everything the tests write out of the real project directories.
    monkeypatch.setattr(app, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(app, "UPLOAD_DIR", upload_dir)
    monkeypatch.setitem(app.MEDIA_ROOTS, "web_outputs", output_dir)
    monkeypatch.setitem(app.MEDIA_ROOTS, "web_uploads", upload_dir)

    server = app.QuietThreadingHTTPServer(("127.0.0.1", 0), app.PanoramaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_get_index(live_server):
    with urllib.request.urlopen(f"{live_server}/") as resp:
        assert resp.status == 200
        assert resp.headers.get_content_type() == "text/html"
        assert b'<meta name="panorama-backend" content="server">' in resp.read()


def test_rejects_nonlocal_host_and_foreign_origin(live_server, multipart_body):
    request = urllib.request.Request(f"{live_server}/", headers={"Host": "example.test"})
    with pytest.raises(urllib.error.HTTPError) as external:
        urllib.request.urlopen(request)
    assert external.value.code == 403
    body, content_type = multipart_body({"mode": "example"}, {})
    request = urllib.request.Request(
        f"{live_server}/api/stitch",
        data=body,
        headers={"Origin": "http://example.test", "Content-Type": content_type},
    )
    with pytest.raises(urllib.error.HTTPError) as cross_site:
        urllib.request.urlopen(request)
    assert cross_site.value.code == 403


def test_streaming_example_reports_real_stages_and_applied_options(live_server, multipart_body):
    body, content_type = multipart_body(
        {"mode": "example", "example": "clock", "scoring": "overlap_grid", "projection": "planar"},
        {},
    )
    request = urllib.request.Request(
        f"{live_server}/api/stitch",
        data=body,
        headers={"Content-Type": content_type, "Accept": "application/x-ndjson"},
    )
    with urllib.request.urlopen(request) as reply:
        assert reply.headers.get_content_type() == "application/x-ndjson"
        messages = [json.loads(line) for line in reply if line.strip()]
    stages = [message["stage"] for message in messages[:-1]]
    assert stages == [
        "inputs",
        "features",
        "features",
        "matching",
        "homography",
        "blending",
        "saving",
    ]
    result = messages[-1]
    assert result["ok"] is True
    assert result["metrics"]["scoring"] == "overlap_grid"
    assert result["metrics"]["projection"] == "planar"
    assert result["metrics"]["projectionFallbackCode"] is None


def test_unknown_stitch_configuration_is_rejected(live_server, multipart_body):
    body, content_type = multipart_body({"mode": "example", "scoring": "invalid"}, {})
    status, result = _post_expecting_error(live_server, body, content_type)
    assert status == 422
    assert result["code"] == "form_invalid"


def test_streamed_cylindrical_fallback_reports_actual_projection(
    live_server, multipart_body, monkeypatch
):
    from panorama_stitching import pipeline
    from web_jobs import run_job

    def reject_cylinder(*_args):
        raise pipeline.PanoramaError("Injected cylinder failure.", code="homography_failed")

    monkeypatch.setattr(pipeline, "_cylindrical_chain", reject_cylinder)
    monkeypatch.setattr(app, "run_isolated", lambda spec, publish, _timeout: run_job(spec, publish))
    body, content_type = multipart_body(
        {"mode": "example", "example": "clock", "scoring": "improved", "projection": "cylindrical"},
        {},
    )
    request = urllib.request.Request(
        f"{live_server}/api/stitch",
        data=body,
        headers={"Content-Type": content_type, "Accept": "application/x-ndjson"},
    )
    with urllib.request.urlopen(request) as reply:
        result = [json.loads(line) for line in reply if line.strip()][-1]
    assert result["ok"] is True
    assert result["metrics"]["projection"] == "planar"
    assert result["metrics"]["projectionFallbackCode"] == "homography_failed"


def test_get_examples(live_server):
    with urllib.request.urlopen(f"{live_server}/api/examples") as resp:
        assert resp.status == 200
        payload = json.loads(resp.read())
    assert len(payload["examples"]) == 4
    assert all(len(example["files"]) >= 2 for example in payload["examples"])


def test_media_app_py_not_served(live_server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{live_server}/media/app.py")
    assert exc_info.value.code == 404


def test_media_image_served(live_server):
    with urllib.request.urlopen(f"{live_server}/media/images/Clock/sol1.jpg") as resp:
        assert resp.status == 200
        assert resp.headers.get_content_type() == "image/jpeg"
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"


def test_media_path_traversal_blocked(live_server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{live_server}/media/../app.py")
    assert exc_info.value.code == 404


def test_stitch_content_length_too_large(live_server):
    parts = urlsplit(live_server)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
    try:
        conn.putrequest("POST", "/api/stitch")
        conn.putheader("Content-Type", "multipart/form-data; boundary=x")
        conn.putheader("Content-Length", str(app.MAX_UPLOAD_BYTES + 1))
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
        payload = json.loads(resp.read())
    finally:
        conn.close()

    assert payload["ok"] is False
    assert payload["code"] == "upload_too_large"


def test_stitch_without_content_length(live_server):
    """No Content-Length at all: a request-level 400 that still carries a code."""
    parts = urlsplit(live_server)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
    try:
        conn.putrequest("POST", "/api/stitch", skip_accept_encoding=True)
        conn.putheader("Content-Type", "multipart/form-data; boundary=x")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 400
        payload = json.loads(resp.read())
    finally:
        conn.close()

    assert payload["ok"] is False
    assert payload["code"] == "form_invalid"


@pytest.mark.parametrize(
    "options",
    [
        {"workflow": "unknown"},
        {"workflow": "opencv", "opencv_method": "unknown"},
        {"workflow": "opencv", "projection": "planar"},
        {"workflow": "matching", "opencv_method": "baseline"},
    ],
)
def test_incompatible_workflow_options(live_server, multipart_body, options):
    body, content_type = multipart_body({"mode": "example", **options}, {})
    status, payload = _post_expecting_error(live_server, body, content_type)
    assert (status, payload["code"]) == (422, "form_invalid")


def test_workflow_comparison_returns_owned_results_from_one_upload(live_server, multipart_body):
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    form = {
        "compare": "workflows",
        "scoring": "improved",
        "projection": "planar",
        "opencv_method": "baseline",
    }
    files = {"images": [(path.name, path.read_bytes()) for path in example_paths("clock")]}
    body, content_type = multipart_body(form, files)
    status, payload = _post(live_server, body, content_type, opener)
    assert status == 200
    matching, opencv = payload["runs"]
    assert (matching["workflow"], matching["method"]) == ("matching", "improved")
    assert matching["actualProjection"] == "planar"
    assert matching["files"]["ransac"]
    assert (opencv["workflow"], opencv["method"]) == ("opencv", "baseline")
    assert opencv["actualProjection"] == "spherical"
    assert opencv["requestedProjection"] is None
    assert opencv["scoring"] is None
    assert "order" not in opencv["metrics"]
    assert opencv["files"].keys() == {"panorama"}
    assert matching["maxInputSide"] == opencv["maxInputSide"]
    for run in (matching, opencv):
        assert run["ok"] is True
        assert run["metrics"]["imageCount"] == 2
        assert run["elapsedSeconds"] > 0
        url = f"{live_server}{run['files']['panorama']}?download=1"
        with opener.open(url) as result:
            assert result.headers["Content-Disposition"].startswith("attachment")
            assert result.read().startswith(b"\xff\xd8")
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(url)
        assert exc.value.code == 404
    record_path = app.OUTPUT_DIR / payload["jobId"] / "job.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert len(record["inputs"]) == len(payload["source"]) == 2
    assert record["status"] == "success"


def test_opencv_local_seam_respects_canvas_limit(live_server, multipart_body, monkeypatch):
    monkeypatch.setattr(app, "MAX_CANVAS_PIXELS", 10)
    fields = {
        "mode": "example", "example": "clock", "workflow": "opencv", "opencv_method": "local-seam",
    }
    body, content_type = multipart_body(fields, {})
    status, payload = _post_expecting_error(live_server, body, content_type)
    assert (status, payload["code"], payload["status"]) == (422, "opencv_canvas_limit", "failed")
    assert payload["method"] == "local-seam"
    assert payload["actualProjection"] is None
    assert "files" not in payload


def test_stitch_example_mode(live_server, multipart_body):
    """The bundled examples run through the set pipeline, so their reply is
    shaped exactly like an upload of two photos."""
    body, content_type = multipart_body({"mode": "example", "example": "clock"}, {})
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    status, payload = _post(live_server, body, content_type, opener)

    assert status == 200
    assert payload["ok"] is True
    assert payload["metrics"]["imageCount"] == 2
    assert len(payload["source"]) == 2

    files = payload["files"]
    assert files["pairs"] == [[1, 2]]
    assert len(files["keypoints"]) == 2
    assert len(files["matches"]) == len(files["ransac"]) == 1
    assert files["panorama"].startswith(f"/generated/{payload['jobId']}/")

    with opener.open(f"{live_server}{files['panorama']}") as file_resp:
        assert file_resp.status == 200
        assert file_resp.headers.get("Cache-Control") == "no-store"
        assert file_resp.headers.get("Content-Disposition") is None
    with opener.open(f"{live_server}{files['panorama']}?download=1") as download:
        assert download.headers.get("Content-Disposition") == 'attachment; filename="panorama.jpg"'
    with pytest.raises(urllib.error.HTTPError) as unauthorized:
        urllib.request.urlopen(f"{live_server}{files['panorama']}?download=1")
    assert unauthorized.value.code == 404


def test_stitch_upload_image_set(live_server, multipart_body, crop_set_paths):
    """Three photos through the repeated `images` field, in no particular order."""
    body, content_type = _upload_body(multipart_body, list(reversed(crop_set_paths)))
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    status, payload = _post(live_server, body, content_type, opener)

    assert status == 200
    assert payload["ok"] is True
    assert payload["metrics"]["imageCount"] == 3
    assert len(payload["metrics"]["keypoints"]) == 3
    assert len(payload["source"]) == 3

    files = payload["files"]
    assert len(files["keypoints"]) == 3
    assert len(files["matches"]) == len(files["ransac"]) == len(files["pairs"]) == 2
    for url in [files["panorama"], *files["keypoints"], *files["matches"], *files["ransac"]]:
        with opener.open(f"{live_server}{url}") as file_resp:
            assert file_resp.status == 200


def test_stitch_upload_single_image_rejected(live_server, multipart_body, crop_set_paths):
    body, content_type = _upload_body(multipart_body, crop_set_paths[:1])
    status, payload = _post_expecting_error(live_server, body, content_type)

    assert status == 422
    assert payload["ok"] is False
    assert payload["code"] == "too_few_images"


def test_stitch_upload_too_many_images_rejected(live_server, multipart_body, crop_set_paths):
    body, content_type = _upload_body(multipart_body, [crop_set_paths[0]] * (MAX_IMAGES + 1))
    status, payload = _post_expecting_error(live_server, body, content_type)

    assert status == 422
    assert payload["code"] == "too_many_images"


def test_stitch_upload_without_images_rejected(live_server, multipart_body):
    body, content_type = multipart_body({"mode": "upload"}, {})
    status, payload = _post_expecting_error(live_server, body, content_type)

    assert status == 422
    assert payload["code"] == "upload_missing"


def test_stitch_upload_non_image_rejected(live_server, multipart_body):
    body, content_type = multipart_body(
        {"mode": "upload"},
        {"images": [("first.txt", b"not an image"), ("second.txt", b"not an image either")]},
    )
    status, payload = _post_expecting_error(live_server, body, content_type)

    assert status == 422
    assert payload["ok"] is False
    assert payload["code"] == "upload_not_image"
    # The reply names which of the uploaded files could not be decoded.
    assert payload["details"] == {"image": 1}


def test_health_and_busy_limit(live_server, multipart_body, monkeypatch):
    entered = threading.Event()
    finish = threading.Event()

    def hold(_spec, _publish, _timeout):
        entered.set()
        assert finish.wait(8)
        raise app.PanoramaError("Stopped test job.", code="job_timeout")

    monkeypatch.setattr(app, "run_isolated", hold)
    body, content_type = multipart_body({"mode": "example"}, {})
    with urllib.request.urlopen(f"{live_server}/api/health") as response:
        assert json.load(response) == {"ok": True, "status": "ready", "activeJobs": 0}
    first = []
    thread = threading.Thread(
        target=lambda: first.append(_post_expecting_error(live_server, body, content_type))
    )
    thread.start()
    try:
        assert entered.wait(5)
        with urllib.request.urlopen(f"{live_server}/api/health") as response:
            assert json.load(response)["activeJobs"] == 1
        status, payload = _post_expecting_error(live_server, body, content_type)
        assert (status, payload["code"]) == (503, "server_busy")
    finally:
        finish.set()
        thread.join(timeout=10)
    assert first[0][0] == 504


def test_worker_timeout_releases_job_slot(live_server, multipart_body, monkeypatch):
    monkeypatch.setattr(app, "JOB_TIMEOUT_SECONDS", 0.01)
    body, content_type = multipart_body({"mode": "example"}, {})
    for _ in range(2):
        status, payload = _post_expecting_error(live_server, body, content_type)
        assert (status, payload["code"]) == (504, "job_timeout")
        archive = app.OUTPUT_DIR / payload["jobId"] / "job.json"
        assert json.loads(archive.read_text())["error"]["code"] == "job_timeout"


def test_empty_image_and_decoded_pixel_limit(
    live_server, multipart_body, crop_set_paths, monkeypatch
):
    image = crop_set_paths[0].read_bytes()
    body, content_type = multipart_body(
        {"mode": "upload"}, {"images": [("empty.jpg", b""), ("ok.jpg", image)]}
    )
    assert _post_expecting_error(live_server, body, content_type)[1]["code"] == "upload_not_image"
    monkeypatch.setattr(app, "MAX_IMAGE_PIXELS", 1_000)
    body, content_type = multipart_body(
        {"scoring": "original"}, {"images": [("ok.jpg", image)] * 2}
    )
    status, payload = _post_expecting_error(live_server, body, content_type)
    assert (status, payload["code"], payload["details"]) == (
        422,
        "upload_pixel_limit",
        {"image": 1},
    )


def test_comparison_uses_one_upload_and_job_files_are_owner_scoped(
    live_server, multipart_body, crop_set_paths
):
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    upload = [
        (f"../untrusted-{index}.txt", path.read_bytes())
        for index, path in enumerate(crop_set_paths)
    ]
    body, content_type = multipart_body(
        {"compare": "1", "projection": "planar"}, {"images": upload}
    )
    _, first = _post(live_server, body, content_type, opener)
    _, second = _post(live_server, body, content_type, opener)
    assert first["jobId"] != second["jobId"]
    assert first["comparison"] is True
    assert [run["scoring"] for run in first["runs"]] == ["original", "improved"]
    for run in first["runs"]:
        assert run["ok"] is True
        assert run["requestedProjection"] == run["actualProjection"] == "planar"
        assert run["elapsedSeconds"] > 0
        assert run["metrics"]["imageCount"] == 3
        with opener.open(f"{live_server}{run['files']['panorama']}") as response:
            assert response.read().startswith(b"\xff\xd8")
    record = json.loads((app.OUTPUT_DIR / first["jobId"] / "job.json").read_text())
    assert len(record["inputs"]) == 3
    assert all(photo["format"] == "JPEG" for photo in record["inputs"])
    for old, new in zip(first["runs"], second["runs"], strict=True):
        assert old["files"]["panorama"] != new["files"]["panorama"]
    assert not list((app.UPLOAD_DIR / first["jobId"]).glob("*.bin"))
    with opener.open(f"{live_server}{first['source'][0]}") as response:
        assert response.read().startswith(b"\x89PNG")
    wrong_owner = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    _post(live_server, body, content_type, wrong_owner)
    for location, requester in (
        (first["runs"][0]["files"]["panorama"], wrong_owner),
        (first["source"][0], wrong_owner),
        (f"/generated/{first['jobId']}/job.json", opener),
    ):
        with pytest.raises(urllib.error.HTTPError) as exc:
            requester.open(f"{live_server}{location}")
        assert exc.value.code == 404


def test_cleanup_only_removes_expired_inactive_jobs(live_server, monkeypatch):
    import os
    from pathlib import Path

    expired, active = "b" * 32, "c" * 32
    timestamp = time.time() - 25 * 3600
    for name in (expired, active, "historical_data"):
        path = Path(app.OUTPUT_DIR) / name
        path.mkdir()
        os.utime(path, (timestamp, timestamp))
    app._sweep_job_dirs({active})
    assert not (app.OUTPUT_DIR / expired).exists()
    assert (app.OUTPUT_DIR / active).exists()
    assert (app.OUTPUT_DIR / "historical_data").exists()


def test_stitch_downscales_large_inputs(live_server, multipart_body, monkeypatch):
    # The clock pair is 1300 px wide; with a 600 px cap the server must
    # scale both inputs down and report the factor it used.
    monkeypatch.setattr(app, "MAX_INPUT_SIDE", 600)
    body, content_type = multipart_body({"mode": "example", "example": "clock"}, {})
    _status, payload = _post(live_server, body, content_type)

    assert payload["ok"] is True
    assert 0 < payload["metrics"]["inputScale"] < 1
    assert payload["metrics"]["panoramaWidth"] < 1300


def test_images_served_site_relative(live_server):
    with urllib.request.urlopen(f"{live_server}/images/Clock/sol1.jpg") as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type") == "image/jpeg"


def test_static_examples_match_pipeline():
    # static/app.js carries a copy of EXAMPLES for the server-less (Pyodide) mode.
    import re

    from panorama_stitching import pipeline

    source = (pipeline.PROJECT_DIR / "static" / "app.js").read_text(encoding="utf-8")
    pattern = re.compile(
        r'id: "(?P<id>\w+)", title: "(?P<title>[^"]+)", folder: "(?P<folder>[^"]+)", '
        r"files: \[(?P<files>[^\]]*)\]"
    )
    found = [
        {
            "id": m["id"],
            "title": m["title"],
            "folder": m["folder"],
            "files": re.findall(r'"([^"]+)"', m["files"]),
        }
        for m in pattern.finditer(source)
    ]
    expected = [
        {k: example[k] for k in ("id", "title", "folder", "files")} for example in pipeline.EXAMPLES
    ]
    assert found == expected
