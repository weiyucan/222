import cv2
import numpy as np
import pytest

from scripts import lan_qr


@pytest.mark.parametrize(
    "url",
    [
        "http://0.0.0.0:8000/",
        "http://127.0.0.1:8000/",
        "http://8.8.8.8/",
        "http://192.168.1.2:8000/other",
        "http://192.168.1.2:0/",
        "http://192.168.1.2:8000/?test=1",
    ],
)
def test_qr_disallows_non_lan_or_non_homepage_url(url):
    with pytest.raises(ValueError):
        lan_qr.homepage_url(url)


def test_failed_verification_does_not_replace_qr(tmp_path, monkeypatch):
    output = tmp_path / "qr.png"
    output.write_bytes(b"previous file")

    def offline(_url):
        raise OSError("offline")

    monkeypatch.setattr(lan_qr, "verify_homepage", offline)
    with pytest.raises(OSError):
        lan_qr.save_verified_qr("http://192.168.1.2:8000", output)
    assert output.read_bytes() == b"previous file"


def test_verified_png_encodes_homepage(tmp_path, monkeypatch):
    pytest.importorskip("qrcode")
    checked = []
    monkeypatch.setattr(lan_qr, "verify_homepage", checked.append)
    address = "http://192.168.1.2:8000/"
    image = lan_qr.save_verified_qr(address, tmp_path / "qr.png")
    array = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    content, _, _ = cv2.QRCodeDetector().detectAndDecode(array)
    assert checked == [address]
    assert content == address
