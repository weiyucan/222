"""Verify the local panorama homepage over IPv4 and save its QR code."""

import argparse
import http.client
import ipaddress
import json
import os
import socket
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

PRIVATE_NETWORKS = tuple(
    ipaddress.IPv4Network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "web_access"
SERVER_HEADER = "X-Panorama-Backend"
SERVER_ID = "opencv"


def private_ipv4(value):
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError:
        return False
    return any(address in network for network in PRIVATE_NETWORKS)


def discover_lan_address():
    # A UDP connect selects a local source address without sending packets.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect(("192.168.0.1", 9))
            address = route.getsockname()[0]
            if private_ipv4(address):
                return address
    except OSError:
        pass
    candidates = {
        item[4][0]
        for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        if private_ipv4(item[4][0])
    }
    if len(candidates) != 1:
        raise ValueError("Select the Wi-Fi IPv4 from ipconfig using --lan-ip.")
    return candidates.pop()


def homepage_url(url):
    try:
        parsed = urlsplit(url)
        port = parsed.port if parsed.port is not None else 80
        if (
            parsed.scheme != "http"
            or not private_ipv4(parsed.hostname)
            or not port
            or parsed.username is not None
            or parsed.password is not None
            or parsed.netloc != parsed.hostname + (f":{port}" if parsed.port is not None else "")
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
    except ValueError:
        raise ValueError(
            "Use the homepage URL with a private IPv4, such as http://192.168.1.5:8000/."
        ) from None
    return f"http://{parsed.netloc}/"


def verify_homepage(url):
    parsed = urlsplit(homepage_url(url))
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=3)
    try:
        connection.request("GET", "/api/health")
        health = connection.getresponse()
        ready = (
            health.status == 200
            and health.getheader(SERVER_HEADER) == SERVER_ID
            and json.loads(health.read(4096)).get("ok") is True
        )
        connection.close()
        connection.request("GET", "/")
        home = connection.getresponse()
        if not ready or home.status != 200 or home.getheader(SERVER_HEADER) != SERVER_ID:
            raise ValueError(
                "The address did not return the Panorama Lab health check and homepage."
            )
    finally:
        connection.close()


def save_verified_qr(url, out=None):
    url = homepage_url(url)
    verify_homepage(url)
    try:
        import qrcode
    except ImportError as error:
        raise ValueError(
            "Install the QR dependency with pip install -r requirements-web-lan.txt."
        ) from error
    address = urlsplit(url)
    out = out or DEFAULT_DIRECTORY / f"panorama-{address.hostname}-{address.port or 80}.png"
    if out.suffix.lower() != ".png":
        raise ValueError("The QR destination must end with .png.")
    out.parent.mkdir(parents=True, exist_ok=True)
    code = qrcode.QRCode(box_size=12, border=4)
    code.add_data(url)
    picture = code.make_image()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".png", delete=False) as handle:
            temporary = Path(handle.name)
            picture.save(handle, format="PNG")
        os.replace(temporary, out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return out.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="The computer's private IPv4 homepage URL.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        path = save_verified_qr(args.url, args.out)
    except (OSError, ValueError, http.client.HTTPException) as error:
        parser.exit(
            2, f"QR not generated: {error}\nCheck the LAN address, listening port and firewall.\n"
        )
    print(f"Verified on this computer: {homepage_url(args.url)}")
    print(f"QR PNG: {path}")
    print("Phone access still needs to be checked from the same Wi-Fi.")


if __name__ == "__main__":
    main()
