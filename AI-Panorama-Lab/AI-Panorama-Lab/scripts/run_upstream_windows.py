"""Run the upstream CLI or tests with a Windows OpenCV path adapter."""

import argparse
import os
import sys
from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import cv2


def _relative_ascii_path(filename):
    path = os.fspath(filename)
    if path.isascii() or not os.path.isabs(path):
        return path

    try:
        relative_path = os.path.relpath(path)
    except ValueError:
        return path
    return relative_path if relative_path.isascii() else path


def _adapt_path(function):
    @wraps(function)
    def call(filename, *args, **kwargs):
        return function(_relative_ascii_path(filename), *args, **kwargs)

    return call


@contextmanager
def adapt_opencv_paths():
    if sys.platform != "win32":
        yield
        return

    with (
        patch.object(cv2, "imread", _adapt_path(cv2.imread)),
        patch.object(cv2, "imwrite", _adapt_path(cv2.imwrite)),
    ):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("command", choices=("cli", "pytest", "web"))
    command, args = parser.parse_known_args()
    if command.command == "web":
        from app import main as serve

        sys.argv[1:] = args
        with adapt_opencv_paths():
            return serve()
    if command.command == "cli":
        from panorama_stitching.cli import main as upstream_main
    else:
        from pytest import main as upstream_main

    with adapt_opencv_paths():
        return upstream_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
