from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

try:
    from .config import IMAGE_EXTENSIONS
except ImportError:
    from config import IMAGE_EXTENSIONS

def natural_sort_key(path: Path) -> list[object]:
    """让 1.jpg, 2.jpg, 10.jpg 按数字顺序排列。"""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def load_image_paths(inputs: list[Path]) -> list[Path]:
    """支持传入一个图片目录，或按拼接顺序传入多张图片。"""
    if len(inputs) == 1 and inputs[0].is_dir():
        paths = sorted(
            (
                path for path in inputs[0].iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=natural_sort_key,
        )
    else:
        paths = inputs
        invalid_paths = [
            path for path in paths
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS
        ]
        if invalid_paths:
            invalid = ", ".join(str(path) for path in invalid_paths)
            raise ValueError(f"以下输入不是有效图片文件：{invalid}")

    if len(paths) < 2:
        raise ValueError("至少需要两张图片。")
    return paths


def read_image(path: Path) -> np.ndarray | None:
    """兼容 Windows 中文路径的图片读取。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_images(paths: list[Path]) -> list[np.ndarray]:
    images = []
    for path in paths:
        image = read_image(path)
        if image is None:
            raise RuntimeError(f"无法读取图片：{path}")
        images.append(image)
    return images


