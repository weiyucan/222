"""Camera conventions and sampled spherical coverage."""

import cv2
import numpy as np


def attitude(rotation: np.ndarray) -> tuple:
    """Return optical axis and Y-X-Z angles in degrees; roll is undefined at poles."""
    x, y, z = axis = rotation[:, 2]
    horizontal = np.hypot(x, z)
    yaw = np.arctan2(x, z)
    pitch = np.arctan2(-y, horizontal)
    roll = np.arctan2(rotation[1, 0], rotation[1, 1]) if horizontal > 1e-6 else np.nan
    return axis, *np.degrees([yaw, pitch, roll])


def component_indices(component: list[int], original: list[int]) -> list[int]:
    """Translate component indices within a subgroup back to dataset indices."""
    if len(set(component)) != len(component) or any(i < 0 or i >= len(original) for i in component):
        raise ValueError("Invalid Stitcher component")
    return [original[i] for i in component]


def sample_angles(height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel-center latitude and longitude in radians for a 2:1 ERP."""
    if height < 2:
        raise ValueError("ERP height must be at least 2")
    return (0.5 - (np.arange(height) + .5) / height) * np.pi, (
        (np.arange(2 * height) + .5) / (2 * height) - .5
    ) * (2 * np.pi)


def footprints(cameras: list, height: int):
    """Yield each camera's depth-squared contribution, preserving Stage 1 geometry.

    Each camera is (full-resolution K, camera-to-world R, (height, width)).
    """
    lat, lon = (a.astype(np.float32) for a in sample_angles(height))
    rays = np.empty((height, 2 * height, 3), np.float32)
    rays[..., 0] = np.cos(lat[:, None]) * np.sin(lon)
    rays[..., 1] = -np.sin(lat[:, None])
    rays[..., 2] = np.cos(lat[:, None]) * np.cos(lon)
    for matrix, rotation, (h, w) in cameras:
        matrix = matrix.astype(np.float32)
        result = np.empty(rays.shape[:2], np.float32)
        for start in range(0, height, 128):
            rows = slice(start, start + 128)
            x, y, z = (rays[rows] @ rotation.astype(np.float32)).transpose(2, 0, 1)
            positive = z > 1e-4
            depth = np.where(positive, z, 1.)
            u = matrix[0, 0] * x / depth + matrix[0, 2]
            v = matrix[1, 1] * y / depth + matrix[1, 2]
            valid = positive & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
            result[rows] = np.where(valid, np.clip(z, 0., 1.) ** 2, 0.)
        yield result


def area(values: np.ndarray) -> float:
    """Normalize cos(latitude)-weighted sums over the complete ERP."""
    latitude, _ = sample_angles(values.shape[0])
    return float(np.average(values.mean(axis=1), weights=np.cos(latitude)))


def missing_regions(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected missing pixels with periodic longitude."""
    n, labels = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=8)
    parents = list(range(n))

    def root(index: int) -> int:
        while parents[index] != index:
            index = parents[index]
        return index

    for offset in (-1, 0, 1):
        for a, b in zip(labels[max(0, -offset):len(labels)-max(0, offset), 0],
                        labels[max(0, offset):len(labels)-max(0, -offset), -1]):
            if a and b:
                parents[root(a)] = root(b)
    mapped = np.asarray([root(i) for i in range(n)])[labels]
    lat, _ = sample_angles(len(mask))
    weights = np.broadcast_to(np.cos(lat)[:, None], mask.shape)
    counts = np.bincount(mapped.ravel(), weights=weights.ravel(), minlength=n)
    counts[0] = 0
    return mapped, int(np.argmax(counts))


def coverage(cameras: list, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate positive independent footprints and preserve Stage 1 mask threshold."""
    count = np.zeros((height, height * 2), np.uint16)
    weights = np.zeros(count.shape, np.float32)
    for footprint in footprints(cameras, height):
        count += footprint > 0
        weights += footprint
    return count, weights > 1e-6
