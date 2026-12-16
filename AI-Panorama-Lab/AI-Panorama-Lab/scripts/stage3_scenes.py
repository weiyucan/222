"""Deterministic image input for the stage 3 experiments."""

import math

import cv2
import numpy as np

from panorama_stitching.pipeline import example_paths

SEEDS = (7, 19, 41, 73, 101)
OVERLAPS = (10, 15, 20, 30, 40, 50)
TEXTURES = {"natural": 0.0, "low": 0.35, "medium": 0.65, "high": 0.92}
CROP_WIDTH, CROP_HEIGHT = 400, 280
SWEEP_FOCAL = 320.0
SWEEP_YAWS = (-45, -15, 15, 45)
PERMUTATION_SEEDS = (13, 37, 61)


def input_orders(count):
    orders = [tuple(range(count))]
    for seed in PERMUTATION_SEEDS:
        order = tuple(int(i) for i in np.random.default_rng(seed).permutation(count))
        if order not in orders:
            orders.append(order)
    return orders


def textured_image(width, height, seed):
    rng = np.random.default_rng(seed)
    coarse = rng.integers(40, 210, (max(height // 32, 2), max(width // 32, 2)), dtype=np.uint8)
    image = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(width * height // 430):
        x, y = (int(value) for value in rng.integers([0, 0], [width, height]))
        size = int(rng.integers(2, 15))
        colour = int(rng.integers(10, 245))
        if rng.random() < 0.5:
            cv2.circle(image, (x, y), size, colour, int(rng.choice([-1, 1, 2])), cv2.LINE_AA)
        else:
            end = (x + size, y + int(rng.integers(-15, 16)))
            cv2.line(image, (x, y), end, colour, int(rng.integers(1, 4)), cv2.LINE_AA)
    return image


def _write_frames(directory, frames):
    directory.mkdir(parents=True, exist_ok=False)
    paths = []
    for index, image in enumerate(frames, start=1):
        path = directory / f"frame_{index}.png"
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise RuntimeError(f"Could not encode {path}")
        path.write_bytes(encoded.tobytes())
        paths.append(path)
    return paths


def crop_scene(directory, overlap, texture, seed):
    stride = round(CROP_WIDTH * (1 - overlap / 100))
    starts = [i * stride for i in range(4)]
    width = starts[-1] + CROP_WIDTH
    image = textured_image(width, CROP_HEIGHT, seed)
    level = TEXTURES[texture]
    if level:
        # Periodic structure coexists with a non-repeating scene, including at the high level.
        tile = textured_image(112, CROP_HEIGHT, seed + 1000)
        pattern = np.tile(tile, (1, math.ceil(width / tile.shape[1])))[:, :width]
        image = cv2.addWeighted(image, 1 - level, pattern, level, 0)
    frames = [image[:, offset : offset + CROP_WIDTH] for offset in starts]
    name = f"crop_{overlap:02d}_{texture}_{seed}"
    return name, _write_frames(directory / name, frames), starts


def rotating_scene(directory):
    # Same camera yaw and intrinsics as the upstream rotating_sweep test fixture.
    focal, width, height = SWEEP_FOCAL, 420, 320
    scene_w = 2 * int(focal * math.tan(math.pi / 4 + math.atan(width / (2 * focal)))) + 1
    scene_h = 2 * int(focal * math.tan(math.atan(height / (2 * focal)) + 0.25)) + 1
    image = textured_image(scene_w, scene_h, SEEDS[0])

    def intrinsics(w, h):
        return np.array([[focal, 0.0, w / 2], [0.0, focal, h / 2], [0.0, 0.0, 1.0]])

    frames = []
    scene_inverse = np.linalg.inv(intrinsics(scene_w, scene_h))
    for yaw in SWEEP_YAWS:
        angle = math.radians(yaw)
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        transform = intrinsics(width, height) @ rotation.T @ scene_inverse
        frames.append(cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_AREA))
    return _write_frames(directory / "rotating_sweep", frames)


def bundled_scenes():
    return {name: list(example_paths(name)) for name in ("balcony", "clock", "school", "street")}
