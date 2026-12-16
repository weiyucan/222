"""使用 OpenCV Stitcher 拼接多张图片。

示例：
    python image_stitching.py --input ./1.jpg ./2.jpg ./3.jpg ./4.jpg --output ./result/panorama.jpg
    python image_stitching.py --input ./images --output ./result/panorama.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_image_paths(inputs: list[Path]) -> list[Path]:
    """支持传入一个图片目录，或按拼接顺序传入多张图片。"""
    if len(inputs) == 1 and inputs[0].is_dir():
        paths = sorted(
            path for path in inputs[0].iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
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


def crop_to_content(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """裁掉输出外围的纯黑空白区域。"""
    points = cv2.findNonZero(mask)
    if points is None:
        return image
    x, y, width, height = cv2.boundingRect(points)
    return image[y : y + height, x : x + width]


class StitcherError(RuntimeError):
    def __init__(self, status):
        self.status = int(status)
        reasons = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS: "需要更多图片或图片重叠不足",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "单应性估计失败",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "相机参数估计失败",
        }
        reason = reasons.get(status, f"状态码 {status}")
        super().__init__(f"OpenCV Stitcher 拼接失败：{reason}")


def _estimate_cameras(images, require_all):
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    stitcher.setPanoConfidenceThresh(0.8)
    stitcher.setWaveCorrection(True)
    status = stitcher.estimateTransform(images)
    if status != cv2.Stitcher_OK:
        raise StitcherError(status)
    component = [int(index) for index in stitcher.component()]
    if require_all and len(component) != len(images):
        raise StitcherError(cv2.Stitcher_ERR_NEED_MORE_IMGS)
    return stitcher, [images[index] for index in component]


def stitch_with_opencv(images: list[np.ndarray], *, check_canvas=None, require_all=False):
    """使用 OpenCV 的完整全景拼接流程。"""
    stitcher, component = _estimate_cameras(images, require_all)
    if check_canvas:
        _spherical_setup(stitcher, component, check_canvas)
    status, panorama = stitcher.composePanorama()
    if status != cv2.Stitcher_OK or panorama is None or not panorama.size:
        raise StitcherError(status)
    return panorama


def _spherical_setup(stitcher, images, check_canvas):
    cameras = stitcher.cameras()
    # Stitcher 的相机参数是在 workScale 缩小图上估计的；这里要还原到
    # 原始图片尺寸，否则局部接缝会整体错位。
    work_scale = stitcher.workScale()
    scale_up = 1.0 / work_scale
    warped_scale = float(
        np.median([camera.focal for camera in cameras]) * scale_up
    )
    warper = cv2.PyRotationWarper("spherical", warped_scale)
    transforms = []
    for camera in cameras:
        intrinsics = camera.K().astype(np.float32)
        intrinsics[:2, :] *= scale_up
        transforms.append((intrinsics, camera.R))
    if check_canvas:
        rectangles = [
            warper.warpRoi((image.shape[1], image.shape[0]), intrinsics, rotation)
            for image, (intrinsics, rotation) in zip(images, transforms, strict=True)
        ]
        left = min(x for x, _, _, _ in rectangles)
        top = min(y for _, y, _, _ in rectangles)
        check_canvas(
            max(x + width for x, _, width, _ in rectangles) - left,
            max(y + height for _, y, _, height in rectangles) - top,
        )
    return warper, transforms


def stitch_with_local_seam(images: list[np.ndarray], *, check_canvas=None, require_all=False):
    """保留全局相机估计，但对下方近景使用单源接缝，减少桌边重影。"""
    stitcher, images = _estimate_cameras(images, require_all)
    warper, transforms = _spherical_setup(stitcher, images, check_canvas)

    warped_images = []
    corners = []
    masks = []
    for image, (camera_matrix, rotation) in zip(images, transforms, strict=True):
        corner, warped = warper.warp(
            image,
            camera_matrix,
            rotation,
            cv2.INTER_LINEAR,
            cv2.BORDER_REFLECT,
        )
        source_mask = np.full(image.shape[:2], 255, dtype=np.uint8)
        _, warped_mask = warper.warp(
            source_mask,
            camera_matrix,
            rotation,
            cv2.INTER_NEAREST,
            cv2.BORDER_CONSTANT,
        )
        warped_images.append(warped)
        corners.append(corner)
        masks.append(warped_mask)

    # 先用 GraphCut 找较自然的接缝，再单独处理桌面近景。
    seam_finder = cv2.detail.GraphCutSeamFinder("COST_COLOR")
    seam_masks = seam_finder.find(
        [image.astype(np.float32) for image in warped_images],
        corners,
        masks,
    )

    roi = cv2.detail.resultRoi(corners, warped_images)
    roi_x, roi_y, roi_width, roi_height = roi
    if check_canvas:
        check_canvas(roi_width, roi_height)

    # 在全景画布中，为每个有效像素选择投影中心最近的图片。
    # 这样下方桌面不会同时使用两张发生视差的图片。
    owner = np.full((roi_height, roi_width), -1, dtype=np.int32)
    nearest = np.full(owner.shape, np.inf, dtype=np.float32)
    x_coordinates = np.arange(roi_x, roi_x + roi_width, dtype=np.float32)
    offsets = []
    for index, (corner, mask) in enumerate(zip(corners, masks, strict=True)):
        offset_x = int(corner[0] - roi_x)
        offset_y = int(corner[1] - roi_y)
        h, w = mask.shape[:2]
        region = np.s_[offset_y : offset_y + h, offset_x : offset_x + w]
        distance = np.abs(x_coordinates[offset_x : offset_x + w] - (corner[0] + w / 2))
        closest = (mask > 0) & (distance < nearest[region])
        np.copyto(nearest[region], distance, where=closest)
        owner_region = owner[region]
        owner_region[closest] = index
        offsets.append((offset_x, offset_y))
    del nearest
    lower_start = int(roi_height * 0.52)

    local_masks = [mask.get() for mask in seam_masks]
    for index, (mask, (offset_x, offset_y)) in enumerate(
        zip(local_masks, offsets, strict=True)
    ):
        h, w = mask.shape[:2]
        global_owner = owner[offset_y : offset_y + h, offset_x : offset_x + w]
        local_lower = np.arange(offset_y, offset_y + h) >= (
            lower_start + roi_y
        )
        selected = global_owner == index
        mask[local_lower, :] = np.where(
            selected[local_lower, :], 255, 0
        ).astype(np.uint8)

    blender = cv2.detail.MultiBandBlender()
    blender.setNumBands(5)
    blender.prepare(roi)
    for image, mask, corner in zip(warped_images, local_masks, corners, strict=True):
        blender.feed(image.astype(np.int16), mask, corner)
    panorama, panorama_mask = blender.blend(None, None)
    panorama = np.clip(panorama, 0, 255).astype(np.uint8)
    return crop_to_content(panorama, panorama_mask)


def stitch_images(
    inputs: list[Path],
    output_path: Path,
    method: str = "local-seam",
) -> None:
    paths = load_image_paths(inputs)
    images = []

    for path in paths:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"无法读取图片：{path}")
        images.append(image)

    if method == "baseline":
        print("正在使用基线 PANORAMA 拼接...")
        panorama = stitch_with_opencv(images)
    elif method == "local-seam":
        print("正在使用局部接缝优化拼接...")
        panorama = stitch_with_local_seam(images)
    else:
        raise ValueError(f"不支持的拼接方法：{method}")

    if method == "baseline":
        panorama = crop_standard_panorama(panorama)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(output_path.suffix, panorama)
    if not ok:
        raise RuntimeError(f"无法写入输出文件：{output_path}")
    output_path.write_bytes(encoded.tobytes())
    print(f"拼接完成：{output_path}")


def crop_standard_panorama(panorama):
    non_black_mask = np.any(panorama > 2, axis=2).astype(np.uint8)
    return crop_to_content(panorama, non_black_mask)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 OpenCV 拼接多张图片")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        nargs="+",
        help="输入图片目录，或按拼接顺序传入多张图片",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("panorama.jpg"),
        help="输出全景图路径，默认：panorama.jpg",
    )
    parser.add_argument(
        "--method",
        choices=("baseline", "local-seam"),
        default="local-seam",
        help="baseline 为标准拼接，local-seam 为桌面局部接缝优化",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    stitch_images(args.input, args.output, args.method)
