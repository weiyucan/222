"""基于局部特征与单应性变换的多图像拼接。

示例：
    python image_stitching.py --input ./images --output panorama.jpg

图片应当按照从左到右（或从前到后）的顺序放在同一个目录中，
相邻图片之间需要有一定的重叠区域。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def create_feature_detector():
    """优先使用 SIFT；若当前 OpenCV 不支持，则退化为 ORB。"""
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=4000), cv2.NORM_L2, "SIFT"
    return cv2.ORB_create(nfeatures=5000), cv2.NORM_HAMMING, "ORB"


def load_image_paths(input_dir: Path) -> list[Path]:
    paths = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(paths) < 2:
        raise ValueError("输入目录中至少需要两张图片。")
    return paths


def match_images(
    image_a: np.ndarray,
    image_b: np.ndarray,
    detector,
    norm_type: int,
    detector_name: str,
    ratio: float = 0.75,
    min_matches: int = 10,
) -> np.ndarray:
    """计算将 image_b 映射到 image_a 坐标系的单应性矩阵。"""
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)

    keypoints_a, descriptors_a = detector.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = detector.detectAndCompute(gray_b, None)

    if descriptors_a is None or descriptors_b is None:
        raise RuntimeError("无法在图片中提取足够的局部特征。")

    matcher = cv2.BFMatcher(normType=norm_type)
    knn_matches = matcher.knnMatch(descriptors_b, descriptors_a, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) == 2:
            first, second = pair
            if first.distance < ratio * second.distance:
                good_matches.append(first)

    if len(good_matches) < min_matches:
        raise RuntimeError(
            f"有效匹配点只有 {len(good_matches)} 个，少于 {min_matches} 个。"
            "请检查图片顺序、重叠区域和拍摄视角。"
        )

    # src 是 image_b，dst 是 image_a，因此 H 会把 image_b 映射到 image_a。
    src_points = np.float32(
        [keypoints_b[m.queryIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)
    dst_points = np.float32(
        [keypoints_a[m.trainIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        src_points,
        dst_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
    )

    if homography is None or inlier_mask is None:
        raise RuntimeError("无法估计可靠的单应性矩阵。")

    inliers = int(inlier_mask.ravel().sum())
    if inliers < 6:
        raise RuntimeError(f"RANSAC 内点只有 {inliers} 个，单应性估计不可靠。")

    print(
        f"{detector_name}: 有效匹配 {len(good_matches)} 个，"
        f"RANSAC 内点 {inliers} 个"
    )
    return homography


def feather_blend(
    image_a: np.ndarray,
    mask_a: np.ndarray,
    image_b: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """利用距离变换进行简单羽化，减轻接缝突变。"""
    mask_a = (mask_a > 0).astype(np.uint8)
    mask_b = (mask_b > 0).astype(np.uint8)

    distance_a = cv2.distanceTransform(mask_a, cv2.DIST_L2, 5)
    distance_b = cv2.distanceTransform(mask_b, cv2.DIST_L2, 5)
    weight_sum = distance_a + distance_b

    # 避免除零；非重叠区域由对应图片直接覆盖。
    weight_sum[weight_sum == 0] = 1.0
    weight_a = distance_a / weight_sum
    weight_b = distance_b / weight_sum

    # 只存在于单张图片的区域，需要保证权重为 1。
    only_a = (mask_a == 1) & (mask_b == 0)
    only_b = (mask_a == 0) & (mask_b == 1)
    weight_a[only_a], weight_b[only_a] = 1.0, 0.0
    weight_a[only_b], weight_b[only_b] = 0.0, 1.0

    result = (
        image_a.astype(np.float32) * weight_a[..., None]
        + image_b.astype(np.float32) * weight_b[..., None]
    )
    result = np.clip(result, 0, 255).astype(np.uint8)
    result_mask = np.maximum(mask_a, mask_b).astype(np.uint8) * 255
    return result, result_mask


def stitch_pair(
    panorama: np.ndarray,
    panorama_mask: np.ndarray,
    next_image: np.ndarray,
    detector,
    norm_type: int,
    detector_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """把 next_image 拼到当前 panorama 的右侧/周围。"""
    homography = match_images(
        panorama,
        next_image,
        detector,
        norm_type,
        detector_name,
    )

    height_a, width_a = panorama.shape[:2]
    height_b, width_b = next_image.shape[:2]

    corners_a = np.float32(
        [[0, 0], [width_a, 0], [width_a, height_a], [0, height_a]]
    ).reshape(-1, 1, 2)
    corners_b = np.float32(
        [[0, 0], [width_b, 0], [width_b, height_b], [0, height_b]]
    ).reshape(-1, 1, 2)
    warped_corners_b = cv2.perspectiveTransform(corners_b, homography)
    all_corners = np.concatenate([corners_a, warped_corners_b], axis=0)

    x_min, y_min = np.floor(all_corners.min(axis=0).ravel()).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0).ravel()).astype(int)

    translation = np.array(
        [[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64
    )
    output_size = (int(x_max - x_min), int(y_max - y_min))

    panorama_warped = cv2.warpPerspective(panorama, translation, output_size)
    next_warped = cv2.warpPerspective(
        next_image, translation @ homography, output_size
    )

    current_mask_warped = cv2.warpPerspective(
        panorama_mask, translation, output_size, flags=cv2.INTER_NEAREST
    )
    next_mask = np.full((height_b, width_b), 255, dtype=np.uint8)
    next_mask_warped = cv2.warpPerspective(
        next_mask,
        translation @ homography,
        output_size,
        flags=cv2.INTER_NEAREST,
    )

    return feather_blend(
        panorama_warped,
        current_mask_warped,
        next_warped,
        next_mask_warped,
    )


def crop_to_content(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """裁掉透视变换产生的黑色空白边界。"""
    points = cv2.findNonZero(mask)
    if points is None:
        return image
    x, y, width, height = cv2.boundingRect(points)
    return image[y : y + height, x : x + width]


def stitch_images(input_dir: Path, output_path: Path) -> None:
    paths = load_image_paths(input_dir)
    detector, norm_type, detector_name = create_feature_detector()

    first = cv2.imread(str(paths[0]))
    if first is None:
        raise RuntimeError(f"无法读取图片：{paths[0]}")

    panorama = first
    panorama_mask = np.full(first.shape[:2], 255, dtype=np.uint8)

    for path in paths[1:]:
        next_image = cv2.imread(str(path))
        if next_image is None:
            raise RuntimeError(f"无法读取图片：{path}")
        print(f"正在拼接：{path.name}")
        panorama, panorama_mask = stitch_pair(
            panorama,
            panorama_mask,
            next_image,
            detector,
            norm_type,
            detector_name,
        )

    panorama = crop_to_content(panorama, panorama_mask)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), panorama):
        raise RuntimeError(f"无法写入输出文件：{output_path}")
    print(f"拼接完成：{output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 OpenCV 拼接多张图片")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="输入图片目录，图片名排序后作为拼接顺序",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("panorama.jpg"),
        help="输出全景图路径，默认：panorama.jpg",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    stitch_images(args.input, args.output)
