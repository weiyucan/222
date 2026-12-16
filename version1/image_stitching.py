"""使用 OpenCV Stitcher 拼接多张图片。

示例：
    python image_stitching.py --input ./1.jpg ./2.jpg ./3.jpg ./4.jpg --output ./result/panorama.jpg
    python image_stitching.py --input ./images --output ./result/panorama.jpg
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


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


def crop_to_content(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """裁掉输出外围的纯黑空白区域。"""
    points = cv2.findNonZero(mask)
    if points is None:
        return image
    x, y, width, height = cv2.boundingRect(points)
    return image[y : y + height, x : x + width]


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


def estimate_source_to_target_homography(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray | None:
    """估计 source 到 target 的单应性，用于比较相邻图片的差异。"""
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=5000)
        norm = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=8000)
        norm = cv2.NORM_HAMMING

    source_keypoints, source_descriptors = detector.detectAndCompute(
        cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), None
    )
    target_keypoints, target_descriptors = detector.detectAndCompute(
        cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), None
    )
    if source_descriptors is None or target_descriptors is None:
        return None

    matches = cv2.BFMatcher(norm).knnMatch(
        source_descriptors,
        target_descriptors,
        k=2,
    )
    good_matches = [
        first
        for pair in matches
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < 0.72 * second.distance
    ]
    if len(good_matches) < 12:
        return None

    source_points = np.float32(
        [source_keypoints[match.queryIdx].pt for match in good_matches]
    )
    target_points = np.float32(
        [target_keypoints[match.trainIdx].pt for match in good_matches]
    )
    homography, inlier_mask = cv2.findHomography(
        source_points,
        target_points,
        cv2.RANSAC,
        5.0,
    )
    if homography is None or inlier_mask is None:
        return None
    if int(inlier_mask.sum()) < 10:
        return None
    return homography


def build_comparison_masks(
    images: list[np.ndarray],
    use_hand_fallback: bool = False,
    luma_scale: float = 1.0,
    chroma_scale: float = 1.0,
) -> list[np.ndarray]:
    """通过相邻图片对比，屏蔽中间图片中只出现一次的动态物体。"""
    if not all(np.isfinite(x) and x > 0 for x in (luma_scale, chroma_scale)):
        raise ValueError("亮度和色度的阈值倍率必须是有限正数")
    masks = [
        np.full(image.shape[:2], 255, dtype=np.uint8)
        for image in images
    ]
    if len(images) < 3:
        return masks

    # 当前场景中误入物体位于中间图片；对每个内部图片都使用左右邻居
    # 进行比较，后续可以扩展到更长的普通拼接序列。
    for index in range(1, len(images) - 1):
        target = images[index]
        height, width = target.shape[:2]
        target_gray = cv2.GaussianBlur(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), (0, 0), 2.0)
        target_chroma = cv2.GaussianBlur(
            cv2.cvtColor(target, cv2.COLOR_BGR2YCrCb)[:, :, 1:], (0, 0), 2.0
        )
        difference_masks = []
        for neighbor_index in (index - 1, index + 1):
            homography = estimate_source_to_target_homography(
                images[neighbor_index],
                target,
            )
            if homography is None:
                continue
            aligned_neighbor = cv2.warpPerspective(
                images[neighbor_index],
                homography,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            source_valid = cv2.warpPerspective(
                np.full(images[neighbor_index].shape[:2], 255, dtype=np.uint8),
                homography,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
            )
            aligned_gray = cv2.cvtColor(
                aligned_neighbor,
                cv2.COLOR_BGR2GRAY,
            )
            difference = cv2.absdiff(
                target_gray,
                cv2.GaussianBlur(aligned_gray, (0, 0), 2.0),
            )
            valid = source_valid > 220
            valid_values = difference[valid]
            if valid_values.size == 0:
                continue
            threshold = luma_scale * max(
                28.0,
                float(np.percentile(valid_values, 88)),
            )
            aligned_chroma = cv2.GaussianBlur(
                cv2.cvtColor(aligned_neighbor, cv2.COLOR_BGR2YCrCb)[:, :, 1:],
                (0, 0), 2.0,
            )
            delta = cv2.absdiff(target_chroma, aligned_chroma).astype(np.float32)
            chroma_difference = np.hypot(delta[:, :, 0], delta[:, :, 1])
            chroma_threshold = chroma_scale * max(
                16.0, float(np.percentile(chroma_difference[valid], 88))
            )
            candidate = (difference > threshold) | (chroma_difference > chroma_threshold)
            difference_masks.append((candidate & valid).astype(np.uint8))

        if len(difference_masks) < 2:
            continue

        # 只有同时与左、右邻居都不一致的区域才进入候选，
        # 用来抑制普通视差和亮度变化带来的误检。
        dynamic = difference_masks[0] & difference_masks[1]
        dynamic = (dynamic * 255).astype(np.uint8)

        dynamic = cv2.morphologyEx(
            dynamic,
            cv2.MORPH_OPEN,
            np.ones((5, 5), dtype=np.uint8),
        )
        dynamic = cv2.morphologyEx(
            dynamic,
            cv2.MORPH_CLOSE,
            np.ones((17, 17), dtype=np.uint8),
        )
        dynamic = cv2.dilate(
            dynamic,
            np.ones((9, 9), dtype=np.uint8),
            iterations=1,
        )

        dynamic_area = cv2.countNonZero(dynamic)
        if dynamic_area >= 150:
            masks[index][dynamic > 0] = 0
            print(
                f"图片 {index + 1} 的对比 mask 已屏蔽 "
                f"{dynamic_area} 个像素的动态区域"
            )
        else:
            print(f"图片 {index + 1} 未检测到可靠的动态区域 mask")

        if use_hand_fallback and index == 1:
            # raw7/2.jpg 中的误入手部位于画面左下方；该备用区域只在
            # 显式传入 --hand-mask 时启用，不影响其他普通拼接任务。
            fallback_polygon = np.array(
                [
                    [0, 550],
                    [380, 560],
                    [520, 650],
                    [600, 780],
                    [550, 980],
                    [350, 1120],
                    [0, 1200],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(masks[index], [fallback_polygon], 0)
            print(f"图片 {index + 1} 已启用局部手部备用 mask")

    return masks


def create_panorama_stitcher(pano_confidence: float = 0.8) -> cv2.Stitcher:
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    stitcher.setPanoConfidenceThresh(pano_confidence)
    stitcher.setWaveCorrection(True)
    return stitcher


def stitch_with_opencv(
    images: list[np.ndarray],
    pano_confidence: float = 0.8,
    require_all: bool = False,
) -> np.ndarray:
    """使用 OpenCV 的完整全景拼接流程。"""
    stitcher = create_panorama_stitcher(pano_confidence)
    status, panorama = stitcher.stitch(images)

    if status != cv2.Stitcher_OK or panorama is None:
        status_names = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS: "需要更多图片或图片重叠不足",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "单应性估计失败",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "相机参数估计失败",
        }
        reason = status_names.get(status, f"未知错误（状态码 {status}）")
        raise RuntimeError(f"OpenCV Stitcher 拼接失败：{reason}")

    if require_all:
        component = list(stitcher.component())
        if len(component) != len(images):
            raise RuntimeError(
                "水平 360°拼接器未使用全部图片："
                f"实际使用 {len(component)}/{len(images)} 张，"
                f"保留索引为 {component}。"
                "请检查图片顺序、重叠区域或进一步降低置信度阈值。"
            )
        print(f"全景拼接使用全部图片：{len(component)} 张")
    return panorama


def stitch_with_local_seam(
    images: list[np.ndarray],
    source_masks: list[np.ndarray] | None = None,
) -> np.ndarray:
    """保留全局相机估计，但对下方近景使用单源接缝，减少桌边重影。"""
    stitcher = create_panorama_stitcher()
    status = stitcher.estimateTransform(images)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"相机参数估计失败，状态码：{status}")

    cameras = stitcher.cameras()
    # Stitcher 的相机参数是在 workScale 缩小图上估计的；这里要还原到
    # 原始图片尺寸，否则局部接缝会整体错位。
    work_scale = stitcher.workScale()
    scale_up = 1.0 / work_scale
    warped_scale = float(
        np.median([camera.focal for camera in cameras]) * scale_up
    )
    warper = cv2.PyRotationWarper("spherical", warped_scale)

    warped_images = []
    corners = []
    masks = []
    if source_masks is not None and len(source_masks) != len(images):
        raise ValueError("source_masks 数量必须与图片数量一致。")

    for index, (image, camera) in enumerate(zip(images, cameras)):
        camera_matrix = camera.K().astype(np.float32)
        camera_matrix[:2, :] *= scale_up
        corner, warped = warper.warp(
            image,
            camera_matrix,
            camera.R,
            cv2.INTER_LINEAR,
            cv2.BORDER_REFLECT,
        )
        source_mask = (
            np.full(image.shape[:2], 255, dtype=np.uint8)
            if source_masks is None
            else source_masks[index]
        )
        _, warped_mask = warper.warp(
            source_mask,
            camera_matrix,
            camera.R,
            cv2.INTER_NEAREST,
            cv2.BORDER_CONSTANT,
        )
        warped_images.append(warped)
        corners.append(corner)
        masks.append(warped_mask)

    # 先用 GraphCut 找较自然的接缝，再单独处理桌面近景。
    seam_finder = cv2.detail.GraphCutSeamFinder("COST_COLOR")
    seam_finder.find(
        [image.astype(np.float32) for image in warped_images],
        corners,
        masks,
    )

    roi = cv2.detail.resultRoi(corners, warped_images)
    roi_x, roi_y, roi_width, roi_height = roi

    # 在全景画布中，为每个有效像素选择投影中心最近的图片。
    # 这样下方桌面不会同时使用两张发生视差的图片。
    canvas_valid = np.zeros(
        (len(images), roi_height, roi_width), dtype=bool
    )
    centers_x = []
    offsets = []
    for corner, image, mask in zip(corners, warped_images, masks):
        offset_x = int(corner[0] - roi_x)
        offset_y = int(corner[1] - roi_y)
        h, w = mask.shape[:2]
        canvas_valid[
            len(offsets),
            offset_y : offset_y + h,
            offset_x : offset_x + w,
        ] = mask > 0
        centers_x.append(corner[0] + image.shape[1] / 2.0)
        offsets.append((offset_x, offset_y))

    x_coordinates = np.arange(roi_x, roi_x + roi_width, dtype=np.float32)
    distances = np.abs(
        x_coordinates[None, None, :] - np.asarray(centers_x)[:, None, None]
    )
    distances = np.broadcast_to(
        distances, canvas_valid.shape
    ).copy()
    distances[~canvas_valid] = np.inf
    owner = np.argmin(distances, axis=0)
    has_owner = np.any(canvas_valid, axis=0)
    lower_start = int(roi_height * 0.52)

    local_masks = [mask.copy() for mask in masks]
    for index, (mask, (offset_x, offset_y)) in enumerate(
        zip(local_masks, offsets)
    ):
        h, w = mask.shape[:2]
        global_owner = owner[offset_y : offset_y + h, offset_x : offset_x + w]
        global_has_owner = has_owner[
            offset_y : offset_y + h, offset_x : offset_x + w
        ]
        local_lower = np.arange(offset_y, offset_y + h) >= (
            lower_start + roi_y
        )
        selected = (global_owner == index) & global_has_owner
        mask[local_lower, :] = np.where(
            selected[local_lower, :], 255, 0
        ).astype(np.uint8)

    blender = cv2.detail.MultiBandBlender()
    blender.setNumBands(5)
    blender.prepare(roi)
    for image, mask, corner in zip(warped_images, local_masks, corners):
        blender.feed(image.astype(np.int16), mask, corner)
    panorama, panorama_mask = blender.blend(None, None)
    panorama = np.clip(panorama, 0, 255).astype(np.uint8)
    return crop_to_content(panorama, panorama_mask)


def match_first_last(images: list[np.ndarray]) -> int:
    """统计首尾图片的有效特征匹配数，用于检查水平 360°闭环。"""
    if not hasattr(cv2, "SIFT_create"):
        detector = cv2.ORB_create(nfeatures=5000)
        norm = cv2.NORM_HAMMING
    else:
        detector = cv2.SIFT_create(nfeatures=4000)
        norm = cv2.NORM_L2

    gray_a = cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(images[-1], cv2.COLOR_BGR2GRAY)
    keypoints_a, descriptors_a = detector.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = detector.detectAndCompute(gray_b, None)
    if descriptors_a is None or descriptors_b is None:
        return 0

    matcher = cv2.BFMatcher(norm)
    matches = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    return sum(
        len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        for pair in matches
    )


def cylindrical_warp(
    image: np.ndarray,
    focal_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    """把单张水平环拍图展开到柱面坐标。"""
    height, width = image.shape[:2]
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    warped_width = int(
        np.ceil(
            2.0
            * focal_length
            * np.arctan((width - 1) / (2.0 * focal_length))
        )
    ) + 1
    warped_center_x = (warped_width - 1) / 2.0

    destination_x = np.arange(warped_width, dtype=np.float32) - warped_center_x
    destination_y = np.arange(height, dtype=np.float32) - center_y
    destination_x, destination_y = np.meshgrid(
        destination_x, destination_y
    )

    source_x_relative = focal_length * np.tan(destination_x / focal_length)
    source_scale = np.sqrt(source_x_relative**2 + focal_length**2)
    source_y_relative = destination_y * source_scale / focal_length
    map_x = (source_x_relative + center_x).astype(np.float32)
    map_y = (source_y_relative + center_y).astype(np.float32)

    valid = (
        (map_x >= 0)
        & (map_x < width - 1)
        & (map_y >= 0)
        & (map_y < height - 1)
    )
    warped = cv2.remap(
        image,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    mask = np.where(valid, 255, 0).astype(np.uint8)
    return warped, mask


def estimate_cylindrical_translation(
    previous: np.ndarray,
    current: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """估计相邻柱面图之间的平移，只允许水平环拍产生小幅平移。"""
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=5000)
        norm = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=8000)
        norm = cv2.NORM_HAMMING

    keypoints_previous, descriptors_previous = detector.detectAndCompute(
        cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY), None
    )
    keypoints_current, descriptors_current = detector.detectAndCompute(
        cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), None
    )
    if descriptors_previous is None or descriptors_current is None:
        raise RuntimeError("柱面图特征不足，无法按顺序估计相邻图片位移。")

    matcher = cv2.BFMatcher(norm)
    raw_matches = matcher.knnMatch(
        descriptors_current,
        descriptors_previous,
        k=2,
    )
    good_matches = [
        first
        for pair in raw_matches
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < 0.75 * second.distance
    ]
    if len(good_matches) < 12:
        raise RuntimeError(
            f"相邻图片有效匹配只有 {len(good_matches)} 个，"
            "无法可靠地按顺序拼接。"
        )

    current_points = np.float32(
        [keypoints_current[match.queryIdx].pt for match in good_matches]
    )
    previous_points = np.float32(
        [keypoints_previous[match.trainIdx].pt for match in good_matches]
    )
    affine, inlier_mask = cv2.estimateAffinePartial2D(
        current_points,
        previous_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=3000,
        confidence=0.995,
    )
    if affine is None or inlier_mask is None:
        raise RuntimeError("相邻柱面图的稳健位移估计失败。")

    inliers = inlier_mask.ravel().astype(bool)
    if int(inliers.sum()) < 10:
        raise RuntimeError(
            f"相邻图片 RANSAC 内点只有 {int(inliers.sum())} 个，"
            "无法可靠地按顺序拼接。"
        )

    # 柱面展开后，水平环拍相邻图的主要变化应当是平移。
    # 丢弃仿射估计中的缩放和旋转，避免误差被逐张累积成过度拉伸。
    shifts = previous_points[inliers] - current_points[inliers]
    shift_x, shift_y = np.median(shifts, axis=0)
    transform = np.array(
        [
            [1.0, 0.0, float(shift_x)],
            [0.0, 1.0, float(shift_y)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return transform, len(good_matches), int(inliers.sum())


def stitch_horizontal360_cylindrical(
    images: list[np.ndarray],
    feather_width: int | None = None,
) -> np.ndarray:
    """按拍摄顺序进行柱面展开和顺序拼接。"""
    # 该比例适合当前 1706 像素宽的普通镜头；柱面展开后会保留
    # 整张原图的水平视场，同时避免使用过小焦距造成明显拉伸。
    focal_length = float(images[0].shape[1])
    warped_images = []
    warped_masks = []
    for image in images:
        warped, mask = cylindrical_warp(image, focal_length)
        warped_images.append(warped)
        warped_masks.append(mask)

    transforms = [np.eye(3, dtype=np.float64)]
    for index in range(1, len(images)):
        transform, good_count, inlier_count = (
            estimate_cylindrical_translation(
                warped_images[index - 1], warped_images[index]
            )
        )
        transforms.append(transforms[-1] @ transform)
        shift_x = transform[0, 2]
        shift_y = transform[1, 2]
        print(
            f"顺序匹配 {index:02d}->{index + 1:02d}："
            f"有效匹配 {good_count}，内点 {inlier_count}，"
            f"位移 ({shift_x:.1f}, {shift_y:.1f})"
        )

    corners = []
    height, width = warped_images[0].shape[:2]
    source_corners = np.float32(
        [[[0, 0]], [[width - 1, 0]], [[width - 1, height - 1]], [[0, height - 1]]]
    )
    for transform in transforms:
        corners.append(
            cv2.perspectiveTransform(source_corners, transform).reshape(-1, 2)
        )

    all_corners = np.concatenate(corners, axis=0)
    min_x = int(np.floor(np.min(all_corners[:, 0])))
    min_y = int(np.floor(np.min(all_corners[:, 1])))
    max_x = int(np.ceil(np.max(all_corners[:, 0])))
    max_y = int(np.ceil(np.max(all_corners[:, 1])))
    canvas_width = max_x - min_x + 1
    canvas_height = max_y - min_y + 1
    if canvas_width <= 0 or canvas_height <= 0:
        raise RuntimeError("柱面全景画布尺寸无效。")

    canvas_shift = np.array(
        [[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    centers_x = []
    for transform in transforms:
        center = np.array([[[width / 2.0, height / 2.0]]], dtype=np.float32)
        center = cv2.perspectiveTransform(
            center, canvas_shift @ transform
        )[0, 0]
        centers_x.append(float(center[0]))

    # 相邻图片中心点的中线作为接缝。接缝附近使用有限宽度的羽化，
    # 既避免整幅图多次叠加造成重影，也避免硬切换产生明显竖线。
    boundaries = [0]
    for left, right in zip(centers_x, centers_x[1:]):
        boundaries.append(int(round((left + right) / 2.0)))
    boundaries.append(canvas_width)

    accumulated = np.zeros(
        (canvas_height, canvas_width, 3), dtype=np.float32
    )
    accumulated_weight = np.zeros(
        (canvas_height, canvas_width), dtype=np.float32
    )
    # 近景存在视差时，宽羽化会把两个不同位置的物体平均成重影。
    # 默认使用较窄羽化；传入 1 时可切换为近似硬接缝。
    if feather_width is None:
        feather_width = max(12, min(40, int(width * 0.025)))
    feather_width = max(1, int(feather_width))
    for index, (image, mask, transform) in enumerate(
        zip(warped_images, warped_masks, transforms)
    ):
        warped_image = cv2.warpPerspective(
            image,
            canvas_shift @ transform,
            (canvas_width, canvas_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        warped_mask = cv2.warpPerspective(
            mask,
            canvas_shift @ transform,
            (canvas_width, canvas_height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        x_coordinates = np.arange(canvas_width, dtype=np.float32)
        weight = np.ones(canvas_width, dtype=np.float32)
        if index > 0:
            weight *= np.clip(
                (x_coordinates - boundaries[index] + feather_width)
                / feather_width,
                0.0,
                1.0,
            )
        if index < len(images) - 1:
            weight *= np.clip(
                (boundaries[index + 1] + feather_width - x_coordinates)
                / feather_width,
                0.0,
                1.0,
            )
        weight_2d = (weight[None, :] * (warped_mask > 0)).astype(np.float32)
        accumulated += warped_image.astype(np.float32) * weight_2d[..., None]
        accumulated_weight += weight_2d

    valid_output = accumulated_weight > 1e-6
    panorama = np.zeros_like(accumulated, dtype=np.uint8)
    panorama[valid_output] = np.clip(
        accumulated[valid_output]
        / accumulated_weight[valid_output, None],
        0,
        255,
    ).astype(np.uint8)
    panorama_mask = np.where(valid_output, 255, 0).astype(np.uint8)

    # 首尾图片也有重叠。根据末图到首图的柱面位移估计一个完整周期，
    # 裁掉末尾重复区域，避免同一扇门或同一块白板出现两次。
    wrap_transform, wrap_good, wrap_inliers = (
        estimate_cylindrical_translation(
            warped_images[0], warped_images[-1]
        )
    )
    period_width = transforms[-1][0, 2] - wrap_transform[0, 2]
    first_left = float(np.min(corners[0][:, 0]) - min_x)
    period_start = max(0, int(round(first_left)))
    period_end = min(
        canvas_width,
        period_start + int(round(period_width)),
    )
    if period_end - period_start > width:
        panorama = panorama[:, period_start:period_end]
        panorama_mask = panorama_mask[:, period_start:period_end]
        print(
            f"首尾周期裁剪：有效匹配 {wrap_good}，内点 {wrap_inliers}，"
            f"保留宽度 {period_end - period_start} 像素"
        )

    panorama = crop_to_content(panorama, panorama_mask)
    print(
        f"柱面顺序拼接完成：画布 {canvas_width}x{canvas_height}，"
        f"有效区域 {int(np.count_nonzero(panorama_mask))} 像素"
    )
    return panorama


def stitch_horizontal360(
    images: list[np.ndarray],
    feather_width: int | None = None,
) -> np.ndarray:
    """拼接水平环拍图片，输出可查看的宽幅水平全景图。

    该模式要求首尾图片有重叠，以便形成闭环；输出是平面宽幅图，
    不是 2:1 等距柱状图。
    """
    if len(images) < 4:
        raise ValueError("水平 360°通常至少需要 4 张有重叠的图片。")

    loop_matches = match_first_last(images)
    if loop_matches < 8:
        raise RuntimeError(
            f"首尾图片只有 {loop_matches} 个有效匹配，无法确认水平 360°闭环。"
            "请增加首尾重叠，或按拍摄顺序重新排列图片。"
        )

    print(f"首尾闭环匹配：{loop_matches} 个")
    return stitch_horizontal360_cylindrical(
        images,
        feather_width=feather_width,
    )


def estimate_camera_poses(
    images: list[np.ndarray],
    pano_confidence: float = 0.8,
) -> tuple[list, float, list[np.ndarray]]:
    """用 OpenCV 估计每张图的相机姿态，并返回原图尺度的内参缩放量。"""
    stitcher = create_panorama_stitcher(pano_confidence)
    status = stitcher.estimateTransform(images)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"全景相机姿态估计失败，状态码：{status}")
    work_scale = stitcher.workScale()
    component = [int(index) for index in stitcher.component()]
    component_images = [images[index] for index in component]
    if len(component_images) != len(images):
        print(
            f"球面匹配组件使用 {len(component_images)}/{len(images)} 张图片，"
            "未连接图片将被排除。"
        )
    return stitcher.cameras(), 1.0 / work_scale, component_images


def render_equirectangular(
    images: list[np.ndarray],
    cameras: list,
    scale_up: float,
    output_height: int | None = None,
) -> np.ndarray:
    """把带有上下视角的原图投影到 2:1 等距柱状坐标。

    该函数假设输入图片覆盖了整个球面；覆盖不足的区域会显示为黑色。
    """
    if output_height is None:
        output_height = max(image.shape[0] for image in images)
    output_width = output_height * 2

    longitudes = (
        (np.arange(output_width, dtype=np.float32) + 0.5)
        / output_width
        * (2.0 * np.pi)
        - np.pi
    )
    latitudes = (
        np.pi / 2.0
        - (np.arange(output_height, dtype=np.float32) + 0.5)
        / output_height
        * np.pi
    )
    longitude_grid, latitude_grid = np.meshgrid(longitudes, latitudes)
    world_rays = np.stack(
        [
            np.cos(latitude_grid) * np.sin(longitude_grid),
            np.sin(latitude_grid),
            np.cos(latitude_grid) * np.cos(longitude_grid),
        ],
        axis=-1,
    ).astype(np.float32)

    accumulated = np.zeros(
        (output_height, output_width, 3), dtype=np.float32
    )
    weights = np.zeros((output_height, output_width), dtype=np.float32)

    for image, camera in zip(images, cameras):
        camera_matrix = camera.K().astype(np.float32)
        camera_matrix[:2, :] *= scale_up

        # R 将世界方向转换到相机方向；若输入相机坐标方向相反，
        # 使用 R.T 的结果会在后续检查中暴露为覆盖率不足。
        camera_rays = world_rays @ camera.R.T.astype(np.float32)
        depth = camera_rays[..., 2]
        valid_depth = depth > 1e-4
        safe_depth = np.where(valid_depth, depth, 1.0)
        map_x = (
            camera_matrix[0, 0] * camera_rays[..., 0] / safe_depth
            + camera_matrix[0, 2]
        ).astype(np.float32)
        map_y = (
            camera_matrix[1, 1] * camera_rays[..., 1] / safe_depth
            + camera_matrix[1, 2]
        ).astype(np.float32)

        valid = (
            valid_depth
            & (map_x >= 0)
            & (map_x < image.shape[1] - 1)
            & (map_y >= 0)
            & (map_y < image.shape[0] - 1)
        )
        sampled = cv2.remap(
            image,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        ).astype(np.float32)
        contribution_weight = np.where(
            valid,
            np.clip(depth, 0.0, 1.0) ** 2,
            0.0,
        ).astype(np.float32)
        accumulated += sampled * contribution_weight[..., None]
        weights += contribution_weight

    valid_output = weights > 1e-6
    result = np.zeros_like(accumulated, dtype=np.uint8)
    result[valid_output] = np.clip(
        accumulated[valid_output] / weights[valid_output, None],
        0,
        255,
    ).astype(np.uint8)

    coverage = float(np.mean(valid_output))
    if coverage < 0.70:
        raise RuntimeError(
            f"球面覆盖率只有 {coverage:.1%}，无法生成可靠的上下左右全景。"
            "请补拍上方、下方以及四周方向的图片。"
        )
    print(f"球面覆盖率：{coverage:.1%}")
    return result


def stitch_spherical360(
    images: list[np.ndarray],
    output_height: int | None = None,
) -> np.ndarray:
    """拼接覆盖上下左右的图片，并输出 2:1 等距柱状全景图。"""
    if len(images) < 8:
        raise ValueError(
            "上下左右全景通常至少需要 8 张图片，且必须覆盖上方和下方。"
        )
    # 乱序球面图需要允许较弱但仍可验证的连接进入匹配图；
    # 同时使用 estimateTransform 返回的 component 图片，避免相机参数错位。
    cameras, scale_up, component_images = estimate_camera_poses(
        images,
        pano_confidence=0.5,
    )
    return render_equirectangular(
        component_images,
        cameras,
        scale_up,
        output_height=output_height,
    )


def stitch_images(
    inputs: list[Path],
    output_path: Path,
    method: str = "local-seam",
    mask_compare: bool = False,
    hand_mask: bool = False,
    luma_scale: float = 1.0,
    chroma_scale: float = 1.0,
) -> None:
    paths = load_image_paths(inputs)
    images = []

    for path in paths:
        image = read_image(path)
        if image is None:
            raise RuntimeError(f"无法读取图片：{path}")
        images.append(image)

    if method == "baseline":
        print("正在使用基线 PANORAMA 拼接...")
        panorama = stitch_with_opencv(images)
    elif method == "local-seam":
        print("正在使用局部接缝优化拼接...")
        source_masks = (
            build_comparison_masks(images, hand_mask, luma_scale, chroma_scale)
            if mask_compare
            else None
        )
        panorama = stitch_with_local_seam(images, source_masks=source_masks)
    else:
        raise ValueError(f"不支持的拼接方法：{method}")

    if method == "baseline":
        non_black_mask = (np.any(panorama > 2, axis=2).astype(np.uint8)) * 255
        panorama = crop_to_content(panorama, non_black_mask)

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
    parser.add_argument(
        "--mode",
        choices=("normal", "horizontal360", "spherical360"),
        default="normal",
        help=(
            "normal 为普通全景；horizontal360 为水平 360°宽幅图；"
            "spherical360 为 2:1 等距柱状全景"
        ),
    )
    parser.add_argument(
        "--output-height",
        type=int,
        default=None,
        help="spherical360 输出高度，宽度自动为高度的 2 倍",
    )
    parser.add_argument(
        "--horizontal-feather",
        type=int,
        default=None,
        help=(
            "horizontal360 接缝羽化宽度，默认约 40 像素；"
            "设为 1 可近似硬接缝以减少重影"
        ),
    )
    parser.add_argument(
        "--mask-compare",
        action="store_true",
        help=(
            "normal/local-seam 模式下，用相邻图片对比屏蔽中间图片中的"
            "动态误入物体"
        ),
    )
    parser.add_argument(
        "--hand-mask",
        action="store_true",
        help="在 mask-compare 基础上启用中间图片左下区域的手部备用 mask",
    )
    parser.add_argument("--mask-luma-scale", type=float, default=1.0,
                        help="--mask-compare 亮度差阈值倍率，默认 1，大于 1 更严格")
    parser.add_argument("--mask-chroma-scale", type=float, default=1.0,
                        help="--mask-compare 色度差阈值倍率，默认 1，大于 1 更严格")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "normal":
        stitch_images(
            args.input,
            args.output,
            args.method,
            mask_compare=args.mask_compare,
            hand_mask=args.hand_mask,
            luma_scale=args.mask_luma_scale,
            chroma_scale=args.mask_chroma_scale,
        )
    else:
        paths = load_image_paths(args.input)
        images = load_images(paths)
        if args.mode == "horizontal360":
            print("正在进行水平 360°闭环拼接...")
            result = stitch_horizontal360(
                images,
                feather_width=args.horizontal_feather,
            )
        else:
            print("正在进行上下左右球面 360°拼接...")
            result = stitch_spherical360(images, args.output_height)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), result):
            raise RuntimeError(f"无法写入输出文件：{args.output}")
        print(f"拼接完成：{args.output}")
