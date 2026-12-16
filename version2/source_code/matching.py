from __future__ import annotations

import cv2
import numpy as np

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


