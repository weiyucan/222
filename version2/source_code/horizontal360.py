from __future__ import annotations

import cv2
import numpy as np

try:
    from .blending import crop_to_content
    from .matching import estimate_cylindrical_translation, match_first_last
except ImportError:
    from blending import crop_to_content
    from matching import estimate_cylindrical_translation, match_first_last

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


def _estimate_exposure_gains(
    reference: np.ndarray,
    current: np.ndarray,
    overlap: np.ndarray,
) -> np.ndarray:
    """根据相邻重叠区域估计当前图像的逐通道曝光增益。"""
    valid = overlap > 0
    valid &= np.all(reference > 8, axis=2)
    valid &= np.all(current > 8, axis=2)
    if int(np.count_nonzero(valid)) < 500:
        return np.ones(3, dtype=np.float32)

    reference_values = reference[valid].astype(np.float32)
    current_values = current[valid].astype(np.float32)
    reference_median = np.median(reference_values, axis=0)
    current_median = np.median(current_values, axis=0)
    gains = np.divide(
        reference_median,
        np.maximum(current_median, 1.0),
    )
    return np.clip(gains, 0.80, 1.25).astype(np.float32)


def stitch_horizontal360_cylindrical(
    images: list[np.ndarray],
    feather_width: int | None = None,
    source_masks: list[np.ndarray] | None = None,
) -> np.ndarray:
    """按拍摄顺序进行柱面展开和顺序拼接。"""
    # 该比例适合当前 1706 像素宽的普通镜头；柱面展开后会保留
    # 整张原图的水平视场，同时避免使用过小焦距造成明显拉伸。
    focal_length = float(images[0].shape[1])
    warped_images = []
    warped_masks = []
    if source_masks is not None and len(source_masks) != len(images):
        raise ValueError("source_masks 数量必须与图片数量一致。")
    for image in images:
        warped, mask = cylindrical_warp(image, focal_length)
        warped_images.append(warped)
        warped_masks.append(mask)
    if source_masks is not None:
        warped_masks = [
            cv2.bitwise_and(
                mask,
                cylindrical_warp(source_mask, focal_length)[1],
            )
            for mask, source_mask in zip(warped_masks, source_masks)
        ]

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

    # 先把每张图投影到统一画布，在相邻重叠区估计逐通道曝光增益。
    # 当前图像会匹配到上一张已经校正过的图像，避免连续拍摄时明暗差逐张累积。
    corrected_images = [image.copy() for image in warped_images]
    canvas_images = []
    canvas_masks = []
    for index, (image, mask, transform) in enumerate(
        zip(corrected_images, warped_masks, transforms)
    ):
        canvas_image = cv2.warpPerspective(
            image,
            canvas_shift @ transform,
            (canvas_width, canvas_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        canvas_mask = cv2.warpPerspective(
            mask,
            canvas_shift @ transform,
            (canvas_width, canvas_height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        if index > 0:
            overlap = cv2.bitwise_and(canvas_masks[-1], canvas_mask)
            gains = _estimate_exposure_gains(
                canvas_images[-1],
                canvas_image,
                overlap,
            )
            corrected_images[index] = np.clip(
                image.astype(np.float32) * gains[None, None, :],
                0,
                255,
            ).astype(np.uint8)
            canvas_image = cv2.warpPerspective(
                corrected_images[index],
                canvas_shift @ transform,
                (canvas_width, canvas_height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            print(
                f"曝光校正 {index:02d}->{index + 1:02d}："
                f"BGR 增益 ({gains[0]:.3f}, {gains[1]:.3f}, {gains[2]:.3f})"
            )
        canvas_images.append(canvas_image)
        canvas_masks.append(canvas_mask)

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

    # 近景存在视差时，宽羽化会把两个不同位置的物体平均成重影。
    # 默认使用较窄羽化；传入 1 时可切换为近似硬接缝。
    if feather_width is None:
        feather_width = max(12, min(40, int(width * 0.025)))
    feather_width = max(1, int(feather_width))
    accumulated = np.zeros(
        (canvas_height, canvas_width, 3), dtype=np.float32
    )
    accumulated_weight = np.zeros(
        (canvas_height, canvas_width), dtype=np.float32
    )
    for index, (warped_image, warped_mask) in enumerate(
        zip(canvas_images, canvas_masks)
    ):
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
    source_masks: list[np.ndarray] | None = None,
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
        source_masks=source_masks,
    )


