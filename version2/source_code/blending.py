from __future__ import annotations

import cv2
import numpy as np

def crop_to_content(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """裁掉输出外围的纯黑空白区域。"""
    points = cv2.findNonZero(mask)
    if points is None:
        return image
    x, y, width, height = cv2.boundingRect(points)
    return image[y : y + height, x : x + width]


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


