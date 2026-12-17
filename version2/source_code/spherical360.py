from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    from .blending import create_panorama_stitcher
except ImportError:
    from blending import create_panorama_stitcher

def estimate_camera_poses(
    images: list[np.ndarray],
    pano_confidence: float = 0.8,
    *,
    image_paths: list[Path] | None = None,
) -> tuple[list, float, list[np.ndarray]]:
    """用 OpenCV 估计每张图的相机姿态，并返回原图尺度的内参缩放量。"""
    stitcher = create_panorama_stitcher(pano_confidence)
    status = stitcher.estimateTransform(images)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"全景相机姿态估计失败，状态码：{status}")
    work_scale = stitcher.workScale()
    component = [int(index) for index in stitcher.component()]
    component_images = [images[index] for index in component]
    print(f"参与图片索引（自然排序，从 0 开始）：{component}")
    missing = sorted(set(range(len(images))) - set(component))
    print("未连接图片：", [
        (i, image_paths[i].name) if image_paths is not None else i for i in missing
    ])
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
    *,
    mask_path: Path | None = None,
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
            -np.sin(latitude_grid),  # 北纬为正，OpenCV 相机 Y 向下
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

        # OpenCV 正投影为 R @ K^-1 @ p。逆旋转 R.T @ world 改写为行向量。
        camera_rays = world_rays @ camera.R.astype(np.float32)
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
    if mask_path is not None:
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", valid_output.astype(np.uint8) * 255)[1].tofile(mask_path)
        print(f"覆盖率 mask：{mask_path}")
    # 按像素中心划分互斥区域，正前方为估计坐标系的 +Z。
    middle = np.abs(latitudes) < np.pi / 4
    sectors = ((np.arange(output_width) + 0.5) * 4 / output_width + 0.5).astype(int) % 4
    for i, name in enumerate(("后", "左", "前", "右")):
        region = valid_output[np.ix_(middle, sectors == i)]
        if region.size:
            print(f"{name}（纬度绝对值 < 45°）：{region.mean():.3%}")
    for name, rows in (("上", latitudes >= np.pi / 4), ("下", latitudes <= -np.pi / 4)):
        if rows.any():
            print(f"{name}（纬度绝对值 ≥ 45°）：{valid_output[rows].mean():.3%}")
    print(f"有效像素：{valid_output.sum()}/{valid_output.size}（{coverage:.4%}）")
    if coverage < 0.70:
        if mask_path is not None:
            rejected = mask_path.with_name(mask_path.stem + "_rejected.png")
            cv2.imencode(".png", result)[1].tofile(rejected)
            print(f"未通过覆盖率检查，仅供诊断：{rejected}")
        raise RuntimeError(
            f"球面覆盖率只有 {coverage:.1%}，无法生成可靠的上下左右全景。"
            "请补拍上方、下方以及四周方向的图片。"
        )
    print(f"球面覆盖率：{coverage:.1%}")
    return result


def stitch_spherical360(
    images: list[np.ndarray],
    output_height: int | None = None,
    *,
    image_paths: list[Path] | None = None,
    mask_path: Path | None = None,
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
        image_paths=image_paths,
    )
    return render_equirectangular(
        component_images,
        cameras,
        scale_up,
        output_height=output_height,
        mask_path=mask_path,
    )


if __name__ == "__main__":
    # 原 CLI 仅传入像素数组。模块入口复用同一参数解析，额外保留路径信息。
    from .image_stitching import parse_args
    from .io_utils import load_image_paths, load_images

    args = parse_args()
    if args.mode != "spherical360":
        raise SystemExit("请指定 --mode spherical360")
    paths = load_image_paths(args.input)
    result = stitch_spherical360(
        load_images(paths), args.output_height, image_paths=paths,
        mask_path=args.output.with_name(args.output.stem + "_mask.png"),
    )
    if not cv2.imwrite(str(args.output), result):
        raise RuntimeError(f"无法写入输出文件：{args.output}")
    print(f"拼接完成：{args.output}")


