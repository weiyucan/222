from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    from .blending import crop_to_content, stitch_with_local_seam, stitch_with_opencv
    from .io_utils import load_image_paths, load_images
    from .matching import build_comparison_masks
except ImportError:
    from blending import crop_to_content, stitch_with_local_seam, stitch_with_opencv
    from io_utils import load_image_paths, load_images
    from matching import build_comparison_masks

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
    images = load_images(paths)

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


