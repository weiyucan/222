"""模块化图像拼接入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

try:
    from .horizontal360 import stitch_horizontal360
    from .io_utils import load_image_paths, load_images
    from .normal_stitch import stitch_images
    from .matching import build_comparison_masks
    from .spherical360 import stitch_spherical360
except ImportError:
    from horizontal360 import stitch_horizontal360
    from io_utils import load_image_paths, load_images
    from normal_stitch import stitch_images
    from matching import build_comparison_masks
    from spherical360 import stitch_spherical360


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 OpenCV 拼接多张图片")
    parser.add_argument("--input", type=Path, required=True, nargs="+", help="输入图片目录，或按拼接顺序传入多张图片")
    parser.add_argument("--output", type=Path, default=Path("panorama.jpg"), help="输出全景图路径")
    parser.add_argument("--method", choices=("baseline", "local-seam"), default="local-seam", help="普通拼接方法")
    parser.add_argument("--mode", choices=("normal", "horizontal360", "spherical360"), default="normal", help="normal、horizontal360 或 spherical360")
    parser.add_argument("--output-height", type=int, default=None, help="球面全景输出高度")
    parser.add_argument("--horizontal-feather", type=int, default=None, help="水平 360°接缝羽化宽度")
    parser.add_argument("--mask-compare", action="store_true", help="启用相邻图片差异 mask")
    parser.add_argument("--hand-mask", action="store_true", help="启用 raw7 手部备用 mask")
    parser.add_argument("--mask-luma-scale", type=float, default=1.0, help="亮度差阈值倍率")
    parser.add_argument("--mask-chroma-scale", type=float, default=1.0, help="色度差阈值倍率")
    return parser.parse_args()


def main() -> None:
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
        return

    images = load_images(load_image_paths(args.input))
    if args.mode == "horizontal360":
        print("正在进行水平 360°闭环拼接...")
        source_masks = (
            build_comparison_masks(
                images,
                use_hand_fallback=args.hand_mask,
                luma_scale=args.mask_luma_scale,
                chroma_scale=args.mask_chroma_scale,
            )
            if args.mask_compare
            else None
        )
        result = stitch_horizontal360(
            images,
            feather_width=args.horizontal_feather,
            source_masks=source_masks,
        )
    else:
        print("正在进行上下左右球面 360°拼接...")
        result = stitch_spherical360(images, args.output_height)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result):
        raise RuntimeError(f"无法写入输出文件：{args.output}")
    print(f"拼接完成：{args.output}")


if __name__ == "__main__":
    main()

