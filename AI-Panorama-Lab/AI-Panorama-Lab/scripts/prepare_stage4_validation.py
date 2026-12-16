"""Copy named stage 3 fixtures into independent, labelled stage 4 validation inputs."""

import argparse
import shutil
from pathlib import Path

from panorama_stitching.pipeline import example_paths
from scripts.check_photos import FIELDS, ROOT, save_csv, save_json


def _prepare(directory, paths, local_names, dataset, scene, overlap):
    photos = directory / "照片 输入"
    photos.mkdir(parents=True)
    rows = []
    for i, (source, name) in enumerate(zip(paths, local_names, strict=True), start=1):
        shutil.copy2(source, photos / name)
        rows.append(
            {
                "filename": name,
                "dataset": dataset,
                "capture_order": i,
                "direction": "left_to_right",
                "scene": scene,
                "estimated_overlap_pct": overlap if i > 1 else "",
                "notes": f"Validation fixture copied from {source.relative_to(ROOT).as_posix()}",
            }
        )
    save_csv(directory / "照片 元数据.csv", rows, FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    paths = example_paths("balcony")
    _prepare(
        args.out / "example",
        paths,
        [f"阳台 {i}.jpg" for i in range(1, 7)],
        "upstream_balcony",
        "wide_rotation_example",
        "",
    )
    source = ROOT / "results/stage3/inputs/crop_30_high_7"
    names = [f"合成 帧{i}.png" for i in range(1, 5)]
    _prepare(
        args.out / "synthetic",
        sorted(source.glob("frame_*.png")),
        names,
        "synthetic_periodic_30_seed7",
        "planar_periodic_texture",
        30,
    )
    save_json(
        args.out / "synthetic/truth.json",
        {
            "kind": "synthetic_translation",
            "offsets": {name: [i * 280, 0] for i, name in enumerate(names)},
        },
    )


if __name__ == "__main__":
    main()
