"""Export verified original inputs only. No training or GPU dependencies."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from version2.experiments.stage7.integration import project_views


def export(manifest: Path, output: Path) -> Path:
    manifest = manifest.resolve(strict=True)
    project = manifest.parent
    output = output.resolve()
    if output.is_relative_to(project) and not output.is_relative_to(project / "reconstruction"):
        raise ValueError("Use reconstruction/ or an independent output outside the project")
    views = project_views(manifest, "reconstruction")
    if not views:
        raise ValueError("No reconstruction originals. Upload with X-Group: reconstruction")
    result = {
        "kind": "example_reconstruction_inputs",
        "project_id": views[0].project_id,
        "images": [
            dict(image_id=v.image_id, path=str(v.path), dimensions=v.upright_size,
                 exif_orientation=v.exif_orientation) for v in views
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "inputs.example.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(f"Example only: {len(views)} verified original(s) -> {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        export(args.manifest, args.output)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.error(str(error))
