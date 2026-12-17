"""Read-only handoff from panorama manifests to independent RGB consumers."""
from collections.abc import Sequence
from dataclasses import dataclass
import json
import hashlib
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class OriginalView:
    project_id: str
    image_id: str
    path: Path
    upright_size: tuple[int, int]
    exif_orientation: int


def original_views(manifest: Path) -> tuple[OriginalView, ...]:
    """Export original RGB only and leave calibration/registration to the consumer."""
    data=json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema_version")!=1:
        raise ValueError("Unsupported shared image manifest")
    valid_states={"candidate","stitched"}
    return tuple(OriginalView(data["project_id"],row["image_id"],Path(row["original_path"]),
                              tuple(row["dimensions"]),row["exif_orientation"])
                 for row in data["images"] if row["source"]=="original_rgb"
                 and row["validity"] in valid_states)


class RGBConsumer(Protocol):
    def run(self, views: Sequence[OriginalView], output_dir: Path) -> Path:
        """Create a separate SfM, 3DGS or depth manifest."""


def project_views(manifest: Path, group: str) -> tuple[OriginalView, ...]:
    """Read a project's designated raw group, never its presentation artifacts."""
    if group not in {"panorama","depth","reconstruction"}:
        raise ValueError("Unknown image group")
    data=json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema_version")!=1:
        raise ValueError("Unsupported project schema")
    images=(manifest.parent/"images").resolve()
    result=[]
    for row in data["images"]:
        if row["source"]!="original_rgb" or group not in row["groups"]:
            continue
        path=(manifest.parent/row["original_path"]).resolve()
        if path.parent!=images or path.stem!=row["image_id"]:
            raise ValueError("Image is not a project original")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=row["image_id"]:
                raise ValueError("Original image changed")
        result.append(OriginalView(data["project_id"],row["image_id"],path,
                                   tuple(row["dimensions"]),row["exif_orientation"]))
    return tuple(result)
