"""Read-only handoff from panorama manifests to independent RGB consumers."""
from collections.abc import Sequence
from dataclasses import dataclass
import json
import hashlib
import re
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


def project_summary(manifest: Path) -> dict:
    """Read optional display resources. Old v1 jobs remain addressable by ID."""
    data=json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema_version")!=1:
        raise ValueError("Unsupported project schema")
    display=data.get("panorama")
    return dict(project_id=data["project_id"],jobs=data.get("jobs",[]),
                panorama={**display,"eligible_for_sfm":False} if display else None,
                reconstruction=data.get("reconstruction") or {"status":"not_generated"})


def checked_original(folder: Path, row: dict) -> Path:
    """Verify the v1 storage location and bytes before reuse."""
    ident = row["image_id"]
    relative = row["original_path"]
    if (row.get("source") != "original_rgb" or not re.fullmatch("[0-9a-f]{64}", ident)
            or row.get("sha256", ident) != ident
            or relative not in {f"images/{ident}.{ext}" for ext in ("jpg", "png", "webp")}):
        raise ValueError("Image is not a project original")
    path = folder.resolve() / relative
    if path.resolve() != path or path.is_symlink() or not path.is_file():
        raise ValueError("Missing or redirected project original")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ident:
            raise ValueError("Original image changed")
    return path


def project_views(manifest: Path, group: str) -> tuple[OriginalView, ...]:
    """Read a project's designated raw group, never its presentation artifacts."""
    if group not in {"panorama","depth","reconstruction"}:
        raise ValueError("Unknown image group")
    data=json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema_version")!=1:
        raise ValueError("Unsupported project schema")
    result=[]
    for row in data["images"]:
        if row.get("source")!="original_rgb":
            continue
        groups = row.get("groups", [])
        if not isinstance(groups, list):
            raise ValueError("Expected image groups array")
        if group not in groups:
            continue
        path = checked_original(manifest.parent, row)
        result.append(OriginalView(data["project_id"],row["image_id"],path,
                                   tuple(row["dimensions"]),row["exif_orientation"]))
    return tuple(result)
