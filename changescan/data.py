"""Archives of image sequences (FCEarth, FCPrague, or your own).

An archive is a folder with a `sequences.jsonl`, one location per line:

    {"source": "fcp0", "location": "r00728_c00649",
     "timestamps": ["2004", "2007", ...],
     "images": ["images/r00728_c00649/2004.jpg", ...],          # relative to the folder, oldest first
     "tracks": [{"labels": ["vegetation", ..., "building"], "box": {"x": .., "y": .., "w": .., "h": ..}}, ...]}

`tracks` (the ground truth) is needed only for evaluation. A location is identified by (source, location); the
evaluator's fixed tie-break order hashes this pair, so keep both fields as released.

A JSON config with several sources is also accepted (the format of our cluster runs):

    {"name": "fcprague", "sources": [{"name": "fcp0", "sequences": "fcp0.jsonl", "image_root": "/data/fcp/images"}]}

where each line has "path", "timestamps" (image file names under image_root/path) and "tracks" (lists of labels).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from PIL import Image


@dataclass
class Location:
    source: str
    location: str
    timestamps: list
    images: list                                  # absolute image paths, oldest first
    tracks: list = field(default_factory=list)    # list of label lists (one label per image)
    boxes: list = field(default_factory=list)     # one box (or None) per track, normalized x, y, w, h

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.location)

    @property
    def T(self) -> int:
        return len(self.images)


def _resolve(base: Path, p: str) -> str:
    q = Path(p)
    return str(q if q.is_absolute() else base / q)


def load_archive(path: str | Path) -> list[Location]:
    path = Path(path)
    if path.is_dir():
        path = path / "sequences.jsonl"
    locs = []
    if path.suffix == ".jsonl":
        base = path.parent
        for line in path.read_text().splitlines():
            r = json.loads(line)
            tracks = [t["labels"] if isinstance(t, dict) else t for t in r.get("tracks", [])]
            boxes = [t.get("box") if isinstance(t, dict) else None for t in r.get("tracks", [])]
            locs.append(Location(r["source"], r["location"], r["timestamps"], [_resolve(base, p) for p in r["images"]],
                                 tracks, boxes))
        return locs
    cfg = json.loads(path.read_text())
    for src in cfg.get("sources", cfg.get("datasets", [])):
        seq = Path(_resolve(path.parent, src["sequences"]))
        root = Path(src["image_root"]) if src.get("image_root") else seq.parent
        for line in seq.read_text().splitlines():
            r = json.loads(line)
            imgs = [str(root / r["path"] / t) for t in r["timestamps"]]
            locs.append(Location(src["name"], r["path"], r["timestamps"], imgs, r.get("tracks", [])))
    return locs


def grid_cell(img: Image.Image, r: int, grid: int = 3) -> Image.Image:
    """Cell r of a grid x grid partition, row-major (r = grid * i + j), with integer pixel bounds."""
    w, h = img.size
    i, j = divmod(r, grid)
    return img.crop((j * w // grid, i * h // grid, (j + 1) * w // grid, (i + 1) * h // grid))


def views(img: Image.Image, grid: int = 3) -> list[Image.Image]:
    """The full image followed by its grid cells (view 0 = full image, view r + 1 = cell r)."""
    return [img] + ([grid_cell(img, r, grid) for r in range(grid * grid)] if grid > 1 else [])


def iter_images(locs: list[Location]) -> Iterator[tuple[int, int, Image.Image]]:
    """(location index, time index, RGB image) for every image of the archive, oldest first."""
    for li, loc in enumerate(locs):
        for t, p in enumerate(loc.images):
            yield li, t, Image.open(p).convert("RGB")
