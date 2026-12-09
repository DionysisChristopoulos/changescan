"""Training sets of Text-ITSR: bitemporal image pairs with change captions.

  hdf5_pair_caption          LEVIR-CC and SECOND-CC, as written by `prepare_cc.py` (images 256 x 256, five captions per
                             pair); split TRAIN_ALL = train + val + test.
  dubai_caption_json         Dubai-CC as released (imgs_tiles/RGB/500_2000 and 500_2010, captions/*.json); all splits.
  bitemporal_caption_jsonl   our change captions of the QFabric and fMoW training sequences (data/*.jsonl.gz): one row
                             per pair, {path, t0, t1, captions}, images at <root>/<path>/<t0|t1>.

Every sample is (images (2, 3, H, W) after the backbone's evaluation transform, one caption). The caption is drawn from
the pair's captions with a seed that depends on the epoch, the data-loader worker and the index, as in the code the
paper's checkpoint was trained with.
"""
from __future__ import annotations

import gzip
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset


class _CaptionedPairs(Dataset):
    def __init__(self, transform, seed: int):
        self.transform, self.base_seed, self.epoch = transform, int(seed), 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _seed(self, index: int) -> int:
        info = torch.utils.data.get_worker_info()
        return self.base_seed + self.epoch * 100000 + (info.id if info is not None else 0) * 1000 + index

    def _pair(self, before: Image.Image, after: Image.Image) -> torch.Tensor:
        return torch.stack([self.transform(before), self.transform(after)])

    def _caption(self, captions, index: int) -> str:
        return random.Random(self._seed(index)).choice(captions)


class Hdf5PairCaptions(_CaptionedPairs):
    """LEVIR-CC / SECOND-CC exports of prepare_cc.py: {split}_IMAGES_{name}.hdf5 + {split}_CAPTIONS_{name}.json."""

    def __init__(self, root: str, data_name: str, transform, seed: int = 42, splits=("TRAIN", "VAL", "TEST")):
        import h5py

        super().__init__(transform, seed)
        imgs, self.captions = [], []
        for split in splits:
            with h5py.File(os.path.join(root, f"{split}_IMAGES_{data_name}.hdf5"), "r") as h:
                imgs.append(h["images"][:])
                cpi = int(h.attrs["captions_per_image"])
            with open(os.path.join(root, f"{split}_CAPTIONS_{data_name}.json")) as f:
                caps = [c.strip(" ").rstrip(".") for c in json.load(f)]
            self.captions += [caps[i:i + cpi] for i in range(0, len(caps), cpi)]
        self.imgs = np.concatenate(imgs, axis=0)                  # (n, 2, 3, 256, 256) uint8
        assert len(self.imgs) == len(self.captions)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        a, b = (Image.fromarray(x.transpose(1, 2, 0).astype(np.uint8)) for x in self.imgs[i])
        return self._pair(a, b), self._caption(self.captions[i], i)


class DubaiCaptions(_CaptionedPairs):
    """Dubai-CC (RGB tiles of 2000 and 2010, five captions per tile)."""

    FILES = ("Train_Dubai_CC.json", "Test_Dubai_CC.json", "Validation_Dubai_CC.json")

    def __init__(self, root: str, transform, seed: int = 42, version: str = "RGB"):
        super().__init__(transform, seed)
        pre = os.path.join(root, "imgs_tiles", version, "500_2000")
        post = os.path.join(root, "imgs_tiles", version, "500_2010")
        self.imgs, self.captions = [], []
        for name in self.FILES:
            with open(os.path.join(root, "captions", name)) as f:
                items = json.load(f)["images"]
            for it in items:
                self.captions.append([s["raw"].strip(" ").rstrip(".") for s in it["sentences"]])
                self.imgs.append(np.stack([np.array(Image.open(os.path.join(d, it["filename"]))).transpose(2, 0, 1)
                                           for d in (pre, post)]))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        a, b = (Image.fromarray(x.transpose(1, 2, 0).astype(np.uint8)) for x in self.imgs[i])
        return self._pair(a, b), self._caption(self.captions[i], i)


class BitemporalCaptions(_CaptionedPairs):
    """One row per pair: {"path", "t0", "t1", "captions"}; images at <root>/<path>/<t0> and <root>/<path>/<t1>."""

    def __init__(self, root: str, annotation_jsonl: str, transform, seed: int = 42):
        super().__init__(transform, seed)
        self.root = Path(root).expanduser()
        op = gzip.open if str(annotation_jsonl).endswith(".gz") else open
        self.samples = []
        with op(annotation_jsonl, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                caps, seen = [], set()
                for c in r["captions"]:
                    c = c.strip().rstrip(".").strip()
                    if c and c not in seen:
                        caps.append(c)
                        seen.add(c)
                paths = (self.root / r["path"] / r["t0"], self.root / r["path"] / r["t1"])
                for p in paths:
                    if not p.is_file():
                        raise FileNotFoundError(p)
                self.samples.append((paths, caps))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        (p0, p1), caps = self.samples[i]
        a, b = (Image.open(p).convert("RGB") for p in (p0, p1))
        return self._pair(a, b), self._caption(caps, i)


class ConcatWithEpoch(ConcatDataset):
    def set_epoch(self, epoch: int) -> None:
        for d in self.datasets:
            d.set_epoch(epoch)


def build_training_set(specs: dict, names: list[str], transform, seed: int = 42, base: str | Path = "."):
    """specs: {name: {"format": ..., "root": ..., ...}} as in configs/*.json; relative annotation paths resolve
    against `base` (the repository root)."""
    parts = []
    for name in names:
        s = specs[name]
        fmt = s["format"]
        if fmt == "hdf5_pair_caption":
            parts.append(Hdf5PairCaptions(s["root"], s["data_name"], transform, seed))
        elif fmt == "dubai_caption_json":
            parts.append(DubaiCaptions(s["root"], transform, seed, s.get("version", "RGB")))
        elif fmt == "bitemporal_caption_jsonl":
            ann = Path(s["annotation_jsonl"])
            parts.append(BitemporalCaptions(s["root"], str(ann if ann.is_absolute() else Path(base) / ann),
                                            transform, seed))
        else:
            raise ValueError(f"{name}: unknown format {fmt}")
    return ConcatWithEpoch(parts), {n: len(p) for n, p in zip(names, parts)}
