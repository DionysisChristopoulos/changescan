"""The Index: everything ChangeScan needs from the archive, computed once.

* image embeddings of every image and of its grid cells: a (V, N, D) tensor, V = 1 + grid^2 views (view 0 = full image),
  N = images of the archive, location by location, oldest first;
* the 1,000-term centering corpus, each term embedded with the ten templates (supplementary, "Prompts and Settings"):
  `unit` = normalized mean of the normalized template embeddings (used to find the nearest corpus term of a state) and
  `centered` = the mean raw embedding minus the corpus mean, normalized (main paper, Eq. 2); `mean` = the corpus mean;
* `states`: the `unit` vectors of the query states, so that the paper's queries run without the text encoder.

A query only embeds the text of its states (or none, for the paper's queries) and scans this tensor.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .data import Location, load_archive, views
from .prompts import TEMPLATES
from .queries import load_corpus, load_queries

FORMAT = 1


@dataclass
class Index:
    keys: list                       # (source, location) per location
    T: list                          # images per location
    image: torch.Tensor              # (V, N, D) raw image embeddings
    terms: list                      # corpus terms
    unit: torch.Tensor               # (K, D)
    centered: torch.Tensor           # (K, D)
    mean: torch.Tensor               # (1, D)
    states: dict = field(default_factory=dict)   # state text -> (D,) unit vector
    meta: dict = field(default_factory=dict)

    @property
    def views(self) -> int:
        return self.image.shape[0]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": FORMAT, **self.__dict__}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Index":
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d.pop("format", None) != FORMAT:
            raise ValueError(f"{path}: not a ChangeScan index of format {FORMAT}")
        return cls(**d)


def embed_terms(encoder, terms) -> tuple[torch.Tensor, torch.Tensor]:
    """(raw mean over the templates, unit) of every term: (K, D) each."""
    raw_means, units = [], []
    for term in terms:
        raw = encoder.encode_texts([t.format(term) for t in TEMPLATES])
        raw_means.append(raw.mean(0, keepdim=True))
        units.append(F.normalize(F.normalize(raw, dim=-1).mean(0, keepdim=True), dim=-1))
    return torch.cat(raw_means), torch.cat(units)


def text_bank(encoder, corpus=None, states=None) -> dict:
    corpus = corpus or load_corpus()
    raw, unit = embed_terms(encoder, corpus)
    mean = raw.mean(0, keepdim=True)
    if states is None:   # the states of the paper's queries
        states = sorted({s for ds in ("fcearth", "fcprague") for q in load_queries(ds) for s in q.states})
    _, su = embed_terms(encoder, states)
    return {"terms": corpus, "unit": unit, "centered": F.normalize(raw - mean, dim=-1), "mean": mean,
            "states": {s: su[i] for i, s in enumerate(states)}}


def build_index(archive: str | Path | list[Location], encoder, grid: int = 3, corpus=None, states=None,
                images_per_batch: int = 32) -> Index:
    locs = load_archive(archive) if not isinstance(archive, list) else archive
    t0 = time.time()
    from PIL import Image
    paths = [p for loc in locs for p in loc.images]
    V = 1 + (grid * grid if grid > 1 else 0)
    chunks = []
    for i in tqdm(range(0, len(paths), images_per_batch), desc=f"index {encoder.name}", unit="batch"):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + images_per_batch]]
        vs = [views(im, grid) for im in ims]                      # per image: V PIL views
        flat = [v[k] for k in range(V) for v in vs]               # view-major
        e = encoder.encode_images(flat)
        chunks.append(e.view(V, len(ims), -1))
    image = torch.cat(chunks, dim=1)
    t_img = time.time() - t0
    bank = text_bank(encoder, corpus, states)
    meta = {"model": encoder.name, "grid": grid, "images": len(paths), "seconds_images": t_img,
            "seconds_total": time.time() - t0}
    return Index(keys=[l.key for l in locs], T=[l.T for l in locs], image=image, meta=meta, **bank)
