"""Shared pieces of the open-vocabulary segmentation and change-detection baselines.

Both families split into an expensive model pass and a cheap scoring step:

  run    one GPU pass over the archive that writes one cache file per location, <cache>/<md5(source/location)>.npz
  score  CPU only: candidates.csv(.gz) with one row per (query, location, t_b < t_a) from the cache files

Vocabulary. Every method sees the states of the dataset's queries plus the single word `background` (the word the
methods' own configurations use for binary tasks). Per query the method is given [background, s] (addition,
reduction) or [background, s_b, s_a] (transition). The vocabulary of a cache directory is written next to the cache
files (`vocab.json`), so that scoring maps state and query names to the arrays of that cache.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

BACKGROUND = "background"
HERE = Path(__file__).resolve().parent
THIRD_PARTY = Path(os.environ.get("OVCD_THIRD_PARTY", HERE / "third_party"))
WEIGHTS = Path(os.environ.get("OVCD_WEIGHTS", HERE / "weights"))
CACHE_ROOT = Path(os.environ.get("OVCD_CACHE", "cache/ovcd"))


# ---------------------------------------------------------------------------------------------------- vocabulary
def build_vocabulary(queries) -> dict:
    """vocab = [background] + the sorted state names; per query its states and their indices in vocab."""
    states = sorted({s for q in queries for s in q.states})
    vocab = [BACKGROUND] + states
    idx = {n: i for i, n in enumerate(vocab)}
    qs = [{"key": q.key, "kind": q.kind, "nouns": list(q.states), "vocab_idx": [0] + [idx[s] for s in q.states]}
          for q in queries]
    return {"vocab": vocab, "states": states, "queries": qs,
            "transitions": [q.key for q in queries if q.kind == "transition"]}


def cache_vocabulary(cache_dir, vocab: dict | None = None, path=None) -> dict:
    """Read the vocabulary of a cache directory (or `path`); with `vocab`, write it if absent and check it otherwise."""
    p = Path(path) if path else Path(cache_dir) / "vocab.json"
    if vocab is None:
        if not p.exists():
            raise SystemExit(f"no vocabulary for the caches in {cache_dir}: expected {p}")
        return json.loads(p.read_text())
    if p.exists():
        old = json.loads(p.read_text())
        if (old["vocab"], old["transitions"], [q["key"] for q in old["queries"]]) != \
           (vocab["vocab"], vocab["transitions"], [q["key"] for q in vocab["queries"]]):
            raise SystemExit(f"{cache_dir} holds caches of another vocabulary; use another --cache directory")
        return old
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(vocab, indent=1))
    return vocab


# ---------------------------------------------------------------------------------------------------- caches
def loc_id(loc) -> str:
    """Cache file stem of a location: md5 of "source/location"."""
    return hashlib.md5(f"{loc.source}/{loc.location}".encode()).hexdigest()


def cache_file(cache_dir, loc) -> Path:
    return Path(cache_dir) / f"{loc_id(loc)}.npz"


def meta(loc, **extra) -> np.ndarray:
    return np.array(json.dumps({"source": loc.source, "location": loc.location, "timestamps": list(loc.timestamps),
                                **extra}))


def save_npz(path, **arrays) -> None:
    """Atomic write (a crashed job never leaves a truncated cache file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def open_cache(cache_dir, loc):
    """The cache file of a location, checked against the archive."""
    p = cache_file(cache_dir, loc)
    if not p.exists():
        raise SystemExit(f"missing cache file {p} for {loc.key}: run the model pass first")
    z = np.load(p)
    m = json.loads(str(z["meta"]))
    assert m.get("location", m.get("path")) == loc.location and len(m["timestamps"]) == loc.T, (p, loc.key)
    return z


def shard(locs, rank: int, world: int, cache_dir, done=None) -> list:
    """Locations of this rank whose cache file is missing (or, with `done`, fails done(path))."""
    mine = locs[rank::world]
    out = []
    for l in mine:
        p = cache_file(cache_dir, l)
        if not p.exists() or (done is not None and not done(p)):
            out.append(l)
    print(f"[rank {rank}] {len(mine)} locations, {len(out)} to do", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------- misc
def pairs(T: int) -> list[tuple[int, int]]:
    """All chronological pairs (t_b, t_a), t_b < t_a."""
    return [(i, j) for i in range(T) for j in range(i + 1, T)]


def load_rgb(path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def write_candidates(path, rows) -> int:
    """rows: (query key, source, location, t_b, t_a, score) -> CSV (gzip if path ends in .gz) in the release format.
    Scores are written in full precision (exact ties matter to the evaluator's tie-break)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    n = 0
    with op(path, "wt") as f:
        f.write("query,source,location,t_b,t_a,score\n")
        for q, src, loc, i, j, s in rows:
            f.write(f"{q},{src},{loc},{int(i)},{int(j)},{float(s)!r}\n")
            n += 1
    print(path, n, "rows", flush=True)
    return n
