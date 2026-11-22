"""Shared helpers of the MLLM baselines: image pairs of an archive, JSONL caches, candidate and location-score files.

Every baseline scores the ordered image pairs (t_b < t_a) of every location, in archive order, and writes one candidate
file (query,source,location,t_b,t_a,score; `changescan.scan.write_candidates`). Temporal choice also writes a
location-score file (query,source,location,score).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from changescan.data import Location
from changescan.scan import Candidates, write_candidates

__all__ = ["pairs", "pair_key", "read_jsonl", "append_jsonl", "write_scores", "write_location_scores"]


def pairs(locs: list[Location]) -> list[tuple[int, int, int]]:
    """(location index, t_b, t_a) of every ordered pair of every location, in archive order."""
    return [(l, i, j) for l, loc in enumerate(locs) for i in range(loc.T) for j in range(i + 1, loc.T)]


def pair_key(loc: Location, i: int, j: int) -> tuple:
    return (loc.source, loc.location, int(i), int(j))


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_scores(path, locs: list[Location], scores: dict) -> None:
    """scores: {query key: {(location index, t_b, t_a): score}} -> candidate CSV (gzip if the path ends in .gz)."""
    res = {}
    for qk, s in scores.items():
        items = list(s.items())
        res[qk] = Candidates(np.array([k[0] for k, _ in items], dtype=np.int64), np.array([k[1] for k, _ in items]),
                             np.array([k[2] for k, _ in items]), np.array([v for _, v in items], dtype=np.float64))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_candidates(path, res, [loc.key for loc in locs])


def write_location_scores(path, scores: dict) -> None:
    """scores: {query key: {(source, location): score}} -> CSV query,source,location,score."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt") as f:
        f.write("query,source,location,score\n")
        for qk, s in scores.items():
            for (src, loc), v in s.items():
                f.write(f"{qk},{src},{loc},{float(v)!r}\n")
