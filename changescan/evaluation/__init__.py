"""Evaluation of where (mAP_S), when (mAP_T), and where and when (mAP_ST).

Candidate files are CSVs with one row per scored interval: query,source,location,t_b,t_a,score (the paper's own
files name these internal_key,dataset,path,t_before,t_after,score; both are read). A method that ranks locations by a
score of its own (temporal choice) also writes a location-score file: query,source,location,score.

Search space of the main paper (Sec. 3): where is ranked from the candidates over all image pairs; when and where-and-
when from the steps (t, t+1) for additions and reductions and all pairs for transitions. `steps_only` restricts a set
of all-pairs candidates to that space with the same scores, as done for every baseline of Table 2.
"""
from __future__ import annotations

import csv
import gzip
import io
import random
from collections import defaultdict

import numpy as np

from ..data import load_archive
from ..queries import load_label_groups, load_queries
from .gt import GroundTruth, build_ground_truth
from .metrics import evaluate

__all__ = ["GroundTruth", "build_ground_truth", "evaluate", "read_candidates", "read_location_scores", "steps_only",
           "ground_truth", "evaluate_files", "random_baseline"]

_ALIASES = {"query": ("query", "internal_key"), "source": ("source", "dataset"), "location": ("location", "path"),
            "t_b": ("t_b", "t_before"), "t_a": ("t_a", "t_after"), "score": ("score",)}


def _open(path):
    p = str(path)
    return io.TextIOWrapper(gzip.open(p, "rb"), newline="") if p.endswith(".gz") else open(p, newline="")


def _columns(fieldnames, need):
    # the paper's files carry both `query` (the text) and `internal_key` (the key): prefer the key
    al = dict(_ALIASES, query=("internal_key", "query"))
    return {k: next(a for a in al[k] if a in fieldnames) for k in need}


def read_candidates(path, gt: GroundTruth) -> dict:
    """-> {query: {location key: [(t_b, t_a, score)]}}. Rows of other queries or locations are ignored."""
    queries, known = {q.key for q in gt.queries}, {l.key for l in gt.locations}
    cands = defaultdict(lambda: defaultdict(list))
    with _open(path) as f:
        r = csv.DictReader(f)
        col = _columns(r.fieldnames, ("query", "source", "location", "t_b", "t_a", "score"))
        for row in r:
            q, loc = row[col["query"]], (row[col["source"]], row[col["location"]])
            if q in queries and loc in known:
                cands[q][loc].append((int(row[col["t_b"]]), int(row[col["t_a"]]), float(row[col["score"]])))
    return cands


def read_location_scores(path, gt: GroundTruth) -> dict:
    """-> {query: {location key: score}}."""
    queries, known = {q.key for q in gt.queries}, {l.key for l in gt.locations}
    out = defaultdict(dict)
    with _open(path) as f:
        r = csv.DictReader(f)
        col = _columns(r.fieldnames, ("query", "source", "location", "score"))
        for row in r:
            q, loc = row[col["query"]], (row[col["source"]], row[col["location"]])
            if q in queries and loc in known:
                out[q][loc] = float(row[col["score"]])
    return out


def steps_only(cands: dict, gt: GroundTruth) -> dict:
    """Keep the steps (t, t+1) of additions and reductions and every pair of transitions, with the same scores."""
    kind = {q.key: q.kind for q in gt.queries}
    return {q: (cq if kind.get(q) == "transition" else
                {loc: [c for c in lst if c[1] == c[0] + 1] for loc, lst in cq.items()})
            for q, cq in cands.items()}


def ground_truth(archive, dataset: str) -> GroundTruth:
    return build_ground_truth(load_archive(archive), load_queries(dataset), load_label_groups(dataset))


def evaluate_files(archive, dataset: str, where: str, when: str | None = None, steps: bool = False,
                   where_locations: str | None = None, when_locations: str | None = None, **kw) -> dict:
    """mAP_S from the `where` candidates, mAP_T and mAP_ST from the `when` candidates (default: the same file).
    steps=True restricts the `when` candidates to the steps (see `steps_only`); *_locations are optional location-score
    files of methods that rank locations by their own score."""
    gt = ground_truth(archive, dataset)
    cw = read_candidates(where, gt)
    lw = read_location_scores(where_locations, gt) if where_locations else None
    rw = evaluate(gt, cw, lw, **kw)
    if when in (None, where) and not steps and when_locations in (None, where_locations):
        rt = rw
    else:
        ct = cw if when in (None, where) else read_candidates(when, gt)
        if steps:
            ct = steps_only(ct, gt)
        lt = read_location_scores(when_locations, gt) if when_locations else lw
        rt = evaluate(gt, ct, lt, **kw)
    return {"mAP": {"S": rw["mAP"]["S"], "T": rt["mAP"]["T"], "ST": rt["mAP"]["ST"]}, "where": rw, "when": rt}


def random_baseline(gt: GroundTruth, seeds: int = 20, **kw) -> dict:
    """The Random row of Table 2: uniform location scores and interval scores (all pairs for where; the steps for
    additions and reductions and all pairs for transitions for when), mean over `seeds` runs.
    -> {"mAP": {"S", "T", "ST"}, "runs": [...]}"""
    kind = {q.key: q.kind for q in gt.queries}
    runs = []
    for seed in range(seeds):
        # one random stream per run, consumed per (query, location) in a fixed order: interval scores, then the
        # location score. mAP_S depends only on the location scores, so a single run serves where and when.
        rng = random.Random(seed)
        cands, locs = {}, {}
        for q in gt.queries:
            step = kind[q.key] != "transition"
            cq, lq = {}, {}
            for loc in gt.locations:
                T = loc.T
                cq[loc.key] = [(i, j, rng.random()) for i in range(T) for j in range(i + 1, T) if not step or j == i + 1]
                lq[loc.key] = rng.random()
            cands[q.key], locs[q.key] = cq, lq
        runs.append(evaluate(gt, cands, locs, **kw)["mAP"])
    return {"mAP": {k: float(np.mean([r[k] for r in runs])) for k in ("S", "T", "ST")}, "runs": runs}
