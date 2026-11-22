"""Evaluation of where (mAP_S), when (mAP_T), and where and when (mAP_ST)."""
from __future__ import annotations

import csv
import gzip
import io
from collections import defaultdict

from ..data import load_archive
from ..queries import load_label_groups, load_queries
from .gt import GroundTruth, build_ground_truth
from .metrics import evaluate

__all__ = ["GroundTruth", "build_ground_truth", "evaluate", "read_candidates", "ground_truth", "evaluate_files"]

_ALIASES = {"query": ("query", "internal_key"), "source": ("source", "dataset"), "location": ("location", "path"),
            "t_b": ("t_b", "t_before"), "t_a": ("t_a", "t_after"), "score": ("score",)}


def _open(path):
    p = str(path)
    return io.TextIOWrapper(gzip.open(p, "rb"), newline="") if p.endswith(".gz") else open(p, newline="")


def read_candidates(path, gt: GroundTruth) -> dict:
    """CSV with columns query,source,location,t_b,t_a,score -> {query: {location key: [(t_b, t_a, score)]}}.
    Rows of other queries or locations are ignored."""
    queries, known = {q.key for q in gt.queries}, {l.key for l in gt.locations}
    cands = defaultdict(lambda: defaultdict(list))
    with _open(path) as f:
        r = csv.DictReader(f)
        col = {k: next(a for a in al if a in r.fieldnames) for k, al in _ALIASES.items()}
        for row in r:
            q, loc = row[col["query"]], (row[col["source"]], row[col["location"]])
            if q in queries and loc in known:
                cands[q][loc].append((int(row[col["t_b"]]), int(row[col["t_a"]]), float(row[col["score"]])))
    return cands


def ground_truth(archive, dataset: str) -> GroundTruth:
    return build_ground_truth(load_archive(archive), load_queries(dataset), load_label_groups(dataset))


def evaluate_files(archive, dataset: str, where: str, when: str | None = None, **kw) -> dict:
    """mAP_S from the `where` candidates, mAP_T and mAP_ST from the `when` candidates (default: the same file)."""
    gt = ground_truth(archive, dataset)
    rw = evaluate(gt, read_candidates(where, gt), **kw)
    rt = rw if when in (None, where) else evaluate(gt, read_candidates(when, gt), **kw)
    return {"mAP": {"S": rw["mAP"]["S"], "T": rt["mAP"]["T"], "ST": rt["mAP"]["ST"]}, "where": rw, "when": rt}
