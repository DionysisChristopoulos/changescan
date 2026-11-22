"""Adapter between our archives and the public Text-ITSR code (Hoxha et al., 2025): its inputs and its scores.

Text-ITSR scores every ordered pair of every location for every query; with `save_candidates.patch` applied, its
multitemporal evaluator writes them to <LOG_DIR>/candidates.csv.gz (query,internal_key,dataset,path,t_before,t_after,
score). This script

  inputs      writes, for an archive, Text-ITSR's evaluation inputs: one sequence JSONL per source (path, image file
              names, no labels), the query keys and texts of the dataset, and the config entries that point to them;
  candidates  converts Text-ITSR's candidates.csv.gz to our candidate format (query,source,location,t_b,t_a,score).

  python baselines/text_itsr/to_candidates.py inputs --archive data/fcprague --dataset fcprague --out textitsr/fcprague
  python baselines/text_itsr/to_candidates.py candidates --archive data/fcprague --dataset fcprague \
      --scores <LOG_DIR>/candidates.csv.gz --out runs/fcprague/text_itsr.csv.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

from changescan.data import load_archive
from changescan.queries import load_queries


def textitsr_path(loc) -> tuple[str, str, list[str]]:
    """(image root, sequence path, image file names): Text-ITSR reads image t at <root>/<path>/<names[t]>."""
    parents = {str(Path(p).parent) for p in loc.images}
    if len(parents) != 1:
        raise ValueError(f"{loc.key}: the images of a location must share one folder")
    parent = parents.pop()
    path = loc.location if parent.endswith("/" + loc.location) else Path(parent).name
    return parent[: len(parent) - len(path) - 1], path, [Path(p).name for p in loc.images]


def write_inputs(archive, dataset, out) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, roots = {}, {}
    for loc in load_archive(archive):
        root, path, names = textitsr_path(loc)
        if roots.setdefault(loc.source, root) != root:
            raise ValueError(f"source {loc.source}: images under more than one root")
        rows.setdefault(loc.source, []).append({"dataset": loc.source, "path": path, "timestamps": names,
                                                "tracks": [], "query_labels": {}, "query_ref_time": {}})
    for src, rs in rows.items():
        (out / f"{src}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    queries = [{"key": q.key, "text": q.text} for q in load_queries(dataset)]
    (out / "queries.json").write_text(json.dumps({"queries": queries}, indent=1))
    cfg = {"EVAL_DATASETS": list(rows),
           "EVAL_DATASET_CONFIGS": {s: {"root": roots[s], "caption_jsonl": str((out / f"{s}.jsonl").resolve())}
                                    for s in rows},
           "EVAL_QUERIES_JSON": str((out / "queries.json").resolve()),
           "EVAL_SAVE_CANDIDATES": True, "USE_STRUCTURED_JSON": True}
    (out / "eval_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{sum(map(len, rows.values()))} locations, {len(queries)} queries -> {out}")


def convert(archive, dataset, scores, out) -> None:
    locs = {}
    for loc in load_archive(archive):
        locs[(loc.source, textitsr_path(loc)[1])] = loc
    keys = {q.key for q in load_queries(dataset)}
    p = str(scores)
    f = io.TextIOWrapper(gzip.open(p, "rb"), newline="") if p.endswith(".gz") else open(p, newline="")
    seen, n = set(), 0
    op = gzip.open if str(out).endswith(".gz") else open
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with f, op(out, "wt") as g:
        g.write("query,source,location,t_b,t_a,score\n")
        for r in csv.DictReader(f):
            loc = locs.get((r["dataset"], r["path"]))
            if r["internal_key"] not in keys or loc is None:
                continue
            g.write(f"{r['internal_key']},{loc.source},{loc.location},{int(r['t_before'])},{int(r['t_after'])},"
                    f"{float(r['score'])!r}\n")
            seen.add(r["internal_key"])
            n += 1
    expected = len(keys) * sum(l.T * (l.T - 1) // 2 for l in locs.values())
    if keys - seen or n != expected:
        print(f"warning: {n} of {expected} (query, pair) scores; queries without scores: {sorted(keys - seen)}")
    print(f"{n} candidates -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inputs", "candidates"):
        p = sub.add_parser(name)
        p.add_argument("--archive", required=True)
        p.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
        p.add_argument("--out", required=True)
        if name == "candidates":
            p.add_argument("--scores", required=True, help="Text-ITSR's <LOG_DIR>/candidates.csv.gz")
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        write_inputs(a.archive, a.dataset, a.out)
    else:
        convert(a.archive, a.dataset, a.scores, a.out)


if __name__ == "__main__":
    main()
