"""Command line.

  changescan index    --archive data/fcprague --model georsclip_l14 --out indexes/fcprague_georsclip_l14.pt
  changescan run      --index indexes/fcprague_georsclip_l14.pt --dataset fcprague --out runs/fcprague_georsclip_l14
  changescan evaluate --archive data/fcprague --dataset fcprague --run runs/fcprague_georsclip_l14
  changescan evaluate --archive data/fcprague --dataset fcprague --where cands.csv.gz --steps   # a baseline
  changescan random   --archive data/fcprague --dataset fcprague
  changescan baseline --index indexes/fcprague_georsclip_l14.pt --dataset fcprague --method cusum --out runs/cusum.csv.gz
  changescan query    --index indexes/fcprague_georsclip_l14.pt --model georsclip_l14 --before vegetation --after "solar farm"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .queries import Query, load_queries


def _index(a):
    from .encoders import build_encoder
    from .index import build_index
    idx = build_index(a.archive, build_encoder(a.model, device=a.device), grid=a.grid)
    idx.save(a.out)
    print(json.dumps(idx.meta))


def _run(a):
    from .index import Index
    from .scan import ABLATIONS, ChangeScan, Settings, write_candidates
    idx = Index.load(a.index)
    cs = ChangeScan(idx, Settings(**ABLATIONS[a.ablation]), device=a.device,
                    dtype=torch.float64 if a.float64 else torch.float32)
    where, when, t0 = {}, {}, time.time()
    for q in load_queries(a.dataset):
        where[q.key], when[q.key] = cs.candidates(q)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_candidates(out / "where.csv.gz", where, idx.keys)
    write_candidates(out / "when.csv.gz", when, idx.keys)
    print(f"{len(where)} queries in {time.time() - t0:.1f}s -> {out}")


def _baseline(a):
    from .baselines import CHANGE_POINTS, CLASSIFY_COMPARE, change_point_candidates, classify_compare_candidates
    from .baselines.change_points import scan_for_baselines
    from .index import Index
    from .scan import write_candidates
    idx = Index.load(a.index)
    cs, queries, res, cache, t0 = scan_for_baselines(idx, device=a.device or "cpu"), load_queries(a.dataset), {}, {}, time.time()
    for q in queries:
        if a.method in CHANGE_POINTS:
            res[q.key] = change_point_candidates(cs, q, a.method, cache)
        elif a.method in CLASSIFY_COMPARE:
            res[q.key] = classify_compare_candidates(cs, q, queries, a.method, cache)
        else:
            raise SystemExit(f"unknown baseline {a.method}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_candidates(out, res, idx.keys)
    print(f"{len(res)} queries in {time.time() - t0:.1f}s -> {out}")


def _evaluate(a):
    from .evaluation import evaluate_files
    if a.run:
        run = Path(a.run)
        where, when, out = str(run / "where.csv.gz"), str(run / "when.csv.gz"), run / "metrics.json"
    else:
        if not a.where:
            raise SystemExit("evaluate needs --run or --where")
        where, when, out = a.where, a.when, Path(a.out) if a.out else None
    r = evaluate_files(a.archive, a.dataset, where, when, steps=a.steps,
                       where_locations=a.where_locations, when_locations=a.when_locations)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, indent=1, default=float))
    print(" ".join(f"mAP_{k} {v:.1f}" for k, v in r["mAP"].items()))


def _random(a):
    from .evaluation import ground_truth, random_baseline
    r = random_baseline(ground_truth(a.archive, a.dataset), seeds=a.seeds)
    print(" ".join(f"mAP_{k} {v:.1f}" for k, v in r["mAP"].items()))


def _query(a):
    from .index import Index
    from .scan import ChangeScan
    enc = None
    if a.model:
        from .encoders import build_encoder
        enc = build_encoder(a.model, device=a.device)
    cs = ChangeScan(Index.load(a.index), device=a.device, encoder=enc)
    t0 = time.time()
    res = cs.search(Query.from_states(a.before, a.after), top=a.top)
    print(f"query answered in {time.time() - t0:.2f}s")
    print("where:")
    for (src, loc), s in res["where"][:a.top]:
        tb, ta, _ = res["when"].get((src, loc), (None, None, None))
        print(f"  {loc:30s} score {s:+.3f}  when: images {tb} -> {ta}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="changescan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="embed the images and grid cells of an archive once")
    p.add_argument("--archive", required=True); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
    p.add_argument("--grid", type=int, default=3); p.add_argument("--device", default="cuda"); p.set_defaults(fn=_index)
    p = sub.add_parser("run", help="score the queries of a dataset and write the candidates")
    p.add_argument("--index", required=True); p.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    p.add_argument("--out", required=True); p.add_argument("--ablation", default="default")
    p.add_argument("--device", default=None); p.add_argument("--float64", action="store_true"); p.set_defaults(fn=_run)
    p = sub.add_parser("evaluate", help="mAP_S, mAP_T, mAP_ST of a run")
    p.add_argument("--archive", required=True); p.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    p.add_argument("--run", default=None, help="a folder written by `changescan run`")
    p.add_argument("--where", default=None, help="candidate file for mAP_S (instead of --run)")
    p.add_argument("--when", default=None, help="candidate file for mAP_T and mAP_ST (default: --where)")
    p.add_argument("--steps", action="store_true", help="when: keep the steps of additions and reductions (baselines)")
    p.add_argument("--where-locations", default=None, help="location scores for mAP_S (temporal choice)")
    p.add_argument("--when-locations", default=None, help="location scores for mAP_ST (temporal choice)")
    p.add_argument("--out", default=None); p.set_defaults(fn=_evaluate)
    p = sub.add_parser("baseline", help="an Index-based baseline of Table 2 -> one candidate file")
    p.add_argument("--index", required=True); p.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    p.add_argument("--method", required=True, choices=["cusum", "bocpd", "linear_segmentation", "top1_states",
                                                       "probabilities_states", "probabilities_corpus"])
    p.add_argument("--out", required=True); p.add_argument("--device", default=None); p.set_defaults(fn=_baseline)
    p = sub.add_parser("random", help="the Random row: mean over seeds of uniform scores")
    p.add_argument("--archive", required=True); p.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    p.add_argument("--seeds", type=int, default=20); p.set_defaults(fn=_random)
    p = sub.add_parser("query", help="answer one free-form query")
    p.add_argument("--index", required=True); p.add_argument("--model", default=None, help="needed for states outside the Index")
    p.add_argument("--before", default=None); p.add_argument("--after", default=None)
    p.add_argument("--top", type=int, default=10); p.add_argument("--device", default=None); p.set_defaults(fn=_query)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
