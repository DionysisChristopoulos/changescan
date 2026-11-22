"""Command line.

  changescan index    --archive data/fcprague --model georsclip_l14 --out indexes/fcprague_georsclip_l14.pt
  changescan run      --index indexes/fcprague_georsclip_l14.pt --dataset fcprague --out runs/fcprague_georsclip_l14
  changescan evaluate --archive data/fcprague --dataset fcprague --run runs/fcprague_georsclip_l14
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


def _evaluate(a):
    from .evaluation import evaluate_files
    run = Path(a.run)
    r = evaluate_files(a.archive, a.dataset, str(run / "where.csv.gz"), str(run / "when.csv.gz"))
    (run / "metrics.json").write_text(json.dumps(r, indent=1, default=float))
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
    p.add_argument("--run", required=True); p.set_defaults(fn=_evaluate)
    p = sub.add_parser("query", help="answer one free-form query")
    p.add_argument("--index", required=True); p.add_argument("--model", default=None, help="needed for states outside the Index")
    p.add_argument("--before", default=None); p.add_argument("--after", default=None)
    p.add_argument("--top", type=int, default=10); p.add_argument("--device", default=None); p.set_defaults(fn=_query)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
