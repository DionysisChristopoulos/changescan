"""Detect changes (Table 2): training-free open-vocabulary change detection on every chronological pair of images.

  anychange  AnyChange (Zheng et al., 2024) + the SegEarth-OV identifier of DynamicEarth
  mci        DynamicEarth M-C-I, SAM ViT-H + DINOv2-B + SegEarth-OV (Li et al., 2025)
  imc        DynamicEarth I-M-C, MM-Grounding-DINO-L + SAM 2.1-L + DINO-B (Li et al., 2025)

A candidate (t_b, t_a) is scored by the area fraction of the change masks whose class goes background -> s
(addition), s -> background (reduction) or s_b -> s_a (transition); a location is ranked by its best candidate. See
change_detectors.py and imc.py for the settings.

  python -m baselines.ovcd.detect --method anychange --archive data/fcearth --dataset fcearth \
      --out runs/fcearth/anychange.csv.gz [--stage all|run|score] [--cache DIR] [--rank R --world W]

anychange and mci share one SAM ViT-H pass, so their run stage computes both into one cache directory.
Cache file of a location: pairs (P, 2) int16, all chronological pairs; scores_<ac|mci|imc> (P, Q) float32, the
candidate scores of the Q queries of the cache vocabulary (in its order); shape (H, W); meta (JSON); diagnostics
nchg_<ac|mci> (P,) (number of change masks) or n_boxes (T, S) (detections per date and state).
"""
from __future__ import annotations

import argparse

import numpy as np

from changescan.data import load_archive
from changescan.queries import load_queries

from .common import (CACHE_ROOT, build_vocabulary, cache_file, cache_vocabulary, meta, open_cache, save_npz, shard,
                     write_candidates)

KEYS = {"anychange": "scores_ac", "mci": "scores_mci", "imc": "scores_imc"}


def default_cache(dataset: str, method: str):
    return CACHE_ROOT / dataset / ("imc" if method == "imc" else "anychange_mci")


# ---------------------------------------------------------------------------------------------------- run (GPU)
def run(method, locs, V, cache_dir, device="cuda", prompt_chunk=4):
    import torch
    dev = torch.device(device)
    if method == "imc":
        from .imc import IMC, process_location
        M = IMC(V["states"], dev, prompt_chunk)
    else:
        from .change_detectors import Models, process_location
        M = Models(V["vocab"], dev)
    for n, loc in enumerate(locs):
        prs, scores, diag, shape = process_location(M, loc, V)
        save_npz(cache_file(cache_dir, loc), pairs=np.array(prs, np.int16), **scores, **diag, shape=np.array(shape),
                 meta=meta(loc))
        if n % 10 == 0 or n == len(locs) - 1:
            print(f"{method}: {n + 1}/{len(locs)} locations", flush=True)
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------- score (CPU)
def score(method, locs, queries, cache_dir, out, vocab_file=None) -> int:
    V = cache_vocabulary(cache_dir, path=vocab_file)
    col = {q["key"]: c for c, q in enumerate(V["queries"])}
    missing = [q.key for q in queries if q.key not in col]
    if missing:
        raise SystemExit(f"queries not in the cache vocabulary: {missing}")
    rows = {q.key: [] for q in queries}
    for loc in locs:
        z = open_cache(cache_dir, loc)
        prs, S = z["pairs"].tolist(), z[KEYS[method]]
        for q in queries:
            c = col[q.key]
            rows[q.key] += [(q.key, loc.source, loc.location, i, j, float(S[p, c])) for p, (i, j) in enumerate(prs)]
    return write_candidates(out, (r for q in queries for r in rows[q.key]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--method", required=True, choices=sorted(KEYS))
    ap.add_argument("--archive", required=True, help="archive folder (sequences.jsonl) or JSON config")
    ap.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"], help="query set")
    ap.add_argument("--out", help="candidates file (.csv or .csv.gz); needed by the score stage")
    ap.add_argument("--stage", default="all", choices=["all", "run", "score"])
    ap.add_argument("--cache", help="cache directory (default: $OVCD_CACHE/<dataset>/{anychange_mci|imc})")
    ap.add_argument("--cache-vocab", help="vocabulary file of the caches (default: <cache>/vocab.json)")
    ap.add_argument("--rank", type=int, default=0, help="run stage: this shard of the locations")
    ap.add_argument("--world", type=int, default=1, help="run stage: number of shards")
    ap.add_argument("--prompt-chunk", type=int, default=4, help="imc: state prompts per detector forward (memory)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cache_dir = a.cache or default_cache(a.dataset, a.method)
    locs, queries = load_archive(a.archive), load_queries(a.dataset)
    if a.stage in ("all", "run"):
        V = cache_vocabulary(cache_dir, build_vocabulary(queries))
        key = KEYS[a.method]
        todo = shard(locs, a.rank, a.world, cache_dir, done=lambda p: key in np.load(p).files)
        if todo:
            run(a.method, todo, V, cache_dir, a.device, a.prompt_chunk)
    if a.stage in ("all", "score"):
        if not a.out:
            ap.error("--out is needed to score")
        score(a.method, locs, queries, cache_dir, a.out, a.cache_vocab)


if __name__ == "__main__":
    main()
