"""Segment, compare (Table 2): segment every image with a training-free open-vocabulary segmenter, then score every
candidate interval (t_b, t_a) by how the area of the queried states changes.

  addition    area(s, t_a) - area(s, t_b)                with the vocabulary [background, s]
  reduction   area(s, t_b) - area(s, t_a)                with the vocabulary [background, s]
  transition  fraction of pixels labelled s_b at t_b and s_a at t_a, with [background, s_b, s_a]

Pixel maps are at the original image resolution. SAM 3 (Carion et al., 2025) segments one text prompt per state with
no competition between classes: the map of a state is the union of its instance masks, and a transition is scored on
the two states' own masks (pixels in the s_b mask at t_b and in the s_a mask at t_a). Candidates are all chronological
pairs; a location is ranked by its best candidate.

  python -m baselines.ovcd.segment --method segearth --archive data/fcearth --dataset fcearth \
      --out runs/fcearth/segearth.csv.gz [--stage all|run|score] [--cache DIR] [--rank R --world W]

Cache file of a location (CLIP segmenters):
  areas_bin   (T, S) float32   area fraction of state s with the vocabulary [background, s] (S = sorted states)
  tri__<key>  (T, H, W) uint8  label map (0 background, 1 s_b, 2 s_a) of transition query <key>
SAM 3: areas_bin (T, S) and bin__<s> (T, ceil(H W / 8)) uint8, the union masks of state s (np.packbits, row-major).
Both: shape (H, W), meta (JSON: source, location, timestamps).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from changescan.data import load_archive
from changescan.queries import load_queries

from .common import (CACHE_ROOT, THIRD_PARTY, WEIGHTS, build_vocabulary, cache_file, cache_vocabulary, load_rgb, meta,
                     open_cache, pairs, save_npz, shard, write_candidates)

METHODS = ("segearth", "clearclip", "sclip", "sam3")
SAM3_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"       # facebook/sam3 on Hugging Face


# ---------------------------------------------------------------------------------------------------- run (GPU)
def run_clip_segmenter(method, locs, V, cache_dir, device="cuda"):
    """One forward pass per image gives the logits of every vocabulary name; the per-query segmentations are the
    official postprocessing restricted to the query's classes."""
    import cv2
    import torch
    from .segmenters import Segmenter, mmseg_input, softmax_argmax
    vocab, trans = V["vocab"], V["transitions"]
    qmap = {q["key"]: q for q in V["queries"]}
    model = Segmenter(method, vocab, torch.device(device))
    ls, pt = model.logit_scale, model.prob_thd
    for n, loc in enumerate(locs):
        areas, tri, shape0 = [], [], None
        for path in loc.images:
            rgb = load_rgb(path)
            H, W = rgb.shape[:2]
            lg = model.logits(mmseg_input(rgb, model.resize_scale, device), (H, W))[0]   # (V, H, W)
            ab = []
            for s in range(1, len(vocab)):
                lab, _ = softmax_argmax(lg, [0, s], ls, pt)
                ab.append((lab == 1).float().mean().item())
            maps = [softmax_argmax(lg, qmap[k]["vocab_idx"], ls, pt)[0].to(torch.uint8) for k in trans]
            maps = torch.stack(maps).cpu().numpy() if maps else np.zeros((0, H, W), np.uint8)
            if shape0 is None:
                shape0 = (H, W)
            elif (H, W) != shape0:                                    # one pixel grid per location
                maps = np.stack([cv2.resize(m, (shape0[1], shape0[0]), interpolation=cv2.INTER_NEAREST)
                                 for m in maps]) if len(maps) else np.zeros((0,) + shape0, np.uint8)
            areas.append(np.array(ab, np.float32))
            tri.append(maps)
        tri = np.stack(tri)                                           # (T, K, H, W)
        save_npz(cache_file(cache_dir, loc), areas_bin=np.stack(areas),
                 **{f"tri__{k}": tri[:, i] for i, k in enumerate(trans)}, shape=np.array(shape0), meta=meta(loc))
        if n % 20 == 0 or n == len(locs) - 1:
            print(f"{method}: {n + 1}/{len(locs)} locations", flush=True)


def run_sam3(locs, V, cache_dir, device="cuda"):
    """SAM 3 image predictor with its defaults (Sam3Processor: resolution 1008, confidence 0.5), bf16 autocast as in
    the official examples; one text prompt per state; the state's map is the union of the returned instance masks."""
    import torch
    from PIL import Image
    sys.path.insert(0, str(THIRD_PARTY / "sam3"))
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    ckpt = WEIGHTS / "sam3/sam3.pt"
    model = (build_sam3_image_model(checkpoint_path=str(ckpt), load_from_HF=False) if ckpt.exists() else
             build_sam3_image_model(load_from_HF=True))
    proc = Sam3Processor(model)
    states = V["states"]
    with torch.autocast(device, dtype=torch.bfloat16):
        for n, loc in enumerate(locs):
            areas, bins, shape0 = [], [], None
            for path in loc.images:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    if shape0 is None:
                        shape0 = (im.size[1], im.size[0])
                    elif (im.size[1], im.size[0]) != shape0:
                        im = im.resize((shape0[1], shape0[0]), Image.BILINEAR)
                    state = proc.set_image(im)
                a_t, b_t = [], []
                for s in states:
                    proc.reset_all_prompts(state)
                    proc.set_text_prompt(prompt=s, state=state)
                    m = state["masks"]
                    u = m.any(0)[0] if len(m) else torch.zeros(shape0, dtype=torch.bool, device=m.device)
                    a_t.append(u.float().mean().item())
                    b_t.append(u.cpu().numpy())
                areas.append(np.array(a_t, np.float32))
                bins.append(np.packbits(np.stack(b_t).reshape(len(states), -1), axis=1))
            bins = np.stack(bins)                                     # (T, S, HW / 8)
            save_npz(cache_file(cache_dir, loc), areas_bin=np.stack(areas),
                     **{f"bin__{i}": bins[:, i] for i in range(len(states))}, shape=np.array(shape0), meta=meta(loc))
            if n % 20 == 0 or n == len(locs) - 1:
                print(f"sam3: {n + 1}/{len(locs)} locations", flush=True)


# ---------------------------------------------------------------------------------------------------- score (CPU)
def location_scores(z, V, query, T: int) -> list[tuple[int, int, float]]:
    """(t_b, t_a, score) of every chronological pair of one location for one query (a Query of the release)."""
    states, files = V["states"], set(z.files)
    pr = pairs(T)
    if query.kind in ("addition", "reduction"):
        a = z["areas_bin"].astype(np.float64)[:, states.index(query.states[0])]
        if query.kind == "addition":
            return [(i, j, float(a[j] - a[i])) for i, j in pr]
        return [(i, j, float(a[i] - a[j])) for i, j in pr]
    key = query.key
    if f"tri__{key}" in files:                                        # label maps with [background, s_b, s_a]
        t = z[f"tri__{key}"]
    elif "tri" in files:                                              # the same maps, stacked over transition queries
        t = z["tri"][:, V["transitions"].index(key)]
    else:                                                             # SAM 3: the two states' own masks
        hw = int(np.prod(z["shape"]))
        sb, sa = states.index(query.before), states.index(query.after)
        if f"bin__{sb}" in files:
            b1, b2 = (np.unpackbits(z[f"bin__{s}"], axis=1)[:, :hw].astype(bool) for s in (sb, sa))
        else:
            bins = np.unpackbits(z["bin_packed"], axis=2)[:, :, :hw].astype(bool)
            b1, b2 = bins[:, sb], bins[:, sa]
        return [(i, j, float(np.mean(b1[i] & b2[j]))) for i, j in pr]
    return [(i, j, float(np.mean((t[i] == 1) & (t[j] == 2)))) for i, j in pr]


def score(locs, queries, cache_dir, out, vocab_file=None) -> int:
    V = cache_vocabulary(cache_dir, path=vocab_file)
    rows = {q.key: [] for q in queries}
    for loc in locs:
        z = open_cache(cache_dir, loc)
        for q in queries:
            rows[q.key] += [(q.key, loc.source, loc.location, i, j, s) for i, j, s in location_scores(z, V, q, loc.T)]
    return write_candidates(out, (r for q in queries for r in rows[q.key]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--archive", required=True, help="archive folder (sequences.jsonl) or JSON config")
    ap.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"], help="query set")
    ap.add_argument("--out", help="candidates file (.csv or .csv.gz); needed by the score stage")
    ap.add_argument("--stage", default="all", choices=["all", "run", "score"])
    ap.add_argument("--cache", help="cache directory (default: $OVCD_CACHE/<dataset>/<method>)")
    ap.add_argument("--cache-vocab", help="vocabulary file of the caches (default: <cache>/vocab.json)")
    ap.add_argument("--rank", type=int, default=0, help="run stage: this shard of the locations")
    ap.add_argument("--world", type=int, default=1, help="run stage: number of shards")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cache_dir = a.cache or CACHE_ROOT / a.dataset / a.method
    locs, queries = load_archive(a.archive), load_queries(a.dataset)
    if a.stage in ("all", "run"):
        V = cache_vocabulary(cache_dir, build_vocabulary(queries))
        todo = shard(locs, a.rank, a.world, cache_dir)
        if todo:
            run_sam3(todo, V, cache_dir, a.device) if a.method == "sam3" else \
                run_clip_segmenter(a.method, todo, V, cache_dir, a.device)
    if a.stage in ("all", "score"):
        if not a.out:
            ap.error("--out is needed to score")
        score(locs, queries, cache_dir, a.out, a.cache_vocab)


if __name__ == "__main__":
    main()
