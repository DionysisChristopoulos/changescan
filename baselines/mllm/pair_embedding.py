"""MLLM pair embedding (Table 2): WeMM-Embedding 9B embeds every ordered image pair jointly and every query wording.

A pair (t_b < t_a) of a location is one input: both images, the earlier first, with an instruction that asks for the
change between them (`prompts.PAIR_INSTRUCTION`). A query is embedded from its five wordings (its text and four
paraphrases) with `prompts.QUERY_INSTRUCTION`. Embeddings come from WeMM's own `embedding` method and are L2-normalized;
the score of a pair is the mean of its five cosines, i.e. the pair against the mean of the five unit wording vectors
(not renormalized). Every pair is a candidate; `changescan evaluate --steps` keeps the steps of additions and
reductions.

  python -m baselines.mllm.pair_embedding --archive data/fcearth --dataset fcearth \
      --cache cache/fcearth/pair_embedding --out runs/fcearth/pair_embedding.csv.gz

The model pass is cached in shards of pairs (resumable); `--score-only` rescores a complete cache without the model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from changescan.data import load_archive
from changescan.queries import load_queries

from .common import pair_key, pairs, write_scores
from .prompts import PAIR_INSTRUCTION, QUERY_INSTRUCTION

MODEL = "wemm_embedding_9b"            # changescan.encoders: tencent/WeMM-Embedding-9B at the revision we used
MIN_PIXELS, MAX_PIXELS = 4 * 28 * 28, 1800 * 28 * 28


def _inputs(enc, instruction, text=None, images=None):
    from qwen_vl_utils import process_vision_info
    content = [{"type": "image", "image": str(p), "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}
               for p in images or []]
    if text is not None:
        content.append({"type": "text", "text": text})
    messages = [{"role": "system", "content": [{"type": "text", "text": instruction}]},
                {"role": "user", "content": content}]
    rendered = enc.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    pixels, _, kwargs = process_vision_info(messages, image_patch_size=16, return_video_kwargs=True,
                                            return_video_metadata=True)
    if images and (pixels is None or len(pixels) != len(images)):
        raise ValueError("WeMM preprocessing dropped an image")
    return enc.processor(text=rendered, images=pixels, videos=None, video_metadata=None, return_tensors="pt",
                         **kwargs).to(enc.model.device)


@torch.inference_mode()
def embed(enc, instruction, text=None, images=None) -> torch.Tensor:
    """(1, D) unit vector: WeMM's `embedding` (it normalizes in bfloat16), then float32 and normalized again."""
    v = enc.model.embedding(**_inputs(enc, instruction, text, images))
    if v.ndim == 1:
        v = v.unsqueeze(0)
    return F.normalize(v.float(), p=2, dim=-1).cpu()


def run_model(args, locs, queries) -> None:
    """Embed the five wordings of every query and every pair (in shards of --shard-size pairs) into --cache."""
    cache, enc = Path(args.cache), None
    cache.mkdir(parents=True, exist_ok=True)

    def encoder():
        nonlocal enc
        if enc is None:
            from changescan.encoders import build_encoder
            enc = build_encoder(MODEL, device=args.device)
        return enc

    keys, wordings = [q.key for q in queries], [list(q.wordings) for q in queries]
    qpath = cache / "queries.pt"
    old = torch.load(qpath) if qpath.exists() else None
    if old is None or old["keys"] != keys or old["wordings"] != wordings:
        e = torch.cat([embed(encoder(), QUERY_INSTRUCTION, text=w[v]) for v in range(5) for w in wordings])
        torch.save({"keys": keys, "wordings": wordings, "embeddings": e.reshape(5, len(keys), -1)}, qpath)
    todo = pairs(locs)
    for start in range(0, len(todo), args.shard_size):
        chunk = todo[start:start + args.shard_size]
        path, ks = cache / f"pairs_{start:06d}.pt", [list(pair_key(locs[l], i, j)) for l, i, j in chunk]
        if path.exists() and torch.load(path)["pairs"] == ks:
            continue
        e = torch.cat([embed(encoder(), PAIR_INSTRUCTION, images=[locs[l].images[i], locs[l].images[j]])
                       for l, i, j in chunk])
        torch.save({"pairs": ks, "embeddings": e}, path)
        print(f"{start + len(chunk)}/{len(todo)} pairs", flush=True)


def score(cache, locs, queries) -> dict:
    """{query key: {(location index, t_b, t_a): mean cosine with the five wordings}} from a complete cache."""
    cache, todo = Path(cache), pairs(locs)
    q = torch.load(cache / "queries.pt")
    col = {k: n for n, k in enumerate(q["keys"])}
    Q = q["embeddings"].float().mean(dim=0)                                    # (Q, D), mean of 5 unit vectors
    ks, P = [], []
    for path in sorted(cache.glob("pairs_*.pt")):
        d = torch.load(path)
        ks += [tuple(k) for k in d["pairs"]]
        P.append(d["embeddings"].float())
    want = [pair_key(locs[l], i, j) for l, i, j in todo]
    if ks != want:
        raise SystemExit(f"{cache}: the pair cache does not cover the archive ({len(ks)} of {len(want)} pairs)")
    S = (torch.cat(P) @ Q[[col[x.key] for x in queries]].T).numpy()
    return {x.key: {p: float(S[n, m]) for n, p in enumerate(todo)} for m, x in enumerate(queries)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    ap.add_argument("--cache", required=True, help="folder of the cached embeddings")
    ap.add_argument("--out", required=True, help="candidate file (.csv or .csv.gz)")
    ap.add_argument("--shard-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score-only", action="store_true", help="score a complete cache, no model")
    a = ap.parse_args(argv)
    locs = [loc for loc in load_archive(a.archive) if loc.T >= 2]
    queries = load_queries(a.dataset)
    if not a.score_only:
        run_model(a, locs, queries)
    write_scores(a.out, locs, score(a.cache, locs, queries))
    print(f"{len(queries)} queries -> {a.out}")


if __name__ == "__main__":
    main()
