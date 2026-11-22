"""MLLM pair reranker (Table 2): Qwen3-VL-Reranker 8B scores every (query, ordered image pair).

The query is the query text (one wording); the document is the two images, the earlier first, followed by a sentence
on their chronology (`prompts.RERANK_CHRONOLOGY`), under an instruction that asks whether the queried change occurs from
the first image to the second (`prompts.RERANK_INSTRUCTION`). The official yes/no head gives the margin
logit(yes) - logit(no), which is the score (its sigmoid saturates and ties). Every pair is a candidate;
`changescan evaluate --steps` keeps the steps of additions and reductions. The margins are also the location scores of
the temporal-choice baseline.

  python -m baselines.mllm.reranker --archive data/fcearth --dataset fcearth \
      --cache cache/fcearth/reranker --out runs/fcearth/reranker.csv.gz

The margins are cached in `<cache>/margins.jsonl` (resumable, one row per query and pair); `--score-only` writes the
candidates from a complete cache without the model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from changescan.data import load_archive
from changescan.queries import load_queries

from .common import append_jsonl, pair_key, pairs, read_jsonl, write_scores
from .prompts import RERANK_CHRONOLOGY, RERANK_INSTRUCTION

MODEL_ID, REVISION = "Qwen/Qwen3-VL-Reranker-8B", "b212dc8c91a8164aef1ea2de9c1a867611e75c04"


def load_reranker(device: str = "cuda"):
    """The official Qwen3-VL-Reranker wrapper (bfloat16, SDPA), at the revision we used."""
    from huggingface_hub import snapshot_download
    from .third_party.qwen3_vl_reranker.qwen3_vl_reranker import Qwen3VLReranker
    model = Qwen3VLReranker(snapshot_download(MODEL_ID, revision=REVISION), torch_dtype=torch.bfloat16,
                            attn_implementation="sdpa")
    model.model.to(device)
    model.score_linear.to(device)
    model.device = torch.device(device)
    return model


@torch.inference_mode()
def margins(model, items) -> list[float]:
    """items: [(query text, earlier image path, later image path)] -> logit(yes) - logit(no) of each."""
    conv = [model.format_mm_instruction(query_text=text, doc_text=RERANK_CHRONOLOGY, doc_image=[before, after],
                                        instruction=RERANK_INSTRUCTION) for text, before, after in items]
    inputs = model.tokenize(conv)
    grid, pixels = inputs.get("image_grid_thw"), inputs.get("pixel_values")
    if grid is None or grid.shape[0] != 2 * len(items) or pixels is None or pixels.numel() == 0:
        raise ValueError("reranker preprocessing must keep both images")
    hidden = model.model(**inputs.to(model.model.device)).last_hidden_state[:, -1]
    out = model.score_linear(hidden).float().reshape(-1)
    if out.numel() != len(items) or not torch.isfinite(out).all():
        raise ValueError("reranker returned invalid margins")
    return out.tolist()


def run_model(args, locs, queries) -> None:
    """Score every (pair, query) not yet in <cache>/margins.jsonl, --batch-size combinations per forward pass."""
    path = Path(args.cache) / "margins.jsonl"
    done = {(r["query"], r["source"], r["location"], r["t_b"], r["t_a"]) for r in read_jsonl(path)}
    model = None
    for l, i, j in pairs(locs):
        loc = locs[l]
        todo = [q for q in queries if (q.key, *pair_key(loc, i, j)) not in done]
        if not todo:
            continue
        model = model or load_reranker(args.device)
        items = [(q.text, loc.images[i], loc.images[j]) for q in todo]
        m = [x for s in range(0, len(items), args.batch_size) for x in margins(model, items[s:s + args.batch_size])]
        append_jsonl(path, [{"query": q.key, "source": loc.source, "location": loc.location, "t_b": i, "t_a": j,
                             "margin": v} for q, v in zip(todo, m)])


def load_margins(cache) -> dict:
    """{(query key, source, location, t_b, t_a): margin} from <cache>/margins.jsonl."""
    return {(r["query"], r["source"], r["location"], r["t_b"], r["t_a"]): float(r["margin"])
            for r in read_jsonl(Path(cache) / "margins.jsonl")}


def score(cache, locs, queries) -> dict:
    """{query key: {(location index, t_b, t_a): margin}} from a complete cache."""
    m = load_margins(cache)
    out = {}
    for q in queries:
        try:
            out[q.key] = {(l, i, j): m[(q.key, *pair_key(locs[l], i, j))] for l, i, j in pairs(locs)}
        except KeyError as e:
            raise SystemExit(f"{cache}: no margin for {e.args[0]}") from None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    ap.add_argument("--cache", required=True, help="folder of margins.jsonl")
    ap.add_argument("--out", required=True, help="candidate file (.csv or .csv.gz)")
    ap.add_argument("--batch-size", type=int, default=1, help="(query, pair) combinations per forward pass")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score-only", action="store_true", help="write the candidates of a complete cache, no model")
    a = ap.parse_args(argv)
    locs = [loc for loc in load_archive(a.archive) if loc.T >= 2]
    queries = load_queries(a.dataset)
    if not a.score_only:
        run_model(a, locs, queries)
    write_scores(a.out, locs, score(a.cache, locs, queries))
    print(f"{len(queries)} queries -> {a.out}")


if __name__ == "__main__":
    main()
