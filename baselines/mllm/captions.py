"""MLLM captions, text retrieval (Table 2): Qwen3-VL 8B captions every ordered image pair; GeoRSCLIP retrieves them.

1. Captions. Qwen3-VL-8B-Instruct sees the two images of a pair, the earlier first, and `prompts.CAPTION_PROMPT`, and
   samples five change captions (temperature 0.7, top-p 1.0, top-k 50, repetition penalty 1.05, at most 128 tokens).
2. Text retrieval. GeoRSCLIP ViT-L/14 embeds every caption; a pair is the normalized mean of the unit vectors of its
   captions. A query is the mean of the unit vectors of its five wordings (text and four paraphrases), not
   renormalized; the score of a pair is the dot product. Every pair is a candidate; `changescan evaluate --steps` keeps
   the steps of additions and reductions.

  python -m baselines.mllm.captions --archive data/fcearth --dataset fcearth \
      --cache cache/fcearth/captions --out runs/fcearth/captions.csv.gz

The captions are cached in `<cache>/captions.jsonl` (resumable) and the caption features of the pairs in
`<cache>/caption_features.pt`; `--score-only` skips captioning (GeoRSCLIP still runs, a CPU is enough).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from changescan.data import load_archive
from changescan.queries import load_queries

from .common import append_jsonl, pair_key, pairs, read_jsonl, write_scores
from .prompts import CAPTION_PROMPT

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
TEXT_MODEL = "georsclip_l14"           # changescan.encoders: open_clip ViT-L-14 with the GeoRSCLIP (RS5M) weights
SAMPLING = dict(num_return_sequences=5, do_sample=True, temperature=0.7, top_p=1.0, top_k=50,
                repetition_penalty=1.05, max_new_tokens=128)


# ---------------------------------------------------------------------------- 1. captions
def load_captioner(device: str = "cuda"):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").eval().to(device)
    return model, AutoProcessor.from_pretrained(MODEL_ID)


@torch.inference_mode()
def caption(model, processor, before, after) -> list[str]:
    """Five sampled change captions of an (earlier, later) pair of PIL images."""
    messages = [{"role": "user", "content": [{"type": "image", "image": before}, {"type": "image", "image": after},
                                             {"type": "text", "text": CAPTION_PROMPT}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to(model.device, torch.bfloat16)
    out = model.generate(**inputs, **SAMPLING)
    return processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)


def run_captioning(args, locs) -> None:
    from PIL import Image
    path = Path(args.cache) / "captions.jsonl"
    done = {(r["source"], r["location"], r["t_b"], r["t_a"]) for r in read_jsonl(path)}
    model = None
    for l, i, j in pairs(locs):
        loc = locs[l]
        if pair_key(loc, i, j) in done:
            continue
        if model is None:
            if args.seed is not None:
                torch.manual_seed(args.seed)
            model, processor = load_captioner(args.device)
        with Image.open(loc.images[i]) as a, Image.open(loc.images[j]) as b:
            caps = caption(model, processor, a.convert("RGB"), b.convert("RGB"))
        append_jsonl(path, [{"source": loc.source, "location": loc.location, "t_b": i, "t_a": j, "captions": caps}])


# ---------------------------------------------------------------------------- 2. text retrieval
@torch.no_grad()
def encode_texts(enc, texts, batch_size: int = 128) -> torch.Tensor:
    """Unit GeoRSCLIP text vectors (float32, CPU), in batches of 128 as in our runs."""
    out = []
    for s in range(0, len(texts), batch_size):
        f = enc.model.encode_text(enc.tokenizer(list(texts[s:s + batch_size])).to(enc.device)).float()
        out.append((f / (f.norm(dim=-1, keepdim=True) + 1e-12)).cpu())
    return torch.cat(out)


def caption_features(enc, cache, locs) -> tuple[list, torch.Tensor]:
    """(pair keys, (N, D) features): per pair, the normalized mean of its captions' unit vectors (cached)."""
    cache, todo = Path(cache), pairs(locs)
    want = [list(pair_key(locs[l], i, j)) for l, i, j in todo]
    fpath = cache / "caption_features.pt"
    if fpath.exists():
        d = torch.load(fpath)
        if d["pairs"] == want:
            return want, d["features"]
    caps = {(r["source"], r["location"], r["t_b"], r["t_a"]): r["captions"] for r in read_jsonl(cache / "captions.jsonl")}
    missing = [k for k in want if tuple(k) not in caps]
    if missing:
        raise SystemExit(f"{cache}: no captions for {len(missing)} pairs, e.g. {missing[0]}")
    feats = []
    for k in want:
        texts = [c for c in caps[tuple(k)] if isinstance(c, str) and c.strip()] or [""]
        f = encode_texts(enc, texts).mean(dim=0)
        feats.append(f / (f.norm(dim=-1) + 1e-12))
    feats = torch.stack(feats).float()
    torch.save({"pairs": want, "features": feats}, fpath)
    return want, feats


def query_vectors(enc, queries) -> torch.Tensor:
    """(Q, D): the mean of the unit vectors of the five wordings of each query (not renormalized)."""
    texts = [q.wordings[v] for v in range(5) for q in queries]
    return encode_texts(enc, texts).reshape(5, len(queries), -1).mean(dim=0)


def score(enc, cache, locs, queries) -> dict:
    """{query key: {(location index, t_b, t_a): <pair caption feature, query vector>}}."""
    todo = pairs(locs)
    _, P = caption_features(enc, cache, locs)
    S = (P @ query_vectors(enc, queries).T).numpy()
    return {q.key: {p: float(S[n, m]) for n, p in enumerate(todo)} for m, q in enumerate(queries)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    ap.add_argument("--cache", required=True, help="folder of captions.jsonl and caption_features.pt")
    ap.add_argument("--out", required=True, help="candidate file (.csv or .csv.gz)")
    ap.add_argument("--seed", type=int, default=0, help="torch seed of the caption sampling")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score-only", action="store_true", help="no captioning: text retrieval on the cached captions")
    a = ap.parse_args(argv)
    locs = [loc for loc in load_archive(a.archive) if loc.T >= 2]
    queries = load_queries(a.dataset)
    if not a.score_only:
        run_captioning(a, locs)
    from changescan.encoders import build_encoder
    enc = build_encoder(TEXT_MODEL, device=a.device)
    write_scores(a.out, locs, score(enc, a.cache, locs, queries))
    print(f"{len(queries)} queries -> {a.out}")


if __name__ == "__main__":
    main()
