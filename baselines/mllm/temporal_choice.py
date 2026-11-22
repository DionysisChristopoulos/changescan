"""MLLM temporal choice, pair reranker (Table 2): Qwen3-VL 8B chooses the interval among listed options.

Qwen3-VL-8B-Instruct sees every image of a location in order (each resized to at most 512 px a side and preceded by
its frame number and date), the query text, a task, and a list of options "<label>: Frame b before Frame a" in a fixed
pseudo-random order (seeded by location, query and variant). Decoding is greedy and restricted to the option labels;
the log-softmax of the first decoding step over the labels gives a probability for every option. Two variants:

* representative_pair (where): the options are all pairs; "which pair gives the clearest before-versus-after evidence".
* boundary (when): the options are the steps (t, t+1) of additions and reductions and all pairs of transitions; "which
  adjacent pair best marks the first appearance or reduction" / "the latest source state before the first target".

Candidates: every option, scored by its probability. Location score: the margin of the pair reranker
(`baselines.mllm.reranker`, Qwen3-VL-Reranker 8B) on the pair the model chose, so locations are ranked by the reranker
on that pair. Where uses the representative-pair files, when and where-and-when the boundary files.

  python -m baselines.mllm.temporal_choice --archive data/fcearth --dataset fcearth \
      --cache cache/fcearth/temporal_choice --reranker-cache cache/fcearth/reranker --out runs/fcearth/temporal_choice

writes <out>/<variant>/candidates.csv.gz and <out>/<variant>/location_scores.csv.gz for both variants. The choices are
cached in `<cache>/<variant>.jsonl` (resumable); `--score-only` writes the files from a complete cache without the model.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
from pathlib import Path

import torch

from changescan.data import load_archive
from changescan.queries import load_queries

from .common import append_jsonl, read_jsonl, write_location_scores, write_scores
from .prompts import CHOICE_FRAME, CHOICE_TASKS, choice_prompt
from .reranker import load_margins

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
VARIANTS = ("representative_pair", "boundary")
MAX_SIDE = 512


def labels(n: int) -> list[str]:
    """Spreadsheet-style option labels A, ..., Z, AA, AB, ..."""
    out = []
    for k in range(1, n + 1):
        s = ""
        while k:
            k, r = divmod(k - 1, 26)
            s = chr(ord("A") + r) + s
        out.append(s)
    return out


def options(loc, q, variant: str) -> list[tuple[str, int, int]]:
    """The listed options (label, t_b, t_a), shuffled with a seed from location, query and variant."""
    T = loc.T
    if variant == "boundary" and q.kind != "transition":
        cand = [(i, i + 1) for i in range(T - 1)]
    else:
        cand = [(i, j) for i in range(T) for j in range(i + 1, T)]
    key = f"choice_v1|{loc.source}|{loc.location}|{q.key}|{variant}"
    random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")).shuffle(cand)
    return [(lab, b, a) for lab, (b, a) in zip(labels(len(cand)), cand)]


def prompt(loc, q, variant: str, opts) -> str:
    task = CHOICE_TASKS["representative_pair" if variant == "representative_pair" else
                        "transition" if q.kind == "transition" else "adjacent"]
    return choice_prompt([Path(p).stem for p in loc.images], q.text, task, opts)


class Chooser:
    """Qwen3-VL-8B-Instruct with decoding restricted to the option labels (each one token of its vocabulary)."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                                                     attn_implementation="sdpa").eval().to(device)
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.tok = self.processor.tokenizer

    def token_ids(self, labs) -> list[int]:
        ids = [self.tok.encode(s, add_special_tokens=False) for s in labs]
        if any(len(t) != 1 or self.tok.decode(t) != s for s, t in zip(labs, ids)) or len({t[0] for t in ids}) != len(ids):
            raise ValueError("every option label must be one distinct token")
        return [t[0] for t in ids]

    @torch.inference_mode()
    def __call__(self, loc, text: str, labs: list[str]) -> tuple[str, dict]:
        """-> (chosen label, {label: log-probability}) for one prompt."""
        from PIL import Image
        from transformers import LogitsProcessor, LogitsProcessorList
        ids = self.token_ids(labs)

        class Mask(LogitsProcessor):
            def __call__(self, input_ids, scores):
                out = scores.new_full(scores.shape, float("-inf"))
                out[:, ids] = scores[:, ids]
                return out

        class Capture(LogitsProcessor):
            first = None

            def __call__(self, input_ids, scores):
                if self.first is None:
                    self.first = scores.detach().float().cpu()
                return scores

        content = []
        for t, path in enumerate(loc.images):
            with Image.open(path) as src:
                img = src.convert("RGB")
                img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            content += [{"type": "text", "text": CHOICE_FRAME.format(i=t, date=Path(path).stem)},
                        {"type": "image", "image": img.copy()}]
        content.append({"type": "text", "text": text})
        inputs = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                                    add_generation_prompt=True, return_dict=True,
                                                    return_tensors="pt").to(self.model.device, torch.bfloat16)
        if inputs.get("image_grid_thw") is None or len(inputs["image_grid_thw"]) != loc.T:
            raise ValueError("Qwen preprocessing dropped a frame")
        cap = Capture()
        out = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=1,
                                  logits_processor=LogitsProcessorList([Mask(), cap]))
        raw = self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0].strip()
        if raw not in labs:
            raise ValueError(f"constrained decoding returned {raw!r}")
        lp = torch.log_softmax(cap.first[0, ids], dim=0)
        return raw, {s: float(v) for s, v in zip(labs, lp)}


def run_model(args, locs, queries) -> None:
    chooser = None
    for variant in args.variants:
        path = Path(args.cache) / f"{variant}.jsonl"
        done = {(r["query"], r["source"], r["location"]) for r in read_jsonl(path)}
        for loc in locs:
            todo = [q for q in queries if (q.key, loc.source, loc.location) not in done]
            if todo and chooser is None:
                chooser = Chooser(args.device)
            for q in todo:
                opts = options(loc, q, variant)
                label, lp = chooser(loc, prompt(loc, q, variant, opts), [o[0] for o in opts])
                append_jsonl(path, [{"query": q.key, "source": loc.source, "location": loc.location,
                                     "options": opts, "choice": label, "logprobs": lp}])


def score(cache, variant: str, locs, queries, margins: dict) -> tuple[dict, dict]:
    """-> (candidates {query: {(location index, t_b, t_a): probability}},
           location scores {query: {(source, location): reranker margin of the chosen pair}})."""
    rows = {(r["query"], r["source"], r["location"]): r for r in read_jsonl(Path(cache) / f"{variant}.jsonl")}
    cands, locscore = {}, {}
    for q in queries:
        cq, lq = cands.setdefault(q.key, {}), locscore.setdefault(q.key, {})
        for l, loc in enumerate(locs):
            r = rows.get((q.key, loc.source, loc.location))
            if r is None:
                raise SystemExit(f"{cache}: no {variant} choice for {q.key} at {loc.key}")
            for lab, b, a in r["options"]:
                cq[(l, b, a)] = math.exp(r["logprobs"][lab])
            _, b, a = next(o for o in r["options"] if o[0] == r["choice"])
            lq[loc.key] = margins[(q.key, loc.source, loc.location, b, a)]
    return cands, locscore


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    ap.add_argument("--cache", required=True, help="folder of <variant>.jsonl")
    ap.add_argument("--reranker-cache", required=True, help="the --cache of baselines.mllm.reranker (its margins)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score-only", action="store_true", help="write the files of a complete cache, no model")
    a = ap.parse_args(argv)
    locs = [loc for loc in load_archive(a.archive) if loc.T >= 2]
    queries = load_queries(a.dataset)
    if not a.score_only:
        run_model(a, locs, queries)
    margins = load_margins(a.reranker_cache)
    for variant in a.variants:
        cands, locscore = score(a.cache, variant, locs, queries, margins)
        out = Path(a.out) / variant
        write_scores(out / "candidates.csv.gz", locs, cands)
        write_location_scores(out / "location_scores.csv.gz", locscore)
        print(f"{variant}: {len(queries)} queries -> {out}")


if __name__ == "__main__":
    main()
