# MLLM baselines (Table 2)

Four baselines that use multimodal LLMs on image pairs or whole sequences. Each is one command that runs the model
once per archive (cached, resumable) and writes candidate files for `changescan evaluate`. Re-scoring a complete cache
needs no MLLM (`--score-only`).

| Row of Table 2 | Module | Models (Hugging Face) |
|:--|:--|:--|
| *MLLM:* pair embedding | `pair_embedding.py` | `tencent/WeMM-Embedding-9B` |
| *MLLM:* pair reranker | `reranker.py` | `Qwen/Qwen3-VL-Reranker-8B` |
| *MLLM:* captions, text retrieval | `captions.py` | `Qwen/Qwen3-VL-8B-Instruct`, GeoRSCLIP ViT-L/14 (`Zilun/GeoRSCLIP`) |
| *MLLM:* temporal choice, pair reranker | `temporal_choice.py` | `Qwen/Qwen3-VL-8B-Instruct` + the reranker's scores |

All prompts and instructions are in [`prompts.py`](prompts.py).

## Methods

- **Pair embedding.** Every ordered pair (t<sub>b</sub> < t<sub>a</sub>) is embedded jointly (both images, earlier
  first, with a change instruction), and every query from its five wordings (text and four paraphrases); a pair scores
  the mean of its cosines with the five wordings.
- **Pair reranker.** The reranker reads the query text and a pair (with its chronology) and answers yes or no; the
  score is the margin logit(yes) − logit(no).
- **Captions, text retrieval.** Qwen3-VL samples five change captions per pair; GeoRSCLIP embeds them (mean of unit
  vectors per pair) and the five query wordings (mean of unit vectors), and scores pairs by the dot product.
- **Temporal choice, pair reranker.** Qwen3-VL sees all images of a location and picks one option among listed
  intervals: all pairs for where (*representative pair*); the steps of additions and reductions and all pairs of
  transitions for when (*boundary*). Every option is a candidate scored by its probability (log-softmax over the option
  labels); a location is ranked by the reranker's margin on the interval the model chose.

For the first three rows every pair is a candidate, and `--steps` restricts when and where-and-when to the steps of
additions and reductions, as for every baseline of Table 2.

## Installation

From the repository root, on top of `pip install -e ".[mllm]"`:

```bash
pip install scipy            # imported by the vendored Qwen3-VL-Reranker code
```

We ran the Qwen3-VL models (reranker, captions, temporal choice) with `transformers==4.57.6` and WeMM-Embedding with
`transformers==5.2.0` (two environments), both with `qwen-vl-utils==0.0.14` and PyTorch 2.7.0. Every model needs one
GPU with enough memory for an 8B/9B model in bfloat16. Model weights are fetched from Hugging Face; WeMM-Embedding 9B and
Qwen3-VL-Reranker 8B at the revisions we used.

## Commands

Run from the repository root (`ds` is `fcearth` or `fcprague`, the archive folder as downloaded in the main README).

```bash
ds=fcearth

# Pair embedding (WeMM-Embedding 9B, five wordings)
python -m baselines.mllm.pair_embedding --archive data/$ds --dataset $ds \
    --cache cache/$ds/pair_embedding --out runs/$ds/pair_embedding.csv.gz
changescan evaluate --archive data/$ds --dataset $ds --where runs/$ds/pair_embedding.csv.gz --steps

# Pair reranker (Qwen3-VL-Reranker 8B)
python -m baselines.mllm.reranker --archive data/$ds --dataset $ds \
    --cache cache/$ds/reranker --out runs/$ds/reranker.csv.gz
changescan evaluate --archive data/$ds --dataset $ds --where runs/$ds/reranker.csv.gz --steps

# Captions, text retrieval (Qwen3-VL 8B, GeoRSCLIP L/14)
python -m baselines.mllm.captions --archive data/$ds --dataset $ds \
    --cache cache/$ds/captions --out runs/$ds/captions.csv.gz
changescan evaluate --archive data/$ds --dataset $ds --where runs/$ds/captions.csv.gz --steps

# Temporal choice, pair reranker (Qwen3-VL 8B; needs the reranker cache above)
python -m baselines.mllm.temporal_choice --archive data/$ds --dataset $ds \
    --cache cache/$ds/temporal_choice --reranker-cache cache/$ds/reranker --out runs/$ds/temporal_choice
t=runs/$ds/temporal_choice
changescan evaluate --archive data/$ds --dataset $ds \
    --where $t/representative_pair/candidates.csv.gz --where-locations $t/representative_pair/location_scores.csv.gz \
    --when  $t/boundary/candidates.csv.gz            --when-locations  $t/boundary/location_scores.csv.gz --steps
```

Add `--score-only` to re-score a complete cache (no MLLM; the captions row still runs GeoRSCLIP, a CPU is enough).

## Expected numbers (Table 2)

mAP (%) of where (S), when (T), and where and when (ST).

| Method | Model | FCEarth S | T | ST | FCPrague S | T | ST |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Pair embedding | WeMM-Embedding 9B | 47.5 | 76.9 | 25.5 | 39.7 | 53.7 | 11.6 |
| Pair reranker | Qwen3-VL-Reranker 8B | 36.1 | 73.1 | 18.0 | 37.1 | 55.5 | 12.6 |
| Captions, text retrieval | Qwen3-VL 8B, GeoRSCLIP L/14 | 29.8 | 66.9 | 10.7 | 31.1 | 47.8 | 8.4 |
| Temporal choice, pair reranker | Qwen3-VL 8B | 31.5 | 78.0 | 10.0 | 33.4 | 54.3 | 8.2 |

The captions are sampled, so a new captioning run gives slightly different numbers for that row. The released candidate
files of every row ([`candidates.tar.gz`](https://vrg.fel.cvut.cz/changescan/candidates.tar.gz), see the main
README) reproduce the table exactly with `changescan evaluate`.

## Cost

One forward pass per pair (pair embedding, captions: five sampled captions), per pair and query (reranker), or per
location, query and variant (temporal choice). FCEarth has 21,033 pairs and FCPrague 42,408.
