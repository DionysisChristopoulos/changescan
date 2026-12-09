<div align="center">
<h1>Finding Changes on Earth: Open-Vocabulary Change Localization in Earth Observation</h1>

[Dionysis Christopoulos](https://dionysischristopoulos.github.io/)<sup>1</sup>, [Bill Psomas](https://billpsomas.github.io/)<sup>2</sup>, [Sotirios Spanos](https://openreview.net/profile?id=~Sotirios_Spanos2)<sup>1</sup>, [Valerio Marsocci](https://sites.google.com/uniroma1.it/valeriomarsocci)<sup>3</sup>, [Valsamis Ntouskos](https://openreview.net/profile?id=~Valsamis_Ntouskos1)<sup>4</sup>, [Giorgos Tolias](https://cmp.felk.cvut.cz/~toliageo/)<sup>2</sup>, [Konstantinos Karantzalos](https://users.ntua.gr/karank/)<sup>1</sup>

<sup>1</sup>National Technical University of Athens &nbsp; <sup>2</sup>VRG, FEE, Czech Technical University in Prague &nbsp; <sup>3</sup>European Space Agency &nbsp; <sup>4</sup>Mercatorum University

[![arXiv](https://img.shields.io/badge/arXiv-2612.13564-b31b1b.svg)](https://arxiv.org/abs/2612.13564)
[![Project Page](https://img.shields.io/badge/-Project_Page-green.svg?colorA=333&logo=html5)](https://vrg.fel.cvut.cz/changescan/)
[![Live Demo](https://img.shields.io/badge/-Live_Demo-orange.svg?colorA=333&logo=googleearth&logoColor=white)](https://vrg.fel.cvut.cz/changescan/demo/)
[![FCEarth](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FCEarth-blue)](https://huggingface.co/datasets/billpsomas/FCEarth)
[![FCPrague](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FCPrague-blue)](https://huggingface.co/datasets/billpsomas/FCPrague)

[![Dataset License](https://img.shields.io/badge/Annotations-CC%20BY%204.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-lightgray.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-lightgray.svg)](#)

</div>

Official implementation of **ChangeScan**, a training-free method that finds *where* and *when* a change described in
words happened in an archive of satellite and aerial image sequences, and of the two benchmarks **FCEarth** and
**FCPrague**.

**TL;DR**: Ask *"where did vegetation turn into a solar farm, and when?"* ChangeScan answers with any frozen
vision-language model: it scans how much every image looks like each state of the query over time, scores every
candidate interval by the change and the presence of the states, and ranks locations and intervals in under a second.
No training and no change labels. It is the best method overall on FCEarth (1,529 locations worldwide) and on
FCPrague (1,178 tiles of Prague over nine flights from 2004 to 2023, annotated by us).

<p align="center">
<img width="90%" alt="ChangeScan teaser" src=".github/teaser.png">
</p>

# Contents
1. [News](#news)
2. [Overview](#overview)
3. [Datasets](#datasets)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Reproducing the Paper](#reproducing-the-paper)
7. [Evaluation Protocol](#evaluation-protocol)
8. [Using Your Own Archive](#using-your-own-archive)
9. [Key Parameters](#key-parameters)
10. [Project Structure](#project-structure)
11. [Citation](#citation)
12. [License](#license)
13. [Acknowledgments](#acknowledgments)
14. [Contact](#contact)

# News
- **December 2026**: Paper on [arXiv](https://arxiv.org/abs/2612.13564).
- **December 2026**: Code, FCEarth and FCPrague released.

# Overview

## The task

A change query names a state before and a state after: an **addition** (∅ → *solar farm*), a **reduction**
(*forest* → ∅), or a **transition** (*vegetation* → *construction site*). Given an archive of locations, each a short
sequence of images of the same place, the query asks three questions:

| Task | Question | Ranked items | Metric |
|:--|:--|:--|:--|
| Where | Which locations show the change? | locations | mAP<sub>S</sub> |
| When | Between which two images did it happen? | intervals of a positive location | mAP<sub>T</sub> |
| Where and when | Which interval of which location? | all intervals of all locations | mAP<sub>ST</sub> |

## ChangeScan

<p align="center">
<img width="85%" alt="ChangeScan" src=".github/method.png">
</p>

ChangeScan works in six steps. The figure follows *vegetation → building* on a tile of FCPrague, whose ground-truth
interval is (2015, 2019), with a construction site in 2017.

1. **Curves.** A frozen VLM embeds every image and both states of the query. The cosine with each state embedding,
   centered with the mean of a 1,000-term corpus, gives one curve per state (Eq. 2).
2. **Change.** A candidate interval is a pair of images. Its change: how much the old state falls and the new one
   rises (Eq. 3).
3. **Presence.** How clearly the old state shows before and the new one after (Eq. 4).
4. **Scoring.** A weighted geometric mean of change and presence, a logical AND: a candidate scores high only if the
   scene changes and ends in the queried state (Eq. 5).
5. **Spans for where, steps for when.** A location is scored by its best span, of all pairs of images; many spans show
   a change, so one noisy image rarely hides it. For when, each step between consecutive images is scored as a fall
   and as a rise, on weighted means of a few images around it (Eq. 6); a transition pairs a fall with the same or a
   later rise.
6. **Grid.** A change may fill only part of the image. Every candidate is also scored on each cell of a 3×3 grid, and
   the best cell votes with the full image: the final score averages their standardized scores (Eq. 7).

The Index (image and cell embeddings) is computed once; a query embeds only the text of its two states and is a few
matrix products: 0.01 s with GeoRSCLIP and 0.2 s with WeMM-Embedding 9B on FCPrague, on one GPU.

# Datasets

<p align="center">
<img width="85%" alt="FCEarth and FCPrague" src=".github/datasets.png">
</p>

| | FCEarth | FCPrague |
|:--|:--|:--|
| Locations | 1,529 | 1,178 tiles of 256 m × 256 m |
| Images per location | 3 to 8 | 9 (2004, 2007, ..., 2023) |
| Imagery | satellite, several sensors and resolutions | aerial orthophotos, 50 cm, 512 × 512 px |
| Sources | DynamicEarthNet; fMoW and QFabric (via TEOChatlas) | ČÚZK archival orthophotos |
| Queries | 32 | 42 (25 shared with FCEarth) |
| Locations with a change | 766 (50%) | 1,036 (88%) |
| Intervals | 4,768 | 16,142 |
| Ground truth | tracks: one region per change with a label in every image | tracks with a box and a label in every image |

## Download

Both datasets are on Hugging Face, with images and annotations: [FCEarth](https://huggingface.co/datasets/billpsomas/FCEarth)
and [FCPrague](https://huggingface.co/datasets/billpsomas/FCPrague).

```bash
# FCPrague: images and annotations
hf download billpsomas/FCPrague --repo-type dataset --local-dir data/fcprague
# FCEarth: images and annotations
hf download billpsomas/FCEarth --repo-type dataset --local-dir data/fcearth
```

Each dataset folder holds `sequences.jsonl` (one location per line, see [Using Your Own Archive](#using-your-own-archive))
and `images/`.

> **Image credit.** FCPrague images: *Archival Orthophoto of the Czech Republic, 2004–2023 © ČÚZK*. ČÚZK permits
> publishing and redistributing excerpts of its archival orthophotos provided that the source and the year of each
> image are credited, e.g. "Map base: Archival Orthophoto of the Czech Republic, 2023 © ČÚZK".

# Installation

```bash
git clone https://github.com/DionysisChristopoulos/changescan.git
cd changescan
python -m venv venv && source venv/bin/activate
pip install -e .            # ChangeScan with the CLIP-style VLMs
pip install -e ".[mllm]"    # + WeMM-Embedding and Qwen3-VL-Embedding
```

Requirements: Python 3.10+, PyTorch 2.1+, one GPU (a CPU works for the CLIP-style models, slowly).

# Quick Start

```bash
# 1. Index an archive once: every image and the 9 cells of its 3x3 grid (FCPrague, GeoRSCLIP: ~15 min on one GPU)
changescan index --archive data/fcprague --model georsclip_l14 --out indexes/fcprague_georsclip_l14.pt

# 2. Ask a question
changescan query --index indexes/fcprague_georsclip_l14.pt --model georsclip_l14 --before vegetation --after "construction site"

# 3. Run the 42 queries of the benchmark and evaluate
changescan run      --index indexes/fcprague_georsclip_l14.pt --dataset fcprague --out runs/fcprague_georsclip_l14
changescan evaluate --archive data/fcprague --dataset fcprague --run runs/fcprague_georsclip_l14
# mAP_S 40.6 mAP_T 60.3 mAP_ST 15.8
```

From Python:

```python
from changescan import ChangeScan, Index, Query

cs = ChangeScan(Index.load("indexes/fcprague_georsclip_l14.pt"))
res = cs.search(Query.from_states("vegetation", "construction site"))
res["where"][:5]           # [((source, location), score), ...]
res["when"][res["where"][0][0]]   # (t_b, t_a, score) of the best location
```

# Reproducing the Paper

## Headline numbers (Table 2)

| Dataset | VLM | mAP<sub>S</sub> | mAP<sub>T</sub> | mAP<sub>ST</sub> |
|:--|:--|--:|--:|--:|
| FCEarth | WeMM-Embedding 9B | 56.3 | 83.3 | 36.3 |
| FCEarth | GeoRSCLIP ViT-L/14 | 51.3 | 82.2 | 32.0 |
| FCPrague | WeMM-Embedding 9B | 40.4 | 60.3 | 15.9 |
| FCPrague | GeoRSCLIP ViT-L/14 | 40.6 | 60.3 | 15.8 |

```bash
for ds in fcearth fcprague; do for m in georsclip_l14 clip_b16 wemm_embedding_9b qwen3_vl_embedding_8b; do
  changescan index    --archive data/$ds --model $m --out indexes/${ds}_$m.pt
  changescan run      --index indexes/${ds}_$m.pt --dataset $ds --out runs/${ds}_$m
  changescan evaluate --archive data/$ds --dataset $ds --run runs/${ds}_$m
done; done
```

<details>
<summary><b>Full Table 2: ChangeScan and every baseline</b></summary>

mAP (%) of where (S), when (T), and where and when (ST). Methods are grouped by model, with ChangeScan last in each group.

| Method | Model | FCEarth S | T | ST | FCPrague S | T | ST |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Random | – | 8.3 | 61.1 | 2.8 | 19.8 | 41.9 | 4.7 |
| *Change points:* CUSUM | GeoRSCLIP L/14 | 35.0 | 58.7 | 8.9 | 28.7 | 41.4 | 5.3 |
| *Change points:* BOCPD | GeoRSCLIP L/14 | 5.0 | 64.1 | 1.3 | 16.4 | 40.5 | 3.3 |
| *Change points:* linear segmentation | GeoRSCLIP L/14 | 11.4 | 77.9 | 6.7 | 21.9 | 48.9 | 6.1 |
| *Classify, compare:* top-1 label, query states | GeoRSCLIP L/14 | 38.2 | 71.6 | 23.3 | 25.3 | 43.6 | 7.0 |
| *Classify, compare:* probabilities, query states | GeoRSCLIP L/14 | 46.7 | 79.4 | 27.9 | 32.2 | 48.6 | 7.9 |
| *Classify, compare:* probabilities, 1,000 corpus terms | GeoRSCLIP L/14 | 38.6 | 75.6 | 18.3 | 32.6 | 48.4 | 6.9 |
| *Trained:* Text-ITSR TFF | GeoRSCLIP L/14 | **52.0** | 79.3 | 31.8 | 34.3 | 52.2 | 11.7 |
| **ChangeScan** | GeoRSCLIP L/14 | 51.3 | **82.2** | **32.0** | **40.6** | **60.3** | **15.8** |
| *Segment, compare:* SegEarth-OV | CLIP B/16 | 30.7 | 74.0 | 15.5 | 29.7 | 52.5 | 8.5 |
| *Segment, compare:* ClearCLIP | CLIP B/16 | 17.4 | 73.5 | 8.2 | 26.3 | 49.1 | 6.8 |
| *Segment, compare:* SCLIP | CLIP B/16 | 22.6 | 72.8 | 12.4 | 23.3 | 47.1 | 5.7 |
| *Segment, compare:* SAM 3 | SAM 3 | 25.1 | 69.5 | 10.9 | 31.7 | 49.0 | 8.6 |
| *Detect changes:* AnyChange | SAM-H, CLIP B/16 | 32.5 | **77.8** | 16.6 | 32.6 | 55.2 | 10.4 |
| *Detect changes:* DynamicEarth M-C-I | SAM-H, DINOv2-B, CLIP B/16 | 31.6 | 77.2 | 16.2 | 35.0 | **56.5** | **12.0** |
| *Detect changes:* DynamicEarth I-M-C | GDINO-L, SAM 2.1-L, DINO-B | 12.3 | 65.8 | 4.6 | 25.4 | 47.4 | 7.1 |
| **ChangeScan** | CLIP B/16 | **35.9** | 77.2 | **17.9** | **35.3** | 54.4 | 11.4 |
| *MLLM:* pair embedding | WeMM-Emb. 9B | 47.5 | 76.9 | 25.5 | 39.7 | 53.7 | 11.6 |
| **ChangeScan** | WeMM-Emb. 9B | **56.3** | **83.3** | **36.3** | **40.4** | **60.3** | **15.9** |
| *MLLM:* pair reranker | Qwen3-VL-Reranker 8B | 36.1 | 73.1 | 18.0 | 37.1 | 55.5 | 12.6 |
| *MLLM:* captions, text retrieval | Qwen3-VL 8B | 29.8 | 66.9 | 10.7 | 31.1 | 47.8 | 8.4 |
| *MLLM:* temporal choice, pair reranker | Qwen3-VL 8B | 31.5 | 78.0 | 10.0 | 33.4 | 54.3 | 8.2 |
| **ChangeScan** | Qwen3-VL-Emb. 8B | **49.0** | **79.7** | **29.3** | **39.5** | **57.6** | **13.8** |

**Re-score any row without a GPU.** The candidate scores of every row are released in
[`candidates.tar.gz`](https://vrg.fel.cvut.cz/changescan/candidates.tar.gz) (411 MB), one folder per dataset, with
`rows.json` listing the files of each row and its numbers in the paper:

```bash
wget https://vrg.fel.cvut.cz/changescan/candidates.tar.gz && tar -xzf candidates.tar.gz
# sha256 6d9d0a0920cb396513041f600f02e3b16670988751235883c8f3ea5fc1e4f595
changescan evaluate --archive data/fcprague --dataset fcprague --where candidates/fcprague/segearth_ov.csv.gz --steps
# mAP_S 29.7 mAP_T 52.5 mAP_ST 8.5
changescan random   --archive data/fcprague --dataset fcprague          # the Random row (mean of 20 seeds)
```

`--steps` applies the protocol of the paper to a baseline that scores all image pairs: where is ranked over all pairs,
when and where-and-when over the steps of additions and reductions and all pairs of transitions, with the same scores.
Change points score only those candidates, so they are evaluated without `--steps`; temporal choice ranks locations
by a score of its own (`--where-locations`, `--when-locations`).

**Change points and classify-compare** run on the GeoRSCLIP Index, on CPU in about a minute
(BOCPD: a few minutes):

```bash
for m in cusum bocpd linear_segmentation top1_states probabilities_states probabilities_corpus; do
  changescan baseline --index indexes/fcprague_georsclip_l14.pt --dataset fcprague --method $m --out runs/$m.csv.gz
done
changescan evaluate --archive data/fcprague --dataset fcprague --where runs/cusum.csv.gz          # change points
changescan evaluate --archive data/fcprague --dataset fcprague --where runs/top1_states.csv.gz --steps
```

**Segmentation, change detection and MLLMs** are wrappers around the official code and models, in
[`baselines/`](baselines): see [`baselines/ovcd`](baselines/ovcd) and [`baselines/mllm`](baselines/mllm).
**Text-ITSR** is re-implemented in [`baselines/text_itsr`](baselines/text_itsr) (training and inference), with the
trained checkpoint of the paper.
</details>

<details>
<summary><b>Table 3: what makes ChangeScan work (WeMM-Embedding 9B)</b></summary>

Every row of the ablation is one `--ablation` of `changescan run` on the same Index:

```bash
for a in default no_centering change_product change_gmean no_presence presence_sum presence_gmean \
         score_sum score_product no_window no_grid steps_for_where spans_for_when first_last; do
  changescan run --index indexes/fcprague_wemm_embedding_9b.pt --dataset fcprague --ablation $a --out runs/abl_$a
  changescan evaluate --archive data/fcprague --dataset fcprague --run runs/abl_$a
done
```

| Variant | `--ablation` | FCEarth S | T | ST | FCPrague S | T | ST |
|:--|:--|--:|--:|--:|--:|--:|--:|
| ChangeScan | `default` | 56.3 | 83.3 | 36.3 | 40.4 | 60.3 | 15.9 |
| without centering (Eq. 2) | `no_centering` | 46.8 | 79.4 | 26.2 | 36.1 | 56.2 | 13.0 |
| product in Eq. 3 | `change_product` | 55.4 | = | = | 39.9 | = | = |
| geometric mean in Eq. 3 | `change_gmean` | 55.7 | = | = | 40.0 | = | = |
| without presence (Eq. 4) | `no_presence` | 53.2 | 83.8 | 35.1 | 36.9 | 61.0 | 14.7 |
| sum in Eq. 4 | `presence_sum` | 55.9 | = | = | 40.3 | = | = |
| geometric mean in Eq. 4 | `presence_gmean` | 56.1 | = | = | 40.5 | = | = |
| sum in Eq. 5 | `score_sum` | 54.5 | 81.9 | 31.8 | 41.0 | 59.5 | 13.8 |
| product in Eq. 5 | `score_product` | 56.3 | 83.1 | 34.9 | 40.4 | 60.9 | 15.3 |
| without the window in time (Eq. 6) | `no_window` | = | 83.1 | 37.0 | = | 60.1 | 16.0 |
| without the grid (Eq. 7) | `no_grid` | 54.8 | 81.1 | 35.8 | 35.9 | 54.8 | 12.5 |
| steps for where | `steps_for_where` | 51.6 | = | = | 39.2 | = | = |
| spans for when | `spans_for_when` | = | 58.5 | 14.6 | = | 30.8 | 4.4 |
| first and last image only | `first_last` | 48.8 | 34.0 | 1.5 | 35.6 | 17.4 | 1.6 |

=: same as ChangeScan by definition.
</details>

<details>
<summary><b>Figure 7: ChangeScan with 18 VLMs</b></summary>

`changescan index --model <name>` accepts every VLM of the paper:

| Family | `--model` |
|:--|:--|
| CLIP | `clip_b16`, `clip_l14` |
| SigLIP / SigLIP 2 | `siglip_b16`, `siglip_l16_256`, `siglip2_b16`, `siglip2_l16_256`, `siglip2_l16_512` |
| MetaCLIP | `metaclip_b16`, `metaclip_l14` |
| Remote sensing | `georsclip_b32`, `georsclip_l14`, `remoteclip_l14`, `laion_rs_l14`, `skyclip_l14` |
| MLLM embedders | `wemm_embedding_2b`, `wemm_embedding_9b`, `qwen3_vl_embedding_2b`, `qwen3_vl_embedding_8b` |

GeoRSCLIP and RemoteCLIP weights are fetched from Hugging Face. For `laion_rs_l14` and `skyclip_l14`, download the
checkpoints from the [SkyScript](https://github.com/wangzhecheng/SkyScript) repository into `checkpoints/`.
</details>

# Evaluation Protocol

- **Ground truth.** A track is one changing region with a label in every image. For a query, a pair of images is
  *valid* if the track's labels fit the query (label groups in `changescan/assets/label_groups_*.json`); the target
  intervals are the valid pairs that contain no other valid pair: *t<sub>b</sub>* is the last image showing the old
  state, *t<sub>a</sub>* the first showing the new one.
- **Candidates.** Where: all spans (*t<sub>b</sub>* < *t<sub>a</sub>*). When and where and when: the steps
  (*t*−1, *t*) for additions and reductions, all spans for transitions.
- **Hits.** An interval is correct if its error, the larger of |Δ*t<sub>b</sub>*| and |Δ*t<sub>a</sub>*|, is at most δ
  images, with one-to-one matching in rank order; results average δ ∈ {0, 1}.
- **Ties and unscored intervals** follow a fixed pseudo-random order, so every method ranks every interval and results
  are exactly reproducible.

`changescan evaluate` takes any CSV with columns `query,source,location,t_b,t_a,score`, so you can evaluate your own
method on FCEarth and FCPrague.

# Using Your Own Archive

An archive is a folder with images and a `sequences.jsonl`, one location per line, oldest image first:

```json
{"source": "my_city", "location": "tile_0001", "timestamps": ["2015", "2018", "2021"],
 "images": ["images/tile_0001/2015.jpg", "images/tile_0001/2018.jpg", "images/tile_0001/2021.jpg"]}
```

Index it once and ask anything; states outside the paper's queries are embedded on the fly (pass `--model`):

```bash
changescan index --archive my_archive --model georsclip_l14 --out indexes/my_archive.pt
changescan query --index indexes/my_archive.pt --model georsclip_l14 --after "solar farm"
```

# Key Parameters

| Parameter | Default | Meaning |
|:--|:--|:--|
| `Settings.lam` | 0.5 | weight of presence in the score (Eq. 5) |
| `Settings.lam_c` | 0.5 | weight of the old state's fall in a transition (Eq. 3) |
| `Settings.window` | (3, 3, 2, anchored, exp, 0.7) | step windows: presence, before, after; exponential weights (Eq. 6) |
| `--grid` (index) | 3 | grid of cells (3 → full image + 9 cells) |
| corpus | `changescan/assets/corpus_1000.csv` | centering corpus; a state uses the embedding of its nearest corpus term |
| templates | `changescan/prompts.py` | ten prompt templates per state, and the MLLM instructions |

Every setting is fixed for both datasets and all VLMs; nothing is tuned on FCEarth or FCPrague.

# Project Structure

```
changescan/
├── changescan/
│   ├── scan.py            # ChangeScan: curves, change, presence, spans, steps, grid vote; Table 3 ablations
│   ├── index.py           # the Index: image + cell embeddings, centered corpus
│   ├── encoders/          # open_clip VLMs and MLLM embedders
│   ├── evaluation/        # ground truth and metrics (mAP_S, mAP_T, mAP_ST)
│   ├── queries.py         # query sets of FCEarth (32) and FCPrague (42)
│   ├── prompts.py         # templates and instructions
│   ├── data.py            # archives
│   ├── baselines/         # change points and classify-compare on the Index
│   ├── cli.py             # changescan index | run | evaluate | query | baseline | random
│   └── assets/            # queries, label groups, the 1,000-term corpus
├── baselines/             # Table 2 baselines: segmentation and change detection (ovcd), MLLMs, Text-ITSR
├── data/wordings.csv      # reworded states of the wording study (supplementary)
└── third_party/           # Qwen3-VL-Embedding (Apache 2.0)
```

# Citation

If you find ChangeScan, FCEarth or FCPrague useful, please consider starring ⭐ the repository and citing 📚 our paper:

```bibtex
@article{christopoulos2026finding,
    title={Finding Changes on Earth: Open-Vocabulary Change Localization in Earth Observation},
    author={Christopoulos, Dionysis and Psomas, Bill and Spanos, Sotirios and Marsocci, Valerio and Ntouskos, Valsamis and Tolias, Giorgos and Karantzalos, Konstantinos},
    journal={arXiv preprint arXiv:2612.13564},
    year={2026}
}
```

# License

- The code is released under the MIT License, see [LICENSE](LICENSE).
- The FCEarth and FCPrague annotations are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- FCPrague images: Archival Orthophoto of the Czech Republic © ČÚZK, redistributed under ČÚZK's terms with the source
  and year of each image credited.
- FCEarth images keep the licenses of the datasets they come from:
  [DynamicEarthNet](https://mediatum.ub.tum.de/1650201) (Planet Fusion imagery) under CC BY-SA 4.0;
  [fMoW](https://github.com/fMoW/dataset) under the
  [Functional Map of the World Challenge Public License](https://github.com/fMoW/dataset/blob/master/LICENSE)
  (non-commercial, share-alike); [QFabric](https://huggingface.co/datasets/labaerien/qfabric) under CC BY-NC 4.0
  (non-commercial). FCEarth as a whole is therefore for non-commercial research use.
- `third_party/qwen3_vl_embedding` and `baselines/mllm/third_party/qwen3_vl_reranker` are under the Apache License 2.0.
- Baselines: the third-party code that `baselines/ovcd/setup.sh` clones, and every model the baselines download, keep
  their own licenses; nothing of it is copied here. At the commits we pin: SCLIP is MIT; pytorch-change-models
  (AnyChange) and the MM-Grounding-DINO port are Apache 2.0; SAM 3 is under the SAM License; ClearCLIP states the NTU
  S-Lab License 1.0 (non-commercial); SegEarth-OV (Apache 2.0 upstream, added after our commit) and DynamicEarth carry
  no license file. Please check these terms before any use beyond research.

# Acknowledgments

- VLMs via [OpenCLIP](https://github.com/mlfoundations/open_clip) and [Transformers](https://github.com/huggingface/transformers);
  Qwen3-VL-Embedding from [QwenLM/Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding).
- FCEarth builds on [DynamicEarthNet](https://mediatum.ub.tum.de/1650201), and on fMoW and QFabric as compiled in the
  [TEOChatlas](https://github.com/ermongroup/TEOChat) release; the QFabric locations are courtesy of its authors.
- FCPrague imagery: [ČÚZK](https://cuzk.gov.cz/), the Czech Office for Surveying, Mapping and Cadastre.
- This work was supported by the EU Horizon Europe programme MSCA PF RAVIOLI (No. 101205297) and the GACR grant
  GA26-24228S.
- We acknowledge VSB – Technical University of Ostrava, IT4Innovations National Supercomputing Center, Czech Republic,
  for awarding this project (OPEN-37-9) access to the LUMI supercomputer, owned by the EuroHPC Joint Undertaking, hosted
  by CSC (Finland) and the LUMI consortium, through the Ministry of Education, Youth and Sports of the Czech Republic via
  the e-INFRA CZ project (ID: 90254).
- We acknowledge the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC supercomputer LUMI,
  hosted by CSC (Finland) and the LUMI consortium, through the EuroHPC AI for Science and Collaborative EU Projects
  access call (EHPC-AIF-2026SC04-325).
- We also acknowledge the EuroHPC Joint Undertaking for awarding access to the EuroHPC supercomputer LEONARDO, hosted by
  CINECA (Italy) and the LEONARDO consortium, through a EuroHPC Development Access call (EHPC-DEV-2025D06-091).

# Contact

- **A bug, an error in the code, or a question others may have too?** Open an
  [issue](https://github.com/DionysisChristopoulos/changescan/issues) on GitHub.
- **Questions about the paper or the datasets that you'd rather not ask publicly?** Write to Dionysis Christopoulos at
  [dxristopoulos@mail.ntua.gr](mailto:dxristopoulos@mail.ntua.gr).
- **Spotted a wrong label?** If a box or a label in FCEarth or FCPrague looks wrong,
  [let us know](mailto:dxristopoulos@mail.ntua.gr?subject=FCEarth%20%2F%20FCPrague%20label%20correction): the
  dataset and one line per correction (`location, year(s), current label, proposed label, note`), or a CSV with the
  same columns for many. We'll fix it in the next version of the data.
