# Trained baseline: Text-ITSR TFF (Table 2)

Text-ITSR (Hoxha et al., 2025) is trained for text-to-bitemporal-image retrieval: a frozen vision-language backbone
embeds the two images of a pair and the query text, small trained heads fuse the pair (TFF: temporal feature fusion)
and project both sides, and a pair is scored by its similarity to the query. We train the TFF variant on a frozen
GeoRSCLIP ViT-L/14 and score every ordered pair of every location against the query text; every pair is a candidate,
and `changescan evaluate --steps` keeps the steps of additions and reductions, as for every baseline of Table 2.

> [!NOTE]
> The Text-ITSR training and inference pipeline will be made available in this folder soon. Until then, the checkpoint,
> config and training captions below are released, and the candidate files of this row are in
> [`candidates.tar.gz`](https://vrg.fel.cvut.cz/changescan/candidates.tar.gz) (see the main README), so
> `changescan evaluate` reproduces the numbers of Table 2.

This folder holds the adapter: a small patch that makes the Text-ITSR evaluator write the score of every (query, pair),
and `to_candidates.py`, which writes its inputs for our archives and converts its scores to our candidate format.

## Checkpoint, training captions and config

Everything needed to run or retrain the Text-ITSR row of Table 2 is released:

| File | What |
|:--|:--|
| [`textitsr_tff_georsclip_l14_epoch20.pth`](https://vrg.fel.cvut.cz/changescan/textitsr_tff_georsclip_l14_epoch20.pth) (329 MB) | the trained TFF heads at epoch 20 (`ImgNet`, `TxtNet`, `logit_scale`; the GeoRSCLIP backbone is frozen and not included), sha256 `bd1e7b2793de9aafd5e160407f1a0204a25771e69a0493d5901db669c70805d1` |
| [`configs/textitsr_tff_georsclip_l14.json`](configs/textitsr_tff_georsclip_l14.json) | the full training config of the textITSR code (paths as placeholders: `<DATA>`, `<WEIGHTS>`) |
| [`data/`](data) | the bitemporal change captions we built for QFabric (131 locations, 2,924 samples) and fMoW (193 locations, 7,694 samples) training sequences, as JSONL (`gunzip -k` before use) |

```bash
wget https://vrg.fel.cvut.cz/changescan/textitsr_tff_georsclip_l14_epoch20.pth
```

The QFabric and fMoW training images come from the [TEOChatlas](https://huggingface.co/datasets/jirvin16/TEOChatlas)
training data, one folder per location (`AOI_QF_INSTRUCT_*`, `AOI_FMOW_INSTRUCT_*`) with one image per date, named as
in the caption files. LEVIR-CC, SECOND-CC and Dubai-CC are used as released by their authors.

## Setup

The commands below need the Text-ITSR code, which will be made available here soon (see the note above).

```bash
git clone -b updated_code_quacs https://github.com/DionysisChristopoulos/textITSR.git
cd textITSR
patch -p1 < /path/to/changescan/baselines/text_itsr/save_candidates.patch
pip install -r <its requirements>          # see its README
```

The patch adds two config entries to its multitemporal evaluator: `EVAL_SAVE_CANDIDATES` writes
`<LOG_DIR>/candidates.csv.gz` with the score of every (query, pair), and `EVAL_QUERIES_JSON` sets the evaluated query
keys and texts (so FCEarth and FCPrague are scored with their own query sets). The evaluator's own metrics are skipped on
inputs without labels; the scores are what we evaluate.

## Training (TFF, GeoRSCLIP ViT-L/14)

The setting of the paper, in the config keys of the textITSR code (other keys at their defaults):

| Key | Value |
|:--|:--|
| `MODE`, `IMG_NET`, `CLIP_BACKEND` | `textitsr`, `clip`, `openclip` |
| `CLIP_MODEL`, `CLIP_PRETRAINED`, `GEORSCLIP_WEIGHTS` | `ViT-L-14`, `openai`, `RS5M_ViT-L-14.pt` from [Zilun/GeoRSCLIP](https://huggingface.co/Zilun/GeoRSCLIP) (frozen) |
| `FUSION_STRATEGY`, `EARLY_FUSION`, `USE_BASELINE` | `fusion` (TFF), `false`, `false` |
| `CUSTOM_COMPONENTS`, `CUSTOM_OUT_DIM` | `["f0", "f1"]`, 192 |
| image head: `CUSTOM_MLP_LAYERS_IMAGE`, `CUSTOM_HIDDEN_DIMS_IMAGE` | 2, `[768]` |
| text head: `CUSTOM_MLP_LAYERS_TEXT`, `CUSTOM_HIDDEN_DIMS_TEXT` | 2, `[384]` |
| `QUERY_ADAPTATION`, `APPLY_IMAGE_W`, `USE_ATTENTION_POOL` | `false`, `false`, `false` |
| loss | `LOSS_TYPE` `standard` (diagonal contrastive) |
| optimization | AdamW, `LR_IMG` = `LR_TXT` = `LR_TEMP` = 1e-4, `WEIGHT_DECAY` 5e-4, `BATCH_SIZE` 32, 20 epochs, seed 1 |
| training sets | LEVIR-CC, SECOND-CC (no augmentation), Dubai-CC, and the bitemporal change captions of the QFabric and fMoW training splits |

We evaluate the checkpoint of the last epoch (20).

## Inference on FCEarth and FCPrague

```bash
ds=fcprague    # or fcearth

# 1. Text-ITSR inputs for our archive: one sequence JSONL per source, the query set, and eval_config.json
python baselines/text_itsr/to_candidates.py inputs --archive data/$ds --dataset $ds --out textitsr_inputs/$ds

# 2. In the textITSR repository: an inference config with TRAIN false, the TFF settings above, the epoch-20
#    checkpoint, and the entries of textitsr_inputs/$ds/eval_config.json; then
python -m quacs.run --config <inference config>.json

# 3. Back in this repository: convert and evaluate
python baselines/text_itsr/to_candidates.py candidates --archive data/$ds --dataset $ds \
    --scores <LOG_DIR>/candidates.csv.gz --out runs/$ds/text_itsr.csv.gz
changescan evaluate --archive data/$ds --dataset $ds --where runs/$ds/text_itsr.csv.gz --steps
```

`changescan evaluate` also reads Text-ITSR's `candidates.csv.gz` directly (its column names are accepted); the
conversion keeps the archive's location keys and the dataset's queries only.

## Expected numbers (Table 2)

| Method | Backbone | FCEarth S | T | ST | FCPrague S | T | ST |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Text-ITSR TFF | GeoRSCLIP L/14 | 52.0 | 79.3 | 31.8 | 34.3 | 52.2 | 11.7 |
