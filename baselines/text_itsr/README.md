# Trained baseline: Text-ITSR TFF (Table 2)

Text-ITSR (Hoxha et al., 2025) is trained for text-to-bitemporal-image retrieval: a frozen vision-language backbone
embeds the two images of a pair and the query text, small trained heads fuse the pair (TFF: temporal feature fusion)
and project both sides, and a pair is scored by its similarity to the query. We train the TFF variant on a frozen
GeoRSCLIP ViT-L/14 and score every ordered pair of every location against the query text; every pair is a candidate,
and `changescan evaluate --steps` keeps the steps of additions and reductions, as for every baseline of Table 2.

The code is public: [github.com/DionysisChristopoulos/textITSR](https://github.com/DionysisChristopoulos/textITSR),
branch `updated_code_quacs`. This folder holds only the adapter: a small patch that makes its evaluator write the score
of every (query, pair), and `to_candidates.py`, which writes its inputs for our archives and converts its scores to our
candidate format.

## Checkpoints

TODO: the trained TFF checkpoint (epoch 20) is available on request.

## Setup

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
