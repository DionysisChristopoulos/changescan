# Trained baseline: Text-ITSR TFF (Table 2)

Text-ITSR (Hoxha et al., 2025) is trained for text-to-bitemporal-image retrieval: a frozen vision-language backbone
embeds the two images of a pair and the query text, small trained heads fuse the pair (TFF: temporal feature fusion)
and project both sides, and a pair is scored by its similarity to the query. We train the TFF variant on a frozen
GeoRSCLIP ViT-L/14 and score every ordered pair of every location against the query text; every pair is a candidate,
and `changescan evaluate --steps` keeps the steps of additions and reductions, as for every baseline of Table 2.

This folder is self-contained: the model, the training sets, training and scoring, re-implemented from the public
[Text-ITSR code](https://git.tu-berlin.de/rsim/cross-modal-text-tsir) (MIT, see [`LICENSE`](LICENSE)).

| File | What |
|:--|:--|
| [`model.py`](model.py) | TFF image head, text head, frozen OpenCLIP backbone (patch tokens of each image computed once) |
| [`score.py`](score.py) | scores every (query, pair) of an archive and writes our candidate file |
| [`train.py`](train.py) | trains the heads (symmetric contrastive loss, AdamW, held-cosine schedule) |
| [`data.py`](data.py) | the five training sets |
| [`prepare_cc.py`](prepare_cc.py) | HDF5 files of LEVIR-CC and SECOND-CC for training |
| [`configs/textitsr_tff_georsclip_l14.json`](configs/textitsr_tff_georsclip_l14.json) | the setting of the paper |
| [`data/`](data) | our change captions of the QFabric and fMoW training sequences |

## Checkpoint and backbone

| File | What |
|:--|:--|
| [`textitsr_tff_georsclip_l14_epoch20.pth`](https://vrg.fel.cvut.cz/changescan/textitsr_tff_georsclip_l14_epoch20.pth) (329 MB) | the trained heads at epoch 20 (`ImgNet`, `TxtNet`, `logit_scale`; the frozen backbone is not included), sha256 `bd1e7b2793de9aafd5e160407f1a0204a25771e69a0493d5901db669c70805d1` |
| `RS5M_ViT-L-14.pt` from [Zilun/GeoRSCLIP](https://huggingface.co/Zilun/GeoRSCLIP) | the frozen backbone (GeoRSCLIP ViT-L/14); it replaces every weight of OpenCLIP's `ViT-L-14` / `openai` model |

```bash
wget https://vrg.fel.cvut.cz/changescan/textitsr_tff_georsclip_l14_epoch20.pth
hf download Zilun/GeoRSCLIP ckpt/RS5M_ViT-L-14.pt --local-dir weights/georsclip
```

Besides the ChangeScan requirements, training needs `h5py` (and `imageio` for `prepare_cc.py`).

## Inference on FCEarth and FCPrague

```bash
ds=fcprague    # or fcearth
python -m baselines.text_itsr.score --archive data/$ds --dataset $ds \
    --checkpoint textitsr_tff_georsclip_l14_epoch20.pth --georsclip weights/georsclip/ckpt/RS5M_ViT-L-14.pt \
    --out runs/$ds/text_itsr.csv.gz
changescan evaluate --archive data/$ds --dataset $ds --where runs/$ds/text_itsr.csv.gz --steps
```

The scores are the cosine of the pair embedding with the query embedding (the query's `text` in
`changescan/assets/queries_<dataset>.json`). They match the candidate files of this row in
[`candidates.tar.gz`](https://vrg.fel.cvut.cz/changescan/candidates.tar.gz) (see the main README) up to floating-point
noise (largest difference 1e-4, mean 1e-6), and give the numbers below.

## Expected numbers (Table 2)

| Method | Backbone | FCEarth S | T | ST | FCPrague S | T | ST |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Text-ITSR TFF | GeoRSCLIP L/14 | 52.0 | 79.3 | 31.8 | 34.3 | 52.2 | 11.7 |

## Training

### Data

Five training sets, 24,339 pairs (place them under one folder `<DATA>`, as in the config):

| Set | Pairs | Source | In `<DATA>` |
|:--|--:|:--|:--|
| LEVIR-CC | 7,180 | [Chen-Yang-Liu/RSICC](https://github.com/Chen-Yang-Liu/RSICC) | `levir-cc/output_015/` (from `prepare_cc.py`) |
| SECOND-CC | 6,041 | [ChangeCapsInRS/SecondCC](https://github.com/ChangeCapsInRS/SecondCC) ([Zenodo](https://zenodo.org/records/16937571)) | `SECOND-CC-AUG/SECOND-CC-AUG_out_no_augment/` (from `prepare_cc.py`) |
| Dubai-CC | 500 | [Dubai Change Captioning Dataset](https://disi.unitn.it/~melgani/datasets.html) | `dubai-cc/` as released (`captions/`, `imgs_tiles/RGB/`) |
| QFabric (train) | 2,924 | images from [TEOChatlas](https://huggingface.co/datasets/jirvin16/TEOChatlas), captions in [`data/`](data) | `teochatlas_train/QFabric_train/AOI_QF_INSTRUCT_*/` |
| fMoW (train) | 7,694 | images from [TEOChatlas](https://huggingface.co/datasets/jirvin16/TEOChatlas), captions in [`data/`](data) | `teochatlas_train/fMoW_train/AOI_FMOW_INSTRUCT_*/` |

LEVIR-CC and SECOND-CC are converted once; all three splits (train, val, test) are used for training. LEVIR-CC keeps all
changed training pairs and 15% of the unchanged ones; SECOND-CC drops its augmented pairs:

```bash
python -m baselines.text_itsr.prepare_cc --dataset LEVIR_CC --json_path <LEVIR-CC>/LevirCCcaptions.json \
    --image_folder <LEVIR-CC>/images --output_folder <DATA>/levir-cc/output_015 --unchanged_ratio 0.15
python -m baselines.text_itsr.prepare_cc --dataset SECOND_CC_AUG --json_path <SECOND-CC captions JSON> \
    --image_folder <SECOND-CC> --output_folder <DATA>/SECOND-CC-AUG/SECOND-CC-AUG_out_no_augment --exclude_aug
```

The QFabric and fMoW captions describe the changes of 131 QFabric and 193 fMoW training sequences of TEOChatlas (one
row per image pair: `path`, `t0`, `t1`, `captions`); the images are read from one folder per sequence, one image per
date, named as in the caption files.

### Run

```bash
python -m baselines.text_itsr.train --config baselines/text_itsr/configs/textitsr_tff_georsclip_l14.json \
    --data <DATA> --weights weights/georsclip/ckpt --out runs/text_itsr
```

The setting of the paper: frozen GeoRSCLIP ViT-L/14 (patch tokens after the last layer norm, 224 × 224 input); TFF
with 3 cross-attention layers (16 heads, width 1024, dropout 0.2) and the multi-branch fusion; image head MLP
2048 → 768 → 192, text head MLP 768 → 384 → 192; symmetric contrastive loss over the pairs and captions of a batch (one
caption drawn per pair and epoch) with a learned temperature (initialized at 1/0.07); AdamW, learning rate 1e-4 for
both heads and the temperature, weight decay 5e-4, batch 32, 20 epochs, constant for 2 epochs and then cosine decay to
1e-6; seed 1. We evaluate epoch 20 (`runs/text_itsr/epoch_20.pth`, the format of the released checkpoint). One
epoch takes about 12 minutes on one AMD MI250X GCD; training is not bit-reproducible on GPUs.
