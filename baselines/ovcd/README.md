# Open-vocabulary segmentation and change-detection baselines

Two families of training-free, open-vocabulary baselines of Table 2, run on FCEarth and FCPrague with the official
code and the authors' default settings:

* **Segment, compare.** An open-vocabulary semantic segmenter labels every image; a candidate interval
  (*t<sub>b</sub>*, *t<sub>a</sub>*) is scored by the change of the queried states' area.
* **Detect changes.** A training-free open-vocabulary change detector runs on every pair of images; a candidate is
  scored by the changed area of the queried states.

| `--method` | Method | Models | Code |
|:--|:--|:--|:--|
| `segearth` | SegEarth-OV (Li et al., 2025) | CLIP ViT-B/16 | [likyoo/SegEarth-OV](https://github.com/likyoo/SegEarth-OV) |
| `clearclip` | ClearCLIP (Lan et al., 2024) | CLIP ViT-B/16 | [mc-lan/ClearCLIP](https://github.com/mc-lan/ClearCLIP) |
| `sclip` | SCLIP (Wang et al., 2024) | CLIP ViT-B/16 | [wangf3014/SCLIP](https://github.com/wangf3014/SCLIP) |
| `sam3` | SAM 3 (Carion et al., 2025) | SAM 3 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) |
| `anychange` | AnyChange (Zheng et al., 2024) + SegEarth-OV identifier | SAM ViT-H, CLIP ViT-B/16 | [Z-Zheng/pytorch-change-models](https://github.com/Z-Zheng/pytorch-change-models) |
| `mci` | DynamicEarth M-C-I (Li et al., 2025) | SAM ViT-H, DINOv2-B, CLIP ViT-B/16 | [likyoo/DynamicEarth](https://github.com/likyoo/DynamicEarth) |
| `imc` | DynamicEarth I-M-C (Li et al., 2025) | MM-Grounding-DINO-L, SAM 2.1-L, DINO ViT-B/16 | [likyoo/DynamicEarth](https://github.com/likyoo/DynamicEarth) |

## Installation

From the repository root, after `pip install -e .`:

```bash
bash baselines/ovcd/setup.sh       # clones the official repositories at our commits, downloads the weights
pip install opencv-python timm "transformers==4.57.1" pycocotools hydra-core iopath ftfy regex
```

`setup.sh` clones every repository into `baselines/ovcd/third_party/` (`OVCD_THIRD_PARTY`) and the weights into
`baselines/ovcd/weights/` (`OVCD_WEIGHTS`); Hugging Face models go to the Hugging Face cache. Nothing of the
third-party code is copied into this repository; each component keeps its own license. SAM 3 weights are gated:
accept the terms of [facebook/sam3](https://huggingface.co/facebook/sam3) and log in with `huggingface-cli login`
before running `setup.sh`; SAM 3 also needs the dependencies listed in its repository. We used PyTorch 2.7 and
torchvision 0.22. mmseg, mmcv and mmdet are not needed (see [Implementation](#implementation)).

## Running

Every method has two stages, run together by default (`--stage all`):

1. `run` (GPU): one pass over the archive that writes one cache file per location to `--cache` (default
   `$OVCD_CACHE/<dataset>/<method>`, `OVCD_CACHE=cache/ovcd`). It resumes where it stopped, and `--rank r --world w`
   splits the locations over `w` GPUs.
2. `score` (CPU, seconds to minutes): the candidate file of the queries from the caches, one row
   `query,source,location,t_b,t_a,score` per chronological pair (*t<sub>b</sub>* < *t<sub>a</sub>*).

The candidates are evaluated with `--steps`, as every baseline of Table 2: where from all pairs, when and where-and-when
from the steps (*t*, *t*+1) of additions and reductions and all pairs of transitions.

```bash
ds=fcearth   # or fcprague
for m in segearth clearclip sclip sam3; do
  python -m baselines.ovcd.segment --method $m --archive data/$ds --dataset $ds --out runs/$ds/$m.csv.gz
  changescan evaluate --archive data/$ds --dataset $ds --where runs/$ds/$m.csv.gz --steps
done
for m in anychange mci imc; do
  python -m baselines.ovcd.detect --method $m --archive data/$ds --dataset $ds --out runs/$ds/$m.csv.gz
  changescan evaluate --archive data/$ds --dataset $ds --where runs/$ds/$m.csv.gz --steps
done
```

`anychange` and `mci` share one SAM ViT-H pass: the run stage of either computes both, and the other one then only
needs `--stage score`. Expected results (mAP, %):

| Method | FCEarth S | T | ST | FCPrague S | T | ST |
|:--|--:|--:|--:|--:|--:|--:|
| *Segment, compare:* SegEarth-OV | 30.7 | 74.0 | 15.5 | 29.7 | 52.5 | 8.5 |
| *Segment, compare:* ClearCLIP | 17.4 | 73.5 | 8.2 | 26.3 | 49.1 | 6.8 |
| *Segment, compare:* SCLIP | 22.6 | 72.8 | 12.4 | 23.3 | 47.1 | 5.7 |
| *Segment, compare:* SAM 3 | 25.1 | 69.5 | 10.9 | 31.7 | 49.0 | 8.6 |
| *Detect changes:* AnyChange | 32.5 | 77.8 | 16.6 | 32.6 | 55.2 | 10.4 |
| *Detect changes:* DynamicEarth M-C-I | 31.6 | 77.2 | 16.2 | 35.0 | 56.5 | 12.0 |
| *Detect changes:* DynamicEarth I-M-C | 12.3 | 65.8 | 4.6 | 25.4 | 47.4 | 7.1 |

## Protocol

* **Vocabulary.** The states of the dataset's queries (the same state names ChangeScan reads, from
  `changescan.queries.load_queries`) and the single word `background`, the word the methods' own configurations use
  (SegEarth-OV's class files of binary extraction tasks, DynamicEarth's default `['background', 'building']`). Per query
  the method is given `[background, s]` (addition, reduction) or `[background, s_b, s_a]` (transition). The segmenters
  run one forward pass with all names and apply the official postprocessing (softmax of logit_scale × logits, argmax)
  restricted to the query's classes, which is identical to running them with the query's vocabulary, since the logits
  of a class do not depend on the other classes. `prob_thd` = 0, the class default.
* **Candidates.** All chronological pairs of a location. A location is ranked by its best candidate. Many candidates
  score exactly 0 (no change of that state found); ties follow the evaluator's fixed order.
* **Segment, compare.** Addition: area(*s*, *t<sub>a</sub>*) − area(*s*, *t<sub>b</sub>*); reduction:
  area(*s*, *t<sub>b</sub>*) − area(*s*, *t<sub>a</sub>*); transition: fraction of pixels labelled *s<sub>b</sub>* at
  *t<sub>b</sub>* and *s<sub>a</sub>* at *t<sub>a</sub>*, at the original resolution. SAM 3 has no competition between
  classes: a state's map is the union of its instance masks, and a transition is scored on the two states' own masks.
* **Detect changes.** A change mask is selected when its class goes background → *s* (addition), *s* → background
  (reduction) or *s<sub>b</sub>* → *s<sub>a</sub>* (transition) between *t<sub>b</sub>* and *t<sub>a</sub>*; the score
  is the area fraction of the union of the selected masks (DynamicEarth's `merge_masks`). I-M-C: an instance of *s*
  that appears (addition), disappears (reduction), or a disappeared *s<sub>b</sub>* instance overlapping an appeared
  *s<sub>a</sub>* instance (transition).

## Settings

The authors' defaults; nothing is tuned on FCEarth or FCPrague.

| Method | Settings |
|:--|:--|
| SegEarth-OV | `configs/base_config.py`: CLIP ViT-B/16 (OpenAI), model_type `SegEarth` (q-q + k-k + v-v attention, no residual or FFN in the last block), SimFeatUp `jbu_one` (`xclip_jbu_one_million_aid.ckpt`, shipped in the repository), cls_token_lambda −0.3 (global bias alleviation), logit_scale 50, slide 224/112, test resize (448, 448) keep-ratio, 80 OpenAI ImageNet templates |
| ClearCLIP | CLIP ViT-B/16, model_type `ClearCLIP` (q-q attention, no residual, no FFN), logit_scale 50, slide 448/224, test resize short side 448 |
| SCLIP | CLIP ViT-B/16 (its own `clip` package), correlative self-attention in the last block (residual and FFN kept), logit_scale 40, slide 224/112, test resize short side 336, no PAMR |
| SAM 3 | weights `facebook/sam3` (`sam3.pt`); `Sam3Processor` defaults (1008 px, confidence 0.5), bf16 autocast as in the official examples; one text prompt per state |
| AnyChange | automatic mode of the README: SAM ViT-H (`sam_vit_h_4b8939.pth`), points_per_side 32, stability 0.95 (other mask-generator defaults), change_confidence_threshold 145°, normalized SAM features, bitemporal matching in both directions, box NMS 0.7, top 1000; the class-agnostic change masks are named by DynamicEarth's `identify` step with SegEarth-OV |
| DynamicEarth M-C-I | `sam_dinov2_segearth-ov_demo.py`: SAM ViT-H masks of both images (points_per_side 32, points_per_batch 64, pred_iou 0.5, stability 0.95, stability offset 0.9, box NMS 0.7, masks larger than 0.8 of the image dropped), joint box NMS 0.7; `bitemporal_match` with DINOv2-B (`facebook/dinov2-base`, no resize) at 145°; `identify` with SegEarth-OV (default configuration, 448 × 448 input), class = argmax of the mask-averaged softmax, `is_instance_class=False` |
| DynamicEarth I-M-C | `mmgd_sam2_dino_demo.py`: MM-Grounding-DINO Swin-L `pretrain_all` (Hugging Face port `openmmlab-community/mm_grounding_dino_large_all`), one prompt `"<state>. "` per state, mmdet scoring (entity score = mean sigmoid over its tokens, top 300), score ≥ 0.1, NMS 0.7; SAM 2.1 hiera-L box prompts (bf16); `instance_ceg` (IoU 0.01) + DINO ViT-B/16 `bitemporal_match` at 130°; a date without instances → all instances of the other date are changes (as in the demo) |

## Implementation

* **Segmenters without mmseg.** The segmentor classes are imported from the official repositories, and their own
  forward code (sliding window, feature upsampling, logits) is called directly; mmseg's wrapper and test pipeline are
  replaced by a few lines (`segmenters.py`: mmcv's keep-ratio bilinear resize and `SegDataPreProcessor`'s
  normalization). SimFeatUp's CUDA kernel (FeatUp's `AdaptiveConv`) is replaced by the same sum in PyTorch with fp32
  accumulation, and the upsampler runs in eval mode (as in mmseg's test loop), so the outputs are deterministic.
* **Change detectors on cached per-image results.** Masks, SAM and DINO features and identifier outputs are computed
  once per image and reused by every pair of a location; the per-pair steps (joint NMS, bitemporal matching, mask
  naming, union) follow the official code. The identification step (per-mask mean of the softmax) is a matrix product
  instead of DynamicEarth's per-mask loop, with identical classes.
* **MM-Grounding-DINO through Hugging Face Transformers** instead of mmdet; mmdet's custom-entity scoring and top-300
  rule are re-implemented on its logits. The image backbone runs once per image and is shared by the state prompts.
* **Directions and transitions.** The methods are binary or semantic change detectors; the rules above turn them into
  scores of additions, reductions and transitions.

Cache format (one `.npz` per location, named by the md5 of `source/location`; `vocab.json` in the cache directory
holds the vocabulary): see the docstrings of `segment.py` and `detect.py`.
