"""AnyChange and DynamicEarth M-C-I: class-agnostic change masks from SAM ViT-H, named by SegEarth-OV.

  anychange  AnyChange (Zheng et al., 2024), github.com/Z-Zheng/pytorch-change-models (torchange), automatic mode of
             its README: SAM ViT-H masks per image (points_per_side 32, stability 0.95, other SimpleMaskGenerator
             defaults), bitemporal latent matching on SAM's (de-normalized) image embedding at 145 deg in both
             directions, box NMS 0.7, top 1000.
  mci        DynamicEarth M-C-I "SAM-DINOv2-SegEarth-OV" (Li et al., 2025), github.com/likyoo/DynamicEarth,
             sam_dinov2_segearth-ov_demo.py: SAM ViT-H masks of both images (points_per_side 32, points_per_batch 64,
             pred_iou 0.5, stability 0.95, stability offset 0.9, box NMS 0.7, masks larger than 0.8 of the image
             dropped), joint box NMS 0.7, bitemporal matching with DINOv2-B (no resize) at 145 deg.

Both name each change mask with DynamicEarth's identify step: SegEarth-OV (default configuration, 448 x 448 input),
class = argmax of the mask-averaged softmax over the query's vocabulary (is_instance_class=False, the multi-class
protocol). Per query a change mask is selected when its class goes background -> s (addition), s -> background
(reduction) or s_b -> s_a (transition) between t_b and t_a; the candidate score is the area fraction of the union of
the selected masks (DynamicEarth's merge_masks). The two methods share one SAM ViT-H embedding per image, and the
masks, embeddings and identifier outputs of an image are computed once and reused by every pair of its location (the
per-pair steps are the official ones on these cached results).
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops.boxes import batched_nms

from .common import THIRD_PARTY, WEIGHTS, load_rgb, pairs
from .segmenters import Segmenter, dynamicearth_input

ANGLE = 145.0                                  # change_confidence_threshold of both methods
DINOV2 = ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415")
METHOD_KEYS = {"anychange": "scores_ac", "mci": "scores_mci"}


def _torchange():
    if "torchange" not in sys.modules:         # namespace package: skip torchange/__init__.py (training-time deps)
        pkg = types.ModuleType("torchange")
        pkg.__path__ = [str(THIRD_PARTY / "pytorch-change-models/torchange")]
        sys.modules["torchange"] = pkg
    from torchange.models.segment_any_change.segment_anything import sam_model_registry
    from torchange.models.segment_any_change.segment_anything.utils.amg import rle_to_mask
    from torchange.models.segment_any_change.simple_maskgen import SimpleMaskGenerator
    return sam_model_registry, SimpleMaskGenerator, rle_to_mask


class Models:
    """SAM ViT-H with the two mask generators, DINOv2-B (M-C-I) and the SegEarth-OV identifier."""

    def __init__(self, vocab, dev):
        reg, SMG, self.rle_to_mask = _torchange()
        self.sam = reg["vit_h"](checkpoint=str(WEIGHTS / "sam/sam_vit_h_4b8939.pth")).to(dev)
        # AnyChange README (automatic mode): make_mask_generator(points_per_side=32, stability_score_thresh=0.95)
        self.gen_ac = SMG(self.sam, points_per_side=32, stability_score_thresh=0.95)
        # DynamicEarth setup_mask_proposal()
        self.gen_de = SMG(self.sam, points_per_side=32, points_per_batch=64, pred_iou_thresh=0.5,
                          stability_score_thresh=0.95, stability_score_offset=0.9, box_nms_thresh=0.7,
                          min_mask_region_area=0)
        ln = self.sam.image_encoder.neck[3]
        w, b = ln.weight.data.reshape(-1, 1, 1), ln.bias.data.reshape(-1, 1, 1)
        self.inv_transform = lambda e: (e - b) / w            # AnyChange use_normalized_feature=True
        from transformers import AutoImageProcessor, AutoModel
        self.dino_proc = AutoImageProcessor.from_pretrained(DINOV2[0], revision=DINOV2[1], do_resize=False,
                                                            do_center_crop=False)
        self.dino = AutoModel.from_pretrained(DINOV2[0], revision=DINOV2[1]).to(dev).eval()
        self.ident = Segmenter("segearth", vocab, dev)        # DynamicEarth get_identifier('SegEarth-OV')
        self.dev = dev

    @torch.no_grad()
    def image(self, rgb):
        H, W = rgb.shape[:2]
        emb = self.gen_ac.image_encoder(rgb)
        self.gen_de.predictor.input_size = self.gen_ac.predictor.input_size
        self.gen_de.predictor.original_size = self.gen_ac.predictor.original_size
        out = {}
        for name, gen in (("ac", self.gen_ac), ("de", self.gen_de)):
            md = gen.generate_with_image_embedding(**emb)
            md.filter((md["areas"] / (H * W)) < 0.8)
            if len(md["rles"]):
                masks = torch.from_numpy(np.stack([self.rle_to_mask(r) for r in md["rles"]])).to(self.dev)
            else:
                masks = torch.zeros((0, H, W), dtype=torch.bool, device=self.dev)
            out[name] = {"masks": masks.bool(), "boxes": md["boxes"].float().to(self.dev),
                         "iou": md["iou_preds"].float().to(self.dev)}
        out["sam"] = self.inv_transform(emb["image_embedding"])          # (1, 256, 64, 64)
        pi = self.dino_proc(images=rgb, return_tensors="pt").to(self.dev)
        h, w = pi["pixel_values"].shape[-2:]
        f = self.dino(**pi).last_hidden_state[:, 1:]
        out["dino"] = f.permute(0, 2, 1).reshape(1, 768, h // 14, w // 14)
        x = dynamicearth_input(rgb, self.dev)
        out["seg"] = self.ident.logits(x, tuple(x.shape[-2:]))[0]       # (V, 448, 448) raw logits
        return out


def mask_means(masks_flat, feat, H, W):
    """Mean of the bilinearly upsampled (align_corners=True) feature map inside each mask: (M, C)."""
    up = F.interpolate(feat.float(), size=(H, W), mode="bilinear", align_corners=True)[0]
    up = up.reshape(up.shape[0], -1)
    return (masks_flat @ up.T) / masks_flat.sum(1, keepdim=True).clamp_min(1)


def union_scores(A, idx, i, j, want_b, want_a, H, W):
    """Per query: area fraction of the union of the change masks whose class goes want_b -> want_a."""
    out = np.zeros(len(want_b), np.float32)
    if len(idx) == 0:
        return out
    ci, cj = A["cls"][i][idx], A["cls"][j][idx]                 # (K, Q)
    sel = (ci == want_b[None]) & (cj == want_a[None])
    for q in torch.nonzero(sel.any(0)).flatten().tolist():
        out[q] = A["masks"][idx[sel[:, q]]].any(0).sum().item() / float(H * W)
    return out


def process_location(M, loc, V):
    """-> pairs, {"scores_ac": (P, Q), "scores_mci": (P, Q)}, {"nchg_ac": (P,), "nchg_mci": (P,)}, (H, W);
    Q follows V["queries"]."""
    qs, dev = V["queries"], M.dev
    per, H, W = [], None, None
    for path in loc.images:
        rgb = load_rgb(path)
        if H is None:
            H, W = rgb.shape[:2]
        elif rgb.shape[:2] != (H, W):                  # one pixel grid per location
            import cv2
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        per.append(M.image(rgb))
    allm = {}
    for name in ("ac", "de"):
        masks = torch.cat([p[name]["masks"] for p in per])               # (N, H, W), all masks of the location
        src = torch.cat([torch.full((len(p[name]["masks"]),), t, device=dev) for t, p in enumerate(per)])
        flat = masks.reshape(len(masks), -1).float()
        # identifier: masks resized to the 448 x 448 logit grid (nearest), mean softmax over the query's classes
        if len(masks):
            m448 = F.interpolate(masks[:, None].to(torch.uint8), size=(448, 448), mode="nearest")[:, 0].bool()
        else:
            m448 = torch.zeros((0, 448, 448), dtype=torch.bool, device=dev)
        f448 = m448.reshape(len(m448), -1).float()
        n448 = f448.sum(1)
        cls, feats = [], []
        for p in per:
            cq = []
            for q in qs:
                pr = (p["seg"][q["vocab_idx"]] * M.ident.logit_scale).softmax(0)     # (K, 448, 448), fp16
                c = ((f448 @ pr.reshape(len(pr), -1).float().T) / n448.clamp_min(1)[:, None]).argmax(1)
                c[n448 == 0] = 0                          # empty after resizing: NaN mean -> argmax 0 (background)
                cq.append(c)
            cls.append(torch.stack(cq, 1))                # (N, Q) class index within the query's vocabulary
            feats.append(mask_means(flat, p["dino"] if name == "de" else p["sam"], H, W))
        allm[name] = {"masks": masks, "src": src, "boxes": torch.cat([p[name]["boxes"] for p in per]),
                      "iou": torch.cat([p[name]["iou"] for p in per]), "cls": cls, "feats": feats}
    want = [(0, 1) if q["kind"] == "addition" else (1, 0) if q["kind"] == "reduction" else (1, 2) for q in qs]
    want_b = torch.tensor([w[0] for w in want], device=dev)
    want_a = torch.tensor([w[1] for w in want], device=dev)
    thr = math.cos(math.radians(ANGLE))
    prs = pairs(len(per))
    sc = {k: np.zeros((len(prs), len(qs)), np.float32) for k in ("ac", "mci")}
    nchg = {k: np.zeros(len(prs), np.int32) for k in ("ac", "mci")}
    zeros = lambda n: torch.zeros(n, device=dev)
    for pi_, (i, j) in enumerate(prs):
        # M-C-I: joint NMS of both images' masks (image i first), then DINOv2 bitemporal matching
        A = allm["de"]
        idx = torch.nonzero((A["src"] == i) | (A["src"] == j)).flatten()
        idx = torch.cat([idx[A["src"][idx] == i], idx[A["src"][idx] == j]])
        if len(idx):
            keep = batched_nms(A["boxes"][idx], A["iou"][idx], zeros(len(idx)), 0.7)
            idx = idx[keep.sort()[0]]
            conf = -F.cosine_similarity(A["feats"][i][idx], A["feats"][j][idx], dim=1)
            idx = idx[conf > thr]
        nchg["mci"][pi_] = len(idx)
        sc["mci"][pi_] = union_scores(A, idx, i, j, want_b, want_a, H, W)
        # AnyChange: each image's masks matched in both directions, then NMS on the change masks, top 1000
        A = allm["ac"]
        parts, confs = [], []
        for t in (i, j):
            it = torch.nonzero(A["src"] == t).flatten()
            if len(it):
                conf = -F.cosine_similarity(A["feats"][i][it], A["feats"][j][it], dim=1)
                k = conf > thr
                parts.append(it[k])
                confs.append(conf[k])
        idx = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.long, device=dev)
        if len(idx):
            conf = torch.cat(confs)
            keep = batched_nms(A["boxes"][idx], A["iou"][idx], zeros(len(idx)), 0.7)
            idx, conf = idx[keep], conf[keep]
            if len(idx) > 1000:
                ss, _ = torch.sort(conf, descending=True, stable=True)
                idx = idx[conf > ss[1000]]
        nchg["ac"][pi_] = len(idx)
        sc["ac"][pi_] = union_scores(A, idx, i, j, want_b, want_a, H, W)
    return (prs, {f"scores_{k}": v for k, v in sc.items()}, {f"nchg_{k}": v for k, v in nchg.items()}, (H, W))
