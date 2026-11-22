"""DynamicEarth I-M-C "MMGD-SAM2-DINO" (Li et al., 2025; github.com/likyoo/DynamicEarth, mmgd_sam2_dino_demo.py).

  Identify  MM-Grounding-DINO Swin-L "pretrain_all" (Zhao et al., 2024), through its Hugging Face port
            openmmlab-community/mm_grounding_dino_large_all. One prompt per state, "<state>. " as an mmdet custom
            entity; mmdet's scoring (entity score = mean sigmoid over the entity's tokens, top 300 queries), then the
            demo's filter: score >= 0.1 and class-agnostic box NMS 0.7.
  Mask      SAM 2.1 hiera-L (DynamicEarth's copy of sam2), box prompts, multimask_output=False, bf16 autocast.
  Compare   instance_ceg (an instance changed if its summed IoU with the other date's instances <= 0.01), then
            bitemporal matching with DINO ViT-B/16 at 130 deg (the demo default). As in the demo, when only one date
            has instances, they all count as changes.

Per query: addition = changed instances of s at t_a (appeared), reduction = changed instances of s at t_b
(disappeared), transition = pixels in both an appeared s_a instance (t_a) and a disappeared s_b instance (t_b); the
score is the area fraction of that union. Detections, masks and features of an image are computed once and reused by
every pair of its location; the detector's image backbone runs once per image and is shared by the state prompts.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import THIRD_PARTY, WEIGHTS, load_rgb, pairs

MMGD = ("openmmlab-community/mm_grounding_dino_large_all", "0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0")
SCORE_THR, NMS_IOU, MAX_PER_IMG, ANGLE, CEG_IOU = 0.1, 0.7, 300, 130.0, 1e-2


class CachedBackbone(nn.Module):
    """The detector's image backbone, run once per image and shared by every text prompt of the batch."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.position_embedding = inner.position_embedding
        self.conv_encoder = inner.conv_encoder
        self.cache = None

    def forward(self, pixel_values, pixel_mask):
        if self.cache is None:
            self.cache = self.inner(pixel_values[:1], pixel_mask[:1])
        out, pos = self.cache
        B = pixel_values.shape[0]
        return ([(f.expand(B, *f.shape[1:]), m.expand(B, *m.shape[1:])) for f, m in out],
                [p.expand(B, *p.shape[1:]) for p in pos])


class IMC:
    def __init__(self, states, dev, prompt_chunk: int = 4):
        from torchvision import transforms
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(MMGD[0], revision=MMGD[1])
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(MMGD[0], revision=MMGD[1]).to(dev).eval()
        self.cb = CachedBackbone(self.det.model.backbone)
        self.det.model.backbone = self.cb
        self.states, self.chunk = states, prompt_chunk
        tok = self.proc.tokenizer
        self.text = tok([f"{s}. " for s in states], padding="longest", return_tensors="pt").to(dev)
        self.ent_len = [len(tok(s, add_special_tokens=False).input_ids) for s in states]
        sys.path.insert(0, str(THIRD_PARTY / "DynamicEarth/third_party/sam2"))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.sam2 = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                                                  str(WEIGHTS / "sam2/sam2.1_hiera_large.pt"), device=dev))
        sys.path.insert(0, str(THIRD_PARTY / "dino"))
        import vision_transformer as vits                          # facebookresearch/dino, hubconf.dino_vitb16
        self.dino = vits.__dict__["vit_base"](patch_size=16, num_classes=0)
        self.dino.load_state_dict(torch.load(str(WEIGHTS / "dino/dino_vitbase16_pretrain.pth"), map_location="cpu"),
                                  strict=True)
        self.dino = self.dino.to(dev).eval()
        self.dino_proc = transforms.Compose([transforms.ToTensor(),
                                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        self.dev = dev

    @torch.no_grad()
    def image(self, rgb):
        from PIL import Image
        from torchvision.ops.boxes import batched_nms
        H, W = rgb.shape[:2]
        pix = self.proc.image_processor(images=Image.fromarray(rgb), return_tensors="pt").to(self.dev)
        S = len(self.states)
        self.cb.cache = None
        lg, bx = [], []
        for c0 in range(0, S, self.chunk):                         # a few prompts per forward (memory)
            sl = slice(c0, min(S, c0 + self.chunk))
            n = sl.stop - sl.start
            out = self.det(pixel_values=pix["pixel_values"].expand(n, -1, -1, -1),
                           pixel_mask=pix["pixel_mask"].expand(n, -1, -1),
                           **{k: v[sl] for k, v in self.text.items()})
            lg.append(out.logits.sigmoid())
            bx.append(out.pred_boxes)
            del out
        self.cb.cache = None
        logits, boxes_n = torch.cat(lg), torch.cat(bx)            # (S, 900, 256), (S, 900, 4) cxcywh in [0, 1]
        det = []
        for k in range(S):
            sc = logits[k, :, 1:1 + self.ent_len[k]].mean(-1)      # mmdet convert_grounding_to_cls_scores
            sc, qi = sc.topk(min(MAX_PER_IMG, len(sc)))
            b = boxes_n[k, qi]
            xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2,
                                b[:, 1] + b[:, 3] / 2], 1) * torch.tensor([W, H, W, H], device=self.dev)
            xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, W)
            xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, H)
            keep = sc >= SCORE_THR                                 # DynamicEarth filter_predictions
            xyxy, sc = xyxy[keep], sc[keep]
            if len(xyxy):
                keep = batched_nms(xyxy.float(), sc.float(), torch.zeros(len(xyxy), device=self.dev), NMS_IOU)
                xyxy, sc = xyxy[keep], sc[keep]
            det.append(xyxy)
        masks = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.sam2.set_image(rgb)
            for xyxy in det:
                if len(xyxy) == 0:
                    masks.append(torch.zeros((0, H, W), dtype=torch.bool, device=self.dev))
                    continue
                m, _, _ = self.sam2.predict(point_coords=None, point_labels=None, box=xyxy.float().cpu().numpy(),
                                            mask_input=None, multimask_output=False)
                if m.ndim == 4:
                    m = m.squeeze(1)
                masks.append(torch.from_numpy(m > 0).to(self.dev))
        x = self.dino_proc(rgb).unsqueeze(0).to(self.dev)
        h, w = x.shape[-2:]
        f = self.dino.get_intermediate_layers(x)[0][:, 1:]
        return {"masks": masks, "n_boxes": [len(d) for d in det], "dino": f.permute(0, 2, 1).reshape(1, 768, h // 16, w // 16)}


def process_location(M, loc, V):
    """-> pairs, {"scores_imc": (P, Q)}, {"n_boxes": (T, S)}, (H, W); Q follows V["queries"], S V["states"]."""
    states, dev = V["states"], M.dev
    sidx = {s: i for i, s in enumerate(states)}
    per, H, W = [], None, None
    for path in loc.images:
        rgb = load_rgb(path)
        if H is None:
            H, W = rgb.shape[:2]
        elif rgb.shape[:2] != (H, W):
            import cv2
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        per.append(M.image(rgb))
    T = len(per)
    up = [F.interpolate(p["dino"].float(), size=(H, W), mode="bilinear", align_corners=True)[0].reshape(768, -1)
          for p in per]                                            # (768, HW) per date
    thr = math.cos(math.radians(ANGLE))
    flat, feats = {}, {}
    for t in range(T):
        for k in range(len(states)):
            m = per[t]["masks"][k]
            flat[t, k] = m.reshape(len(m), H * W)
            if len(m):
                fl = flat[t, k].float()
                area = fl.sum(1, keepdim=True).clamp_min(1)
                feats[t, k] = [(fl @ up[u].T) / area for u in range(T)]   # mean DINO feature in the mask, per date
    prs = pairs(T)
    app, dis = {}, {}                                             # (i, j, k) -> appeared / disappeared union (HW,)
    for i, j in prs:
        for k in range(len(states)):
            n1, n2 = len(per[i]["masks"][k]), len(per[j]["masks"][k])
            a = torch.zeros(H * W, dtype=torch.bool, device=dev)
            d = torch.zeros(H * W, dtype=torch.bool, device=dev)
            if n1 == 0 and n2 > 0:
                a = flat[j, k].any(0)
            elif n2 == 0 and n1 > 0:
                d = flat[i, k].any(0)
            elif n1 and n2:
                f1, f2 = flat[i, k].float(), flat[j, k].float()
                inter = (f2 @ f1.T).double()                                     # (n2, n1) pixel counts
                a1, a2 = f1.sum(1).double(), f2.sum(1).double()
                iou = inter / (a2[:, None] + a1[None, :] - inter).clamp_min(1)    # pycocotools maskUtils.iou
                c1, c2 = iou.sum(0) <= CEG_IOU, iou.sum(1) <= CEG_IOU            # instance_ceg
                if c1.any():
                    keep = -F.cosine_similarity(feats[i, k][i][c1], feats[i, k][j][c1], dim=1) > thr
                    if keep.any():
                        d = flat[i, k][c1][keep].any(0)
                if c2.any():
                    keep = -F.cosine_similarity(feats[j, k][i][c2], feats[j, k][j][c2], dim=1) > thr
                    if keep.any():
                        a = flat[j, k][c2][keep].any(0)
            app[i, j, k], dis[i, j, k] = a, d
    qs = V["queries"]
    sc = np.zeros((len(prs), len(qs)), np.float32)
    for pi_, (i, j) in enumerate(prs):
        for qi, q in enumerate(qs):
            n = q["nouns"]
            if q["kind"] == "addition":
                m = app[i, j, sidx[n[0]]]
            elif q["kind"] == "reduction":
                m = dis[i, j, sidx[n[0]]]
            else:
                m = app[i, j, sidx[n[1]]] & dis[i, j, sidx[n[0]]]
            sc[pi_, qi] = m.sum().item() / float(H * W)
    return prs, {"scores_imc": sc}, {"n_boxes": np.array([p["n_boxes"] for p in per], np.int16)}, (H, W)
