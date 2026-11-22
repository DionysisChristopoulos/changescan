"""Training-free open-vocabulary semantic segmenters, run with the official code and the authors' default settings.

  segearth   SegEarth-OV (Li et al., 2025)  github.com/likyoo/SegEarth-OV  segearth_segmentor.SegEarthSegmentation
  clearclip  ClearCLIP (Lan et al., 2024)   github.com/mc-lan/ClearCLIP    clearclip_segmentor.ClearCLIPSegmentation
  sclip      SCLIP (Wang et al., 2024)      github.com/wangf3014/SCLIP     clip_segmentor.CLIPForSegmentation

The segmentor classes are imported from the repositories cloned by setup.sh (each ships its own modified `open_clip`
or `clip` package, so one method per process). They subclass mmseg's BaseSegmentor only for mmseg's test loop; we
call their own forward code (forward_slide / forward_feature) directly, so mmseg and mmcv are replaced by small stubs
and mmseg's test pipeline is re-implemented below (keep-ratio bilinear resize, SegDataPreProcessor normalization).

`Segmenter.logits` is the official predict() up to postprocess_result: the raw logits (cosines) of every vocabulary
name at the original resolution. `softmax_argmax` is postprocess_result restricted to the classes of one query
(softmax of logit_scale x logits, argmax, prob_thd 0): the logits of a class do not depend on the other classes, so
this equals running the method with the query's vocabulary.

SegEarth-OV's upsampler (SimFeatUp JBU) calls FeatUp's CUDA kernel `AdaptiveConv`; `TorchAdaptiveConv` computes the
same sum in PyTorch with fp32 accumulation (out[b,c,h,w] = sum_ij filters[b,h,w,i,j] * input[b,c,h+i,w+j]), which is
what the paper's numbers used. The upsampler runs in eval mode (as in mmseg's test loop).
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
import tempfile
import types

import numpy as np
import torch
import torch.nn as nn

from .common import THIRD_PARTY

# repository, module, class, constructor arguments (the authors' defaults), test resize scale, fp16 input
SEGMENTERS = {
    "segearth": ("SegEarth-OV", "segearth_segmentor", "SegEarthSegmentation",
                 dict(clip_type="CLIP", vit_type="ViT-B/16", model_type="SegEarth", ignore_residual=True,
                      prob_thd=0.0, logit_scale=50, slide_stride=112, slide_crop=224, cls_token_lambda=-0.3,
                      bg_idx=0, feature_up=True),
                 (448, 448), True),
    "clearclip": ("ClearCLIP", "clearclip_segmentor", "ClearCLIPSegmentation",
                  dict(clip_type="CLIP", vit_type="ViT-B/16", model_type="ClearCLIP", ignore_residual=True,
                       prob_thd=0.0, logit_scale=50, slide_stride=224, slide_crop=448),
                  (2048, 448), True),
    "sclip": ("SCLIP", "clip_segmentor", "CLIPForSegmentation",
              dict(clip_path="ViT-B/16", pamr_steps=0, prob_thd=0.0, logit_scale=40, slide_stride=112, slide_crop=224),
              (2048, 336), False),
}
_SHADOWED = ("open_clip", "clip", "prompts", "simfeatup_dev", "pamr", "gem", "BLIP", "mmseg", "mmengine")


class TorchAdaptiveConv:
    """FeatUp's AdaptiveConv (adaptive_conv_kernel.cu) in PyTorch."""

    @staticmethod
    def apply(input, filters):
        b, h2, w2, f1, f2 = filters.shape
        out = torch.zeros((input.shape[0], input.shape[1], h2, w2), dtype=torch.float32, device=input.device)
        for i in range(f1):
            for j in range(f2):
                out += filters[:, :, :, i, j].unsqueeze(1).float() * input[:, :, i:i + h2, j:j + w2].float()
        return out.to(input.dtype)


def _stub_modules() -> dict:
    """mmseg / mmengine names the segmentor files import (only BaseSegmentor matters: a plain nn.Module), and the
    BLIP / GEM backbones they import for other configurations."""
    class BaseSegmentor(nn.Module):
        def __init__(self, data_preprocessor=None, init_cfg=None):
            super().__init__()

    class Registry:
        @staticmethod
        def register_module(*a, **k):
            return lambda cls: cls

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    return {
        "mmseg": mod("mmseg"), "mmseg.models": mod("mmseg.models"),
        "mmseg.models.segmentors": mod("mmseg.models.segmentors", BaseSegmentor=BaseSegmentor),
        "mmseg.models.data_preprocessor": mod("mmseg.models.data_preprocessor", SegDataPreProcessor=lambda **k: None),
        "mmseg.registry": mod("mmseg.registry", MODELS=Registry()),
        "mmengine": mod("mmengine"), "mmengine.structures": mod("mmengine.structures", PixelData=dict),
        "BLIP": mod("BLIP"), "BLIP.models": mod("BLIP.models"),
        "BLIP.models.blip_retrieval": mod("BLIP.models.blip_retrieval", blip_retrieval=None),
        "gem": mod("gem"),
    }


@contextlib.contextmanager
def _official(repo):
    """Import from one repository clone: its directory first on sys.path, no cached module of another clone."""
    for k in [k for k in sys.modules if k.split(".")[0] in _SHADOWED]:
        del sys.modules[k]
    sys.modules.update(_stub_modules())
    sys.path.insert(0, str(repo))
    try:
        yield
    finally:
        for k in ("mmseg", "mmengine", "BLIP", "gem"):
            for m in [m for m in sys.modules if m.split(".")[0] == k]:
                del sys.modules[m]


class Segmenter:
    """One official segmentor with its default settings, for a list of class names (one name per class)."""

    def __init__(self, method: str, names, device):
        repo_name, module, cls, kw, self.resize_scale, self.half_input = SEGMENTERS[method]
        repo = THIRD_PARTY / repo_name
        if not repo.exists():
            raise SystemExit(f"{repo} not found: run baselines/ovcd/setup.sh")
        self.method, self.names = method, list(names)
        kw = dict(kw)
        if method == "segearth":
            kw["feature_up_cfg"] = dict(model_name="jbu_one",
                                        model_path=str(repo / "simfeatup_dev/weights/xclip_jbu_one_million_aid.ckpt"))
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:   # the methods read a names file
            f.write("\n".join(self.names))
        with _official(repo):
            if method == "segearth":
                ups = importlib.import_module("simfeatup_dev.upsamplers")
                ups.AdaptiveConv = TorchAdaptiveConv
            Cls = getattr(importlib.import_module(module), cls)
            self.model = Cls(name_path=f.name, device=device, **kw)
        os.unlink(f.name)
        self.model.eval()
        self.logit_scale, self.prob_thd = self.model.logit_scale, self.model.prob_thd

    @torch.no_grad()
    def logits(self, x, ori_shape) -> torch.Tensor:
        """(1, n_names, *ori_shape) raw logits: the official predict() before postprocess_result."""
        m = self.model
        if self.half_input:
            x = x.half()
        return m.forward_slide(x, [dict(ori_shape=tuple(ori_shape))], m.slide_stride, m.slide_crop)


# mmseg SegDataPreProcessor of the three repositories (RGB order after the BGR -> RGB conversion).
MEAN = np.array([122.771, 116.746, 104.094], dtype=np.float32)
STD = np.array([68.501, 66.632, 70.323], dtype=np.float32)


def mmseg_input(rgb: np.ndarray, scale, device) -> torch.Tensor:
    """mmcv Resize(scale, keep_ratio=True) (mmcv.imrescale: cv2 bilinear) + SegDataPreProcessor normalization."""
    import cv2
    h, w = rgb.shape[:2]
    max_long, max_short = max(scale), min(scale)
    sf = min(max_long / max(h, w), max_short / min(h, w))
    nw, nh = int(w * float(sf) + 0.5), int(h * float(sf) + 0.5)
    img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = (img.astype(np.float32) - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)


def dynamicearth_input(rgb: np.ndarray, device) -> torch.Tensor:
    """DynamicEarth's identifier input: ToTensor, Normalize(CLIP mean / std), Resize((448, 448)) on the tensor."""
    from torchvision import transforms
    proc = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
        transforms.Resize((448, 448)),
    ])
    return proc(rgb).unsqueeze(0).to(device)


def softmax_argmax(logits, idx, logit_scale, prob_thd=0.0, bg_idx=0):
    """postprocess_result restricted to the classes `idx`: softmax(logit_scale x logits) over idx, argmax; a max
    probability below prob_thd -> background. Returns (labels, probabilities)."""
    p = (logits[idx] * logit_scale).softmax(0)
    lab = p.argmax(0)
    if prob_thd > 0:
        lab[p.max(0)[0] < prob_thd] = bg_idx
    return lab, p
