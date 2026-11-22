"""Frozen vision-language models behind one interface.

Every encoder returns *raw* float32 embeddings (no normalization): ChangeScan normalizes images itself and needs the
raw text embeddings to center the states (main paper, Eq. 2).

    enc = build_encoder("georsclip_l14", device="cuda")
    enc.encode_images([pil_image, ...])  -> (N, D)
    enc.encode_texts(["an aerial photo of a forest.", ...])  -> (N, D)
"""
from __future__ import annotations

from .registry import MODELS, build_encoder

__all__ = ["MODELS", "build_encoder"]
