"""Text-ITSR with temporal feature fusion (TFF) on a frozen OpenCLIP backbone (GeoRSCLIP ViT-L/14 in the paper).

A pair of images (before, after) is encoded by the frozen backbone into patch tokens; the TFF module fuses the two token
sets (cross-attention of each image with their difference, then a multi-branch fusion of the two streams), the fused
tokens are averaged and an MLP projects them; the text side is the frozen text encoder followed by an MLP. A pair is
scored by the cosine of its embedding with the query embedding.

The TFF module follows the cross-attention fusion of Text-ITSR (Hoxha et al., 2025,
https://git.tu-berlin.de/rsim/cross-modal-text-tsir, MIT), itself based on RSICCformer (Liu et al., 2022,
https://github.com/Chen-Yang-Liu/RSICC). Module and parameter names match the released checkpoint, so
`TextITSR.load_heads` loads it with strict key matching.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_


def mlp(dims: list[int]) -> nn.Sequential:
    """Linear layers with ReLU between them (none after the last)."""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class CrossTransformer(nn.Module):
    """One layer: each image attends to the difference of the two (query = image, key = value = difference)."""

    def __init__(self, dropout: float, d_model: int, n_head: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_head, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)

    def forward(self, x0, x1):
        dif = x1 - x0
        return self.cross(x0, dif), self.cross(x1, dif)

    def cross(self, x, dif):
        out = self.norm1(x + self.dropout1(self.attention(x, dif, dif)[0]))
        ff = self.linear2(self.dropout2(self.activation(self.linear1(out))))
        return self.norm2(out + self.dropout3(ff))


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        h = ch // 2
        self.left = nn.Sequential(
            nn.Conv2d(ch, h, kernel_size=1), nn.BatchNorm2d(h), nn.ReLU(inplace=True),
            nn.Conv2d(h, h, kernel_size=3, stride=1, padding=1), nn.BatchNorm2d(h), nn.ReLU(inplace=True),
            nn.Conv2d(h, ch, kernel_size=1), nn.BatchNorm2d(ch))

    def forward(self, x):
        return F.relu(self.left(x) + x)


class TFF(nn.Module):
    """Temporal feature fusion of two patch-token sets (B, N, D) -> fused tokens (N, B, 2D)."""

    def __init__(self, feature_dim: int, d_model: int, n_head: int, num_patches: int, n_layers: int = 3,
                 dropout: float = 0.2):
        super().__init__()
        self.d_model = d_model
        self.embedding_1D = nn.Embedding(num_patches, d_model)
        self.projection = nn.Linear(feature_dim, d_model)
        self.transformer = nn.ModuleList([CrossTransformer(dropout, d_model, n_head) for _ in range(n_layers)])
        self.resblock = nn.ModuleList([ResBlock(d_model * 2) for _ in range(n_layers)])
        self.LN = nn.ModuleList([nn.LayerNorm(d_model * 2) for _ in range(n_layers)])
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    def forward(self, f0, f1):
        B, N, D = f0.shape
        side = int(N ** 0.5)
        assert side * side == N, f"the number of patches must be square, got {N}"
        if D != self.d_model:
            f0, f1 = self.projection(f0), self.projection(f1)
        pos = self.embedding_1D(torch.arange(N, device=f0.device)).unsqueeze(0)
        x0, x1 = (f0 + pos).permute(1, 0, 2), (f1 + pos).permute(1, 0, 2)          # (N, B, D)
        streams = []
        for layer in self.transformer:
            x0, x1 = layer(x0, x1)
            streams.append(torch.cat([x0, x1], dim=-1))
        out = torch.zeros(N, B, 2 * self.d_model, device=f0.device)
        for s, res, ln in zip(streams, self.resblock, self.LN):
            out = (out + s).permute(1, 2, 0).reshape(B, 2 * self.d_model, side, side)
            out = ln(res(out).reshape(B, 2 * self.d_model, N).permute(2, 0, 1))
        return out


class ImageHead(nn.Module):
    """TFF + mean over the fused tokens + MLP (checkpoint key 'ImgNet')."""

    def __init__(self, width: int, n_head: int, num_patches: int, hidden: list[int], out_dim: int):
        super().__init__()
        self.encoder_feat = TFF(width, width, n_head, num_patches)
        self.mlp = mlp([2 * width, *hidden, out_dim])

    def forward(self, f0, f1):
        return self.mlp(self.encoder_feat(f0, f1).permute(1, 0, 2).mean(dim=1))


class TextHead(nn.Module):
    """MLP on the frozen text embedding (checkpoint key 'TxtNet')."""

    def __init__(self, txt_dim: int, hidden: list[int], out_dim: int):
        super().__init__()
        self.mlp = mlp([txt_dim, *hidden, out_dim])

    def forward(self, t):
        return self.mlp(t)


def load_backbone(model: str = "ViT-L-14", pretrained: str = "openai", weights: str | None = None,
                  device: str = "cuda"):
    """Frozen OpenCLIP model, its evaluation transform and tokenizer. `weights` (e.g. GeoRSCLIP's RS5M_ViT-L-14.pt)
    replaces every parameter of the pretrained model; `pretrained` still sets the architecture details of the tag
    (OpenAI models use QuickGELU) and the image normalization."""
    import open_clip

    clip, _, preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
    if weights:
        missing, unexpected = clip.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        if missing or unexpected:
            raise ValueError(f"{weights}: missing keys {missing[:5]}..., unexpected keys {unexpected[:5]}...")
    clip.visual.output_tokens = True                      # forward returns (pooled, patch tokens)
    for p in clip.parameters():
        p.requires_grad = False
    return clip.to(device), preprocess, open_clip.get_tokenizer(model)


class TextITSR(nn.Module):
    """Frozen backbone + trained heads. Image pairs are given as backbone patch tokens, so the tokens of an image are
    computed once and shared by all its pairs."""

    def __init__(self, clip, tokenizer, out_dim: int = 192, hidden_image=(768,), hidden_text=(384,)):
        super().__init__()
        self.clip, self.tokenizer = clip, tokenizer
        v = clip.visual
        width = v.transformer.width
        num_patches = (v.image_size[0] // v.patch_size[0]) ** 2
        n_head = v.transformer.resblocks[0].attn.num_heads
        self.image_head = ImageHead(width, n_head, num_patches, list(hidden_image), out_dim)
        self.text_head = TextHead(clip.text_projection.shape[1], list(hidden_text), out_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    @property
    def device(self):
        return self.logit_scale.device

    @torch.no_grad()
    def patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) normalized images -> (B, N, width) patch tokens of the frozen backbone (after ln_post)."""
        return self.clip.visual(images)[1].float()

    @torch.no_grad()
    def text_features(self, texts: list[str]) -> torch.Tensor:
        return self.clip.encode_text(self.tokenizer(texts).to(self.device)).float()

    def encode_pairs(self, f0: torch.Tensor, f1: torch.Tensor) -> torch.Tensor:
        return self.image_head(f0, f1)

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        return self.text_head(self.text_features(texts))

    def heads_state(self) -> dict:
        return {"ImgNet": self.image_head.state_dict(), "TxtNet": self.text_head.state_dict(),
                "logit_scale": self.logit_scale.detach().cpu()}

    def load_heads(self, path: str) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.image_head.load_state_dict(ck["ImgNet"], strict=True)
        self.text_head.load_state_dict(ck["TxtNet"], strict=True)
        with torch.no_grad():
            self.logit_scale.copy_(torch.as_tensor(ck["logit_scale"]))
