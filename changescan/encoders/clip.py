"""CLIP-style VLMs through open_clip, optionally with remote-sensing weights (GeoRSCLIP, RemoteCLIP, SkyCLIP, ...)."""
from __future__ import annotations

from pathlib import Path

import torch


def _load_state_dict(path: str) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    if sd and next(iter(sd)).startswith("module."):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    return sd


class ClipEncoder:
    def __init__(self, name: str, cfg: dict, device: str = "cuda", batch_size: int = 64):
        import open_clip
        self.name, self.device, self.batch_size = name, device, batch_size
        model, _, self.preprocess = open_clip.create_model_and_transforms(cfg["arch"], pretrained=cfg["pretrained"])
        weights = cfg.get("weights")
        if weights:
            if isinstance(weights, (tuple, list)):
                from huggingface_hub import hf_hub_download
                weights = hf_hub_download(repo_id=weights[0], filename=weights[1])
            elif not Path(weights).is_file():
                raise FileNotFoundError(f"{name}: download its checkpoint to {weights} (see the README)")
            model.load_state_dict(_load_state_dict(str(weights)), strict=False)
        self.model = model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(cfg["arch"])

    @torch.no_grad()
    def encode_images(self, images) -> torch.Tensor:
        out = []
        for i in range(0, len(images), self.batch_size):
            x = torch.stack([self.preprocess(im) for im in images[i:i + self.batch_size]]).to(self.device)
            out.append(self.model.encode_image(x).float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def encode_texts(self, texts) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), 256):
            out.append(self.model.encode_text(self.tokenizer(list(texts[i:i + 256])).to(self.device)).float().cpu())
        return torch.cat(out)
