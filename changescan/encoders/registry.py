"""The 18 VLMs of the paper (Table 2 and Figure 7)."""
from __future__ import annotations

# name -> settings. CLIP-style models load with open_clip; `weights` are remote-sensing checkpoints loaded on top of the
# open_clip architecture: (Hugging Face repo, file) or a local path you download yourself (see the README).
MODELS = {
    # CLIP-style (open_clip)
    "clip_b16":        {"family": "clip", "arch": "ViT-B-16", "pretrained": "openai"},
    "clip_l14":        {"family": "clip", "arch": "ViT-L-14", "pretrained": "openai"},
    "siglip_b16":      {"family": "clip", "arch": "ViT-B-16-SigLIP", "pretrained": "webli"},
    "siglip_l16_256":  {"family": "clip", "arch": "ViT-L-16-SigLIP-256", "pretrained": "webli"},
    "siglip2_b16":     {"family": "clip", "arch": "ViT-B-16-SigLIP2", "pretrained": "webli"},
    "siglip2_l16_256": {"family": "clip", "arch": "ViT-L-16-SigLIP2-256", "pretrained": "webli"},
    "siglip2_l16_512": {"family": "clip", "arch": "ViT-L-16-SigLIP2-512", "pretrained": "webli"},
    "metaclip_b16":    {"family": "clip", "arch": "ViT-B-16-quickgelu", "pretrained": "metaclip_fullcc"},
    "metaclip_l14":    {"family": "clip", "arch": "ViT-L-14-quickgelu", "pretrained": "metaclip_fullcc"},
    "georsclip_b32":   {"family": "clip", "arch": "ViT-B-32", "pretrained": "openai", "weights": ("Zilun/GeoRSCLIP", "ckpt/RS5M_ViT-B-32.pt")},
    "georsclip_l14":   {"family": "clip", "arch": "ViT-L-14", "pretrained": "openai", "weights": ("Zilun/GeoRSCLIP", "ckpt/RS5M_ViT-L-14.pt")},
    "remoteclip_l14":  {"family": "clip", "arch": "ViT-L-14", "pretrained": "openai", "weights": ("chendelong/RemoteCLIP", "RemoteCLIP-ViT-L-14.pt")},
    "laion_rs_l14":    {"family": "clip", "arch": "ViT-L-14", "pretrained": "openai", "weights": "checkpoints/CLIP_ViT_L14_LAION_RS/epoch_20.pt"},
    "skyclip_l14":     {"family": "clip", "arch": "ViT-L-14", "pretrained": "openai",
                        "weights": "checkpoints/SkyCLIP_ViT_L14_top30pct_filtered_by_CLIP_laion_RS/epoch_20.pt"},
    # MLLM embedders (transformers), at the revisions we used
    "wemm_embedding_2b":     {"family": "wemm", "hf": "tencent/WeMM-Embedding-2B", "revision": "bbd6cd4bf52cfc6716f752a2df80b2706720bd95"},
    "wemm_embedding_9b":     {"family": "wemm", "hf": "tencent/WeMM-Embedding-9B", "revision": "00c52839de57a6d4fd5b78cf5522ccf0ac8ea482"},
    "qwen3_vl_embedding_2b": {"family": "qwen", "hf": "Qwen/Qwen3-VL-Embedding-2B", "revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"},
    "qwen3_vl_embedding_8b": {"family": "qwen", "hf": "Qwen/Qwen3-VL-Embedding-8B", "revision": "2c4565515e0f265c6511776e7193b22c0968ddc7"},
}


def build_encoder(name: str, device: str = "cuda", **kw):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose one of {sorted(MODELS)}")
    cfg = {**MODELS[name], **kw}
    if cfg["family"] == "clip":
        from .clip import ClipEncoder
        return ClipEncoder(name, cfg, device)
    from .mllm import MllmEncoder
    return MllmEncoder(name, cfg, device)
