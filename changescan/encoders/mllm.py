"""MLLM embedders: WeMM-Embedding (2B, 9B) and Qwen3-VL-Embedding (2B, 8B).

One image or one text per input, with the instructions of `changescan.prompts`. The embedding is the raw last-token
hidden state in float32 (no normalization), as in our runs.
"""
from __future__ import annotations

import torch

from ..prompts import IMAGE_INSTRUCTION, TEXT_INSTRUCTION

MIN_PIXELS, MAX_PIXELS = 4, 1800          # in units of (patch factor)^2: 28 for WeMM, 32 for Qwen


class MllmEncoder:
    def __init__(self, name: str, cfg: dict, device: str = "cuda", batch_size: int = 1):
        from huggingface_hub import snapshot_download
        self.name, self.device, self.family, self.batch_size = name, device, cfg["family"], batch_size
        path = cfg.get("path") or snapshot_download(cfg["hf"], revision=cfg.get("revision"))
        if self.family == "qwen":
            from third_party.qwen3_vl_embedding.qwen3_vl_embedding import Qwen3VLEmbedder
            self.model = Qwen3VLEmbedder(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
            self.model.model.to(device)
        else:
            from transformers import AutoModel, AutoProcessor
            self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16,
                                                   attn_implementation="sdpa").to(device).eval()

    def _wemm(self, instruction, text=None, image=None):
        from qwen_vl_utils import process_vision_info
        content = [] if image is None else [{"type": "image", "image": image,
                                             "min_pixels": MIN_PIXELS * 28 * 28, "max_pixels": MAX_PIXELS * 28 * 28}]
        if text is not None:
            content.append({"type": "text", "text": text})
        messages = [{"role": "system", "content": [{"type": "text", "text": instruction}]},
                    {"role": "user", "content": content}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        pixels, _, kwargs = process_vision_info(messages, image_patch_size=16, return_video_kwargs=True,
                                                return_video_metadata=True)
        inputs = self.processor(text=rendered, images=pixels, videos=None, video_metadata=None, return_tensors="pt",
                                **kwargs).to(self.model.device)
        self.model.model.rope_deltas = None
        out = self.model.model(**inputs)
        pos = (inputs["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        return out.last_hidden_state[torch.arange(pos.shape[0], device=pos.device), pos].float().cpu()

    def _qwen(self, items):
        conv = [self.model.format_model_input(text=it.get("text"), image=it.get("image"), instruction=it["instruction"])
                for it in items]
        x = {k: v.to(self.model.model.device) for k, v in self.model._preprocess_inputs(conv).items()}
        out = self.model.forward(x)
        return self.model._pooling_last(out["last_hidden_state"], out["attention_mask"]).float().cpu()

    @torch.inference_mode()
    def _encode(self, items):
        if self.family == "qwen":
            return torch.cat([self._qwen(items[i:i + self.batch_size]) for i in range(0, len(items), self.batch_size)])
        return torch.cat([self._wemm(it["instruction"], it.get("text"), it.get("image")) for it in items])

    def encode_images(self, images) -> torch.Tensor:
        return self._encode([{"image": im, "instruction": IMAGE_INSTRUCTION} for im in images])

    def encode_texts(self, texts) -> torch.Tensor:
        return self._encode([{"text": t, "instruction": TEXT_INSTRUCTION} for t in texts])
