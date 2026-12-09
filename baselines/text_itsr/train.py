"""Train Text-ITSR TFF (Table 2): the TFF image head and the text head on a frozen backbone, symmetric contrastive loss
over the pairs and captions of a batch.

  python -m baselines.text_itsr.train --config baselines/text_itsr/configs/textitsr_tff_georsclip_l14.json \
      --data <DATA> --weights <WEIGHTS> --out runs/text_itsr

`<DATA>` and `<WEIGHTS>` in the config are replaced by --data and --weights. Writes epoch_<n>.pth (the heads only:
ImgNet, TxtNet, logit_scale; the format of the released checkpoint) after every epoch, and train_log.jsonl. The paper
evaluates epoch 20. The order of the seeded steps (backbone, data, heads, batches) follows the code the released
checkpoint was trained with; the training is not bit-reproducible on GPUs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import build_training_set
from .model import TextITSR, load_backbone

REPO = Path(__file__).resolve().parents[2]


def held_cosine(epoch: int, total: int, hold: int, min_factor: float) -> float:
    """Base LR for `hold` epochs, then cosine decay to min_factor x base at the last epoch."""
    if not 0 <= hold < total:
        raise ValueError("hold_epochs must be in [0, epochs)")
    if epoch < hold:
        return 1.0
    progress = min((epoch - hold + 1) / (total - hold), 1.0)
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def contrastive_loss(img: torch.Tensor, txt: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    img = img / img.norm(dim=1, keepdim=True)
    txt = txt / txt.norm(dim=1, keepdim=True)
    logits = logit_scale.exp() * img @ txt.t()
    gt = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, gt) + F.cross_entropy(logits.t(), gt)) / 2


def _fill(obj, subs: dict):
    if isinstance(obj, str):
        for k, v in subs.items():
            if v is not None:
                obj = obj.replace(k, v)
        return obj
    if isinstance(obj, dict):
        return {k: _fill(v, subs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, subs) for v in obj]
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", help="replaces <DATA> in the config")
    ap.add_argument("--weights", help="replaces <WEIGHTS> in the config (folder of RS5M_ViT-L-14.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, help="stop after this many epochs (smoke test); the LR schedule keeps the config's")
    ap.add_argument("--max-steps", type=int, help="stop each epoch after this many batches (smoke test)")
    a = ap.parse_args(argv)

    cfg = _fill(json.loads(Path(a.config).read_text()), {"<DATA>": a.data, "<WEIGHTS>": a.weights})
    tr = cfg["train"]
    epochs = a.epochs or tr["epochs"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seed = int(tr["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    bb = cfg["backbone"]
    clip, preprocess, tokenizer = load_backbone(bb["model"], bb["pretrained"], bb.get("weights"), device)
    clip.eval()
    dataset, counts = build_training_set(tr["dataset_configs"], tr["datasets"], preprocess,
                                         seed=seed + 41, base=REPO)
    print("training sets:", counts, "total", len(dataset))
    model = TextITSR(clip, tokenizer, **cfg["heads"]).to(device)

    groups = [{"params": list(model.image_head.parameters()), "lr": tr["lr_image"]},
              {"params": list(model.text_head.parameters()), "lr": tr["lr_text"]},
              {"params": [model.logit_scale], "lr": tr["lr_temp"]}]
    opt = torch.optim.AdamW(groups, weight_decay=tr["weight_decay"])
    sch = tr["scheduler"]
    # the schedule always spans the configured epochs; --epochs only stops early
    sched = LambdaLR(opt, [lambda e, f=sch["min_lr"] / g["lr"]: held_cosine(e, tr["epochs"], sch["hold_epochs"], f)
                           for g in groups])
    loader = DataLoader(dataset, batch_size=tr["batch_size"], shuffle=True, num_workers=tr["num_workers"],
                        drop_last=False)

    log = open(out / "train_log.jsonl", "a")
    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        model.image_head.train()
        model.text_head.train()
        total, n, t0 = 0.0, 0, time.time()
        for step, (pairs, captions) in enumerate(tqdm(loader, desc=f"epoch {epoch + 1}", leave=False)):
            if a.max_steps and step >= a.max_steps:
                break
            pairs = pairs.to(device)
            f0, f1 = model.patch_tokens(pairs[:, 0]), model.patch_tokens(pairs[:, 1])
            opt.zero_grad()
            loss = contrastive_loss(model.encode_pairs(f0, f1), model.encode_text(list(captions)), model.logit_scale)
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1
        sched.step()
        rec = {"epoch": epoch + 1, "loss": total / max(n, 1), "steps": n, "seconds": round(time.time() - t0, 1),
               "next_lr": [g["lr"] for g in opt.param_groups], "logit_scale": float(model.logit_scale)}
        print(json.dumps(rec))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        torch.save(model.heads_state(), out / f"epoch_{epoch + 1}.pth")


if __name__ == "__main__":
    main()
