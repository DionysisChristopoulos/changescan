"""Text-ITSR TFF (Table 2): score every ordered image pair of every location against every query text.

The patch tokens of each image are computed once with the frozen backbone; every pair (t_b < t_a) of a location is
fused by the trained TFF head, and its score is the cosine of the pair embedding with the query embedding (the query
text through the frozen text encoder and the trained text head). Every pair is a candidate; `changescan evaluate
--steps` keeps the steps of additions and reductions, as for every baseline of Table 2.

  python -m baselines.text_itsr.score --archive data/fcprague --dataset fcprague \
      --checkpoint textitsr_tff_georsclip_l14_epoch20.pth --georsclip RS5M_ViT-L-14.pt \
      --out runs/fcprague/text_itsr.csv.gz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from changescan.data import load_archive
from changescan.queries import load_queries
from changescan.scan import Candidates, write_candidates

from .model import TextITSR, load_backbone


@torch.no_grad()
def score_archive(model: TextITSR, preprocess, locs, texts: list[str], image_batch: int = 64,
                  pair_batch: int = 128):
    """-> (location index, t_b, t_a) arrays and the (pairs, queries) cosine matrix."""
    q = model.encode_text(texts)
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-6)
    li, tb, ta, scores = [], [], [], []
    for l, loc in enumerate(tqdm(locs, desc="locations")):
        toks = []
        for s in range(0, loc.T, image_batch):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in loc.images[s:s + image_batch]])
            toks.append(model.patch_tokens(ims.to(model.device)))
        toks = torch.cat(toks)
        ij = [(i, j) for i in range(loc.T) for j in range(i + 1, loc.T)]
        for s in range(0, len(ij), pair_batch):
            i, j = map(list, zip(*ij[s:s + pair_batch]))
            e = F.normalize(model.encode_pairs(toks[i], toks[j]), dim=-1)
            scores.append((e @ q.T).cpu().double().numpy())
            li += [l] * len(i)
            tb += i
            ta += j
    return np.array(li, dtype=np.int64), np.array(tb), np.array(ta), np.concatenate(scores)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--dataset", required=True, choices=["fcearth", "fcprague"])
    ap.add_argument("--checkpoint", required=True, help="trained heads, e.g. textitsr_tff_georsclip_l14_epoch20.pth")
    ap.add_argument("--georsclip", required=True, help="GeoRSCLIP backbone weights RS5M_ViT-L-14.pt")
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "textitsr_tff_georsclip_l14.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-batch", type=int, default=64)
    ap.add_argument("--pair-batch", type=int, default=128)
    a = ap.parse_args(argv)

    cfg = json.loads(Path(a.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip, preprocess, tokenizer = load_backbone(cfg["backbone"]["model"], cfg["backbone"]["pretrained"],
                                                a.georsclip, device)
    model = TextITSR(clip, tokenizer, **cfg["heads"]).to(device)
    model.load_heads(a.checkpoint)
    model.eval()

    locs = load_archive(a.archive)
    queries = load_queries(a.dataset)
    li, tb, ta, s = score_archive(model, preprocess, locs, [q.text for q in queries], a.image_batch, a.pair_batch)
    res = {q.key: Candidates(li, tb, ta, s[:, k]) for k, q in enumerate(queries)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_candidates(a.out, res, [loc.key for loc in locs])
    print(f"{len(li)} pairs x {len(queries)} queries -> {a.out}")


if __name__ == "__main__":
    main()
