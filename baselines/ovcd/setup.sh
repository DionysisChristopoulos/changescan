#!/usr/bin/env bash
# Third-party code (official repositories at the commits we used) and weights of the open-vocabulary segmentation and
# change-detection baselines. Nothing is redistributed: every component is fetched from its source under its own
# license. Run from anywhere; re-running skips what is already there.
#   bash baselines/ovcd/setup.sh            # everything
#   bash baselines/ovcd/setup.sh segment    # SegEarth-OV, ClearCLIP, SCLIP, SAM 3
#   bash baselines/ovcd/setup.sh detect     # AnyChange, DynamicEarth M-C-I and I-M-C
# Paths: OVCD_THIRD_PARTY (default baselines/ovcd/third_party), OVCD_WEIGHTS (default baselines/ovcd/weights).
# SAM 3 weights are gated on Hugging Face: accept the terms of facebook/sam3 and `huggingface-cli login` first.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TP=${OVCD_THIRD_PARTY:-$HERE/third_party}
W=${OVCD_WEIGHTS:-$HERE/weights}
WHAT=${1:-all}
mkdir -p "$TP" "$W"
SHA=$(command -v sha256sum > /dev/null && echo sha256sum || echo "shasum -a 256")

check() {  # check <sha256> <file>
  echo "$1  $2" | $SHA -c --quiet - && echo "ok $2"
}

clone() {  # clone <dir> <url> <commit>
  [[ -d $TP/$1/.git ]] || git clone -q "$2" "$TP/$1"
  git -C "$TP/$1" checkout -q "$3"
  echo "$1 @ $(git -C "$TP/$1" rev-parse --short HEAD)"
}

fetch() {  # fetch <url> <destination> <sha256>
  if [[ ! -f $2 ]]; then
    mkdir -p "$(dirname "$2")"
    curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
  fi
  check "$3" "$2"
}

hf() {  # hf <repo> <revision> [files...]: into the Hugging Face cache (found by from_pretrained)
  local repo=$1 rev=$2; shift 2
  huggingface-cli download "$repo" "$@" --revision "$rev" > /dev/null && echo "ok $repo @ ${rev:0:7}"
}

if [[ $WHAT == all || $WHAT == segment || $WHAT == detect ]]; then
  # SegEarth-OV: also the identifier of AnyChange and M-C-I; ships its SimFeatUp checkpoint
  clone SegEarth-OV https://github.com/likyoo/SegEarth-OV.git 3e22a969b32c6d751bdbba64a88a0b670e630f55
  # OpenAI CLIP ViT-B/16 (loaded by the segmenters' own open_clip / clip packages from ~/.cache/clip)
  fetch https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt \
        "$HOME/.cache/clip/ViT-B-16.pt" 5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f
fi

if [[ $WHAT == all || $WHAT == segment ]]; then
  clone ClearCLIP https://github.com/mc-lan/ClearCLIP.git ad68a404d55d48d27330b93554eb64a234ff717f
  clone SCLIP https://github.com/wangf3014/SCLIP.git 3608360267b6130c1ef18090d7289f17c771cb90
  clone sam3 https://github.com/facebookresearch/sam3.git 7f473cfd983d5eb43040ff608f66bff0d7bdcb53
  if [[ ! -f $W/sam3/sam3.pt ]]; then
    huggingface-cli download facebook/sam3 sam3.pt --revision 3c879f39826c281e95690f02c7821c4de09afae7 \
      --local-dir "$W/sam3" > /dev/null
  fi
  check 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e "$W/sam3/sam3.pt"
fi

if [[ $WHAT == all || $WHAT == detect ]]; then
  clone pytorch-change-models https://github.com/Z-Zheng/pytorch-change-models.git 190b07a2eb4c389a5dc3f72802c67f428cdfd6b7
  clone DynamicEarth https://github.com/likyoo/DynamicEarth.git c9ffd90cafbd791cd75a48a5717a902966c2436c
  clone dino https://github.com/facebookresearch/dino.git 7c446df5b9f45747937fb0d72314eb9f7b66930a
  fetch https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth "$W/sam/sam_vit_h_4b8939.pth" \
        a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e
  fetch https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt "$W/sam2/sam2.1_hiera_large.pt" \
        2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
  fetch https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth \
        "$W/dino/dino_vitbase16_pretrain.pth" bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e
  hf facebook/dinov2-base f9e44c814b77203eaa57a6bdbbd535f21ede1415 --include "*.json" "*.safetensors" "*.txt"
  hf openmmlab-community/mm_grounding_dino_large_all 0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0
fi
