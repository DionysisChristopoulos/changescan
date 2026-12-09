"""Write the HDF5 training files of LEVIR-CC and SECOND-CC that `data.Hdf5PairCaptions` reads.

For every split: {SPLIT}_IMAGES_{name}.hdf5 (images (n, 2, 3, 256, 256) uint8, resized with PIL) and
{SPLIT}_CAPTIONS_{name}.json (five captions per pair, sampled with Python's `random`, seed 123), plus the labels and
file names. The settings of the paper:

  python -m baselines.text_itsr.prepare_cc --dataset LEVIR_CC --json_path <LEVIR-CC>/LevirCCcaptions.json \
      --image_folder <LEVIR-CC>/images --output_folder <DATA>/levir-cc/output_015 --unchanged_ratio 0.15
  python -m baselines.text_itsr.prepare_cc --dataset SECOND_CC_AUG --json_path <SECOND-CC>/<captions>.json \
      --image_folder <SECOND-CC> --output_folder <DATA>/SECOND-CC-AUG/SECOND-CC-AUG_out_no_augment --exclude_aug

LEVIR-CC keeps all changed training pairs and 15% of the unchanged ones (sampled once with the same seed); val and test
are kept whole. SECOND-CC drops its augmented pairs (file names with 'random_augment'). Ported from the preprocessing
of Text-ITSR (Hoxha et al., 2025; MIT).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from random import choice, sample, seed

import numpy as np
from PIL import Image


def create_input_files(dataset, karpathy_json_path, image_folder, captions_per_image, output_folder,
                       unchanged_sample_ratio_train=1.0, exclude_aug=False):
    import h5py
    from imageio.v2 import imread
    from tqdm import tqdm

    assert dataset in {"LEVIR_CC", "SECOND_CC_AUG"}
    seed(123)
    with open(karpathy_json_path) as j:
        data = json.load(j)

    train, unchanged, val, test = ([], [], [], []), ([], [], []), ([], [], [], []), ([], [], [], [])
    for img in data["images"]:
        captions = [" ".join(c["tokens"]) for c in img["sentences"]]
        if not captions:
            continue
        split, fname, label = img["split"], img["filename"], img["changeflag"]
        if exclude_aug and "random_augment" in fname:
            continue
        sub = [split, "A"] if dataset == "LEVIR_CC" else [split, "rgb", "A"]
        path = [os.path.join(image_folder, *sub, fname), os.path.join(image_folder, *sub[:-1], "B", fname)]
        if split in {"train", "restval"}:
            if label == 1:
                for lst, v in zip(train, (path, fname, captions, label)):
                    lst.append(v)
            else:
                for lst, v in zip(unchanged, (path, fname, captions)):
                    lst.append(v)
        elif split in {"val", "test"}:
            for lst, v in zip(val if split == "val" else test, (path, fname, captions, label)):
                lst.append(v)

    if unchanged_sample_ratio_train < 1.0:
        idxs = sample(range(len(unchanged[0])), int(len(unchanged[0]) * unchanged_sample_ratio_train))
    else:
        idxs = range(len(unchanged[0]))
    for i in idxs:
        for lst, v in zip(train, (unchanged[0][i], unchanged[1][i], unchanged[2][i], 0)):
            lst.append(v)

    base = f"{dataset}_{captions_per_image}_cap_per_img" + ("_NOAUG" if exclude_aug else "")
    for (paths, fnames, caps_all, labels), split in ((train, "TRAIN"), (val, "VAL"), (test, "TEST")):
        with h5py.File(os.path.join(output_folder, f"{split}_IMAGES_{base}.hdf5"), "w") as h:
            h.attrs["captions_per_image"] = captions_per_image
            images = h.create_dataset("images", (len(paths), 2, 3, 256, 256), dtype="uint8")
            caps = []
            for i, pair in enumerate(tqdm(paths, desc=split)):
                if len(caps_all[i]) < captions_per_image:
                    sampled = caps_all[i] + [choice(caps_all[i]) for _ in range(captions_per_image - len(caps_all[i]))]
                else:
                    sampled = sample(caps_all[i], captions_per_image)
                ims = []
                for p in pair:
                    im = imread(p)
                    if im.ndim == 2:
                        im = np.stack([im] * 3, axis=-1)
                    ims.append(np.array(Image.fromarray(im).resize((256, 256))).transpose(2, 0, 1))
                images[i] = ims
                caps.extend(sampled)
        for suffix, obj in (("CAPTIONS", caps), ("LABELS", labels), ("FILENAMES", fnames)):
            with open(os.path.join(output_folder, f"{split}_{suffix}_{base}.json"), "w") as j:
                json.dump(obj, j)
        print(f"{split}: {len(paths)} pairs")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=["LEVIR_CC", "SECOND_CC_AUG"])
    ap.add_argument("--json_path", required=True)
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--output_folder", required=True)
    ap.add_argument("--captions_per_image", type=int, default=5)
    ap.add_argument("--unchanged_ratio", type=float, default=1.0)
    ap.add_argument("--exclude_aug", action="store_true", help="drop augmented pairs (file names with 'random_augment')")
    a = ap.parse_args(argv)
    Path(a.output_folder).mkdir(parents=True, exist_ok=True)
    create_input_files(a.dataset, a.json_path, a.image_folder, a.captions_per_image, a.output_folder,
                       a.unchanged_ratio, a.exclude_aug)


if __name__ == "__main__":
    main()
