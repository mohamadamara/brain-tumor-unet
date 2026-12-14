"""Step 1: download the LGG brain MRI dataset and shrink it into one .npz file.

Dataset: LGG Segmentation Dataset (Buda et al., 2019) - 110 patients,
3,929 MRI slices (256x256) with hand-drawn tumor masks.
Hugging Face mirror: MedOtter/TCGA-LGG-Mask  (license CC BY-NC-SA 4.0, ~294 MB)

Usage:
    python prepare_data.py            # 128x128 (fast on CPU)
    python prepare_data.py --size 256 # full resolution (needs a GPU to be practical)
"""

import argparse
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

REPO = "MedOtter/TCGA-LGG-Mask"
FILE = "data/train-00000-of-00001.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    print(f"Downloading {REPO} (~294 MB, only the first time)...")
    parquet_path = hf_hub_download(REPO, FILE, repo_type="dataset", local_dir=out_dir / "raw")

    table = pq.read_table(parquet_path, columns=["image", "mask", "tcga_id", "slice_idx"])
    rows = table.to_pylist()
    print(f"{len(rows)} slices loaded. Resizing to {args.size}x{args.size}...")

    s = args.size
    images = np.zeros((len(rows), 3, s, s), dtype=np.uint8)
    masks = np.zeros((len(rows), s, s), dtype=np.uint8)
    patients = []
    for i, r in enumerate(tqdm(rows)):
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").resize((s, s), Image.BILINEAR)
        msk = Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L").resize((s, s), Image.NEAREST)
        images[i] = np.asarray(img).transpose(2, 0, 1)
        masks[i] = (np.asarray(msk) > 127).astype(np.uint8)
        patients.append(r["tcga_id"])

    patients = np.array(patients)
    out = out_dir / f"lgg_{s}.npz"
    np.savez_compressed(out, images=images, masks=masks, patients=patients)

    has_tumor = masks.reshape(len(masks), -1).any(1)
    tumor_frac = masks.mean()
    print(f"\nSaved {out}")
    print(f"  patients: {len(np.unique(patients))}, slices: {len(masks)}")
    print(f"  slices with tumor: {has_tumor.sum()}  |  empty slices: {(~has_tumor).sum()}")
    print(f"  tumor pixels: {tumor_frac:.2%} of all pixels  <- why accuracy is useless here")


if __name__ == "__main__":
    main()
