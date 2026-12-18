"""Step 3: score the best model on the held-out TEST patients and draw the predictions.

Usage:
    python predict.py
Output:
    runs/predictions.png  - MRI | true tumor | predicted tumor | overlay
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import BrainMRIDataset, load_npz, patient_split
from src.metrics import dice_score, per_slice_dice, pixel_accuracy
from src.model import UNet

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lgg_128.npz")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--n", type=int, default=6, help="how many tumor slices to draw")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = UNet(base=ckpt["base"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    images, masks, patients = load_npz(Path(args.data))
    _, _, te = patient_split(patients, seed=ckpt.get("split_seed", ckpt.get("seed", 42)))
    dl = DataLoader(BrainMRIDataset(images, masks, te), batch_size=32)

    with torch.no_grad():
        pred = torch.cat([(torch.sigmoid(model(x)) > 0.5) for x, _ in dl])
    true = torch.from_numpy(masks[te]).bool().unsqueeze(1)
    has_tumor = true.flatten(1).any(1)
    slice_dice = per_slice_dice(pred, true)

    print(f"TEST set: {len(np.unique(patients[te]))} unseen patients, {len(te)} slices")
    print(f"  Dice (all pixels pooled)    : {dice_score(pred, true):.3f}")
    print(f"  mean Dice on tumor slices   : {slice_dice[has_tumor].mean():.3f}")
    print(f"  pixel accuracy (misleading) : {pixel_accuracy(pred, true):.2%}")
    print(f"  'no tumor' baseline Dice    : {dice_score(torch.zeros_like(true), true):.3f}")

    # Draw tumor slices spread from worst to best so you see the honest picture.
    tumor_idx = torch.where(has_tumor)[0]
    order = tumor_idx[slice_dice[tumor_idx].argsort()]
    pick = order[np.linspace(0, len(order) - 1, min(args.n, len(order))).astype(int)]

    fig, axes = plt.subplots(len(pick), 4, figsize=(10, 2.6 * len(pick)))
    axes = np.atleast_2d(axes)
    for row, k in enumerate(pick):
        flair = images[te[k]][1]  # channel 1 = FLAIR, where these tumors show best
        t, p = true[k, 0].numpy(), pred[k, 0].numpy()
        overlay = np.stack([flair / 255.0] * 3, -1)
        overlay[t & ~p] = [0, 1, 0]   # green  = missed tumor
        overlay[p & ~t] = [1, 0, 0]   # red    = false alarm
        overlay[t & p] = [1, 1, 0]    # yellow = correctly found
        for a, (img, title) in zip(axes[row], [(flair, "MRI (FLAIR)"), (t, "true tumor"),
                                               (p, "predicted"), (overlay, f"Dice {slice_dice[k]:.2f}")]):
            a.imshow(img, cmap="gray" if img.ndim == 2 else None)
            a.set_title(title, fontsize=9)
            a.axis("off")
    fig.suptitle("yellow = correct   green = missed   red = false alarm", fontsize=10)
    fig.tight_layout()
    Path("runs").mkdir(exist_ok=True)
    fig.savefig("runs/predictions.png", dpi=110)
    print("Saved runs/predictions.png")


if __name__ == "__main__":
    main()
