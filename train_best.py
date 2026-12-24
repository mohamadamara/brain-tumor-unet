"""Train the improved model (see src/robust.py for what changed and why).

    python train_best.py --seed 1 --name best_s1      # -> checkpoints/best_s1.pt and runs/best_s1.csv
    python train_best.py --seed 1 --name gpu_s1 --device cuda    # train and validate on an NVIDIA GPU

The averaged weights of the LAST epoch are saved. The validation score is only printed, not used to pick
an epoch, so it stays an honest estimate.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.data import load_npz, patient_split
from src.metrics import DiceBCELoss
from src.model import UNet
from src.robust import EMA, augment, make_batch, neighbour_table, normalize_volumes, predict_probs, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lgg_128.npz")
    ap.add_argument("--name", default="best_s1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3, help="peak learning rate")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--context", type=int, default=3, help="slices seen at once (1 = only the slice itself)")
    ap.add_argument("--empty-keep", type=float, default=0.5,
                    help="share of tumor-free training slices used per epoch (a new random draw every epoch)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="where the model trains: cpu (default), cuda or cuda:N")
    ap.add_argument("--deterministic", action="store_true",
                    help="bit-reproducible training: deterministic kernels, no cuDNN autotuning (default off)")
    args = ap.parse_args()

    try:
        device = torch.device(args.device)
    except RuntimeError:
        ap.error(f"--device {args.device}: not a device name")
    if device.type not in ("cpu", "cuda"):
        ap.error(f"--device {args.device}: only cpu and cuda are supported")
    if device.type == "cuda" and not (torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()):
        ap.error(f"--device {args.device}: no such CUDA device is available")

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.deterministic:
        # cuBLAS reads this when its first handle is created, so it must be set before any CUDA work
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    rng, g = np.random.default_rng(args.seed), torch.Generator().manual_seed(args.seed)
    images, masks, patients = load_npz(Path(args.data))
    tr, va, _ = patient_split(patients, seed=args.split_seed)
    vol, table = normalize_volumes(images, patients), neighbour_table(patients, args.context)

    model = UNet(in_channels=3 * args.context, base=args.base).to(device, memory_format=torch.channels_last)
    ema, loss_fn = EMA(model), DiceBCELoss()
    has_tumor = masks[tr].any((1, 2))
    tumor_rows, empty_rows = tr[has_tumor], tr[~has_tumor]
    n_empty = round(len(empty_rows) * args.empty_keep)
    steps = (len(tumor_rows) + n_empty) // args.batch_size
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps * args.epochs, pct_start=0.15)
    Path("checkpoints").mkdir(exist_ok=True); Path("runs").mkdir(exist_ok=True)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); t0, total = time.time(), 0.0
        order = rng.permutation(np.concatenate([tumor_rows, rng.choice(empty_rows, n_empty, replace=False)]))
        for i in range(steps):
            idx = order[i * args.batch_size:(i + 1) * args.batch_size]
            x, y = augment(make_batch(vol, table, idx), torch.from_numpy(masks[idx]).float().unsqueeze(1), g)
            loss = loss_fn(model(x.flatten(1, 2).to(device, memory_format=torch.channels_last)), y.to(device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); ema.update(model)
            total += loss.item()
        r = report(predict_probs([ema.model], vol, table, va, tta=False) > 0.5, masks[va], patients[va])
        history.append({"epoch": epoch, "train_loss": round(total / steps, 4), "val_dice": round(r["dice"], 4),
                        "val_patient_dice": round(float(np.mean(list(r["patient_dice"].values()))), 4),
                        "val_slice_dice": round(r["slice_dice"], 4), "seconds": round(time.time() - t0)})
        print(args.name, history[-1], flush=True)
        weights = ema.model.state_dict()
        for key in weights:  # saved on the CPU, so the file loads on a machine without a GPU
            weights[key] = weights[key].cpu()
        torch.save({"model": weights, "pipeline": "robust", "base": args.base, "context": args.context,
                    "epoch": epoch, "epochs": args.epochs, "seed": args.seed, "split_seed": args.split_seed,
                    "val_dice": r["dice"],
                    "deterministic": args.deterministic}, f"checkpoints/{args.name}.pt")
        with open(f"runs/{args.name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)


if __name__ == "__main__":
    main()
