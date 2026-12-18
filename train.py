"""Step 2: train the U-Net and score it with Dice.

Usage:
    python train.py                    # default: 15 epochs at 128x128
    python train.py --epochs 3         # quick smoke test
    python train.py --base 32 --epochs 40   # bigger model, longer run (GPU recommended)
    python train.py --deterministic    # bit-reproducible training (same seed -> same result on the same machine)
    python train.py --channel-repl-prob 0.2 # experimental channel-replication augmentation (see docs/)
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib
import torch
from torch.utils.data import DataLoader

from src.data import BrainMRIDataset, exclude_patients, load_npz, patient_split, patients_fingerprint
from src.metrics import DiceBCELoss, dice_score, per_slice_dice, pixel_accuracy
from src.model import UNet

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        p = (torch.sigmoid(model(x.to(device))) > threshold).cpu()
        preds.append(p)
        trues.append(y.bool())
    pred, true = torch.cat(preds), torch.cat(trues)
    has_tumor = true.flatten(1).any(1)
    return {
        "dice": dice_score(pred, true),
        "dice_tumor_slices": float(per_slice_dice(pred[has_tumor], true[has_tumor]).mean()),
        "accuracy": pixel_accuracy(pred, true),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lgg_128.npz")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16, help="U-Net width (16 = CPU friendly)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42, help="training seed (init, shuffling, augmentation)")
    ap.add_argument("--split-seed", type=int, default=None, help="patient split seed (default: same as --seed)")
    ap.add_argument("--channel-repl-prob", type=float, default=0.0,
                    help="experimental: chance of copying one random channel into all 3 (training only; 0 = off)")
    ap.add_argument("--exclude-train-patients", default=None,
                    help="text file, one patient ID per line, removed from TRAINING only (hold-out experiments)")
    ap.add_argument("--deterministic", action="store_true",
                    help="bit-reproducible training: deterministic kernels, no cuDNN autotuning (default off)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    args = ap.parse_args()

    if args.deterministic:
        # cuBLAS reads this when its first handle is created, so it must be set before any CUDA work
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.time()
    run_config = {"args": vars(args), "device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda,
                  "deterministic": args.deterministic,
                  "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    (out / "run_config.json").write_text(json.dumps(run_config, indent=1))

    images, masks, patients = load_npz(Path(args.data))
    split_seed = args.seed if args.split_seed is None else args.split_seed
    tr, va, te = patient_split(patients, seed=split_seed)
    excluded_fp = None
    if args.exclude_train_patients:
        ids = Path(args.exclude_train_patients).read_text().split()
        tr = exclude_patients(tr, patients, ids)
        excluded_fp = patients_fingerprint(ids)
        print(f"held {len(ids)} patients out of training")
    print(f"device: {device}")
    print(f"split by patient -> train {len(tr)} slices | val {len(va)} | test {len(te)}")

    # separate generator: the replication draws never disturb the other augmentations' random stream
    repl_gen = torch.Generator().manual_seed(args.seed) if args.channel_repl_prob > 0 else None
    train_ds = BrainMRIDataset(images, masks, tr, augment=True,
                               channel_repl_prob=args.channel_repl_prob, generator=repl_gen)
    train_dl = DataLoader(train_ds,
                          batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(BrainMRIDataset(images, masks, va), batch_size=32, num_workers=args.workers)

    # ---- The lesson: the "always no tumor" model ----
    val_true = torch.from_numpy(masks[va]).bool()
    lazy = torch.zeros_like(val_true)
    print("\n'Always predict NO tumor' baseline on validation set:")
    print(f"  pixel accuracy = {pixel_accuracy(lazy, val_true):.2%}   <- looks amazing")
    print(f"  Dice           = {dice_score(lazy, val_true):.3f}     <- the truth: it finds nothing\n")

    model = UNet(in_channels=3, out_channels=1, base=args.base).to(device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")
    loss_fn = DiceBCELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            n += len(x)
        sched.step()

        m = evaluate(model, val_dl, device)
        row = {"epoch": epoch, "train_loss": total / n, **m, "seconds": time.time() - t0}
        history.append(row)
        flag = ""
        if m["dice"] > best:
            best = m["dice"]
            torch.save({"model": model.state_dict(), "base": args.base, "epoch": epoch,
                        "val_dice": best, "seed": args.seed, "split_seed": split_seed,
                        "channel_repl_prob": args.channel_repl_prob, "deterministic": args.deterministic,
                        "excluded_train_patients_sha256": excluded_fp}, ckpt_dir / "best.pt")
            flag = "  * saved best"
        print(f"epoch {epoch:2d}/{args.epochs} | loss {row['train_loss']:.4f} | "
              f"val Dice {m['dice']:.3f} | Dice on tumor slices {m['dice_tumor_slices']:.3f} | "
              f"acc {m['accuracy']:.2%} | {row['seconds']:.0f}s{flag}")

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)

    run_config.update(total_seconds=round(time.time() - run_start, 1), best_val_dice=best,
                      best_epoch=max(history, key=lambda h: h["dice"])["epoch"])
    (out / "run_config.json").write_text(json.dumps(run_config, indent=1))

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o")
    ax[0].set(title="Training loss (BCE + Dice)", xlabel="epoch")
    ax[1].plot(ep, [h["dice"] for h in history], marker="o", label="val Dice")
    ax[1].plot(ep, [h["accuracy"] for h in history], marker="o", label="val pixel accuracy")
    ax[1].axhline(0, color="gray", ls="--", label="'no tumor' baseline Dice")
    ax[1].set(title="Dice vs accuracy", xlabel="epoch", ylim=(-0.02, 1.02))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)
    print(f"\nBest val Dice: {best:.3f}  ->  {ckpt_dir / 'best.pt'}")
    print(f"Curves: {out / 'curves.png'}   Next: python predict.py")


if __name__ == "__main__":
    main()
