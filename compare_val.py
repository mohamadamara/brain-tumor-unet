"""Compare candidate models on the VALIDATION patients only. The test patients are never loaded here.

    python compare_val.py checkpoints/best_s1.pt checkpoints/single_s1.pt
"""

import sys
from pathlib import Path

import numpy as np
import torch

from src.data import load_npz, patient_split
from src.model import UNet
from src.robust import load_models, neighbour_table, normalize_volumes, predict_probs, remove_small_blobs, report


def old_probs(path, images, idx):
    ck = torch.load(path, map_location="cpu")
    m = UNet(base=ck["base"]); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(m(torch.from_numpy(images[idx[i:i + 32]]).float() / 255))[:, 0].numpy()
                               for i in range(0, len(idx), 32)])


def main():
    images, masks, patients = load_npz(Path("data/lgg_128.npz"))
    _, va, _ = patient_split(patients, seed=42)
    images, true, pt = images[va], masks[va].astype(bool), patients[va]
    copies = {p for p in np.unique(pt) if (images[pt == p][:, 0] == images[pt == p][:, 1]).all()}
    vol, rows = normalize_volumes(images, pt), np.arange(len(pt))

    probs = {}
    if Path("checkpoints/best.pt").exists():
        probs["first model"] = old_probs("checkpoints/best.pt", images, rows)
    for path in sys.argv[1:]:
        (m,), (ck,) = load_models([path])
        table = neighbour_table(pt, ck["context"])
        probs[Path(path).stem] = predict_probs([m], vol, table, rows, tta=False)
        probs[Path(path).stem + " +flip"] = predict_probs([m], vol, table, rows, tta=True)
    flips = [v for k, v in probs.items() if k.endswith("+flip")]
    if len(flips) > 1:
        probs["average of all"] = np.mean(flips, axis=0)

    print(f"{'':24s} dice | mean patient | normal pts | FLAIR-only pts | prec  rec | missed false-alarm")
    for name, p in probs.items():
        for blob in (0, 20, 50, 100):
            if blob and name != list(probs)[-1]:
                continue
            r = report(remove_small_blobs(p > 0.5, pt, blob), true, pt)
            d = r["patient_dice"]
            print(f"{name + (f' blobs>={blob}' if blob else ''):24s} {r['dice']:.3f} | {np.mean(list(d.values())):.3f} | "
                  f"{np.mean([v for k, v in d.items() if k not in copies]):.3f} | {np.mean([d[k] for k in copies]):.3f} | "
                  f"{r['precision']:.2f} {r['recall']:.2f} | {r['missed']} {r['false_alarms']}")
    last = probs[list(probs)[-1]]
    print("threshold check:", {t: round(report(last > t, true, pt)["dice"], 3) for t in (0.3, 0.4, 0.5, 0.6, 0.7)})


if __name__ == "__main__":
    main()
