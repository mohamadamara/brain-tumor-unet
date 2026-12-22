"""Score the improved model on the held-out TEST patients, next to the first model.

    python predict_best.py        # -> runs/test_results.json and runs/predictions_best.png

The settings below were fixed on the validation patients before the test set was scored.
"""

import json
from pathlib import Path

import numpy as np

from compare_val import old_probs
from src.data import load_npz, patient_split
from src.robust import load_models, neighbour_table, normalize_volumes, predict_probs, remove_small_blobs, report

MODELS = ["checkpoints/best_s1.pt", "checkpoints/single_s1.pt"]
THRESHOLD, MIN_BLOB = 0.5, 20


def segment(images, patients, paths=MODELS):
    """Final tumor masks (N, H, W) for raw uint8 slices, grouped by patient and in slice order."""
    vol, rows = normalize_volumes(images, patients), np.arange(len(patients))
    models, cks = load_models(paths)
    p = np.mean([predict_probs([m], vol, neighbour_table(patients, c["context"]), rows) for m, c in zip(models, cks)], axis=0)
    return remove_small_blobs(p > THRESHOLD, patients, MIN_BLOB)


def show(name, r):
    n_t, n_h = r["caught"] + r["missed"], r["cleared"] + r["false_alarms"]
    d = list(r["patient_dice"].values())
    print(f"{name:12s} Dice {r['dice']:.3f} | per patient mean {np.mean(d):.3f} worst {min(d):.3f} | tumor slices {r['slice_dice']:.3f} | "
          f"prec {r['precision']:.2f} rec {r['recall']:.2f} | right {(r['caught'] + r['cleared']) / (n_t + n_h):.2%} "
          f"caught {r['caught']}/{n_t} cleared {r['cleared']}/{n_h}")


def main():
    import matplotlib
    matplotlib.use("Agg")  # only when run as a script: importing this file must not switch off notebook charts
    import matplotlib.pyplot as plt

    images, masks, patients = load_npz(Path("data/lgg_128.npz"))
    _, _, te = patient_split(patients, seed=42)
    images, true, pt = images[te], masks[te].astype(bool), patients[te]
    new = segment(images, pt)
    results, preds = {"improved": report(new, true, pt)}, {"improved": new}
    if Path("checkpoints/best.pt").exists():
        preds["first"] = old_probs("checkpoints/best.pt", images, np.arange(len(pt))) > 0.5
        results["first"] = report(preds["first"], true, pt)
    for k, r in results.items():
        show(k, r)
        area = true[true.any((1, 2)) & ~preds[k].any((1, 2))].sum((1, 2))
        print(f"{'':12s} tumor area (pixels) of its missed slices: {sorted(area.tolist())}")
        fa = preds[k][~true.any((1, 2)) & preds[k].any((1, 2))].sum((1, 2))
        print(f"{'':12s} size (pixels) of its false alarms: {sorted(fa.tolist())}")
    print("median tumor area over all tumor slices:", int(np.median(true[true.any((1, 2))].sum((1, 2)))))

    if "first" in results:
        a, b = (np.array(list(results[k]["patient_dice"].values())) for k in ("first", "improved"))
        print("per patient first -> improved:", " ".join(f"{x:.2f}->{y:.2f}" for x, y in zip(a, b)))
        rng = np.random.default_rng(0); P = np.unique(pt)
        stat = {k: [(2 * (preds[k][pt == p] & true[pt == p]).sum(), preds[k][pt == p].sum() + true[pt == p].sum()) for p in P] for k in preds}
        s1, s2 = np.array(stat["first"], float), np.array(stat["improved"], float)
        draws = rng.integers(0, len(P), (5000, len(P)))
        f = lambda s: s[draws, 0].sum(1) / s[draws, 1].sum(1)  # noqa: E731
        ci = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist()  # noqa: E731
        results["bootstrap_95ci_over_patients"] = {"improved": ci(f(s2)), "gain": ci(f(s2) - f(s1))}
        print("95% range over patients:", results["bootstrap_95ci_over_patients"])

    for r in results.values():  # keep patient IDs out of the saved file
        if "patient_dice" in r:
            r["patient_dice"] = sorted(round(v, 3) for v in r["patient_dice"].values())
    Path("runs/test_results.json").write_text(json.dumps(results, indent=1))

    has = np.where(true.any((1, 2)))[0]
    sd = np.array([2 * (new[i] & true[i]).sum() / (new[i].sum() + true[i].sum()) for i in has])
    pick = has[np.argsort(sd)][np.linspace(0, len(has) - 1, 6).astype(int)]
    cols = [k for k in ("first", "improved") if k in preds]
    fig, ax = plt.subplots(len(cols), 6, figsize=(15, 3 * len(cols)), squeeze=False, layout="constrained")
    for row, k in enumerate(cols):
        for c, i in enumerate(pick):
            t, p = true[i], preds[k][i]
            o = np.stack([images[i, 1] / 255.0] * 3, -1); o[t & ~p] = [0, 1, 0]; o[p & ~t] = [1, 0, 0]; o[t & p] = [1, 1, 0]
            ax[row, c].imshow(o); ax[row, c].axis("off")
            ax[row, c].set_title(f"{k}: Dice {2 * (t & p).sum() / (t.sum() + p.sum()):.2f}", fontsize=10)
    fig.suptitle("Same test slices, both models    yellow = found   green = missed   red = false alarm")
    fig.savefig("runs/predictions_best.png", dpi=100)


if __name__ == "__main__":
    main()
