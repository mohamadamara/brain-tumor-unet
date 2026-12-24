"""Five-fold, patient-level cross-validation of the single-slice and neighbouring-slice models
(see docs/cross_validation.md).

The test patients of patient_split(seed=42) are removed first and are never scored. The rest are divided
into five folds; every patient is predicted once, by a model that did not train on it. Both arms
(--context 1 and --context 3 of train_best.py) see the same slices, order and augmented masks.

    python -m experiments.cross_validation train    --workdir data/experiments/cv --seeds 1 2 --device cuda
    python -m experiments.cross_validation evaluate --workdir data/experiments/cv --seeds 1 2

`train` skips completed runs, so after an interruption run the same command again.
The work folder holds patient IDs, scans and weights: keep it in an ignored folder such as data/.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

import train_best
from src.data import load_npz, patient_split, patients_fingerprint
from src.robust import load_models, neighbour_table, normalize_volumes, predict_probs, remove_small_blobs, report

SPLIT_SEED, FOLD_SEED, N_FOLDS = 42, 2026, 5
CONTEXTS = (1, 3)
THRESHOLD, MIN_BLOB_VOXELS, SMALL_SLICE_PIXELS = 0.5, 20, 100
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 5000, 0
CONNECTED = np.ones((3, 3, 3))


def check(ok, message):
    """Integrity check that also runs under `python -O`."""
    if not ok:
        sys.exit(f"integrity check failed: {message}")


def write_json(path, value):
    """Atomic: an interruption never leaves a truncated file behind."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)


def data_fingerprint(images, masks):
    """SHA-256 of the development scans and masks (not of any file or patient ID)."""
    return hashlib.sha256(np.ascontiguousarray(images).tobytes() + np.ascontiguousarray(masks).tobytes()).hexdigest()


def cache_fingerprint(images, masks, patients):
    """SHA-256 of everything cached in dev.npz, including shapes, types and which slice is whose."""
    h = hashlib.sha256()
    for a in (images, masks, patients):
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        sys.exit(f"integrity check failed: cannot read {path}: {error}")


def read_cache(path):
    try:
        with np.load(path, allow_pickle=False) as d:
            return d["images"], d["masks"], d["patients"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        sys.exit(f"integrity check failed: cannot read {path}: {error}")


def check_folds(folds, expected, patients):
    """Every development patient held out exactly once, in the folds the data itself gives."""
    held = [p for f in folds for p in f] if isinstance(folds, list) and all(isinstance(f, list) for f in folds) else []
    check(len(held) == len(set(held)) and set(held) == set(patients.tolist()),
          "fold membership: every development patient must be held out exactly once")
    check(folds == expected, "fold membership differs from the folds rebuilt from the data")


def load_workdir(workdir):
    """The cached development data and folds, verified against the manifest written by `train`."""
    spec = read_json(workdir / "folds.json")
    images, masks, patients = read_cache(workdir / "dev.npz")
    check("dev_sha256" in spec, f"{workdir / 'folds.json'} has no fingerprint of dev.npz; "
                                "run `train --dry-run` with the original --data and settings to record it")
    fingerprint = cache_fingerprint(images, masks, patients)
    check(fingerprint == spec["dev_sha256"], "dev.npz differs from the data it was prepared with")
    check_folds(spec.get("folds"), make_folds(images, masks, patients), patients)
    return images, masks, patients, spec["folds"], fingerprint


def load_run(run, context, seed, held, fingerprint):
    """The record of a completed run, verified against its fold, the data and its checkpoint."""
    meta = read_json(run / "run_meta.json")
    check(meta.get("heldout_sha256") == patients_fingerprint(held), f"{run}: trained on another split")
    # older records hold neither the seed nor the data fingerprint
    check((meta.get("context"), meta.get("seed", seed)) == (context, seed), f"{run}: record does not match the run")
    check(meta.get("dev_sha256", fingerprint) == fingerprint, f"{run}: trained on other development data")
    checkpoint = run / "checkpoints/model.pt"
    check(checkpoint.is_file() and meta.get("checkpoint_sha256") == hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
          f"{run}: checkpoint is missing or changed")
    return meta


def seed_variation(first, second):
    """How much each patient's Dice moved between two training seeds."""
    d = second - first
    return {"mean_absolute_change": float(np.abs(d).mean()), "largest_change": float(np.abs(d).max()),
            "change_in_mean": float(d.mean())}


def development_data(images, masks, patients):
    """Everything except the test patients; slice order is preserved."""
    test = patient_split(patients, seed=SPLIT_SEED)[2]
    keep = ~np.isin(patients, patients[test])
    return images[keep], masks[keep], patients[keep]


def make_folds(images, masks, patients):
    """Patient folds, balanced by sequence type and tumor volume. Depends only on the data and FOLD_SEED."""
    info = {}
    for p in np.unique(patients):
        v = images[patients == p]
        flair, post = (v[:, 0] == v[:, 1]).all(), (v[:, 2] == v[:, 1]).all()
        kind = "all_flair" if flair and post else "post_is_flair" if post else "distinct"
        info[p] = (kind, int(masks[patients == p].sum()))
    rng = np.random.default_rng(FOLD_SEED)
    folds, pointer = [[] for _ in range(N_FOLDS)], 0
    for kind in ("all_flair", "post_is_flair", "distinct"):
        ids = sorted((p for p in info if info[p][0] == kind), key=lambda p: info[p][1])
        for start in range(0, len(ids), N_FOLDS):  # each block of similar volumes is spread over different folds
            for p in rng.permutation(ids[start:start + N_FOLDS]):
                folds[pointer % N_FOLDS].append(str(p))
                pointer += 1
    return [sorted(f) for f in folds]


def end_slices(masks, patients):
    """True for the first and last slice of every 3D tumor."""
    end = np.zeros(len(patients), bool)
    for p in np.unique(patients):
        rows = np.where(patients == p)[0]
        lab, n = ndimage.label(masks[rows], structure=CONNECTED)
        for c in range(1, n + 1):
            z = np.where((lab == c).any((1, 2)))[0]
            end[rows[[z[0], z[-1]]]] = True
    return end


def paired(a, b):
    """Per-patient a - b (patients without a value in either are dropped) with a patient bootstrap interval."""
    d = a - b
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = d[rng.integers(0, len(d), (BOOTSTRAP_DRAWS, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci95": [float(x) for x in np.percentile(means, [2.5, 97.5])],
            "patients": len(d), "higher": int((d > 0).sum()), "lower": int((d < 0).sum())}


def score(prob, masks, patients):
    """-> (aggregate metrics, per-patient values) for one set of out-of-fold probabilities."""
    gt, ids = masks.astype(bool), np.unique(patients)
    pred = remove_small_blobs(prob > THRESHOLD, patients, MIN_BLOB_VOXELS)
    r = report(pred, gt, patients)
    area = gt.sum((1, 2))
    slice_dice = 2 * (pred & gt).sum((1, 2)) / np.maximum(pred.sum((1, 2)) + area, 1)

    def per_patient(sel):
        return np.array([slice_dice[sel & (patients == p)].mean() if (sel & (patients == p)).any() else np.nan
                         for p in ids])

    per = {"dice": np.array([r["patient_dice"][str(p)] for p in ids]), "end": per_patient(end_slices(gt, patients)),
           "small": per_patient((area > 0) & (area < SMALL_SLICE_PIXELS)),
           "false_positive_pixels": np.array([(pred & ~gt)[patients == p].sum() for p in ids], float)}
    found = total = 0
    for p in ids:
        lab, n = ndimage.label(gt[patients == p], structure=CONNECTED)
        total += n
        found += sum(bool(pred[patients == p][lab == c].any()) for c in range(1, n + 1))
    mean = lambda v: float(np.nanmean(v)) if not np.isnan(v).all() else None  # noqa: E731
    metrics = {"mean_patient_dice": float(per["dice"].mean()), "median_patient_dice": float(np.median(per["dice"])),
               "worst_patient_dice": float(per["dice"].min()), "patients_below_0.5": int((per["dice"] < 0.5).sum()),
               "pooled_dice": r["dice"], "precision": r["precision"], "recall": r["recall"],
               "false_positive_pixels": int((pred & ~gt).sum()), "false_negative_pixels": int((~pred & gt).sum()),
               "false_alarm_slices": r["false_alarms"], "end_slice_dice": mean(per["end"]),
               "small_slice_dice": mean(per["small"]), "tumors_3d_found": found, "tumors_3d": int(total)}
    return metrics, per


def prepare(data, workdir):
    """Builds the development data and folds from `data`, or verifies the cached ones against it."""
    images, masks, patients = development_data(*load_npz(data))
    folds = make_folds(images, masks, patients)
    fingerprint = cache_fingerprint(images, masks, patients)
    spec = {"folds": folds, "data_sha256": hashlib.sha256(Path(data).read_bytes()).hexdigest(), "dev_sha256": fingerprint}
    path, cache = workdir / "folds.json", workdir / "dev.npz"
    recorded = read_json(path) if path.exists() else None
    if recorded is not None:
        if recorded.get("data_sha256") != spec["data_sha256"]:
            sys.exit(f"{workdir} was prepared from different data")
        check_folds(recorded.get("folds"), folds, patients)
        check(recorded.get("dev_sha256", fingerprint) == fingerprint, "folds.json does not match dev.npz from this data")
    if recorded is not None and cache.exists():  # without a manifest, a cache is a leftover of an interrupted preparation
        check(cache_fingerprint(*read_cache(cache)) == fingerprint, "dev.npz differs from the data it was prepared with")
    workdir.mkdir(parents=True, exist_ok=True)
    if recorded is None or not cache.exists():
        with open(workdir / "dev.npz.tmp", "wb") as f:
            np.savez_compressed(f, images=images, masks=masks, patients=patients)
        os.replace(workdir / "dev.npz.tmp", cache)
    if recorded != spec:
        write_json(path, spec)
    print(f"development data: {len(patients)} slices, {len(np.unique(patients))} patients, "
          f"sha256 {data_fingerprint(images, masks)}")
    return folds


def train_one(args, run, context, seed, held):
    """One arm on one fold with the unchanged train_best.py; only its patient split is replaced."""
    used, stream = [], hashlib.sha256()
    original = train_best.patient_split, train_best.make_batch, train_best.augment

    def split(patients, val_frac=0.1, test_frac=0.1, seed=SPLIT_SEED):
        va = np.isin(patients, held)
        idx = np.arange(len(patients))
        return idx[~va], idx[va], idx[:0]  # train = the other folds, validation = this fold, no test set

    def make_batch(volumes, table, idx):
        used.append(np.array(idx))
        stream.update(np.asarray(idx).tobytes())
        return original[1](volumes, table, idx)

    def augment(x, y, g):
        x, y = original[2](x, y, g)
        stream.update(y.numpy().tobytes())
        return x, y

    _, _, patients, _, fingerprint = load_workdir(args.workdir)  # re-read: the files may have changed since
    argv, cwd = sys.argv, os.getcwd()
    cuda = torch.device(args.device).type == "cuda"
    run.mkdir(parents=True)
    try:
        train_best.patient_split, train_best.make_batch, train_best.augment = split, make_batch, augment
        os.chdir(run)
        sys.argv = ["train_best.py", "--data", str(args.workdir / "dev.npz"), "--name", "model", "--deterministic",
                    "--device", args.device, "--context", str(context), "--seed", str(seed),
                    "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--base", str(args.base),
                    "--lr", str(args.lr), "--empty-keep", str(args.empty_keep)]
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        train_best.main()
        seconds = time.time() - start
    finally:
        train_best.patient_split, train_best.make_batch, train_best.augment = original
        sys.argv = argv
        os.chdir(cwd)
    check(not np.isin(patients[np.concatenate(used)], held).any(), "a held-out patient was trained on")
    meta = {"context": context, "seed": seed, "seconds": round(seconds, 1),
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else 0,
            "steps": len(used), "batch_stream_sha256": stream.hexdigest(), "heldout_sha256": patients_fingerprint(held),
            "dev_sha256": fingerprint,
            "checkpoint_sha256": hashlib.sha256((run / "checkpoints/model.pt").read_bytes()).hexdigest(),
            "torch": torch.__version__}
    write_json(run / "run_meta.json", meta)  # written last: marks the run as complete


def cmd_train(args):
    folds = prepare(args.data, args.workdir)
    settings = {k: getattr(args, k) for k in ("epochs", "batch_size", "base", "lr", "empty_keep")}
    settings["device"] = torch.device(args.device).type
    path = args.workdir / "settings.json"
    completed = any(args.workdir.glob("seed*/ctx*_fold*/run_meta.json"))  # settings bind only once a run exists
    if completed and read_json(path) != settings:
        sys.exit(f"{args.workdir} holds runs made with other settings: {read_json(path)}")
    runs = [(seed, fold, context) for seed in args.seeds for fold in range(N_FOLDS) for context in CONTEXTS]
    run_dir = lambda seed, fold, context: args.workdir / f"seed{seed}" / f"ctx{context}_fold{fold}"  # noqa: E731
    pending = [r for r in runs if not (run_dir(*r) / "run_meta.json").exists()]
    fingerprint = load_workdir(args.workdir)[4]
    for seed, fold, context in runs:
        if (seed, fold, context) not in pending:
            load_run(run_dir(seed, fold, context), context, seed, folds[fold], fingerprint)
    print(f"{len(runs) - len(pending)} of {len(runs)} runs complete, {len(pending)} pending")
    if args.dry_run:
        return
    if pending[:args.max_runs]:
        write_json(path, settings)
    for seed, fold, context in pending[:args.max_runs]:
        run = run_dir(seed, fold, context)
        if run.exists():  # interrupted earlier: keep it under another name and start again
            run.rename(run.with_name(f"interrupted_{run.name}_{time.time_ns()}"))
        print(f"seed {seed}, fold {fold}, context {context}", flush=True)
        train_one(args, run, context, seed, folds[fold])


def cmd_evaluate(args):
    out = args.workdir / "results.json"
    if out.exists():
        sys.exit(f"{out} already exists")
    missing = [f"seed{s}/ctx{c}_fold{f}" for s in args.seeds for c in CONTEXTS for f in range(N_FOLDS)
               if not (args.workdir / f"seed{s}" / f"ctx{c}_fold{f}" / "run_meta.json").exists()]
    if missing:
        sys.exit(f"{len(missing)} run(s) not complete, run `train` first: {', '.join(missing)}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    settings = read_json(args.workdir / "settings.json")
    device = args.device or settings["device"]
    images, masks, patients, folds, fingerprint = load_workdir(args.workdir)
    volumes, rows = normalize_volumes(images, patients), np.arange(len(patients))

    ids = np.unique(patients)
    results = {"settings": settings, "patients": len(ids), "slices": len(patients),
               "development_data_sha256": data_fingerprint(images, masks), "fold_sizes": [len(f) for f in folds],
               "slices_per_fold": [int(np.isin(patients, f).sum()) for f in folds],
               "metrics": {}, "paired": {}, "seed_variation": {}, "training_seconds": {}}
    per = {}
    for seed in args.seeds:
        probs, streams = {}, {}
        for context in CONTEXTS:
            prob, seconds = np.full(masks.shape, np.nan, np.float32), 0.0
            table = neighbour_table(patients, context)
            for fold, held in enumerate(folds):
                run = args.workdir / f"seed{seed}" / f"ctx{context}_fold{fold}"
                meta = load_run(run, context, seed, held, fingerprint)
                (model,), (ck,) = load_models([run / "checkpoints/model.pt"])
                check((ck["context"], ck["seed"], ck["epoch"], ck["deterministic"]) == (context, seed, settings["epochs"], True),
                      f"{run}: checkpoint does not match the run")
                idx = rows[np.isin(patients, held)]
                prob[idx] = predict_probs([model.to(device)], volumes, table, idx, tta=True)
                streams.setdefault(fold, set()).add((meta["batch_stream_sha256"], meta["steps"]))
                seconds += meta["seconds"]
            check(not np.isnan(prob).any(), "a slice was not predicted")
            probs[f"context_{context}"] = prob
            results["training_seconds"].setdefault(str(seed), {})[f"context_{context}"] = round(seconds, 1)
        check(all(len(s) == 1 for s in streams.values()), "the two arms did not train on identical batches")
        probs["ensemble"] = (probs["context_1"] + probs["context_3"]) / 2  # equal weights, exploratory
        for arm, prob in probs.items():
            metrics, per[seed, arm] = score(prob, masks, patients)
            metrics["mean_patient_dice_ci95"] = paired(per[seed, arm]["dice"], np.zeros(len(per[seed, arm]["dice"])))["ci95"]
            metrics["mean_patient_dice_by_fold"] = [float(per[seed, arm]["dice"][np.isin(ids, f)].mean()) for f in folds]
            results["metrics"].setdefault(str(seed), {})[arm] = metrics

    for a, b in (("context_1", "context_3"), ("ensemble", "context_1"), ("ensemble", "context_3")):
        for key in ("dice", "end", "small", "false_positive_pixels"):
            entry = results["paired"].setdefault(f"{a}-{b}", {}).setdefault(key, {})
            for seed in args.seeds:
                if not np.isnan(per[seed, a][key] - per[seed, b][key]).all():
                    entry[str(seed)] = paired(per[seed, a][key], per[seed, b][key])
            if len(args.seeds) > 1 and entry:  # each patient's values averaged over the seeds first
                mean = lambda arm: np.mean([per[s, arm][key] for s in args.seeds], axis=0)  # noqa: E731
                entry["average"] = paired(mean(a), mean(b))
    if len(args.seeds) == 2:
        for arm in results["metrics"][str(args.seeds[0])]:
            results["seed_variation"][arm] = seed_variation(*(per[s, arm]["dice"] for s in args.seeds))
    write_json(out, results)
    for seed, arms in results["metrics"].items():
        for arm, m in arms.items():
            print(f"seed {seed} {arm:10s} mean patient Dice {m['mean_patient_dice']:.3f}  pooled {m['pooled_dice']:.3f}")
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--workdir", type=Path, required=True)
        p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
        if name == "evaluate":
            p.add_argument("--device", help="default: the device type used for training")
        else:
            p.add_argument("--data", type=Path, default=Path("data/lgg_128.npz"))
            p.add_argument("--device", default="cpu")
            p.add_argument("--epochs", type=int, default=20)
            p.add_argument("--batch-size", type=int, default=16)
            p.add_argument("--base", type=int, default=16)
            p.add_argument("--lr", type=float, default=2e-3)
            p.add_argument("--empty-keep", type=float, default=0.5)
            p.add_argument("--max-runs", type=int, help="train at most this many pending runs, then stop")
            p.add_argument("--dry-run", action="store_true", help="prepare the folds and list what is pending")
    args = ap.parse_args(argv)
    args.workdir = args.workdir.resolve()
    args.seeds = list(dict.fromkeys(args.seeds))  # a repeated seed would retrain a completed run
    if args.command == "train":
        args.data = args.data.resolve()
        cmd_train(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
