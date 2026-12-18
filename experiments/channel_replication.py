"""Hold-out experiment for the channel-replication augmentation (see docs/channel_replication.md).

Some patients in the dataset have three identical MRI channels. This script builds two disjoint
hold-out groups from the TRAINING patients (2 identical-channel + 9 other patients each), trains a
baseline and an augmented model per group with that group excluded from training, and compares
both models on the held-out group. The original validation set is only used for checkpoint
selection and the test patients are never evaluated.

    python -m experiments.channel_replication groups   --data data/lgg_128.npz --workdir data/experiments/chanrep
    python -m experiments.channel_replication run      --data data/lgg_128.npz --workdir data/experiments/chanrep
    python -m experiments.channel_replication evaluate --data data/lgg_128.npz --workdir data/experiments/chanrep

Multi-seed, bit-reproducible variant (run/evaluate must be given the same --seeds and --deterministic):

    python -m experiments.channel_replication run      --workdir W --seeds 42 43 44 45 46 --deterministic
    python -m experiments.channel_replication evaluate --workdir W --seeds 42 43 44 45 46 --deterministic

Patient IDs are written only under --workdir (keep it in an ignored folder) and are never printed.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from src.data import load_npz, patient_split, patients_fingerprint
from src.metrics import dice_score, per_slice_dice
from src.model import UNet

GROUP_SEED = 20260101  # fixed in advance, so the groups are reproducible
SPLIT_SEED = 42
TRAIN_SEED = 42
REPL_PROB = 0.20
VARIANTS = {"baseline": 0.0, "augmented": REPL_PROB}


def identical_channel_patients(images: np.ndarray, patients: np.ndarray) -> list:
    """Patients whose every slice has identical channels (one sequence repeated three times)."""
    same = (images[:, 0] == images[:, 1]).all((1, 2)) & (images[:, 1] == images[:, 2]).all((1, 2))
    return sorted(p for p in np.unique(patients) if same[patients == p].all())


def make_groups(train_patients, identical, seed=GROUP_SEED, n_identical=2, n_other=9, n_groups=2):
    """Disjoint groups of `n_identical` identical-channel and `n_other` other TRAINING patients."""
    identical = sorted(set(identical) & set(train_patients))
    other = sorted(set(train_patients) - set(identical))
    if len(identical) < n_identical * n_groups or len(other) < n_other * n_groups:
        raise ValueError("not enough training patients for the requested groups")
    rng = np.random.default_rng(seed)
    ident, oth = list(rng.permutation(identical)), list(rng.permutation(other))
    groups = {}
    for g in range(n_groups):
        groups[f"G{g + 1}"] = dict(identical=sorted(ident[g * n_identical:(g + 1) * n_identical]),
                                   other=sorted(oth[g * n_other:(g + 1) * n_other]))
    return groups


def cmd_groups(args):
    images, masks, patients = load_npz(Path(args.data))
    tr, va, te = patient_split(patients, seed=SPLIT_SEED)
    groups = make_groups(sorted(set(patients[tr])), identical_channel_patients(images, patients))
    allp = [p for g in groups.values() for p in g["identical"] + g["other"]]
    assert len(allp) == len(set(allp)) and not set(allp) & (set(patients[va]) | set(patients[te]))
    work = Path(args.workdir); work.mkdir(parents=True, exist_ok=True)
    (work / "groups.json").write_text(json.dumps(groups, indent=1))
    for name, g in groups.items():
        (work / f"{name}_exclude.txt").write_text("\n".join(g["identical"] + g["other"]))
    print(f"wrote {len(groups)} disjoint groups to {work} ({len(allp)} patients, none in validation or test)")


def run_dir(work, variant, name, seed, explicit_seeds):
    """Without --seeds the layout is `<variant>_<group>`; with --seeds it is `<variant>_<group>_s<seed>`."""
    return work / (f"{variant}_{name}_s{seed}" if explicit_seeds else f"{variant}_{name}")


def cmd_run(args):
    work = Path(args.workdir)
    seeds = args.seeds or [TRAIN_SEED]
    for seed in seeds:
        for name in json.loads((work / "groups.json").read_text()):
            for variant, prob in VARIANTS.items():
                run = run_dir(work, variant, name, seed, args.seeds is not None)
                cmd = [sys.executable, "train.py", "--data", args.data, "--epochs", str(args.epochs), "--base", str(args.base),
                       "--seed", str(seed), "--split-seed", str(SPLIT_SEED),
                       "--channel-repl-prob", str(prob), "--exclude-train-patients", str(work / f"{name}_exclude.txt"),
                       "--out", str(run / "runs"), "--ckpt-dir", str(run / "checkpoints")]
                if args.deterministic:
                    cmd.append("--deterministic")
                print("running:", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)


def _scores(pred, true):
    has = true.flatten(1).any(1)
    detected = pred.flatten(1).any(1)
    return dict(slices=len(true), tumor_slices=int(has.sum()), pooled_dice=dice_score(pred, true),
                tumor_slice_dice=float(per_slice_dice(pred[has], true[has]).mean()) if has.any() else None,
                missed_tumor_slices=int((~detected & has).sum()), false_alarm_slices=int((detected & ~has).sum()),
                sensitivity=float((detected & has).sum() / max(int(has.sum()), 1)),
                specificity=float((~detected & ~has).sum() / max(int((~has).sum()), 1)))


def check_checkpoint(ck, group_patients, variant, seed=None, deterministic=None):
    """Refuse to evaluate a checkpoint unless it was trained with exactly this group held out.

    If `seed` / `deterministic` are given, the checkpoint must also record exactly that training seed / mode."""
    if ck.get("excluded_train_patients_sha256") is None or "split_seed" not in ck:
        raise ValueError("checkpoint has no hold-out metadata (older or non-experiment checkpoint); refusing to evaluate")
    if ck["split_seed"] != SPLIT_SEED:
        raise ValueError(f"checkpoint used split seed {ck['split_seed']}, expected {SPLIT_SEED}")
    if ck["excluded_train_patients_sha256"] != patients_fingerprint(group_patients):
        raise ValueError("checkpoint was not trained with this hold-out group excluded; refusing to evaluate")
    if ck.get("channel_repl_prob") != VARIANTS[variant]:
        raise ValueError(f"checkpoint augmentation probability does not match the '{variant}' variant")
    if seed is not None and ck.get("seed") != seed:
        raise ValueError(f"checkpoint training seed {ck.get('seed')} does not match the expected seed {seed}")
    if deterministic is not None and bool(ck.get("deterministic", False)) != deterministic:
        raise ValueError(f"checkpoint deterministic={bool(ck.get('deterministic', False))}, expected {deterministic}")


@torch.no_grad()
def _predict(ck, images):
    model = UNet(base=ck["base"]); model.load_state_dict(ck["model"]); model.eval()
    out = [(torch.sigmoid(model(torch.from_numpy(images[i:i + 32]).float() / 255)) > 0.5)
           for i in range(0, len(images), 32)]
    return torch.cat(out)


SUMMARY_METRICS = ("pooled_dice", "tumor_slice_dice", "sensitivity", "specificity", "missed_tumor_slices", "false_alarm_slices")


def summarize(result, groups, seeds):
    """Mean/SD over training seeds per variant and the paired (augmented - baseline) difference per seed.

    The SD measures training variability on fixed patients, not variability between patient cohorts."""
    def ms(v):
        v = [x for x in v if x is not None]
        return dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None) if v else None
    out = {}
    for name in groups:
        for grp in ("all", "identical", "other"):
            for m in SUMMARY_METRICS:
                base = [result[f"{name}_baseline_s{sd}"][grp][m] for sd in seeds]
                aug = [result[f"{name}_augmented_s{sd}"][grp][m] for sd in seeds]
                diff = [a - b if a is not None and b is not None else None for a, b in zip(aug, base)]
                out[f"{name}/{grp}/{m}"] = dict(baseline=ms(base), augmented=ms(aug), paired_diff=ms(diff),
                                                 seeds_augmented_better=int(sum(d is not None and d > 0 for d in diff)), n_seeds=len(seeds))
    return out


def cmd_evaluate(args):
    images, masks, patients = load_npz(Path(args.data))
    work = Path(args.workdir)
    groups = json.loads((work / "groups.json").read_text())
    _, va, te = patient_split(patients, seed=SPLIT_SEED)
    seeds = args.seeds or [TRAIN_SEED]
    result = {}
    for name, g in groups.items():
        members = g["identical"] + g["other"]
        if set(members) & (set(patients[va]) | set(patients[te])):
            raise ValueError(f"group {name} overlaps the validation or test patients")
        idx = np.where(np.isin(patients, members))[0]
        true = torch.from_numpy(masks[idx]).bool().unsqueeze(1)
        ident = np.isin(patients[idx], g["identical"])
        for seed in seeds:
            for variant in VARIANTS:
                run = run_dir(work, variant, name, seed, args.seeds is not None)
                ck = torch.load(run / "checkpoints" / "best.pt", map_location="cpu")
                check_checkpoint(ck, members, variant, seed=seed, deterministic=args.deterministic)
                pred = _predict(ck, images[idx])
                per_patient = [dice_score(pred[patients[idx] == p], true[patients[idx] == p]) for p in members]
                key = f"{name}_{variant}" + (f"_s{seed}" if args.seeds is not None else "")
                result[key] = dict(all=_scores(pred, true), identical=_scores(pred[ident], true[ident]),
                                   other=_scores(pred[~ident], true[~ident]),
                                   per_patient_dice_identical_first=[round(d, 3) for d in per_patient],
                                   best_epoch=ck["epoch"], val_dice_at_selection=round(ck["val_dice"], 4), seed=seed,
                                   deterministic=bool(ck.get("deterministic", False)))
                cfg = run / "runs" / "run_config.json"
                if cfg.exists():
                    result[key]["training_seconds"] = json.loads(cfg.read_text()).get("total_seconds")
    (work / "holdout_results.json").write_text(json.dumps(result, indent=1))  # anonymous: no patient IDs
    for k, v in result.items():
        print(k, {grp: {m: (round(x, 3) if isinstance(x, float) else x) for m, x in v[grp].items() if m in ("pooled_dice", "tumor_slice_dice", "sensitivity", "specificity")}
                  for grp in ("all", "identical", "other")})
    if args.seeds is not None:
        (work / "summary.json").write_text(json.dumps(summarize(result, groups, seeds), indent=1))
        print(f"wrote {work / 'summary.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["groups", "run", "evaluate"])
    ap.add_argument("--data", default="data/lgg_128.npz")
    ap.add_argument("--workdir", default="data/experiments/chanrep")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="training seeds (default: 42 only, original run layout); `run` and `evaluate` need the same list")
    ap.add_argument("--deterministic", action="store_true",
                    help="`run`: train with --deterministic; `evaluate`: require checkpoints trained that way")
    ap.add_argument("--epochs", type=int, default=15, help="`run` only")
    ap.add_argument("--base", type=int, default=16, help="U-Net width, `run` only")
    args = ap.parse_args()
    {"groups": cmd_groups, "run": cmd_run, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
