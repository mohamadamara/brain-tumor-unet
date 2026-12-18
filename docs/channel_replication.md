# Channel replication augmentation (experimental)

## Why

In this dataset, 6 of the 110 patients have three **identical** MRI channels (one sequence repeated three times). A model trained on the default pipeline relies on the three channels being different: on validation patients with identical channels it often found almost nothing (Dice 0.00 for the first training seed we tried), while the other patients scored about 0.82.

Replicating one randomly chosen channel into all three during training is a simple way to expose the model to that kind of input.

## What was added

| Option (`train.py`) | Meaning | Default |
|---|---|---|
| `--channel-repl-prob P` | Probability that a **training** slice gets one random channel copied into all three. The mask is never changed. | `0` (off) |
| `--split-seed N` | Seed for the patient split, separate from `--seed` (initialisation, shuffling, augmentation). | same as `--seed` |
| `--exclude-train-patients FILE` | Patient IDs (one per line) removed from **training only**, for hold-out experiments. | none |
| `--ckpt-dir DIR` | Where `best.pt` is saved. | `checkpoints` |
| `--deterministic` | Bit-reproducible training: deterministic kernels, cuDNN autotuning off. May be slower. | off |

With the defaults, training behaves as before, including its random number stream. `run_config.json` is written next to each run's history with the effective arguments, device, torch/CUDA versions, determinism settings and training time. Checkpoints now also store `split_seed`, `channel_repl_prob`, `deterministic` and a hash of the held-out patient IDs (no IDs), and `predict.py` uses `split_seed` to rebuild the same test split.

## Results

Experiments 1 to 3 below are the **original exploratory results**, produced with default (non-deterministic) GPU training and one seed per model. Experiment 4 repeats the hold-out comparison with five seeds in deterministic mode and supersedes experiment 3 for the hold-out question. Identical configurations differ between non-deterministic runs by up to about 0.3 pooled Dice on the identical-channel patients, so single-seed numbers should not be quoted.

All numbers are Dice, sensitivity, etc. at threshold 0.5 on one fixed patient split. Training: base 16, 128 x 128, 15 epochs, batch 16, learning rate 0.001. The test set was never evaluated.

**1. Replicating a channel at inference (baseline model, 9 validation patients with distinct channels).** Pooled Dice 0.809 with the real input, 0.000 / 0.698 / 0.181 when channel 0 / 1 / 2 was copied into all three. The model depends strongly on having different channels.

**2. Three training seeds, augmentation 0.20 vs. off, validation split fixed** (mean +/- SD over seeds):

| Group | Pooled Dice, baseline | Pooled Dice, augmented |
|---|---:|---:|
| 2 identical-channel validation patients | 0.404 +/- 0.350 | 0.798 +/- 0.029 |
| 9 other validation patients | 0.820 +/- 0.014 | 0.817 +/- 0.006 |

The augmented model was better on the identical-channel patients in all three seeds (paired differences +0.83, +0.14, +0.22). The baseline did not always fail completely (0.00, 0.63, 0.58), so the first seed overstated the gap. On the other nine patients there was no clear change (missed tumor slices 4.3 vs 6.7 on average, differences of both signs).

**3. Additional unseen identical-channel patients.** Two disjoint hold-out groups from the training cohort, each with 2 identical-channel and 9 other patients, excluded from training; one seed per model; the original validation set was used for checkpoint selection.

| Held-out patients | Pooled Dice, baseline | Pooled Dice, augmented |
|---|---:|---:|
| Group 1, 2 identical-channel | 0.158 | 0.330 |
| Group 2, 2 identical-channel | 0.001 | 0.463 |
| Group 1, 9 other | 0.784 | 0.807 |
| Group 2, 9 other | 0.833 | 0.861 |

Per patient, the augmentation improved 2 of the 4 identical-channel patients (to about 0.5 Dice) and left the other 2 near zero. The 18 other patients showed no consistent regression (mean per-patient Dice 0.680 -> 0.765, 11 of 18 improved).

**4. Multi-seed hold-out repeat, deterministic mode** (same two hold-out groups as experiment 3, so still exploratory and *not* independent confirmation). Training seeds 42 to 46, both variants, `--deterministic`, split seed 42, 15 epochs, everything else fixed; 20 trainings, about 48 minutes in total (78 to 207 s each) on an RTX 4060 laptop GPU. The SD is across the five training seeds with the patients fixed; it measures training variability, not variability between patient cohorts. Pooled Dice, mean +/- SD (paired difference = augmented - baseline, same seed):

| Held-out patients | Baseline | Augmented | Paired difference | Augmented better |
|---|---:|---:|---:|---:|
| G1, 2 identical-channel | 0.198 +/- 0.144 | 0.404 +/- 0.121 | +0.207 +/- 0.182 | 5/5 seeds |
| G2, 2 identical-channel | 0.460 +/- 0.331 | 0.751 +/- 0.060 | +0.291 +/- 0.297 | 5/5 seeds |
| G1, 9 other | 0.791 +/- 0.024 | 0.790 +/- 0.015 | -0.001 +/- 0.018 | 2/5 seeds |
| G2, 9 other | 0.875 +/- 0.030 | 0.874 +/- 0.011 | -0.001 +/- 0.023 | 3/5 seeds |

- Per patient (mean over seeds of per-patient pooled Dice): the 4 identical-channel patients 0.295 -> 0.539 (the augmented model was better for the mean in 5/5 seeds; per-seed gains +0.58, +0.16, +0.16, +0.29, +0.03); the 18 other patients 0.722 -> 0.745 (per-seed differences +0.04, +0.01, +0.01, -0.01, +0.06). All four identical-channel patients improved on average (+0.18, +0.24, +0.27, +0.29), but individual seeds still vary a lot (SD up to 0.33) and the gain per seed ranges from almost nothing to +0.68.
- Tumor-slice sensitivity on the identical-channel patients rose from 0.24 to 0.51 (G1) and from 0.64 to 0.86 (G2); on the other patients it changed by +0.015 and +0.03. Specificity on the identical-channel patients fell slightly (G1 0.956 -> 0.935, G2 0.994 -> 0.978). Missed tumor slices on the identical-channel patients fell from 27.2 to 17.8 (G1) and from 9.4 to 3.6 (G2), while false-alarm slices rose from 3.8 to 5.6 (G1) and from 0.2 to 0.8 (G2). On the other patients, false alarms were within the seed noise.
- No regression on the 18 distinct-channel patients was detectable (pooled Dice differences about 0 in both groups, tumor-slice Dice +0.00 and +0.03).
- The augmented model chose a late checkpoint (epoch 13 to 15) in 8 of 10 runs; the baseline's best epoch ranged from 4 to 15.
- The distinct-channel training-cohort patient that earlier analyses found missed by models is held out in G2 only. It is still poorly segmented there by both variants (baseline Dice 0.22, 0.00, 0.36, 0.00, 0.01; augmented 0.16, 0.00, 0.21, 0.00, 0.50 over the five seeds), so it is a separate failure (cause not investigated), not an identical-channel effect. G1 models were trained on this patient, so their results for it are not interpretable as unseen-patient performance.

## Limitations

- One patient split with 11 validation patients, only 6 identical-channel patients in the whole dataset (none in the test split), one seed per hold-out model in experiment 3 (five in experiment 4, which varies only the training seed on the same patients) and three for the validation comparison. No significance tests were run.
- The first two experiments use the same two identical-channel validation patients on which the problem was found. Checkpoint selection also uses that validation set.
- The improvement on the 9 other patients in experiment 3 may partly come from noisy checkpoint selection of the baseline (its best epochs were early), so we only claim "no consistent regression".
- In experiment 3, two of the four held-out identical-channel patients were not helped; in experiment 4 every one of them improved on average, but individual seeds still failed. A later check found no clear link between these failures and tumor size (median tumor areas of 80 to 930 pixels at 128 x 128), so the earlier small-tumor/low-contrast hypothesis is not supported for this group.
- **The sequence of the repeated channel is unknown.** The dataset provides no metadata saying which MRI sequence was repeated. In the repeated channel, tumors are brighter than the surrounding brain (tumor/brain intensity ratio 1.3 to 2.0 in all 6 patients). That resembles channel 1 of the other patients (median ratio 1.5; the dataset documentation lists channel 1 as FLAIR) and not channels 0 and 2 (about 0.85). This is circumstantial and does not establish that the repeated channel is FLAIR or any other sequence.
- Experiment 4 reuses the two hold-out groups of experiment 3 (22 patients, 4 of them identical-channel), so it measures training variability only. Deterministic mode makes a run exactly repeatable on one machine and software stack (verified on a 3-epoch repeat; the full 15-epoch runs were not repeated); it does not make results independent of the seed.
- Only four identical-channel patients were held out in total. Gains varied strongly between patients and seeds. No significance tests were run and no claim of clinical validity is made.
- This does not solve the problem: the identical-channel patients remain clearly worse than the rest.

## Reproduce

Prepare the 128 x 128 data first (`python prepare_data.py`), then:

```powershell
# one model with the augmentation, split seed fixed, training seed 43
python train.py --seed 43 --split-seed 42 --channel-repl-prob 0.2 --out runs_exp --ckpt-dir ckpt_exp

# the hold-out experiment (writes groups, trains 4 models sequentially, then evaluates the held-out groups)
# add `--seeds 42 43 44 45 46 --deterministic` to `run` and `evaluate` for the multi-seed, bit-reproducible version of
# experiment 4 (20 trainings, about 50 minutes; runs go to <variant>_<group>_s<seed>, `evaluate` also writes summary.json)
python -m experiments.channel_replication groups   --workdir data/experiments/chanrep
python -m experiments.channel_replication run      --workdir data/experiments/chanrep
python -m experiments.channel_replication evaluate --workdir data/experiments/chanrep
```

The experiment writes patient IDs into its work folder (`groups.json`, `*_exclude.txt`); keep it in an ignored directory such as `data/`. `evaluate` writes an anonymous summary and never prints IDs. `run` and `evaluate` accept `--epochs` and `--base` (for quick smoke tests). Evaluation refuses a checkpoint that was not trained with exactly the group held out, that used another split seed, or that carries no hold-out metadata. The default `run` step (4 trainings) takes about 6 minutes on an RTX 4060 laptop GPU. Without `--deterministic`, GPU training is not bit-for-bit reproducible and results differ from run to run, sometimes substantially for the identical-channel patients. With `--seeds`/`--deterministic`, `evaluate` additionally checks that each checkpoint records the expected training seed and determinism mode.
