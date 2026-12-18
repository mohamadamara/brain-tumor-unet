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

With the defaults, training behaves as before, including its random number stream. Checkpoints now also store `split_seed`, `channel_repl_prob` and a hash of the held-out patient IDs (no IDs), and `predict.py` uses `split_seed` to rebuild the same test split.

## Results (exploratory)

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

## Limitations

- One patient split with 11 validation patients, only 6 identical-channel patients in the whole dataset (none in the test split), one seed per hold-out model and three for the validation comparison. No significance tests were run.
- The first two experiments use the same two identical-channel validation patients on which the problem was found. Checkpoint selection also uses that validation set.
- The improvement on the 9 other patients in experiment 3 may partly come from noisy checkpoint selection of the baseline (its best epochs were early), so we only claim "no consistent regression".
- Two of the four held-out identical-channel patients were not helped. Small tumors and low tumor contrast coincide with these failures, but with 4 patients this is only a hypothesis.
- **The sequence of the repeated channel is unknown.** The dataset provides no metadata saying which MRI sequence was repeated. In the repeated channel, tumors are brighter than the surrounding brain (tumor/brain intensity ratio 1.3 to 2.0 in all 6 patients). That resembles channel 1 of the other patients (median ratio 1.5; the dataset documentation lists channel 1 as FLAIR) and not channels 0 and 2 (about 0.85). This is circumstantial and does not establish that the repeated channel is FLAIR or any other sequence.
- This does not solve the problem: the identical-channel patients remain clearly worse than the rest.

## Reproduce

Prepare the 128 x 128 data first (`python prepare_data.py`), then:

```powershell
# one model with the augmentation, split seed fixed, training seed 43
python train.py --seed 43 --split-seed 42 --channel-repl-prob 0.2 --out runs_exp --ckpt-dir ckpt_exp

# the hold-out experiment (writes groups, trains 4 models sequentially, then evaluates the held-out groups)
python -m experiments.channel_replication groups   --workdir data/experiments/chanrep
python -m experiments.channel_replication run      --workdir data/experiments/chanrep
python -m experiments.channel_replication evaluate --workdir data/experiments/chanrep
```

The experiment writes patient IDs into its work folder (`groups.json`, `*_exclude.txt`); keep it in an ignored directory such as `data/`. `evaluate` writes an anonymous summary and never prints IDs. `run` and `evaluate` accept `--epochs` and `--base` (for quick smoke tests). Evaluation refuses a checkpoint that was not trained with exactly the group held out, that used another split seed, or that carries no hold-out metadata. The `run` step takes about 10 minutes on an RTX 4060 laptop GPU. Results will differ slightly from the numbers above because GPU training is not bit-for-bit reproducible.
