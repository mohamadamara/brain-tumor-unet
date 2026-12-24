# Architecture ablation: do neighbouring slices help?

The improved model can see one slice (`--context 1`) or a slice together with the ones above and below (`--context 3`). The original comparison used one split with 11 validation patients. This study repeats it with five-fold, patient-level cross-validation and two training seeds.

**Result: the single-slice model scored higher than the neighbouring-slice model with both training seeds, on the same patients and folds.** The gain is small (about 0.02 mean Dice per patient). Nothing in the default models or training was changed.

## Method

- **Patients:** the 11 test patients of `patient_split(seed=42)` were removed first and were never scored. The other 99 (3,529 slices) were divided into five folds (20, 20, 20, 20, 19), balanced by sequence type and tumor volume.
- **Out of fold:** every patient is predicted once, by a model that did not train on that patient.
- **One difference between arms:** `--context 1` or `--context 3`. Both saw the same slices, order and augmented masks at every step (checked by hash).
- **Training:** 20 epochs, batch 16, base 16, AdamW, one-cycle learning rate with peak 0.002, half of the tumor-free slices per epoch, last-epoch EMA weights, `--deterministic`. No epoch selection, although `train_best.py` prints the held-out score.
- **Inference:** left/right flip average, threshold 0.5, 3D components under 20 voxels removed. Nothing was tuned.
- **Trainings:** 2 seeds x 2 arms x 5 folds = **20 completed runs**.
- **Ensemble (exploratory):** the two arms' probability maps averaged with equal weights. It was added after the seed-1 results were known.
- **Intervals:** 95% bootstrap over patients, on paired per-patient differences.

Settings and the seed-1 decision rule (a difference counts only if its interval excludes zero) were fixed before seed 1. The replication rule for seed 2 (context 1 minus context 3 above zero, interval excluding zero, on seed 2 alone) was fixed after seed 1 and before seed 2. Neither was registered publicly.

## Results

| Measure | Context 1, seed 1 | Context 1, seed 2 | Context 3, seed 1 | Context 3, seed 2 | Ensemble, seed 1 | Ensemble, seed 2 |
|---|---:|---:|---:|---:|---:|---:|
| **Mean Dice per patient** | **0.829** | **0.825** | 0.808 | 0.806 | 0.822 | 0.822 |
| Median patient | 0.862 | 0.868 | 0.852 | 0.864 | 0.867 | 0.865 |
| Worst patient | 0.394 | 0.361 | 0.289 | 0.190 | 0.352 | 0.380 |
| Patients under 0.5 (of 99) | 2 | 3 | 6 | 6 | 5 | 5 |
| Pooled Dice | 0.856 | 0.852 | 0.842 | 0.842 | 0.853 | 0.852 |
| Precision | 0.860 | 0.867 | 0.855 | 0.850 | 0.864 | 0.866 |
| Recall | 0.852 | 0.837 | 0.830 | 0.835 | 0.842 | 0.839 |
| False-positive pixels | 82,958 | 77,010 | 84,034 | 88,514 | 79,411 | 77,922 |
| False-negative pixels | 88,796 | 97,513 | 102,033 | 99,151 | 94,793 | 96,242 |
| False-alarm slices | 66 | 59 | 83 | 82 | 68 | 64 |
| End-slice Dice (per patient) | 0.495 | 0.481 | 0.454 | 0.456 | 0.477 | 0.481 |
| Small-slice Dice (per patient) | 0.406 | 0.425 | 0.386 | 0.389 | 0.398 | 0.416 |
| 3D tumors found (of 110) | 101 | 103 | 101 | 101 | 101 | 101 |

*End slices* are the first and last slice of each 3D tumor. *Small slices* have fewer than 100 tumor pixels.

### All 20 trainings

Mean Dice per held-out patient, and training time in seconds.

| Fold | Held-out patients | Steps | Seed 1, context 1 | Seed 1, context 3 | Seed 2, context 1 | Seed 2, context 3 |
|---:|---:|---:|---|---|---|---|
| 0 | 20 | 2,380 | 0.802 (209 s) | 0.783 (249 s) | 0.815 (205 s) | 0.790 (247 s) |
| 1 | 20 | 2,440 | 0.814 (286 s) | 0.809 (361 s) | 0.805 (205 s) | 0.777 (253 s) |
| 2 | 20 | 2,360 | 0.871 (304 s) | 0.858 (369 s) | 0.869 (198 s) | 0.867 (247 s) |
| 3 | 20 | 2,300 | 0.812 (299 s) | 0.775 (365 s) | 0.789 (197 s) | 0.775 (242 s) |
| 4 | 19 | 2,400 | 0.847 (313 s) | 0.815 (381 s) | 0.845 (200 s) | 0.824 (249 s) |

Context 1 is higher in every fold with both seeds. During seed 1 one run was stopped for low system memory; that run was discarded and trained again from scratch with the same settings.

### Paired differences in Dice per patient

| Contrast | Seed 1 | Seed 2 | Seeds averaged per patient |
|---|---|---|---|
| Context 1 - context 3 | +0.021 (+0.009 to +0.034) | +0.018 (+0.005 to +0.035) | +0.020 (+0.009 to +0.033) |
| Ensemble - context 1 | -0.007 (-0.017 to +0.001) | -0.002 (-0.010 to +0.004) | -0.005 (-0.012 to +0.002) |
| Ensemble - context 3 | +0.014 (+0.009 to +0.020) | +0.016 (+0.007 to +0.027) | +0.015 (+0.010 to +0.022) |

- **Context 1 above context 3:** met the decision rule with seed 1 and held with a second training seed. Seed 2 reuses the same patients and folds, so it is not an independent confirmation.
- **Ensemble:** higher than context 3, not higher than context 1.
- **End slices:** the context-1 advantage was +0.041 (+0.011 to +0.073) with seed 1 but +0.025 (-0.003 to +0.054) with seed 2, so it is less certain than the overall result.
- **Small slices:** no difference is supported.
- **False positives:** the ensemble had fewer than context 1 with seed 1 only.
- **Still weak:** end and small slices score about 0.4 to 0.5 in every model.

### Cost (one laptop: RTX 4060 Laptop 8 GB)

| | Context 1 | Context 3 | Ensemble |
|---|---:|---:|---:|
| Training, 5 folds, seed 1 / seed 2 (s) | 1,411 / 1,005 | 1,724 / 1,237 | both arms |
| Inference per slice (ms, flip on, batch 32) | 1.82 | 2.18 | 4.00 |

Peak GPU memory allocated in training was about 400 MiB. Inference is the median of 3 timings of the seed-1 models, measured outside the script below. Laptop power state affected training speed, so treat times as indicative.

## A negative result: oversampling end slices

Because end slices were the weakest, a small pilot drew them three times as often (2 seeds, the original 11 validation patients). Four criteria were fixed beforehand: end-slice Dice up in both seeds, mean gain of at least 0.03, pooled Dice down by at most 0.005, and at most 10% more false-positive pixels. **All four failed:** end-slice Dice changed by -0.024 (-0.084 to +0.030), pooled Dice fell by 0.009 and false-positive pixels rose by 30%. The pilot is too small to rule out a small effect, and it cannot separate "more end slices" from "fewer interior slices". Its code is not part of the repository.

## Reproduce

Needs the dataset (`python prepare_data.py`) and, realistically, a GPU.

```powershell
python -m experiments.cross_validation train --workdir data/experiments/cv --seeds 1 2 --device cuda
python -m experiments.cross_validation evaluate --workdir data/experiments/cv --seeds 1 2
```

- `train --dry-run` prepares the folds and lists pending runs without training. `--max-runs 1` trains one at a time.
- **After an interruption, run the same command again.** Completed runs are skipped; a half-finished run is renamed `interrupted_...` and trained again from scratch.
- Cached files are checked before use. `train` compares `dev.npz` and the folds with `--data`; `train` and `evaluate` refuse a changed cache, a changed fold list, or a completed run that does not match its fold, data or checkpoint. This guards against accidental changes, not against someone who rewrites the files and their hashes together.
- A work folder made before this check lacks the cache fingerprint: run `train --dry-run` with the original `--data` and settings once, then `evaluate`.
- The work folder holds patient IDs, scans and weights. Keep it under `data/`, which git ignores.
- `results.json` contains aggregate numbers only.
- The folds are rebuilt from the data and a fixed seed, so no patient list is needed. To confirm you have the same data, compare the fingerprint that `train` prints with `d1f1035f104be4785c6c9362665fcfe04f7cf71dfe00ea08c321e0a5a206dde2`, and the slices per fold (704, 633, 709, 791, 692).
- `evaluate --device cpu` scores GPU-trained checkpoints on a machine without a GPU.
- `results.json` also holds the per-fold means and the between-seed changes quoted above.
- `--deterministic` gives identical weights for identical seeds on the same machine and software (tested with short runs; full 20-epoch runs were not repeated). Other hardware or versions will give somewhat different numbers.

The published numbers come from Python 3.13.1, torch 2.9.1+cu128, numpy 2.5.5 and scipy 1.18.1 on Windows 11. The 20 runs were made with an earlier, machine-specific version of these scripts and the same `train_best.py`. `evaluate` in this repository was then run on the saved checkpoints: the folds and every value in the results table that the earlier scripts had reported were identical.

## Limitations

- **Two seeds.** The intervals cover which patients were sampled, not training randomness. A single patient's Dice moved by up to 0.31 between seeds.
- **One fold assignment.** Variation from the choice of folds was not measured.
- **Not an external test.** One public dataset, and the model settings were originally chosen on 11 of these 99 patients.
- **Not the released models.** This compares single models trained on about 80 patients. It does not test the two-model ensemble that `predict_best.py` scores, and says nothing about its test-set result.
- **One component only.** Normalisation, augmentation, EMA and the loss were not ablated.
- **128 x 128 slices and three-slice context only.** A 3D model or a longer context could behave differently.
- Not clinically validated.
