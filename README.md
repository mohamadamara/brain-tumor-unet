# Brain tumor detector: U-Net scored with Dice

A U-Net that outlines brain tumors in MRI scans, pixel by pixel, trained with PyTorch on a laptop CPU.

![The same six test slices outlined by the first and the improved model](docs/results.png)

**Write-up:** https://claude.ai/artifact/HQMMoc1Svk5jmGXbHUyhNN

## Results

Test set: 400 scans from 11 patients the models never saw. The improved model's settings were chosen on the validation patients, then scored on the test set.

| Metric | Improved model | First model | "Always no tumor" |
|---|---:|---:|---:|
| Dice (all test pixels pooled) | **0.894** | 0.842 | 0.000 |
| Mean Dice per patient | **0.829** | 0.695 | 0.000 |
| Worst patient | **0.449** | 0.000 | 0.000 |
| Scans classified right | **96.3%** (385 of 400) | 89.8% | 67.3% |
| Tumor scans caught (sensitivity) | **91.6%** (120 of 131) | 86.3% | 0% |
| Healthy scans cleared (specificity) | **98.5%** (265 of 269) | 91.4% | 100% |

Resampling the 11 test patients gives a 95% range of 0.86 to 0.92 for the improved Dice, and +0.03 to +0.08 for the gain. That is a small test set, so expect other patients to differ.

Pixel accuracy is left out on purpose: a tumor covers about 1% of the pixels, so a model that finds nothing is still 99% "accurate". Dice only measures how well the predicted outline overlaps the true one.

Weak spots: it still misses 11 small tumor slices (all 110 pixels or smaller; the median tumor slice is 415), and two patients remain well below the rest (Dice 0.45 and 0.60).

## What the improved model does differently

See `src/robust.py`. Validation Dice went from 0.743 to 0.868.

- **Per-patient normalisation.** Scan brightness varies up to 4x between patients; each sequence is rescaled per patient.
- **Missing-sequence augmentation.** Where a sequence was missing, the dataset holds a copy of FLAIR ([source paper](https://arxiv.org/pdf/1906.03720)): 6 patients have it in all three channels, 4 more in place of post-contrast. Training imitates this. Together with the other changes it raised Dice on the two FLAIR-only validation patients from 0.28 to 0.86.
- **Rotation, zoom, shift and contrast augmentation**, and averaged (EMA) weights.
- **Two models averaged**, each with a left/right flip; specks under 20 voxels are removed. One of the two also sees the slices above and below. On its own that did not help on validation (0.853 vs 0.859 for the single-slice model).

The changes were tested together, so their separate contributions are not known.

## How it works

These are the settings of the first model.

- **U-Net:** the encoder shrinks the scan (128 → 8 pixels) to learn *what* a tumor looks like. The decoder grows it back to full size. **Skip connections** carry the fine detail across, so outlines stay sharp. 1.94M parameters.
- **Loss:** ½ binary cross-entropy + ½ (1 − soft Dice).
- **Split by patient** (88 train / 11 validation / 11 test), so no person appears in two sets.
- Input: 128 × 128 slices with 3 MRI channels (pre-contrast, FLAIR, post-contrast). AdamW with learning rate 1e-3 and cosine decay, batch 16, 14 epochs. The best model came from epoch 9.

## Run it

Everything is in one notebook: **[brain_tumor_unet.ipynb](brain_tumor_unet.ipynb)**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Open the notebook and run the cells from top to bottom. It downloads the dataset (about 294 MB) on the first run. Training takes about an hour on a CPU and a few minutes on a GPU.

The first model also exists as scripts: `prepare_data.py` → `train.py` → `predict.py`. The improved model (about an hour on a CPU):

```powershell
python train_best.py --context 3 --name best_s1
python train_best.py --context 1 --name single_s1
python compare_val.py checkpoints/best_s1.pt checkpoints/single_s1.pt
python predict_best.py
```

### Training on an NVIDIA GPU (optional)

`train_best.py` uses the CPU unless told otherwise. With a CUDA build of PyTorch (pick the command for your driver on [pytorch.org](https://pytorch.org/get-started/locally/)):

```powershell
python train_best.py --context 3 --name gpu_s1 --device cuda
```

- Use a new `--name`: a run overwrites `checkpoints/<name>.pt` and `runs/<name>.csv`.
- Data preparation and augmentation stay on the CPU, so the random draws are the same on both devices. The model, loss, EMA and validation run on the GPU.
- Checkpoints are saved with CPU tensors and load on machines without a GPU. `compare_val.py` and `predict_best.py` still run on the CPU.
- GPU results are close to CPU results but not identical. Two GPU runs with the same seed can differ; `--deterministic` removes this on the same machine and software (tested with short runs).

Speed on one laptop (RTX 4060 Laptop 8 GB, 14 CPU threads, batch 16, training slices only): a training step including data preparation was **3.7x to 5.6x** faster on the GPU, from two short measurements under different power conditions. One full 20-epoch run (`--context 3`, seed 1, on mains power) took 8.6 minutes, about 25 s per epoch including validation, with a peak of 398 MiB of GPU memory allocated (660 MiB reserved). Its final validation Dice was 0.854; the committed CPU run with the same settings ended at 0.853 (`runs/best_s1.csv`). That is one seed each: the speedup says nothing about model quality, and the test set was not scored.

## Cross-validation and architecture ablation

In five-fold, patient-level cross-validation on the 99 non-test patients, the single-slice model scored higher than the neighbouring-slice model with both training seeds (mean Dice per patient 0.829 / 0.825 against 0.808 / 0.806). This compares single models; it does not test the two-model ensemble above. Method, results, limitations and commands: [docs/cross_validation.md](docs/cross_validation.md).

## Tests

The tests use small synthetic data and need no dataset download. The GPU tests are skipped on machines without CUDA.

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

## Project layout

| Path | What it is |
|---|---|
| `brain_tumor_unet.ipynb` | The whole project in one notebook |
| `src/` | U-Net, Dice and loss, and the data loader, used by the scripts |
| `prepare_data.py`, `train.py`, `predict.py` | Script version of the notebook |
| `src/robust.py`, `train_best.py`, `compare_val.py`, `predict_best.py` | The improved model: pipeline, training, validation comparison, test scores |
| `docs/channel_replication.md` | Experimental augmentation for patients with identical MRI channels: results and how to reproduce |
| `experiments/` | Entry points for that hold-out experiment and for the cross-validation |
| `docs/cross_validation.md` | Single-slice vs neighbouring-slice ablation: results and how to reproduce |
| `tests/` | Fast CPU tests for the split, data loader, Dice, loss and U-Net |
| `runs/history.csv` | Validation scores for each training epoch |
| `site/` | Source of the write-up page; `make_images.py` redraws its scan pictures (needs the trained models) |
| `linkedin/` | LinkedIn post text, post image, and a posting brief |

## Contributors

- [Mohamad Amara (@mohamadamara)](https://github.com/mohamadamara)
- [@mohamedzer777-png](https://github.com/mohamedzer777-png)

## Data and credit

LGG Segmentation Dataset: brain MRI of 110 patients from the TCGA-LGG collection (The Cancer Imaging Archive), with hand-drawn tumor masks.

> Buda M., Saha A., Mazurowski M.A. *Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm.* Computers in Biology and Medicine 109:218–225, 2019.

Downloaded from the Hugging Face mirror [`MedOtter/TCGA-LGG-Mask`](https://huggingface.co/datasets/MedOtter/TCGA-LGG-Mask). The dataset is licensed **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**: credit required, non-commercial use only, share-alike. The scan images in `docs/results.png`, `site/img/` and `linkedin/post_image.png` are derived from it and are shared under the same license. The dataset itself and the trained model weights are not included in this repository.

## Disclaimer

This is a learning project, not a medical device. It has not been validated clinically and must not be used for diagnosis.
