# Brain tumor detector: U-Net scored with Dice

A U-Net that outlines brain tumors in MRI scans, pixel by pixel, trained with PyTorch on a laptop CPU.

![Test scans with found, missed and false-alarm regions, and the key results](linkedin/post_image.png)

**Write-up with all scans and charts:** https://claude.ai/artifact/HQMMoc1Svk5jmGXbHUyhNN

## Results

Test set: 400 scans from 11 patients the model never saw.

| Metric | U-Net | "Always no tumor" |
|---|---:|---:|
| Dice (all test pixels pooled) | **0.84** | 0.00 |
| Scans classified right | **89.8%** | 67.3% |
| Tumor scans caught (sensitivity) | **86%** (113 of 131) | 0% |
| Healthy scans cleared (specificity) | **91%** (246 of 269) | 100% |
| Pixel accuracy | 99.66% | 99.03% |

The last row is the lesson: a tumor covers about 1% of the pixels, so a model that finds nothing is still 99% "accurate". Dice only measures how well the predicted outline overlaps the true one, so it can't be fooled that way.

Weak spots: very small tumors, and some tiny false-alarm specks.

## How it works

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

The same steps also exist as scripts: `prepare_data.py` → `train.py` → `predict.py`.

## Tests

The tests run on the CPU in a few seconds, use small synthetic data, and need no dataset download.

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
| `docs/channel_replication.md` | Experimental augmentation for patients with identical MRI channels: results and how to reproduce |
| `experiments/` | Hold-out experiment entry point for that augmentation |
| `tests/` | Fast CPU tests for the split, data loader, Dice, loss and U-Net |
| `runs/history.csv` | Validation scores for each training epoch |
| `site/` | Source of the write-up page; `make_images.py` redraws its scan pictures |
| `linkedin/` | LinkedIn post text, post image, and a posting brief |

## Contributors

- [Mohamad Amara (@mohamadamara)](https://github.com/mohamadamara)
- [@mohamedzer777-png](https://github.com/mohamedzer777-png)

## Data and credit

LGG Segmentation Dataset: brain MRI of 110 patients from the TCGA-LGG collection (The Cancer Imaging Archive), with hand-drawn tumor masks.

> Buda M., Saha A., Mazurowski M.A. *Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm.* Computers in Biology and Medicine 109:218–225, 2019.

Downloaded from the Hugging Face mirror [`MedOtter/TCGA-LGG-Mask`](https://huggingface.co/datasets/MedOtter/TCGA-LGG-Mask). The dataset is licensed **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**: credit required, non-commercial use only, share-alike. The scan images in `site/img/` and `linkedin/post_image.png` are derived from it and are shared under the same license. The dataset itself and the trained model weights are not included in this repository.

## Disclaimer

This is a learning project, not a medical device. It has not been validated clinically and must not be used for diagnosis.
