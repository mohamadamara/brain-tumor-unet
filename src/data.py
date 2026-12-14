"""Loads the prepared dataset (made by prepare_data.py) and splits it BY PATIENT.

Splitting by patient matters: slices from the same patient look almost identical.
If one patient had slices in both train and test, the test score would be
inflated - the model would be "recognising the patient", not finding tumors.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_npz(path: Path):
    d = np.load(path, allow_pickle=False)
    return d["images"], d["masks"], d["patients"]


def patient_split(patients: np.ndarray, val_frac=0.1, test_frac=0.1, seed=42):
    """Returns index arrays (train, val, test) with no patient in two sets."""
    unique = np.unique(patients)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = max(1, round(len(unique) * test_frac))
    n_val = max(1, round(len(unique) * val_frac))
    test_p = set(unique[:n_test])
    val_p = set(unique[n_test:n_test + n_val])
    idx = np.arange(len(patients))
    is_test = np.array([p in test_p for p in patients])
    is_val = np.array([p in val_p for p in patients])
    return idx[~is_test & ~is_val], idx[is_val], idx[is_test]


class BrainMRIDataset(Dataset):
    """images: (N, 3, H, W) uint8, masks: (N, H, W) uint8 in {0, 1}."""

    def __init__(self, images, masks, indices, augment=False):
        self.images = images
        self.masks = masks
        self.indices = np.asarray(indices)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        img = torch.from_numpy(self.images[j]).float() / 255.0  # (3, H, W) in [0, 1]
        mask = torch.from_numpy(self.masks[j]).float().unsqueeze(0)  # (1, H, W)

        if self.augment:
            if torch.rand(1) < 0.5:  # left/right flip - brains are roughly symmetric
                img, mask = img.flip(-1), mask.flip(-1)
            if torch.rand(1) < 0.3:  # small brightness/contrast jitter
                img = (img * (0.9 + 0.2 * torch.rand(1)) + 0.05 * (torch.rand(1) - 0.5)).clamp(0, 1)
        return img, mask
