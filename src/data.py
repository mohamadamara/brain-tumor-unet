"""Loads the prepared dataset (made by prepare_data.py) and splits it BY PATIENT.

Splitting by patient matters: slices from the same patient look almost identical.
If one patient had slices in both train and test, the test score would be
inflated - the model would be "recognising the patient", not finding tumors.
"""

import hashlib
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


def patients_fingerprint(patient_ids) -> str:
    """Order-independent SHA-256 of a set of patient IDs; lets a checkpoint record which patients
    were held out of training without storing the IDs themselves."""
    return hashlib.sha256("\n".join(sorted(set(patient_ids))).encode()).hexdigest()


def exclude_patients(indices: np.ndarray, patients: np.ndarray, excluded) -> np.ndarray:
    """Drop every slice of the given patients from `indices` (used to hold patients out of training).

    Raises if an excluded patient is not present in `indices`, so a typo or a patient from
    another split cannot silently pass.
    """
    excluded = set(excluded)
    missing = excluded - set(patients[indices])
    if missing:
        raise ValueError(f"{len(missing)} excluded patient(s) are not in this split")
    return indices[~np.isin(patients[indices], list(excluded))]


class BrainMRIDataset(Dataset):
    """images: (N, 3, H, W) uint8, masks: (N, H, W) uint8 in {0, 1}.

    channel_repl_prob (default 0 = off): with this probability, a TRAINING sample has one randomly
    chosen MRI channel copied into all three channels. Some patients in the dataset have three
    identical channels; this lets the model see that kind of input during training.
    The mask is never changed. `generator` optionally makes these random draws independent of
    the global RNG (so enabling the option does not alter the other augmentations' random stream).
    """

    def __init__(self, images, masks, indices, augment=False, channel_repl_prob=0.0, generator=None):
        if not 0.0 <= channel_repl_prob <= 1.0:
            raise ValueError("channel_repl_prob must be in [0, 1]")
        self.images = images
        self.masks = masks
        self.indices = np.asarray(indices)
        self.augment = augment
        self.channel_repl_prob = channel_repl_prob
        self.generator = generator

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
            # `and` short-circuits, so no random number is drawn when the option is off
            if self.channel_repl_prob > 0 and torch.rand(1, generator=self.generator) < self.channel_repl_prob:
                c = int(torch.randint(0, img.shape[0], (1,), generator=self.generator))
                img = img[c:c + 1].repeat(img.shape[0], 1, 1)
        return img, mask
