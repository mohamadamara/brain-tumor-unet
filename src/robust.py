"""The improved pipeline: what changes compared with the first model, and why.

1. Per-patient normalisation. Scan brightness differs up to 4x between patients, so each MRI
   sequence of each patient is rescaled to mean 0 / SD 1 over the head.
2. Neighbouring slices ("2.5D"). A tumor continues through the slices above and below; the model
   sees slice i-1, i, i+1 and outlines the tumor in slice i.
3. Missing-sequence augmentation. Where a sequence was missing, the dataset contains a copy of FLAIR
   instead (6 patients have FLAIR in all 3 channels, 4 more have it in place of post-contrast).
   Training imitates exactly that.
4. Rotation / zoom / shift / contrast augmentation, and an averaged (EMA) copy of the weights.
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from src.model import UNet

FLAIR, POST = 1, 2
HEAD_THRESHOLD = 10  # raw 0-255 intensity; below this is air


def normalize_volumes(images: np.ndarray, patients: np.ndarray) -> np.ndarray:
    """(N, 3, H, W) uint8 -> float16, z-scored per patient and sequence over head pixels. Uses no labels."""
    out = np.empty(images.shape, dtype=np.float16)
    for p in np.unique(patients):
        rows = np.where(patients == p)[0]
        for c in range(images.shape[1]):
            v = images[rows, c].astype(np.float32)
            head = v[v > HEAD_THRESHOLD]
            mean, sd = (head.mean(), head.std()) if head.size else (0.0, 1.0)
            out[rows, c] = np.clip((v - mean) / max(float(sd), 1.0), -5, 5)
    return out


def neighbour_table(patients: np.ndarray, context: int) -> np.ndarray:
    """Row i lists the rows of the `context` slices centred on slice i, never crossing into another patient
    (the edge slice is repeated). Rows must be grouped by patient in slice order, as prepare_data.py writes them."""
    if context % 2 != 1:
        raise ValueError("context must be odd")
    if 1 + int((patients[1:] != patients[:-1]).sum()) != len(np.unique(patients)):
        raise ValueError("slices of one patient must be stored together")
    n, half = len(patients), context // 2
    table = np.empty((n, context), dtype=np.int64)
    for p in np.unique(patients):
        rows = np.where(patients == p)[0]
        for k in range(context):
            table[rows, k] = np.clip(rows + k - half, rows[0], rows[-1])
    return table


def make_batch(volumes, table, idx) -> torch.Tensor:
    """-> (B, context, 3, H, W) float32"""
    return torch.from_numpy(volumes[table[idx]].astype(np.float32))


def augment(x: torch.Tensor, y: torch.Tensor, g: torch.Generator, p_all_flair=0.15, p_post_flair=0.10):
    """x: (B, context, 3, H, W), y: (B, 1, H, W). The same change is applied to all slices of a sample."""
    B, K, C, H, W = x.shape
    u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*s, generator=g)  # noqa: E731

    # contrast / brightness, separately for each sequence
    x = x * u(0.85, 1.15, B, 1, C, 1, 1) + u(-0.15, 0.15, B, 1, C, 1, 1)

    # imitate missing sequences (after the jitter, so the copies are exact like in the real data)
    r = torch.rand(B, generator=g)
    everything, post = r < p_all_flair, (r >= p_all_flair) & (r < p_all_flair + p_post_flair)
    x[everything] = x[everything][:, :, FLAIR:FLAIR + 1].expand(-1, -1, C, -1, -1).clone()
    x[post, :, POST] = x[post, :, FLAIR]

    # flip, rotate up to 15 degrees, zoom +-15%, shift +-6%
    a, s = u(-0.26, 0.26, B), u(0.85, 1.15, B)
    flip = torch.where(torch.rand(B, generator=g) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = flip * s * torch.cos(a), -s * torch.sin(a)
    theta[:, 1, 0], theta[:, 1, 1] = flip * s * torch.sin(a), s * torch.cos(a)
    theta[:, :, 2] = u(-0.12, 0.12, B, 2)
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    x = F.grid_sample(x.reshape(B, K * C, H, W), grid, padding_mode="border", align_corners=False)
    y = (F.grid_sample(y, grid, align_corners=False) > 0.5).float()
    return x.reshape(B, K, C, H, W), y


class EMA:
    """Running average of the weights: smoother and less noisy than the last training step."""

    def __init__(self, model, decay=0.995):
        self.model, self.decay, self.steps = copy.deepcopy(model).eval(), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, self.steps / (self.steps + 10))
        for a, b in zip(self.model.state_dict().values(), model.state_dict().values()):
            a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)


@torch.no_grad()
def predict_probs(models, volumes, table, idx, tta=True, batch=32) -> np.ndarray:
    """Tumor probability (len(idx), H, W), averaged over the given models and a left/right flip.
    Runs on the device the models are on; the result is always a CPU array."""
    device = next(models[0].parameters()).device
    out = []
    for i in range(0, len(idx), batch):
        x = make_batch(volumes, table, idx[i:i + batch]).flatten(1, 2).to(device, memory_format=torch.channels_last)
        ps = []
        for m in models:
            ps.append(torch.sigmoid(m(x)))
            if tta:
                ps.append(torch.sigmoid(m(x.flip(-1))).flip(-1))
        out.append(torch.stack(ps).mean(0)[:, 0].cpu())
    return torch.cat(out).numpy()


def remove_small_blobs(pred: np.ndarray, patients: np.ndarray, min_voxels: int) -> np.ndarray:
    """Delete connected 3D blobs smaller than `min_voxels`; slices must be in order within each patient."""
    out = pred.copy()
    for p in np.unique(patients):
        rows = np.where(patients == p)[0]
        lab, n = ndimage.label(pred[rows], structure=np.ones((3, 3, 3)))
        if n:
            small = np.bincount(lab.ravel()) < min_voxels
            small[0] = False
            out[rows] = pred[rows] & ~small[lab]
    return out


def report(pred: np.ndarray, true: np.ndarray, patients: np.ndarray) -> dict:
    """All scores used in this project, from binary masks (N, H, W)."""
    pred, true = pred.astype(bool), true.astype(bool)
    dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)  # noqa: E731
    hp, ht = pred.any((1, 2)), true.any((1, 2))
    return {"dice": float(dice(pred, true)),
            "patient_dice": {str(p): float(dice(pred[patients == p], true[patients == p])) for p in np.unique(patients)},
            "slice_dice": float(np.mean([dice(a, b) for a, b in zip(pred[ht], true[ht])])),
            "precision": float((pred & true).sum() / max(pred.sum(), 1)), "recall": float((pred & true).sum() / max(true.sum(), 1)),
            "caught": int((hp & ht).sum()), "missed": int((~hp & ht).sum()),
            "cleared": int((~hp & ~ht).sum()), "false_alarms": int((hp & ~ht).sum())}


def load_models(paths):
    models, cks = [], []
    for p in paths:
        ck = torch.load(p, map_location="cpu")
        m = UNet(in_channels=3 * ck["context"], base=ck["base"])
        m.load_state_dict(ck["model"])
        models.append(m.eval().to(memory_format=torch.channels_last))
        cks.append(ck)
    return models, cks
