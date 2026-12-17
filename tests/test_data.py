import numpy as np
import torch

from src.data import BrainMRIDataset, patient_split


def test_split_is_disjoint_and_complete(synthetic_data):
    _, _, patients = synthetic_data
    tr, va, te = patient_split(patients)
    sets = [set(patients[i]) for i in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    all_idx = np.concatenate([tr, va, te])
    assert sorted(all_idx) == list(range(len(patients)))  # every slice used exactly once


def test_split_patient_counts(synthetic_data):
    _, _, patients = synthetic_data  # 20 patients -> 16 / 2 / 2
    tr, va, te = patient_split(patients)
    assert [len(np.unique(patients[i])) for i in (tr, va, te)] == [16, 2, 2]


def test_split_is_deterministic_per_seed(synthetic_data):
    _, _, patients = synthetic_data
    a, b = patient_split(patients, seed=7), patient_split(patients, seed=7)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    c = patient_split(patients, seed=8)
    assert not np.array_equal(a[2], c[2])  # a different seed picks different test patients


def test_split_tiny_cohort_keeps_val_and_test_nonempty():
    patients = np.array(["A", "A", "B", "C", "C"])
    tr, va, te = patient_split(patients)
    assert len(va) > 0 and len(te) > 0 and len(tr) > 0


def test_dataset_shapes_types_and_range(synthetic_data):
    images, masks, _ = synthetic_data
    ds = BrainMRIDataset(images, masks, indices=[0, 3, 5])
    assert len(ds) == 3
    img, mask = ds[1]
    assert img.shape == (3, 16, 16) and img.dtype == torch.float32
    assert mask.shape == (1, 16, 16) and mask.dtype == torch.float32
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    np.testing.assert_allclose(img.numpy(), images[3] / 255.0, rtol=1e-6)  # index maps to the right slice


def test_augmentation_keeps_image_and_mask_spatially_aligned():
    # Asymmetric 8x8 mask; channel 0 of the image encodes the mask (255 on tumor, 0 elsewhere),
    # so after any augmentation the image must still "light up" exactly where the mask is.
    mask = np.zeros((1, 8, 8), dtype=np.uint8)
    mask[0, 1:4, 0:3] = 1  # tumor sits in the top-left, so a horizontal flip is detectable
    images = np.zeros((1, 3, 8, 8), dtype=np.uint8)
    images[0, 0] = mask[0] * 255
    ds = BrainMRIDataset(images, mask, indices=[0], augment=True)
    original = torch.from_numpy(mask[0]).float()

    flipped = unflipped = 0
    torch.manual_seed(0)
    for _ in range(60):
        img, out_mask = ds[0]
        assert 0.0 <= img.min() and img.max() <= 1.0
        assert set(out_mask.unique().tolist()) <= {0.0, 1.0}
        # image and mask moved together: brightness jitter is small, so thresholding recovers the mask
        assert torch.equal((img[0] > 0.5).float(), out_mask[0])
        if torch.equal(out_mask[0], original):
            unflipped += 1
        else:
            assert torch.equal(out_mask[0], original.flip(-1))
            flipped += 1
    assert flipped > 0 and unflipped > 0  # both branches of the random flip were exercised
