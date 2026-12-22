import numpy as np
import pytest
import torch

from src.robust import FLAIR, augment, neighbour_table, normalize_volumes, remove_small_blobs, report


def test_normalisation_is_per_patient_and_removes_brightness():
    rng = np.random.default_rng(0)
    a = rng.integers(20, 100, (4, 3, 16, 16), dtype=np.uint8)
    out = normalize_volumes(np.concatenate([a, a * 2]), np.array(["A"] * 4 + ["B"] * 4))
    np.testing.assert_allclose(out[:4], out[4:], atol=0.01)  # same scan, twice as bright -> same input
    assert abs(out[:4, 0].astype(float).mean()) < 0.01


def test_neighbours_never_cross_patients():
    p = np.array(["A", "A", "A", "B", "B"])
    np.testing.assert_array_equal(neighbour_table(p, 3), [[0, 0, 1], [0, 1, 2], [1, 2, 2], [3, 3, 4], [3, 4, 4]])
    with pytest.raises(ValueError):
        neighbour_table(np.array(["A", "B", "A"]), 3)


def test_augment_moves_image_and_mask_together():
    y = torch.zeros(16, 1, 64, 64); y[:, :, 10:30, 8:30] = 1
    x = y[:, None].repeat(1, 3, 3, 1, 1) * 10
    ax, ay = augment(x.clone(), y, torch.Generator().manual_seed(0))
    assert not torch.equal(ay, y) and set(ay.unique().tolist()) == {0.0, 1.0}
    overlap = ((ax[:, 1, FLAIR] > 5).float() * ay[:, 0]).sum() * 2 / ((ax[:, 1, FLAIR] > 5).sum() + ay.sum())
    assert overlap > 0.95


def test_missing_sequences_become_exact_flair_copies():
    x, y = torch.randn(8, 3, 3, 32, 32), torch.zeros(8, 1, 32, 32)
    ax, _ = augment(x.clone(), y, torch.Generator().manual_seed(0), p_all_flair=1.0, p_post_flair=0.0)
    assert torch.equal(ax[:, :, 0], ax[:, :, FLAIR]) and torch.equal(ax[:, :, 2], ax[:, :, FLAIR])
    ax, _ = augment(x.clone(), y, torch.Generator().manual_seed(0), p_all_flair=0.0, p_post_flair=0.0)
    assert not torch.equal(ax[:, :, 0], ax[:, :, FLAIR])


def test_blob_removal_works_in_3d_and_report_adds_up():
    pred = np.zeros((4, 16, 16), bool); pred[0:3, 2:5, 2:5] = True; pred[3, 12, 12] = True
    p = np.array(["A"] * 4)
    kept = remove_small_blobs(pred, p, 5)
    assert kept[0:3].sum() == 27 and kept[3].sum() == 0
    r = report(kept, pred, p)
    assert (r["caught"], r["missed"], r["cleared"], r["false_alarms"]) == (3, 1, 0, 0)
    assert r["dice"] == pytest.approx(2 * 27 / (27 + 28))


def test_train_best_runs_and_its_checkpoint_segments(synthetic_data, monkeypatch, tmp_path):
    import sys

    import predict_best
    import train_best

    images, masks, patients = synthetic_data
    np.savez(tmp_path / "d.npz", images=images, masks=masks, patients=patients)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_best.py", "--data", "d.npz", "--epochs", "2", "--base", "4", "--batch-size", "4", "--name", "t"])
    train_best.main()
    ck = torch.load("checkpoints/t.pt", map_location="cpu")
    assert (ck["epoch"], ck["context"], ck["split_seed"]) == (2, 3, 42)
    out = predict_best.segment(images, patients, ["checkpoints/t.pt"])
    assert out.shape == masks.shape and out.dtype == bool
