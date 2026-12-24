"""Tests for experiments/cross_validation.py on small synthetic data."""
import json

import numpy as np
import pytest
import torch

import experiments.cross_validation as cv
from src.data import patient_split

TINY = ["--epochs", "1", "--base", "4", "--batch-size", "4"]


@pytest.fixture
def restore_determinism(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)  # set by deterministic mode; undone afterwards
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    yield
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.benchmark = before[1]


def test_development_data_drops_exactly_the_test_patients_and_keeps_slice_order(synthetic_data):
    images, masks, patients = synthetic_data
    test = set(patients[patient_split(patients, seed=42)[2]])
    dev_images, dev_masks, dev_patients = cv.development_data(images, masks, patients)
    assert set(dev_patients) == set(patients) - test
    keep = [p not in test for p in patients]
    np.testing.assert_array_equal(dev_images, images[keep])
    np.testing.assert_array_equal(dev_masks, masks[keep])


def test_every_patient_is_held_out_once_and_folds_are_reproducible(synthetic_data):
    images, masks, patients = cv.development_data(*synthetic_data)
    folds = cv.make_folds(images, masks, patients)
    held = [p for f in folds for p in f]
    assert len(folds) == 5 and sorted(held) == sorted(set(patients))
    assert max(map(len, folds)) - min(map(len, folds)) <= 1
    assert folds == cv.make_folds(images, masks, patients)


def test_end_slices_are_the_first_and_last_slice_of_each_3d_tumor():
    masks = np.zeros((7, 8, 8), bool)
    masks[1:4, 1:3, 1:3] = True  # one tumor over slices 1-3
    masks[5, 6, 6] = True        # a second, one-slice tumor
    np.testing.assert_array_equal(np.where(cv.end_slices(masks, np.array(["A"] * 7)))[0], [1, 3, 5])


def test_paired_interval_uses_patient_differences():
    a, b = np.array([0.9, 0.8, np.nan, 0.7]), np.array([0.8, 0.7, 0.5, 0.7])
    r = cv.paired(a, b)
    assert (r["patients"], r["higher"], r["lower"]) == (3, 2, 0)
    assert r["mean"] == pytest.approx(0.2 / 3) and 0 <= r["ci95"][0] <= r["mean"] <= r["ci95"][1] <= 0.1 + 1e-9


def test_seed_variation_is_the_per_patient_change_between_seeds():
    r = cv.seed_variation(np.array([0.9, 0.5, 0.7]), np.array([0.8, 0.8, 0.7]))
    assert r == {"mean_absolute_change": pytest.approx(0.4 / 3), "largest_change": pytest.approx(0.3),
                 "change_in_mean": pytest.approx(0.2 / 3)}


def test_train_resume_and_evaluate(synthetic_data, tmp_path, capsys, restore_determinism):
    images, masks, patients = synthetic_data
    data, work = tmp_path / "d.npz", tmp_path / "work"
    np.savez(data, images=images, masks=masks, patients=patients)
    args = ["--data", str(data), "--workdir", str(work), "--seeds", "1", *TINY]

    cv.main(["train", *args, "--dry-run", "--device", "cuda"])  # a dry run must not fix the settings
    with pytest.raises(SystemExit):  # nothing trained yet
        cv.main(["evaluate", "--workdir", str(work), "--seeds", "1"])

    cv.main(["train", *args, "--max-runs", "0", "--lr", "0.5"])  # nothing trained, so no settings are locked in
    cv.main(["train", *args, "--max-runs", "1"])
    first = work / "seed1" / "ctx1_fold0" / "checkpoints" / "model.pt"
    stamp = first.stat().st_mtime_ns
    half = work / "seed1" / "ctx3_fold0"  # as left behind by an interrupted run
    half.mkdir()
    (half / "partial.txt").write_text("x")

    cv.main(["train", *args, "--seeds", "1", "1"])  # a repeated seed must not retrain anything
    assert first.stat().st_mtime_ns == stamp  # completed runs are never trained again
    assert len(list(work.glob("seed1/ctx*_fold*/run_meta.json"))) == 10
    assert [p.name for p in work.glob("seed1/interrupted_*/*")] == ["partial.txt"]

    with pytest.raises(SystemExit):  # other settings must not be mixed into the same folder
        cv.main(["train", *args[:-6], "--epochs", "2", "--base", "4", "--batch-size", "4"])

    cv.main(["evaluate", "--workdir", str(work), "--seeds", "1", "--device", "cpu"])
    text = (work / "results.json").read_text()
    res = json.loads(text)
    assert set(res["metrics"]["1"]) == {"context_1", "context_3", "ensemble"}
    assert set(res["paired"]) == {"context_1-context_3", "ensemble-context_1", "ensemble-context_3"}
    for m in res["metrics"]["1"].values():  # one value per held-out fold
        assert len(m["mean_patient_dice_by_fold"]) == 5
        assert np.dot(m["mean_patient_dice_by_fold"], res["fold_sizes"]) / res["patients"] == pytest.approx(m["mean_patient_dice"])
    assert len(res["development_data_sha256"]) == 64 and res["seed_variation"] == {}  # needs two seeds
    assert not any(p in text for p in set(patients))  # aggregates only
    assert not any(p in capsys.readouterr().out for p in set(patients))
