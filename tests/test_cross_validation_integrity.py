"""Modified cache files, fold manifests and run records must stop experiments/cross_validation.py."""
import json
import os
import shutil

import numpy as np
import pytest
import torch

import experiments.cross_validation as cv

TINY = ["--epochs", "1", "--base", "4", "--batch-size", "4"]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One finished tiny experiment on synthetic data; every test works on its own copy."""
    rng = np.random.default_rng(0)
    patients = np.concatenate([[f"P{i:02d}"] * (2 + i % 4) for i in range(20)])
    n = len(patients)
    root = tmp_path_factory.mktemp("trained")
    np.savez(root / "d.npz", images=rng.integers(0, 256, (n, 3, 16, 16), dtype=np.uint8),
             masks=(rng.random((n, 16, 16)) > 0.9).astype(np.uint8), patients=patients)
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    cv.main(["train", "--data", str(root / "d.npz"), "--workdir", str(root / "work"), "--seeds", "1", *TINY])
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.benchmark = before[1]
    if env is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    return root


@pytest.fixture
def experiment(trained, tmp_path, monkeypatch):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    yield tmp_path / "d.npz", tmp_path / "work"
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.benchmark = before[1]


def train(data, work, *extra):
    cv.main(["train", "--data", str(data), "--workdir", str(work), "--seeds", "1", *TINY, *extra])


def evaluate(work):
    cv.main(["evaluate", "--workdir", str(work), "--seeds", "1"])


def both_refuse(data, work, match):
    with pytest.raises(SystemExit, match=match):
        train(data, work)
    with pytest.raises(SystemExit, match=match):
        evaluate(work)
    assert not (work / "results.json").exists()


def rewrite_cache(work, change):
    with np.load(work / "dev.npz") as d:
        arrays = {k: d[k].copy() for k in d.files}
    change(arrays)
    np.savez(work / "dev.npz", **arrays)


def rewrite_json(path, change):
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def flip_a_mask_pixel(a):
    a["masks"][0, 0, 0] ^= 1


def change_a_scan_pixel(a):
    a["images"][0, 0, 0, 0] ^= 1


def rename_a_patient(a):
    a["patients"][a["patients"] == a["patients"][0]] = "X99"


def reorder_slices(a):
    for k in a:
        a[k] = a[k][::-1].copy()


@pytest.mark.parametrize("change", [flip_a_mask_pixel, change_a_scan_pixel, rename_a_patient, reorder_slices])
def test_modified_cached_data_is_refused(experiment, change):
    data, work = experiment
    rewrite_cache(work, change)
    both_refuse(data, work, "dev.npz")


def test_unreadable_cached_data_is_refused(experiment):
    data, work = experiment
    (work / "dev.npz").write_bytes((work / "dev.npz").read_bytes()[:100])
    both_refuse(data, work, "dev.npz")


def duplicated(folds):
    folds[1].append(folds[0][0])


def dropped(folds):
    folds[0].pop()


def unknown(folds):
    folds[0].append("X99")


def swapped(folds):  # still a partition of the patients, but not the folds the data gives
    folds[0][0], folds[1][0] = folds[1][0], folds[0][0]


def merged(folds):
    folds[0] += folds.pop()


@pytest.mark.parametrize("change", [duplicated, dropped, unknown, swapped, merged])
def test_invalid_fold_membership_is_refused(experiment, change):
    data, work = experiment
    rewrite_json(work / "folds.json", lambda spec: change(spec["folds"]))
    both_refuse(data, work, "fold membership")


def test_truncated_manifest_is_refused(experiment):
    data, work = experiment
    (work / "folds.json").write_text('{"folds": [')
    both_refuse(data, work, "folds.json")


@pytest.mark.parametrize("key,value,match", [
    ("heldout_sha256", "0" * 64, "another split"),
    ("dev_sha256", "0" * 64, "other development data"),
    ("context", 3, "does not match the run"),
])
def test_altered_run_record_is_refused_and_nothing_is_retrained(experiment, key, value, match):
    data, work = experiment
    run = work / "seed1" / "ctx1_fold0"
    stamp = (run / "checkpoints/model.pt").stat().st_mtime_ns
    rewrite_json(run / "run_meta.json", lambda meta: meta.update({key: value}))
    both_refuse(data, work, match)
    assert (run / "checkpoints/model.pt").stat().st_mtime_ns == stamp


def test_modified_checkpoint_is_refused_on_resume(experiment):
    data, work = experiment
    path = work / "seed1" / "ctx3_fold2" / "checkpoints" / "model.pt"
    path.write_bytes(path.read_bytes() + b"x")
    both_refuse(data, work, "checkpoint")


def test_work_folder_from_before_these_checks_still_works(experiment):
    """Manifests and run records without dev_sha256, as written by the first version of the script."""
    data, work = experiment
    evaluate(work)
    first = json.loads((work / "results.json").read_text())
    (work / "results.json").unlink()
    rewrite_json(work / "folds.json", lambda spec: spec.pop("dev_sha256"))
    for path in work.glob("seed1/*/run_meta.json"):
        rewrite_json(path, lambda meta: meta.pop("dev_sha256"))
    with pytest.raises(SystemExit, match="--dry-run"):
        evaluate(work)
    train(data, work, "--dry-run")  # checks the cache against the source data, then records it
    evaluate(work)
    again = json.loads((work / "results.json").read_text())
    assert again["metrics"] == first["metrics"] and again["paired"] == first["paired"]


def test_old_work_folder_with_modified_cache_is_not_adopted(experiment):
    data, work = experiment
    rewrite_json(work / "folds.json", lambda spec: spec.pop("dev_sha256"))
    rewrite_cache(work, flip_a_mask_pixel)
    with pytest.raises(SystemExit, match="dev.npz"):
        train(data, work, "--dry-run")
    assert "dev_sha256" not in json.loads((work / "folds.json").read_text())
