import json
import sys

import numpy as np
import pytest
import torch

import train
from experiments.channel_replication import identical_channel_patients, make_groups
from src.data import BrainMRIDataset, exclude_patients, patient_split


def _asymmetric_case():
    """One 8x8 slice with three DIFFERENT channels and an asymmetric mask (tumor top-left)."""
    mask = np.zeros((1, 8, 8), dtype=np.uint8)
    mask[0, 1:4, 0:3] = 1
    images = np.zeros((1, 3, 8, 8), dtype=np.uint8)
    images[0, 0], images[0, 1], images[0, 2] = 60, 120, 200
    images[0, 1] = np.where(mask[0] == 1, 250, 120)  # channel 1 "lights up" on the tumor
    return images, mask


def test_default_behavior_and_random_stream_unchanged():
    images, mask = _asymmetric_case()
    off = BrainMRIDataset(images, mask, [0], augment=True)               # option not given
    explicit = BrainMRIDataset(images, mask, [0], augment=True, channel_repl_prob=0.0)
    torch.manual_seed(3); a = [off[0] for _ in range(20)]; state_a = torch.rand(1)
    torch.manual_seed(3); b = [explicit[0] for _ in range(20)]; state_b = torch.rand(1)
    for (ia, ma), (ib, mb) in zip(a, b):
        assert torch.equal(ia, ib) and torch.equal(ma, mb)
    assert torch.equal(state_a, state_b)  # no extra random numbers are consumed when the option is off
    # and the channels are never collapsed by default
    assert all(not torch.equal(i[0], i[1]) for i, _ in a)


def test_replication_is_training_only():
    images, mask = _asymmetric_case()
    ds = BrainMRIDataset(images, mask, [0], augment=False, channel_repl_prob=1.0)
    img, _ = ds[0]
    assert torch.allclose(img, torch.from_numpy(images[0]).float() / 255)


def test_full_probability_copies_one_channel_and_keeps_mask_aligned():
    images, mask = _asymmetric_case()
    ds = BrainMRIDataset(images, mask, [0], augment=True, channel_repl_prob=1.0, generator=torch.Generator().manual_seed(0))
    original = torch.from_numpy(mask[0]).float()
    chosen = set()
    torch.manual_seed(0)
    for _ in range(60):
        img, out_mask = ds[0]
        assert img.shape == (3, 8, 8) and out_mask.shape == (1, 8, 8)
        assert torch.equal(img[0], img[1]) and torch.equal(img[1], img[2])      # three identical channels
        assert 0.0 <= img.min() and img.max() <= 1.0
        # mask is untouched by the replication: still the original or its mirror image...
        assert torch.equal(out_mask[0], original) or torch.equal(out_mask[0], original.flip(-1))
        # ...and, when the copied channel is the tumor-lit one, it is still aligned with the mask
        if img.max() > 0.9:
            assert torch.equal((img[0] > 0.7).float(), out_mask[0])
            chosen.add(1)
        else:
            chosen.add(0)
    assert chosen == {0, 1}  # more than one source channel was used


def test_replication_rate_and_channel_choice_are_uniform_enough():
    images = np.zeros((1, 3, 4, 4), dtype=np.uint8)
    images[0, 0], images[0, 1], images[0, 2] = 50, 130, 210   # distinct constant channels
    mask = np.zeros((1, 4, 4), dtype=np.uint8)
    ds = BrainMRIDataset(images, mask, [0], augment=True, channel_repl_prob=0.2, generator=torch.Generator().manual_seed(1))
    replicated, counts = 0, np.zeros(3)
    n = 3000
    for _ in range(n):
        img, _ = ds[0]
        if torch.equal(img[0], img[1]) and torch.equal(img[1], img[2]):
            replicated += 1
            counts[int(np.argmin([abs(img[0, 0, 0].item() - v / 255) for v in (50, 130, 210)]))] += 1
    assert 0.16 < replicated / n < 0.24
    assert counts.min() / counts.sum() > 0.25  # each channel is picked about a third of the time


def test_generator_makes_replication_reproducible_and_independent_of_global_rng():
    images, mask = _asymmetric_case()
    def run(global_seed):
        ds = BrainMRIDataset(images, mask, [0], augment=True, channel_repl_prob=0.5, generator=torch.Generator().manual_seed(9))
        torch.manual_seed(global_seed)
        flags = []
        for _ in range(30):
            img, _ = ds[0]
            flags.append(bool(torch.equal(img[0], img[1])))
        return flags
    first = run(0)
    assert first == run(0)               # reproducible
    assert first == run(1)               # the replicate/no-replicate decisions do not depend on the global RNG
    assert any(first) and not all(first)


def test_invalid_probability_is_rejected():
    images, mask = _asymmetric_case()
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            BrainMRIDataset(images, mask, [0], channel_repl_prob=bad)


def test_exclude_patients_removes_only_those_patients():
    patients = np.array(["A", "A", "B", "C", "C", "D"])
    idx = np.arange(6)
    out = exclude_patients(idx, patients, ["A", "C"])
    assert out.tolist() == [2, 5]
    with pytest.raises(ValueError):
        exclude_patients(idx, patients, ["Z"])           # unknown patient must not pass silently
    with pytest.raises(ValueError):
        exclude_patients(np.array([0, 1]), patients, ["B"])  # patient not in this index set


def _toy_dataset(tmp_path, n_patients=20, slices=3):
    rng = np.random.default_rng(0)
    patients = np.repeat([f"P{i:02d}" for i in range(n_patients)], slices)
    images = rng.integers(0, 256, size=(len(patients), 3, 16, 16), dtype=np.uint8)
    masks = (rng.random((len(patients), 16, 16)) > 0.9).astype(np.uint8)
    path = tmp_path / "toy.npz"
    np.savez(path, images=images, masks=masks, patients=patients)
    return path, patients


def _run_train(monkeypatch, tmp_path, *extra):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # keep the smoke test on the CPU
    path, patients = _toy_dataset(tmp_path)
    argv = ["train.py", "--data", str(path), "--epochs", "1", "--base", "4", "--out", str(tmp_path / "runs"),
            "--ckpt-dir", str(tmp_path / "ckpt"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    return torch.load(tmp_path / "ckpt" / "best.pt", map_location="cpu"), patients


def test_train_defaults_use_one_seed_for_split_and_training(monkeypatch, tmp_path):
    ck, _ = _run_train(monkeypatch, tmp_path, "--seed", "5")
    assert ck["seed"] == 5 and ck["split_seed"] == 5 and ck["channel_repl_prob"] == 0.0


def test_train_separates_split_seed_and_training_seed(monkeypatch, tmp_path):
    ck, _ = _run_train(monkeypatch, tmp_path, "--seed", "5", "--split-seed", "42", "--channel-repl-prob", "0.2")
    assert ck["seed"] == 5 and ck["split_seed"] == 42 and ck["channel_repl_prob"] == 0.2


def test_train_can_hold_patients_out_of_training_only(monkeypatch, tmp_path, capsys):
    path, patients = _toy_dataset(tmp_path)
    tr, va, te = patient_split(patients, seed=42)
    held = sorted(set(patients[tr]))[:3]
    ids = tmp_path / "held.txt"; ids.write_text("\n".join(held))
    _run_train(monkeypatch, tmp_path, "--split-seed", "42", "--exclude-train-patients", str(ids))
    out = capsys.readouterr().out
    assert f"train {len(tr) - 3 * 3} slices | val {len(va)} | test {len(te)}" in out  # val and test unchanged


def test_identical_channel_detection_and_group_construction():
    patients = np.array([f"P{i:02d}" for i in range(30) for _ in range(2)])
    images = np.random.default_rng(0).integers(0, 256, size=(60, 3, 4, 4), dtype=np.uint8)
    for p in ("P00", "P01", "P02", "P03"):          # four identical-channel patients
        m = patients == p
        images[m, 1] = images[m, 0]; images[m, 2] = images[m, 0]
    ident = identical_channel_patients(images, patients)
    assert ident == ["P00", "P01", "P02", "P03"]
    groups = make_groups(sorted(set(patients)), ident)
    g1, g2 = groups["G1"], groups["G2"]
    assert len(g1["identical"]) == len(g2["identical"]) == 2 and len(g1["other"]) == len(g2["other"]) == 9
    everyone = g1["identical"] + g1["other"] + g2["identical"] + g2["other"]
    assert len(everyone) == len(set(everyone)) == 22                      # disjoint
    assert set(g1["identical"] + g2["identical"]) == set(ident)
    assert not set(g1["other"] + g2["other"]) & set(ident)
    assert groups == make_groups(sorted(set(patients)), ident)           # reproducible
    with pytest.raises(ValueError):
        make_groups(sorted(set(patients)), ident[:3])                     # not enough identical-channel patients


# ---------------- entry point, guards and backward compatibility ----------------
import subprocess  # noqa: E402

import experiments.channel_replication as cr  # noqa: E402
import predict  # noqa: E402
from src.data import patients_fingerprint  # noqa: E402
from src.model import UNet  # noqa: E402


def _experiment_dataset(tmp_path, n_patients=60):
    """Tiny dataset where 4 TRAINING patients have identical channels (as in the real data)."""
    rng = np.random.default_rng(1)
    patients = np.concatenate([[f"P{i:02d}"] * (2 + i % 3) for i in range(n_patients)])
    images = rng.integers(0, 256, size=(len(patients), 3, 16, 16), dtype=np.uint8)
    masks = (rng.random((len(patients), 16, 16)) > 0.9).astype(np.uint8)
    tr, va, te = patient_split(patients, seed=42)
    for p in sorted(set(patients[tr]))[:4]:
        m = patients == p
        images[m, 1] = images[m, 0]; images[m, 2] = images[m, 0]
    path = tmp_path / "exp.npz"
    np.savez(path, images=images, masks=masks, patients=patients)
    return path, patients


def _run_in_process(monkeypatch):
    """Run the `train.py` commands of the entry point in this process, on the CPU (no subprocess)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def fake_run(cmd, check):
        assert cmd[0] == sys.executable and cmd[1] == "train.py"
        monkeypatch.setattr(sys, "argv", cmd[1:])
        train.main()
    monkeypatch.setattr(cr.subprocess, "run", fake_run)


def test_experiment_entry_point_end_to_end_on_tiny_cpu_data(monkeypatch, tmp_path, capsys):
    path, patients = _experiment_dataset(tmp_path)
    work = tmp_path / "work"
    argv = lambda cmd: ["channel_replication", cmd, "--data", str(path), "--workdir", str(work), "--epochs", "1", "--base", "4"]
    monkeypatch.setattr(sys, "argv", argv("groups")); cr.main()
    _run_in_process(monkeypatch)
    monkeypatch.setattr(sys, "argv", argv("run")); cr.main()
    for run in ("baseline_G1", "augmented_G1", "baseline_G2", "augmented_G2"):
        assert (work / run / "checkpoints" / "best.pt").exists()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", argv("evaluate")); cr.main()
    printed = capsys.readouterr().out
    result = json.loads((work / "holdout_results.json").read_text())
    assert set(result) == {"G1_baseline", "G1_augmented", "G2_baseline", "G2_augmented"}
    assert result["G1_baseline"]["all"]["slices"] == result["G1_augmented"]["all"]["slices"] > 0
    assert result["G1_baseline"]["identical"]["tumor_slices"] >= 0
    assert not any(p in printed or p in (work / "holdout_results.json").read_text() for p in set(patients))  # no IDs leak
    # the checkpoints record that exactly this group was held out of training
    groups = json.loads((work / "groups.json").read_text())
    ck = torch.load(work / "augmented_G1" / "checkpoints" / "best.pt", map_location="cpu")
    assert ck["excluded_train_patients_sha256"] == patients_fingerprint(groups["G1"]["identical"] + groups["G1"]["other"])
    assert ck["channel_repl_prob"] == 0.2 and ck["split_seed"] == 42


def test_evaluation_guards_reject_checkpoints_that_saw_the_group(monkeypatch, tmp_path):
    group = ["P1", "P2", "P3"]
    good = {"excluded_train_patients_sha256": patients_fingerprint(group), "split_seed": 42, "channel_repl_prob": 0.2}
    cr.check_checkpoint(good, group, "augmented")                          # accepted
    cr.check_checkpoint(good, list(reversed(group)), "augmented")          # order does not matter
    with pytest.raises(ValueError):                                         # trained without holding the group out
        cr.check_checkpoint({**good, "excluded_train_patients_sha256": None}, group, "augmented")
    with pytest.raises(ValueError):                                         # held out a different group
        cr.check_checkpoint(good, ["P1", "P2", "P9"], "augmented")
    with pytest.raises(ValueError):                                         # older checkpoint without metadata
        cr.check_checkpoint({"seed": 42}, group, "baseline")
    with pytest.raises(ValueError):                                         # different split seed
        cr.check_checkpoint({**good, "split_seed": 7}, group, "augmented")
    with pytest.raises(ValueError):                                         # wrong variant
        cr.check_checkpoint(good, group, "baseline")


def test_evaluate_refuses_a_checkpoint_trained_without_the_holdout(monkeypatch, tmp_path):
    path, _ = _experiment_dataset(tmp_path)
    work = tmp_path / "work"
    argv = lambda cmd: ["channel_replication", cmd, "--data", str(path), "--workdir", str(work), "--epochs", "1", "--base", "4"]
    monkeypatch.setattr(sys, "argv", argv("groups")); cr.main()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for run in ("baseline_G1", "augmented_G1", "baseline_G2", "augmented_G2"):   # plain training: nothing held out
        monkeypatch.setattr(sys, "argv", ["train.py", "--data", str(path), "--epochs", "1", "--base", "4", "--split-seed", "42",
                                          "--out", str(work / run / "runs"), "--ckpt-dir", str(work / run / "checkpoints")])
        train.main()
    monkeypatch.setattr(sys, "argv", argv("evaluate"))
    with pytest.raises(ValueError, match="hold-out"):
        cr.main()


def _predict_setup(monkeypatch, tmp_path, ckpt_extra):
    rng = np.random.default_rng(0)
    patients = np.concatenate([[f"P{i:02d}"] * (2 + i % 4) for i in range(30)])
    images = rng.integers(0, 256, size=(len(patients), 3, 16, 16), dtype=np.uint8)
    masks = (rng.random((len(patients), 16, 16)) > 0.9).astype(np.uint8)
    np.savez(tmp_path / "d.npz", images=images, masks=masks, patients=patients)
    ckpt = {"model": UNet(base=4).state_dict(), "base": 4, "epoch": 1, "val_dice": 0.5, **ckpt_extra}
    torch.save(ckpt, tmp_path / "c.pt")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["predict.py", "--data", str(tmp_path / "d.npz"), "--ckpt", str(tmp_path / "c.pt")])
    return patients


def _n_test_slices(patients, seed):
    return len(patient_split(patients, seed=seed)[2])


def test_predict_still_reads_older_checkpoints_that_only_have_seed(monkeypatch, tmp_path, capsys):
    patients = _predict_setup(monkeypatch, tmp_path, {"seed": 11})           # old format: no split_seed
    predict.main()
    assert f"{_n_test_slices(patients, 11)} slices" in capsys.readouterr().out


def test_predict_prefers_split_seed_over_training_seed(monkeypatch, tmp_path, capsys):
    rng_patients = np.concatenate([[f"P{i:02d}"] * (2 + i % 4) for i in range(30)])
    pair = next((a, b) for a in range(30) for b in range(30) if _n_test_slices(rng_patients, a) != _n_test_slices(rng_patients, b))
    patients = _predict_setup(monkeypatch, tmp_path, {"seed": pair[0], "split_seed": pair[1]})
    predict.main()
    out = capsys.readouterr().out
    assert f"{_n_test_slices(patients, pair[1])} slices" in out and f"{_n_test_slices(patients, pair[0])} slices" not in out


@pytest.fixture
def restore_determinism():
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False


def test_deterministic_flag_is_off_by_default_and_recorded(monkeypatch, tmp_path, restore_determinism):
    ck, _ = _run_train(monkeypatch, tmp_path)
    assert ck["deterministic"] is False and not torch.are_deterministic_algorithms_enabled()
    assert json.loads((tmp_path / "runs" / "run_config.json").read_text())["deterministic"] is False


def test_deterministic_training_is_bit_identical_and_recorded(monkeypatch, tmp_path, restore_determinism):
    outs = []
    for k in range(2):
        (tmp_path / f"r{k}").mkdir()
        ck, _ = _run_train(monkeypatch, tmp_path / f"r{k}", "--deterministic", "--seed", "7")
        outs.append(ck)
    assert torch.are_deterministic_algorithms_enabled()
    for key, v in outs[0]["model"].items():
        assert torch.equal(v, outs[1]["model"][key])
    cfg = json.loads((tmp_path / "r1" / "runs" / "run_config.json").read_text())
    assert outs[0]["deterministic"] is True and cfg["deterministic"] is True and cfg["args"]["seed"] == 7
    assert cfg["total_seconds"] >= 0 and "torch" in cfg


def test_multi_seed_run_uses_seeded_directories_and_summary(monkeypatch, tmp_path, restore_determinism):
    path, patients = _experiment_dataset(tmp_path)
    work = tmp_path / "work"
    argv = lambda cmd: ["channel_replication", cmd, "--data", str(path), "--workdir", str(work), "--epochs", "1", "--base", "4",
                        "--seeds", "1", "2", "--deterministic"]
    monkeypatch.setattr(sys, "argv", argv("groups")); cr.main()
    _run_in_process(monkeypatch)
    monkeypatch.setattr(sys, "argv", argv("run")); cr.main()
    for s in (1, 2):
        ck = torch.load(work / f"augmented_G1_s{s}" / "checkpoints" / "best.pt", map_location="cpu")
        assert ck["seed"] == s and ck["deterministic"] is True and ck["channel_repl_prob"] == 0.2
    monkeypatch.setattr(sys, "argv", argv("evaluate")); cr.main()
    summary = json.loads((work / "summary.json").read_text())
    entry = summary["G1/identical/pooled_dice"]
    assert entry["n_seeds"] == 2 and entry["baseline"]["sd"] is not None and 0 <= entry["seeds_augmented_better"] <= 2
    assert not any(p in (work / "summary.json").read_text() + (work / "holdout_results.json").read_text() for p in set(patients))
    # evaluation insists on matching metadata
    monkeypatch.setattr(sys, "argv", argv("evaluate")[:-1])        # drops --deterministic
    with pytest.raises(ValueError, match="deterministic"):
        cr.main()


def test_check_checkpoint_verifies_seed_and_determinism():
    group = ["P1", "P2"]
    ck = {"excluded_train_patients_sha256": patients_fingerprint(group), "split_seed": 42, "channel_repl_prob": 0.0,
          "seed": 43, "deterministic": True}
    cr.check_checkpoint(ck, group, "baseline", seed=43, deterministic=True)
    with pytest.raises(ValueError, match="seed"):
        cr.check_checkpoint(ck, group, "baseline", seed=44)
    with pytest.raises(ValueError, match="deterministic"):
        cr.check_checkpoint({**ck, "deterministic": False}, group, "baseline", seed=43, deterministic=True)
    cr.check_checkpoint({k: v for k, v in ck.items() if k != "deterministic"}, group, "baseline", seed=43, deterministic=False)  # old ckpt
