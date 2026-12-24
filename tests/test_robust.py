import copy

import numpy as np
import pytest
import torch

from src.robust import FLAIR, augment, neighbour_table, normalize_volumes, predict_probs, remove_small_blobs, report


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


def run_train_best(data, tmp_path, monkeypatch, name, *extra):
    import sys

    import train_best

    images, masks, patients = data
    np.savez(tmp_path / "d.npz", images=images, masks=masks, patients=patients)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_best.py", "--data", "d.npz", "--epochs", "1", "--base", "4",
                                      "--batch-size", "4", "--name", name, *extra])
    train_best.main()
    return torch.load(f"checkpoints/{name}.pt", weights_only=True)  # no map_location on purpose


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps", "gpu"])
def test_train_best_rejects_a_device_it_cannot_use(device, synthetic_data, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        run_train_best(synthetic_data, tmp_path, monkeypatch, "t", "--device", device)
    err = capsys.readouterr().err
    assert "--device" in err and "unrecognized" not in err
    assert not (tmp_path / "checkpoints").exists()


def test_train_best_stays_on_the_cpu_by_default(synthetic_data, monkeypatch, tmp_path):
    gpu_peak = lambda: torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0  # noqa: E731
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = gpu_peak()
    default = run_train_best(synthetic_data, tmp_path, monkeypatch, "a")["model"]
    assert gpu_peak() == before  # nothing was put on the GPU
    explicit = run_train_best(synthetic_data, tmp_path, monkeypatch, "b", "--device", "cpu")["model"]
    assert all(v.device.type == "cpu" and torch.equal(v, explicit[k]) for k, v in default.items())


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@needs_cuda
def test_train_best_on_cuda_uses_the_gpu_and_saves_a_cpu_checkpoint(synthetic_data, monkeypatch, tmp_path):
    import predict_best

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.max_memory_allocated()
    ck = run_train_best(synthetic_data, tmp_path, monkeypatch, "g", "--device", "cuda")
    assert torch.cuda.max_memory_allocated() > before
    assert all(v.device.type == "cpu" for v in ck["model"].values())
    images, masks, patients = synthetic_data
    assert predict_best.segment(images, patients, ["checkpoints/g.pt"]).shape == masks.shape


@needs_cuda
def test_predictions_match_between_cpu_and_gpu_models():
    from src.model import UNet

    torch.manual_seed(0)
    model = UNet(in_channels=9, base=4).eval()
    p = np.array(["A"] * 5)
    vol = np.random.default_rng(0).standard_normal((5, 3, 32, 32)).astype(np.float16)
    table = neighbour_table(p, 3)
    cpu = predict_probs([model], vol, table, np.arange(5), batch=2)
    gpu = predict_probs([copy.deepcopy(model).cuda()], vol, table, np.arange(5), batch=2)
    assert gpu.shape == cpu.shape == (5, 32, 32) and gpu.dtype == cpu.dtype
    np.testing.assert_allclose(gpu, cpu, atol=1e-5)


@pytest.fixture
def restore_determinism(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)  # set by deterministic mode; undone afterwards
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    yield
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.benchmark = before[1]


@pytest.mark.parametrize("context", ["1", "3"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
def test_deterministic_runs_with_one_seed_are_identical(device, context, synthetic_data, monkeypatch, tmp_path, restore_determinism):
    args = ("--deterministic", "--device", device, "--context", context)
    a = run_train_best(synthetic_data, tmp_path, monkeypatch, "a", *args)
    b = run_train_best(synthetic_data, tmp_path, monkeypatch, "b", *args)
    assert torch.are_deterministic_algorithms_enabled() and a["deterministic"] is True
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())


def test_deterministic_mode_is_off_by_default(synthetic_data, monkeypatch, tmp_path, restore_determinism):
    torch.use_deterministic_algorithms(False)
    assert run_train_best(synthetic_data, tmp_path, monkeypatch, "t")["deterministic"] is False
    assert not torch.are_deterministic_algorithms_enabled()
