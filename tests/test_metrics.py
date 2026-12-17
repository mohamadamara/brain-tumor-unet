import pytest
import torch

from src.metrics import DiceBCELoss, dice_score, per_slice_dice, pixel_accuracy


def t(values):
    return torch.tensor(values, dtype=torch.float32)


def test_dice_known_values():
    true = t([1, 1, 0, 0])
    assert dice_score(true, true) == pytest.approx(1.0)  # perfect overlap
    assert dice_score(t([1, 0, 0, 0]), true) == pytest.approx(2 * 1 / (1 + 2), abs=1e-5)  # 2/3
    assert dice_score(t([1, 0, 1, 0]), t([1, 1, 0, 0])) == pytest.approx(0.5, abs=1e-5)


def test_dice_no_overlap_is_zero():
    assert dice_score(t([1, 1, 0, 0]), t([0, 0, 1, 1])) == pytest.approx(0.0, abs=1e-5)


def test_dice_empty_cases():
    empty = torch.zeros(4)
    assert dice_score(empty, empty) == 1.0  # nothing predicted, nothing there
    assert dice_score(empty, t([1, 0, 0, 0])) == pytest.approx(0.0, abs=1e-5)  # "always no tumor" finds nothing
    assert dice_score(t([1, 0, 0, 0]), empty) == pytest.approx(0.0, abs=1e-5)  # pure false alarm


def test_dice_is_pooled_over_all_pixels():
    # slice 0: perfect 2-pixel tumor, slice 1: 2 missed tumor pixels -> pooled 2*2/(2+4) = 2/3
    pred = t([[1, 1], [0, 0]])
    true = t([[1, 1], [1, 1]])
    assert dice_score(pred, true) == pytest.approx(2 / 3, abs=1e-5)


def test_per_slice_dice_values():
    pred = t([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    true = t([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0]])
    d = per_slice_dice(pred, true)
    assert d.shape == (4,)
    assert d.tolist() == pytest.approx([1.0, 1.0, 0.0, 0.0])  # perfect, empty-vs-empty, missed, no overlap


def test_per_slice_dice_accepts_image_shaped_masks():
    m = torch.zeros(3, 1, 8, 8)
    m[1, 0, :2, :2] = 1
    d = per_slice_dice(m, m)
    assert d.tolist() == [1.0, 1.0, 1.0]


def test_pixel_accuracy_is_fooled_by_empty_prediction():
    true = torch.zeros(100)
    true[:2] = 1
    assert pixel_accuracy(torch.zeros(100), true) == pytest.approx(0.98)  # 98% "accurate"...
    assert dice_score(torch.zeros(100), true) == pytest.approx(0.0, abs=1e-5)  # ...with Dice 0
    assert pixel_accuracy(true, true) == 1.0


def test_loss_is_low_for_confident_correct_and_high_for_wrong():
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:5, 2:5] = 1
    good = (target * 20 - 10)   # logits +10 on tumor, -10 elsewhere
    bad = -good
    loss = DiceBCELoss()
    assert loss(good, target).item() < 0.01
    assert loss(bad, target).item() > loss(good, target).item() + 1.0


def test_loss_backward_gives_finite_gradients():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 8, 8, requires_grad=True)
    target = (torch.rand(2, 1, 8, 8) > 0.8).float()
    loss = DiceBCELoss()(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_loss_with_empty_target_is_finite():
    logits = torch.randn(2, 1, 8, 8, requires_grad=True)
    loss = DiceBCELoss()(logits, torch.zeros(2, 1, 8, 8))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
