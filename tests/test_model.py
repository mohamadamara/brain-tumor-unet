import torch

from src.metrics import DiceBCELoss
from src.model import UNet


def test_unet_output_shape_is_one_logit_per_pixel():
    model = UNet(in_channels=3, out_channels=1, base=4).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 1, 32, 32)


def test_unet_train_step_produces_finite_gradients():
    torch.manual_seed(0)
    model = UNet(base=4)
    x = torch.randn(4, 3, 32, 32)
    y = (torch.rand(4, 1, 32, 32) > 0.9).float()
    loss = DiceBCELoss()(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_unet_default_parameter_count():
    # the README documents 1.94M parameters for base=16
    n = sum(p.numel() for p in UNet(base=16).parameters())
    assert 1.9e6 < n < 2.0e6
