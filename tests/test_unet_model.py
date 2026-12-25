"""
Device selection, UNet3D and the Focal Tversky loss (microvasc/unet). Needs PyTorch (`unet`
extra), skipped without it. The GPU tests are skipped without CUDA.
"""
import copy
import importlib
import sys

import numpy as np
import pytest

import synthetic

torch = pytest.importorskip("torch")

from microvasc.unet import UNet3D
from microvasc.unet._device import resolve_device
from microvasc.unet._loss import FocalTverskyLoss, tversky_index

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")


def as_batch(array):
    """A 3D array as a float32 tensor of shape (1, 1, D, H, W)."""
    return torch.from_numpy(array.astype(np.float32))[None, None]


@pytest.fixture(scope="module")
def tube():
    mask = synthetic.capsule((32, 32, 32), (4, 6, 3), (27, 25, 28), 3.0)
    # image in [0, 1] and its label
    return as_batch(synthetic.render(mask, seed=3) / 255.0), as_batch(mask)


def set_available(monkeypatch, cuda, mps):
    """Make torch report CUDA and MPS as available or not."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


# Device selection

@pytest.mark.parametrize("cuda_ok, mps_ok, expected", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_default_device_order(monkeypatch, cuda_ok, mps_ok, expected):
    set_available(monkeypatch, cuda_ok, mps_ok)
    assert resolve_device() == torch.device(expected)


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
def test_device_given(device):
    assert resolve_device(device) == torch.device("cpu")


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
def test_unavailable_device(monkeypatch, device):
    set_available(monkeypatch, False, False)
    with pytest.raises(ValueError, match="not available"):
        resolve_device(device)


def test_bad_device():
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device("gpu")
    with pytest.raises(TypeError, match="device must be"):
        resolve_device(0)


@cuda
def test_cuda_index_out_of_range():
    with pytest.raises(ValueError, match="CUDA device"):
        resolve_device(f"cuda:{torch.cuda.device_count()}")


def test_import_error_names_the_extra(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("microvasc.unet")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"pip install microvasc\[unet\]"):
        importlib.import_module("microvasc.unet")


# Model

@pytest.mark.parametrize("shape", [(2, 1, 32, 32, 32), (1, 1, 16, 64, 64), (1, 1, 4, 8, 12)])
def test_output_shape(shape):
    torch.manual_seed(0)
    out = UNet3D(device="cpu")(torch.rand(shape))
    assert out.shape == shape
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_depth_and_channels():
    model = UNet3D(base_channels=4, depth=3, dropout=0.0, device="cpu")
    assert model(torch.rand(1, 1, 32, 32, 32)).shape == (1, 1, 32, 32, 32)
    assert model.encoders[-1][0].out_channels == 32
    with pytest.raises(ValueError, match="divisible by 8"):
        model(torch.rand(1, 1, 36, 32, 32))


@pytest.mark.parametrize("shape, match", [
    ((1, 32, 32, 32), "shape"), ((1, 2, 32, 32, 32), "shape"), ((1, 1, 30, 32, 32), "divisible by 4")])
def test_bad_input(shape, match):
    with pytest.raises(ValueError, match=match):
        UNet3D(device="cpu")(torch.rand(shape))


def test_input_must_be_a_tensor():
    with pytest.raises(TypeError, match="torch.Tensor"):
        UNet3D(device="cpu")(np.zeros((1, 1, 4, 4, 4), np.float32))


@pytest.mark.parametrize("kwargs, error", [
    ({"base_channels": 0}, ValueError), ({"depth": 0}, ValueError), ({"depth": 2.0}, TypeError),
    ({"dropout": 1.0}, ValueError), ({"dropout": -0.1}, ValueError)])
def test_bad_arguments(kwargs, error):
    with pytest.raises(error):
        UNet3D(device="cpu", **kwargs)


def test_parameters_on_cpu():
    assert {p.device for p in UNet3D(device="cpu").parameters()} == {torch.device("cpu")}


def test_config_rebuilds_the_same_network():
    torch.manual_seed(0)
    model = UNet3D(base_channels=8, depth=3, dropout=0.2, device="cpu").eval()
    assert model.config == {"base_channels": 8, "depth": 3, "dropout": 0.2}
    copy_ = UNet3D(**model.config, device="cpu").eval()
    copy_.load_state_dict(model.state_dict())
    x = torch.rand(1, 1, 16, 16, 16)
    torch.testing.assert_close(copy_(x), model(x))


# Loss values

def test_perfect_prediction():
    target = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    np.testing.assert_allclose(tversky_index(target, target), [1.0])
    assert FocalTverskyLoss()(torch.tensor([[30.0, -30.0, 30.0, -30.0]]), target).item() == pytest.approx(0, abs=1e-6)


def test_hand_computed_index():
    prob = torch.tensor([[0.9, 0.6, 0.2, 0.1]])
    target = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    # TP = 1.1, FP = 0.7, FN = 0.9
    np.testing.assert_allclose(tversky_index(prob, target, 0.3, 0.7), [2.1 / 2.94], rtol=1e-6)
    np.testing.assert_allclose(tversky_index(prob, target, 0.7, 0.3), [2.1 / 2.86], rtol=1e-6)
    np.testing.assert_allclose(tversky_index(prob, target, 0.5, 0.5, smooth=0.0), [2.2 / 3.8], rtol=1e-6)


def test_alpha_weights_false_positives_and_beta_false_negatives():
    target = torch.tensor([[1.0, 0.0]])
    only_fp = torch.tensor([[1.0, 1.0]])
    only_fn = torch.tensor([[0.0, 0.0]])
    assert tversky_index(only_fp, target, 0.9, 0.1) < tversky_index(only_fp, target, 0.1, 0.9)
    assert tversky_index(only_fn, target, 0.9, 0.1) > tversky_index(only_fn, target, 0.1, 0.9)
    # weight on the other error type has no effect
    torch.testing.assert_close(tversky_index(only_fp, target, 0.5, 0.0), tversky_index(only_fp, target, 0.5, 9.0))
    torch.testing.assert_close(tversky_index(only_fn, target, 0.0, 0.5), tversky_index(only_fn, target, 9.0, 0.5))


def test_index_is_per_sample():
    prob = torch.tensor([[0.9, 0.6, 0.2, 0.1], [1.0, 0.0, 1.0, 0.0]]).reshape(2, 1, 2, 2)
    target = torch.tensor([1.0, 0.0, 1.0, 0.0]).expand(2, 4).reshape(2, 1, 2, 2)
    np.testing.assert_allclose(tversky_index(prob, target), [2.1 / 2.9, 1.0], rtol=1e-6)


def test_loss_from_logits():
    torch.manual_seed(0)
    logits = torch.randn(3, 1, 4, 4, 4)
    target = (torch.rand(3, 1, 4, 4, 4) > 0.5).float()
    ti = tversky_index(torch.sigmoid(logits), target, 0.3, 0.7)
    torch.testing.assert_close(FocalTverskyLoss(0.3, 0.7)(logits, target), 1 - ti.mean())
    # the batch mean is taken before the power
    torch.testing.assert_close(FocalTverskyLoss(0.3, 0.7, gamma=2.0)(logits, target), (1 - ti.mean()) ** 2)
    torch.testing.assert_close(FocalTverskyLoss(0.3, 0.7, gamma=0.75)(logits, target), (1 - ti.mean()) ** 0.75)


def test_half_precision_is_computed_in_float32():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 4, 4, 4)
    target = (torch.rand(2, 1, 4, 4, 4) > 0.5).float()
    loss = FocalTverskyLoss()(logits.half(), target)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, FocalTverskyLoss()(logits.half().float(), target))


@pytest.mark.parametrize("kwargs", [{"alpha": -0.1}, {"beta": -0.1}, {"smooth": -1.0}, {"gamma": 0.0},
                                    {"alpha": float("nan")}])
def test_bad_loss_arguments(kwargs):
    with pytest.raises(ValueError):
        FocalTverskyLoss(**kwargs)


def test_bad_loss_shapes():
    with pytest.raises(ValueError, match="same shape"):
        tversky_index(torch.rand(1, 4), torch.rand(1, 5))
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        tversky_index(torch.rand(4), torch.rand(4))


# Gradients

def test_index_gradcheck():
    torch.manual_seed(0)
    prob = torch.rand(2, 5, dtype=torch.float64).clamp(0.05, 0.95).requires_grad_()
    target = (torch.rand(2, 5, dtype=torch.float64) > 0.5).double()
    assert torch.autograd.gradcheck(lambda p: tversky_index(p, target, 0.3, 0.7), (prob,))


def test_loss_gradcheck():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    target = (torch.rand(2, 5, dtype=torch.float64) > 0.5).double()
    assert torch.autograd.gradcheck(lambda x: FocalTverskyLoss(0.3, 0.7, gamma=1.5)(x, target), (logits,))


def test_every_parameter_gets_a_gradient(tube):
    torch.manual_seed(0)
    image, label = tube
    model = UNet3D(device="cpu")
    FocalTverskyLoss()(model(image.expand(2, -1, -1, -1, -1)), label.expand(2, -1, -1, -1, -1)).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_training_steps_lower_the_loss(tube):
    torch.manual_seed(0)
    image, label = tube
    model = UNet3D(dropout=0.0, device="cpu")
    loss_fn = FocalTverskyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        loss = loss_fn(model(image), label)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    # about 0.93 to 0.83 for seeds 0 to 4
    assert losses[-1] < losses[0] - 0.05


# GPU

@cuda
def test_cuda_matches_cpu(monkeypatch, tube):
    # TF32 convolutions would round to about 1e-3
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(0)
    image, label = tube
    cpu = UNet3D(device="cpu").eval()
    gpu = copy.deepcopy(cpu).to("cuda")
    assert {p.device.type for p in gpu.parameters()} == {"cuda"}
    with torch.no_grad():
        out_cpu = cpu(image)
        out_gpu = gpu(image.cuda())
    torch.testing.assert_close(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-4)
    loss = FocalTverskyLoss(0.3, 0.7, gamma=1.5)
    torch.testing.assert_close(loss(out_gpu, label.cuda()).cpu(), loss(out_cpu, label), atol=1e-5, rtol=1e-5)


@cuda
def test_model_on_cuda_by_name():
    model = UNet3D(device="cuda")
    assert {p.device.type for p in model.parameters()} == {"cuda"}
    assert model(torch.rand(1, 1, 16, 16, 16, device="cuda")).shape == (1, 1, 16, 16, 16)
