"""Pin the Quantus 0.6.0 and Captum behaviour that docs/experiment.md relies on.

Tests named `test_quantus_defect_*` assert a known defect. If one starts failing after a
dependency update, the defect is fixed upstream: update docs/experiment.md §2 and this file.
"""

import numpy as np
import pytest
import quantus
import torch
import torchvision
from captum.attr import GuidedBackprop, IntegratedGradients, LayerGradCam, Saliency
from quantus.functions.perturb_func import noisy_linear_imputation as nli

SIGMA = 0.01


@pytest.fixture(autouse=True)
def _restore_numpy_global_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _toy(dtype):
    rng = np.random.default_rng(0)
    x = rng.random((3, 32, 32)).astype(dtype)
    delta = np.zeros_like(x)
    delta[:, 24:, 24:] = 0.3
    idx = rng.choice(1024, size=300, replace=False)
    return x, delta, idx


def _removed(arr, idx):
    return arr.reshape(arr.shape[0], -1)[:, idx]


def test_quantus_version():
    assert quantus.__version__ == "0.6.0"


def test_nli_is_noise_free_solve_plus_seeded_noise():
    """Planned construction: Quantus NLI == solve with noise=0, then sigma * randn(C, |idx|) added at idx."""
    x, _, idx = _toy(np.float64)
    np.random.seed(7)
    quantus_fill = nli(x, idx, noise=SIGMA)
    np.random.seed(7)
    noise = np.random.randn(3, len(idx))
    ours = nli(x, idx, noise=0.0).reshape(3, -1)
    ours[:, idx] += SIGMA * noise
    assert np.abs(quantus_fill.reshape(3, -1) - ours).max() < 1e-12


def test_nli_keeps_unmasked_pixels():
    x, _, idx = _toy(np.float64)
    kept = np.setdiff1d(np.arange(1024), idx)
    assert np.array_equal(_removed(nli(x, idx, noise=SIGMA), kept), _removed(x, kept))


def test_leak_identity_float64():
    """Imputation policy (docs §2): imputations are computed and stored in float64, where L(x') - L(x) == L(delta)."""
    x, delta, idx = _toy(np.float64)
    gap = _removed(nli(x + delta, idx, noise=0.0), idx) - _removed(
        nli(x, idx, noise=0.0), idx
    )
    assert np.abs(gap - _removed(nli(delta, idx, noise=0.0), idx)).max() < 1e-9


def test_leak_identity_breaks_in_float32():
    """Why the policy exists: Quantus writes the solve back in the input dtype, so float32 misses 1e-9."""
    x, delta, idx = _toy(np.float32)
    gap = _removed(nli(x + delta, idx, noise=0.0), idx) - _removed(
        nli(x, idx, noise=0.0), idx
    )
    assert np.abs(gap - _removed(nli(delta, idx, noise=0.0), idx)).max() > 1e-9


class _Linear(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc = torch.nn.Linear(channels * 8 * 8, 4)

    def forward(self, x):
        return self.fc(x.flatten(1))


def _road(x, y, a, model, batch_size):
    metric = quantus.ROAD(percentages=[50, 90], disable_warnings=True)
    return metric(
        model=model,
        x_batch=x,
        y_batch=y,
        a_batch=a,
        device="cpu",
        batch_size=batch_size,
    )


def _batch(channels, n=32):
    torch.manual_seed(0)
    model = _Linear(channels).eval()
    x = np.random.default_rng(1).random((n, channels, 8, 8)).astype(np.float32)
    y = model(torch.from_numpy(x)).argmax(1).numpy()
    a = np.random.default_rng(2).random((n, 1, 8, 8)).astype(np.float32)
    return model, x, y, a


def test_quantus_road_runs_on_single_channel():
    """Positive control for the RGB defect below: same harness, one channel."""
    model, x, y, a = _batch(channels=1)
    assert set(_road(x, y, a, model, batch_size=32)) == {50, 90}


@pytest.mark.parametrize("a_shape", [(32, 8, 8), (32, 1, 8, 8), (32, 3, 8, 8)])
def test_quantus_defect_road_fails_on_rgb(a_shape):
    """Map indices are built over C*H*W (or a_size = C*H*W for 3-channel maps) but NLI indexes H*W pixels."""
    model, x, y, _ = _batch(channels=3)
    a = np.random.default_rng(2).random(a_shape).astype(np.float32)
    with pytest.raises(IndexError, match="out of bounds for axis 0 with size 64"):
        _road(x, y, a, model, batch_size=32)


def test_quantus_defect_road_aggregates_first_batch_only():
    """custom_postprocess averages evaluation_scores[0]; later batches are dropped silently."""
    model, x, y, a = _batch(channels=1)
    y[16:] = (y[16:] + 1) % 4  # second half always wrong
    assert _road(x, y, a, model, batch_size=32) != _road(x, y, a, model, batch_size=16)


@pytest.mark.parametrize("method", [IntegratedGradients, GuidedBackprop, Saliency])
def test_captum_pixel_methods_on_resnet18(method):
    model = torchvision.models.resnet18(num_classes=10).eval()
    x = torch.rand(2, 3, 32, 32)
    attr = method(model).attribute(x, target=torch.tensor([1, 2]))
    assert attr.shape == (2, 3, 32, 32)


def test_torchvision_resnet18_gradcam_is_1x1_on_cifar():
    """Basis for the ResNet-18 variant decision in docs §5."""
    model = torchvision.models.resnet18(num_classes=10).eval()
    cam = LayerGradCam(model, model.layer4).attribute(
        torch.rand(2, 3, 32, 32), target=torch.tensor([1, 2])
    )
    assert cam.shape == (2, 1, 1, 1)
