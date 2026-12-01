import numpy as np
import pytest
import torch

from roadleak.attribution import methods


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.act = torch.nn.ReLU()
        self.fc = torch.nn.Linear(4, 10)

    def forward(self, x):
        return self.fc(self.act(self.conv(x)).mean((2, 3)))


@pytest.mark.parametrize("method", ["integrated_gradients", "guided_backprop", "saliency", "grad_cam"])
def test_map_shape_and_determinism(method):
    torch.manual_seed(0)
    net = Net()
    x = torch.rand(2, 3, 32, 32)
    y = torch.tensor([1, 2])
    kw = {"layer": net.conv} if method == "grad_cam" else {}
    a = methods.attribution_maps(net, x, y, method, **kw)
    assert a.shape == (2, 1024) and np.isfinite(a).all()
    assert np.array_equal(a, methods.attribution_maps(net, x, y, method, **kw))


def test_random_ranking_is_seeded():
    assert np.array_equal(methods.random_ranking(2, 1024, 0), methods.random_ranking(2, 1024, 0))
    assert not np.array_equal(methods.random_ranking(2, 1024, 0), methods.random_ranking(2, 1024, 1))


def test_ig_completeness_is_small_at_64_steps():
    torch.manual_seed(0)
    net = Net()
    x = torch.rand(3, 3, 32, 32)
    target = torch.tensor([1, 2, 3])
    gap = methods.ig_completeness_gap(net, x, target, steps=64)
    assert gap.shape == (3,)
    assert np.nanmedian(gap) < 0.05


def test_a_coarse_step_count_shows_the_error_the_check_looks_for():
    """One step is the crudest Riemann sum, so the error must be visible; otherwise the check measures nothing."""
    torch.manual_seed(0)
    net = Net()
    x = torch.rand(3, 3, 32, 32)
    target = torch.tensor([1, 2, 3])
    coarse = methods.ig_completeness_gap(net, x, target, steps=1)
    fine = methods.ig_completeness_gap(net, x, target, steps=64)
    assert np.nanmedian(coarse) > 0.05, np.nanmedian(coarse)  # the check would ask for 128 steps here
    assert np.nanmedian(fine) < np.nanmedian(coarse), (np.nanmedian(fine), np.nanmedian(coarse))


def test_a_flat_model_gives_an_undefined_ratio_not_a_perfect_one():
    """f(x) == f(0) makes the completeness ratio undefined; a zero there would hide a failing image."""
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10, bias=False))
    torch.nn.init.zeros_(net[1].weight)
    x = torch.rand(2, 3, 32, 32)
    gap = methods.ig_completeness_gap(net, x, torch.tensor([1, 2]), steps=8)
    assert np.isnan(gap).all()


def test_ig_internal_batching_preserves_the_map():
    net = Net().eval()
    x = torch.rand(2, 3, 8, 8)
    target = torch.tensor([1, 2])
    expected = methods.attribution_maps(net, x, target, "integrated_gradients", ig_steps=8)
    actual = methods.attribution_maps(net, x, target, "integrated_gradients", ig_steps=8, internal_batch_size=2)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("device", ["mps", "cuda"])
@pytest.mark.parametrize("method", methods.METHODS)
def test_accelerator_maps_return_cpu_float64_arrays(device, method):
    available = torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()
    if not available:
        pytest.skip(f"{device} is unavailable")
    net = Net().to(device).eval()
    result = methods.attribution_maps(net, torch.rand(1, 3, 8, 8, device=device),
                                      torch.tensor([1], device=device), method, layer=net.conv, ig_steps=4)
    assert result.shape == (1, 64) and result.dtype == np.float64
    assert np.isfinite(result).all()


EXTRA = {"occlusion": {"window": 4, "stride": 2},
         "rise": {"n_masks": 64, "grid": 8, "p": 0.5, "seed": 0, "mask_batch": 16}}


class PatchNet(torch.nn.Module):
    """Class 1's logit is 6 (mean of the top-left 8x8 patch - 1), so a photo in [0.5, 1.5] sits near 0 and masking the patch drops it; every other logit is 0."""

    def forward(self, x):
        logits = torch.zeros(len(x), 3, dtype=x.dtype, device=x.device)
        logits[:, 1] = 6 * (x[:, :, :8, :8].mean((1, 2, 3)) - 1.0)
        return logits


@pytest.mark.parametrize("method", ["occlusion", "rise", "grad_cam_dense"])
def test_t10_map_shape_and_determinism(method):
    torch.manual_seed(0)
    net = Net()
    x = torch.rand(2, 3, 32, 32)
    y = torch.tensor([1, 2])
    kw = {"layer": net.conv} if method == "grad_cam_dense" else {}
    a = methods.attribution_maps(net, x, y, method, extra=EXTRA, **kw)
    assert a.shape == (2, 1024) and np.isfinite(a).all()
    assert np.array_equal(a, methods.attribution_maps(net, x, y, method, extra=EXTRA, **kw))


@pytest.mark.parametrize("method", ["occlusion", "rise"])
def test_t10_perturbation_maps_find_the_cue_the_model_reads(method):
    x = torch.rand(2, 3, 32, 32) + 0.5
    y = torch.tensor([1, 1])
    a = methods.attribution_maps(PatchNet(), x, y, method, extra=EXTRA).reshape(2, 32, 32)
    inside, outside = a[:, :8, :8].mean(), a[:, 16:, 16:].mean()
    assert inside > 1.3 * outside


def test_t10_a_perturbation_method_without_its_parameters_is_refused():
    with pytest.raises(ValueError, match="extra_methods"):
        methods.attribution_maps(PatchNet(), torch.rand(1, 3, 32, 32), torch.tensor([1]), "rise")
