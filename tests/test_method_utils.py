"""Numerical checks of attribution and pre-lock components, without training."""

import copy

import numpy as np
import pytest
import torch
import torchvision
from quantus.functions.perturb_func import noisy_linear_imputation as nli
from torch import nn

from roadleak.attribution import METHODS, attribution_map
from roadleak.imputation import counterfactual_components
from roadleak.ranking import erased_indices, pixel_ranking


class ToyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(
                torch.tensor([[1.0, 2.0, -1.0], [-2.0, 1.0, 1.0]])[:, :, None, None]
            )
            self.fc.weight.copy_(torch.tensor([[1.0, -2.0], [-1.0, 3.0]]))

    def forward(self, x):
        return self.fc(self.relu(self.conv(x)).mean((2, 3)))


@pytest.mark.parametrize(
    "method", ["saliency", "guided_backprop", "integrated_gradients"]
)
@pytest.mark.parametrize("reduction", ["sum", "abs_sum"])
def test_pixel_attributions_match_analytic_gradient(method, reduction):
    model = ToyCNN().eval()
    x = torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(0))
    targets = torch.tensor([0, 1])
    weights = model.fc.weight[targets, :, None, None]
    if method == "guided_backprop":
        weights = weights.clamp_min(0)
    downstream = weights * (model.conv(x) > 0) / 16
    expected = torch.einsum("nohw,oc->nchw", downstream, model.conv.weight[:, :, 0, 0])
    if method == "integrated_gradients":
        expected = expected * x
        # This bias-free ReLU network is homogeneous: IG must sum to f(x)-f(0).
        torch.testing.assert_close(
            expected.sum((1, 2, 3)), model(x)[torch.arange(2), targets]
        )
    if reduction == "abs_sum":
        expected = expected.abs()
    with torch.no_grad():
        result = attribution_map(
            model, x, targets, method, reduction=reduction, n_steps=16
        )
    torch.testing.assert_close(result, expected.sum(1))
    assert not result.requires_grad and not x.requires_grad
    assert all(p.grad is None for p in model.parameters())


def test_gradcam_matches_analytic_channel_weighted_map():
    model = ToyCNN().eval()
    x = torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(1))
    targets = torch.tensor([0, 1])
    activations = model.relu(model.conv(x))
    expected = (
        (activations * model.fc.weight[targets, :, None, None] / 16).sum(1).clamp_min(0)
    )
    result = attribution_map(model, x, targets, "gradcam", layer=model.relu)
    torch.testing.assert_close(result, expected)


class GuidedReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp_min(0)

    @staticmethod
    def backward(ctx, gradient):
        return gradient.clamp_min(0) * (ctx.saved_tensors[0] > 0)


class GuidedReLU(nn.Module):
    def forward(self, x):
        return GuidedReLUFunction.apply(x)


def test_guided_backprop_resnet_reused_relu_matches_independent_backward():
    """Check reused/inplace torchvision ReLUs against explicit guided derivatives."""
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = torchvision.models.resnet18(num_classes=10).eval()
    reference = copy.deepcopy(model)
    for module in reference.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.ReLU):
                setattr(module, name, GuidedReLU())
    x = torch.randn(
        1, 3, 32, 32, generator=torch.Generator().manual_seed(8), requires_grad=True
    )
    torch.testing.assert_close(model(x), reference(x))
    (gradient,) = torch.autograd.grad(reference(x)[0, 3], x)
    result = attribution_map(model, x, 3, "guided_backprop", reduction="sum")
    torch.testing.assert_close(result, gradient.sum(1), atol=1e-5, rtol=1e-4)
    # Captum must remove its hooks after attribution.
    assert all(not m._forward_hooks and not m._backward_hooks for m in model.modules())


def test_all_methods_random_reproducibility_and_spatial_cam():
    with torch.random.fork_rng():
        torch.manual_seed(1)
        model = torchvision.models.resnet18(num_classes=10).eval()
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.eval()
    x = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    rng = torch.random.get_rng_state()
    maps = {
        method: attribution_map(
            model,
            x,
            3,
            method,
            n_steps=4,
            internal_batch_size=2,
            layer=model.layer4,
            seed=12,
        )
        for method in METHODS
    }
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert all(
        a.shape == (1, 32, 32) and torch.isfinite(a).all() for a in maps.values()
    )
    assert torch.equal(maps["random"], attribution_map(model, x, 3, "random", seed=12))
    assert not torch.equal(
        maps["random"], attribution_map(model, x, 3, "random", seed=13)
    )


def test_ranking_ties_and_nested_spatial_indices():
    scores = np.zeros((32, 32))
    scores[0, 0] = 10
    order = pixel_ranking(scores, seed=9)
    np.testing.assert_array_equal(order, pixel_ranking(scores, seed=9))
    assert not np.array_equal(order, pixel_ranking(scores, seed=10))
    assert order[0] == 0
    for k in (0, 1, 30, 99):
        indices = erased_indices(order, k)
        assert len(indices) == int(1024 * k / 100)
        np.testing.assert_array_equal(indices, order[: len(indices)])
    # Ties cannot reverse the strict ordering of signed scores.
    signed = np.array([[-1.0, -3.0], [2.0, 0.0]])
    np.testing.assert_array_equal(pixel_ranking(signed, seed=0), [2, 3, 0, 1])


@pytest.mark.parametrize("count", [0, 1, 19, 63])
@pytest.mark.parametrize("sigma", [0.01, 0.1])
def test_counterfactual_components_against_quantus(count, sigma):
    rng = np.random.default_rng(1)
    clean = rng.random((3, 8, 8))
    marked = clean.copy()
    marked[:, 4:, 4:] += 0.2
    indices = rng.choice(64, count, replace=False)
    state = np.random.get_state()
    filled, leaked = counterfactual_components(
        clean, marked, indices, sigma=sigma, seed=6
    )
    after = np.random.get_state()
    assert all(np.array_equal(a, b) for a, b in zip(state, after))
    assert filled.dtype == leaked.dtype == np.float64
    kept = np.setdiff1d(np.arange(64), indices)
    np.testing.assert_array_equal(
        filled.reshape(3, -1)[:, kept], marked.reshape(3, -1)[:, kept]
    )
    assert np.count_nonzero(leaked.reshape(3, -1)[:, kept]) == 0
    if count > 1:
        # Compare decomposition without constructing a pre-lock model input.
        try:
            expected_cf = nli(clean, indices, noise=0).reshape(3, -1)[:, indices]
            gap = nli(marked, indices, noise=0).reshape(3, -1)[:, indices] - expected_cf
        finally:
            np.random.set_state(state)
        np.testing.assert_allclose(leaked.reshape(3, -1)[:, indices], gap, atol=1e-12)
        epsilon = np.random.default_rng(6).standard_normal((3, count))
        np.testing.assert_allclose(
            filled.reshape(3, -1)[:, indices], expected_cf + sigma * epsilon
        )
    elif count == 1:
        # An interior/corner singleton is the weighted average of its valid neighbours.
        row, col = divmod(int(indices[0]), 8)
        neighbours = [
            (dr, dc, 1 if dr and dc else 2)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if dr or dc
        ]
        valid = [
            (row + dr, col + dc, w)
            for dr, dc, w in neighbours
            if 0 <= row + dr < 8 and 0 <= col + dc < 8
        ]
        average = sum(clean[:, r, c] * w for r, c, w in valid) / sum(
            w for _, _, w in valid
        )
        epsilon = np.random.default_rng(6).standard_normal((3, 1))[:, 0]
        np.testing.assert_allclose(filled[:, row, col], average + sigma * epsilon)
    else:
        np.testing.assert_array_equal(filled, marked)
    repeat = counterfactual_components(clean, marked, indices, sigma=sigma, seed=6)
    for a, b in zip((filled, leaked), repeat):
        np.testing.assert_array_equal(a, b)


def test_zero_leaked_part_and_float32_inputs():
    clean = np.random.default_rng(2).random((3, 8, 8)).astype(np.float32)
    marked = clean.copy()
    marked[:, 6:, 6:] += 0.3
    indices = np.array([r * 8 + c for r in range(6, 8) for c in range(6, 8)])
    filled, leaked = counterfactual_components(
        clean, marked, indices, sigma=0.01, seed=0
    )
    assert filled.dtype == np.float64
    assert np.count_nonzero(leaked) == 0
    # Watermark fully erased: identical components, including the same noise.
    expected, _ = counterfactual_components(clean, clean, indices, sigma=0.01, seed=0)
    np.testing.assert_array_equal(filled, expected)


def test_reject_invalid_inputs():
    model = ToyCNN().eval()
    x = torch.ones(1, 3, 4, 4)
    for method, kwargs in [
        ("unknown", {}),
        ("random", {}),
        ("gradcam", {}),
        ("integrated_gradients", {}),
    ]:
        with pytest.raises(ValueError):
            attribution_map(model, x, 0, method, **kwargs)
    with pytest.raises(ValueError, match="eval"):
        attribution_map(model.train(), x, 0, "saliency")
    for invalid in ([0, 0], [-1], [64], list(range(64)), [1.5]):
        with pytest.raises(ValueError):
            counterfactual_components(
                np.ones((3, 8, 8)),
                np.ones((3, 8, 8)),
                np.array(invalid),
                sigma=0.01,
                seed=0,
            )
    with pytest.raises(ValueError):
        pixel_ranking(np.array([[np.nan]]), seed=0)
    with pytest.raises(ValueError):
        erased_indices(np.array([0, 0]), 50)
    with pytest.raises(ValueError):
        erased_indices(np.arange(4), 100)
