"""Analytic CAM targets, Captum parity and spatial-control batching contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from captum.attr import GuidedGradCam, LayerAttribution, LayerGradCam

from roadleak.attribution import methods
from roadleak.steps import step3_run, step5_run


class TinyCAM(torch.nn.Module):
    def __init__(self, channels=2):
        super().__init__()
        self.layer = torch.nn.Conv2d(2, channels, 1, bias=False)
        self.relu = torch.nn.ReLU()
        self.fc = torch.nn.Linear(channels, 2, bias=False)
        self.batch_sizes = []
        with torch.no_grad():
            self.layer.weight.zero_()
            for i in range(channels):
                self.layer.weight[i, i % 2, 0, 0] = 1
            self.fc.weight.zero_()
            self.fc.weight[0, 0] = 2
            self.fc.weight[0, 1] = -1
            self.fc.weight[1, 0] = -1
            self.fc.weight[1, 1] = 2

    def forward(self, x):
        self.batch_sizes.append(len(x))
        return self.fc(self.relu(self.layer(x)).mean((-2, -1)))


class Pyramid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer2 = torch.nn.AvgPool2d(2)
        self.layer3 = torch.nn.AvgPool2d(2)
        self.layer4 = torch.nn.AvgPool2d(2)

    def forward(self, x):
        features = self.layer4(self.layer3(self.layer2(x)))
        value = features.mean((1, 2, 3))
        return torch.stack((value, -value), 1)


def image():
    return torch.tensor([[[[0., 1.], [2., 4.]], [[4., 2.], [1., 0.]]]])


def normalized(x):
    low = x.min()
    span = x.max() - low
    return (x - low) / span if span else torch.zeros_like(x)


def hook_counts(model):
    return [(len(module._forward_hooks), len(module._backward_hooks), len(module._forward_pre_hooks))
            for module in model.modules()]


@pytest.mark.parametrize("signed", [False, True])
def test_guided_grad_cam_matches_captum(signed):
    net = TinyCAM().eval()
    x = image().repeat(2, 1, 1, 1)
    target = torch.tensor([0, 1])
    before = hook_counts(net)
    expected = GuidedGradCam(net, net.layer).attribute(x.clone().requires_grad_(), target=target,
                                                       interpolate_mode="nearest").detach().double()
    expected = expected.sum(1) if signed else expected.abs().sum(1)
    actual = methods.attribution_maps(net, x, target, "guided_grad_cam", layer=net.layer, signed=signed)
    np.testing.assert_allclose(actual, expected.reshape(2, -1).numpy(), atol=1e-7)
    assert hook_counts(net) == before


@pytest.mark.parametrize("target", [0, 1])
def test_grad_cam_plus_plus_analytic_selected_logit(target):
    net = TinyCAM().eval()
    x = image()
    # Target 0 has positive derivative only for channel 0; target 1 only for
    # channel 1. Eq.19's positive weight is constant within that channel, so
    # final spatial normalization must exactly recover its spatial pattern.
    expected = normalized(x[0, target]).reshape(1, -1).numpy()
    before = hook_counts(net)
    actual = methods.attribution_maps(net, x, torch.tensor([target]), "grad_cam_plus_plus", layer=net.layer)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert hook_counts(net) == before
    assert all(parameter.grad is None for parameter in net.parameters())


@pytest.mark.parametrize("target", [0, 1])
def test_score_cam_analytic_logit_channel_softmax(target):
    net = TinyCAM().eval()
    x = image()
    masks = torch.stack([normalized(channel) for channel in x[0]])
    # Independent explicit masked forwards, then softmax across channels (not
    # classes). This also distinguishes the selected target from argmax.
    scores = torch.stack([net(x * mask)[0, target] for mask in masks])
    expected = normalized((scores.softmax(0)[:, None, None] * x[0]).sum(0).relu())
    before = hook_counts(net)
    actual = methods.attribution_maps(net, x, torch.tensor([target]), "score_cam", layer=net.layer)
    np.testing.assert_allclose(actual, expected.detach().reshape(1, -1).numpy(), atol=1e-6)
    assert hook_counts(net) == before

def test_grad_cam_plus_plus_weights_follow_equation_19():
    net = TinyCAM().eval()
    with torch.no_grad():
        net.fc.weight[0] = torch.tensor([2., 1.])
    x = image()
    # Four spatial cells: d(logit)/d(A0)=1/2, d(logit)/d(A1)=1/4.
    # alpha_k = g_k^2 / (2*g_k^2 + sum(A_k)*g_k^3 + 1e-6),
    # w_k = sum_ij(alpha_k * ReLU(g_k)). Both channels contribute.
    weights = torch.tensor([
        4 * 0.5 ** 3 / (2 * 0.5 ** 2 + 7 * 0.5 ** 3 + 1e-6),
        4 * 0.25 ** 3 / (2 * 0.25 ** 2 + 7 * 0.25 ** 3 + 1e-6),
    ])
    expected = normalized((weights[:, None, None] * x[0]).sum(0))
    actual = methods.attribution_maps(net, x, torch.tensor([0]), "grad_cam_plus_plus", layer=net.layer)
    np.testing.assert_allclose(actual, expected.reshape(1, -1).numpy(), atol=1e-6)


def test_score_cam_limits_masked_forward_batches_to_32():
    net = TinyCAM(channels=70).eval()
    result = methods.attribution_maps(net, image().repeat(2, 1, 1, 1), torch.tensor([0, 1]),
                                      "score_cam", layer=net.layer)
    assert result.shape == (2, 4) and np.isfinite(result).all()
    assert max(net.batch_sizes) <= 32
    assert net.batch_sizes.count(32) == 4


@pytest.mark.parametrize("method", ["grad_cam_plus_plus", "score_cam"])
def test_constant_activation_has_zero_normalized_cam(method):
    net = TinyCAM().eval()
    result = methods.attribution_maps(net, torch.ones(1, 2, 2, 2), torch.tensor([0]), method, layer=net.layer)
    np.testing.assert_array_equal(result, np.zeros((1, 4)))


@pytest.mark.parametrize("method,cell_width", [("block_random", 8), ("block_random_layer3", 4),
                                               ("block_random_layer2", 2)])
def test_block_controls_are_native_grid_constant_and_id_seeded(method, cell_width):
    net = Pyramid()
    x = torch.rand(3, 2, 32, 32)
    target = torch.zeros(3, dtype=torch.long)
    ids = [8, 42, 3]
    options = {"layer": net.layer4, "tie_seed": 17}
    full = methods.attribution_maps(net, x, target, method, pair_ids=ids, **options)
    chunked = np.concatenate([methods.attribution_maps(net, x[i:i+1], target[i:i+1], method,
                                                       pair_ids=ids[i:i+1], **options) for i in range(3)])
    np.testing.assert_array_equal(full, chunked)
    reordered = methods.attribution_maps(net, x.flip(0), target, method, pair_ids=ids[::-1], **options)
    np.testing.assert_array_equal(full[::-1], reordered)
    pixels = full.reshape(3, 32, 32)
    for y in range(0, 32, cell_width):
        for z in range(0, 32, cell_width):
            block = pixels[:, y:y+cell_width, z:z+cell_width]
            assert np.all(block == block[:, :1, :1])
    changed = methods.attribution_maps(net, x, target, method, pair_ids=ids, layer=net.layer4, tie_seed=18)
    assert not np.array_equal(full, changed)
    assert not np.array_equal(full[0], full[1])
    assert all(value == (0, 0, 0) for value in hook_counts(net))


def test_block_control_refuses_missing_identity_or_seed():
    net = Pyramid()
    with pytest.raises(ValueError, match="pair ID"):
        methods.attribution_maps(net, torch.ones(1, 2, 32, 32), torch.tensor([0]),
                                 "block_random", layer=net.layer4)


@pytest.mark.parametrize("method,layer_name", [("grad_cam", "layer4"), ("grad_cam_layer3", "layer3"),
                                               ("grad_cam_layer2", "layer2")])
def test_explicit_layer_cam_matches_captum_as_is(method, layer_name):
    net = Pyramid().eval()
    x = torch.rand(2, 2, 32, 32, requires_grad=True)
    target = torch.tensor([0, 1])
    expected = LayerAttribution.interpolate(LayerGradCam(net, getattr(net, layer_name)).attribute(x, target=target),
                                             (32, 32)).detach().reshape(2, -1).double().numpy()
    actual = methods.attribution_maps(net, x, target, method, layer=net.layer4)
    np.testing.assert_array_equal(actual, expected)
    assert actual[1].max() < 0  # retain negative evidence rather than ReLU


@pytest.mark.parametrize("kind", ["grad_cam", "block_random"])
def test_multilayer_is_mean_of_matched_layer_maps(kind):
    net = Pyramid().eval()
    x = torch.rand(2, 2, 32, 32)
    target = torch.tensor([0, 1])
    options = {"layer": net.layer4, "pair_ids": [2, 9], "tie_seed": 7}
    names = [kind + "_layer2", kind + "_layer3", kind]
    components = [methods.attribution_maps(net, x, target, name, **options) for name in names]
    if kind == "grad_cam":
        components = [a / np.max(np.abs(a), axis=1, keepdims=True) for a in components]
    expected = np.mean(components, axis=0)
    actual = methods.attribution_maps(net, x, target, kind + "_multilayer", **options)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_step5_controls_are_independent_of_pipeline_chunk_size(monkeypatch):
    net = Pyramid().eval()
    pairs = [SimpleNamespace(id=i, label=0, shortcut=np.ones((2, 32, 32))) for i in [11, 2, 33]]
    monkeypatch.setattr(step5_run, "network", lambda *_: net)
    monkeypatch.setattr(step5_run, "_normalize", lambda x, _: x)
    v1 = {"grad_cam_layer": "layer4", "channel_sum": {"main": "abs"}, "tie_seed": 4}
    monkeypatch.setattr(step5_run, "ATTR_BATCH", 2)
    first, = step5_run.generate_rankings(None, None, "cpu", pairs, ["block_random"], 4, v1)
    monkeypatch.setattr(step5_run, "ATTR_BATCH", 1)
    second, = step5_run.generate_rankings(None, None, "cpu", pairs, ["block_random"], 4, v1)
    np.testing.assert_array_equal(first.maps, second.maps)


def test_step3_accepts_cam_family_and_matches_step5(monkeypatch):
    net = Pyramid().eval()
    pairs = [SimpleNamespace(id=i, label=0, shortcut=np.ones((2, 32, 32))) for i in [11, 2, 33]]
    for module in (step3_run, step5_run):
        monkeypatch.setattr(module, "network", lambda *_: net)
        monkeypatch.setattr(module, "_normalize", lambda x, _: x)
    monkeypatch.setattr(step3_run, "ig_completeness_gap", lambda *a, **k: np.zeros(1))
    v1 = {"grad_cam_layer": "layer4", "channel_sum": {"main": "abs"}, "tie_seed": 4,
          "integrated_gradients": {"steps": 4, "fallback_steps": 8, "check_photos": 1,
                                   "completeness_median_max": 0.05}}
    names = ["block_random", "grad_cam_layer3", "grad_cam_multilayer"]
    pilot, _ = step3_run.pilot_maps(None, None, "cpu", pairs, names, v1)
    main = step5_run.generate_rankings(None, None, "cpu", pairs, names, 4, v1)
    for a, b in zip(pilot, main, strict=True):
        assert a.name == b.name and a.sha256 == b.sha256


def test_custom_cam_hook_removed_when_forward_raises():
    net = TinyCAM().eval()
    def fail(_module, _inputs, _output):
        raise RuntimeError("broken head")
    external = net.fc.register_forward_hook(fail)
    before = hook_counts(net)
    try:
        for method in ("grad_cam_plus_plus", "score_cam", "block_random"):
            with pytest.raises(RuntimeError, match="broken head"):
                methods.attribution_maps(net, image(), torch.tensor([0]), method, layer=net.layer,
                                         pair_ids=[1], tie_seed=2)
            assert hook_counts(net) == before
    finally:
        external.remove()

