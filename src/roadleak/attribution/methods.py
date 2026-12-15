"""Attribution maps: one (N, H*W) importance array per method (docs/experiment.md 2, 5).

`random_ranking` is the control ranking, not a method (GLOSSARY.md). `ig_completeness_gap` is the Step 3 acceptance check for
Integrated Gradients: the summed attribution must add up to the output difference from the zero baseline, and
docs/experiment.md 5절 says a median error above 5% means 128 steps instead of 64.
Original methods and Guided Grad-CAM use Captum; auxiliary CAM formulas and
their source references live in cam.py. SUPPORTED_METHODS is the opt-in registry,
while METHODS stays the original four-method verdict family.
"""

import numpy as np
import torch
from captum.attr import (
    GuidedBackprop,
    GuidedGradCam,
    IntegratedGradients,
    LayerAttribution,
    LayerGradCam,
    Saliency,
)

from roadleak.attribution.cam import block_random_maps, grad_cam_plus_plus, score_cam

METHODS = ("integrated_gradients", "guided_backprop", "saliency", "grad_cam")
# METHODS is the original four-method verdict family; never expand it implicitly.
CAM_METHODS = (
    "grad_cam", "guided_grad_cam", "grad_cam_plus_plus", "score_cam",
    "grad_cam_layer3", "grad_cam_layer2", "grad_cam_multilayer",
    "block_random", "block_random_layer3", "block_random_layer2", "block_random_multilayer",
)
SUPPORTED_METHODS = METHODS + tuple(name for name in CAM_METHODS if name not in METHODS)


def _cam_layers(model, method, layer):
    if method.endswith("_multilayer"):
        return tuple(model.get_submodule(name) for name in ("layer2", "layer3", "layer4"))
    for name in ("layer2", "layer3"):
        if method.endswith("_" + name):
            return (model.get_submodule(name),)
    if layer is None:
        raise ValueError(f"{method} needs a layer")
    return (layer,)


def random_ranking(n: int, n_pix: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((n, n_pix))


def attribution_maps(
    model: torch.nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    method: str,
    *,
    layer: torch.nn.Module | None = None,
    ig_steps: int = 64,
    signed: bool = False,
    internal_batch_size: int | None = None,
    pair_ids: list[int] | np.ndarray | None = None,
    tie_seed: int | None = None,
) -> np.ndarray:
    """Return float64 importance (N, H*W).

    Input-space methods, including Captum GuidedGradCam (ReLU CAM times
    guided gradient, nearest resize), sum absolute channels unless signed=True.
    Original and single-layer Grad-CAM keep their signed, unnormalized maps.
    Multilayer Grad-CAM averages layer2/3/4 maps after each is divided by its
    spatial max absolute value, preserving signs. CAM++ / Score-CAM are ReLU
    spatial-min/max maps; see cam.py. Block controls are uniform per native
    cell; multilayer controls average the three independently resolved grids.
    """
    model.eval()
    x = x.detach().clone().requires_grad_(True)
    if method == "integrated_gradients":
        a = IntegratedGradients(model).attribute(x, baselines=torch.zeros_like(x), target=target, n_steps=ig_steps,
                                                internal_batch_size=internal_batch_size)
    elif method == "guided_backprop":
        a = GuidedBackprop(model).attribute(x, target=target)
    elif method == "saliency":
        a = Saliency(model).attribute(x, target=target, abs=False)
    elif method in CAM_METHODS:
        layers = _cam_layers(model, method, layer)
        if method == "guided_grad_cam":
            a = GuidedGradCam(model, layers[0]).attribute(x, target=target, interpolate_mode="nearest")
        else:
            maps = []
            for selected_layer in layers:
                if method.startswith("block_random"):
                    cam = block_random_maps(model, x, selected_layer, pair_ids, tie_seed)
                elif method == "grad_cam_plus_plus":
                    cam = grad_cam_plus_plus(model, x, target, selected_layer)
                elif method == "score_cam":
                    cam = score_cam(model, x, target, selected_layer)
                else:
                    cam = LayerGradCam(model, selected_layer).attribute(x, target=target)
                cam = LayerAttribution.interpolate(cam, x.shape[-2:], interpolate_mode="nearest")
                cam = cam.detach().cpu().double()
                if method == "grad_cam_multilayer":
                    scale = cam.abs().amax((-2, -1), keepdim=True)
                    cam = cam / torch.where(scale > 0, scale, torch.ones_like(scale))
                maps.append(cam)
            return torch.stack(maps).mean(0).reshape(len(x), -1).numpy()
    else:
        raise ValueError(f"unknown method '{method}'; choose from {SUPPORTED_METHODS}")
    a = a.detach().cpu().double()
    a = a.sum(1) if signed else a.abs().sum(1)
    return a.reshape(len(x), -1).numpy()


def ig_completeness_gap(
    model: torch.nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    *,
    steps: int = 64,
    internal_batch_size: int | None = None,
) -> np.ndarray:
    """Relative IG completeness error per image: |sum(attr) - (f(x) - f(0))| / |f(x) - f(0)|.

    The baseline is the zero image, as in `attribution_maps`. Returns one value per image in `x`, and `nan` where
    the output does not move between the image and the baseline: the ratio is undefined there and must not be
    counted as a zero error, which would make a failing image look perfect (callers take `np.nanmedian`).
    """
    model.eval()
    rows = []
    for i in range(len(x)):
        xi = x[i : i + 1].detach().clone().requires_grad_(True)
        attr = IntegratedGradients(model).attribute(xi, baselines=torch.zeros_like(xi), target=target[i : i + 1],
                                                   n_steps=steps, internal_batch_size=internal_batch_size)
        with torch.no_grad():
            f_x = model(xi)[0, int(target[i])]
            f_0 = model(torch.zeros_like(xi))[0, int(target[i])]
        gap = float(torch.abs(attr.detach().sum() - (f_x - f_0)))
        scale = float(torch.abs(f_x - f_0))
        rows.append(gap / scale if scale > 0 else float("nan"))
    return np.asarray(rows)
