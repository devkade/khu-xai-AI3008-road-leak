"""Attribution maps: one (N, H*W) importance array per method (docs/experiment.md 2, 5). Captum does the maths.

`random_ranking` is the control ranking, not a method (GLOSSARY.md). `ig_completeness_gap` is the Step 3 acceptance check for
Integrated Gradients: the summed attribution must add up to the output difference from the zero baseline, and
docs/experiment.md 5절 says a median error above 5% means 128 steps instead of 64.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import (
    GuidedBackprop,
    IntegratedGradients,
    LayerAttribution,
    LayerGradCam,
    Occlusion,
    Saliency,
)

METHODS = ("integrated_gradients", "guided_backprop", "saliency", "grad_cam")
# T10 (reports/t10-*/criteria.md): two perturbation methods and a denser Grad-CAM. Their parameters are the prereg key
# `extra_methods`, e.g.
#   {occlusion: {window: 4, stride: 2}, rise: {n_masks: 2000, grid: 8, p: 0.5, seed: 0, mask_batch: 250},
#    grad_cam_dense_layer: layer3}
EXTRA_METHODS = ("occlusion", "rise", "grad_cam_dense")
GRAD_CAM_METHODS = ("grad_cam", "grad_cam_dense")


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
    extra: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Return importance (N, H*W). Channels are summed as |attr| by default (`signed=True` keeps the sign). Grad-CAM stays as is.

    `extra` holds the registered parameters of the T10 methods (`EXTRA_METHODS`); grad_cam_dense takes the denser
    layer as `layer`, like grad_cam takes its own.
    """
    model.eval()
    if method == "rise":
        return rise_maps(model, x, target, **_params(extra, "rise"))
    x = x.detach().clone().requires_grad_(True)
    if method == "occlusion":
        window, stride = int(_params(extra, "occlusion")["window"]), int(_params(extra, "occlusion")["stride"])
        c = x.shape[1]
        a = Occlusion(model).attribute(x, target=target, sliding_window_shapes=(c, window, window),
                                       strides=(c, stride, stride), baselines=0)
    elif method == "integrated_gradients":
        a = IntegratedGradients(model).attribute(x, baselines=torch.zeros_like(x), target=target, n_steps=ig_steps,
                                                internal_batch_size=internal_batch_size)
    elif method == "guided_backprop":
        a = GuidedBackprop(model).attribute(x, target=target)
    elif method == "saliency":
        a = Saliency(model).attribute(x, target=target, abs=False)
    elif method in GRAD_CAM_METHODS:
        if layer is None:
            raise ValueError(f"{method} needs a layer")
        cam = LayerGradCam(model, layer).attribute(x, target=target)
        a = LayerAttribution.interpolate(cam, x.shape[-2:])
        return a.detach().cpu().reshape(len(x), -1).double().numpy()
    else:
        raise ValueError(f"unknown method '{method}'; choose from {METHODS + EXTRA_METHODS}")
    a = a.detach().cpu().double()
    a = a.sum(1) if signed else a.abs().sum(1)
    return a.reshape(len(x), -1).numpy()


def _params(extra: Mapping[str, Any] | None, name: str) -> dict[str, Any]:
    if extra is None or name not in extra:
        raise ValueError(f"method '{name}' needs its parameters in the prereg key extra_methods")
    return dict(extra[name])


@torch.no_grad()
def rise_maps(model: torch.nn.Module, x: torch.Tensor, target: torch.Tensor, *, n_masks: int, grid: int, p: float,
              seed: int, mask_batch: int) -> np.ndarray:
    """RISE (Petsiuk et al. 2018): the mean of random binary masks weighted by the target's softmax probability.

    Each mask is a `grid` x `grid` Bernoulli(p) cell map, bilinearly upsampled to (grid + 1) cells per side and cropped
    at a random offset, as in the paper. The masks come from one generator seeded with `seed`, so every call gives the
    same masks, and a map divides by `n_masks * p`. Masking multiplies the (normalised) input, so a masked pixel
    takes the dataset mean, like the zero baseline of the other methods. Returns (N, H*W).
    """
    n, _, h, w = x.shape
    gen = torch.Generator(device=x.device).manual_seed(int(seed))
    cell = -(-h // grid)
    total = torch.zeros(n, h, w, dtype=torch.float64, device=x.device)
    done = 0
    while done < n_masks:
        m = min(int(mask_batch), n_masks - done)
        small = (torch.rand(m, 1, grid, grid, generator=gen, device=x.device) < p).float()
        up = F.interpolate(small, size=((grid + 1) * cell, (grid + 1) * cell), mode="bilinear", align_corners=False)
        shifts = torch.randint(0, cell, (m, 2), generator=gen, device=x.device).tolist()
        masks = torch.cat([up[i:i + 1, :, a:a + h, b:b + w] for i, (a, b) in enumerate(shifts)])  # (m, 1, h, w)
        probs = torch.empty(n, m, dtype=torch.float64, device=x.device)
        for i in range(n):
            logits = model(x[i:i + 1] * masks)
            probs[i] = F.softmax(logits.double(), dim=1)[:, int(target[i])]
        total += torch.einsum("nm,mhw->nhw", probs, masks[:, 0].double())
        done += m
    return (total / (n_masks * p)).reshape(n, -1).cpu().numpy()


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
