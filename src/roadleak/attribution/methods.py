"""Attribution maps: one (N, H*W) importance array per method (docs/experiment.md 2, 5). Captum does the maths.

`random_ranking` is the control ranking, not a method (GLOSSARY.md). `ig_completeness_gap` is the Step 3 acceptance check for
Integrated Gradients: the summed attribution must add up to the output difference from the zero baseline, and
docs/experiment.md 5절 says a median error above 5% means 128 steps instead of 64.
"""

import numpy as np
import torch
from captum.attr import (
    GuidedBackprop,
    IntegratedGradients,
    LayerAttribution,
    LayerGradCam,
    Saliency,
)

METHODS = ("integrated_gradients", "guided_backprop", "saliency", "grad_cam")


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
) -> np.ndarray:
    """Return importance (N, H*W). Channels are summed as |attr| by default (`signed=True` keeps the sign). Grad-CAM stays as is."""
    model.eval()
    x = x.detach().clone().requires_grad_(True)
    if method == "integrated_gradients":
        a = IntegratedGradients(model).attribute(x, baselines=torch.zeros_like(x), target=target, n_steps=ig_steps,
                                                internal_batch_size=internal_batch_size)
    elif method == "guided_backprop":
        a = GuidedBackprop(model).attribute(x, target=target)
    elif method == "saliency":
        a = Saliency(model).attribute(x, target=target, abs=False)
    elif method == "grad_cam":
        if layer is None:
            raise ValueError("grad_cam needs a layer")
        cam = LayerGradCam(model, layer).attribute(x, target=target)
        a = LayerAttribution.interpolate(cam, x.shape[-2:])
        return a.detach().cpu().reshape(len(x), -1).double().numpy()
    else:
        raise ValueError(f"unknown method '{method}'; choose from {METHODS}")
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
