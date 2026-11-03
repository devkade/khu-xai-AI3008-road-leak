"""Attribution maps -> one (N, H*W) importance array per method (docs/experiment.md 2, 5). Captum does the maths."""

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
) -> np.ndarray:
    """Return importance (N, H*W). Channels are summed as |attr| by default (`signed=True` keeps the sign). Grad-CAM stays as is."""
    model.eval()
    x = x.clone().requires_grad_(True)
    if method == "integrated_gradients":
        a = IntegratedGradients(model).attribute(x, baselines=torch.zeros_like(x), target=target, n_steps=ig_steps)
    elif method == "guided_backprop":
        a = GuidedBackprop(model).attribute(x, target=target)
    elif method == "saliency":
        a = Saliency(model).attribute(x, target=target, abs=False)
    elif method == "grad_cam":
        if layer is None:
            raise ValueError("grad_cam needs a layer")
        cam = LayerGradCam(model, layer).attribute(x, target=target)
        a = LayerAttribution.interpolate(cam, x.shape[-2:])
        return a.detach().reshape(len(x), -1).double().numpy()
    else:
        raise ValueError(f"unknown method '{method}'; choose from {METHODS}")
    a = a.detach().double()
    a = a.sum(1) if signed else a.abs().sum(1)
    return a.reshape(len(x), -1).numpy()
