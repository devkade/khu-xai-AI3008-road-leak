"""Captum attribution maps for image classifiers returning class logits."""

from typing import Literal

import torch
from captum.attr import (
    GuidedBackprop,
    IntegratedGradients,
    LayerAttribution,
    LayerGradCam,
    Saliency,
)
from torch import Tensor, nn

METHODS = ("integrated_gradients", "guided_backprop", "saliency", "gradcam", "random")


def attribution_map(
    model: nn.Module,
    inputs: Tensor,
    targets: int | Tensor,
    method: str,
    *,
    reduction: Literal["abs_sum", "sum"] = "abs_sum",
    baselines: float | Tensor = 0.0,
    n_steps: int | None = None,
    internal_batch_size: int | None = None,
    layer: nn.Module | None = None,
    seed: int | None = None,
) -> Tensor:
    """Return detached N,H,W maps without normalisation, on the input device.

    Pass model-space N,C,H,W inputs and fixed target classes (normally labels).
    IG requires an explicit step count; its baseline is in model input space.
    Guided Backprop requires nn.ReLU modules, not functional ReLU calls.
    Grad-CAM uses positive attributions and bilinear upsampling; select a spatial
    layer (a 1x1 layer produces a constant map). Random control requires a seed;
    use per-image calls/seeds if results must survive reordering or rebatching.
    """
    if inputs.ndim != 4 or not inputs.is_floating_point() or 0 in inputs.shape:
        raise ValueError("inputs must be a nonempty floating N,C,H,W tensor")
    if not torch.isfinite(inputs).all():
        raise ValueError("inputs must be finite")
    if method not in METHODS or reduction not in ("abs_sum", "sum"):
        raise ValueError("unknown method or channel reduction")
    if any(module.training for module in model.modules()):
        raise ValueError("call model.eval() before computing attribution maps")
    if method == "random":
        if seed is None:
            raise ValueError("random control requires an explicit seed")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.rand(
            (inputs.shape[0], *inputs.shape[2:]),
            generator=generator,
            dtype=inputs.dtype,
        ).to(inputs.device)

    # Work on a leaf copy so Captum does not change the caller's gradient flags.
    x = inputs.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        if method == "integrated_gradients":
            if n_steps is None or n_steps < 2:
                raise ValueError("IG requires n_steps >= 2")
            attrs = IntegratedGradients(model).attribute(
                x,
                target=targets,
                baselines=baselines,
                n_steps=n_steps,
                internal_batch_size=internal_batch_size,
            )
        elif method == "guided_backprop":
            attrs = GuidedBackprop(model).attribute(x, target=targets)
        elif method == "saliency":
            attrs = Saliency(model).attribute(x, target=targets, abs=False)
        else:
            if layer is None or not any(layer is m for m in model.modules()):
                raise ValueError("Grad-CAM requires a layer belonging to model")
            attrs = LayerGradCam(model, layer).attribute(
                x,
                target=targets,
                relu_attributions=True,
            )
            attrs = LayerAttribution.interpolate(
                attrs,
                inputs.shape[2:],
                interpolate_mode="bilinear",
            )
    if method != "gradcam" and reduction == "abs_sum":
        attrs = attrs.abs()
    result = attrs.sum(dim=1).detach()
    if not torch.isfinite(result).all():
        raise ValueError("attribution map contains non-finite values")
    return result
