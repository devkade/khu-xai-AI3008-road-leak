"""Auxiliary CAMs and spatial controls; final ranking maps use nearest-neighbour resizing.

Grad-CAM++ uses Eq. 19's first-gradient powers for a piecewise-linear logit
head (Chattopadhay et al., https://arxiv.org/abs/1710.11063), as implemented by
https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/grad_cam_plusplus.py.
Score-CAM uses selected *logits*, softmax across channels, and spatial min/max
activation masks resized bilinearly (align_corners=True), as in that project's
score_cam.py. Masked forward batches never exceed 32 images.
Both methods ReLU the channel-weighted sum, then spatially normalize to [0,1];
constant maps become zero. No absolute channel reduction applies to these CAMs.
"""

import numpy as np
import torch
from torch.nn import functional as F


def normalize_map(value):
    low = value.amin(dim=(-2, -1), keepdim=True)
    span = value.amax(dim=(-2, -1), keepdim=True) - low
    return (value - low) / torch.where(span > 0, span, torch.ones_like(span))


def capture_activation(model, x, layer):
    captured = []
    handle = layer.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
    try:
        output = model(x)
    finally:
        handle.remove()
    if len(captured) != 1 or captured[0].ndim != 4:
        raise ValueError("CAM layer must produce one NCHW activation per forward")
    return output, captured[0]


def grad_cam_plus_plus(model, x, target, layer):
    output, activation = capture_activation(model, x, layer)
    selected = output.gather(1, target.reshape(-1, 1)).sum()
    gradient, = torch.autograd.grad(selected, activation)
    square = gradient.square()
    denominator = 2 * square + activation.sum((-2, -1), keepdim=True) * square * gradient
    alpha = square / (denominator + 1e-6)
    alpha = torch.where(gradient != 0, alpha, torch.zeros_like(alpha))
    weights = (alpha * gradient.relu()).sum((-2, -1), keepdim=True)
    return normalize_map((weights * activation).sum(1, keepdim=True).relu())


def score_cam(model, x, target, layer):
    with torch.no_grad():
        _, activation = capture_activation(model, x, layer)
        maps = []
        for image, channels, label in zip(x, activation, target, strict=True):
            target_index = int(label)
            scores = []
            for start in range(0, len(channels), 32):
                masks = F.interpolate(channels[start:start + 32, None], size=x.shape[-2:],
                                      mode="bilinear", align_corners=True)
                masks = normalize_map(masks)
                logits = model(image[None] * masks)
                scores.append(logits[:, target_index])
            weights = torch.cat(scores).softmax(0)
            maps.append((weights[:, None, None] * channels).sum(0).relu())
        return normalize_map(torch.stack(maps)[:, None])


def block_random_maps(model, x, layer, pair_ids, tie_seed):
    """One uniform draw per native layer cell, seeded by (tie_seed, image ID).

    Resolution comes from the actual layer, e.g. CIFAR ResNet layer4=4x4,
    layer3=8x8, layer2=16x16. A changed model cannot silently assume 4x4.
    """
    if pair_ids is None or tie_seed is None or len(pair_ids) != len(x):
        raise ValueError("block_random requires one pair ID per image and the registered tie_seed")
    with torch.no_grad():
        _, activation = capture_activation(model, x, layer)
    height, width = activation.shape[-2:]
    coarse = np.stack([
        np.random.default_rng([int(tie_seed), int(pair_id)]).random((height, width))
        for pair_id in pair_ids
    ])
    # Keep NumPy's float64 values on CPU (MPS does not support float64).
    return F.interpolate(torch.from_numpy(coarse)[:, None], size=x.shape[-2:], mode="nearest")
