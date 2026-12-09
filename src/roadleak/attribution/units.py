"""Erasure units: erase whole patches or superpixels in attribution order instead of single pixels.

A unit's score is the mean attribution of its pixels. Units are erased in score order and the erased pixel count
stays the Quantus count `int(n_pix * k / 100)`, so the last unit may be erased only in part, in the pixel order
inside it. With unit "pixel" the region is exactly `types.erased_region` (docs/feedback-runs.md 2절).

Model-free and Step-free: this module never sees a fill.
"""

from __future__ import annotations

import numpy as np

from roadleak.types import ErasedRegion, erased_count

PIXEL = "pixel"
SLIC = "slic"
UNITS = (PIXEL, "patch2", "patch4", "patch8", SLIC)


def patch_labels(height: int, width: int, size: int) -> np.ndarray:
    """(H*W,) label of the size x size patch each pixel belongs to, row-major over patches."""
    if size < 1 or height % size or width % size:
        raise ValueError(f"patch size {size} must divide the image size {height}x{width}")
    rows = np.arange(height)[:, None] // size
    cols = np.arange(width)[None, :] // size
    return (rows * (width // size) + cols).ravel()


def slic_labels(image: np.ndarray, *, n_segments: int = 64, compactness: float = 10.0, iters: int = 10) -> np.ndarray:
    """(H*W,) SLIC superpixel labels of `image` (C,H,W) in [0,1]. Deterministic; numpy only.

    Clusters start on a regular grid of about `n_segments` centres and move by k-means over (colour, position), with
    each pixel compared only with the centres within two grid steps (Achanta et al. 2012). Colour is the raw channel
    values scaled to [0, 100] so `compactness` has the usual meaning. Empty clusters are dropped and labels renumbered.
    """
    c, h, w = image.shape
    step = max(1, round(np.sqrt(h * w / n_segments)))
    ys = np.arange(step // 2, h, step)
    xs = np.arange(step // 2, w, step)
    cy, cx = (g.ravel().astype(np.float64) for g in np.meshgrid(ys, xs, indexing="ij"))
    col = image.reshape(c, -1).T * 100.0
    py, px = (g.ravel().astype(np.float64) for g in np.meshgrid(np.arange(h), np.arange(w), indexing="ij"))
    centres_col = col[(cy * w + cx).astype(int)]
    scale = (compactness / step) ** 2
    labels = np.zeros(h * w, dtype=np.int64)
    for _ in range(iters):
        dist_xy = (py[:, None] - cy[None, :]) ** 2 + (px[:, None] - cx[None, :]) ** 2
        dist_col = ((col[:, None, :] - centres_col[None, :, :]) ** 2).sum(-1)
        d = dist_col + scale * dist_xy
        d[dist_xy > (2 * step) ** 2] = np.inf
        labels = d.argmin(1)
        for j in range(len(cy)):
            members = labels == j
            if members.any():
                cy[j], cx[j] = py[members].mean(), px[members].mean()
                centres_col[j] = col[members].mean(0)
    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int64)


def unit_labels(unit: str, image: np.ndarray) -> np.ndarray | None:
    """Labels for `unit`, or None for single pixels. `image` (C,H,W) is only read for superpixels."""
    _, h, w = image.shape
    if unit == PIXEL:
        return None
    if unit.startswith("patch"):
        return patch_labels(h, w, int(unit.removeprefix("patch")))
    if unit == SLIC:
        return slic_labels(image)
    raise ValueError(f"unknown erasure unit '{unit}'; choose from {UNITS}")


def unit_order(attr: np.ndarray, labels: np.ndarray | None, tie_seed: int, pair_id: int) -> np.ndarray:
    """All pixel indices in erase order. Pixel ties use the same draw as `types.erased_region`."""
    a = np.asarray(attr, dtype=np.float64).ravel()
    if not np.isfinite(a).all():
        raise ValueError("attribution map contains non-finite values")
    tie = np.random.default_rng([tie_seed, pair_id]).random(a.size)
    if labels is None:
        return np.lexsort((tie, -a))
    lab = np.asarray(labels).ravel()
    if lab.size != a.size:
        raise ValueError(f"{lab.size} labels for {a.size} pixels")
    n = int(lab.max()) + 1
    score = np.bincount(lab, weights=a, minlength=n) / np.maximum(np.bincount(lab, minlength=n), 1)
    unit_tie = np.random.default_rng([tie_seed, pair_id, 1]).random(n)
    # last key is primary: unit score, then unit tie, then pixel attribution and pixel tie inside the unit
    return np.lexsort((tie, -a, unit_tie[lab], -score[lab]))


def unit_region(attr: np.ndarray, k: int, labels: np.ndarray | None, tie_seed: int, pair_id: int) -> ErasedRegion:
    order = unit_order(attr, labels, tie_seed, pair_id)
    return ErasedRegion(pair_id, k, order[: erased_count(k, order.size)])
