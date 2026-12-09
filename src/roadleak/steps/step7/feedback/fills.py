"""Fill methods for the erased pixels, applied the same way to the clean image and to the shortcut image.

A fill reads one source image (the clean image for the counterfactual side, the shortcut image for the actual side)
and returns values for the erased pixels. The kept pixels always come from the shortcut image, so the two sides
differ only through what the fill carries over from its source (docs/feedback-runs.md 1절). float64 throughout.

The actual side needs a `DeltaLockClearance`: `ActualFiller` is the only way to build it.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu

from roadleak.imputation import LeakedImputation, _nli
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.types import ErasedRegion, ImagePair

NLI = "nli"
NLI_WIDE = "nli_s0.1"
ZERO = "zero"
DATASET_MEAN = "dataset_mean"
IMAGE_MEAN = "image_mean"
BLUR = "blur"
BIHARMONIC = "biharmonic"
FILLS = (NLI, NLI_WIDE, ZERO, DATASET_MEAN, IMAGE_MEAN, BLUR, BIHARMONIC)
# Fills that never read their source image on the erased pixels: both sides are equal by definition.
SOURCE_FREE = (ZERO, DATASET_MEAN)
NLI_WIDE_SIGMA = 0.1
BLUR_SIGMA = 2.0


@cache
def _laplacian(h: int, w: int) -> sparse.csr_matrix:
    """5-point Laplacian on an h x w grid with Neumann (mirror) boundaries, (h*w, h*w)."""
    def line(n: int) -> sparse.csr_matrix:
        main = np.full(n, -2.0)
        main[0] = main[-1] = -1.0
        return sparse.diags([np.ones(n - 1), main, np.ones(n - 1)], [-1, 0, 1], format="csr")

    return (sparse.kron(sparse.identity(h), line(w)) + sparse.kron(line(h), sparse.identity(w))).tocsr()


def biharmonic(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Values on `idx` that minimise the squared Laplacian of the whole image with the kept pixels fixed, (C, m).

    The smooth inpainting of skimage's `inpaint_biharmonic`, written with scipy so no new dependency is needed. It
    reads only kept pixels, like NLI, but couples two rings of neighbours instead of one.
    """
    c, h, w = arr.shape
    i = np.asarray(idx)
    q = _laplacian(h, w)
    a = (q.T @ q).tocsr()
    keep = np.ones(h * w, bool)
    keep[i] = False
    flat = arr.reshape(c, -1)
    rhs = -(a[i][:, keep] @ flat[:, keep].T)
    return splu(a[i][:, i].tocsc()).solve(rhs).T


def fill_values(
    source: np.ndarray,
    idx: np.ndarray,
    kind: str,
    *,
    noise: np.ndarray | None = None,
    sigma: float = 0.0,
    dataset_mean: np.ndarray | None = None,
    nli_solved: np.ndarray | None = None,
) -> np.ndarray:
    """(C, m) values for the erased pixels `idx` of `source` (C,H,W) float64.

    NLI fills add `sigma * noise` (the stored noise, (C, m)); NLI_WIDE uses NLI_WIDE_SIGMA instead of `sigma`.
    `nli_solved` may pass `_nli.solve(source, idx)` when the caller already has it.
    """
    if source.dtype != np.float64:
        raise TypeError(f"float64 required, got {source.dtype}")
    c = source.shape[0]
    i = np.asarray(idx)
    if kind in (NLI, NLI_WIDE):
        if noise is None:
            raise ValueError(f"{kind} needs the stored noise")
        solved = _nli.solve(source, i) if nli_solved is None else nli_solved
        s = NLI_WIDE_SIGMA if kind == NLI_WIDE else sigma
        return solved.reshape(c, -1)[:, i] + s * noise
    if kind == ZERO:
        return np.zeros((c, i.size))
    if kind == DATASET_MEAN:
        if dataset_mean is None:
            raise ValueError("dataset_mean fill needs the per-channel training mean")
        return np.repeat(np.asarray(dataset_mean, dtype=np.float64)[:, None], i.size, axis=1)
    if kind == IMAGE_MEAN:
        keep = np.ones(source.shape[1] * source.shape[2], bool)
        keep[i] = False
        mean = source.reshape(c, -1)[:, keep].mean(1)
        return np.repeat(mean[:, None], i.size, axis=1)
    if kind == BLUR:
        return ndimage.gaussian_filter(source, sigma=(0, BLUR_SIGMA, BLUR_SIGMA), mode="reflect").reshape(c, -1)[:, i]
    if kind == BIHARMONIC:
        return biharmonic(source, i)
    raise ValueError(f"unknown fill '{kind}'; choose from {FILLS}")


def compose(shortcut: np.ndarray, idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The shortcut image with `values` (C, m) on the erased pixels `idx`."""
    c = shortcut.shape[0]
    out = shortcut.copy()
    out.reshape(c, -1)[:, np.asarray(idx)] = values
    return out


def counterfactual_fill(pair: ImagePair, region: ErasedRegion, kind: str, **kw: Any) -> np.ndarray:
    """The fill read from the clean image; no leaked part, so no clearance."""
    return compose(pair.shortcut, region.idx, fill_values(pair.clean, region.idx, kind, **kw))


class ActualFiller(LeakedImputation):
    """Builds the fill read from the shortcut image. Constructed only with a clearance, only inside step7/."""

    label = "feedback-actual"

    def __init__(self, clearance: DeltaLockClearance):
        super().__init__(clearance)

    def params(self) -> dict[str, Any]:
        return {"fills": list(FILLS)}

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray:
        raise TypeError("ActualFiller fills by method name; call fill(pair, region, kind)")

    def fill(self, pair: ImagePair, region: ErasedRegion, kind: str, **kw: Any) -> np.ndarray:
        return compose(pair.shortcut, region.idx, fill_values(pair.shortcut, region.idx, kind, **kw))

    def fill_array(self, shortcut: np.ndarray, idx: np.ndarray, kind: str, **kw: Any) -> np.ndarray:
        """Same for a shortcut image that is not an ImagePair (ROAR's training photos)."""
        return compose(shortcut, idx, fill_values(shortcut, idx, kind, **kw))
