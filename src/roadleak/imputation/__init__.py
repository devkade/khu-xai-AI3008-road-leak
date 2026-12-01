"""Imputations for the erased region. This module knows the counterfactual imputation only.

The scoring loop builds the erased region, the stored noise and the counterfactual imputation itself, and hands the
finished `z_cf` to an imputation object. So an imputation can neither draw its own noise nor see the kept region it
must preserve (docs/experiment.md 3.2 item 5).

`LeakedImputation` is the contract for any imputation with a non-zero leaked-part scale. Two walls stand around it:
its constructor demands a `DeltaLockClearance`, and the subclass must be defined inside `roadleak.steps.step7`.
"""

from abc import ABC, abstractmethod
from typing import Any, Protocol, final, runtime_checkable

import numpy as np

from roadleak.imputation._nli import solve
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.provenance.prereg import DeltaLockRequired
from roadleak.types import ErasedRegion, ImagePair, StoredNoise

COUNTERFACTUAL = "counterfactual"
STEP7_PACKAGE = "roadleak.steps.step7"


@runtime_checkable
class Imputation(Protocol):
    """`label` names the rows, `descriptor()` goes into the cell key, `apply` adds to the counterfactual."""

    label: str

    def descriptor(self) -> dict[str, Any]: ...

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray: ...


def counterfactual_imputation(pair: ImagePair, region: ErasedRegion, noise: StoredNoise, sigma: float) -> np.ndarray:
    """z_cf = L_M(clean) + sigma*stored noise on the erased region, shortcut image on the kept region. float64."""
    c = pair.clean.shape[0]
    out = pair.shortcut.copy()
    idx = region.idx
    out.reshape(c, -1)[:, idx] = solve(pair.clean, idx).reshape(c, -1)[:, idx] + sigma * noise.values
    return out


@final
class CounterfactualImputation:
    """Marker. The scoring loop builds z_cf itself; this adds nothing, which is the point before the lock."""

    label = COUNTERFACTUAL

    def descriptor(self) -> dict[str, Any]:
        return {"kind": "counterfactual", "scale": 0.0}

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray:
        return z_cf


class LeakedImputation(ABC):
    """Contract for every imputation whose leaked-part scale is not zero. Step 7 code only, and only with a clearance."""

    label: str

    def __init__(self, clearance: DeltaLockClearance):
        if not f"{type(self).__module__}.".startswith(f"{STEP7_PACKAGE}."):
            raise DeltaLockRequired(
                f"{type(self).__name__} must be defined inside {STEP7_PACKAGE} (docs/experiment.md 3.2 item 1)"
            )
        if not isinstance(clearance, DeltaLockClearance):
            raise DeltaLockRequired(
                "an imputation with a leaked part needs a DeltaLockClearance from provenance.lock.verify"
            )
        clearance.recheck()
        self.lock_commit = clearance.lock_commit

    @abstractmethod
    def params(self) -> dict[str, Any]: ...

    @abstractmethod
    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray: ...

    def descriptor(self) -> dict[str, Any]:
        return {"kind": "leaked", "label": self.label, "lock_commit": self.lock_commit, **self.params()}

    def take_tally(self) -> Any:
        """What `apply` has counted since the last call, then cleared; None when this imputation counts nothing.

        The scoring loop fills in forked processes, each on its own copy of this object, and merges every copy's
        tally back into the original with `add_tally`.
        """
        return None

    def add_tally(self, tally: Any) -> None:
        """Merge a tally from `take_tally`."""
        if tally is not None:
            raise TypeError(f"{type(self).__name__} counts nothing, so it cannot merge {tally!r}")


def leaked_part_size(pair: ImagePair, idx: np.ndarray, sigma: float) -> float:
    """The leaked part L_M(delta) over the noise, as a ratio (Step 2). Scalar only; the array stays here.

    The noise norm is `sigma * sqrt(m)` for `m` erased values per channel, so the ratio says how many times the
    leaked part is larger than the noise that is added to it. docs/experiment.md 5절 calls a k exposure when the
    leaked part is larger than the noise, and exposure criterion (ratio >= 1 at sigma=0.01) is what this returns.
    """
    c = pair.clean.shape[0]
    i = np.asarray(idx)
    if i.size == 0:
        raise ValueError("an empty erased region has no leaked part to compare with the noise")
    leaked = solve(pair.shortcut - pair.clean, i).reshape(c, -1)[:, i]
    noise_norm = sigma * float(np.sqrt(leaked.size))
    if noise_norm <= 0:
        raise ValueError(f"sigma must be positive to compare the leaked part with the noise, got {sigma}")
    return float(np.linalg.norm(leaked) / noise_norm)


def restored_share(pair: ImagePair, idx: np.ndarray, erased_watermark: np.ndarray) -> float:
    """How much of the erased watermark signal the leaked part puts back, as a share (GLOSSARY: restored share).

    The projection of L_M(delta) onto delta over the erased watermark pixels (`erased_watermark`, a boolean H*W mask),
    divided by the squared length of delta there. 1 means the erased watermark came back in full. Scalar only, like
    `leaked_part_size`: the leaked part itself never leaves this module.
    """
    c = pair.clean.shape[0]
    delta = (pair.shortcut - pair.clean).reshape(c, -1)
    leak = solve(pair.shortcut - pair.clean, np.asarray(idx)).reshape(c, -1)
    mask = np.asarray(erased_watermark, dtype=bool)
    return float((leak[:, mask] * delta[:, mask]).sum() / (delta[:, mask] ** 2).sum())


def restored_share_in_area(pair: ImagePair, idx: np.ndarray, area_idx: np.ndarray) -> float | None:
    """The restored share (GLOSSARY) of one erased region: how much of the shortcut component delta the leaked part
    L_M(delta) puts back on the erased pixels inside the shortcut area, measured along delta. Scalar only; the array
    stays here (docs/generalization-prereg.md 2절).

    1 means the erased shortcut came back as it was, 0 means nothing of it in its own direction. None when no
    shortcut pixel or every one of them is erased: nothing is erased to come back, or nothing is left to leak.
    """
    c = pair.clean.shape[0]
    i = np.asarray(idx)
    area = np.asarray(area_idx)
    on = i[np.isin(i, area)]
    if on.size == 0 or on.size == np.unique(area).size:
        return None
    delta = pair.shortcut - pair.clean
    leaked = solve(delta, i).reshape(c, -1)[:, on]
    d = delta.reshape(c, -1)[:, on]
    length2 = float((d * d).sum())
    if length2 == 0:
        return None
    return float((leaked * d).sum() / length2)


def identity_gap(pair: ImagePair, idx: np.ndarray) -> float:
    """max |L_M(x') - L_M(x) - L_M(delta)| on the erased region (Step 1). Below 1e-9 in float64."""
    c = pair.clean.shape[0]
    lx = solve(pair.clean, idx).reshape(c, -1)[:, idx]
    ls = solve(pair.shortcut, idx).reshape(c, -1)[:, idx]
    ld = solve(pair.shortcut - pair.clean, idx).reshape(c, -1)[:, idx]
    return float(np.abs(ls - lx - ld).max())


def zero_leak_gap(pair: ImagePair, area_idx: np.ndarray) -> float:
    """max |L_M(shortcut image) - L_M(clean image)| on the erased pixels.

    With the whole shortcut area erased the kept pixels are identical, so this must be exactly 0.0 (Step 1).
    """
    c = pair.clean.shape[0]
    i = np.asarray(area_idx)
    a = solve(pair.clean, i).reshape(c, -1)[:, i]
    b = solve(pair.shortcut, i).reshape(c, -1)[:, i]
    return float(np.abs(a - b).max())


def reference_gap(pair: ImagePair, idx: np.ndarray, reference) -> float:
    """max |Quantus NLI (noise=0) - the reference's solve| on the erased pixels of the clean image (Step 1).

    Both sides are float64. The reference is an independent implementation of the same NLI definition, passed in so
    this module never imports it (a reference that ships here could share the defect it looks for).
    """
    c = pair.clean.shape[0]
    i = np.asarray(idx)
    ours = solve(pair.clean, i).reshape(c, -1)[:, i]
    theirs = np.asarray(reference(pair.clean.copy(), i), dtype=np.float64).reshape(c, -1)[:, i]
    return float(np.abs(ours - theirs).max())
