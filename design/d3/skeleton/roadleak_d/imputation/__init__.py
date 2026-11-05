"""Imputations. Before Step 7 the only one that exists is the counterfactual imputation.

The leaked part never leaves this module as an array. `leaked_part_size` and `identity_gap` return scalars, which
is all Step 1 and Step 2 need (docs/experiment.md 3.2 item 5).

`LeakedImputation` is the contract for every imputation with a non-zero leaked-part scale. Two walls stand around
it: its `__init__` demands a `DeltaLockClearance`, and the subclass must be defined inside `roadleak_d.step7`.
It is handed the finished counterfactual imputation, so it can neither draw its own noise nor see the stored noise.

There is no second, tag-sourced verifier here (design D3 dropped it, DESIGN.md 0 and 3). A Step 7 author who can
commit to `imputation/` or `provenance/lock/verify.py` can still weaken the check; that is caught only by review,
not by this module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, final, runtime_checkable

import numpy as np

from roadleak_d.imputation import _nli
from roadleak_d.provenance.lock.verify import DeltaLockClearance
from roadleak_d.provenance.prereg import DeltaLockRequired
from roadleak_d.types import ErasedRegion, ImagePair, StoredNoise

STEP7_PACKAGE = "roadleak_d.step7"


@runtime_checkable
class Imputation(Protocol):
    """`label` names the rows, `descriptor()` goes into the scoring cell key, `apply` adds to the counterfactual."""

    label: str

    def descriptor(self) -> dict[str, Any]: ...

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray: ...


def counterfactual_imputation(pair: ImagePair, region: ErasedRegion, noise: StoredNoise, sigma: float) -> np.ndarray:
    """z_cf = L_M(clean) + sigma*stored noise on the erased region, shortcut image on the kept region. float64."""
    c = pair.clean.shape[0]
    out = pair.shortcut.copy()
    out.reshape(c, -1)[:, region.idx] = _nli.solve(pair.clean, region.idx).reshape(c, -1)[:, region.idx] + sigma * noise.values
    return out


@final
class CounterfactualImputation:
    """Marker. The scoring loop builds z_cf itself; this adds nothing, which is the point before the lock."""

    label = "counterfactual"

    def descriptor(self) -> dict[str, Any]:
        return {"kind": "counterfactual", "scale": 0.0}

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray:
        return z_cf


class LeakedImputation(ABC):
    """Actual imputation and placebo imputation. Step 7 code only, and only with a clearance."""

    label: str

    def __init__(self, clearance: DeltaLockClearance):
        if type(self).__module__.split(".")[:2] != STEP7_PACKAGE.split("."):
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
        return {
            "kind": "leaked",
            "label": self.label,
            "lock_commit": self.lock_commit,
            **self.params(),
        }


def leaked_part_size(pair: ImagePair, region: ErasedRegion, sigma: float) -> float:
    """Step 2: the size of the leaked part over the size of the noise. A scalar; the array stays here."""
    c = pair.clean.shape[0]
    leaked = _nli.solve(pair.shortcut - pair.clean, region.idx).reshape(c, -1)[:, region.idx]
    noise_size = sigma * np.sqrt(leaked.size)
    return float(np.linalg.norm(leaked) / noise_size) if noise_size > 0 else float("inf")


def identity_gap(pair: ImagePair, region: ErasedRegion) -> float:
    """Step 1: max |L_M(x') - L_M(x) - L_M(delta)| on the erased region. Below 1e-9 in float64."""
    c = pair.clean.shape[0]
    i = region.idx
    lx = _nli.solve(pair.clean, i).reshape(c, -1)[:, i]
    ls = _nli.solve(pair.shortcut, i).reshape(c, -1)[:, i]
    ld = _nli.solve(pair.shortcut - pair.clean, i).reshape(c, -1)[:, i]
    return float(np.abs(ls - lx - ld).max())
