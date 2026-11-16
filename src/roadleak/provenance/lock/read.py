"""Reading locked values. One table (`prereg.SOURCE_TAG`) decides which tag each value comes from.

`DeltaLockValues` is the only reader Step 7, 8 and 9 use. It never looks at the working copy.
"""

from __future__ import annotations

from typing import Any

from roadleak import paths
from roadleak.provenance.gitio import changed_since
from roadleak.provenance.lock.schema import (
    GatePassedModels,
    LockError,
    OrderCertainPairs,
)
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.provenance.prereg import SOURCE_TAG, WrongSourceTag
from roadleak.provenance.run import _PREREGISTERED, Preregistered
from roadleak.types import ModelRole


class DeltaLockValues:
    """Values that the verdict uses. delta-lock owns most of them, prereg-v2 owns the summary range."""

    def __init__(self, clearance: DeltaLockClearance):
        if not isinstance(clearance, DeltaLockClearance):
            raise LockError("DeltaLockValues needs a DeltaLockClearance from provenance.lock.verify")
        clearance.recheck()
        self._c = clearance

    def __getitem__(self, name: str) -> Any:
        tag = SOURCE_TAG.get(name)
        if tag is None:
            raise WrongSourceTag(f"'{name}' is not a locked value; read it from prereg.yaml with Prereg[...]")
        if tag == paths.DELTA_LOCK_TAG:
            return getattr(self._c.lock, name)
        reg = Preregistered(self._c.repo, self._c.run, _PREREGISTERED)
        return reg.prereg_at(tag)[name]

    @property
    def order_certain_pairs(self) -> OrderCertainPairs:
        """From the pairs.json blob inside the delta-lock tag, hash-checked against lock.json."""
        return self._c.pairs

    @property
    def gate_passed_models(self) -> GatePassedModels:
        return GatePassedModels(self._c.lock.gate_passed_models)

    @property
    def summary_range_ks(self) -> tuple[int, ...]:
        return tuple(int(k) for k in self["summary_range_ks"])

    def gate_meets_minimum(self) -> bool:
        reg = Preregistered(self._c.repo, self._c.run, _PREREGISTERED)
        v2 = reg.prereg_at(paths.PREREG_V2_TAG)
        models = self.gate_passed_models
        return (sum(model.role == ModelRole.MAIN.value for model in models) >= int(v2["min_main_pass"])
                and sum(model.role == ModelRole.NEGATIVE_CONTROL.value for model in models)
                >= int(v2["min_negative_control_pass"]))


def changed_since_lock(clearance: DeltaLockClearance, paths_: tuple[str, ...] = (".",)) -> tuple[str, ...]:
    """Report-side helper: files changed after the delta-lock tag. Unlocked analysis edits stay visible."""
    return changed_since(clearance.repo, clearance.lock_commit, paths_)
