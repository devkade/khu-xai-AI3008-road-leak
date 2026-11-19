"""The imputations with a leaked part. Both need a DeltaLockClearance and both live inside step7/."""

from __future__ import annotations

from typing import Any

import numpy as np

from roadleak.imputation import LeakedImputation, _nli
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.types import ErasedRegion, ImagePair, ShortcutDescriptor, apply_shortcut

PLACEBO_COLOR = (0, 255, 0)  # green; only Step 7 code names the placebo colour (docs/experiment.md 5)


class PlaceboRuleError(RuntimeError):
    pass


def _leak(pair: ImagePair, region: ErasedRegion, delta: np.ndarray) -> np.ndarray:
    """L_M(delta) on the erased region, zero elsewhere."""
    c = pair.clean.shape[0]
    out = np.zeros_like(pair.clean)
    out.reshape(c, -1)[:, region.idx] = _nli.solve(delta, region.idx).reshape(c, -1)[:, region.idx]
    return out


class ActualImputation(LeakedImputation):
    """z = z_cf + scale * L_M(delta). scale 1 is what ROAD does today; scale 0 is Step 5's counterfactual."""

    def __init__(self, clearance: DeltaLockClearance, scale: float):
        super().__init__(clearance)
        if scale <= 0:
            raise ValueError("scale 0 is the counterfactual imputation, scored in Step 5")
        self.scale = float(scale)
        self.label = f"actual-s{scale:g}"

    def params(self) -> dict[str, Any]:
        return {"scale": self.scale}

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray:
        return z_cf + self.scale * _leak(pair, region, pair.shortcut - pair.clean)


class PlaceboImputation(LeakedImputation):
    """z = z_cf + r * L_M(delta_placebo), with r set by the size rule that the delta-lock tag holds."""

    label = "placebo"

    def __init__(self, clearance: DeltaLockClearance):
        super().__init__(clearance)
        rule = DeltaLockValues(clearance)["placebo_size_rule"]
        if rule.get("measure") != "l2_total_on_erased":
            raise PlaceboRuleError(f"placebo size rule {rule} is not implemented; the team must decide it (DESIGN.md)")
        self.rule = rule
        self._tally: tuple[int, float, float, float] | None = None  # cells, min r, max r, max |r - 1|

    def params(self) -> dict[str, Any]:
        return {"rule": self.rule, "color": list(PLACEBO_COLOR)}

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray:
        d = pair.descriptor
        placebo_image = apply_shortcut(pair.clean, ShortcutDescriptor(d.size, d.alpha, PLACEBO_COLOR, d.corner))
        real = _leak(pair, region, pair.shortcut - pair.clean)
        fake = _leak(pair, region, placebo_image - pair.clean)
        size = float(np.linalg.norm(fake))
        real_size = float(np.linalg.norm(real))
        if size == 0:
            if real_size > 0:
                raise PlaceboRuleError("the placebo leaked part is empty, so it cannot be matched to the real one")
            return z_cf  # nothing was erased here, so there is no size to match
        ratio = real_size / size
        self.add_tally((1, ratio, ratio, abs(ratio - 1.0)))
        return z_cf + ratio * fake

    def take_tally(self) -> tuple[int, float, float, float] | None:
        tally, self._tally = self._tally, None
        return tally

    def add_tally(self, tally: tuple[int, float, float, float] | None) -> None:
        if tally is None:
            return
        if self._tally is None:
            self._tally = tally
            return
        cells, low, high, residual = self._tally
        self._tally = (cells + tally[0], min(low, tally[1]), max(high, tally[2]), max(residual, tally[3]))

    def size_matching(self) -> dict[str, Any]:
        """How the size rule scaled the fills it has applied: r itself, never a model output.

        Counted over the cells whose erased region is not empty. `max_residual` is max |r - 1|: the part of the
        real leaked part's size that no single scale can match.
        """
        if self._tally is None:
            return {"cells": 0, "ratio_min": None, "ratio_max": None, "max_residual": None}
        cells, low, high, residual = self._tally
        return {"cells": cells, "ratio_min": low, "ratio_max": high, "max_residual": residual}
