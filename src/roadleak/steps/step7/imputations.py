"""The imputations with a leaked part. Both need a DeltaLockClearance and both live inside step7/."""

from __future__ import annotations

from typing import Any

import numpy as np

from roadleak.imputation import LeakedImputation, _nli
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.types import (
    ErasedRegion,
    ImagePair,
    pixel_lens_image,
    shortcut_pattern,
    shortcut_slices,
)

PLACEBO_COLOR = (0, 255, 0)  # green; only Step 7 code names the placebo colour (docs/experiment.md 5)
# Black a thirteenth of a quantisation step above 0. Each erased pixel's NLI equation takes a weighted sum of its known
# neighbours' differences, with weights n/12 (n 1 or 2, total at most 12), and outside the square the difference is 0.
# That sum is 0 only if the level equals a weighted mean of the neighbours' CIFAR values, a multiple of 1/(255 q) with
# q <= 12; 1/(13 * 255) never is, so the black leaked part is never empty where the real one is not. The half step
# (0.5, 0.5, 0.5) of ext-alpha03-pl is such a mean (pixels 0 and 1 weighted alike) and stopped ext-sigma01b's Step 7;
# (0, 0, 0) stops it on photos with exact-black pixels on the square (docs/followup-runs.md 3.3).
BLACK = (1 / 13, 1 / 13, 1 / 13)
LUMA = (0.299, 0.587, 0.114)  # ITU-R BT.601, the gray of a colour
# The kinds a delta-lock rule may list (docs/experiment.md 5 placebo leaked part). Each is a patch on the shortcut's
# own square, alpha-blended with the shortcut's alpha, so only what is blended in differs:
#   green  solid green, the main condition's placebo up to run-002 and full-gun
#   gray   the shortcut's own colours turned to their gray (same pattern, no colour)
#   mean   the photo's own mean colour (the patch loses its texture and gains no new colour)
#   orth   a solid colour's leaked part minus its projection on the real leaked part (cosine 0 with it), then
#          size-matched. The colour is green, or blue when the shortcut blends in green itself (the checker): a
#          colour the shortcut uses, or gray, is on some cells exactly the real leaked part, and nothing would be
#          left after the projection (docs/extension-runs.md 8).
#   black  near-black (BLACK): the component the main models did not respond to on a half-visible shortcut
#          (docs/placebo-redesign.md, P3)
PLACEBO_KINDS = ("green", "gray", "mean", "orth", "black")
# orth refuses a cell where the projection leaves less than this share of green's leaked part: size-matching what
# is left would scale rounding error up to the real leaked part's size.
ORTH_MIN_SHARE = 1e-6
ORTH_COLOR_IF_GREEN_USED = (0, 0, 255)  # blue


def orth_color(d) -> tuple[int, int, int]:
    """The solid colour orth starts from: green, unless the shortcut blends in green itself."""
    used = {tuple(d.color), tuple(d.color2)} if d.pattern == "checker" else {tuple(d.color)}
    return ORTH_COLOR_IF_GREEN_USED if PLACEBO_COLOR in used and d.pattern != "pixel_lens" else PLACEBO_COLOR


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


def _blended_in(pair: ImagePair) -> np.ndarray:
    """What the shortcut blends into its square, (C, size, size) in [0, 1]."""
    d = pair.descriptor
    if d.pattern == "pixel_lens":
        rows, cols = shortcut_slices(d, *pair.clean.shape[1:])
        return pixel_lens_image(pair.clean, d.kernel or ())[:, rows, cols]
    return shortcut_pattern(d, pair.clean.shape[0]) / 255.0


def placebo_image(pair: ImagePair, kind: str) -> np.ndarray:
    """The clean image with this kind's patch blended in on the shortcut's square with the shortcut's alpha."""
    d = pair.descriptor
    c, h, w = pair.clean.shape
    rows, cols = shortcut_slices(d, h, w)
    if kind in ("green", "orth", "black"):
        color = PLACEBO_COLOR if kind == "green" else orth_color(d) if kind == "orth" else BLACK
        patch = np.broadcast_to(np.asarray(color, dtype=np.float64).reshape(c, 1, 1) / 255.0,
                                (c, d.size, d.size))
    elif kind == "gray":
        luma = np.tensordot(np.asarray(LUMA), _blended_in(pair), axes=1)
        patch = np.broadcast_to(luma, (c, d.size, d.size))
    elif kind == "mean":
        mean = pair.clean.reshape(c, -1).mean(axis=1).reshape(c, 1, 1)
        patch = np.broadcast_to(mean, (c, d.size, d.size))
    else:
        raise PlaceboRuleError(f"unknown placebo kind {kind!r}; the rule may list {PLACEBO_KINDS}")
    out = pair.clean.copy()
    out[:, rows, cols] = (1 - d.alpha) * pair.clean[:, rows, cols] + d.alpha * patch
    return out


def placebo_kinds(rule: dict[str, Any]) -> tuple[str, ...]:
    """The kinds the locked rule lists, first is the one the verdict reads. A rule without `kinds` is green alone."""
    kinds = tuple(rule.get("kinds", ("green",)))
    if not kinds or len(set(kinds)) != len(kinds) or set(kinds) - set(PLACEBO_KINDS):
        raise PlaceboRuleError(f"placebo kinds {list(kinds)} must be distinct members of {PLACEBO_KINDS}")
    return kinds


class PlaceboImputation(LeakedImputation):
    """z = z_cf + r * L_M(delta_placebo), with r set by the size rule that the delta-lock tag holds.

    The first kind the rule lists keeps the label "placebo" (the one the verdict reads, and the label runs before
    kinds existed used); the others are "placebo-<kind>".
    """

    def __init__(self, clearance: DeltaLockClearance, kind: str | None = None):
        super().__init__(clearance)
        rule = DeltaLockValues(clearance)["placebo_size_rule"]
        if rule.get("measure") != "l2_total_on_erased":
            raise PlaceboRuleError(f"placebo size rule {rule} is not implemented; the team must decide it (DESIGN.md)")
        kinds = placebo_kinds(rule)
        self.kind = kinds[0] if kind is None else kind
        if self.kind not in kinds:
            raise PlaceboRuleError(f"placebo kind {self.kind!r} is not in the locked rule {list(kinds)}")
        self.primary = self.kind == kinds[0]
        self.label = "placebo" if self.primary else f"placebo-{self.kind}"
        self.rule = rule
        self._tally: tuple[int, float, float, float] | None = None  # cells, min r, max r, max |r - 1|

    def params(self) -> dict[str, Any]:
        if "kinds" not in self.rule:  # the key runs before kinds existed wrote
            return {"rule": self.rule, "color": list(PLACEBO_COLOR)}
        return {"rule": self.rule, "kind": self.kind}

    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray:
        real = _leak(pair, region, pair.shortcut - pair.clean)
        fake = _leak(pair, region, placebo_image(pair, self.kind) - pair.clean)
        real_size = float(np.linalg.norm(real))
        if self.kind == "orth" and real_size > 0:
            before = float(np.linalg.norm(fake))
            fake = fake - (float(np.vdot(fake, real)) / real_size**2) * real
            if float(np.linalg.norm(fake)) < ORTH_MIN_SHARE * before:
                raise PlaceboRuleError("the orth leaked part is (almost) parallel to the real one, so nothing is "
                                       "left to size-match")
        size = float(np.linalg.norm(fake))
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
