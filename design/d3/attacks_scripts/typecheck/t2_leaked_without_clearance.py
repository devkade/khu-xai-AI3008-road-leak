"""T2: score a leaked imputation while passing clearance=None. Must not type-check (no overload matches)."""

from __future__ import annotations

import sys

sys.path.insert(0, "/tmp/rd/design-D3/scratch-repo/toy/src")

from roadleak_d.provenance.run import Preregistered
from roadleak_d.scoring.cells import score_cells
from roadleak_d.scoring.key import AttributionMaps, Model
from roadleak_d.step7.imputations import ActualImputation
from roadleak_d.types import ImagePair, RoadSpec


def go(run: Preregistered, model: Model, pairs: list[ImagePair], maps: list[AttributionMaps],
       imp: ActualImputation, spec: RoadSpec) -> int:
    return score_cells(run, model=model, pairs=pairs, rankings=maps, imputation=imp,
                       noise_seeds=(2,), spec=spec, clearance=None)
