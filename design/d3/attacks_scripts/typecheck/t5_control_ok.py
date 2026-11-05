"""T5 control: the sanctioned calls. Must type-check with 0 errors."""

from __future__ import annotations

from collections.abc import Sequence

from roadleak_d.imputation import CounterfactualImputation
from roadleak_d.provenance.lock.verify import DeltaLockClearance
from roadleak_d.provenance.run import Preregistered
from roadleak_d.scoring.cells import score_cells
from roadleak_d.scoring.key import AttributionMaps, Model
from roadleak_d.types import ImagePair, RoadSpec


def step5(run: Preregistered, model: Model, pairs: Sequence[ImagePair], maps: Sequence[AttributionMaps],
          spec: RoadSpec) -> int:
    return score_cells(run, model=model, pairs=pairs, rankings=maps,
                       imputation=CounterfactualImputation(), noise_seeds=(2, 3), spec=spec)


def step7(run: Preregistered, model: Model, pairs: Sequence[ImagePair], maps: Sequence[AttributionMaps],
          spec: RoadSpec, clearance: DeltaLockClearance) -> int:
    import sys

    sys.path.insert(0, "/tmp/rd/design-D3/scratch-repo/toy/src")
    from roadleak_d.step7.imputations import ActualImputation

    return score_cells(run, model=model, pairs=pairs, rankings=maps,
                       imputation=ActualImputation(clearance, 1.0), noise_seeds=(2, 3), spec=spec,
                       clearance=clearance)
