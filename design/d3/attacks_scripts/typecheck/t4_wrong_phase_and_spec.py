"""T4: a Run (pre prereg-v1) where a Preregistered is required, and a str where RoadSpec wants a float."""

from __future__ import annotations

from roadleak_d.imputation import CounterfactualImputation
from roadleak_d.provenance.run import Run
from roadleak_d.scoring.cells import score_cells
from roadleak_d.scoring.key import AttributionMaps, Model
from roadleak_d.types import ImagePair, RoadSpec


def go(run: Run, model: Model, pairs: list[ImagePair], maps: list[AttributionMaps]) -> int:
    spec = RoadSpec(ks=(20,), sigma="0.01", tie_seed=7)
    return score_cells(run, model=model, pairs=pairs, rankings=maps,
                       imputation=CounterfactualImputation(), noise_seeds=(2,), spec=spec)
