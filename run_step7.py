"""The only file outside step7/ that may import step7 (docs/experiment.md 3.2).

Order: verify the delta-lock, read the locked values from their tags, run the Quantus self check, score the three
imputations, then write the shard manifest once (with the self check result inside) and hand it to the human to
commit. The manifest is the only git-visible file Step 7 writes, and it is written last in one atomic step, so a
run that dies at any point leaves only git-ignored shards and resumes with the same command.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import pyarrow.parquet as pq

from roadleak import paths
from roadleak.imputation import CounterfactualImputation
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import DeltaLockClearance, verify_delta_lock
from roadleak.provenance.run import Preregistered
from roadleak.scoring.cells import require_counterfactual_cell, score_cells, shard_rel
from roadleak.scoring.collect import verify_manifest, write_manifest
from roadleak.scoring.key import (
    AttributionMaps,
    Model,
    canon,
    cell_inputs,
    changed_inputs,
)
from roadleak.steps.step7.imputations import (
    ActualImputation,
    PlaceboImputation,
    placebo_kinds,
)
from roadleak.steps.step7.selfcheck import run_selfcheck
from roadleak.types import ImagePair, RoadSpec, image_pairs_sha256

# The inputs of a counterfactual cell that Step 7 must reuse unchanged (docs/experiment.md 3.2 비교 입력).
COMPARED = (
    "model.checkpoint_sha256",
    "ranking.maps_sha256",
    "image_pairs_sha256",
    "spec.ks",
    "spec.sigma",
    "spec.tie_seed",
    "noise_seed",
)


def leaked_imputations(clearance: DeltaLockClearance, scales: Sequence[float]) -> list[Any]:
    kinds = placebo_kinds(DeltaLockValues(clearance)["placebo_size_rule"])
    return [ActualImputation(clearance, s) for s in scales] + [PlaceboImputation(clearance, k) for k in kinds]


def _counterfactual_inputs(reg: Preregistered, model: Model, maps: AttributionMaps, seed: int) -> dict[str, Any]:
    """The `inputs` stamp of the finished counterfactual shard for this cell."""
    metadata = pq.read_metadata(reg.dir / shard_rel(CounterfactualImputation(), model, seed, maps.name)).metadata or {}
    return json.loads(metadata[b"inputs"].decode())


def ranking_specs(
    spec: RoadSpec, maps: Sequence[AttributionMaps], ks_by_ranking: Mapping[str, Sequence[int]],
) -> list[tuple[RoadSpec, list[AttributionMaps]]]:
    """`maps` grouped by the spec each is scored with: the registered k grid, or a watermark shape's own k."""
    groups: dict[tuple[int, ...], list[AttributionMaps]] = {}
    for item in maps:
        groups.setdefault(tuple(ks_by_ranking.get(item.name, spec.ks)), []).append(item)
    return [(replace(spec, ks=ks), group) for ks, group in groups.items()]


def comparison_inputs(
    reg: Preregistered,
    clearance: DeltaLockClearance,
    models: Sequence[Model],
    pairs: Sequence[ImagePair],
    by_model: Mapping[str, Sequence[AttributionMaps]],
    noise_seeds: Sequence[int],
    spec: RoadSpec,
    ks_by_ranking: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Step 7's inputs against the ones the counterfactual cells were scored with.

    `require_counterfactual_cell` asserts the same equality; this keeps the leaves apart so the record says which
    input moved. `fields` has one entry per input docs/experiment.md 3.2 names.
    """
    changed: set[str] = set()
    cells = 0
    for model in models:
        for cell_spec, group in ranking_specs(spec, by_model[model.id], ks_by_ranking or {}):
            for maps in group:
                for seed in noise_seeds:
                    current = json.loads(canon(cell_inputs(model, maps, pairs, cell_spec, seed,
                                                           CounterfactualImputation())))
                    changed.update(changed_inputs(_counterfactual_inputs(reg, model, maps, seed), current))
                    cells += 1
    locked = {record.id: record.checkpoint_sha256 for record in clearance.lock.gate_passed_models}
    checkpoints = {
        model.id: {"locked": locked[model.id], "measured": model.checkpoint_sha256,
                   "matches": locked[model.id] == model.checkpoint_sha256}
        for model in models
    }
    return {
        "matches": not changed and all(c["matches"] for c in checkpoints.values()),
        "changed": sorted(changed),
        "fields": {name: name not in changed for name in COMPARED},
        "cells": cells,
        "checkpoints": checkpoints,
        "inputs": {
            "image_pairs_sha256": image_pairs_sha256(pairs),
            "spec": spec.as_json(),
            "noise_seeds": list(noise_seeds),
            "map_sha256": {model.id: {maps.name: maps.sha256 for maps in by_model[model.id]} for model in models},
        },
    }


def run_step7(
    reg: Preregistered,
    *,
    models: Sequence[Model],
    pairs: Sequence[ImagePair],
    rankings: Sequence[AttributionMaps] | Mapping[str, Sequence[AttributionMaps]],
    noise_seeds: Sequence[int],
    spec: RoadSpec,
    scales: Sequence[float],
    require_push: bool,
    selfcheck_rows: int = 100,
    selfcheck_draw_seed: int = 0,
    finish: bool = True,
    stop_after: int | None = None,
    ks_by_ranking: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """`stop_after` exists so a test can interrupt the run in the middle and resume it. `ks_by_ranking` gives the
    watermark shapes their own k (every other ranking uses `spec.ks`), exactly as Step 5 scored their counterfactual.
    """
    ks_by_ranking = dict(ks_by_ranking or {})
    clearance = verify_delta_lock(reg, require_push=require_push)
    expected = reg.prereg_at(paths.PREREG_V1_TAG)
    if float(expected["sigma"]) != float(spec.sigma):
        raise RuntimeError(f"sigma {spec.sigma} is not the prereg value {expected['sigma']}")
    if sorted(noise_seeds) != sorted(expected["noise_seeds_measure"]):
        raise RuntimeError(f"noise seeds {list(noise_seeds)} are not the prereg value {expected['noise_seeds_measure']}")
    if sorted(scales) != sorted(expected["leaked_part_scales"]):
        raise RuntimeError(f"scales {list(scales)} are not the prereg value {expected['leaked_part_scales']}")
    values = DeltaLockValues(clearance)
    locked_ids = values.gate_passed_models.ids()
    if sorted(m.id for m in models) != sorted(locked_ids):
        raise RuntimeError(f"models {sorted(m.id for m in models)} are not the locked gate-passed list {sorted(locked_ids)}")
    if isinstance(rankings, Mapping):
        if set(rankings) != set(locked_ids):
            raise ValueError("rankings must cover exactly the locked model ids")
        by_model = rankings
    else:
        by_model = {model.id: rankings for model in models}
    # Validate all comparisons before building a leaked imputation or writing any shard.
    verify_manifest(reg, "counterfactual")
    for model in models:
        if not by_model[model.id]:
            raise ValueError(f"model {model.id} has no rankings")
        for cell_spec, group in ranking_specs(spec, by_model[model.id], ks_by_ranking):
            for maps in group:
                for seed in noise_seeds:
                    require_counterfactual_cell(reg, model, pairs, maps, seed, cell_spec)
    comparison = comparison_inputs(reg, clearance, models, pairs, by_model, noise_seeds, spec, ks_by_ranking)
    all_maps = [maps for model in models for maps in by_model[model.id]]
    result = run_selfcheck(clearance, pairs=pairs, rankings=all_maps, spec=spec, noise_seeds=noise_seeds,
                           n_rows=selfcheck_rows, draw_seed=selfcheck_draw_seed, ks_by_ranking=ks_by_ranking)
    leaked = leaked_imputations(clearance, scales)
    computed = 0
    for imputation in leaked:
        for model in models:
            if stop_after is not None and computed >= stop_after:
                return {"selfcheck": result, "cells": computed, "interrupted": True, "comparison": comparison,
                        "selfcheck_draw_seed": selfcheck_draw_seed, "size_matching": None}
            for cell_spec, group in ranking_specs(spec, by_model[model.id], ks_by_ranking):
                computed += score_cells(
                    reg, model=model, pairs=pairs, rankings=group, imputation=imputation,
                    noise_seeds=noise_seeds, spec=cell_spec, clearance=clearance,
                )
    if finish and not reg.exists(paths.ACTUAL_MANIFEST):
        controls = [i for i in leaked if isinstance(i, PlaceboImputation)]
        labels: dict[str, Any] = {
            "by_scale": {f"{i.scale:g}": i.label for i in leaked if isinstance(i, ActualImputation)},
            "leak_control": next(i.label for i in controls if i.primary),
        }
        if len(controls) > 1:
            labels["leak_controls"] = {i.kind: i.label for i in controls}
        write_manifest(reg, "actual", labels=labels, selfcheck=result)
    controls = [i for i in leaked if isinstance(i, PlaceboImputation)]
    size = next(i.size_matching() for i in controls if i.primary)
    if len(controls) > 1:
        size = {**size, "by_kind": {i.kind: i.size_matching() for i in controls}}
    return {"selfcheck": result, "cells": computed, "interrupted": False, "comparison": comparison,
            "selfcheck_draw_seed": selfcheck_draw_seed, "size_matching": size}
