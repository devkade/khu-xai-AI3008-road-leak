"""Reading the shards back: the row count of every expected cell, and the shard manifest.

The parquet shards are git-ignored, so git cannot witness them. A manifest.json (which git does keep) records the
sha256 of every shard. It is written once, after all the scoring of that step is finished, and then committed, so
an interrupted run never leaves a half manifest behind (DESIGN.md D1).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from roadleak import paths
from roadleak.imputation import Imputation
from roadleak.provenance.run import Preregistered
from roadleak.scoring.cells import _kind, shard_rel, shard_state
from roadleak.scoring.key import AttributionMaps, Model, cell_inputs
from roadleak.types import ImagePair, RoadSpec, sha_bytes


class RowCountError(RuntimeError):
    pass


class ManifestError(RuntimeError):
    pass


def _cells(models, noise_seeds, rankings, imputations):
    for m in models:
        for s in noise_seeds:
            model_rankings = rankings[m.id] if isinstance(rankings, Mapping) else rankings
            for r in model_rankings:
                for imp in imputations:
                    yield m, s, r, imp


@dataclass(frozen=True)
class ActualLabels:
    """Which `imputation` label of the saved scores plays which role. Step 7 writes it, the analysis reads it, so the
    analysis never has to spell a label of an imputation that only Step 7 may build."""

    by_scale: Mapping[float, str]  # leaked part scale -> label
    leak_control: str  # the control the verdict reads
    leak_controls: Mapping[str, str] | None = None  # kind -> label of every control at scale 1, when more than one

    def auxiliary_controls(self) -> tuple[str, ...]:
        """The labels of the controls other than `leak_control`, in the order Step 7 wrote them."""
        return tuple(label for label in (self.leak_controls or {}).values() if label != self.leak_control)

    def all_labels(self) -> tuple[str, ...]:
        return (*self.by_scale.values(), self.leak_control, *self.auxiliary_controls())


def write_manifest(
    run: Preregistered,
    kind: str,
    *,
    labels: Mapping[str, object] | None = None,
    selfcheck: Mapping[str, object] | None = None,
) -> str:
    """sha256 of every shard under scores/<kind>/. Call once, after the last cell of that step.

    The manifest of the actual scores must carry `labels` (`by_scale` and `leak_control`, see `ActualLabels`) and
    Step 7's Quantus `selfcheck` result. Both ride in this one file because it is Step 7's only git-visible output:
    a second json written before it would dirty the tree, and a run that died between the two could not resume
    (the delta-lock check refuses a dirty tree). One atomic write leaves nothing in between.
    """
    if kind == "actual" and (not labels or {"by_scale", "leak_control"} - set(labels)):
        raise ManifestError("the manifest of the actual scores needs labels with by_scale and leak_control")
    if kind == "actual" and not selfcheck:
        raise ManifestError("the manifest of the actual scores needs the selfcheck result")
    base = run.dir / (paths.COUNTERFACTUAL_DIR if kind == "counterfactual" else paths.ACTUAL_DIR)
    entries = {
        str(p.relative_to(base)): sha_bytes(p.read_bytes()) for p in sorted(base.rglob("*.parquet"))
    }
    doc: dict[str, object] = {"kind": kind, "shards": entries}
    if labels:
        doc["labels"] = labels
    if selfcheck:
        doc["selfcheck"] = selfcheck
    body = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
    rel = paths.COUNTERFACTUAL_MANIFEST if kind == "counterfactual" else paths.ACTUAL_MANIFEST
    run.write_once(rel, body)
    return sha_bytes(body)


def actual_labels(run: Preregistered) -> ActualLabels:
    """The roles of the saved actual scores, from their manifest (the manifest is committed, so git witnesses it)."""
    if not run.exists(paths.ACTUAL_MANIFEST):
        raise ManifestError(f"{paths.ACTUAL_MANIFEST} is missing; Step 7 did not finish")
    labels = json.loads(run.read(paths.ACTUAL_MANIFEST)).get("labels")
    if not labels or {"by_scale", "leak_control"} - set(labels):
        raise ManifestError(f"{paths.ACTUAL_MANIFEST} has no labels; it was written without the roles")
    controls = labels.get("leak_controls")
    if controls is not None and labels["leak_control"] not in controls.values():
        raise ManifestError(f"{paths.ACTUAL_MANIFEST}: leak_control is not one of leak_controls")
    return ActualLabels({float(k): v for k, v in labels["by_scale"].items()}, labels["leak_control"], controls)


def actual_selfcheck(run: Preregistered) -> Mapping[str, object]:
    """Step 7's Quantus self check result, from the actual manifest."""
    if not run.exists(paths.ACTUAL_MANIFEST):
        raise ManifestError(f"{paths.ACTUAL_MANIFEST} is missing; Step 7 did not finish")
    result = json.loads(run.read(paths.ACTUAL_MANIFEST)).get("selfcheck")
    if not result:
        raise ManifestError(f"{paths.ACTUAL_MANIFEST} has no selfcheck result")
    return result


def verify_manifest(run: Preregistered, kind: str) -> int:
    """Every shard named in the manifest exists with that sha256, and no extra shard is lying around."""
    rel = paths.COUNTERFACTUAL_MANIFEST if kind == "counterfactual" else paths.ACTUAL_MANIFEST
    base = run.dir / (paths.COUNTERFACTUAL_DIR if kind == "counterfactual" else paths.ACTUAL_DIR)
    if not run.exists(rel):
        raise ManifestError(f"{rel} is missing; the step did not finish")
    want = json.loads(run.read(rel))["shards"]
    have = {str(p.relative_to(base)): sha_bytes(p.read_bytes()) for p in sorted(base.rglob("*.parquet"))}
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want))
    changed = sorted(k for k in set(want) & set(have) if want[k] != have[k])
    if missing or extra or changed:
        raise ManifestError(f"shards do not match {rel}: missing={missing[:3]} extra={extra[:3]} changed={changed[:3]}")
    return len(want)


def collect(
    run: Preregistered,
    *,
    models: Sequence[Model],
    pairs: Sequence[ImagePair],
    rankings: Sequence[AttributionMaps] | Mapping[str, Sequence[AttributionMaps]],
    imputations: Sequence[Imputation],
    noise_seeds: Sequence[int],
    spec: RoadSpec,
) -> pd.DataFrame:
    """Read every expected cell, checking the key, the row count and the manifest first (R121, R147, R124)."""
    kinds = {_kind(i) for i in imputations}
    for kind in sorted(kinds):
        verify_manifest(run, kind)
    n_rows = len(spec.ks) * len(pairs)
    frames, missing = [], []
    for model, noise_seed, maps, imputation in _cells(models, noise_seeds, rankings, imputations):
        rel = shard_rel(imputation, model, noise_seed, maps.name)
        inputs = cell_inputs(model, maps, pairs, spec, noise_seed, imputation)
        if shard_state(run.dir / rel, inputs, n_rows):
            frames.append(pd.read_parquet(run.dir / rel))
        else:
            missing.append(rel)
    if missing:
        raise RowCountError(f"{len(missing)} cells missing: {missing[:5]}")
    return pd.concat(frames, ignore_index=True)
