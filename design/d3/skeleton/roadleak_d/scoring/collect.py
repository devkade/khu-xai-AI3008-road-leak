"""Reading the shards back: the row count of every expected cell, and the shard manifest.

The parquet shards are git-ignored, so git cannot witness them. A manifest.json (which git does keep) records the
sha256 of every shard. It is written once, after all the scoring of that step is finished, and then committed, so
an interrupted run never leaves a half manifest behind (DESIGN.md D1).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pandas as pd

from roadleak_d import paths
from roadleak_d.imputation import Imputation
from roadleak_d.provenance.run import Preregistered
from roadleak_d.scoring.cells import _kind, shard_rel, shard_state
from roadleak_d.scoring.key import AttributionMaps, Model, cell_inputs
from roadleak_d.types import ImagePair, RoadSpec, sha_bytes


class RowCountError(RuntimeError):
    pass


class ManifestError(RuntimeError):
    pass


def _cells(models, noise_seeds, rankings, imputations, model_filter=None):
    for m in models:
        for s in noise_seeds:
            for r in rankings:
                for imp in imputations:
                    yield m, s, r, imp


def write_manifest(run: Preregistered, kind: str) -> str:
    """sha256 of every shard under scores/<kind>/. Call once, after the last cell of that step."""
    base = run.dir / (paths.COUNTERFACTUAL_DIR if kind == "counterfactual" else paths.ACTUAL_DIR)
    entries = {
        str(p.relative_to(base)): sha_bytes(p.read_bytes()) for p in sorted(base.rglob("*.parquet"))
    }
    body = (json.dumps({"kind": kind, "shards": entries}, indent=2, sort_keys=True) + "\n").encode()
    rel = paths.COUNTERFACTUAL_MANIFEST if kind == "counterfactual" else paths.ACTUAL_MANIFEST
    run.write_once(rel, body)
    return sha_bytes(body)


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
    rankings: Sequence[AttributionMaps],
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
