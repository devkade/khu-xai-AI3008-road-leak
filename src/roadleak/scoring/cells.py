"""Our own ROAD loop and resumable shard writing (docs/experiment.md 2: the Quantus ROAD class is not used).

Resume rules for a cell:
    shard missing              -> compute and write once
    shard there, key equal     -> skip
    shard there, key different -> StaleCell. Never reused, never overwritten; a recompute is a new run.

The loop owns the erased region, the stored noise and the counterfactual imputation. An imputation object only ever
receives the finished z_cf, so both imputations share one epsilon by construction. float32 appears on one line.

The fills of a k are built in forked processes, one block of image pairs each, and come back in pair order; the model
then scores them in the parent. Every fill is a function of its own (pair, k, noise seed), so the rows are bit for
bit the ones a single process writes.
"""

from __future__ import annotations

import io
import multiprocessing
import os
from collections.abc import Iterable, Sequence
from typing import Any, overload

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from roadleak import paths
from roadleak.imputation import (
    CounterfactualImputation,
    Imputation,
    LeakedImputation,
    counterfactual_imputation,
)
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.provenance.prereg import DeltaLockRequired
from roadleak.provenance.run import Preregistered
from roadleak.scoring.key import (
    AttributionMaps,
    Model,
    canon,
    cell_inputs,
    cell_key,
    changed_inputs,
)
from roadleak.types import (
    ROAD_ROW_COLUMNS,
    ImagePair,
    RoadRow,
    RoadSpec,
    draw_stored_noise,
    erased_region,
)


class StaleCell(RuntimeError):
    pass


class CorruptCell(RuntimeError):
    pass


def _kind(imputation: Imputation) -> str:
    return "counterfactual" if isinstance(imputation, CounterfactualImputation) else "actual"


def shard_rel(imputation: Imputation, model: Model, noise_seed: int, ranking: str) -> str:
    return paths.shard(_kind(imputation), model.id, noise_seed, ranking, imputation.label)


def shard_state(path, inputs, n_rows: int) -> bool:
    """True when the shard is finished and current. Stale or corrupt shards raise."""
    if not path.exists():
        return False
    try:
        meta = pq.read_metadata(path)
        stored = (meta.metadata or {})[b"inputs"].decode()
        rows = meta.num_rows
    except (OSError, pa.ArrowException, KeyError) as e:
        raise CorruptCell(f"{path.name}: unreadable or unstamped shard") from e
    if stored != canon(inputs):
        import json

        raise StaleCell(f"{path.name}: inputs changed {changed_inputs(json.loads(stored), inputs)}; start a new run")
    if rows != n_rows:
        raise CorruptCell(f"{path.name}: {rows} rows, expected {n_rows}")
    return True


def require_counterfactual_cell(run, model, pairs, maps, noise_seed, spec) -> None:
    """Step 7 must reuse the exact inputs of the finished counterfactual cell."""
    imputation = CounterfactualImputation()
    inputs = cell_inputs(model, maps, pairs, spec, noise_seed, imputation)
    path = run.dir / shard_rel(imputation, model, noise_seed, maps.name)
    if not shard_state(path, inputs, len(pairs) * len(spec.ks)):
        raise StaleCell(f"counterfactual cell {path.name} is missing; finish Step 5 with the same inputs first")


def fill_workers() -> int:
    """Processes that build the fills: the CPUs this process may run on, which in a Slurm job is its allocation."""
    return len(os.sched_getaffinity(0))


# The cell a fill worker reads. Filled before the fork, so workers inherit the pairs, maps and imputation instead of
# receiving pickles of them (a DeltaLockClearance and an ImagePair are not built to travel).
_CELL: dict[str, Any] = {}


def _fills(task: tuple[int, int, int]) -> tuple[np.ndarray, list[int], Any]:
    """Fills of pairs[start:stop] at k, their erased pixel counts, and the imputation's tally for them."""
    k, start, stop = task
    pairs, maps, imputation = _CELL["pairs"], _CELL["maps"], _CELL["imputation"]
    noise_seed, spec = _CELL["noise_seed"], _CELL["spec"]
    fills, counts = [], []
    for pair, attr in zip(pairs[start:stop], maps.maps[start:stop], strict=True):
        region = erased_region(attr, k, spec.tie_seed, pair.id)
        noise = draw_stored_noise(noise_seed, pair.id, k, pair.clean.shape[0], len(region.idx))
        z_cf = counterfactual_imputation(pair, region, noise, spec.sigma)
        imputed = imputation.apply(pair, region, z_cf)
        c = imputed.shape[0]
        keep = np.ones(imputed.shape[1] * imputed.shape[2], bool)
        keep[region.idx] = False
        if imputed.dtype != np.float64:
            raise ValueError(f"imputation '{imputation.label}' did not return float64")
        if not np.array_equal(imputed.reshape(c, -1)[:, keep], pair.shortcut.reshape(c, -1)[:, keep]):
            raise ValueError(f"imputation '{imputation.label}' changed the kept region")
        fills.append(imputed)
        counts.append(len(region.idx))
    tally = imputation.take_tally() if isinstance(imputation, LeakedImputation) else None
    return np.stack(fills), counts, tally


def _score_cell(
    model: Model,
    pairs: Sequence[ImagePair],
    maps: AttributionMaps,
    imputation: Imputation,
    noise_seed: int,
    spec: RoadSpec,
    *,
    workers: int | None = None,
) -> pd.DataFrame:
    """One cell's rows. `workers` processes build the fills (default `fill_workers()`); 1 builds them here."""
    workers = fill_workers() if workers is None else workers
    if len(maps.maps) != len(pairs):
        raise ValueError(f"ranking '{maps.name}' has {len(maps.maps)} maps for {len(pairs)} image pairs")
    if not pairs or workers < 1:
        raise ValueError(f"a cell needs image pairs and at least one fill worker (pairs {len(pairs)}, workers {workers})")
    n = len(pairs)
    block = -(-n // workers)
    tasks = [(k, start, min(start + block, n)) for k in spec.ks for start in range(0, n, block)]
    leaked = isinstance(imputation, LeakedImputation)
    # Set the tally aside so the forked copies start empty; each block's tally is merged back as it arrives.
    held = imputation.take_tally() if leaked else None
    _CELL.update(pairs=pairs, maps=maps, imputation=imputation, noise_seed=noise_seed, spec=spec)
    try:
        if workers > 1:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                return _rows(model, pairs, maps, imputation, noise_seed, spec, pool.imap(_fills, tasks))
        return _rows(model, pairs, maps, imputation, noise_seed, spec, map(_fills, tasks))
    finally:
        _CELL.clear()
        if leaked:
            imputation.add_tally(held)


def _rows(
    model: Model,
    pairs: Sequence[ImagePair],
    maps: AttributionMaps,
    imputation: Imputation,
    noise_seed: int,
    spec: RoadSpec,
    blocks: Iterable[tuple[np.ndarray, list[int], Any]],
) -> pd.DataFrame:
    """Score the fills `blocks` yields, k after k and in pair order within each k."""
    blocks = iter(blocks)
    rows: list[tuple] = []
    for k in spec.ks:
        fills, counts = [], []
        while len(counts) < len(pairs):
            block, block_counts, tally = next(blocks)
            fills.append(block)
            counts.extend(block_counts)
            if tally is not None:
                imputation.add_tally(tally)
        batch_z = np.concatenate(fills)
        probs = []
        for i in range(0, len(batch_z), spec.batch):
            x = batch_z[i : i + spec.batch].astype(np.float32)  # the only float32 cast
            probs.append(np.asarray(model.predict(x), dtype=np.float64))
        p = np.concatenate(probs)
        if not np.isfinite(p).all():
            raise ValueError("the model returned non-finite probabilities")
        for pair, n, pi in zip(pairs, counts, p, strict=True):
            rows.append(
                RoadRow(
                    model.id, model.role.value, noise_seed, maps.name, imputation.label, k, pair.id, n,
                    float(pi[pair.label]), bool(pi.argmax() == pair.label),
                ).as_tuple()
            )
    return pd.DataFrame(rows, columns=list(ROAD_ROW_COLUMNS))


def _guard(imputation: Imputation, clearance: DeltaLockClearance | None, model: Model) -> None:
    """A leaked imputation needs a clearance from the same lock, and the model must be the locked, gate-passed one."""
    if isinstance(imputation, LeakedImputation):
        if not isinstance(clearance, DeltaLockClearance):
            raise DeltaLockRequired("an imputation with a leaked part is scored only with a DeltaLockClearance")
        clearance.recheck()
        if imputation.lock_commit != clearance.lock_commit:
            raise DeltaLockRequired("the imputation was built under another lock")
        locked = {m.id: m.checkpoint_sha256 for m in clearance.lock.gate_passed_models}
        if model.id not in locked:
            raise DeltaLockRequired(f"model {model.id} is not in the locked gate-passed list")
        if locked[model.id] != model.checkpoint_sha256:
            raise DeltaLockRequired(f"model {model.id}: the checkpoint differs from the locked one")
    elif type(imputation) is not CounterfactualImputation:
        raise DeltaLockRequired(
            f"unknown imputation type {type(imputation).__name__}: only CounterfactualImputation and LeakedImputation are scored"
        )


@overload
def score_cells(run: Preregistered, *, model: Model, pairs: Sequence[ImagePair], rankings: Sequence[AttributionMaps],
                imputation: CounterfactualImputation, noise_seeds: Sequence[int], spec: RoadSpec,
                clearance: None = None) -> int: ...
@overload
def score_cells(run: Preregistered, *, model: Model, pairs: Sequence[ImagePair], rankings: Sequence[AttributionMaps],
                imputation: LeakedImputation, noise_seeds: Sequence[int], spec: RoadSpec,
                clearance: DeltaLockClearance) -> int: ...
def score_cells(
    run: Preregistered,
    *,
    model: Model,
    pairs: Sequence[ImagePair],
    rankings: Sequence[AttributionMaps],
    imputation: Imputation,
    noise_seeds: Sequence[int],
    spec: RoadSpec,
    clearance: DeltaLockClearance | None = None,
) -> int:
    """Score one model over its cells. Returns how many cells were computed; finished cells are skipped."""
    if not isinstance(run, Preregistered):
        raise DeltaLockRequired("scoring needs a Preregistered run (tag prereg-v1)")
    _guard(imputation, clearance, model)
    if isinstance(imputation, LeakedImputation):
        from roadleak.scoring.collect import verify_manifest

        verify_manifest(run, "counterfactual")
    # the scorer fetches the committed dataset manifest itself; a pair issued against any other one is refused
    manifest = run.dataset_manifest()
    for pair in pairs:
        manifest.require(pair)
    n_rows = len(spec.ks) * len(pairs)
    done = 0
    for noise_seed in noise_seeds:
        for maps in rankings:
            if len(maps.maps) != len(pairs):
                raise ValueError(f"ranking '{maps.name}' has {len(maps.maps)} maps for {len(pairs)} image pairs")
            if isinstance(imputation, LeakedImputation):
                require_counterfactual_cell(run, model, pairs, maps, noise_seed, spec)
            inputs = cell_inputs(model, maps, pairs, spec, noise_seed, imputation)
            rel = shard_rel(imputation, model, noise_seed, maps.name)
            if shard_state(run.dir / rel, inputs, n_rows):
                continue
            df = _score_cell(model, pairs, maps, imputation, noise_seed, spec)
            table = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(
                {"inputs": canon(inputs), "key": cell_key(inputs)}
            )
            buf = io.BytesIO()
            pq.write_table(table, buf)
            run.write_once(rel, buf.getvalue())
            done += 1
    return done
