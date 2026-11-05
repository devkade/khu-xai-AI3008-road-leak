"""The ROAD scoring loop (docs/experiment.md 2). Own loop: the Quantus ROAD class fails on RGB and aggregates the first batch only.

`score_model` scores one model over the cells (noise seed x ranking x imputation) and writes one parquet shard per cell, so a
crashed run is repaired by calling it again. `collect` checks the row count of every expected cell before anything is averaged.
"""

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from roadleak.clearance import DeltaLockClearance
from roadleak.imputation import (
    COUNTERFACTUAL,
    ImagePair,
    Imputation,
    draw_stored_noise,
    erased_indices,
)

Predictor = Callable[[np.ndarray], np.ndarray]  # float32 (B,C,H,W) -> probabilities (B,K)


class DeltaLockRequired(RuntimeError):
    pass


class SpecMismatch(RuntimeError):
    pass


class RowCountError(RuntimeError):
    pass


@dataclass(frozen=True)
class RoadSpec:
    ks: tuple[int, ...]
    sigma: float
    tie_seed: int
    batch: int = 256

    def digest(self, pairs: Sequence[ImagePair]) -> str:
        body = json.dumps(
            {"ks": self.ks, "sigma": self.sigma, "tie_seed": self.tie_seed, "pairs": [p.id for p in pairs]}
        )
        return hashlib.sha256(body.encode()).hexdigest()[:16]


def _shard_path(out_dir: Path, model_id: str, seed: int, ranking: str, imputation: str) -> Path:
    return out_dir / model_id / f"{seed}-{ranking}-{imputation}.parquet"


def _valid(path: Path, digest: str, n_rows: int) -> bool:
    if not path.exists():
        return False
    try:
        meta = pq.read_metadata(path)
    except (OSError, pa.ArrowException):
        return False
    stored = (meta.metadata or {}).get(b"spec")
    if stored is not None and stored.decode() != digest:
        raise SpecMismatch(f"{path} was written with another spec")
    return stored is not None and meta.num_rows == n_rows


def _score_cell(predict, pairs, attrs, imputation, seed, spec, model_id, ranking) -> pd.DataFrame:
    rows = []
    for k in spec.ks:
        zs, meta = [], []
        for pair, attr in zip(pairs, attrs, strict=True):
            idx = erased_indices(attr, k, spec.tie_seed, pair.id)
            noise = draw_stored_noise(seed, pair.id, k, pair.clean.shape[0], len(idx))
            z = imputation(pair, idx, noise)
            keep = np.ones(pair.clean.shape[1] * pair.clean.shape[2], bool)
            keep[idx] = False
            if z.dtype != np.float64 or not np.array_equal(
                z.reshape(z.shape[0], -1)[:, keep], pair.shortcut.reshape(z.shape[0], -1)[:, keep]
            ):
                raise ValueError(f"imputation '{imputation.label}' changed the kept region or left float64")
            zs.append(z)
            meta.append((pair, len(idx)))
        probs = []
        for i in range(0, len(zs), spec.batch):
            batch = np.stack(zs[i : i + spec.batch]).astype(np.float32)  # float32 only here
            probs.append(np.asarray(predict(batch), dtype=np.float64))
        p = np.concatenate(probs)
        if not np.isfinite(p).all():
            raise ValueError("model returned non-finite probabilities")
        for (pair, n), pi in zip(meta, p, strict=True):
            rows.append((model_id, seed, ranking, imputation.label, k, pair.id, n, float(pi[pair.label]), bool(pi.argmax() == pair.label)))
    return pd.DataFrame(
        rows, columns=["model_id", "noise_seed", "ranking", "imputation", "k", "pair_id", "n_erased", "p_correct", "correct"]
    )


def score_model(
    *,
    model_id: str,
    predict: Predictor,
    pairs: Sequence[ImagePair],
    rankings: Mapping[str, np.ndarray],
    imputations: Sequence[Imputation],
    noise_seeds: Sequence[int],
    spec: RoadSpec,
    out_dir: str | Path,
    clearance: DeltaLockClearance | None = None,
) -> int:
    """Score one model. Returns the number of cells computed (finished cells are skipped)."""
    for imputation in imputations:
        if imputation.label != COUNTERFACTUAL and not isinstance(clearance, DeltaLockClearance):
            raise DeltaLockRequired(
                f"imputation '{imputation.label}' needs a DeltaLockClearance from step7.verify_delta_lock (docs/experiment.md 3.2)"
            )
    out_dir = Path(out_dir)
    digest = spec.digest(pairs)
    n_rows = len(spec.ks) * len(pairs)
    done = 0
    for seed in noise_seeds:
        for ranking, attrs in rankings.items():
            if len(attrs) != len(pairs):
                raise ValueError(f"ranking '{ranking}' has {len(attrs)} maps for {len(pairs)} pairs")
            for imputation in imputations:
                path = _shard_path(out_dir, model_id, seed, ranking, imputation.label)
                if _valid(path, digest, n_rows):
                    continue
                df = _score_cell(predict, pairs, attrs, imputation, seed, spec, model_id, ranking)
                path.parent.mkdir(parents=True, exist_ok=True)
                table = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata({"spec": digest})
                tmp = path.with_suffix(".tmp")
                pq.write_table(table, tmp)
                os.replace(tmp, path)
                done += 1
    return done


def collect(
    out_dir: str | Path,
    *,
    model_ids: Sequence[str],
    noise_seeds: Sequence[int],
    rankings: Sequence[str],
    imputations: Sequence[str],
    spec: RoadSpec,
    pairs: Sequence[ImagePair],
) -> pd.DataFrame:
    """Read every expected cell; raise RowCountError listing the missing or short ones."""
    out_dir = Path(out_dir)
    digest = spec.digest(pairs)
    n_rows = len(spec.ks) * len(pairs)
    frames, bad = [], []
    for m in model_ids:
        for s in noise_seeds:
            for r in rankings:
                for imputation in imputations:
                    path = _shard_path(out_dir, m, s, r, imputation)
                    if not _valid(path, digest, n_rows):
                        bad.append(path.name if not path.exists() else f"{path.name} (short or unstamped)")
                        continue
                    frames.append(pd.read_parquet(path))
    if bad:
        raise RowCountError(f"{len(bad)} cells missing or wrong: {bad[:5]}")
    return pd.concat(frames, ignore_index=True)
