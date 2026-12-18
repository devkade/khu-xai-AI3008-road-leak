"""The second file outside step7/ that may import step7 (docs/feedback-runs.md 4절, docs/experiment.md 3.2).

It builds fills of the shortcut image, so every entry here takes a `DeltaLockClearance` that
`roadleak.steps.feedback_run` obtained from the source run's delta-lock before loading this file.

  score_fills   experiment A: fill method x erasure unit, both sides, on the source run's locked models
  roar_train    experiment B: one ROAR retraining (fill, ranking, k, seed) and its test scores
  example_fills pictures for the report: every (fill, side) of a few photos at one k, with the model's probability
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roadleak import parallel
from roadleak.attribution.units import unit_labels, unit_region
from roadleak.imputation import _nli
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.steps.step7.feedback.fills import (
    FILLS,
    NLI,
    NLI_WIDE,
    SOURCE_FREE,
    ActualFiller,
    compose,
    fill_values,
)
from roadleak.types import ImagePair, draw_stored_noise, erased_count

ROW_COLUMNS = ("model_id", "noise_seed", "ranking", "unit", "fill", "side", "k", "pair_id", "n_erased",
               "p_correct", "correct")
COUNTERFACTUAL, ACTUAL = "counterfactual", "actual"
SELFCHECK_TOL = 1e-6


def variants(fills: Sequence[str]) -> list[tuple[str, str]]:
    """(fill, side) pairs scored per erased region. Source-free fills have one side only: both are the same."""
    out = [(f, COUNTERFACTUAL) for f in fills]
    out += [(f, ACTUAL) for f in fills if f not in SOURCE_FREE]
    return out


def _region_fills(filler: ActualFiller, pair: ImagePair, idx: np.ndarray, noise: np.ndarray,
                  fills: Sequence[str], sigma: float, dataset_mean: np.ndarray) -> list[np.ndarray]:
    nli_cf = nli_ac = None
    if NLI in fills or NLI_WIDE in fills:
        nli_cf = _nli.solve(pair.clean, idx)
        nli_ac = _nli.solve(pair.shortcut, idx)
    out = []
    for kind, side in variants(fills):
        kw = {"noise": noise, "sigma": sigma, "dataset_mean": dataset_mean}
        if side == COUNTERFACTUAL:
            out.append(compose(pair.shortcut, idx, fill_values(pair.clean, idx, kind, nli_solved=nli_cf, **kw)))
        else:
            out.append(filler.fill_array(pair.shortcut, idx, kind, nli_solved=nli_ac, **kw))
    return out


def _fill_block(shared: tuple, task: tuple[int, int, int]) -> tuple[np.ndarray, list[int]]:
    """Fills for pairs[start:stop] at k: (variants, n, C, H, W) float64, and the erased counts."""
    filler, pairs, attr, labels, fills, sigma, dataset_mean, tie_seed, noise_seed = shared
    k, start, stop = task
    blocks, counts = [], []
    for j in range(start, stop):
        pair = pairs[j]
        region = unit_region(attr[j], k, labels[j], tie_seed, pair.id)
        noise = draw_stored_noise(noise_seed, pair.id, k, pair.clean.shape[0], len(region.idx)).values
        blocks.append(np.stack(_region_fills(filler, pair, region.idx, noise, fills, sigma, dataset_mean)))
        counts.append(len(region.idx))
    return np.stack(blocks, axis=1), counts


@contextmanager
def _shown():
    """Print an error before the worker pool closes: a pool shutdown that hangs would otherwise hide it."""
    try:
        yield
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise


def _predict(model, batch: np.ndarray, size: int) -> np.ndarray:
    probs = []
    for i in range(0, len(batch), size):
        probs.append(np.asarray(model.predict(batch[i:i + size].astype(np.float32)), dtype=np.float64))
    p = np.concatenate(probs)
    if not np.isfinite(p).all():
        raise ValueError("the model returned non-finite probabilities")
    return p


def score_cell(clearance: DeltaLockClearance, *, model, pairs: Sequence[ImagePair], attr: np.ndarray,
               labels: Sequence[np.ndarray | None], ranking: str, unit: str, fills: Sequence[str],
               ks: Sequence[int], sigma: float, tie_seed: int, noise_seed: int, dataset_mean: np.ndarray,
               batch: int, workers: int | None = None) -> pd.DataFrame:
    """Rows of one (model, unit, ranking): every k, pair and (fill, side)."""
    filler = ActualFiller(clearance)
    workers = parallel.cpu_count() if workers is None else workers
    shared = (filler, pairs, attr, labels, tuple(fills), sigma, np.asarray(dataset_mean, np.float64),
              tie_seed, noise_seed)
    parts = parallel.blocks(len(pairs), workers)
    tasks = [(k, a, b) for k in ks for a, b in parts]
    names = variants(fills)
    rows: list[tuple] = []
    t0 = time.perf_counter()
    with closing(parallel.ordered_map(_fill_block, shared, tasks, workers=workers)) as it, _shown():
        for k in ks:
            got, counts = [], []
            for _ in parts:
                block, c = next(it)
                got.append(block)
                counts.extend(c)
            z = np.concatenate(got, axis=1)
            t_fill = time.perf_counter()
            for v, (kind, side) in enumerate(names):
                p = _predict(model, z[v], batch)
                for pair, n, pi in zip(pairs, counts, p, strict=True):
                    rows.append((model.id, noise_seed, ranking, unit, kind, side, k, pair.id, n,
                                 float(pi[pair.label]), bool(pi.argmax() == pair.label)))
            print(f"  {model.id} {unit} {ranking} k={k}: {time.perf_counter() - t0:.0f}s so far "
                  f"(predict {time.perf_counter() - t_fill:.1f}s)", flush=True)
    return pd.DataFrame(rows, columns=list(ROW_COLUMNS))


def example_fills(clearance: DeltaLockClearance, *, model, pairs: Sequence[ImagePair], attr: np.ndarray,
                  labels: Sequence[np.ndarray | None], fills: Sequence[str], k: int, sigma: float, tie_seed: int,
                  noise_seed: int, dataset_mean: np.ndarray, batch: int) -> dict[str, Any]:
    """The images score_cell feeds the model for `pairs` at one k, kept for drawing, and the correct-class probability.

    Same region, stored noise and fills as score_cell; nothing is written to the scores.
    """
    filler = ActualFiller(clearance)
    mean = np.asarray(dataset_mean, np.float64)
    images, masks, probs = [], [], []
    for j, pair in enumerate(pairs):
        region = unit_region(attr[j], k, labels[j], tie_seed, pair.id)
        noise = draw_stored_noise(noise_seed, pair.id, k, pair.clean.shape[0], len(region.idx)).values
        z = np.stack(_region_fills(filler, pair, region.idx, noise, fills, sigma, mean))
        probs.append(_predict(model, z, batch)[:, pair.label])
        images.append(z)
        mask = np.zeros(pair.clean.shape[1] * pair.clean.shape[2], bool)
        mask[region.idx] = True
        masks.append(mask.reshape(pair.clean.shape[1:]))
    return {"variants": np.array([f"{f}|{s}" for f, s in variants(fills)]), "pair_ids": np.array([p.id for p in pairs]),
            "clean": np.stack([p.clean for p in pairs]), "shortcut": np.stack([p.shortcut for p in pairs]),
            "masks": np.stack(masks), "images": np.stack(images), "p_correct": np.stack(probs),
            "p_clean": _predict(model, np.stack([p.clean for p in pairs]), batch)[np.arange(len(pairs)),
                                                                                    [p.label for p in pairs]],
            "p_shortcut": _predict(model, np.stack([p.shortcut for p in pairs]), batch)[np.arange(len(pairs)),
                                                                                        [p.label for p in pairs]],
            "k": k, "model_id": model.id}


def selfcheck_against_step7(rows: pd.DataFrame, counterfactual: pd.DataFrame, actual: pd.DataFrame) -> dict:
    """NLI sigma 0.01 at pixel unit must reproduce Step 5's counterfactual and Step 7's actual-s1 row by row."""
    out = {}
    for side, ref in ((COUNTERFACTUAL, counterfactual), (ACTUAL, actual)):
        mine = rows[(rows["fill"] == NLI) & (rows["side"] == side) & (rows["unit"] == "pixel")]
        merged = mine.merge(ref[["k", "pair_id", "p_correct"]], on=["k", "pair_id"], suffixes=("", "_ref"))
        if len(merged) != len(mine) or merged.empty:
            raise RuntimeError(f"self check {side}: {len(merged)} of {len(mine)} rows found in the Step 5/7 shard")
        gap = float((merged["p_correct"] - merged["p_correct_ref"]).abs().max())
        out[side] = {"rows": len(merged), "max_abs_gap": gap}
        if gap > SELFCHECK_TOL:
            raise RuntimeError(f"self check {side}: NLI pixel fill differs from Step 5/7 by {gap:.3g}")
    return out


def score_fills(clearance: DeltaLockClearance, *, models: Sequence, rankings: Mapping[str, Sequence],
                pairs: Sequence[ImagePair], units: Sequence[str], fills: Sequence[str], ks: Sequence[int],
                sigma: float, tie_seed: int, noise_seed: int, dataset_mean: np.ndarray, batch: int,
                out_dir: Path, reference_shards) -> int:
    """Experiment A. One parquet per (model, unit, ranking) under out_dir; finished files are skipped.

    `reference_shards(model_id, ranking)` returns the Step 5 counterfactual and Step 7 actual-s1 rows for the
    self check, which runs on every pixel-unit file before it is written.
    """
    unknown = sorted(set(fills) - set(FILLS))
    if unknown:
        raise ValueError(f"unknown fills {unknown}")
    clearance.recheck()
    labels = {unit: [unit_labels(unit, p.shortcut) for p in pairs] for unit in units}
    done = 0
    for model in models:
        for unit in units:
            for maps in rankings[model.id]:
                path = Path(out_dir) / "fills" / model.id / f"{unit}-{maps.name}.parquet"
                if path.exists():
                    continue
                df = score_cell(clearance, model=model, pairs=pairs, attr=maps.maps, labels=labels[unit],
                                ranking=maps.name, unit=unit, fills=fills, ks=ks, sigma=sigma, tie_seed=tie_seed,
                                noise_seed=noise_seed, dataset_mean=dataset_mean, batch=batch)
                check = None
                if unit == "pixel" and NLI in fills:
                    check = selfcheck_against_step7(df, *reference_shards(model.id, maps.name))
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                df.to_parquet(tmp, index=False)
                os.replace(tmp, path)
                if check is not None:
                    path.with_suffix(".selfcheck.json").write_text(json.dumps(check, indent=2))
                print(f"fills {model.id} {unit} {maps.name}: {len(df)} rows"
                      + (f", self check {check}" if check else ""), flush=True)
                done += 1
    return done


# ---------------------------------------------------------------- experiment B: ROAR

ROAR_FILLS = ("dataset_mean", "nli", "nli_cf")


def _roar_block(shared: tuple, task: tuple[int, int]) -> np.ndarray:
    filler, clean, shortcut, maps, ids, k, fill, sigma, dataset_mean, tie_seed, noise_seed, split_code = shared
    start, stop = task
    out = np.empty_like(shortcut[start:stop])
    c = clean.shape[1]
    for j in range(start, stop):
        region = unit_region(maps[j], k, None, tie_seed, int(ids[j]))
        idx = region.idx
        rng = np.random.default_rng(np.random.SeedSequence([noise_seed, split_code, int(ids[j]), k]))
        noise = rng.standard_normal((c, len(idx)))
        kw = {"noise": noise, "sigma": sigma, "dataset_mean": dataset_mean}
        if fill == "nli_cf":
            out[j - start] = compose(shortcut[j], idx, fill_values(clean[j], idx, NLI, **kw))
        elif fill in ("nli", "dataset_mean"):
            out[j - start] = filler.fill_array(shortcut[j], idx, fill, **kw)
        else:
            raise ValueError(f"unknown ROAR fill '{fill}'; choose from {ROAR_FILLS}")
    return out


def roar_images(clearance: DeltaLockClearance, *, clean: np.ndarray, shortcut: np.ndarray, maps: np.ndarray,
                ids: np.ndarray, k: int, fill: str, sigma: float, dataset_mean: np.ndarray, tie_seed: int,
                noise_seed: int, split_code: int, workers: int | None = None) -> np.ndarray:
    """Every image of a split with its top-k% pixels (by `maps`) erased and filled. float64 (N,C,H,W)."""
    filler = ActualFiller(clearance)
    workers = parallel.cpu_count() if workers is None else workers
    shared = (filler, clean, shortcut, maps, ids, k, fill, sigma, np.asarray(dataset_mean, np.float64), tie_seed,
              noise_seed, split_code)
    with closing(parallel.ordered_map(_roar_block, shared, parallel.blocks(len(clean), workers), workers=workers)) as it, _shown():
        return np.concatenate(list(it))


def roar_scores(predict, images: np.ndarray, labels: np.ndarray, target: int, batch: int) -> dict[str, Any]:
    probs = []
    for i in range(0, len(images), batch):
        probs.append(np.asarray(predict(images[i:i + batch].astype(np.float32)), dtype=np.float64))
    p = np.concatenate(probs)
    pred = p.argmax(1)
    cat = labels == target
    return {
        "accuracy": float((pred == labels).mean()),
        "target_accuracy": float((pred[cat] == target).mean()),
        "target_p_mean": float(p[cat, target].mean()),
        "per_class_accuracy": [float((pred[labels == c] == c).mean()) for c in range(p.shape[1])],
        "n": len(labels),
        "n_target": int(cat.sum()),
    }


def roar_train(clearance: DeltaLockClearance, *, job, cfg, train: Mapping[str, np.ndarray],
               test: Mapping[str, np.ndarray], k: int, fill: str, sigma: float, dataset_mean: np.ndarray,
               tie_seed: int, noise_seed: int, target: int, checkpoint_dir: Path, log_dir: Path, device,
               train_fn, predictor_fn) -> dict[str, Any]:
    """Build the erased train and test splits, retrain from scratch, score the test split."""
    common = {"k": k, "fill": fill, "sigma": sigma, "dataset_mean": dataset_mean, "tie_seed": tie_seed,
              "noise_seed": noise_seed}
    x_train = roar_images(clearance, clean=train["clean"], shortcut=train["shortcut"], maps=train["maps"],
                          ids=train["ids"], split_code=0, **common)
    sha = train_fn(job, cfg, x_train, train["labels"], checkpoint_dir, device, log_dir=log_dir)
    del x_train
    x_test = roar_images(clearance, clean=test["clean"], shortcut=test["shortcut"], maps=test["maps"],
                         ids=test["ids"], split_code=1, **common)
    from roadleak.training import trained_weights

    blob = trained_weights(job, cfg, checkpoint_dir)
    scores = roar_scores(predictor_fn(blob, cfg, device), x_test, test["labels"], target, cfg.batch_size)
    return {"weights_sha256": sha, "erased_per_image": erased_count(k, train["maps"].shape[1]), **scores}
