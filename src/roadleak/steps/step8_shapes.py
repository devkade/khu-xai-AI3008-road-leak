"""Step 8 analysis of the watermark shapes (#69, docs/experiment.md 3.5).

Every shape erases inside the watermark only and the same count at each of its k, so the shapes differ only in which
watermark pixels go first. The data is one `Cube` per model role: seed-averaged `p_correct` and `correct` on the axes
(model, shape, k, image pair), one array per fill. Every statistic here is a linear combination of cube cells, so one
crossed bootstrap per fill (`CrossedDraws`) gives the draws of every shape, k, difference and pooled contrast; a
difference of draws is the draws of the difference because all of them share the same resampled models and pairs.
"""

from __future__ import annotations

import io
import json
from contextlib import closing
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from roadleak import parallel, paths, stats
from roadleak.attribution.model_free import shape_method, shortcut_area, shortcut_border
from roadleak.imputation import restored_share
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.collect import actual_labels
from roadleak.steps import step4_models
from roadleak.steps.step5_run import load_rankings, shape_ks_by_ranking
from roadleak.types import (
    erased_count,
    erased_region,
    image_pairs_sha256,
    load_image_pairs,
    sha_bytes,
)

# The shape result is one key of the main `analysis/summary.json`, so Step 8 still writes exactly one tracked file,
# last. Everything under DIR is git-ignored (png, npz, parquet) and kept on cluster storage.
SUMMARY_KEY = "watermark_shapes"
DIR = "analysis/shapes"
FIGURE = f"{DIR}/shapes.png"
ERASE_ORDER = f"{DIR}/erase-order.npz"
CELLS = f"{DIR}/cells.parquet"
COUNTERFACTUAL = "counterfactual"
MAIN, NEGATIVE = "main", "negative_control"
SCATTERED = ("wm_lattice", "wm_interior_first")
CLUMPED = ("wm_rows", "wm_border_first")
BORDER_FIRST, INTERIOR_FIRST = "wm_border_first", "wm_interior_first"


class ShapeAnalysisError(RuntimeError):
    pass


class CrossedDraws:
    """`stats.bootstrap(clusters=models, pair_ids=pairs)` for many matrices at once.

    The random stream is consumed exactly as `stats.bootstrap` does (photos first, then models), and the mean of
    `matrix[np.ix_(m, p)]` equals `wm @ matrix @ wp / (len(m) * len(p))` with `wm`, `wp` the draw counts.
    """

    def __init__(self, n_models: int, n_pairs: int, n_boot: int, seed: int):
        if n_models < 2:
            raise ShapeAnalysisError("a crossed bootstrap needs at least two models")
        rng = np.random.default_rng(seed)
        photos = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
        models = rng.integers(0, n_models, size=(n_boot, n_models))
        self.wp = np.stack([np.bincount(row, minlength=n_pairs) for row in photos]).astype(np.float64)
        self.wm = np.stack([np.bincount(row, minlength=n_models) for row in models]).astype(np.float64)
        self.scale = float(n_models * n_pairs)

    def draws(self, cube: np.ndarray) -> np.ndarray:
        """(models, *cells, pairs) -> (*cells, n_boot): the bootstrap mean of every cell's (model, pair) matrix."""
        m, *cells, n = cube.shape
        by_pair = cube.reshape(-1, n) @ self.wp.T  # (m * cells, B)
        out = np.einsum("bi,icb->cb", self.wm, by_pair.reshape(m, -1, self.wp.shape[0]))
        return out.reshape(*cells, -1) / self.scale


@dataclass(frozen=True)
class Cube:
    """Seed-averaged scores of one model role on (model, shape, k, pair), one array per fill label."""

    models: tuple[str, ...]
    shapes: tuple[str, ...]
    ks: tuple[int, ...]
    pair_ids: np.ndarray
    p: dict[str, np.ndarray]
    correct: dict[str, np.ndarray]


@dataclass(frozen=True)
class Stat:
    estimate: np.ndarray  # cells
    draws: np.ndarray     # (*cells, B)

    def __sub__(self, other: Stat) -> Stat:
        return Stat(self.estimate - other.estimate, self.draws - other.draws)

    def __add__(self, other: Stat) -> Stat:
        return Stat(self.estimate + other.estimate, self.draws + other.draws)

    def scaled(self, factor: float) -> Stat:
        return Stat(self.estimate * factor, self.draws * factor)

    def pooled(self) -> Stat:
        """The mean over the last cell axis (k)."""
        return Stat(self.estimate.mean(axis=-1), self.draws.mean(axis=-2))

    def at(self, *index) -> Stat:
        return Stat(self.estimate[index], self.draws[index])

    def row(self, alpha: float) -> dict[str, float]:
        low, high = stats.interval(self.draws, alpha)
        return {"estimate": float(self.estimate), "low": low, "high": high, "p": stats.sign_p_value(self.draws)}


def _stats(crossed: CrossedDraws, values: dict[str, np.ndarray]) -> dict[str, Stat]:
    return {label: Stat(array.mean(axis=(0, -1)), crossed.draws(array)) for label, array in values.items()}


def _read_cube(run, models, shapes, ks, seeds, labels, pairs, lock_commit, map_hashes) -> tuple[Cube, pd.DataFrame]:
    """Validate and load every shape shard of `models`, then average over the noise seeds."""
    pair_hash = image_pairs_sha256(pairs)
    pair_ids = np.sort(np.array([pair.id for pair in pairs]))  # the column order `stats.bootstrap` pivots to
    expected_index = pd.MultiIndex.from_product([ks, pair_ids], names=["k", "pair_id"])
    frames = []
    for model in models:
        model_key = {"id": model.id, "role": model.role, "checkpoint_sha256": model.checkpoint_sha256}
        for shape in shapes:
            for seed in seeds:
                for label in labels:
                    kind = COUNTERFACTUAL if label == COUNTERFACTUAL else "actual"
                    rel = paths.shard(kind, model.id, seed, shape, label)
                    metadata = pq.read_metadata(run.dir / rel)
                    inputs = json.loads(metadata.metadata[b"inputs"])
                    if (inputs["spec"]["ks"] != list(ks) or inputs["image_pairs_sha256"] != pair_hash
                            or inputs["noise_seed"] != seed or inputs["model"] != model_key
                            or inputs["ranking"] != {"name": shape, "maps_sha256": map_hashes[model.id, shape]}):
                        raise ShapeAnalysisError(f"Unexpected inputs in {rel}.")
                    if kind == "actual" and (inputs["imputation"]["label"] != label
                                             or inputs["imputation"]["lock_commit"] != lock_commit):
                        raise ShapeAnalysisError(f"{rel} belongs to a different fill or lock.")
                    frame = pd.read_parquet(run.dir / rel, columns=["k", "pair_id", "n_erased", "p_correct", "correct"])
                    index = pd.MultiIndex.from_frame(frame[["k", "pair_id"]])
                    if not index.is_unique or not index.sort_values().equals(expected_index.sort_values()):
                        raise ShapeAnalysisError(f"Wrong, missing or duplicate rows in {rel}.")
                    frames.append(frame.assign(model_id=model.id, ranking=shape, imputation=label, noise_seed=seed))
    rows = pd.concat(frames, ignore_index=True)
    rows["correct"] = rows["correct"].astype(np.float64)
    mean = rows.groupby(["imputation", "model_id", "ranking", "k", "pair_id"])[["p_correct", "correct"]].mean()
    ids = tuple(sorted(model.id for model in models))  # the row order `stats.bootstrap` pivots to
    full = pd.MultiIndex.from_product([ids, shapes, ks, pair_ids], names=["model_id", "ranking", "k", "pair_id"])
    shape = (len(ids), len(shapes), len(ks), len(pair_ids))
    p, correct = {}, {}
    for label in labels:
        table = mean.loc[label].reindex(full)
        if table.isna().any().any():
            raise ShapeAnalysisError(f"{label}: a (model, shape, k, pair) cell has no score.")
        p[label] = table["p_correct"].to_numpy().reshape(shape)
        correct[label] = table["correct"].to_numpy().reshape(shape)
    return Cube(ids, tuple(shapes), tuple(ks), pair_ids, p, correct), rows[["model_id", "ranking", "k", "pair_id",
                                                                           "n_erased"]].drop_duplicates()


def _geometry_block(shared, task):
    """Per pair of one map set: the watermark erase order and, per k, the counts and the two mechanism measures."""
    pairs, map_sets, ks, tie_seed, area, border, neighbours = shared
    index, start, stop = task
    n_pix = area.size
    out = []
    for pair, attr in zip(pairs[start:stop], map_sets[index][start:stop], strict=True):
        full = erased_region(attr, 100, tie_seed, pair.id).idx  # every smaller k erases a prefix of this order
        order = full[: int(area.sum())]
        rows, previous = [], 0
        for k in ks:
            n = erased_count(k, n_pix)
            idx = full[:n]
            erased = np.zeros(n_pix, bool)
            erased[idx] = True
            inside = erased & area
            restored = restored_share(pair, idx, np.flatnonzero(area))
            kept = neighbours[inside] & ~erased
            share = float((kept & area).sum() / kept.sum()) if kept.any() else float("nan")
            rows.append((k, len(idx), int(inside.sum()), int((erased & ~area).sum()), int((erased & border).sum()),
                         int(area.sum() - inside.sum()), n - previous, restored, share))
            previous = n
        out.append((order, rows))
    return out


def _geometry(pairs, map_sets, ks, tie_seed, area, border, *, workers=None):
    height, width = pairs[0].clean.shape[-2:]
    neighbours = np.zeros((height * width, height * width), bool)
    for r in range(height):
        for c in range(width):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and 0 <= r + dr < height and 0 <= c + dc < width:
                        neighbours[r * width + c, (r + dr) * width + c + dc] = True
    workers = parallel.cpu_count() if workers is None else workers
    tasks = [(i, start, stop) for i in range(len(map_sets)) for start, stop in parallel.blocks(len(pairs), workers)]
    results = [[] for _ in map_sets]
    shared = (pairs, map_sets, ks, tie_seed, area, border, neighbours)
    with closing(parallel.ordered_map(_geometry_block, shared, tasks, workers=workers)) as blocks:
        for (index, _, _), block in zip(tasks, blocks, strict=True):
            results[index].extend(block)
    return results


GEOMETRY_COLUMNS = ["k", "n_erased_recomputed", "inside", "outside", "border", "remaining", "new", "restored",
                    "wm_neighbour_share"]


def _cells_and_orders(run, models, shapes, ks, pairs, area, border, tie_seed, map_hashes):
    """The per-(model, shape, pair, k) geometry table and the per-photo erase orders, each map set measured once."""
    distinct, map_sets, placed = {}, [], []
    for model in models:
        rankings = {item.name: item for item in load_rankings(run, model.id)}
        for shape in shapes:
            item = rankings[shape]
            if item.sha256 != map_hashes[model.id, shape]:
                raise ShapeAnalysisError(f"{model.id}/{shape}: saved maps differ from the scored ones.")
            if item.sha256 not in distinct:
                distinct[item.sha256] = len(map_sets)
                map_sets.append(item.maps)
            placed.append((model, shape, distinct[item.sha256]))
    print(f"measuring watermark-shape geometry on {len(map_sets)} map sets", flush=True)
    measured = _geometry(pairs, map_sets, ks, tie_seed, area, border)
    tables, orders = [], {}
    pair_ids = [pair.id for pair in pairs]
    for model, shape, index in placed:
        rows = [(*row,) for _, per_pair in measured[index] for row in per_pair]
        table = pd.DataFrame(rows, columns=GEOMETRY_COLUMNS)
        table.insert(0, "pair_id", np.repeat(pair_ids, len(ks)))
        tables.append(table.assign(model_id=model.id, model_role=model.role, ranking=shape))
        orders[f"{model.id}/{shape}"] = np.stack([order for order, _ in measured[index]]).astype(np.int16)
    return pd.concat(tables, ignore_index=True), orders


def _checks(cells, scored, area_size):
    """The three control checks of docs/experiment.md 3.5."""
    by_k = cells.groupby("k")["inside"].unique()
    merged = cells.merge(scored, on=["model_id", "ranking", "k", "pair_id"], how="outer", indicator=True)
    return {
        "outside_erased": int(cells["outside"].sum()),
        "equal_inside_counts": bool(all(len(values) == 1 for values in by_k)),
        "inside_erased_by_k": {str(k): sorted(int(v) for v in values) for k, values in by_k.items()},
        "recomputed_matches_scored": bool((merged["_merge"] == "both").all()
                                          and (merged["n_erased"] == merged["n_erased_recomputed"]).all()),
        "watermark_pixels": int(area_size),
    }


def _ols(frame):
    """Response on restored share and watermark-neighbour share; k enters as fixed effects (within-k demeaning)."""
    frame = frame.dropna(subset=["response", "restored", "wm_neighbour_share"])
    centred = frame[["response", "restored", "wm_neighbour_share"]] - frame.groupby("k")[
        ["response", "restored", "wm_neighbour_share"]].transform("mean")
    x = centred[["restored", "wm_neighbour_share"]].to_numpy()
    y = centred["response"].to_numpy()
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ coef
    total = float((y ** 2).sum())
    return {"restored": float(coef[0]), "wm_neighbour_share": float(coef[1]),
            "r2_within_k": 1 - float((residual ** 2).sum()) / total if total else None, "cells": len(frame)}


def _hypotheses(cube, main, levels, labels):
    """H1, H2, H3, monotonicity and the inside-watermark ROAD scores (main models)."""
    cf, half, one, control = labels
    shapes, ks = cube.shapes, cube.ks
    index = {shape: i for i, shape in enumerate(shapes)}
    p = _stats(main, cube.p)
    acc = _stats(main, cube.correct)
    response = {label: p[label] - p[cf] for label in (half, one, control)}
    a95 = levels.alpha_difference

    # Holm runs on the differences pooled over the shape k. With 36 pairs the first threshold alpha / 36 stays above
    # the smallest bootstrap p-value 1 / (B + 1); with a 36 x k family the first threshold alpha / 504 falls below it,
    # and the step-down would reject nothing. The per-k differences are reported without a test.
    pair_rows, tests = [], {}
    for a, b in combinations(shapes, 2):
        for quantity, stat in (("response", response[one]), (COUNTERFACTUAL, p[cf])):
            diff = stat.at(index[a]) - stat.at(index[b])
            pooled = {"k": "pooled", "a": a, "b": b, "quantity": quantity, **diff.pooled().row(a95)}
            tests.setdefault(quantity, {})[f"{a}|{b}"] = pooled["p"]
            pair_rows.append(pooled)
            pair_rows.extend({"k": k, "a": a, "b": b, "quantity": quantity, **diff.at(j).row(a95)}
                             for j, k in enumerate(ks))
    family = len(list(combinations(shapes, 2)))
    rejected = {q: stats.holm(t, n_tests=family, alpha=a95) for q, t in tests.items()}
    for row in pair_rows:
        row["holm_rejected"] = (f"{row['a']}|{row['b']}" in rejected[row["quantity"]]) if row["k"] == "pooled" else None
    per_k = [row for row in pair_rows if row["quantity"] == "response" and row["k"] != "pooled"]
    h1 = {
        "family_size": family,
        "rejected": len(rejected["response"]),
        "supported": bool(rejected["response"]),
        "all_per_k_intervals_contain_zero": all(row["low"] <= 0 <= row["high"] for row in per_k),
        "counterfactual_rejected": len(rejected[COUNTERFACTUAL]),
    }

    def mean_of(stat, names):
        parts = [stat.at(index[name]) for name in names]
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total.scaled(1 / len(parts))

    def verdict(row):
        return "supported" if row["low"] > 0 else "opposite" if row["high"] < 0 else "not_supported"

    h2 = None
    if set(SCATTERED + CLUMPED) <= set(shapes):
        contrast = {label: mean_of(response[label], SCATTERED) - mean_of(response[label], CLUMPED)
                    for label in (half, one)}
        pooled = contrast[one].pooled().row(a95)
        h2 = {"pooled": pooled, "status": verdict(pooled),
              "by_k": {str(k): contrast[one].at(j).row(a95) for j, k in enumerate(ks)},
              "dose_scale_one_minus_half": (contrast[one] - contrast[half]).pooled().row(a95)}
    h3 = None
    if {BORDER_FIRST, INTERIOR_FIRST} <= set(shapes):
        def border_minus_interior(stat):
            return (stat.at(index[BORDER_FIRST]) - stat.at(index[INTERIOR_FIRST])).pooled().row(a95)

        actual = border_minus_interior(p[one])
        h3 = {"p_scale_one": actual, "supported": actual["high"] < 0,
              "counterfactual": border_minus_interior(p[cf]), "response": border_minus_interior(response[one])}

    monotone = {}
    for shape in shapes:
        low = response[half].at(index[shape]).pooled().row(a95)
        step = (response[one] - response[half]).at(index[shape]).pooled().row(a95)
        monotone[shape] = {"scale_half": low, "one_minus_half": step, "holds": low["low"] > 0 and step["low"] > 0}

    road = {shape: {label: acc[label].at(index[shape]).pooled().row(a95) for label in (cf, half, one)}
            for shape in shapes if shape_method(shape) is not None}
    margins = {}
    for a, b in combinations(road, 2):
        cf_diff = (acc[cf].at(index[a]) - acc[cf].at(index[b])).pooled()
        if float(cf_diff.estimate) == 0:
            margins[f"{a}|{b}"] = {"direction": None}  # a tie has no order to keep or reverse
            continue
        sign = 1.0 if float(cf_diff.estimate) > 0 else -1.0
        margins[f"{a}|{b}"] = {"direction": int(sign), **{
            label: (acc[label].at(index[a]) - acc[label].at(index[b])).pooled().scaled(sign).row(a95)
            for label in (half, one)}}
    orders = {label: sorted(road, key=lambda name, label=label: road[name][label]["estimate"]) for label in (cf, half, one)}

    per_shape = {shape: {"response_half": response[half].at(index[shape]).pooled().row(a95),
                         "response_one": response[one].at(index[shape]).pooled().row(a95),
                         "leak_control_response": response[control].at(index[shape]).pooled().row(a95)}
                 for shape in shapes}
    curves = {label: {shape: [float(v) for v in p[label].estimate[index[shape]]] for shape in shapes}
              for label in labels}
    report = {"H1": h1, "H2": h2, "H3": h3, "monotone": monotone, "per_shape": per_shape,
              "road_inside_watermark": {"scores": road, "order": orders, "order_margins": margins},
              "curves": curves}
    return report, pair_rows


def _negative_control(cube, crossed, levels, labels):
    cf, half, one, control = labels
    p = _stats(crossed, cube.p)
    out = {}
    for i, shape in enumerate(cube.shapes):
        rows = {name: (p[label] - p[cf]).at(i).pooled().row(levels.alpha_equivalence)
                for name, label in (("response_half", half), ("response_one", one), ("leak_control_response", control))}
        flat = all(-levels.bound <= rows[name][side] and rows[name][side] <= levels.bound
                   for name in ("response_half", "response_one") for side in ("low", "high"))
        out[shape] = {**rows, "flat": flat}
    return {"interval_alpha": levels.alpha_equivalence, "equivalence_bound": levels.bound, "by_shape": out,
            "all_flat": all(row["flat"] for row in out.values())}


def interpretation(h1_counterfactual_rejected: int, h1_response_rejected: int, negative_all_flat: bool) -> dict:
    """The reading table of docs/experiment.md 3.5, from Holm-rejected pair differences."""
    cf_differs, response_differs = h1_counterfactual_rejected > 0, h1_response_rejected > 0
    if response_differs and not cf_differs:
        label = "fill_returns_shape_dependent_information"
    elif response_differs:
        label = "remaining_shape_matters"
    elif not cf_differs:
        label = "no_shape_effect"
    else:
        label = "counterfactual_only"
    return {"label": label, "counterfactual_differs": cf_differs, "response_differs": response_differs,
            "negative_control_reacts": not negative_all_flat, "attribution_allowed": negative_all_flat}


def _figure(report, labels):
    cf, _, one, _ = labels
    figure = Figure(figsize=(12, 9), layout="constrained")
    FigureCanvasAgg(figure)
    curves_ax, response_ax = figure.subplots(2, 1)
    ks = report["ks"]
    colours = {shape: f"C{i % 10}" for i, shape in enumerate(report["shapes"])}
    for shape in report["shapes"]:
        curves_ax.plot(ks, report["main"]["curves"][cf][shape], "--", color=colours[shape], alpha=0.7)
        curves_ax.plot(ks, report["main"]["curves"][one][shape], "-", color=colours[shape], label=shape)
    curves_ax.set(xlabel="k (%)", ylabel="mean P(target class)",
                  title="Watermark shapes: counterfactual (dashed) vs actual imputation scale 1 (solid), main models")
    curves_ax.legend(fontsize=8, ncol=3)
    x = np.arange(len(report["shapes"]))
    for offset, (name, marker) in zip((-0.15, 0.15), (("response_half", "o"), ("response_one", "s")), strict=True):
        rows = [report["main"]["per_shape"][shape][name] for shape in report["shapes"]]
        estimate = np.array([row["estimate"] for row in rows])
        error = np.array([[row["estimate"] - row["low"] for row in rows], [row["high"] - row["estimate"] for row in rows]])
        response_ax.errorbar(x + offset, estimate, yerr=error, fmt=marker, capsize=3, label=name)
    response_ax.axhline(0, color="black", linewidth=0.8)
    response_ax.set_xticks(x, report["shapes"], rotation=30, ha="right")
    response_ax.set(ylabel="response (95% interval)", title="Response pooled over the watermark-shape k")
    response_ax.legend()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140)
    return buffer.getvalue()


@dataclass(frozen=True)
class ShapeResult:
    summary: dict          # plain JSON, stored under SUMMARY_KEY of the main summary
    files: dict[str, bytes]  # git-ignored outputs under DIR


def analyze_shapes(run, data_dir) -> ShapeResult | None:
    """The shape analysis, or None when the run registered no shape.

    Raises ShapeAnalysisError when a control check fails or a number cannot be reported; Step 8 then records the
    error in place of the shape result and still writes the main result (docs/experiment.md 3.5).
    """
    clearance = verify_delta_lock(run, require_push=False)
    locked = DeltaLockValues(clearance)
    v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    args = step4_models.RunArgs(str(run.repo), run.name, "", str(data_dir), "cpu")
    pairs = load_image_pairs(step4_models._load_splits(args, run, v1)["test"].records(), run.dataset_manifest(),
                             descriptor)
    height, width = pairs[0].clean.shape[-2:]
    ks_by_shape = shape_ks_by_ranking(v1, descriptor, height * width)
    if not ks_by_shape:
        return None
    shapes = tuple(ks_by_shape)
    ks = ks_by_shape[shapes[0]]
    seeds = tuple(int(seed) for seed in v1["noise_seeds_measure"])
    manifest_labels = actual_labels(run)
    scales = sorted(float(scale) for scale in manifest_labels.by_scale)
    if len(scales) != 2:
        raise ShapeAnalysisError("The shape analysis needs the two registered leaked part scales.")
    labels = (COUNTERFACTUAL, manifest_labels.by_scale[scales[0]], manifest_labels.by_scale[scales[1]],
              manifest_labels.leak_control)
    levels = stats.Levels(int(locked["bootstrap_draws"]), float(locked["interval_alpha_equivalence"]),
                          float(locked["interval_alpha_difference"]), float(locked["equivalence_bound"]),
                          int(locked["bootstrap_seed"]))
    models = locked.gate_passed_models
    by_role = {role: [model for model in models if model.role == role] for role in (MAIN, NEGATIVE)}
    map_hashes = {}
    for model in models:
        for item in load_rankings(run, model.id):
            map_hashes[model.id, item.name] = item.sha256

    cubes, scored = {}, []
    for role, role_models in by_role.items():
        cubes[role], rows = _read_cube(run, role_models, shapes, ks, seeds, labels, pairs, clearance.lock_commit,
                                       map_hashes)
        scored.append(rows)
    area = shortcut_area(descriptor, height, width)
    cells, orders = _cells_and_orders(run, models, shapes, ks, pairs, area, shortcut_border(descriptor, height, width),
                                      int(v1["tie_seed"]), map_hashes)
    checks = _checks(cells, pd.concat(scored, ignore_index=True), area.sum())
    if checks["outside_erased"] or not checks["equal_inside_counts"] or not checks["recomputed_matches_scored"]:
        raise ShapeAnalysisError(f"A watermark-shape control check failed: {checks}")

    crossed = {role: CrossedDraws(len(cube.models), len(cube.pair_ids), levels.n_boot, levels.seed)
               for role, cube in cubes.items()}
    main, pair_rows = _hypotheses(cubes[MAIN], crossed[MAIN], levels, labels)
    negative = _negative_control(cubes[NEGATIVE], crossed[NEGATIVE], levels, labels)

    cube = cubes[MAIN]
    one_response = pd.DataFrame({
        "model_id": np.repeat(cube.models, len(shapes) * len(ks) * len(cube.pair_ids)),
        "ranking": np.tile(np.repeat(shapes, len(ks) * len(cube.pair_ids)), len(cube.models)),
        "k": np.tile(np.repeat(ks, len(cube.pair_ids)), len(cube.models) * len(shapes)),
        "pair_id": np.tile(cube.pair_ids, len(cube.models) * len(shapes) * len(ks)),
        "response": (cube.p[labels[2]] - cube.p[COUNTERFACTUAL]).ravel(),
    })
    cells = cells.merge(one_response, on=["model_id", "ranking", "k", "pair_id"], how="left")
    mechanism_cells = cells.dropna(subset=["response"])
    mechanism = {"pooled": _ols(mechanism_cells),
                 "by_k": {str(k): _ols(frame) for k, frame in mechanism_cells.groupby("k")}}

    report = {
        "run": run.name, "lock_commit": clearance.lock_commit, "shapes": shapes, "ks": ks, "labels": labels,
        "models": {role: [model.id for model in role_models] for role, role_models in by_role.items()},
        "n_photos": len(pairs), "noise_seeds": seeds,
        "bootstrap": {"n_boot": levels.n_boot, "seed": levels.seed, "alpha_difference": levels.alpha_difference,
                      "alpha_equivalence": levels.alpha_equivalence, "bound": levels.bound},
        "checks": checks, "main": main, "negative_control": negative, "mechanism": mechanism,
        "interpretation": interpretation(main["H1"]["counterfactual_rejected"], main["H1"]["rejected"],
                                         negative["all_flat"]),
        "leak_control_note": "The leak control is the green (0,255,0) fill of the main experiment; recorded, not "
                             "judged (docs/experiment.md 3.5, #71).",
    }
    figure = _figure(report, labels)
    report["shape_k"] = [
        {"role": role, "ranking": shape, "k": k,
         **{f"p_{label}": float(cubes[role].p[label][:, i, j].mean()) for label in labels}}
        for role in cubes for i, shape in enumerate(shapes) for j, k in enumerate(ks)]
    report["pair_differences"] = pair_rows
    report["figure_sha256"] = sha_bytes(figure)
    try:
        summary = json.loads(json.dumps(report, allow_nan=False, default=_json))
    except ValueError as exc:
        raise ShapeAnalysisError(f"The shape result holds a number JSON cannot store: {exc}") from exc
    erase_order = io.BytesIO()
    np.savez_compressed(erase_order, **orders)
    cells_body = io.BytesIO()
    cells.to_parquet(cells_body)
    return ShapeResult(summary, {ERASE_ORDER: erase_order.getvalue(), CELLS: cells_body.getvalue(), FIGURE: figure})


def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")
