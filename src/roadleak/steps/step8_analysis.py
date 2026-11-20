"""Step 8 analysis of the saved ROAD scores under the registered settings."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from roadleak import parallel, paths, stats
from roadleak.imputation import leaked_part_size
from roadleak.provenance.gitio import git_ok, path_hash, show
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.collect import actual_labels, verify_manifest
from roadleak.steps import step4_models
from roadleak.steps.step5_run import (
    RANDOM,
    control_rankings,
    load_rankings,
    scored_with_selection_seed,
)
from roadleak.steps.step9_verdict import Interval
from roadleak.types import (
    ModelRole,
    RoadSpec,
    erased_region,
    image_pairs_sha256,
    load_image_pairs,
    sha_bytes,
    shortcut_slices,
)

SUMMARY = "analysis/summary.json"
FIGURE = "analysis/leaked-part-scales.png"
# The code behind different parts of the analysis; their HEAD blob ids let a reviewer rebuild the numbers.
SOURCE_PATHS = ("src/roadleak/steps/step8_analysis.py", "src/roadleak/stats.py", "src/roadleak/steps/step9_verdict.py")
COUNTERFACTUAL = "counterfactual"
MAIN = "main"
NEGATIVE = "negative_control"
MAIN_CONTROLS = control_rankings(ModelRole.MAIN)
NEGATIVE_RANKINGS = control_rankings(ModelRole.NEGATIVE_CONTROL)


class AnalysisError(RuntimeError):
    pass


def _read_scores(run, models, methods, conditions, seeds, ks, spec, pairs, lock_commit, selection_seed):
    """Validate registered cells and load just their measurement rows for `ks`.

    `ks` is the summary range plus the auxiliary paper grid (`auxiliary_order_ks`); every reader below filters to the
    k it needs, so the extra rows never enter the summary-range numbers.
    """
    known = {}
    for kind, rel in ((COUNTERFACTUAL, paths.COUNTERFACTUAL_MANIFEST), ("actual", paths.ACTUAL_MANIFEST)):
        verify_manifest(run, kind)
        known[kind] = {Path(name).as_posix() for name in json.loads(run.read(rel))["shards"]}

    columns = sorted(stats.SCORE_COLUMNS)
    pair_hash = image_pairs_sha256(pairs)
    scales = dict(conditions)
    labels = list(scales)
    expected_index = pd.MultiIndex.from_product([ks, [pair.id for pair in pairs]])
    categories = {
        "model_id": pd.CategoricalDtype([model.id for model in models]),
        "model_role": pd.CategoricalDtype([MAIN, NEGATIVE]),
        "ranking": pd.CategoricalDtype([*methods, *MAIN_CONTROLS]),
        "imputation": pd.CategoricalDtype(labels),
    }
    expected = {kind: set() for kind in known}
    map_hashes, frames = {}, []
    for model in models:
        model_key = {"id": model.id, "role": model.role, "checkpoint_sha256": model.checkpoint_sha256}
        rankings = (*methods, *MAIN_CONTROLS) if model.role == MAIN else NEGATIVE_RANKINGS
        for ranking in rankings:
            for seed in seeds:
                for label in labels:
                    kind = COUNTERFACTUAL if label == COUNTERFACTUAL else "actual"
                    rel = paths.shard(kind, model.id, seed, ranking, label)
                    expected[kind].add(rel.split(f"{kind}/", 1)[1])
                    path = run.dir / rel
                    metadata = pq.read_metadata(path)
                    inputs = json.loads(metadata.metadata[b"inputs"])
                    imputation = inputs["imputation"]
                    if (metadata.num_rows != len(spec.ks) * len(pairs) or inputs["spec"] != spec.as_json()
                            or inputs["image_pairs_sha256"] != pair_hash or inputs["noise_seed"] != seed
                            or inputs["model"] != model_key or inputs["ranking"]["name"] != ranking):
                        raise AnalysisError(f"Unexpected inputs or total row count in {rel}.")
                    if (kind == "actual" and
                            (imputation["label"] != label or imputation["lock_commit"] != lock_commit)):
                        raise AnalysisError(f"Actual scores in {rel} belong to a different condition or lock.")
                    digest = inputs["ranking"]["maps_sha256"]
                    if digest != map_hashes.setdefault((model.id, ranking), digest):
                        raise AnalysisError(f"Ranking hash differs between score cells for {model.id}/{ranking}.")
                    frame = pd.read_parquet(path, columns=columns, filters=[("k", "in", list(ks))])
                    index = pd.MultiIndex.from_frame(frame[["k", "pair_id"]])
                    tags = {"model_id": model.id, "model_role": model.role, "ranking": ranking,
                            "imputation": label, "noise_seed": seed}
                    if (not index.is_unique or len(index) != len(expected_index)
                            or len(index.difference(expected_index))
                            or any(not frame[col].eq(value).fillna(False).all() for col, value in tags.items())
                            or not frame["p_correct"].between(0, 1).fillna(False).all()
                            or not frame["correct"].isin([True, False]).all()):
                        raise AnalysisError(f"Wrong, missing, or duplicate measurement rows in {rel}.")
                    frames.append(frame.astype(categories))
        if model.role == MAIN:
            for ranking in (name for name in (*methods, *MAIN_CONTROLS) if scored_with_selection_seed(name)):
                rel = paths.shard(COUNTERFACTUAL, model.id, selection_seed, ranking, COUNTERFACTUAL)
                expected[COUNTERFACTUAL].add(rel.split(f"{COUNTERFACTUAL}/", 1)[1])
    if known != expected:
        raise AnalysisError("The score manifests do not cover the registered models, rankings, noise seeds and fills.")
    return pd.concat(frames, ignore_index=True), map_hashes


def _block_leak_sizes(shared: tuple, task: tuple[int, int, int]) -> tuple[list[float], list[tuple[int, int]]]:
    """Mean leak size over the summary k for pairs[start:stop] under map set `index`, and the (photo, k) zeroed."""
    pairs, map_sets, summary, tie_seed, sigma, patch, patch_size = shared
    index, start, stop = task
    values, zeroed = [], []
    for pair, attr in zip(pairs[start:stop], map_sets[index][start:stop], strict=True):
        ratios = []
        for k in summary:
            idx = erased_region(attr, k, tie_seed, pair.id).idx
            if patch[idx].sum() < patch_size:
                ratios.append(leaked_part_size(pair, idx, sigma))
            else:
                ratios.append(0.0)
                zeroed.append((pair.id, k))
        values.append(float(np.mean(ratios)))
    return values, zeroed


def _leak_sizes(run, models, methods, pairs, summary, descriptor, v1, map_hashes, *, workers=None):
    """Per photo, the leak size averaged over the summary k, for every scored map set.

    Each distinct map set (by sha256) is measured once, by `roadleak.parallel` workers over blocks of photos; the
    values come back in photo order, so they do not depend on the worker count.
    """
    height, width = pairs[0].clean.shape[-2:]
    patch = np.zeros((height, width), dtype=bool)
    patch[shortcut_slices(descriptor, height, width)] = True
    patch = patch.ravel()
    patch_size = int(patch.sum())
    tie_seed, sigma = int(v1["tie_seed"]), float(v1["sigma"])
    frames = {role: {name: [] for name in names}
              for role, names in ((MAIN, methods), (NEGATIVE, NEGATIVE_RANKINGS))}
    placed, distinct, map_sets = [], {}, []  # (role, name, model id, sha256); sha256 -> index into map_sets
    for model in models:
        rankings = {item.name: item for item in load_rankings(run, model.id)}
        for name in frames[model.role]:
            item = rankings[name]
            if item.sha256 != map_hashes[model.id, name] or len(item.maps) != len(pairs):
                raise AnalysisError(f"{model.id}/{name}: saved maps differ from the scored masks.")
            if item.sha256 not in distinct:
                distinct[item.sha256] = len(map_sets)
                map_sets.append(item.maps)
            placed.append((model.role, name, model.id, item.sha256))
    print(f"measuring leak sizes on {len(map_sets)} saved map sets", flush=True)
    workers = parallel.cpu_count() if workers is None else workers
    tasks = [(index, start, stop) for index in range(len(map_sets))
             for start, stop in parallel.blocks(len(pairs), workers)]
    values = [[] for _ in map_sets]
    # (map sha256, photo, k) whose leak size is 0 because the erased region covers the whole watermark patch.
    zeroed = set()
    hashes = list(distinct)
    shared = (pairs, map_sets, summary, tie_seed, sigma, patch, patch_size)
    with closing(parallel.ordered_map(_block_leak_sizes, shared, tasks, workers=workers)) as results:
        for (index, _, _), (block_values, block_zeroed) in zip(tasks, results, strict=True):
            values[index].extend(block_values)
            zeroed.update((hashes[index], photo, k) for photo, k in block_zeroed)
    for role, name, model_id, sha256 in placed:
        frames[role][name].append(pd.DataFrame({
            "model_id": model_id, "pair_id": [pair.id for pair in pairs], "ratio": values[distinct[sha256]],
        }))
    sizes = {role: {name: pd.concat(parts, ignore_index=True) for name, parts in by_name.items()}
             for role, by_name in frames.items()}
    erased = {
        "cells": len(zeroed), "k": sorted({k for _, _, k in zeroed}),
        "photos": len({photo for _, photo, _ in zeroed}),
        "definition": "Leak size replaced by 0 for a photo and k whose erased region covers the whole watermark "
                      "patch, so no leaked part is left. Counted once per distinct attribution map set.",
    }
    return sizes, erased


def _measure(frame, column, levels):
    values, models, pairs = stats.per_photo(frame, column)
    draws = stats.bootstrap(values, n_boot=levels.n_boot, seed=levels.seed, clusters=models, pair_ids=pairs)
    return _interval(float(values.mean()), draws, levels), draws


def _interval(estimate, draws, levels):
    return Interval(estimate, stats.interval(draws, levels.alpha_equivalence),
                    stats.interval(draws, levels.alpha_difference), stats.sign_p_value(draws))


def _paired_difference(left, right, column, keys=stats.KEY_COLUMNS):
    paired = left.merge(right, on=keys, suffixes=("_left", "_right"), validate="one_to_one")
    paired[column] = paired[f"{column}_left"] - paired[f"{column}_right"]
    return paired[[*keys, column]]


def _scaled_leak_sizes(sizes, scale, levels):
    out = {}
    for name, (iv, draws) in sizes.items():
        out[name] = asdict(_interval(scale * iv.estimate, scale * draws, levels))
    return out


def _role_analysis(scores, role, names, conditions, exposure, summary, leak_sizes, levels):
    relevant = scores.loc[(scores["model_role"] == role) & scores["ranking"].isin(names)]
    responses, out = {}, {}
    exposed = tuple(name for name in names if set(summary).intersection(exposure[name]))
    sizes = {name: _measure(frame, "ratio", levels) for name, frame in leak_sizes.items()}
    for label, scale in conditions:
        rows = relevant.loc[relevant["imputation"] == label]
        accuracy = stats.road_score_by_photo(rows, summary_ks=summary, model_role=role, imputation=label)
        scores_by_method = {name: asdict(_measure(frame, "score", levels)[0])
                            for name, frame in accuracy.groupby("ranking", observed=True)}
        order = sorted(names, key=lambda name: (scores_by_method[name]["estimate"], name))
        response_frames = stats.response_by_method(
            relevant.loc[relevant["imputation"].isin([COUNTERFACTUAL, label])], methods=exposed,
            summary_ks=summary, exposure=exposure, actual_label=label, model_role=role,
        ) if exposed and label != COUNTERFACTUAL else {}
        responses[label] = response_frames
        response_measures = {name: _measure(frame, "response", levels) for name, frame in response_frames.items()}
        if label == COUNTERFACTUAL:
            zero = _interval(0.0, np.zeros(levels.n_boot), levels)
            response_measures = {name: (zero, np.zeros(levels.n_boot)) for name in exposed}
        mean_response = None
        if len(response_measures) == len(names):
            average = _interval(float(np.mean([iv.estimate for iv, _ in response_measures.values()])),
                                np.mean([draws for _, draws in response_measures.values()], axis=0), levels)
            mean_response = asdict(average)
        out[label] = {
            "scale": scale, "leak_to_noise": _scaled_leak_sizes(sizes, scale, levels),
            "response": {name: asdict(response_measures[name][0]) if name in response_measures else None
                         for name in names},
            "mean_response": mean_response, "road_accuracy": scores_by_method, "order": order,
        }
    return out, responses


def _condition_checks(main, controls, low, high, control_label, names, levels):
    def contrast(left, right, name):
        if name not in main[left] or name not in main[right]:
            return None
        diff = _paired_difference(main[left][name], main[right][name], "response")
        return _measure(diff, "response", levels)[0]

    def complete(a, b, required):
        return set(a) == set(b) == set(required)

    # Missing exposure leaves a condition unproven. The locked functions receive the full method set.
    low_main, high_main, control_main = main[low], main[high], main[control_label]
    low_negative, high_negative = controls[low], controls[high]
    checks = {
        "monotone": complete(low_main, high_main, names)
        and stats.is_monotone(low_main, high_main, levels, methods=names),
        "placebo_flat": complete(high_main, control_main, names)
        and stats.is_placebo_flat(high_main, control_main, levels, methods=names),
        "negative_control_flat": complete(low_negative, high_negative, NEGATIVE_RANKINGS)
        and stats.is_negative_control_flat(low_negative, high_negative, levels, methods=NEGATIVE_RANKINGS),
    }
    monotone_delta = {name: contrast(high, low, name) for name in names}
    control_delta = {name: contrast(high, control_label, name) for name in names}
    contrasts = {
        "scale_one_minus_half": {name: asdict(iv) if iv else None for name, iv in monotone_delta.items()},
        "scale_one_minus_placebo": {name: asdict(iv) if iv else None for name, iv in control_delta.items()},
    }
    return checks, contrasts


def _certain_pairs(pairs):
    """The order-certain pairs and their locked counterfactual direction, +1 when a scores higher than b."""
    certain = [(row["a"], row["b"]) for row in pairs.pairs if row["certain"]]
    locked = {f"{row['a']}|{row['b']}": 1 if row["counterfactual_diff_ci95"][0] > 0 else -1
              for row in pairs.pairs if row["certain"]}
    return certain, locked


def _order_analysis(scores, methods, pairs, summary, conditions, seeds, levels):
    certain, locked = _certain_pairs(pairs)
    main = scores.loc[(scores["model_role"] == MAIN) & scores["ranking"].isin(methods)]
    signs = stats.counterfactual_direction(main, pairs=certain, summary_ks=summary, locked=locked)
    margins, noise_floor, reverse = {}, {}, {}
    n_tests = len(pairs.pairs)
    for label, _ in conditions:
        by_pair = stats.order_margin_by_pair(main.loc[main["imputation"] == label], pairs=certain,
                                             summary_ks=summary, signs=signs, actual_label=label)
        measured = {name: _measure(frame, "margin", levels) for name, frame in by_pair.items()}
        margins[label] = {name: asdict(iv) for name, (iv, _) in measured.items()}
        reverse[label] = stats.reversed_pairs({name: draws for name, (_, draws) in measured.items()},
                                              n_tests=n_tests, alpha=levels.alpha_difference)
        noise_floor[label] = {}
        for name, frame in by_pair.items():
            iv, _ = _measure(_paired_difference(frame.loc[frame["noise_seed"] == seeds[1]],
                                                frame.loc[frame["noise_seed"] == seeds[0]], "margin",
                                                ["model_id", "pair_id", "k"]), "margin", levels)
            noise_floor[label][name] = asdict(iv)
    return margins, noise_floor, reverse


def _auxiliary_order(scores, methods, pairs, ks, labels, levels):
    """Auxiliary analysis, never read by the verdict table (docs/experiment.md 4절 보조 구간).

    The order margin of every order-certain pair averaged over the paper's k grid (`auxiliary_order_ks`) instead of
    the summary range, with the locked direction, for each condition in `labels`.
    """
    certain, locked = _certain_pairs(pairs)
    main = scores.loc[(scores["model_role"] == MAIN) & scores["ranking"].isin(methods)]
    margins = {}
    for label in labels:
        by_pair = stats.order_margin_by_pair(main.loc[main["imputation"] == label], pairs=certain, summary_ks=ks,
                                             signs=locked, actual_label=label)
        margins[label] = {name: asdict(_measure(frame, "margin", levels)[0]) for name, frame in by_pair.items()}
    return {"ks": list(ks), "used_in_verdict": False, "order_margins": margins}


def _tied_pairs(pairs, scale_one_margins, bound):
    """Per order-certain pair, whether the existing ROAD fill tied it (docs/experiment.md 4절 동률화).

    Tied: the counterfactual score difference's 95% interval (`pairs.json`) lies wholly outside +-`bound`, and the
    scale-1 order margin's 90% interval lies inside it. Each pair keeps the values the decision used.
    """
    out = {}
    for row in pairs.pairs:
        if not row["certain"]:
            continue
        lo, hi = row["counterfactual_diff_ci95"]
        margin_lo, margin_hi = scale_one_margins[f"{row['a']}|{row['b']}"]["ci90"]
        separated = lo > bound or hi < -bound
        inside = margin_lo >= -bound and margin_hi <= bound
        out[f"{row['a']}|{row['b']}"] = {
            "counterfactual_diff_ci95": [lo, hi], "counterfactual_outside_bound": separated,
            "scale_one_margin_ci90": [margin_lo, margin_hi], "scale_one_margin_inside_bound": inside,
            "tied": separated and inside,
        }
    return {"order_tie_bound": bound, "pairs": out}


def _positive_control(scores, summary, labels, rule, levels):
    """The reversal positive control (docs/experiment.md 4절 양성 대조 ranking): can this measurement see a reversal?

    Per condition in `labels` ({"counterfactual": label, "scale_one": label}), the ROAD score of `rule["minuend"]`
    minus that of `rule["subtrahend"]` on the main models. `cf_certain`: the counterfactual difference's 95% interval
    lies on its predicted side of zero. `reversed`: the scale-1 one lies on its predicted, opposite side.
    """
    first, second = rule["minuend"], rule["subtrahend"]
    signs = rule["predicted_sign"]
    rows = scores.loc[(scores["model_role"] == MAIN) & scores["ranking"].isin([first, second])]
    out = {"minuend": first, "subtrahend": second, "predicted_sign": dict(signs)}
    for key, label in labels.items():
        accuracy = stats.road_score_by_photo(rows, summary_ks=summary, model_role=MAIN, imputation=label)
        by_name = {name: frame.drop(columns="ranking") for name, frame in accuracy.groupby("ranking", observed=True)}
        diff = _paired_difference(by_name[first], by_name[second], "score", ["model_id", "pair_id"])
        out[key] = asdict(_measure(diff, "score", levels)[0])

    def on_predicted_side(key):
        lo, hi = out[key]["ci95"]
        return lo > 0 if signs[key] > 0 else hi < 0

    out["cf_certain"] = on_predicted_side("counterfactual")
    out["reversed"] = on_predicted_side("scale_one")
    out["detected"] = out["cf_certain"] and out["reversed"]
    return out


_INTERVAL_KEYS = ("estimate", "ci90", "ci95", "p")


def _is_interval(value):
    return isinstance(value, dict) and set(_INTERVAL_KEYS) <= set(value)


def _interval_cells(report):
    """Every interval-bearing cell of the result tables, keyed by its path inside analysis/summary.json."""
    cells = {}
    for role, table in report["by_role"].items():
        for label, row in table.items():
            for metric in ("leak_to_noise", "response", "road_accuracy"):
                for name, value in row[metric].items():
                    cells[f"by_role/{role}/{label}/{metric}/{name}"] = value
            cells[f"by_role/{role}/{label}/mean_response"] = row["mean_response"]
    for metric in ("order_margins", "noise_floor"):
        for label, row in report[metric].items():
            for name, value in row.items():
                cells[f"{metric}/{label}/{name}"] = value
    for name, value in report["differential_at_scale_one"].items():
        cells[f"differential_at_scale_one/{name}"] = value
    for kind, row in report["condition_intervals"].items():
        for name, value in row.items():
            cells[f"condition_intervals/{kind}/{name}"] = value
    for key in ("counterfactual", "scale_one"):
        cells[f"positive_control/{key}"] = report["positive_control"][key]
    for label, row in report["auxiliary_order"]["order_margins"].items():
        for name, value in row.items():
            cells[f"auxiliary_order/{label}/{name}"] = value
    return cells


def result_cells(report):
    """Step 8's pass condition: every cell of the result tables carries an interval (docs/experiment.md 3.1).

    A cell without one is named rather than counted away; the point is to see which measurement is missing.
    """
    cells = _interval_cells(report)
    missing = [path for path, value in cells.items() if not _is_interval(value)]
    return {"total": len(cells), "with_interval": len(cells) - len(missing), "missing": missing}


def _above_zero(interval):
    return _is_interval(interval) and interval["ci95"][0] > 0


def _inside_bound(interval, bound):
    return _is_interval(interval) and interval["ci90"][0] >= -bound and interval["ci90"][1] <= bound


def condition_failures(report, roles):
    """Which method or negative-control ranking breaks each Step 8 condition, with the interval that breaks it.

    The tests are exactly those of stats.is_monotone, stats.is_placebo_flat and stats.is_negative_control_flat: a
    95% lower end above zero, or a 90% interval inside +-`equivalence_bound`. A missing interval fails the
    condition too, because it cannot show the predicted sign or flatness.
    """
    main, negative = report["by_role"][MAIN], report["by_role"][NEGATIVE]
    bound = report["verdict_input"]["equivalence_bound"]
    half, one, control = roles["half"], roles["one"], roles["control"]

    def response(table, label, name):
        return table.get(label, {}).get("response", {}).get(name)

    def collect(names, parts):
        failures = []
        for name in names:
            checks = {check: {"passed": holds(interval), "interval": interval}
                      for check, (interval, holds) in parts(name).items()}
            broken = [check for check, result in checks.items() if not result["passed"]]
            if broken:
                failures.append({"method": name, "failed": broken, "checks": checks})
        return failures

    def monotone_parts(name):
        return {
            "scale_half_above_zero": (response(main, half, name), _above_zero),
            "growth_above_zero": (report["condition_intervals"]["scale_one_minus_half"].get(name), _above_zero),
        }

    def control_parts(name):
        return {
            "control_inside_bound": (response(main, control, name), lambda iv: _inside_bound(iv, bound)),
            "scale_one_minus_control_above_zero": (
                report["condition_intervals"]["scale_one_minus_placebo"].get(name), _above_zero),
        }

    def negative_parts(name):
        return {
            "scale_half_inside_bound": (response(negative, half, name), lambda iv: _inside_bound(iv, bound)),
            "scale_one_inside_bound": (response(negative, one, name), lambda iv: _inside_bound(iv, bound)),
        }

    checks = report["verdict_input"]
    return {
        "monotone": {"passed": checks["monotone"], "failures": collect(report["methods"], monotone_parts)},
        "placebo_flat": {"passed": checks["placebo_flat"], "failures": collect(report["methods"], control_parts)},
        "negative_control_flat": {"passed": checks["negative_control_flat"],
                                  "failures": collect(NEGATIVE_RANKINGS, negative_parts)},
    }


def mean_response_omitted(report):
    """Why a condition has no mean response: a method without an exposure k is left out, never averaged away.

    The scale-0 reference gets zero intervals for the exposed methods, so its mean is present; a mean disappears
    only when some method has no response interval at all.
    """
    omitted = []
    for role, table in report["by_role"].items():
        names = report["methods"] if role == MAIN else NEGATIVE_RANKINGS
        for label, row in table.items():
            if row["mean_response"] is not None:
                continue
            absent = [name for name in names if row["response"].get(name) is None]
            reason = (f"no exposure k in the locked summary range for {', '.join(absent)}" if absent
                      else "a method has no response interval")
            omitted.append({"role": role, "condition": label, "methods_without_response": absent, "reason": reason})
    return omitted


def source_blobs(repo, paths_=SOURCE_PATHS):
    """The git blob id at HEAD of every file whose behaviour produced the analysis."""
    return {path: path_hash(Path(repo), "HEAD", path) for path in paths_}


def step_facts(report, erased, repo, roles):
    """The Step 8 facts that prove its pass condition and name the code that produced them."""
    return {
        "result_cells": result_cells(report),
        "condition_failures": condition_failures(report, roles),
        "source_blobs_at_head": source_blobs(repo),
        "leak_size_zeroed": erased,
        "mean_response_omitted": mean_response_omitted(report),
    }


def analyze(run, data_dir, facts=None):
    actual_manifest = run.read(paths.ACTUAL_MANIFEST)
    manifest_rel = run.rel(paths.ACTUAL_MANIFEST)
    if not git_ok(run.repo, "cat-file", "-e", f"HEAD:{manifest_rel}") or actual_manifest != show(
            run.repo, "HEAD", manifest_rel):
        raise AnalysisError("Commit the Step 7 manifest before running Step 8.")
    clearance = verify_delta_lock(run, require_push=False)
    locked = DeltaLockValues(clearance)
    v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
    summary = tuple(sorted(locked.summary_range_ks))
    seeds = tuple(v1["noise_seeds_measure"])
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise AnalysisError("The registered noise-floor comparison needs two distinct measurement seeds.")
    methods = tuple(name for name in v1["methods"] if name != RANDOM)
    models = locked.gate_passed_models
    if any(sum(model.role == role for model in models) < 2 for role in (MAIN, NEGATIVE)):
        raise AnalysisError("Step 8 needs at least two locked models per role for the model/photo bootstrap.")
    labels = actual_labels(run)
    scales = sorted(float(scale) for scale in v1["leaked_part_scales"])
    if len(scales) != 2 or set(labels.by_scale) != set(scales) or len(labels.by_scale) != 2:
        raise AnalysisError("The Step 7 manifest must contain the two registered scales.")
    lower, upper = scales
    half, one, control_label = labels.by_scale[lower], labels.by_scale[upper], labels.leak_control
    conditions = ((COUNTERFACTUAL, 0.0), (half, lower), (one, upper), (control_label, upper))
    levels = stats.Levels(int(locked["bootstrap_draws"]), float(locked["interval_alpha_equivalence"]),
                          float(locked["interval_alpha_difference"]), float(locked["equivalence_bound"]),
                          int(locked["bootstrap_seed"]))
    if len(summary) != len(set(summary)) or not set(summary).issubset(v1["ks"]) or not summary:
        raise AnalysisError("The locked summary range is empty, duplicated, or outside the registered k grid.")
    auxiliary_ks = tuple(sorted(int(k) for k in v1["auxiliary_order_ks"]))
    if len(auxiliary_ks) != len(set(auxiliary_ks)) or not set(auxiliary_ks).issubset(v1["ks"]) or not auxiliary_ks:
        raise AnalysisError("auxiliary_order_ks is empty, duplicated, or outside the registered k grid.")
    positive = v1["positive_control_rankings"]
    if (not {positive["minuend"], positive["subtrahend"]} <= set(MAIN_CONTROLS)
            or positive["minuend"] == positive["subtrahend"]
            or dict(positive["predicted_sign"]) not in ({"counterfactual": 1, "scale_one": -1},
                                                        {"counterfactual": -1, "scale_one": 1})):
        raise AnalysisError("positive_control_rankings must name two main-model control rankings and predict a "
                            "counterfactual sign that the existing ROAD fill reverses.")
    step5_report = json.loads(show(run.repo, clearance.lock_commit, run.rel("maps/report.json")))
    if sorted(step5_report["summary_range_ks"]) != list(summary):
        raise AnalysisError("The Step 5 diagnostics use a different summary range.")
    exposure = step5_report["exposure_ks"]
    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    args = step4_models.RunArgs(str(run.repo), run.name, "", str(data_dir), "cpu")
    test = step4_models._load_splits(args, run, v1)["test"]
    pairs = load_image_pairs(test.records(), run.dataset_manifest(), descriptor)
    spec = RoadSpec(tuple(v1["ks"]), float(v1["sigma"]), int(v1["tie_seed"]))
    scores, map_hashes = _read_scores(run, models, methods, conditions, seeds, tuple(sorted({*summary, *auxiliary_ks})),
                                     spec, pairs, clearance.lock_commit, v1["noise_seed_selection"])
    leak_sizes, erased = _leak_sizes(run, models, methods, pairs, summary, descriptor, v1, map_hashes)
    main, main_response = _role_analysis(scores, MAIN, methods, conditions, exposure, summary,
                                         leak_sizes[MAIN], levels)
    controls, control_response = _role_analysis(scores, NEGATIVE, NEGATIVE_RANKINGS, conditions, exposure,
                                                summary, leak_sizes[NEGATIVE], levels)
    order_pairs = locked.order_certain_pairs
    margins, floor, reverse = _order_analysis(scores, methods, order_pairs, summary, conditions, seeds, levels)
    differential = {}
    for a, b in combinations(main_response[one], 2):
        diff = _paired_difference(main_response[one][a], main_response[one][b], "response")
        differential[f"{a}|{b}"] = asdict(_measure(diff, "response", levels)[0]) if not diff.empty else None
    checks, contrasts = _condition_checks(main_response, control_response, half, one, control_label, methods, levels)
    point_reversals = sum(iv["estimate"] < 0 for iv in margins[one].values())
    tied = _tied_pairs(order_pairs, margins[one], float(v1["order_tie_bound"]))
    positive_control = _positive_control(scores, summary, {"counterfactual": COUNTERFACTUAL, "scale_one": one},
                                         positive, levels)

    report = {
        "run": run.name, "lock_commit": clearance.lock_commit, "actual_manifest_sha256": sha_bytes(actual_manifest),
        "counterfactual_manifest_sha256": clearance.lock.counterfactual_manifest_sha256,
        "methods": methods, "placebo": control_label, "conditions": dict(conditions), "summary_range_ks": summary,
        "exposure_ks": {name: sorted(set(ks).intersection(summary)) for name, ks in exposure.items()},
        "missing_exposure": [name for name in (*methods, *NEGATIVE_RANKINGS) if not set(exposure[name]).intersection(summary)],
        "auxiliary_summary_range_ks": step5_report["auxiliary_summary_range_ks"],
        "outside_probability_window_fraction": step5_report["outside_probability_window_fraction"],
        "sigma": float(v1["sigma"]), "noise_seeds": seeds, "bootstrap": asdict(levels),
        "models": {role: [model.id for model in models if model.role == role] for role in (MAIN, NEGATIVE)},
        "n_photos": len(pairs), "n_measurement_rows_in_summary_range": int(scores["k"].isin(summary).sum()),
        "bootstrap_unit": {role: "model and photo" for role in (MAIN, NEGATIVE)},
        "by_role": {MAIN: main, NEGATIVE: controls}, "differential_at_scale_one": differential,
        "certain_pairs": tuple(margins[one]), "uncertain_pairs": [row for row in order_pairs.pairs if not row["certain"]],
        "order_margins": margins, "noise_floor": floor, "condition_intervals": contrasts,
        "tied_pairs": tied, "positive_control": positive_control,
        "auxiliary_order": _auxiliary_order(scores, methods, order_pairs, auxiliary_ks, (COUNTERFACTUAL, one), levels),
        "observed_reversal_counts": {"reversed": point_reversals, "certain": order_pairs.n_certain,
                                     "all_designed": len(order_pairs.pairs)},
        "noise_floor_definition": "Paired order-margin difference (second minus first measurement noise seed).",
        "verdict_input": {
            "summary_range_ks": summary, "min_summary_range_ks": int(v1["summary_min_ks"]),
            "gate_ok": locked.gate_meets_minimum(),
            "min_certain_pairs": int(locked["order_certain_min_n"]), "equivalence_bound": levels.bound,
            "interval_alpha": levels.alpha_difference, "methods": methods, "certain_pairs": tuple(margins[one]),
            "responses": main[one]["response"], "order_margins": margins[one], "reversed_pairs": reverse[one],
            "order_tie_bound": tied["order_tie_bound"],
            "tied_pairs": [name for name, row in tied["pairs"].items() if row["tied"]],
            "positive_control_detected": positive_control["detected"],
            **checks,
        },
    }
    if facts is not None:
        facts.update(step_facts(report, erased, run.repo, {"half": half, "one": one, "control": control_label}))
    return report


