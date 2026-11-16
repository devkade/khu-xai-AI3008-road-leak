"""Summarize the locked ROAD scores and draw the Step 8 result figure."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import asdict
from itertools import combinations, groupby
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from filelock import FileLock
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from roadleak import paths, stats
from roadleak.imputation import leaked_part_size
from roadleak.provenance.gitio import git_ok, show
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.collect import actual_labels, verify_manifest
from roadleak.steps import step4_models
from roadleak.steps.step5_run import RANDOM, SHORTCUT, load_rankings
from roadleak.steps.step6_run import registered_run
from roadleak.steps.step9_verdict import Interval
from roadleak.types import (
    RoadSpec,
    erased_region,
    image_pairs_sha256,
    load_image_pairs,
    sha_bytes,
    shortcut_slices,
)

SUMMARY = "analysis/summary.json"
FIGURE = "analysis/leaked-part-scales.png"
COUNTERFACTUAL = "counterfactual"
MAIN = "main"
NEGATIVE = "negative_control"
CONTROL_RANKINGS = (SHORTCUT, RANDOM)


class AnalysisError(RuntimeError):
    pass


def _read_scores(run, models, methods, conditions, seeds, summary, spec, pairs, lock_commit, selection_seed):
    """Validate registered cells and load just their measurement rows for the summary k grid."""
    known = {}
    for kind, rel in ((COUNTERFACTUAL, paths.COUNTERFACTUAL_MANIFEST), ("actual", paths.ACTUAL_MANIFEST)):
        verify_manifest(run, kind)
        known[kind] = {Path(name).as_posix() for name in json.loads(run.read(rel))["shards"]}

    columns = sorted(stats.SCORE_COLUMNS)
    pair_hash = image_pairs_sha256(pairs)
    scales = dict(conditions)
    labels = list(scales)
    expected_index = pd.MultiIndex.from_product([summary, [pair.id for pair in pairs]])
    categories = {
        "model_id": pd.CategoricalDtype([model.id for model in models]),
        "model_role": pd.CategoricalDtype([MAIN, NEGATIVE]),
        "ranking": pd.CategoricalDtype([*methods, *CONTROL_RANKINGS]),
        "imputation": pd.CategoricalDtype(labels),
    }
    expected = {kind: set() for kind in known}
    map_hashes, frames = {}, []
    for model in models:
        model_key = {"id": model.id, "role": model.role, "checkpoint_sha256": model.checkpoint_sha256}
        rankings = (*methods, *CONTROL_RANKINGS) if model.role == MAIN else CONTROL_RANKINGS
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
                    frame = pd.read_parquet(path, columns=columns, filters=[("k", "in", list(summary))])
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
            for ranking in (*methods, RANDOM):
                rel = paths.shard(COUNTERFACTUAL, model.id, selection_seed, ranking, COUNTERFACTUAL)
                expected[COUNTERFACTUAL].add(rel.split(f"{COUNTERFACTUAL}/", 1)[1])
    if known != expected:
        raise AnalysisError("The score manifests do not cover the registered models, rankings, noise seeds and fills.")
    return pd.concat(frames, ignore_index=True), map_hashes


def _leak_sizes(run, models, methods, pairs, summary, descriptor, v1, map_hashes):
    height, width = pairs[0].clean.shape[-2:]
    patch = np.zeros((height, width), dtype=bool)
    patch[shortcut_slices(descriptor, height, width)] = True
    patch = patch.ravel()
    patch_size = int(patch.sum())
    tie_seed, sigma = int(v1["tie_seed"]), float(v1["sigma"])
    shared = {}
    frames = {role: {name: [] for name in names}
              for role, names in ((MAIN, methods), (NEGATIVE, CONTROL_RANKINGS))}
    for model in models:
        print(f"{model.id}: measuring leak sizes on the saved masks", flush=True)
        rankings = {item.name: item for item in load_rankings(run, model.id)}
        for name in frames[model.role]:
            item = rankings[name]
            if item.sha256 != map_hashes[model.id, name] or len(item.maps) != len(pairs):
                raise AnalysisError(f"{model.id}/{name}: saved maps differ from the scored masks.")
            if item.sha256 not in shared:
                values = []
                for pair, attr in zip(pairs, item.maps, strict=True):
                    ratios = []
                    for k in summary:
                        idx = erased_region(attr, k, tie_seed, pair.id).idx
                        ratios.append(leaked_part_size(pair, idx, sigma) if patch[idx].sum() < patch_size else 0.0)
                    values.append(float(np.mean(ratios)))
                if name in CONTROL_RANKINGS:
                    shared[item.sha256] = values
            else:
                values = shared[item.sha256]
            frames[model.role][name].append(pd.DataFrame({
                "model_id": model.id, "pair_id": [pair.id for pair in pairs], "ratio": values,
            }))
    return {role: {name: pd.concat(parts, ignore_index=True) for name, parts in by_name.items()}
            for role, by_name in frames.items()}


def _measure(frame, column, levels):
    values, models, pairs = stats.per_photo(frame, column)
    # A one-model smoke run can estimate variation across photos conditional on that model.
    crossed = np.unique(models).size > 1
    draws = stats.bootstrap(values, n_boot=levels.n_boot, seed=levels.seed,
                            clusters=models if crossed else None, pair_ids=pairs if crossed else None)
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


def _condition_checks(frames, main, controls, half, one, control_label, names, levels):
    def contrast(left, right, name):
        if name not in frames[left] or name not in frames[right]:
            return None
        diff = _paired_difference(frames[left][name], frames[right][name], "response")
        return _measure(diff, "response", levels)[0]

    monotone_delta = {name: contrast(one, half, name) for name in names}
    control_delta = {name: contrast(one, control_label, name) for name in names}

    def response(table, label, name):
        row = table[label]["response"][name]
        return Interval(**row) if row is not None else None

    half_main = {name: response(main, half, name) for name in names}
    control_main = {name: response(main, control_label, name) for name in names}
    negative = [response(controls, label, name) for label in (half, one) for name in CONTROL_RANKINGS]
    monotone = all(a is not None and b is not None and a.ci95[0] > 0 and b.ci95[0] > 0
                   for a, b in zip(half_main.values(), monotone_delta.values(), strict=True))
    placebo_flat = all(a is not None and b is not None and a.inside(levels.bound) and b.ci95[0] > 0
                       for a, b in zip(control_main.values(), control_delta.values(), strict=True))
    checks = {
        "monotone": monotone, "placebo_flat": placebo_flat,
        "negative_control_flat": all(iv is not None and iv.inside(levels.bound) for iv in negative),
    }
    contrasts = {
        "scale_one_minus_half": {name: asdict(iv) if iv else None for name, iv in monotone_delta.items()},
        "scale_one_minus_placebo": {name: asdict(iv) if iv else None for name, iv in control_delta.items()},
    }
    return checks, contrasts


def _order_analysis(scores, methods, pairs, summary, conditions, seeds, levels):
    certain = [(row["a"], row["b"]) for row in pairs.pairs if row["certain"]]
    locked = {f"{row['a']}|{row['b']}": 1 if row["counterfactual_diff_ci95"][0] > 0 else -1
              for row in pairs.pairs if row["certain"]}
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


def _figure(report):
    figure = Figure(figsize=(12, 12), layout="constrained")
    FigureCanvasAgg(figure)
    leak, response, accuracy = figure.subplots(3, 1, sharex=True)
    margin = accuracy.twinx()
    selected = report["conditions"]
    ordinary = [label for label in selected if label != report["placebo"]]
    control_label = report["placebo"]

    def series(ax, table, metric, labels, name, text, style, color=None):
        points = [(table[label]["scale"], table[label][metric].get(name)) for label in labels]
        if not any(iv is not None for _, iv in points):
            return
        x = [scale for scale, _ in points]
        y = [iv["estimate"] if iv else np.nan for _, iv in points]
        (line,) = ax.plot(x, y, style, label=text, color=color)
        visible = [(scale, iv["ci95"]) for scale, iv in points if iv is not None]
        ax.vlines([a for a, _ in visible], [b[0] for _, b in visible], [b[1] for _, b in visible],
                  color=line.get_color(), alpha=0.55)
        return line.get_color()

    for role, names in ((MAIN, report["methods"]), (NEGATIVE, CONTROL_RANKINGS)):
        table = report["by_role"][role]
        for name in names:
            text = name if role == MAIN else f"negative control ({name})"
            style = "o-" if role == MAIN else "s--"
            for ax, metric in ((leak, "leak_to_noise"), (response, "response"), (accuracy, "road_accuracy")):
                color = series(ax, table, metric, ordinary, name, text, style)
                series(ax, table, metric, [control_label], name, "_nolegend_", "x", color=color)
    average = {label: {"scale": selected[label], "response": {"mean": row["mean_response"]}}
               for label, row in report["by_role"][MAIN].items()}
    if series(response, average, "response", ordinary, "mean", "Mean across methods", "D-", "black"):
        series(response, average, "response", [control_label], "mean", "_nolegend_", "x", color="black")
        response.legend(loc="best", fontsize=8)
    for name in report["certain_pairs"]:
        x = [selected[label] for label in ordinary]
        values = [report["order_margins"][label][name] for label in ordinary]
        (line,) = margin.plot(x, [iv["estimate"] for iv in values], ".:", alpha=0.58)
        margin.vlines(x, [iv["ci95"][0] for iv in values], [iv["ci95"][1] for iv in values],
                      color=line.get_color(), alpha=0.32)
    floor = [max((max(map(abs, iv["ci95"])) for iv in report["noise_floor"][label].values()), default=0.0)
             for label in ordinary]
    x = [selected[label] for label in ordinary]
    margin.fill_between(x, -np.asarray(floor), floor, color="gray", alpha=0.12)
    margin.axhline(0.0, color="gray", lw=0.7, alpha=0.55)
    leak.axhline(1.0, color="gray", lw=0.8, linestyle=":")
    response.axhline(0.0, color="gray", lw=0.8, linestyle=":")
    leak.set_ylabel("Leak-to-noise ratio")
    response.set_ylabel("Correct-class probability change")
    accuracy.set_ylabel("ROAD accuracy (lower is better)")
    margin.set_ylabel("Order margins (dotted) and noise-seed variation (gray)")
    accuracy.set_xlabel("Leaked part scale (× marks placebo at scale 1)", labelpad=8)
    accuracy.set_xticks(x)
    for index, label in enumerate(ordinary):
        result = report["by_role"][MAIN][label]
        ranking = result["order"]
        short = {"integrated_gradients": "IG", "guided_backprop": "GBP", "saliency": "Saliency", "grad_cam": "Grad-CAM"}
        tied = groupby(ranking, key=lambda name: result["road_accuracy"][name]["estimate"])
        order = " < ".join(" = ".join(short.get(name, name) for name in group) for _, group in tied)
        accuracy.text(x[index], 0.98, order,
                      transform=accuracy.get_xaxis_transform(), ha="left" if index == 0 else
                      "right" if index == len(x) - 1 else "center", va="top", fontsize=8,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    leak.legend(ncols=3, fontsize=8)
    figure.suptitle(f"ROAD imputation leakage · {report['run']}")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140)
    return buffer.getvalue()


def _analyze(run, data_dir):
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
    labels = actual_labels(run)
    if set(labels.by_scale) != set(v1["leaked_part_scales"]) or set(labels.by_scale) != {0.5, 1.0}:
        raise AnalysisError("The Step 7 manifest must contain the registered 0.5 and 1 scales.")
    half, one, control_label = labels.by_scale[0.5], labels.by_scale[1.0], labels.leak_control
    conditions = ((COUNTERFACTUAL, 0.0), (half, 0.5), (one, 1.0), (control_label, 1.0))
    levels = stats.Levels(int(locked["bootstrap_draws"]), float(locked["interval_alpha_equivalence"]),
                          float(locked["interval_alpha_difference"]), float(locked["equivalence_bound"]),
                          int(locked["bootstrap_seed"]))
    if len(summary) != len(set(summary)) or not set(summary).issubset(v1["ks"]) or not summary:
        raise AnalysisError("The locked summary range is empty, duplicated, or outside the registered k grid.")
    step5_report = json.loads(show(run.repo, clearance.lock_commit, run.rel("maps/report.json")))
    if sorted(step5_report["summary_range_ks"]) != list(summary):
        raise AnalysisError("The Step 5 diagnostics use a different summary range.")
    exposure = step5_report["exposure_ks"]
    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    args = step4_models.RunArgs(str(run.repo), run.name, "", str(data_dir), "cpu")
    test = step4_models._load_splits(args, run, v1)["test"]
    pairs = load_image_pairs(test.records(), run.dataset_manifest(), descriptor)
    spec = RoadSpec(tuple(v1["ks"]), float(v1["sigma"]), int(v1["tie_seed"]))
    scores, map_hashes = _read_scores(run, models, methods, conditions, seeds, summary, spec, pairs,
                                     clearance.lock_commit, v1["noise_seed_selection"])
    leak_sizes = _leak_sizes(run, models, methods, pairs, summary, descriptor, v1, map_hashes)
    main, main_response = _role_analysis(scores, MAIN, methods, conditions, exposure, summary,
                                         leak_sizes[MAIN], levels)
    controls, _ = _role_analysis(scores, NEGATIVE, CONTROL_RANKINGS, conditions, exposure,
                                 summary, leak_sizes[NEGATIVE], levels)
    order_pairs = locked.order_certain_pairs
    margins, floor, reverse = _order_analysis(scores, methods, order_pairs, summary, conditions, seeds, levels)
    differential = {}
    for a, b in combinations(main_response[one], 2):
        diff = _paired_difference(main_response[one][a], main_response[one][b], "response")
        differential[f"{a}|{b}"] = asdict(_measure(diff, "response", levels)[0]) if not diff.empty else None
    checks, contrasts = _condition_checks(main_response, main, controls, half, one, control_label, methods, levels)
    point_reversals = sum(iv["estimate"] < 0 for iv in margins[one].values())

    return {
        "run": run.name, "lock_commit": clearance.lock_commit, "actual_manifest_sha256": sha_bytes(actual_manifest),
        "counterfactual_manifest_sha256": clearance.lock.counterfactual_manifest_sha256,
        "methods": methods, "placebo": control_label, "conditions": dict(conditions), "summary_range_ks": summary,
        "exposure_ks": {name: sorted(set(ks).intersection(summary)) for name, ks in exposure.items()},
        "missing_exposure": [name for name in (*methods, *CONTROL_RANKINGS) if not set(exposure[name]).intersection(summary)],
        "auxiliary_summary_range_ks": step5_report["auxiliary_summary_range_ks"],
        "outside_probability_window_fraction": step5_report["outside_probability_window_fraction"],
        "sigma": float(v1["sigma"]), "noise_seeds": seeds, "bootstrap": asdict(levels),
        "models": {role: [model.id for model in models if model.role == role] for role in (MAIN, NEGATIVE)},
        "n_photos": len(pairs), "n_measurement_rows_in_summary_range": len(scores),
        "bootstrap_unit": {role: "model and photo" if sum(model.role == role for model in models) > 1
                           else "photo conditional on one model" for role in (MAIN, NEGATIVE)},
        "by_role": {MAIN: main, NEGATIVE: controls}, "differential_at_scale_one": differential,
        "certain_pairs": tuple(margins[one]), "uncertain_pairs": [row for row in order_pairs.pairs if not row["certain"]],
        "order_margins": margins, "noise_floor": floor, "condition_intervals": contrasts,
        "observed_reversal_counts": {"reversed": point_reversals, "certain": order_pairs.n_certain,
                                     "all_designed": len(order_pairs.pairs)},
        "noise_floor_definition": "Paired order-margin difference (second minus first measurement noise seed).",
        "verdict_input": {
            "summary_range_ks": summary, "min_summary_range_ks": int(v1["summary_min_ks"]), "gate_ok": True,
            "min_certain_pairs": int(locked["order_certain_min_n"]), "equivalence_bound": levels.bound,
            "interval_alpha": levels.alpha_difference, "methods": methods, "certain_pairs": tuple(margins[one]),
            "responses": main[one]["response"], "order_margins": margins[one], "reversed_pairs": reverse[one],
            **checks,
        },
    }


def _save(run, report):
    figure = _figure(report)
    # Save the JSON last so its presence indicates that both artifacts are complete.
    summary = (json.dumps({**report, "figure_sha256": sha_bytes(figure)}, indent=2, allow_nan=False) + "\n").encode()
    outputs = ((FIGURE, figure), (SUMMARY, summary))
    for path, body in outputs:
        if run.exists(path) and run.read(path) != body:
            raise AnalysisError(f"{run.rel(path)} already contains a different result. Use a new run.")
    for path, body in outputs:
        if not run.exists(path):
            run.write_once(path, body)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-dir", "--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        run = registered_run(args.repo, args.run)
        with FileLock(str(run.dir / ".step8.lock"), timeout=0):
            report = _analyze(run, args.data_dir)
            _save(run, report)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Step 8 stopped: {exc}\n")
    print(f"Step 8 complete: {report['n_photos']} photos, {len(report['summary_range_ks'])} summary k, "
          f"{report['n_measurement_rows_in_summary_range']} measurement rows.")
    print(f"Summary: {run.dir / SUMMARY}\nFigure: {run.dir / FIGURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
