"""Supplementary paired checker/CAM report from committed, locked Step 7 scores.

Use repeated --run LABEL REGISTRATION_REPO ARTIFACT_DIR; the registered run name
is ARTIFACT_DIR's final directory component (the directory must be out/RUN).
common_window_response is actual minus counterfactual P(correct class), averaged
over every frozen summary k and measurement seed. It is not the exposure-
conditioned Step 8 response, and this report does not change the Step 8 verdict.
R is the registered aggregate restored_share point from prediction.json; it is
not a model-free geometric ranking, and no R confidence interval is inferred.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from roadleak import paths, stats
from roadleak.data import TEST_ID
from roadleak.provenance.gitio import show
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.collect import actual_labels
from roadleak.steps.step5_predict import reversed_pairs
from roadleak.steps.step6_run import registered_run
from roadleak.types import sha_bytes

CF = "counterfactual"
B1 = ("grad_cam", "guided_grad_cam", "block_random", "random")
CONTRASTS = {
    "coarse_minus_fine": dict(zip(B1, (0.5, -0.5, 0.5, -0.5), strict=True)),
    "learned_minus_random": dict(zip(B1, (0.5, 0.5, -0.5, -0.5), strict=True)),
    "interaction": dict(zip(B1, (1.0, -1.0, -1.0, 1.0), strict=True)),
}
NOTES = [
    "Supplementary analysis; Step 8 verdict and exposure-conditioned response are unchanged.",
    "common_window_response averages actual minus counterfactual P(correct class) over the same frozen summary k and seeds for every ranking.",
    "ROADcf and ROADact average correct, not P(correct class); lower ROAD scores indicate greater fidelity.",
    "R is the registered aggregate restored_share point, not a model-free geometric ranking; no R CI is available.",
    "B1 contrasts describe this method family; guided Grad-CAM does not exactly preserve Grad-CAM erased pixels, so these are not pure causal effects of granularity or learning.",
    "All intervals are 95% percentile crossed model/image-pair bootstrap intervals, with the registered draw count and seed; contrasts share draws within each run.",
    "GC-IG reversal judgment is descriptive and unadjusted for multiple comparisons; uncertain CF order receives no reversal judgment.",
    "Prediction errors, rank agreement and probability reversals use the frozen relation and its thresholds without refitting; calibration GC/IG baselines are not independent new validation.",
]


def committed(run, directory, relative, *, ref="HEAD"):
    raw = (directory / relative).read_bytes()
    if raw != show(run.repo, ref, run.rel(relative)):
        raise ValueError(f"{run.name}: {relative} differs from committed {ref}")
    return json.loads(raw)


def validate_manifest(directory, kind, manifest):
    base = directory / "scores" / kind
    have = {p.relative_to(base).as_posix(): sha_bytes(p.read_bytes())
            for p in base.rglob("*.parquet")}
    want = manifest["shards"]
    if have != want or not want:
        missing = sorted(set(want) - set(have))
        extra = sorted(set(have) - set(want))
        changed = sorted(key for key in set(have) & set(want) if have[key] != want[key])
        raise ValueError(f"{kind} manifest mismatch: missing={missing[:3]}, extra={extra[:3]}, changed={changed[:3]}")


def validate_grid(frame, *, models, photos, rankings, ks, seeds, actual):
    columns = ["model_id", "pair_id", "ranking", "k", "noise_seed", "imputation"]
    axes = [models, photos, rankings, ks, seeds, (CF, actual)]
    if any(not len(axis) or len(axis) != len(set(axis)) for axis in axes) or actual == CF:
        raise ValueError("empty or duplicated expected grid axis")
    expected = pd.MultiIndex.from_product(axes, names=columns)
    observed = pd.MultiIndex.from_frame(frame[columns])
    if (not observed.is_unique or len(observed) != len(expected)
            or len(expected.difference(observed)) or len(observed.difference(expected))):
        raise ValueError("score grid has missing, duplicate, or unexpected cells")
    if (not frame.p_correct.between(0, 1).fillna(False).all()
            or not frame.correct.isin([False, True]).all()
            or not frame.model_role.eq("main").all()):
        raise ValueError("invalid probability, correctness, or model role")


def _measure(values, n_boot, seed):
    draws = stats.bootstrap(values.to_numpy(dtype=float), n_boot=n_boot, seed=seed,
                            clusters=values.index.get_level_values("model_id").to_numpy(),
                            pair_ids=values.index.get_level_values("pair_id").to_numpy())
    lo, hi = stats.interval(draws, 0.05)
    return {"estimate": float(values.mean()), "ci95_low": lo, "ci95_high": hi}


def summarize_scores(frame, *, models, photos, rankings, ks, seeds, actual, n_boot, seed):
    """Validate the full paired product before averaging k/noise or contrasting methods."""
    validate_grid(frame, models=models, photos=photos, rankings=rankings, ks=ks,
                  seeds=seeds, actual=actual)
    means = frame.groupby(["model_id", "pair_id", "ranking", "imputation"], sort=True)[
        ["p_correct", "correct"]].mean().unstack(["ranking", "imputation"])
    response, road = {}, {}
    metrics = []
    for ranking in sorted(rankings):
        p_cf = means["p_correct", ranking, CF]
        p_act = means["p_correct", ranking, actual]
        response[ranking] = p_act - p_cf
        road[ranking] = {label: means["correct", ranking, label] for label in (CF, actual)}
        values = {"CF_prob": p_cf, "actual_prob": p_act,
                  "common_window_response": response[ranking],
                  "ROADcf": road[ranking][CF], "ROADact": road[ranking][actual]}
        metrics.append({"ranking": ranking,
                        **{key: _measure(value, n_boot, seed) for key, value in values.items()}})
    contrasts = []
    if set(B1).issubset(rankings):
        for name, weights in CONTRASTS.items():
            paired = sum(response[method] * weight for method, weight in weights.items())
            contrasts.append({"contrast": name, "metric": "common_window_response",
                              **_measure(paired, n_boot, seed)})
    order = {"status": "not applicable: GC and IG are not both registered"}
    gc_name = next((name for name in ("grad_cam", "grad_cam_layer3", "grad_cam_layer2", "grad_cam_multilayer")
                    if name in rankings), None)
    if gc_name is not None and "integrated_gradients" in rankings:
        gc, ig = road[gc_name], road["integrated_gradients"]
        before, after = gc[CF] - ig[CF], gc[actual] - ig[actual]
        baseline = _measure(before, n_boot, seed)
        actual_diff = _measure(after, n_boot, seed)
        sign = 1 if baseline["ci95_low"] > 0 else -1 if baseline["ci95_high"] < 0 else None
        margin = _measure(after * sign, n_boot, seed) if sign is not None else None
        judgment = "no reversal judgment: CF uncertain"
        if margin is not None:
            judgment = ("reversal" if margin["ci95_high"] < 0 else
                        "order preserved" if margin["ci95_low"] > 0 else "actual order uncertain")
        order = {"status": "computed", "difference": f"{gc_name} minus integrated_gradients",
                 "baseline_cf": baseline, "actual_difference": actual_diff,
                 "baseline_cf_sign": sign, "margin": margin, "judgment": judgment}
    paired_means = []
    for (model, photo), values in means.iterrows():
        for ranking in sorted(rankings):
            p_cf = float(values["p_correct", ranking, CF])
            p_act = float(values["p_correct", ranking, actual])
            paired_means.append({"model_id": str(model), "pair_id": int(photo), "ranking": ranking,
                                 "CF_prob": p_cf, "actual_prob": p_act,
                                 "common_window_response": p_act - p_cf,
                                 "ROADcf": float(values["correct", ranking, CF]),
                                 "ROADact": float(values["correct", ranking, actual])})
    return {"metrics": metrics, "contrasts": contrasts, "order": order, "paired_means": paired_means}


def load_scores(run, directory, locked, clearance, v1, rankings, actual, manifests, photos):
    """Read every main-model measurement shard only after a fresh lock recheck."""
    summary = tuple(locked.summary_range_ks)
    ks, seeds = tuple(v1["ks"]), tuple(v1["noise_seeds_measure"])
    if set(seeds) != {2, 3} or len(seeds) != 2:
        raise ValueError("report requires registered measurement noise seeds 2 and 3")
    if not summary or len(summary) != len(set(summary)) or not set(summary).issubset(ks):
        raise ValueError("invalid frozen summary range")
    models = [model for model in locked.gate_passed_models if model.role == "main"]
    if len(models) < 2:
        raise ValueError("crossed bootstrap requires at least two gate-passed main models")
    clearance.recheck()
    frames, pair_hash = [], None
    for model in models:
        diagnostic = committed(run, directory, f"maps/{model.id}.json", ref=clearance.lock_commit)
        diagnostic_hashes = diagnostic["inputs"]["map_sha256"]
        with np.load(directory / "maps" / f"{model.id}.npz", allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].item())
        inputs = meta["inputs"]
        if (inputs["model_id"] != model.id or inputs["checkpoint_sha256"] != model.checkpoint_sha256
                or len(inputs["photo_ids"]) != len(photos) or set(inputs["photo_ids"]) != set(photos)
                or not set(rankings).issubset(diagnostic_hashes)
                or any(meta["sha256"].get(name) != value for name, value in diagnostic_hashes.items())):
            raise ValueError(f"{model.id}: map metadata differs from locked diagnostics or all test image pairs")
        if pair_hash is None:
            pair_hash = inputs["image_pairs_sha256"]
        if inputs["image_pairs_sha256"] != pair_hash:
            raise ValueError(f"{model.id}: different image pair inputs")
        for ranking in rankings:
            for noise in seeds:
                for kind, label in ((CF, CF), ("actual", actual)):
                    relative = paths.shard(kind, model.id, noise, ranking, label)
                    key = relative.split(f"{kind}/", 1)[1]
                    path = directory / relative
                    if sha_bytes(path.read_bytes()) != manifests[kind]["shards"][key]:
                        raise ValueError(f"{relative}: current shard hash differs from committed manifest")
                    parquet = pq.ParquetFile(path)
                    saved = json.loads(parquet.metadata.metadata[b"inputs"])
                    model_key = {"id": model.id, "role": model.role,
                                 "checkpoint_sha256": model.checkpoint_sha256}
                    if (saved["model"] != model_key or saved["noise_seed"] != noise
                            or saved["image_pairs_sha256"] != pair_hash
                            or saved["ranking"]["name"] != ranking
                            or saved["ranking"]["maps_sha256"] != meta["sha256"][ranking]
                            or saved["spec"] != diagnostic["inputs"]["spec"]):
                        raise ValueError(f"{relative}: shard input provenance differs")
                    if kind == "actual" and (saved["imputation"]["label"] != label
                                             or saved["imputation"]["lock_commit"] != clearance.lock_commit):
                        raise ValueError(f"{relative}: wrong actual condition or delta-lock")
                    rows = parquet.read(columns=sorted(stats.SCORE_COLUMNS)).to_pandas()
                    index = pd.MultiIndex.from_frame(rows[["k", "pair_id"]])
                    expected = pd.MultiIndex.from_product([ks, photos], names=["k", "pair_id"])
                    tags = {"model_id": model.id, "model_role": "main", "ranking": ranking,
                            "noise_seed": noise, "imputation": label}
                    if (not index.is_unique or len(index) != len(expected) or len(expected.difference(index))
                            or any(not rows[column].eq(value).fillna(False).all() for column, value in tags.items())
                            or not rows.p_correct.between(0, 1).fillna(False).all()
                            or not rows.correct.isin([False, True]).all()):
                        raise ValueError(f"{relative}: invalid or incomplete full registered row grid")
                    frames.append(rows.loc[rows.k.isin(summary)])
    return pd.concat(frames, ignore_index=True), [model.id for model in models]


def compare_predictions(metrics, prediction):
    """Compare frozen forecasts with observed probabilities, without refitting the relation."""
    observed = {row["ranking"]: row for row in metrics}
    names = sorted(prediction["methods"])
    rows, undefined = [], []
    before, after, predicted = {}, {}, {}
    for name in names:
        frozen = prediction["methods"][name]
        cf = observed[name]["CF_prob"]["estimate"]
        act = observed[name]["actual_prob"]["estimate"]
        if not np.isclose(cf, frozen["p_counterfactual"], rtol=0, atol=1e-12):
            raise ValueError(f"{name}: observed CF mean differs from the registered forecast inputs")
        room = 1 - cf
        ratio = (act - cf) / room if room > 0 else None
        error = abs(ratio - frozen["response_over_room"]) if ratio is not None else None
        if ratio is None:
            undefined.append(name)
        before[name], after[name], predicted[name] = cf, act, frozen["p_actual"]
        rows.append({"ranking": name, "predicted_p_actual": frozen["p_actual"], "observed_p_actual": act,
                     "predicted_response_over_room": frozen["response_over_room"],
                     "observed_response_over_room": ratio, "absolute_ratio_error": error})
    mean_error = None if undefined else float(np.mean([row["absolute_ratio_error"] for row in rows]))
    predicted_ranks = pd.Series(predicted).rank()
    actual_ranks = pd.Series(after).rank()
    predicted_centered = predicted_ranks - (len(names) + 1) / 2
    actual_centered = actual_ranks - (len(names) + 1) / 2
    norm_product = predicted_centered.dot(predicted_centered) * actual_centered.dot(actual_centered)
    correlation = float(predicted_centered.dot(actual_centered) / np.sqrt(norm_product)) if norm_product > 0 else None
    actual_reversed = reversed_pairs(before, after)
    relation = prediction["relation"]
    checks = {"magnitude": mean_error is not None and mean_error <= relation["max_mean_error"],
              "order": correlation is not None and correlation >= relation["min_spearman"],
              "reversals": sorted(prediction["predicted_reversed_pairs"]) == actual_reversed}
    return {"scope": "descriptive checks of the frozen relation; Step 9 and its verdict are unchanged",
            "mean_absolute_ratio_error": mean_error, "spearman": correlation,
            "undefined_room_methods": undefined, "actual_reversed_pairs": actual_reversed,
            "predicted_reversed_pairs": prediction["predicted_reversed_pairs"],
            "thresholds": relation, "checks": checks, "all_thresholds_met": all(checks.values()), "methods": rows}


def analyze(label, repo, directory):
    directory = directory.resolve()
    if directory.parent.name != "out":
        raise ValueError("ARTIFACT_DIR must end in out/RUN; its final component is the registered run name")
    run = registered_run(repo, directory.name)
    clearance = verify_delta_lock(run, require_push=True)
    locked = DeltaLockValues(clearance)
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    rankings = tuple(v1["methods"])
    # CIFAR split IDs are assigned by data.Split, including all target-class test images.
    photos = sorted(pid for pid in run.dataset_manifest().entries if pid >= TEST_ID)
    if not photos:
        raise ValueError("registered dataset manifest has no test image pairs")
    manifests = {}
    for kind, relative in ((CF, paths.COUNTERFACTUAL_MANIFEST), ("actual", paths.ACTUAL_MANIFEST)):
        clearance.recheck()
        manifests[kind] = committed(run, directory, relative)
        if json.loads(run.read(relative)) != manifests[kind]:
            raise ValueError(f"{relative}: registration and artifact manifests differ")
        validate_manifest(directory, kind, manifests[kind])
    actual = actual_labels(run).by_scale[1.0]
    scores, models = load_scores(run, directory, locked, clearance, v1, rankings, actual, manifests, photos)
    n_boot, seed = int(locked["bootstrap_draws"]), int(locked["bootstrap_seed"])
    result = summarize_scores(scores, models=models, photos=photos, rankings=rankings,
                              ks=locked.summary_range_ks, seeds=(2, 3), actual=actual,
                              n_boot=n_boot, seed=seed)
    prediction = committed(run, directory, "predictions/prediction.json", ref=clearance.lock_commit)
    expected_r = set(rankings) - {"random"}
    if (prediction["run"] != run.name or set(prediction["models"]) != set(models)
            or len(prediction["models"]) != len(models) or prediction["photos"] != len(photos)
            or prediction["summary_range_ks"] != list(locked.summary_range_ks)
            or prediction["noise_seeds"] != list(v1["noise_seeds_measure"])
            or set(prediction["methods"]) != expected_r):
        raise ValueError("registered R prediction has different model, image-pair, method, or summary axes")
    for row in result["metrics"]:
        method = prediction["methods"].get(row["ranking"])
        row["R"] = float(method["restored_share"]) if method is not None else None
        row["R_status"] = "registered aggregate point; no CI" if method is not None else "not registered for random ranking"
        if row["R"] is not None and not np.isfinite(row["R"]):
            raise ValueError("registered R is not finite")
    result["prediction_comparison"] = compare_predictions(result["metrics"], prediction)
    return dict(label=label, run=run.name, registration_repo=str(run.repo), artifact_dir=str(directory),
                lock_commit=clearance.lock_commit, summary_range_ks=list(locked.summary_range_ks),
                models=models, n_image_pairs=len(photos), noise_seeds=[2, 3], actual_label=actual,
                bootstrap={"draws": n_boot, "seed": seed}, **result)


def _csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(results, output):
    output.mkdir(parents=True, exist_ok=True)
    payload = {"analysis": "supplementary checker/CAM", "notes": NOTES, "runs": results}
    (output / "report.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    metrics, contrasts, orders, forecasts = [], [], [], []
    paired_means = []
    for result in results:
        forecasts.extend(dict(run=result["label"], **row) for row in result["prediction_comparison"]["methods"])
        paired_means.extend(dict(run=result["label"], **row) for row in result["paired_means"])
        for row in result["metrics"]:
            for metric in ("CF_prob", "actual_prob", "common_window_response", "ROADcf", "ROADact"):
                metrics.append(dict(run=result["label"], ranking=row["ranking"], metric=metric,
                                    **row[metric], R=row["R"], R_status=row["R_status"]))
        contrasts.extend(dict(run=result["label"], **row) for row in result["contrasts"])
        order = result["order"]
        if order["status"] == "computed":
            orders.append({"run": result["label"], "baseline_cf_sign": order["baseline_cf_sign"],
                           "cf_difference": order["baseline_cf"]["estimate"],
                           "cf_ci95_low": order["baseline_cf"]["ci95_low"],
                           "cf_ci95_high": order["baseline_cf"]["ci95_high"],
                           "actual_difference": order["actual_difference"]["estimate"],
                           "margin": order["margin"]["estimate"] if order["margin"] else None,
                           "margin_ci95_low": order["margin"]["ci95_low"] if order["margin"] else None,
                           "margin_ci95_high": order["margin"]["ci95_high"] if order["margin"] else None,
                           "judgment": order["judgment"]})
    _csv(output / "metrics.csv", metrics)
    _csv(output / "contrasts.csv", contrasts)
    _csv(output / "predictions.csv", forecasts)
    _csv(output / "order.csv", orders)
    _csv(output / "paired-means.csv", paired_means)
    plot_report(results, output)


def _errorbar(ax, x, y, interval, *, horizontal=False, fmt="o", color="tab:blue", capsize=3, markersize=5):
    low, high = interval["ci95_low"], interval["ci95_high"]
    if horizontal:
        ax.hlines(x, low, high, color=color)
        ax.plot([low, high], [x, x], "|", color=color, markersize=capsize * 2)
        ax.plot(y, x, fmt, color=color, markersize=markersize)
    else:
        ax.vlines(x, low, high, color=color)
        ax.plot([x, x], [low, high], "_", color=color, markersize=capsize * 2)
        ax.plot(x, y, fmt, color=color, markersize=markersize)


def plot_report(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
             "pdf.fonttype": 42, "savefig.dpi": 300}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(13, max(5, len(results) * 0.75 + 2)), layout="constrained")
        scatter, order_ax = axes
        count, missing = 0, []
        colors = plt.get_cmap("tab10")
        for i, result in enumerate(results):
            for row in result["metrics"]:
                if row["R"] is None:
                    missing.append(f"{result['label']}/{row['ranking']}")
                    continue
                response = row["common_window_response"]
                _errorbar(scatter, row["R"], response["estimate"], response,
                          fmt="o", color=colors(i % 10), capsize=3, markersize=5)
                scatter.annotate(f"{result['label']}/{row['ranking']}",
                                 (row["R"], response["estimate"]), xytext=(5, 6),
                                 textcoords="offset points", fontsize=8)
                count += 1
        scatter.axhline(0, color="0.6", linewidth=0.7)
        scatter.set(xlabel="Registered restored share R (point only)",
                    ylabel="common_window_response (95% CI)", title="Paired common frozen-window response")
        if not count:
            scatter.text(0.5, 0.5, "No registered R points", transform=scatter.transAxes, ha="center")
        if missing:
            scatter.text(0, -0.2, "R not registered: " + ", ".join(missing),
                         transform=scatter.transAxes, fontsize=7, wrap=True)
        labels = []
        for i, result in enumerate(results):
            order = result["order"]
            labels.append(result["label"])
            if order["status"] != "computed":
                order_ax.text(0, i, "GC/IG not both registered", va="center", fontsize=8)
            elif order["margin"] is None:
                order_ax.text(0, i, "CF uncertain: no reversal judgment", va="center", fontsize=8)
            else:
                margin = order["margin"]
                _errorbar(order_ax, i, margin["estimate"], margin, horizontal=True,
                          fmt="o", color=colors(i % 10), capsize=3)
                labels[-1] += f" (CF sign {order['baseline_cf_sign']:+d})"
        order_ax.axvline(0, color="0.6", linewidth=0.7)
        order_ax.set(yticks=range(len(results)), yticklabels=labels,
                     xlabel="GC–IG ROAD order margin (95% CI)", title="Negative margin indicates reversed method order")
        order_ax.invert_yaxis()
        fig.suptitle("Checker / CAM supplementary report", fontsize=14)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"joint-report.{suffix}", bbox_inches="tight")
        plt.close(fig)
        contrast_rows = [(result["label"], row) for result in results for row in result["contrasts"]]
        if contrast_rows:
            fig, ax = plt.subplots(figsize=(9, max(4, len(contrast_rows) * 0.45)), layout="constrained")
            for i, (_label, row) in enumerate(contrast_rows):
                _errorbar(ax, i, row["estimate"], row, horizontal=True, fmt="o", capsize=3, color="tab:blue")
            ax.set(yticks=range(len(contrast_rows)),
                   yticklabels=[f"{label}: {row['contrast']}" for label, row in contrast_rows],
                   xlabel="Paired common_window_response contrast (95% CI)",
                   title="CAM-family descriptive contrasts; not pure causal effects")
            ax.axvline(0, color="0.6", linewidth=0.7)
            ax.invert_yaxis()
            for suffix in ("png", "pdf"):
                fig.savefig(output / f"cam-contrasts.{suffix}", bbox_inches="tight")
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, nargs=3,
                        metavar=("LABEL", "REPO", "ARTIFACT_DIR"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if len({item[0] for item in args.run}) != len(args.run):
        parser.error("run labels must be unique")
    output = args.output.resolve()
    inputs = [(label, Path(repo), Path(directory)) for label, repo, directory in args.run]
    if any(output == directory.resolve() or directory.resolve() in output.parents
           or output == repo.resolve() / "out" or repo.resolve() / "out" in output.parents
           for _, repo, directory in inputs):
        parser.error("output must be outside registered and artifact out directories")
    try:
        results = [analyze(*item) for item in inputs]
        write_report(results, output)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Report stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
