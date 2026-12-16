#!/usr/bin/env python3
"""Render measured A1/B1 outcomes from stored supplementary reports only.

No scores, analysis, bootstrap, or fit is performed. Each --report takes a
reader-facing label and the path of a report.json containing exactly one run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

matplotlib.use("Agg")


RUN_STYLES = {
    "cc-k2-block": ("#2166ac", "2C", "2-color block"),
    "cc-k9-block": ("#b35806", "9C", "9-color block"),
    "cc-b1-alpha03": ("#237a57", "B1", "Solid CAM baseline"),
}
RANKINGS = {
    "grad_cam": ("GC", "Grad-CAM", "o"),
    "integrated_gradients": ("IG", "Integrated gradients", "s"),
    "guided_backprop": ("GBP", "Guided backprop", "^"),
    "saliency": ("SAL", "Saliency", "v"),
    "guided_grad_cam": ("GGC", "Guided Grad-CAM", "D"),
    "block_random": ("BR", "Block random", "P"),
    "random": ("Random", "Random ranking", "o"),
}
RANK_ORDER = tuple(RANKINGS)
CAPTIONS = [
    "Measured comparisons are not proof of generalization. A1 4-color stopped at pilot design_not_met; no main actual result exists.",
    ("Counterfactual NLI fills erased pixels from the clean image; actual NLI uses the shortcut image. Kept pixels and stored noise are shared. "
     "Response is actual minus counterfactual mean P(correct class)."),
    ("R is the restored share in the original erased shortcut direction, averaged only over partial-erasure, nonzero-signal cases. "
     "Those valid subsets differ by ranking and run; the shared line is a frozen aggregate forecast, not a per-case causal calibration."),
    ("Eta is response divided by room (one minus counterfactual mean P). R and eta are points with no inferred CI. "
     "Frozen eta times matching room gives probability change; multiplying by 100 gives the prediction diamonds in percentage points."),
    ("k is the percentage of image pixels erased from the front of a ranking. Bottom points first average frozen k/noise, then model/image pair. "
     "Windows are common within a run, not across runs."),
    ("Bottom bars are stored 95% crossed model/image-pair bootstrap CIs in percentage points. Every stored interval is drawn; "
     "intervals narrower than a marker may be hidden by it. No refitting or new bootstrap is performed."),
    ("B1 GC/IG are reused calibration references, not independent validation; GGC/BR are new targets. "
     "Configurations vary together and do not isolate pure causal shape or location effects."),
    "GC: Grad-CAM; IG: Integrated Gradients; GBP: Guided Backprop; SAL: Saliency; GGC: Guided Grad-CAM; BR: block random.",
]
FIELDS = [
    "label", "run", "ranking", "role", "R", "observed_response_over_room",
    "predicted_response_over_room", "cf_probability", "predicted_p_actual",
    "actual_response_pp", "actual_ci95_low_pp", "actual_ci95_high_pp",
    "predicted_response_pp",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name}: expected a finite stored number, got {value!r}")
    return float(value)


def role(run_id: str, ranking: str) -> str:
    if ranking == "random":
        return "actual-only control"
    if run_id == "cc-b1-alpha03":
        return "calibration reference (reused)" if ranking in {"grad_cam", "integrated_gradients"} else "new target"
    return "checker transfer target"


def load_reports(specs: list[list[str]]) -> tuple[list[dict], list[dict], dict]:
    runs, rows = [], []
    thresholds = None
    for label, raw_path in specs:
        path = Path(raw_path).resolve()
        document = json.loads(path.read_text(encoding="utf-8"))
        if len(document["runs"]) != 1:
            raise ValueError(f"{path}: expected exactly one run")
        run = document["runs"][0]
        run_id = run["run"]
        if run_id not in RUN_STYLES or any(r["run"] == run_id for r in runs):
            raise ValueError(f"Unexpected or duplicate run: {run_id}")
        comparison = run["prediction_comparison"]
        if thresholds is None:
            thresholds = comparison["thresholds"]
        elif comparison["thresholds"] != thresholds:
            raise ValueError("Frozen coefficients/thresholds differ across input reports")
        predictions = {item["ranking"]: item for item in comparison["methods"]}
        metrics = {item["ranking"]: item for item in run["metrics"]}
        if len(metrics) != len(run["metrics"]) or len(predictions) != len(comparison["methods"]):
            raise ValueError(f"{run_id}: duplicate ranking rows")
        if set(predictions) != set(metrics) - {"random"}:
            raise ValueError(f"{run_id}: prediction/metric rankings do not match")
        for ranking in sorted(metrics, key=RANK_ORDER.index):
            metric = metrics[ranking]
            response = metric["common_window_response"]
            cf = finite(metric["CF_prob"]["estimate"], "CF mean")
            row = dict.fromkeys(FIELDS)
            row.update(label=label, run=run_id, ranking=ranking, role=role(run_id, ranking), cf_probability=cf)
            for source, target in [("estimate", "actual_response_pp"), ("ci95_low", "actual_ci95_low_pp"), ("ci95_high", "actual_ci95_high_pp")]:
                row[target] = 100 * finite(response[source], f"{run_id}/{ranking}/{source}")
            if row["actual_ci95_low_pp"] > row["actual_ci95_high_pp"]:
                raise ValueError(f"{run_id}/{ranking}: inverted stored CI")
            if ranking == "random":
                if metric["R"] is not None:
                    raise ValueError(f"{run_id}: random ranking unexpectedly has R")
            else:
                prediction = predictions[ranking]
                row["R"] = finite(metric["R"], "R")
                for key in ("observed_response_over_room", "predicted_response_over_room", "predicted_p_actual"):
                    row[key] = finite(prediction[key], key)
                row["predicted_response_pp"] = 100 * (row["predicted_p_actual"] - cf)
            rows.append(row)
        runs.append({
            "label": label, "run": run_id, "input": str(path), "input_sha256": sha256(path),
            **{key: run[key] for key in (
                "lock_commit", "registration_repo", "artifact_dir", "summary_range_ks", "models",
                "n_image_pairs", "noise_seeds", "actual_label", "bootstrap",
            )},
        })
    if {run["run"] for run in runs} != set(RUN_STYLES):
        raise ValueError("Supply each of cc-k2-block, cc-k9-block, cc-b1-alpha03 exactly once")
    for key in ("slope", "intercept"):
        finite(thresholds[key], key)
    runs.sort(key=lambda run: tuple(RUN_STYLES).index(run["run"]))
    return runs, rows, thresholds


def annotate_point(axis, row: dict, color: str) -> None:
    run_id, ranking = row["run"], row["ranking"]
    short = RANKINGS[ranking][0]
    point = (row["R"], row["observed_response_over_room"])
    if run_id != "cc-b1-alpha03":
        # Separate label rows keep the clustered checker points readable.
        order = ("grad_cam", "guided_backprop", "saliency", "integrated_gradients")
        label_x = (0.015, 0.145, 0.275, 0.405)[order.index(ranking)]
        label_y = -0.32 if run_id == "cc-k2-block" else -0.44
        axis.annotate(
            f"{RUN_STYLES[run_id][1]} {short}", point, xytext=(label_x, label_y),
            ha="center", va="center", fontsize=9, color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": .7, "alpha": .7},
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    else:
        offsets = {"grad_cam": (18, -13), "integrated_gradients": (18, 10),
                   "guided_grad_cam": (-14, -16), "block_random": (-18, -23)}
        offset = offsets[ranking]
        axis.annotate(
            f"B1 {short}", point, xytext=offset, textcoords="offset points",
            ha="left" if offset[0] > 0 else "right", va="center", fontsize=10, color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": .7},
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )


def render(runs: list[dict], rows: list[dict], thresholds: dict, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#243746", "text.color": "#172a3a",
    })
    figure = plt.figure(figsize=(15, 14.4))
    grid = figure.add_gridspec(2, 3, height_ratios=[1.25, 1], left=.085, right=.975,
                              top=.85, bottom=.34, hspace=.52, wspace=.31)
    top = figure.add_subplot(grid[0, :])
    top.axhline(0, color="#a4afb7", linewidth=.8)
    top.plot([0, 1], [thresholds["intercept"], thresholds["slope"] + thresholds["intercept"]],
             color="#59636c", linestyle="--", linewidth=1.5, zorder=1)
    for row in rows:
        if row["R"] is None:
            continue
        color = RUN_STYLES[row["run"]][0]
        hollow = row["role"] == "calibration reference (reused)"
        top.scatter(row["R"], row["observed_response_over_room"], s=80,
                    marker=RANKINGS[row["ranking"]][2], facecolors="white" if hollow else color,
                    edgecolors=color, linewidths=1.7, zorder=4)
        annotate_point(top, row, color)
    top.set(xlim=(-.035, 1.03), ylim=(-.51, 1.13), xlabel="Registered restored share R (point; dimensionless)",
            ylabel="Observed response over room\n(eta; point; dimensionless)")
    top.set_title("A  |  Registered R versus measured response over room", loc="left", fontsize=12, pad=10)
    top.grid(axis="y", alpha=.15)
    top.text(.99, .035, f"Frozen line: slope {thresholds['slope']:g}, intercept {thresholds['intercept']:g}; no refit",
             transform=top.transAxes, ha="right", fontsize=9)

    limits = [0.0]
    for row in rows:
        limits.extend([row["actual_ci95_low_pp"], row["actual_ci95_high_pp"], row["actual_response_pp"]])
        if row["predicted_response_pp"] is not None:
            limits.append(row["predicted_response_pp"])
    span = max(limits) - min(limits)
    x_limits = (min(limits) - .08 * span, max(limits) + .08 * span)
    for index, run in enumerate(runs):
        axis = figure.add_subplot(grid[1, index])
        color = RUN_STYLES[run["run"]][0]
        selected = [row for row in rows if row["run"] == run["run"]]
        for y, row in enumerate(selected):
            # Draw stored endpoints directly: percentile intervals need not enclose the point.
            axis.hlines(y - .07, row["actual_ci95_low_pp"], row["actual_ci95_high_pp"], color=color, lw=2)
            axis.vlines([row["actual_ci95_low_pp"], row["actual_ci95_high_pp"]], y - .12, y - .02, color=color, lw=1)
            axis.scatter(row["actual_response_pp"], y - .07, color=color, s=35, zorder=3)
            if row["predicted_response_pp"] is not None:
                axis.scatter(row["predicted_response_pp"], y + .11, marker="d", s=40,
                             facecolors="white", edgecolors="#3d454c", linewidths=1.3, zorder=3)
        axis.axvline(0, color="#a4afb7", linewidth=.8)
        axis.set_yticks(range(len(selected)), [RANKINGS[row["ranking"]][0] for row in selected])
        axis.set(xlim=x_limits, ylim=(len(selected) - .45, -.55), xlabel="Response (percentage points)")
        ks = run["summary_range_ks"]
        axis.set_title(f"{'BCD'[index]}  |  {run['label']}\n{len(run['models'])} models; k {min(ks)}–{max(ks)}% ({len(ks)} values)",
                       loc="left", fontsize=11, pad=12)
        axis.grid(axis="x", alpha=.17)
    figure.suptitle("Measured outcomes versus frozen predictions", x=.085, y=.972,
                   ha="left", fontsize=22, weight="bold")
    figure.text(.085, .934, "A1 checker transfer and B1 CAM configurations · stored supplementary estimates", fontsize=12)
    family_handles = [Line2D([], [], marker="o", linestyle="none", color=style[0], label=style[2])
                      for style in RUN_STYLES.values()]
    family_handles.extend([
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=RUN_STYLES["cc-b1-alpha03"][0], label="B1 GC/IG: reused references"),
        Line2D([], [], linestyle="--", color="#59636c", label="Frozen relation"),
    ])
    figure.legend(handles=family_handles, loc="upper left", bbox_to_anchor=(.08, .911),
                  ncol=5, frameon=False, fontsize=9, columnspacing=1.8)
    response_handles = [
        Line2D([], [], marker="o", color="#59636c", label="Measured response + stored 95% CI"),
        Line2D([], [], marker="d", linestyle="none", markerfacecolor="white", markeredgecolor="#3d454c", label="Frozen predicted response (point)"),
    ]
    figure.legend(handles=response_handles, loc="upper center", bbox_to_anchor=(.53, .303),
                  ncol=2, frameon=False, fontsize=10)
    import textwrap
    caption_y = .265
    for caption in CAPTIONS:
        wrapped = textwrap.fill(caption, width=178)
        figure.text(.085, caption_y, wrapped, fontsize=8.5, va="top", linespacing=1.4)
        caption_y -= .012 * (wrapped.count("\n") + 1) + .004
    figure.savefig(output / "joint_a1_b1.png", dpi=220, facecolor="white", metadata={"Software": "joint_a1_b1.py"})
    figure.savefig(output / "joint_a1_b1.pdf", facecolor="white", metadata={
        "Title": "Measured outcomes versus frozen predictions", "Author": "",
        "Creator": "joint_a1_b1.py", "Producer": "Matplotlib", "CreationDate": None, "ModDate": None,
    })
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", nargs=2, required=True, metavar=("LABEL", "PATH"))
    parser.add_argument("--output", type=Path, required=True, metavar="DIR")
    args = parser.parse_args()
    runs, rows, thresholds = load_reports(args.report)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "joint_a1_b1.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    render(runs, rows, thresholds, args.output)
    generator = Path(__file__).resolve()
    manifest = {
        "title": "Measured outcomes versus frozen predictions", "status": "stored measured outcomes",
        "generator": {"path": str(generator), "sha256": sha256(generator)},
        "inputs": runs, "frozen_thresholds": thresholds,
        "units": {"R": "dimensionless point", "response_over_room": "dimensionless point (eta)",
                  "response": "percentage points", "probability": "0–1"},
        "derivation": "predicted_response_pp = 100 * (stored predicted_p_actual - matching CF_prob.estimate)",
        "captions": CAPTIONS, "plotted_values": rows,
        "outputs": {name: sha256(args.output / name) for name in (
            "joint_a1_b1.png", "joint_a1_b1.pdf", "joint_a1_b1.csv",
        )},
    }
    (args.output / "joint_a1_b1.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
