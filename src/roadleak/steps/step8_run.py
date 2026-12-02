"""Summarize the locked ROAD scores and draw the Step 8 result figure."""

from __future__ import annotations

import argparse
import io
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
from filelock import FileLock
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from roadleak.provenance.record import recorded
from roadleak.stats import StatsError
from roadleak.steps.step6_run import registered_run
from roadleak.steps.step8_analysis import (
    CONTROL_RANKINGS,
    FIGURE,
    MAIN,
    NEGATIVE,
    SUMMARY,
    AnalysisError,
    analyze,
)
from roadleak.steps.step8_shapes import SUMMARY_KEY as SHAPES_KEY
from roadleak.steps.step8_shapes import ShapeAnalysisError, analyze_shapes
from roadleak.types import sha_bytes


def _figure(report):
    figure = Figure(figsize=(12, 12), layout="constrained")
    FigureCanvasAgg(figure)
    leak, response, accuracy = figure.subplots(3, 1, sharex=True)
    margin = accuracy.twinx()
    selected = report["conditions"]
    auxiliary = list(report.get("auxiliary_controls", ()))
    ordinary = [label for label in selected if label != report["placebo"] and label not in auxiliary]
    control_label = report["placebo"]
    marks = ("+", "^", "v", "*")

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
                for mark, label in zip(marks, auxiliary, strict=False):
                    series(ax, table, metric, [label], name, "_nolegend_", mark, color=color)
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
    extra = "".join(f"; {mark} {label}" for mark, label in zip(marks, auxiliary, strict=False))
    accuracy.set_xlabel(f"Leaked part scale (× marks matched control at scale {selected[control_label]:g}{extra})",
                        labelpad=8)
    accuracy.set_xticks(x)
    for index, label in enumerate(ordinary):
        result = report["by_role"][MAIN][label]
        ranking = result["order"]
        short = {"integrated_gradients": "IG", "guided_backprop": "GBP", "saliency": "Saliency", "grad_cam": "Grad-CAM",
                 "grad_cam_dense": "Grad-CAM 8x8", "occlusion": "Occlusion", "rise": "RISE"}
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


def _save(run, report):
    figure = _figure(report)
    summary = (json.dumps({**report, "figure_sha256": sha_bytes(figure)}, indent=2, allow_nan=False) + "\n").encode()
    _save_outputs(run, {FIGURE: figure, SUMMARY: summary})


def _save_outputs(run, outputs):
    """Write each output once, the last one (the summary JSON) last, so its presence means all are complete."""
    outputs = tuple(outputs.items())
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
    return recorded(args.repo, args.run, "step8", argv, lambda record: _run(args, parser, record))


def _run(args, parser, record):
    try:
        run = registered_run(args.repo, args.run)
        with FileLock(str(run.dir / ".step8.lock"), timeout=0):
            report = analyze(run, args.data_dir, record.facts)
            # Both analyses check the delta-lock on a clean tree, so both run before anything is written. The shape
            # result goes into the main summary, which stays the one tracked file and is written last; a failed shape
            # analysis is recorded there and does not hold back the main result (docs/experiment.md 3.5).
            try:
                shapes = analyze_shapes(run, args.data_dir)
            except (ShapeAnalysisError, StatsError) as exc:
                shapes = None
                report[SHAPES_KEY] = {"error": str(exc)}
                print(f"Step 8 watermark shapes not reported: {exc}", file=sys.stderr)
            if shapes is not None:
                _save_outputs(run, shapes.files)
                report[SHAPES_KEY] = shapes.summary
            _save(run, report)
            if SHAPES_KEY in report:
                shape_result = report[SHAPES_KEY]
                record.facts[SHAPES_KEY] = {"error": shape_result["error"]} if "error" in shape_result else {
                    "interpretation": shape_result["interpretation"], "figure_sha256": shape_result["figure_sha256"]}
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Step 8 stopped: {exc}\n")
    print(f"Step 8 complete: {report['n_photos']} photos, {len(report['summary_range_ks'])} summary k, "
          f"{report['n_measurement_rows_in_summary_range']} measurement rows.")
    print(f"Summary: {run.dir / SUMMARY}\nFigure: {run.dir / FIGURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
