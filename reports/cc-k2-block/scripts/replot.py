"""Replot preserved aggregates; never retrain, rescore, refit, or reselect k."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = Path(__file__).resolve().parents[1]
    repo = report.parents[1]
    run = report.name
    if args.output.resolve().is_relative_to(report):
        parser.error("output must be outside the preserved report")
    args.output.mkdir(parents=True, exist_ok=True)
    tables = report / "tables"
    if run == "cc-k4-block":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        failure = json.loads((repo / "out" / run / "analysis/pilot-failure.json").read_bytes())
        assert failure == json.loads((tables / "pilot-failure.json").read_bytes())
        curves = pd.read_csv(tables / "pilot-counterfactual.csv")
        assert sorted(curves.loc[curves.selected_summary_k, "k"].unique()) == failure["summary_range_ks"]
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for ranking, rows in curves.groupby("ranking"):
            ax.plot(rows.k, rows.p_correct, label=ranking)
        ks = failure["summary_range_ks"]
        ax.axvspan(min(ks) - .5, max(ks) + .5, alpha=.15, color="orange")
        ax.axhline(.1, color="gray", linestyle=":")
        ax.axhline(.9, color="gray", linestyle=":")
        ax.set(xlabel="Erased percentage k", ylabel="Counterfactual correct-class probability",
               title="A1 4-color pilot: gate 1.0; selected 7 < 8 required; stopped at Step 3")
        ax.legend()
        stem = "pilot-counterfactual"
        for suffix in ("png", "pdf"):
            fig.savefig(args.output / f"{stem}.{suffix}")
        plt.close(fig)
    else:
        from checker_cam_report import plot_report
        for copied, original in (("official-summary.json", "summary.json"), ("official-verdict.json", "verdict.json")):
            assert (tables / copied).read_bytes() == (repo / "out" / run / "analysis" / original).read_bytes()
        data = json.loads((tables / "report.json").read_bytes())
        plot_report(data["runs"], args.output)
        if (tables / "a1-summary.json").exists():
            from a1_summary import plot_comparison
            data = json.loads((tables / "a1-summary.json").read_bytes())
            plot_comparison(data["completed"], data["stopped"], args.output)
    print(f"Replotted preserved aggregates for {run}: {args.output}")


if __name__ == "__main__":
    main()
