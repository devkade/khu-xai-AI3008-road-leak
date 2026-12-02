"""Collect the T4 numbers into tables/results.json.

Reads out/t4-sigma01/analysis/{summary,verdict}.json of this run and the committed summary.json of the reference
run ext-alpha03 (branch run/ext-alpha03, path out/ext-alpha03/analysis/summary.json).

    python reports/t4-sigma01/scripts/make_tables.py --ref <ext-alpha03 summary.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
RUN = "t4-sigma01"


def pairs(summary: dict) -> dict:
    margins = summary["order_margins"]
    return {
        name: {
            "counterfactual_diff": margins["counterfactual"][name]["estimate"],
            "counterfactual_ci95": margins["counterfactual"][name]["ci95"],
            "actual_margin": margins["actual-s1"][name]["estimate"],
            "actual_margin_ci95": margins["actual-s1"][name]["ci95"],
        }
        for name in margins["actual-s1"]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    args = parser.parse_args()
    analysis = REPO / "out" / RUN / "analysis"
    summary = json.loads((analysis / "summary.json").read_text(encoding="utf-8"))
    verdict = json.loads((analysis / "verdict.json").read_text(encoding="utf-8"))
    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    inputs = verdict["verdict_inputs"]
    out = {
        "run": RUN, "sigma": summary["sigma"], "summary_range_ks": summary["summary_range_ks"],
        "verdict_row": verdict["row"], "verdict_reason": verdict["reason"],
        "certain_pairs": inputs["certain_pairs"], "uncertain_pairs": summary["uncertain_pairs"],
        "placebo_flat": inputs["placebo_flat"], "negative_control_flat": inputs["negative_control_flat"],
        "placebo_response": {k: {"estimate": x["estimate"], "ci90": x["ci90"]}
                             for k, x in summary["condition_intervals"]["scale_one_minus_placebo"].items()},
        "pairs": pairs(summary),
        "reference_ext_alpha03": {"sigma": ref["sigma"], "summary_range_ks": ref["summary_range_ks"], "pairs": pairs(ref)},
    }
    (HERE / "tables" / "results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
