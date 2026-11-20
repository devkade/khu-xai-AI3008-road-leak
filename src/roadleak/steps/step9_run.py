"""Apply the team's locked verdict table to a completed Step 8 analysis."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from filelock import FileLock

from roadleak import paths
from roadleak.provenance.gitio import git_ok, show
from roadleak.provenance.lock.read import DeltaLockValues, changed_since_lock
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.provenance.record import recorded
from roadleak.scoring.collect import actual_selfcheck
from roadleak.stats import holm
from roadleak.steps.step6_run import registered_run
from roadleak.steps.step8_analysis import RANDOM, SUMMARY
from roadleak.steps.step9_verdict import Interval, VerdictInput, verdict
from roadleak.types import sha_bytes

VERDICT = "analysis/verdict.json"


class ReportError(RuntimeError):
    pass


def read_interval(row, name):
    estimate, p = float(row["estimate"]), float(row["p"])
    lo90, hi90 = map(float, row["ci90"])
    lo95, hi95 = map(float, row["ci95"])
    if (not all(map(isfinite, (estimate, p, lo90, hi90, lo95, hi95))) or not 0 <= p <= 1
            or not lo95 <= lo90 <= hi90 <= hi95):
        raise ReportError(f"Invalid interval for {name} in the Step 8 summary.")
    return Interval(estimate, (lo90, hi90), (lo95, hi95), p)


def read_verdict_input(summary, registered_fields):
    source = summary["verdict_input"]
    for name, value in registered_fields.items():
        if source[name] != value:
            raise ReportError(f"The Step 8 summary's {name} differs from the registered run.")

    if set(source["responses"]) != set(registered_fields["methods"]):
        raise ReportError("The Step 8 responses do not cover the registered explanation methods.")
    if set(source["order_margins"]) != set(registered_fields["certain_pairs"]):
        raise ReportError("The Step 8 order margins do not cover the locked order-certain pairs.")
    for name in ("monotone", "placebo_flat", "negative_control_flat", "positive_control_detected"):
        if type(source[name]) is not bool:
            raise ReportError(f"The Step 8 check {name} must be true or false.")
    if source["tied_pairs"] != [name for name, row in summary["tied_pairs"]["pairs"].items() if row["tied"]]:
        raise ReportError("The Step 8 tied pairs do not match its per-pair tie table.")
    if source["positive_control_detected"] != summary["positive_control"]["detected"]:
        raise ReportError("The Step 8 positive control flag does not match its positive control table.")

    missing = [m for m in registered_fields["methods"] if source["responses"][m] is None]
    no_exposure = [m for m in registered_fields["methods"] if not summary["exposure_ks"][m]]
    if missing != no_exposure:
        raise ReportError("The missing response intervals do not match the Step 8 exposure records.")
    margins = {name: read_interval(row, name) for name, row in source["order_margins"].items()}
    responses = {name: read_interval(row, name) for name, row in source["responses"].items() if row is not None}
    return VerdictInput(**{**source, "responses": responses, "order_margins": margins}), missing


def evaluate(data, missing):
    if missing:
        return {
            "status": "incomplete",
            "row": None,
            "reason": f"No exposure k in the locked summary range for: {', '.join(missing)}.",
            "missing_response_methods": missing,
        }

    row, reason = verdict(data)
    rejected = holm({name: iv.p for name, iv in data.responses.items()}, n_tests=len(data.methods),
                    alpha=data.interval_alpha)
    return {
        "status": "judged",
        "row": row,
        "reason": reason,
        "responses_outside_equivalence_bound": [name for name, iv in data.responses.items()
                                                if not iv.inside(data.equivalence_bound)],
        "positive_responses_after_holm": [name for name, iv in data.responses.items()
                                          if name in rejected and iv.ci95[0] > 0],
    }


def make_report(run, notes):
    if not run.exists(SUMMARY):
        raise ReportError("The Step 8 summary is missing. Run Step 8 first.")
    body = run.read(SUMMARY)
    summary_path = run.rel(SUMMARY)
    if (not git_ok(run.repo, "cat-file", "-e", f"HEAD:{summary_path}")
            or show(run.repo, "HEAD", summary_path) != body):
        raise ReportError(f"Commit the completed Step 8 summary ({summary_path}) before running Step 9.")

    clearance = verify_delta_lock(run, require_push=False)
    settings = DeltaLockValues(clearance)
    summary = json.loads(body)
    expected_sources = {
        "run": run.name,
        "lock_commit": clearance.lock_commit,
        "counterfactual_manifest_sha256": clearance.lock.counterfactual_manifest_sha256,
        "actual_manifest_sha256": sha_bytes(run.read(paths.ACTUAL_MANIFEST)),
    }
    for name, value in expected_sources.items():
        if summary[name] != value:
            raise ReportError(f"The Step 8 summary's {name} does not match this run's inputs.")

    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    v2 = run.prereg_at(paths.PREREG_V2_TAG)
    pair_rows = settings.order_certain_pairs
    locked_models = settings.gate_passed_models
    enrolled = {role: [m.id for m in locked_models if m.role == role] for role in ("main", "negative_control")}
    if summary["models"] != enrolled:
        raise ReportError("The Step 8 model lists differ from the locked model lists.")
    registered_fields = {
        "summary_range_ks": sorted(settings.summary_range_ks),
        "min_summary_range_ks": int(v1["summary_min_ks"]),
        "gate_ok": settings.gate_meets_minimum(),
        "min_certain_pairs": int(settings["order_certain_min_n"]),
        "equivalence_bound": float(settings["equivalence_bound"]),
        "interval_alpha": float(settings["interval_alpha_difference"]),
        "methods": [name for name in v1["methods"] if name != RANDOM],
        "certain_pairs": [f"{r['a']}|{r['b']}" for r in pair_rows.pairs if r["certain"]],
        "order_tie_bound": float(v1["order_tie_bound"]),
    }
    data, missing = read_verdict_input(summary, registered_fields)
    return {
        **expected_sources,
        **evaluate(data, missing),
        "step8_summary_sha256": sha_bytes(body),
        "step7_selfcheck": dict(actual_selfcheck(run)),
        "locked_rules": {
            "direction_prediction": settings["direction_prediction"],
            "placebo_size_rule": dict(settings["placebo_size_rule"]),
            "order_certain_min_n": int(settings["order_certain_min_n"]),
            "equivalence_bound": float(settings["equivalence_bound"]),
            "order_tie_bound": float(v1["order_tie_bound"]),
            "holm_family_size": len(registered_fields["methods"]),
        },
        "positive_control": summary["positive_control"],
        "tied_pairs": summary["tied_pairs"],
        "verdict_inputs": {
            **asdict(data),
            "responses": {name: asdict(data.responses[name]) if name in data.responses else None
                          for name in data.methods},
        },
        "uncertain_pairs": [f"{r['a']}|{r['b']}" for r in pair_rows.pairs if not r["certain"]],
        "scope": {
            "target_class": v1["target_class"], "watermark_size": v2["watermark_size"],
            "alpha": v2["alpha"], "sigma": v1["sigma"], "n_photos": summary["n_photos"],
        },
        "plan_and_execution": {
            "main": {"planned_models": v2["n_main_models"], "minimum_passing": v2["min_main_pass"],
                     "analyzed_models": enrolled["main"]},
            "negative_control": {"planned_models": v2["n_negative_control_models"],
                                 "minimum_passing": v2["min_negative_control_pass"],
                                 "analyzed_models": enrolled["negative_control"]},
            "files_changed_since_lock": [path for path in changed_since_lock(clearance)
                                         if path != run.rel(VERDICT)],
            "deviation_notes": notes,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", required=True)
    parser.add_argument("--deviation", action="append", default=[], help="Record a deviation from the plan. Repeatable.")
    args = parser.parse_args(argv)
    return recorded(args.repo, args.run, "step9", argv, lambda _record: _run(args, parser))


def _run(args, parser):
    try:
        run = registered_run(args.repo, args.run)
        with FileLock(str(run.dir / ".step9.lock"), timeout=0):
            report = make_report(run, args.deviation)
            body = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
            if run.exists(VERDICT):
                if run.read(VERDICT) != body:
                    raise ReportError(f"{run.rel(VERDICT)} already records a different report.")
            else:
                run.write_once(VERDICT, body)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Step 9 stopped: {exc}\n")
    outcome = f"verdict row {report['row']}" if report["status"] == "judged" else "verdict unavailable"
    print(f"Step 9 complete: {outcome}.\n{report['reason']}\nReport: {run.dir / VERDICT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
