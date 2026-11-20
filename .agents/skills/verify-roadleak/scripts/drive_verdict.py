"""Drive the statistics and the verdict table: bootstrap, Holm, response, order margin, rows 0-7."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse

from roadleak.stats import (
    bootstrap,
    counterfactual_direction,
    holm,
    interval,
    order_margin_by_pair,
    response_by_method,
    sign_p_value,
)
from roadleak.steps.step9_verdict import Interval, VerdictInput, verdict


def synthetic_scores(deltas, ks=(10, 12), photos=12):
    rows = []
    for method, delta in deltas.items():
        for k in ks:
            for photo in range(photos):
                for imputation, p in (("counterfactual", 0.5), ("actual", 0.5 + delta)):
                    rows.append({"model_id": "m0", "model_role": "main", "noise_seed": 2, "pair_id": photo,
                                 "ranking": method, "k": k, "imputation": imputation, "p_correct": p, "correct": p > 0.5})
    return pd.DataFrame(rows)


def make_interval(draws):
    return Interval(float(np.mean(draws)), interval(draws, 0.10), interval(draws, 0.05), sign_p_value(draws))


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("verdict", out)

    draws = bootstrap(np.array([0.10, 0.11, 0.09, 0.12, 0.08]), n_boot=500, seed=0)
    r.check("the bootstrap is seeded", np.array_equal(draws, bootstrap(np.array([0.10, 0.11, 0.09, 0.12, 0.08]), n_boot=500, seed=0)))
    ci = interval(draws, 0.05)
    r.check("the interval brackets the estimate", ci[0] < float(np.mean(draws)) < ci[1], f"{ci}")

    rejected = holm({"a": 0.001, "b": 0.004, "c": 0.02, "d": 0.3}, n_tests=6, alpha=0.05)
    r.check("Holm stops at the first failure with the designed count", rejected == {"a", "b"}, str(sorted(rejected)))

    scores = synthetic_scores({"a": 0.05, "b": 0.0})
    resp = response_by_method(scores, methods=["a", "b"], summary_ks=[10, 12], exposure={"a": [10, 12], "b": [10, 12]})
    r.check("response is actual minus counterfactual", np.allclose(resp["a"]["response"], 0.05) and np.allclose(resp["b"]["response"], 0.0))

    rows = []
    for photo in range(6):
        for method, cf, actual in (("a", 0.6, 0.5), ("b", 0.4, 0.55)):
            for imputation, p in (("counterfactual", cf), ("actual", actual)):
                rows.append({"model_id": "m0", "model_role": "main", "noise_seed": 2, "pair_id": photo,
                             "ranking": method, "k": 10, "imputation": imputation, "p_correct": p, "correct": p > 0.5})
    frame = pd.DataFrame(rows)
    signs = counterfactual_direction(frame, pairs=[("a", "b")], summary_ks=[10])
    margins = order_margin_by_pair(frame, pairs=[("a", "b")], summary_ks=[10], signs=signs)
    r.check("a reversed pair has a negative order margin", bool((margins["a|b"]["margin"] < 0).all()))

    flat = make_interval(np.zeros(200))
    up = make_interval(np.full(200, 0.05))
    # outside the bound on the low side but with a lower end below zero: not row 3, not row 4
    pivot = Interval(-0.02, (-0.05, 0.01), (-0.05, 0.01), 0.5)
    base = {"summary_range_ks": list(range(10)), "min_summary_range_ks": 8, "gate_ok": True,
                "min_certain_pairs": 2, "equivalence_bound": 0.03, "interval_alpha": 0.05, "methods": ["a"],
                "certain_pairs": ["a|b", "p2", "p3"], "order_margins": {"a|b": Interval(-0.05, (-0.09, -0.01), (-0.09, -0.01), 0.001)}, "reversed_pairs": [],
                "monotone": True, "placebo_flat": True, "negative_control_flat": True,
                "order_tie_bound": 0.03, "tied_pairs": [], "positive_control_detected": True}
    got = {}
    got["0"] = verdict(VerdictInput(**{**base, "responses": {"a": flat}, "gate_ok": False}))[0]
    got["1"] = verdict(VerdictInput(**{**base, "responses": {"a": flat}, "reversed_pairs": ["a|b"]}))[0]
    got["2"] = verdict(VerdictInput(**{**base, "responses": {"a": flat}, "reversed_pairs": ["a|b"], "placebo_flat": False}))[0]
    got["3"] = verdict(VerdictInput(**{**base, "responses": {"a": flat}}))[0]
    got["4"] = verdict(VerdictInput(**{**base, "responses": {"a": up}}))[0]
    got["5"] = verdict(VerdictInput(**{**base, "responses": {"a": pivot}}))[0]
    got["6"] = verdict(VerdictInput(**{**base, "responses": {"a": up}, "tied_pairs": ["a|b"]}))[0]
    got["7"] = verdict(VerdictInput(**{**base, "responses": {"a": up}, "positive_control_detected": False}))[0]
    r.check("rows 0 to 7 are reachable", got == {str(row): row for row in range(8)}, str(got))
    r.check("a reversal comes before a tie, and a tie before no response",
            verdict(VerdictInput(**{**base, "responses": {"a": flat}, "tied_pairs": ["a|b"],
                                    "reversed_pairs": ["a|b"]}))[0] == 1
            and verdict(VerdictInput(**{**base, "responses": {"a": flat}, "tied_pairs": ["a|b"]}))[0] == 6)
    r.check("no response stays row 3 when the positive control is not detected",
            verdict(VerdictInput(**{**base, "responses": {"a": flat}, "positive_control_detected": False}))[0] == 3)
    r.check("an interval exactly on the bound counts as inside",
            verdict(VerdictInput(**{**base, "responses": {"a": Interval(0.03, (-0.03, 0.03), (-0.03, 0.03), 0.5)}}))[0] == 3)
    (out / "verdict_rows.json").write_text(json.dumps(got, indent=2, sort_keys=True))
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
