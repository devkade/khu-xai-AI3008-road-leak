"""Drive the Step 3 pipeline on synthetic counterfactual scores: summary range, pair intervals, prereg-v2 text."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse

from roadleak.provenance.prereg import Prereg
from roadleak.steps.step3_pilot import (
    PilotError,
    count_certain_pairs,
    decisions_from_pilot,
    pair_difference_intervals,
    require_summary_range,
    summary_range_ks,
    write_prereg_v2,
)

METHODS = ("integrated_gradients", "guided_backprop", "saliency", "grad_cam")
PREREG = Prereg.from_bytes(
    b"summary_range_ks: {value: null, status: undecided, step: 3}\n"
    b"probability_window: {value: null, status: undecided, step: 3}\n"
    b"order_certain_min_n: {value: null, status: undecided, step: 3}\n"
    b"alpha: {value: null, status: undecided, step: 3}\n"
    b"watermark_size: {value: 12, status: decided, step: 0}\n",
    "working copy",
)


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("pilot", out)

    inside = {"integrated_gradients": 0.55, "guided_backprop": 0.62, "saliency": 0.95, "grad_cam": 0.93}
    rows = []
    for method in list(METHODS) + ["random"]:
        for k in range(1, 21):
            p = inside.get(method, 0.5) if k <= 12 else 0.95
            for pair in range(4):
                rows.append({"ranking": method, "k": k, "pair_id": pair, "imputation": "counterfactual",
                             "p_correct": p})
    scores = pd.DataFrame(rows)
    exposure = {m: {k: True for k in range(1, 21)} for m in list(METHODS) + ["random"]}

    ks = summary_range_ks(scores, exposure, window=(0.1, 0.9), methods=METHODS)
    r.check("the summary range keeps the k where two methods sit inside the window", ks == tuple(range(1, 13)), f"{len(ks)} k")
    r.check("eight k are required and twelve pass", require_summary_range(ks) == ks)
    short = summary_range_ks(scores[scores["k"] <= 3], exposure, window=(0.1, 0.9), methods=METHODS)
    failed = False
    try:
        require_summary_range(short)
    except PilotError as e:
        failed = "fewer than 8" in str(e)
    r.check("a short range fails Step 3 instead of passing quietly", failed, f"{len(short)} k")

    rng = np.random.default_rng(0)
    table = []
    for pair in range(30):
        base = 0.5 + rng.normal(0, 0.01)
        table.append({"model_id": "m0", "pair_id": pair, "ranking": "a", "score": base})
        table.append({"model_id": "m0", "pair_id": pair, "ranking": "b", "score": 0.4 + rng.normal(0, 0.01)})
        table.append({"model_id": "m0", "pair_id": pair, "ranking": "c", "score": base})
    intervals = pair_difference_intervals(pd.DataFrame(table), [("a", "b"), ("a", "c")], n_boot=500, seed=1)
    r.check("a clear difference is certain and a zero difference is not",
            intervals[("a", "b")]["certain"] and not intervals[("a", "c")]["certain"])
    n = count_certain_pairs(intervals)
    r.check("N is read off the pilot's certain pairs", n == 1, f"n_certain {n}")

    decisions = decisions_from_pilot(scores=scores, exposure=exposure, window=(0.1, 0.9), methods=METHODS,
                                     intervals=intervals, alpha=0.5, watermark_size=12)
    text = write_prereg_v2(PREREG, decisions)
    parsed = Prereg.from_bytes(text.encode(), "tag prereg-v2")
    r.check("prereg-v2 holds the three decided values", parsed["summary_range_ks"] == list(ks)
            and parsed["alpha"] == 0.5 and parsed["order_certain_min_n"] == n)
    (out / "prereg_v2.yaml").write_text(text)
    refused = False
    try:
        write_prereg_v2(PREREG, {"equivalence_bound": 0.03})
    except PilotError:
        refused = True
    r.check("Step 3 cannot write a key it does not own", refused)
    (out / "pilot_summary.json").write_text(json.dumps({"summary_range_ks": list(ks), "n_certain": n, "alpha": 0.5}))
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
