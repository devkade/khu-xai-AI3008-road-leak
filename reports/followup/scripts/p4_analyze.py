"""P4 table: method order under the clean-value fill against the counterfactual imputation's order.

For every method pair: the clean-fill ROAD score difference with a model x photo bootstrap (B=5000, seed 0; the run's
own scheme), next to the counterfactual difference of the same pair from the run's summary.json. A pair "agrees" when
the clean-fill difference has the counterfactual's sign and its 95% interval excludes zero.
Usage (repo root): p4_analyze.py <p4 npz>...   -> reports/followup/tables/p4_clean_fill.csv, .md
"""

import csv
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

B, SEED = 5000, 0
OUT = Path("reports/followup/tables")
SHORT = {"grad_cam": "GC", "guided_backprop": "GB", "integrated_gradients": "IG", "saliency": "Sal"}


def boot(mat: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    nm, npho = mat.shape
    cm = rng.multinomial(nm, np.full(nm, 1 / nm), size=B).astype(float)
    cp = rng.multinomial(npho, np.full(npho, 1 / npho), size=B).astype(float)
    draws = ((cm @ mat) * cp).sum(1) / (nm * npho)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(mat.mean()), float(lo), float(hi)


rows = []
for path in sys.argv[1:]:
    z = np.load(path)
    run = str(z["run"])
    methods = [str(m) for m in z["methods"]]
    score = z["correct"].mean(axis=3)  # model x method x photo: mean over the summary range
    ref = f"origin/run/{run}:out/{run}/analysis/summary.json"
    summary = json.loads(subprocess.run(["git", "show", ref], check=True, capture_output=True).stdout)
    acc = {c: {m: v["estimate"] for m, v in summary["by_role"]["main"][c]["road_accuracy"].items()}
           for c in ("counterfactual", "actual-s1")}
    for a, b in combinations(sorted(methods), 2):
        pair = f"{a}|{b}"
        est, lo, hi = boot(score[:, methods.index(a)] - score[:, methods.index(b)])
        row = {"run": run, "pair": pair, "certain": pair in summary["certain_pairs"],
               "clean_fill_a_minus_b": est, "lo95": lo, "hi95": hi,
               "clean_fill_score_a": float(score[:, methods.index(a)].mean()),
               "clean_fill_score_b": float(score[:, methods.index(b)].mean())}
        row |= {"counterfactual_a_minus_b": acc["counterfactual"][a] - acc["counterfactual"][b],
                "scale1_a_minus_b": acc["actual-s1"][a] - acc["actual-s1"][b]}
        row["agrees_with_counterfactual"] = bool(np.sign(est) == np.sign(row["counterfactual_a_minus_b"])
                                                 and (lo > 0 or hi < 0))
        rows.append(row)
    print(run, "scores:", {SHORT[m]: round(float(score[:, i].mean()), 3) for i, m in enumerate(methods)})

OUT.mkdir(parents=True, exist_ok=True)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(OUT / "p4_clean_fill.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['run']:15s} {r['pair']:38s} clean-fill a-b {r['clean_fill_a_minus_b']:+.3f} "
          f"[{r['lo95']:+.3f}, {r['hi95']:+.3f}]  cf a-b {r['counterfactual_a_minus_b']:+.3f}  s1 a-b "
          f"{r['scale1_a_minus_b']:+.3f}  certain {r['certain']}  agrees {r['agrees_with_counterfactual']}")
