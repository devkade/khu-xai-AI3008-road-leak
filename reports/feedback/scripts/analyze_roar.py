"""Experiment B tables (docs/feedback-runs.md 3절 '재는 것'), from the result files `feedback_run roar` wrote.

    python reports/feedback/scripts/analyze_roar.py --results <out>/<run>/roar/results \
        --fills-summary reports/feedback/tables/<run>/fills_summary.json --dest reports/feedback/tables/<run>

Written before the results. Few retraining seeds, so no interval: every number is per seed, plus the seed mean.
- ROAR score of a ranking: cat accuracy (and all-class accuracy) on the erased test split, averaged over k;
- B1: nli minus nli_cf cat accuracy per ranking and k;
- B2: per method, dataset_mean cat accuracy minus random ranking's, per k;
- B3: Kendall tau of each fill's method order (seed mean) with experiment A's paper-grid orders at pixel unit:
  ROAD actual (nli) and ROAD counterfactual (nli).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")


def kendall(a: list[str], b: list[str]) -> float:
    pos = {m: i for i, m in enumerate(b)}
    s = sum((pos[x] < pos[y]) - (pos[x] > pos[y]) for x, y in itertools.combinations(a, 2))  # same order: +1
    return s / (len(a) * (len(a) - 1) / 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--fills-summary", type=Path, default=None)
    ap.add_argument("--dest", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(p.read_text()) for p in sorted(args.results.glob("*.json"))]
    df = pd.DataFrame(rows)[["run", "seed", "fill", "ranking", "k", "accuracy", "target_accuracy", "target_p_mean"]]
    args.dest.mkdir(parents=True, exist_ok=True)
    df.sort_values(["seed", "fill", "ranking", "k"]).to_csv(args.dest / "roar_results.csv", index=False)

    score = df.groupby(["seed", "fill", "ranking"])[["target_accuracy", "accuracy"]].mean().reset_index()
    score.to_csv(args.dest / "roar_scores.csv", index=False)
    mean = score.groupby(["fill", "ranking"])[["target_accuracy", "accuracy"]].mean()
    report: dict = {"retrainings": len(df), "scores_seed_mean": {f"{f}|{r}": v for (f, r), v in
                                                                 mean.to_dict("index").items()}}

    wide = df.pivot_table(index=["seed", "ranking", "k"], columns="fill", values="target_accuracy")
    if {"nli", "nli_cf"} <= set(wide.columns):
        b1 = (wide["nli"] - wide["nli_cf"]).rename("nli_minus_nli_cf").reset_index()
        b1.to_csv(args.dest / "roar_b1.csv", index=False)
        report["b1_mean_by_ranking"] = b1.groupby("ranking")["nli_minus_nli_cf"].mean().to_dict()
    dm = df[df["fill"] == "dataset_mean"].pivot_table(index=["seed", "k"], columns="ranking", values="target_accuracy")
    if "random" in dm.columns:
        b2 = dm[[m for m in METHODS if m in dm.columns]].sub(dm["random"], axis=0).reset_index()
        b2.to_csv(args.dest / "roar_b2.csv", index=False)
        report["b2_mean_by_method"] = b2[[m for m in METHODS if m in b2.columns]].mean().to_dict()

    orders = {}
    for fill in mean.index.get_level_values("fill").unique():
        s = mean.loc[fill]["target_accuracy"]
        if set(METHODS) <= set(s.index):
            orders[f"roar_{fill}"] = sorted(METHODS, key=lambda m, s=s: s[m])
    if args.fills_summary is not None and args.fills_summary.exists():
        cells = json.loads(args.fills_summary.read_text())["cells"]
        cell = cells.get("paper|pixel|nli")
        if cell:
            for side in ("actual", "counterfactual"):
                orders[f"road_{side}"] = sorted(METHODS, key=lambda m, c=cell, s=side: c["methods"][m][f"score_{s}"])
    report["orders"] = orders
    report["kendall_tau"] = {f"{a}|{b}": kendall(orders[a], orders[b]) for a, b in itertools.combinations(sorted(orders), 2)}
    (args.dest / "roar_summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["orders"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
