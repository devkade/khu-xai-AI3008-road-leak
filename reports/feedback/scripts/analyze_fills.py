"""Experiment A tables (docs/feedback-runs.md 2절 '재는 것'), from the parquet files `feedback_run fills` wrote.

    python reports/feedback/scripts/analyze_fills.py --scores <out>/<run>/fills --repo <run clone> --run <run> \
        --dest reports/feedback/tables/<run>

Written before the results. Definitions follow the main analysis (docs/experiment.md 4절, roadleak.stats):
- leaked amount: actual minus counterfactual correct-class probability, averaged over the range's k per (model,
  photo), crossed bootstrap over models and photos;
- ROAD score: accuracy averaged over the range; a pair is order-certain when the counterfactual difference's 95%
  interval excludes 0, and reversed when its order margin passes Holm over 6 pairs with a 95% upper end below 0;
- Kendall tau between fills of the actual-side method order (4 methods), per unit and range;
- random ranking accuracy per fill and side, as a reference for how far the fill moves the photo off distribution.
Ranges: the run's summary range (prereg-v2) and the paper grid 10..90.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from roadleak import paths, stats
from roadleak.steps.step6_run import registered_run

METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
PAIRS = list(itertools.combinations(METHODS, 2))
CONF = Path(__file__).resolve().parents[3] / "configs" / "feedback.yaml"


def per_photo(paths_: list[Path], ranges: dict[str, set[int]]) -> pd.DataFrame:
    """(model, pair, ranking, unit, fill, side, range) means of correct and p_correct. One file at a time."""
    out = []
    for p in paths_:
        df = pd.read_parquet(p, columns=["model_id", "ranking", "unit", "fill", "side", "k", "pair_id", "p_correct",
                                         "correct"])
        df["correct"] = df["correct"].astype(np.float64)
        for name, ks in ranges.items():
            g = df[df["k"].isin(ks)].groupby(["model_id", "pair_id", "ranking", "unit", "fill", "side"])
            out.append(g[["p_correct", "correct"]].mean().reset_index().assign(range=name))
    return pd.concat(out, ignore_index=True)


def both_sides(frame: pd.DataFrame) -> pd.DataFrame:
    """Source-free fills have one stored side; their actual side is the same rows (equal by definition)."""
    ac = frame[frame["side"] == "actual"]
    have = set(ac["fill"].unique())
    extra = frame[(frame["side"] == "counterfactual") & ~frame["fill"].isin(have)].assign(side="actual")
    return pd.concat([frame, extra], ignore_index=True)


def _boot(values: pd.DataFrame, column: str, n_boot: int, seed: int) -> np.ndarray:
    return stats.bootstrap(values[column].to_numpy(), n_boot=n_boot, seed=seed,
                           clusters=values["model_id"].to_numpy(), pair_ids=values["pair_id"].to_numpy())


def analyse_cell(cell: pd.DataFrame, n_boot: int, alpha: float) -> dict:
    """One (range, unit, fill): leaked amount per method, ROAD scores, certain and reversed pairs."""
    wide = cell.pivot_table(index=["model_id", "pair_id", "ranking"], columns="side",
                            values=["p_correct", "correct"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    res: dict = {"methods": {}, "pairs": {}}
    for m in (*METHODS, "random"):
        rows = wide[wide["ranking"] == m]
        if rows.empty:
            continue
        leak = rows.assign(v=rows["p_correct_actual"] - rows["p_correct_counterfactual"])
        d = _boot(leak, "v", n_boot, 0)
        res["methods"][m] = {
            "leak": float(leak["v"].mean()), "leak_ci": stats.interval(d, alpha),
            "score_counterfactual": float(rows["correct_counterfactual"].mean()),
            "score_actual": float(rows["correct_actual"].mean()),
        }
    draws = {}
    for a, b in PAIRS:
        ra = wide[wide["ranking"] == a].set_index(["model_id", "pair_id"])
        rb = wide[wide["ranking"] == b].set_index(["model_id", "pair_id"])
        j = ra.join(rb, lsuffix="_a", rsuffix="_b", how="inner").reset_index()
        cf = j.assign(v=j["correct_counterfactual_a"] - j["correct_counterfactual_b"])
        cf_d = _boot(cf, "v", n_boot, 1)
        lo, hi = stats.interval(cf_d, alpha)
        name = f"{a}|{b}"
        certain = lo > 0 or hi < 0
        sign = 1 if cf["v"].mean() > 0 else -1
        margin = j.assign(v=sign * (j["correct_actual_a"] - j["correct_actual_b"]))
        m_d = _boot(margin, "v", n_boot, 2)
        res["pairs"][name] = {"counterfactual_diff": float(cf["v"].mean()), "counterfactual_ci": (lo, hi),
                              "certain": certain, "margin": float(margin["v"].mean()),
                              "margin_ci": stats.interval(m_d, alpha)}
        if certain:
            draws[name] = m_d
    res["reversed"] = stats.reversed_pairs(draws, n_tests=len(PAIRS), alpha=alpha) if draws else []
    return res


def kendall(order_a: list[str], order_b: list[str]) -> float:
    pos = {m: i for i, m in enumerate(order_b)}
    # +1 for each pair the two orders agree on (x before y in both), so identical orders give +1
    s = sum(np.sign(pos[y] - pos[x]) for x, y in itertools.combinations(order_a, 2))
    return float(s / (len(order_a) * (len(order_a) - 1) / 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    args = ap.parse_args()
    conf = yaml.safe_load(CONF.read_text())
    n_boot, alpha = int(conf["analysis"]["n_boot"]), float(conf["analysis"]["alpha"])
    run = registered_run(args.repo, args.run)
    v2 = run.prereg_at(paths.PREREG_V2_TAG)
    ranges = {"summary": {int(k) for k in v2["summary_range_ks"]}, "paper": set(conf["fills"]["paper_grid_ks"])}
    files = sorted(args.scores.rglob("*.parquet"))
    frame = both_sides(per_photo(files, ranges))
    report: dict = {"run": args.run, "files": len(files), "ranges": {k: sorted(v) for k, v in ranges.items()},
                    "cells": {}}
    for (rng_, unit, fill), cell in frame.groupby(["range", "unit", "fill"]):
        report["cells"][f"{rng_}|{unit}|{fill}"] = analyse_cell(cell, n_boot, alpha)
        print(rng_, unit, fill, report["cells"][f"{rng_}|{unit}|{fill}"]["reversed"], flush=True)
    taus = {}
    for rng_, unit in {(r, u) for r, u, _ in (k.split("|") for k in report["cells"])}:
        orders = {}
        for key, cell in report["cells"].items():
            r, u, f = key.split("|")
            if (r, u) == (rng_, unit):
                ms = cell["methods"]
                orders[f] = sorted(METHODS, key=lambda m, ms=ms: ms[m]["score_actual"])
        taus[f"{rng_}|{unit}"] = {f"{a}|{b}": kendall(orders[a], orders[b])
                                  for a, b in itertools.combinations(sorted(orders), 2)}
    report["kendall_tau_actual"] = taus
    args.dest.mkdir(parents=True, exist_ok=True)
    (args.dest / "fills_summary.json").write_text(json.dumps(report, indent=1))
    rows = [{"range": k.split("|")[0], "unit": k.split("|")[1], "fill": k.split("|")[2], "method": m, **v}
            for k, c in report["cells"].items() for m, v in c["methods"].items()]
    pd.DataFrame(rows).to_csv(args.dest / "fills_methods.csv", index=False)
    rows = [{"range": k.split("|")[0], "unit": k.split("|")[1], "fill": k.split("|")[2], "pair": p, **v,
             "reversed": p in c["reversed"]} for k, c in report["cells"].items() for p, v in c["pairs"].items()]
    pd.DataFrame(rows).to_csv(args.dest / "fills_pairs.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
