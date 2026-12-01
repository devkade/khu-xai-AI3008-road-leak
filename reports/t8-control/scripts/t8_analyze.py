"""T8 verdict (reports/t8-control/criteria.md) from the run's Step 5 and Step 7 shards.

Reads the counterfactual and scale-1 actual shards of the four explanation methods for the negative control models
(the verdict) and for the main models (reference only), under the locked summary range (primary) and the paper's k
grid (secondary, same rule). Writes one JSON with every number the verdict uses.

Usage: t8_analyze.py --repo <run clone> --run <run> --out <results.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from roadleak import paths, stats
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.collect import actual_labels, verify_manifest
from roadleak.steps.step3_pilot import pair_difference_intervals
from roadleak.steps.step5_pairs import method_pairs
from roadleak.steps.step6_run import registered_run

PAPER_KS = (10, 20, 30, 40, 50, 70, 90)
COUNTERFACTUAL = "counterfactual"


def load(run, model_ids, methods, seeds, label, kind):
    frames = []
    for model_id in model_ids:
        for method in methods:
            for seed in seeds:
                frame = pd.read_parquet(run.dir / paths.shard(kind, model_id, seed, method, label),
                                        columns=["model_id", "pair_id", "ranking", "k", "correct"])
                frames.append(frame.astype({"model_id": str, "ranking": str, "pair_id": np.int64, "k": np.int64})
                                    .assign(correct=frame["correct"].astype(np.float64)))
    return pd.concat(frames, ignore_index=True)


def per_photo(frame, ks):
    rows = frame[frame["k"].isin(ks)]
    return rows.groupby(["model_id", "pair_id", "ranking"])["correct"].mean().rename("score").reset_index()


def judge(role_scores, methods, ks, n_boot, seed, bound):
    """role_scores: {fill: per-photo frame}. Returns the pair table and the verdict inputs for one model role."""
    cf, act = role_scores[COUNTERFACTUAL], role_scores["actual_one"]
    pairs = method_pairs(methods)
    certain = pair_difference_intervals(cf, pairs, n_boot=n_boot, seed=seed)
    cf_wide = cf.pivot(index=["model_id", "pair_id"], columns="ranking", values="score")
    act_wide = act.pivot(index=["model_id", "pair_id"], columns="ranking", values="score")
    rows, margin_draws = {}, {}
    for a, b in pairs:
        d_cf, d_act = cf_wide[a] - cf_wide[b], act_wide[a] - act_wide[b]
        sign = 1 if d_cf.mean() > 0 else -1
        index = d_cf.index.to_frame(index=False)
        models, photos = index["model_id"].to_numpy(), index["pair_id"].to_numpy()
        delta = (d_act - d_cf).to_numpy()
        margin = (sign * d_act).to_numpy()
        delta_draws = stats.bootstrap(delta, n_boot=n_boot, seed=seed, clusters=models, pair_ids=photos)
        margin_d = stats.bootstrap(margin, n_boot=n_boot, seed=seed, clusters=models, pair_ids=photos)
        lo90, hi90 = stats.interval(delta_draws, 0.10)
        lo95, hi95 = stats.interval(margin_d, 0.05)
        name = f"{a}|{b}"
        rows[name] = {
            "certain": bool(certain[(a, b)]["certain"]), "counterfactual_diff": float(d_cf.mean()),
            "counterfactual_diff_ci95": list(certain[(a, b)]["ci"]), "sign": sign,
            "actual_diff": float(d_act.mean()), "delta": float(delta.mean()), "delta_ci90": [lo90, hi90],
            "within_bound": bool(-bound <= lo90 and hi90 <= bound),
            "margin": float(margin.mean()), "margin_ci95": [lo95, hi95],
        }
        margin_draws[name] = margin_d
    certain_names = [n for n, r in rows.items() if r["certain"]]
    reversed_ = stats.reversed_pairs({n: margin_draws[n] for n in certain_names}, n_tests=len(pairs), alpha=0.05) \
        if certain_names else []
    method_means = {fill: {m: float(frame[frame["ranking"] == m]["score"].mean()) for m in methods}
                    for fill, frame in role_scores.items()}
    return {"pairs": rows, "certain_pairs": certain_names, "reversed_pairs": reversed_, "method_means": method_means,
            "all_within_bound": bool(certain_names) and all(rows[n]["within_bound"] for n in certain_names)}


def reading(result):
    if result["reversed_pairs"]:
        return "지름길 없이도 흔들림"
    if not result["certain_pairs"]:
        return "판정 불가(순서가 확실한 쌍 없음)"
    return "불변" if result["all_within_bound"] else "판정 불가"


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--run", "--out"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    run = registered_run(Path(args.repo), args.run)
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    clearance = verify_delta_lock(run, require_push=False)
    locked, lock = DeltaLockValues(clearance), clearance.lock
    n_boot, seed = int(v1["bootstrap_draws"]), int(v1["bootstrap_seed"])
    bound = float(locked["equivalence_bound"])
    summary = sorted(int(k) for k in locked.summary_range_ks)
    grids = {"summary_range": summary, "paper": list(PAPER_KS)}
    methods = sorted(m for m in v1["methods"] if m != "random")
    for kind in (COUNTERFACTUAL, "actual"):
        verify_manifest(run, kind)
    label_one = actual_labels(run).by_scale[1.0]
    seeds = [int(s) for s in v1["noise_seeds_measure"]]
    roles = {"negative_control": [m.id for m in lock.gate_passed_models if m.role == "negative_control"],
             "main": [m.id for m in lock.gate_passed_models if m.role == "main"]}
    out = {"run": args.run, "grids": grids, "bound": bound, "bootstrap": {"n_boot": n_boot, "seed": seed},
           "models": roles, "methods": methods, "by_grid": {}}
    raw = {}
    for role, ids in roles.items():
        raw[role] = {"counterfactual": load(run, ids, methods, seeds, COUNTERFACTUAL, "counterfactual"),
                     "actual_one": load(run, ids, methods, seeds, label_one, "actual")}
    for grid, ks in grids.items():
        out["by_grid"][grid] = {}
        for role in roles:
            scores = {fill: per_photo(frame, ks) for fill, frame in raw[role].items()}
            result = judge(scores, methods, ks, n_boot, seed, bound)
            result["reading"] = reading(result)
            out["by_grid"][grid][role] = result
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    for grid, by_role in out["by_grid"].items():
        for role, r in by_role.items():
            print(grid, role, r["reading"], "certain:", r["certain_pairs"], "reversed:", r["reversed_pairs"])


if __name__ == "__main__":
    main()
