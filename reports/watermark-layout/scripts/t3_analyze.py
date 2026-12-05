"""T3 판정 (reports/t3/criteria.md 3절) from the run's Step 5 and Step 7 shards and the no-fill scores of t3_nofill.py.

Reads only committed manifests' shards and the delta-lock's gate-passed models. Writes one JSON with every number the
verdict uses, per grid, fill, role and adjacent pair, plus the reference rankings (shortcut_first, random) as plain
scores.

Usage: t3_analyze.py --repo <run clone> --run <run> --nofill <dir of <run>-<model>.npz> --out <results.json>
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from roadleak import paths, stats
from roadleak.attribution.model_free import LADDER
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.collect import actual_labels, verify_manifest
from roadleak.steps.step6_run import registered_run

PAPER_KS = (10, 20, 30, 40, 50, 70, 90)
REFERENCE = ("shortcut_first", "random")
PAIRS = list(pairwise(LADDER))
COUNTERFACTUAL = "counterfactual"


def interval_row(values, models, photos, n_boot, seed):
    draws = stats.bootstrap(values, n_boot=n_boot, seed=seed, clusters=models, pair_ids=photos)
    lo95, hi95 = stats.interval(draws, 0.05)
    lo90, hi90 = stats.interval(draws, 0.10)
    return {"estimate": float(np.mean(values)), "ci95": [lo95, hi95], "ci90": [lo90, hi90],
            "p": stats.sign_p_value(draws)}


def per_photo(frame: pd.DataFrame, ranking: str, ks) -> pd.Series:
    rows = frame[(frame["ranking"] == ranking) & frame["k"].isin(ks)]
    return rows.groupby(["model_id", "pair_id"])["correct"].mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--run", "--nofill", "--out"):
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
    for kind in (COUNTERFACTUAL, "actual"):
        verify_manifest(run, kind)
    labels = actual_labels(run).by_scale
    fills = {COUNTERFACTUAL: COUNTERFACTUAL, "actual_half": labels[0.5], "actual_one": labels[1.0]}
    seeds = [int(s) for s in v1["noise_seeds_measure"]]
    models = {m.id: m.role for m in lock.gate_passed_models}
    frames = {fill: [] for fill in fills}
    for model_id in models:
        for fill, label in fills.items():
            kind = COUNTERFACTUAL if label == COUNTERFACTUAL else "actual"
            for ranking in (*LADDER, *REFERENCE):
                for s in seeds:
                    path = run.dir / paths.shard(kind, model_id, s, ranking, label)
                    frame = pd.read_parquet(path, columns=["model_id", "pair_id", "ranking", "k", "correct"])
                    frames[fill].append(frame.astype({"model_id": str, "ranking": str, "pair_id": np.int64, "k": np.int64})
                                         .assign(correct=frame["correct"].astype(np.float64)))
    scores = {fill: pd.concat(parts, ignore_index=True) for fill, parts in frames.items()}
    rows, nf_ks, found = [], None, set()
    for path in sorted(Path(args.nofill).glob(f"{args.run}-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            if list(z["rankings"]) != list(LADDER):
                raise SystemExit(f"{path.name}: no-fill rankings differ from the ladder")
            ks_here = [int(k) for k in z["ks"]]
            if nf_ks is not None and ks_here != nf_ks:
                raise SystemExit(f"{path.name}: no-fill k grid differs between files")
            nf_ks = ks_here
            for mi, model_id in enumerate(z["models"]):
                found.add(str(model_id))
                for ri, ranking in enumerate(LADDER):
                    for ki, k in enumerate(nf_ks):
                        rows.append(pd.DataFrame({"model_id": str(model_id), "pair_id": z["photo_ids"].astype(np.int64), "ranking": ranking,
                                                  "k": k, "correct": z["correct"][mi, ri, :, ki].astype(np.float64)}))
    if missing_models := sorted(set(models) - found):
        raise SystemExit(f"no-fill scores missing for {missing_models}")
    scores["nofill"] = pd.concat(rows, ignore_index=True)

    result = {"run": args.run, "grids": grids, "fills": fills,
              "models": models, "bootstrap": {"n_boot": n_boot, "seed": seed}, "bound": bound, "by_grid": {}}
    for grid, ks in grids.items():
        missing = sorted(set(ks) - set(nf_ks))
        if missing:
            raise SystemExit(f"no-fill scores lack k {missing}")
        out = {"scores": {}, "pairs": {}}
        for role in ("main", "negative_control"):
            ids = [m for m, r in models.items() if r == role]
            out["scores"][role], out["pairs"][role] = {}, {}
            for fill, frame in scores.items():
                frame = frame[frame["model_id"].isin(ids)]
                rankings = (*LADDER, *REFERENCE) if fill != "nofill" else LADDER
                out["scores"][role][fill] = {r: float(per_photo(frame, r, ks).mean()) for r in rankings}
                out["pairs"][role][fill] = {}
                for upper, lower in PAIRS:
                    diff = (per_photo(frame, upper, ks) - per_photo(frame, lower, ks)).dropna()
                    if diff.empty:
                        raise SystemExit(f"{grid}/{role}/{fill}: no paired scores for {upper}|{lower}")
                    index = diff.index.to_frame(index=False)
                    out["pairs"][role][fill][f"{upper}|{lower}"] = interval_row(
                        diff.to_numpy(), index["model_id"].to_numpy(), index["pair_id"].to_numpy(), n_boot, seed)
        main = out["pairs"]["main"]
        one, nofill = main["actual_one"], main["nofill"]
        holm = stats.holm({name: row["p"] for name, row in one.items()}, n_tests=len(PAIRS), alpha=0.05)
        violation = sorted(name for name in one if name in holm and one[name]["ci95"][0] > 0)
        insensitive = sorted(name for name in one
                             if -bound <= one[name]["ci90"][0] and one[name]["ci90"][1] <= bound
                             and nofill[name]["ci95"][1] < -bound)
        preserved = all(row["ci95"][1] < 0 for row in one.values())
        labels_found = [*(["위반"] if violation else []), *(["둔감"] if insensitive else []),
                        *(["보존"] if preserved else [])]
        reading = ("위반" if violation else "둔감" if insensitive else "보존" if preserved else "판정 불가")
        out["verdict"] = {
            "violation_pairs": violation, "holm_passed": sorted(holm), "insensitive_pairs": insensitive,
            "preserved": preserved, "labels": labels_found or ["판정 불가"], "reading": reading,
            "positive_control": {fill: {name: row["ci95"][1] < 0 for name, row in main[fill].items()}
                                 for fill in (COUNTERFACTUAL, "nofill")},
        }
        result["by_grid"][grid] = out
    result["representative"] = "paper"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    for grid, out in result["by_grid"].items():
        print(grid, out["verdict"])


if __name__ == "__main__":
    main()
