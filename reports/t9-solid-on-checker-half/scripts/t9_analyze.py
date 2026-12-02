"""T9 verdict (reports/<run>/criteria.md) from the run's Step 5 and Step 7 shards and a reference run's shards.

Reads, for the gate-passed main models of the transplant run (나) and of the reference run (가), and for the transplant
run's negative control models (다), the counterfactual and actual (leaked part scale 1/2 and 1) shards of the two
control rankings (shortcut_first, random). The response of a cell is actual minus counterfactual `p_correct`, averaged
per (model, photo) over the noise seeds and the k that are in the run's summary range and exposure for that ranking.
Writes one JSON with every number the verdict uses.

Usage: t9_analyze.py --repo <run clone> --run <run> --ref-repo <reference run clone> --ref-run <reference run>
                     --cited-repo <cited run clone> --cited-run <cited run> --out <results.json>
The reference scores come from a run that rescored the cited run's weights (reports/<run>/criteria-addendum.md); the
cited run's lock.json proves it is the same weights. The k set of a cell is the transplant run's, for both.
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
from roadleak.scoring.collect import actual_labels
from roadleak.steps.step6_run import registered_run

RANKINGS = ("shortcut_first", "random")
SCALES = (0.5, 1.0)
COUNTERFACTUAL = "counterfactual"
BOUND = 0.03
FLOOR = 0.10  # Step 3's probability window starts here


def shard(run, kind, model_id, seed, ranking, label):
    return pd.read_parquet(run.dir / paths.shard(kind, model_id, seed, ranking, label),
                           columns=["pair_id", "k", "p_correct"])


def response_matrix(run, model_ids, ranking, label, seeds, ks):
    """(models, photos) matrix of the mean response over seeds and ks, and of the mean counterfactual p_correct."""
    resp, cf_mean = [], []
    for model_id in model_ids:
        per_seed_resp, per_seed_cf = [], []
        for seed in seeds:
            cf = shard(run, "counterfactual", model_id, seed, ranking, COUNTERFACTUAL)
            act = shard(run, "actual", model_id, seed, ranking, label)
            merged = cf.merge(act, on=["pair_id", "k"], suffixes=("_cf", "_act"), validate="one_to_one")
            merged = merged[merged["k"].isin(ks)]
            if merged.empty:
                raise RuntimeError(f"{run.name}/{model_id}/{ranking}: no rows in the summary range and exposure")
            merged = merged.assign(response=merged["p_correct_act"] - merged["p_correct_cf"])
            grouped = merged.groupby("pair_id").agg(response=("response", "mean"), cf=("p_correct_cf", "mean"))
            per_seed_resp.append(grouped["response"].sort_index().to_numpy())
            per_seed_cf.append(grouped["cf"].sort_index().to_numpy())
        resp.append(np.mean(per_seed_resp, axis=0))
        cf_mean.append(np.mean(per_seed_cf, axis=0))
    return np.asarray(resp), np.asarray(cf_mean)


def draws_of(matrices, n_boot, seed):
    """Crossed bootstrap draws of each matrix's mean: models resampled within each matrix, photos shared."""
    rng = np.random.default_rng(seed)
    n_photos = matrices[0].shape[1]
    photos = rng.integers(0, n_photos, size=(n_boot, n_photos))
    models = [rng.integers(0, m.shape[0], size=(n_boot, m.shape[0])) for m in matrices]
    return [np.array([m[np.ix_(mi, pi)].mean() for mi, pi in zip(idx, photos, strict=True)])
            for m, idx in zip(matrices, models, strict=True)]


def load_run(repo, name, *, verified, with_ks):
    """`verified`: check the delta-lock with this code (the transplant run). The reference run was locked by older code
    whose locked paths differ, so its lock.json and prereg-v2 are read as committed instead."""
    run = registered_run(Path(repo), name)
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    if verified:
        clearance = verify_delta_lock(run, require_push=False)
        locked, lock = DeltaLockValues(clearance), clearance.lock
        summary_ks = {int(k) for k in locked.summary_range_ks}
        models = [(m.id, m.role) for m in lock.gate_passed_models]
        shas = {m.id: m.checkpoint_sha256 for m in lock.gate_passed_models}
    else:
        summary_ks = {int(k) for k in run.prereg_at(paths.PREREG_V2_TAG)["summary_range_ks"]}
        committed = json.loads((run.dir / "lock.json").read_text(encoding="utf-8"))
        models = [(m["id"], m["role"]) for m in committed["gate_passed_models"]]
        shas = {m["id"]: m["checkpoint_sha256"] for m in committed["gate_passed_models"]}
    ks = {}
    if with_ks:
        summary = json.loads((run.dir / "analysis" / "summary.json").read_text(encoding="utf-8"))
        ks = {r: sorted(summary_ks.intersection(int(k) for k in summary["exposure_ks"][r])) for r in RANKINGS}
    labels = actual_labels(run).by_scale
    return {"run": run, "seeds": [int(s) for s in v1["noise_seeds_measure"]], "ks": ks,
            "labels": {s: labels[s] for s in SCALES}, "n_boot": int(v1["bootstrap_draws"]),
            "boot_seed": int(v1["bootstrap_seed"]), "shas": shas,
            "main": [i for i, role in models if role == "main"],
            "control": [i for i, role in models if role == "negative_control"]}


def cell_matrices(info, role):
    out, floor = {}, {}
    for ranking in RANKINGS:
        for scale in SCALES:
            r, cf = response_matrix(info["run"], info[role], ranking, info["labels"][scale], info["seeds"],
                                    info["ks"][ranking])
            out[ranking, scale] = r
            floor[ranking] = float(cf.mean())
    return out, floor


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--run", "--ref-repo", "--ref-run", "--cited-repo", "--cited-run", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--unverified", action="store_true", help="smoke test only: skip the delta-lock check of --run")
    args = parser.parse_args()
    mine = load_run(args.repo, args.run, verified=not args.unverified, with_ks=True)
    ref = load_run(args.ref_repo, args.ref_run, verified=False, with_ks=False)
    # addendum: the reference scores are the priority T3 run's, on the cited run's own weights (same sha256 in lock.json)
    cited = load_run(args.cited_repo, args.cited_run, verified=False, with_ks=False)
    if ref["shas"] != cited["shas"]:
        raise SystemExit(f"{args.ref_run} did not score the weights of {args.cited_run}")
    n_boot, seed = mine["n_boot"], mine["boot_seed"]
    na, floor = cell_matrices(mine, "main")
    ref["ks"] = mine["ks"]  # addendum: (가) is read on the transplant run's k set
    ga, _ = cell_matrices(ref, "main")
    control, _ = cell_matrices(mine, "control")
    cells = {}
    for key in na:
        n_draws, g_draws = draws_of([na[key], ga[key]], n_boot, seed)
        c_draws = draws_of([control[key]], n_boot, seed)[0]
        diff = np.abs(g_draws) - np.abs(n_draws)
        cells[f"{key[0]}|{key[1]:g}"] = {
            "transplant_response": float(na[key].mean()), "transplant_ci90": list(stats.interval(n_draws, 0.10)),
            "transplant_within_bound": bool(stats.interval(n_draws, 0.10)[0] >= -BOUND
                                            and stats.interval(n_draws, 0.10)[1] <= BOUND),
            "reference_response": float(ga[key].mean()), "reference_ci90": list(stats.interval(g_draws, 0.10)),
            "abs_difference": float(np.abs(ga[key].mean()) - np.abs(na[key].mean())),
            "abs_difference_ci95": list(stats.interval(diff, 0.05)), "abs_difference_p": stats.sign_p_value(diff),
            "control_response": float(control[key].mean()), "control_ci90": list(stats.interval(c_draws, 0.10)),
        }
    shortcut_cells = [f"shortcut_first|{s:g}" for s in SCALES]
    holm = stats.holm({c: cells[c]["abs_difference_p"] for c in shortcut_cells}, n_tests=len(shortcut_cells), alpha=0.05)
    for c in shortcut_cells:
        cells[c]["abs_difference_holm_rejected"] = c in holm
    reaction = any(not c["transplant_within_bound"] for c in cells.values())
    learned = (not reaction) and all(cells[c]["abs_difference_ci95"][0] > 0 and c in holm for c in shortcut_cells)
    at_floor = floor["shortcut_first"] < FLOOR
    if reaction:
        reading = "같은 자리의 아무 무늬에나 반응"
    elif learned and at_floor:
        reading = "판정 불가(바닥)"
    elif learned:
        reading = "배운 정보"
    else:
        reading = "판정 불가"
    result = {"run": args.run, "reference_run": args.ref_run, "bound": BOUND, "floor_threshold": FLOOR,
              "counterfactual_p_correct_mean": floor, "at_floor": at_floor, "cells": cells, "reading": reading,
              "models": {"transplant": mine["main"], "reference": ref["main"], "control": mine["control"]},
              "summary_range_exposure_ks": {"transplant": mine["ks"], "reference": ref["ks"]},
              "bootstrap": {"n_boot": n_boot, "seed": seed}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                              encoding="utf-8")
    print(args.run, reading, "floor:", floor)
    for name, c in cells.items():
        print(name, f"transplant {c['transplant_response']:+.3f} {c['transplant_ci90']}",
              f"reference {c['reference_response']:+.3f}")


if __name__ == "__main__":
    main()
