"""T4 ceiling statistic (reports/t4-sigma01/criteria.md): the mean counterfactual ROAD score per method.

Reads the counterfactual shards of the gate-passed main models under the locked summary range and writes the
per-method mean and whether three or more methods reach 0.95.

Usage: t4_ceiling.py --repo <run clone> --run <run> --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from roadleak import paths
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.collect import verify_manifest
from roadleak.steps.step6_run import registered_run

THRESHOLD = 0.95
COUNTERFACTUAL = "counterfactual"


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--run", "--out"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    run = registered_run(Path(args.repo), args.run)
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    clearance = verify_delta_lock(run, require_push=False)
    locked, lock = DeltaLockValues(clearance), clearance.lock
    verify_manifest(run, COUNTERFACTUAL)
    methods = sorted(m for m in v1["methods"] if m != "random")
    ks = {int(k) for k in locked.summary_range_ks}
    seeds = [int(s) for s in v1["noise_seeds_measure"]]
    ids = [m.id for m in lock.gate_passed_models if m.role == "main"]
    per_method = {}
    for method in methods:
        values = []
        for model_id in ids:
            for seed in seeds:
                frame = pd.read_parquet(run.dir / paths.shard(COUNTERFACTUAL, model_id, seed, method, COUNTERFACTUAL),
                                        columns=["k", "correct"])
                values.append(float(frame[frame["k"].isin(ks)]["correct"].astype(np.float64).mean()))
        per_method[method] = float(np.mean(values))
    result = {"run": args.run, "threshold": THRESHOLD, "n_models": len(ids), "summary_range_ks": sorted(ks),
              "mean_counterfactual_score": per_method,
              "ceiling": sum(v >= THRESHOLD for v in per_method.values()) >= 3}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
