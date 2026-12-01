"""Prediction before the delta-lock (docs/generalization-prereg.md 5절).

After Step 5 and before Step 6, from what exists before any actual imputation is scored:
  - the counterfactual P(correct class) of each method over the summary range, from Step 5's shards;
  - each method's restored share (GLOSSARY), model-free, from Step 5's attribution maps;
predict each method's existing-ROAD P(cat) and response with the relation that `generalization_relation` in the
prereg fixes, and the method pairs whose P(cat) order the leaked part should reverse. The result goes to
out/<run>/predictions/prediction.json, which e2e.sh commits before Step 6, so the delta-lock tag holds it.

    python -m roadleak.steps.step5_predict --run <run> --data-root <CIFAR-10 dir>

Nothing here builds a fill or calls a model: the counterfactual numbers are read from Step 5's files, and the
restored share is a scalar from `imputation.restored_share_in_area` (the leaked part array stays in the imputation package).
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roadleak import paths
from roadleak.imputation import restored_share_in_area
from roadleak.steps import step4_models
from roadleak.steps.step5_run import load_rankings
from roadleak.steps.step6_run import registered_run
from roadleak.types import erased_region, load_image_pairs, shortcut_slices

METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
PREDICTION = "predictions/prediction.json"


def predict_method(p_cf: float, restored: float, slope: float, intercept: float) -> dict[str, float]:
    """Existing-ROAD P(cat) and response from the counterfactual P(cat) and the restored share.

    The relation: the response over room (response / (1 - p_cf)) equals intercept + slope x restored share.
    """
    room = 1.0 - p_cf
    over_room = intercept + slope * restored
    return {"room": room, "response_over_room": over_room, "response": over_room * room,
            "p_actual": p_cf + over_room * room}


def reversed_pairs(before: Mapping[str, float], after: Mapping[str, float]) -> list[str]:
    """Pairs a|b (a before b alphabetically) whose order of P(cat) differs between `before` and `after`.

    A lower P(cat) means the method looks more faithful; a tie on either side is not counted as a reversal.
    """
    out = []
    for a, b in itertools.combinations(sorted(before), 2):
        d0, d1 = before[a] - before[b], after[a] - after[b]
        if d0 * d1 < 0:
            out.append(f"{a}|{b}")
    return out


def counterfactual_p(run_dir: Path, ks: Sequence[int], seeds: Sequence[int]) -> dict[str, float]:
    """Mean P(correct class) of each method's counterfactual cells over the summary range, main models only."""
    out = {}
    for m in METHODS:
        total, n = 0.0, 0
        for seed in seeds:
            for f in sorted(run_dir.glob(f"scores/counterfactual/main-*/{seed}-{m}-counterfactual.parquet")):
                d = pd.read_parquet(f, columns=["k", "p_correct"])
                d = d[d.k.isin(list(ks))]
                total += float(d.p_correct.sum())
                n += len(d)
        if n == 0:
            raise FileNotFoundError(f"no counterfactual shards for {m} under {run_dir}/scores/counterfactual")
        out[m] = total / n
    return out


def mean_restored_share(reg, pairs, ks: Sequence[int], tie_seed: int, area_idx: np.ndarray) -> dict[str, Any]:
    """Mean restored share of each method over main models x photos x summary-range k (partly erased cells)."""
    acc = {m: [0.0, 0] for m in METHODS}
    models = sorted(p.stem for p in (reg.dir / "maps").glob("main-*.npz"))
    for mid in models:
        maps = {mp.name: mp for mp in load_rankings(reg, mid)}
        for pi, pair in enumerate(pairs):
            for m in METHODS:
                for k in ks:
                    share = restored_share_in_area(pair, erased_region(maps[m].maps[pi], k, tie_seed, pair.id).idx, area_idx)
                    if share is not None:
                        acc[m][0] += share
                        acc[m][1] += 1
    return {"models": models, "cells": {m: acc[m][1] for m in METHODS},
            "restored": {m: acc[m][0] / acc[m][1] for m in METHODS}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-dir", "--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    reg = registered_run(args.repo, args.run)
    if reg.exists(paths.ACTUAL_MANIFEST) or any((reg.dir / paths.ACTUAL_DIR).rglob("*.parquet")):
        raise SystemExit("actual-imputation results already exist: a prediction must come before Step 7")
    v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
    relation = v1["generalization_relation"]
    ks = [int(k) for k in v2["summary_range_ks"]]
    seeds = [int(s) for s in v1["noise_seeds_measure"]]
    d = step4_models.evaluation_shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    run_args = step4_models.RunArgs(str(reg.repo), reg.name, "", str(args.data_dir), "cpu")
    pairs = load_image_pairs(step4_models._load_splits(run_args, reg, v1)["test"].records(), reg.dataset_manifest(), d)
    h, w = pairs[0].clean.shape[1:]
    rows, cols = shortcut_slices(d, h, w)
    area = np.zeros((h, w), bool)
    area[rows, cols] = True
    area_idx = np.flatnonzero(area)

    p_cf = counterfactual_p(reg.dir, ks, seeds)
    shares = mean_restored_share(reg, pairs, ks, int(v1["tie_seed"]), area_idx)
    slope, intercept = float(relation["slope"]), float(relation["intercept"])
    methods = {m: {"p_counterfactual": p_cf[m], "restored_share": shares["restored"][m],
                   "cells": shares["cells"][m], **predict_method(p_cf[m], shares["restored"][m], slope, intercept)}
               for m in METHODS}
    certain = json.loads((reg.dir / "pairs.json").read_text())
    predicted = reversed_pairs(p_cf, {m: v["p_actual"] for m, v in methods.items()})
    result = {
        "run": reg.name,
        "doc": "docs/generalization-prereg.md",
        "relation": relation,
        "summary_range_ks": ks,
        "noise_seeds": seeds,
        "models": shares["models"],
        "photos": len(pairs),
        "methods": methods,
        "counterfactual_order": sorted(METHODS, key=lambda m: p_cf[m]),
        "predicted_order": sorted(METHODS, key=lambda m: methods[m]["p_actual"]),
        "predicted_reversed_pairs": predicted,
        "step5_pairs": certain,
    }
    out = reg.dir / PREDICTION
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"prediction written: {out}")
    for m in METHODS:
        v = methods[m]
        print(f"  {m}: p_cf {v['p_counterfactual']:.3f} restored {v['restored_share']:.3f} "
              f"-> response {v['response']:+.3f}, existing-ROAD P(cat) {v['p_actual']:.3f}")
    print(f"  predicted reversed pairs (P(cat)): {predicted or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
