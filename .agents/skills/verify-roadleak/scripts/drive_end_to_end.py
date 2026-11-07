"""Drive Steps 0-9 once, end to end, in a throwaway git repository.

The run reuses the same modules the real experiment uses: the dataset manifest and prereg-v1 tag (Step 0), the
instrument checks (Step 1), the exposure rule (Step 2), the pilot values and prereg-v2 tag (Step 3), the gate
(Step 4), counterfactual scoring and pairs.json (Step 5), the lock and delta-lock tag (Step 6), the sealed actual
imputations with the Quantus self check (Step 7), then the statistics and the verdict (Steps 8-9).

It is a scaffold, not the experiment: models are fakes with a fixed predictor, and the numbers prove the wiring only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse
from drive_checks import definition_nli

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests"))

from lockworld import build_lock_ready_repo

from roadleak import paths
from roadleak.analysis.pairs import order_certain_pairs
from roadleak.analysis.stats import (
    bootstrap,
    interval,
    response_by_method,
    sign_p_value,
)
from roadleak.analysis.verdict import Interval, VerdictInput, verdict
from roadleak.attribution.model_free import shortcut_first_map
from roadleak.checks.step1 import Reference, run_checks
from roadleak.exposure import exposure_ks
from roadleak.pilot import summary_range_ks


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("end-to-end", out)
    world = build_lock_ready_repo(out / "scratch" / "e2e", n_pairs=4, step7=True)
    r.check("steps 0-7 completed: manifest, tags, lock, sealed actual scores",
            (world.repo / "out" / "run-001" / paths.LOCK).exists()
            and (world.reg.dir / paths.ACTUAL_MANIFEST).exists()
            and world.git("tag").split().count("delta-lock") == 1,
            "prereg-v1, prereg-v2, delta-lock")

    # Step 1: instrument checks on the run's own pairs.
    run = world.reg
    report = run_checks(run, list(world.pairs), [np.arange(60)] * len(world.pairs),
                        reference=Reference.independent(definition_nli))
    r.check("step 1 wrote the identity and the independent comparison", "impl_compare" in report)

    # Step 2: exposure geometry and rule.
    ks = (5, 10, 14, 20)
    exposure = exposure_ks(world.pairs, {"shortcut_first": shortcut_first_map(world.descriptor)}, ks,
                           sigma=world.spec.sigma, min_ratio=1.0, tie_seed=world.spec.tie_seed)
    r.check("step 2 marks exposure k with the prereg rule", any(exposure["shortcut_first"].values()), str(len(ks)))

    # Step 3: pilot values from the counterfactual scores this run already has.
    from roadleak.scoring.collect import collect

    cf = collect(world.reg, models=world.models, pairs=world.pairs, rankings=world.rankings,
                 imputations=[__import__("roadleak.imputation", fromlist=["CounterfactualImputation"]).CounterfactualImputation()],
                 noise_seeds=[world.seeds[0]], spec=world.spec)
    names = [m.name for m in world.rankings]
    exposure_by_method = {n: {k: k in ks for k in (5, 10, 14, 20, 40)} for n in names}
    pilot_ks = summary_range_ks(cf, exposure_by_method, window=(0.0, 1.0), methods=names, min_methods=1)
    r.check("step 3 derives a summary range from counterfactual scores", isinstance(pilot_ks, tuple), f"{len(pilot_ks)} k")

    # Step 4: the gate rows the lock reads.
    r.check("step 4 wrote gate.json with the gate-passed models", (world.reg.dir / paths.GATE).exists())

    # Step 5: pairs.json from the same counterfactual scores.
    per_pair = cf.groupby(["pair_id", "ranking"])["p_correct"].mean().reset_index().rename(columns={"p_correct": "score"})
    pairs = order_certain_pairs(per_pair, names, n_boot=200, seed=0)
    expected = len(names) * (len(names) - 1) // 2
    r.check("step 5 built the method-pair table", len(pairs.pairs) == expected,
            f"{pairs.n_certain} certain, {pairs.n_uncertain} uncertain of {expected}")

    # Step 7 already ran inside the builder. Step 8 reads its shards from disk, so it never imports step7 code.
    actual_shards = sorted((world.reg.dir / paths.ACTUAL_DIR).rglob("*.parquet"))
    actual = pd.concat([pd.read_parquet(p) for p in actual_shards], ignore_index=True)
    both = pd.concat([cf[cf["noise_seed"] == world.seeds[0]], actual], ignore_index=True)
    r.check("step 7 scores are readable for step 8", not actual.empty and "actual-s1" in set(actual["imputation"]))

    # 4절: the response that the verdict reads is the one at leaked part scale 1
    responses = response_by_method(both, methods=names, summary_ks=[20, 40],
                                   exposure={m: [20, 40] for m in names}, actual_label="actual-s1")
    draws = {m: bootstrap(v, n_boot=200, seed=0) for m, v in responses.items()}
    rows = {m: Interval(float(np.mean(d)), interval(d, 0.10), sign_p_value(d)) for m, d in draws.items()}
    r.check("step 8 computes a response interval per method", set(rows) == set(names))

    # the scaffold's toy pair table has no certain pairs, so the design gate is relaxed to 0 here on purpose
    data = VerdictInput(summary_range_ks=[20, 40], min_summary_range_ks=1, gate_ok=True,
                        n_certain_pairs=pairs.n_certain, min_certain_pairs=0, equivalence_bound=0.03,
                        responses=rows, order_margins={}, reversed_pairs=[], monotone=True,
                        placebo_flat=True, negative_control_flat=True)
    row, reason = verdict(data)
    r.check("step 9 returns a verdict row with its reason", row in (3, 4, 5) and isinstance(reason, str),
            f"row {row}: {reason[:60]}")
    (out / "end_to_end.json").write_text(json.dumps({"summary_ks": list(pilot_ks), "verdict_row": row,
                                                     "reason": reason, "n_certain": pairs.n_certain}, indent=2))
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
