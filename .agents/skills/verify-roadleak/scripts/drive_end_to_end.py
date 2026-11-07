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
from roadleak.provenance.lock.read import DeltaLockValues

# Not a prereg value: 4절 fixes B = 5000, the drive uses fewer draws to stay fast.
N_BOOT = 200


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("end-to-end", out)
    world = build_lock_ready_repo(out / "scratch" / "e2e", n_pairs=4, step7=True,
                                 ks=(10, 14, 20))  # the corner shortcut is exposure at 10 and 14
    r.check("steps 0-7 completed: manifest, tags, lock, sealed actual scores",
            (world.repo / "out" / "run-001" / paths.LOCK).exists()
            and (world.reg.dir / paths.ACTUAL_MANIFEST).exists()
            and world.git("tag").split().count("delta-lock") == 1,
            "prereg-v1, prereg-v2, delta-lock")

    # Numbers come from where the real steps read them: prereg-v2 for the window, the delta-lock tag for the bound.
    window = tuple(float(x) for x in world.reg.prereg_at(paths.PREREG_V2_TAG)["probability_window"])
    bound = float(DeltaLockValues(world.clearance)["equivalence_bound"])

    # Step 1: instrument checks on the run's own pairs.
    run = world.reg
    report = run_checks(run, list(world.pairs), [np.arange(60)] * len(world.pairs),
                        reference=Reference.independent(definition_nli))
    r.check("step 1 wrote the identity and the independent comparison", "impl_compare" in report)

    # Step 2: exposure geometry and rule. random has no exposure rule, so the methods the verdict reads are these.
    ks = tuple(world.spec.ks)
    exposure = exposure_ks(world.pairs, {"shortcut_first": shortcut_first_map(world.descriptor)}, ks,
                           sigma=world.spec.sigma, min_ratio=1.0, tie_seed=world.spec.tie_seed)
    methods = list(exposure)
    r.check("step 2 marks exposure k with the prereg rule", any(exposure["shortcut_first"].values()), str(len(ks)))

    # Step 3: pilot values from the counterfactual scores this run already has.
    from roadleak.imputation import CounterfactualImputation
    from roadleak.scoring.collect import collect

    cf = collect(world.reg, models=world.models, pairs=world.pairs, rankings=world.rankings,
                 imputations=[CounterfactualImputation()], noise_seeds=[world.seeds[0]], spec=world.spec)
    names = [m.name for m in world.rankings]
    pilot_ks = summary_range_ks(cf, exposure, window=window, methods=methods, min_methods=1)
    r.check("step 3 derives a non-empty summary range from counterfactual scores",
            isinstance(pilot_ks, tuple) and len(pilot_ks) > 0, f"{len(pilot_ks)} k")

    # Step 4: the gate rows the lock reads.
    r.check("step 4 wrote gate.json with the gate-passed models", (world.reg.dir / paths.GATE).exists())

    # Step 5: pairs.json from the same counterfactual scores.
    per_pair = cf.groupby(["pair_id", "ranking"])["p_correct"].mean().reset_index().rename(columns={"p_correct": "score"})
    pairs = order_certain_pairs(per_pair, names, n_boot=N_BOOT, seed=0)
    expected = len(names) * (len(names) - 1) // 2
    r.check("step 5 built the method-pair table", len(pairs.pairs) == expected,
            f"{pairs.n_certain} certain, {pairs.n_uncertain} uncertain of {expected}")

    # Step 7 already ran inside the builder. Step 8 reads its shards from disk, so it never imports step7 code.
    actual_shards = sorted((world.reg.dir / paths.ACTUAL_DIR).rglob("*.parquet"))
    actual = pd.concat([pd.read_parquet(p) for p in actual_shards], ignore_index=True)
    r.check("step 7 scores are readable for step 8", not actual.empty and "actual-s1" in set(actual["imputation"]))

    # 4절: the main-condition response at leaked part scale 1, one noise seed on both sides, bootstrapped by model.
    seed = world.seeds[0]
    main_ids = sorted(set(actual.loc[actual["model_role"] == "main", "model_id"]))
    exposure_k = {m: [k for k, on in exposure[m].items() if on] for m in methods}
    draws, n_rows = {}, {m: 0 for m in methods}
    for m_idx, model_id in enumerate(main_ids):
        both = pd.concat([cf[(cf["noise_seed"] == seed) & (cf["model_id"] == model_id)],
                          actual[(actual["noise_seed"] == seed) & (actual["model_id"] == model_id)]], ignore_index=True)
        for m, v in response_by_method(both, methods=methods, summary_ks=pilot_ks, exposure=exposure_k,
                                       actual_label="actual-s1").items():
            draws.setdefault(m, []).append((np.full(v.shape, m_idx), v))
            n_rows[m] += v.size
    expected_rows = len(main_ids) * len(world.pairs) * len(set(pilot_ks) & set(exposure_k["shortcut_first"]))
    r.check("step 8 pairs counterfactual and actual per model, seed and photo",
            len(main_ids) == 2 and all(n == expected_rows for n in n_rows.values()), str(n_rows))
    boots = {m: bootstrap(np.concatenate([v for _, v in parts]), n_boot=N_BOOT, seed=0,
                          clusters=np.concatenate([c for c, _ in parts])) for m, parts in draws.items()}
    rows = {m: Interval(float(np.mean(d)), interval(d, 0.10), interval(d), sign_p_value(d)) for m, d in boots.items()}
    r.check("step 8 computes a response interval per method", set(rows) == set(methods))

    def decide(**kw):
        base = {"summary_range_ks": list(pilot_ks), "min_summary_range_ks": 1, "gate_ok": True,
                "n_certain_pairs": pairs.n_certain, "min_certain_pairs": 0, "equivalence_bound": bound,
                "responses": rows, "order_margins": {}, "reversed_pairs": [], "monotone": True,
                "placebo_flat": True, "negative_control_flat": True}
        return verdict(VerdictInput(**{**base, **kw}))

    # the scaffold's pair table has no certain pairs, so the design gate is relaxed to 0 except in the check below.
    # The fake predictor reacts to the leaked corner, so the measured response is above zero: row 4, not row 3.
    row, reason = decide()
    iv = rows["shortcut_first"]
    r.check("step 9: the measured response (above zero, no reversal) gives row 4", row == 4 and iv.ci95[0] > 0,
            f"estimate {iv.estimate:.3f}, ci95 {iv.ci95[0]:.3f}..{iv.ci95[1]:.3f}")
    flat = {m: Interval(0.0, (-bound / 3, bound / 3), (-bound / 3, bound / 3), 0.9) for m in methods}
    r.check("step 9: a flat response gives row 3", decide(responses=flat)[0] == 3)
    row0, _ = decide(min_certain_pairs=pairs.n_certain + 1)
    r.check("step 9: the design gate on gives row 0", row0 == 0)
    row1, _ = decide(reversed_pairs=["a|b"])
    row2, _ = decide(reversed_pairs=["a|b"], monotone=False)
    r.check("step 9: a reversal gives row 1 with the controls and row 2 without", (row1, row2) == (1, 2))
    (out / "end_to_end.json").write_text(json.dumps({"summary_ks": list(pilot_ks), "verdict_row": row,
                                                     "reason": reason, "n_certain": pairs.n_certain}, indent=2))
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
