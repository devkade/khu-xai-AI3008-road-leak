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

from entrypoint_world import (
    RUN,
    early_args,
    early_repo,
    synthetic_inputs,
    tag_early_run,
)
from lockworld import build_lock_ready_repo

from roadleak import paths
from roadleak.attribution.model_free import shortcut_first_map
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.scoring.collect import actual_labels
from roadleak.stats import (
    Levels,
    StatsError,
    bootstrap,
    counterfactual_direction,
    interval,
    is_monotone,
    is_negative_control_flat,
    is_placebo_flat,
    order_margin_by_pair,
    per_photo,
    response_by_method,
    reversed_pairs,
    road_score_by_photo,
    sign_p_value,
)
from roadleak.steps import step0_prepare, step1_run, step2_run
from roadleak.steps.step2_exposure import exposure_ks
from roadleak.steps.step3_pilot import summary_range_ks
from roadleak.steps.step4_gate import passes
from roadleak.steps.step5_pairs import order_certain_pairs
from roadleak.steps.step9_verdict import Interval, VerdictInput, verdict
from roadleak.types import ModelRole


def drive_early_cli(root: Path, report: Report) -> None:
    """Exercise Steps 0-2 via CLI with the real split and exposure code and offline fixtures."""
    repo = early_repo(root)
    args = early_args(repo)
    with synthetic_inputs(root, definition_nli) as ref:
        for entry, extra in ((step0_prepare, []), (step1_run, ["--reference", str(ref)]), (step2_run, [])):
            if entry.main([*args, *extra]) != 0:
                raise RuntimeError(f"Synthetic CLI run failed at {entry.__name__}")

        run = repo / "out" / RUN
        record = json.loads((run / paths.EXPOSURE).read_bytes())
        flags = {name: {int(k): on for k, on in row.items()} for name, row in record["exposure"].items()}
        descriptor = record["sizes"]["12"]["rankings"]["shortcut_first"]
        planned = sorted(k for k, on in flags["shortcut_first"].items() if on)
        report.check("steps 0-2 ran through the CLI against offline fixtures",
                     (run / paths.DATASET_MANIFEST).exists() and (run / paths.IMPL_COMPARE).exists()
                     and record["planned_size_meets_minimum"] and planned == descriptor["exposure_ks"],
                     f"{len(planned)} exposure k")
        scores = pd.DataFrame({"ranking": "shortcut_first", "k": sorted(flags["shortcut_first"]), "p_correct": 0.5})
        summary = summary_range_ks(scores, flags, window=(0.1, 0.9), methods=["shortcut_first"], min_methods=1)
        report.check("step 3 can consume the step 2 exposure map", summary == tuple(planned), f"{len(summary)} k")
        tag_early_run(repo)
        report.check("the same early CLI commands work after recording prereg-v1",
                     all(entry.main([*args, *extra]) == 0 for entry, extra in (
                         (step0_prepare, []), (step1_run, ["--reference", str(ref)]), (step2_run, []),
                     )))


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("end-to-end", out)
    drive_early_cli(out / "scratch" / "cli", r)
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
    prereg1 = world.reg.prereg_at(paths.PREREG_V1_TAG)
    n_boot = int(prereg1["bootstrap_draws"])
    alpha_eq, alpha_diff = float(prereg1["interval_alpha_equivalence"]), float(prereg1["interval_alpha_difference"])

    # The downstream fixture has its own scored photos and k grid.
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

    # Step 4: the gate rows the lock reads, counted against the prereg thresholds.
    prereg = world.reg.prereg_at(paths.PREREG_V2_TAG)
    gate_rows = json.loads((world.reg.dir / paths.GATE).read_text())
    n_pass = {role: sum(passes(ModelRole(g["role"]), g["gate"], prereg) for g in gate_rows if g["role"] == role.value)
              for role in (ModelRole.MAIN, ModelRole.NEGATIVE_CONTROL)}

    def enough(counts):
        return (counts[ModelRole.MAIN] >= int(prereg["min_main_pass"])
                and counts[ModelRole.NEGATIVE_CONTROL] >= int(prereg["min_negative_control_pass"]))

    gate_ok = enough(n_pass)
    r.check("step 4 gate.json passes enough main and negative control models", gate_ok, str(n_pass))
    r.check("step 4 counts both roles: no passing negative control, or no passing main model, is not enough",
            not enough({**n_pass, ModelRole.NEGATIVE_CONTROL: 0}) and not enough({**n_pass, ModelRole.MAIN: 0}))

    # Step 5: pairs.json from the same counterfactual scores.
    per_pair = road_score_by_photo(cf, summary_ks=pilot_ks)  # the ROAD score is the accuracy over the summary range
    pairs = order_certain_pairs(per_pair, names, n_boot=n_boot, seed=0)
    expected = len(names) * (len(names) - 1) // 2
    r.check("step 5 built the method-pair table", len(pairs.pairs) == expected,
            f"{pairs.n_certain} certain, {pairs.n_uncertain} uncertain of {expected}")

    # Step 7 already ran inside the builder. Step 8 reads its shards from disk, so it never imports step7 code.
    actual_shards = sorted((world.reg.dir / paths.ACTUAL_DIR).rglob("*.parquet"))
    actual = pd.concat([pd.read_parquet(p) for p in actual_shards], ignore_index=True)
    labels = actual_labels(world.reg)  # the roles come from the manifest, so no label is spelled in this step
    one_label, half_label = labels.by_scale[max(labels.by_scale)], labels.by_scale[min(labels.by_scale)]
    r.check("step 7 scores are readable for step 8, with their roles in the manifest",
            not actual.empty and {one_label, half_label, labels.leak_control} <= set(actual["imputation"])
            and sorted(labels.by_scale) == sorted(float(x) for x in prereg["leaked_part_scales"]),
            str({"by_scale": dict(labels.by_scale), "leak_control": labels.leak_control}))

    # 4절: the main-condition response at leaked part scale 1, paired per model, seed and photo, bootstrapped by model.
    exposure_k = {m: [k for k, on in exposure[m].items() if on] for m in methods}
    both = pd.concat([cf, actual], ignore_index=True)
    responses = response_by_method(both, methods=methods, summary_ks=pilot_ks, exposure=exposure_k,
                                   actual_label=one_label)  # model_role defaults to "main"
    main_ids = {m.id for m in world.models if m.role.value == "main"}
    expected_rows = len(main_ids) * len(world.pairs) * len(set(pilot_ks) & set(exposure_k["shortcut_first"]))
    r.check("step 8 pairs counterfactual and actual for the main models only, per seed and photo",
            all(set(f["model_id"]) == main_ids and len(f) == expected_rows for f in responses.values()),
            str({m: len(f) for m, f in responses.items()}))
    wide_range = response_by_method(both, methods=methods, summary_ks=world.spec.ks, exposure=exposure_k,
                                    actual_label=one_label)
    r.check("step 8 keeps only the exposure k of step 2 even when the summary range is wider",
            all(set(f["k"]) == set(exposure_k[m]) and set(exposure_k[m]) < set(world.spec.ks)
                for m, f in wide_range.items()), str({m: sorted(set(f["k"])) for m, f in wide_range.items()}))
    boots = {}
    for m, frame in responses.items():
        values, models, pair_ids = per_photo(frame, "response")
        boots[m] = bootstrap(values, n_boot=n_boot, seed=0, clusters=models, pair_ids=pair_ids)
    rows = {m: Interval(float(np.mean(d)), interval(d, alpha_eq), interval(d, alpha_diff), sign_p_value(d))
            for m, d in boots.items()}
    r.check("step 8 computes a response interval per method", set(rows) == set(methods))
    r.check("step 8 draws the prereg number of bootstrap samples and keeps the 90% inside the 95% interval",
            all(len(d) == n_boot for d in boots.values())
            and all(iv.ci95[0] < iv.ci90[0] < iv.ci90[1] < iv.ci95[1] for iv in rows.values()))
    values, models, pair_ids = per_photo(responses["shortcut_first"], "response")
    r.check("step 8 draws the models too: the draws differ from a draw of photos alone",
            not np.array_equal(boots["shortcut_first"], bootstrap(values, n_boot=n_boot, seed=0)) and len(set(models)) == 2)

    # The three conditions of row 1, computed from the saved scores of scale 0.5, scale 1, the leak control and the
    # negative control model. The leak control and scale labels are the ones Step 7 stores.
    levels = Levels(n_boot=n_boot, alpha_equivalence=alpha_eq, alpha_difference=alpha_diff, bound=bound)
    kw = {"methods": methods, "summary_ks": pilot_ks, "exposure": exposure_k}
    half = response_by_method(both, actual_label=half_label, **kw)
    control = response_by_method(both, actual_label=labels.leak_control, **kw)
    conditions = {"monotone": is_monotone(half, responses, levels, methods=methods),
                  "placebo_flat": is_placebo_flat(responses, control, levels, methods=methods)}
    r.check("step 8 computes the monotone and leak control conditions from the saved scores",
            conditions == {"monotone": False, "placebo_flat": False}, str(conditions))
    r.check("step 8 reads a different imputation for the leak control than for the leaked part",
            not np.allclose(control["shortcut_first"]["response"].to_numpy(),
                            responses["shortcut_first"]["response"].to_numpy()))

    # The negative control condition needs a model-level interval. The scaffold has one negative control model, so
    # the function must refuse instead of returning a number; the real run has four.
    nc_half = response_by_method(both, actual_label=half_label, model_role="negative_control", **kw)
    nc_one = response_by_method(both, actual_label=one_label, model_role="negative_control", **kw)
    try:
        is_negative_control_flat(nc_half, nc_one, levels, methods=methods)
        refused = False
    except StatsError:
        refused = True
    r.check("step 8 refuses the negative control condition with one model", refused)
    conditions["negative_control_flat"] = True  # stands in for the four models of the real run

    # Step 5's pair table: only its order-certain pairs go to the verdict. The scaffold's one pair is uncertain, so
    # the margin of that pair is computed to check the wiring and left out of the judgement. Rows 1 and 2 use a
    # clearly named synthetic pair.
    certain = [f"{p['a']}|{p['b']}" for p in pairs.pairs if p["certain"]]
    pair_names = [(p["a"], p["b"]) for p in pairs.pairs]
    signs = counterfactual_direction(both, pairs=pair_names, summary_ks=pilot_ks)
    margins = order_margin_by_pair(both, pairs=pair_names, summary_ks=pilot_ks, signs=signs, actual_label=one_label)
    margin_draws = {}
    for name, frame in margins.items():
        values, models, pair_ids = per_photo(frame, "margin")
        margin_draws[name] = bootstrap(values, n_boot=n_boot, seed=0, clusters=models, pair_ids=pair_ids)
    r.check("step 8 computes the order margin of every step 5 pair with its counterfactual sign",
            set(margins) == {f"{a}|{b}" for a, b in pair_names} and all(v in (1, -1) for v in signs.values()))
    n_designed_pairs = 6  # 4절: Holm always counts the 6 pairs of 4 methods
    real_reversed = reversed_pairs({k: v for k, v in margin_draws.items() if k in certain},
                                   n_tests=n_designed_pairs, alpha=alpha_diff)
    synthetic_draws = {"synthetic|pair": np.random.default_rng(0).normal(-0.2, 0.01, n_boot)}
    synthetic = {k: Interval(float(d.mean()), interval(d, alpha_eq), interval(d, alpha_diff), sign_p_value(d))
                 for k, d in synthetic_draws.items()}
    fake_reversed = reversed_pairs(synthetic_draws, n_tests=n_designed_pairs, alpha=alpha_diff)
    r.check("step 8 finds the reversed pairs among the certain ones: none in the scaffold, one synthetic",
            real_reversed == [] and fake_reversed == ["synthetic|pair"])

    def decide(**kw):
        base = {"summary_range_ks": list(pilot_ks), "min_summary_range_ks": 1, "gate_ok": gate_ok,
                "min_certain_pairs": 0, "equivalence_bound": bound, "interval_alpha": alpha_diff, "methods": methods,
                "certain_pairs": certain, "responses": rows, "order_margins": {}, "reversed_pairs": [],
                **conditions}
        return verdict(VerdictInput(**{**base, **kw}))

    # the scaffold's pair table has no certain pairs, so the design gate is relaxed to 0 except in the check below.
    # The fake predictor reacts to the leaked corner, so the estimate is above zero. With two models the model draw
    # makes the 95% interval wide enough to reach below zero, so the table cannot call it a response: row 5.
    row, reason = decide()
    iv = rows["shortcut_first"]
    r.check("step 9: a positive estimate with a lower end below zero gives row 5",
            row == 5 and iv.estimate > 0 and iv.ci95[0] < 0,
            f"estimate {iv.estimate:.3f}, ci95 {iv.ci95[0]:.3f}..{iv.ci95[1]:.3f}")
    strong = {m: Interval(0.2, (0.1, 0.3), (0.1, 0.3), 0.0) for m in methods}
    r.check("step 9: a response above zero with Holm and no reversal gives row 4", decide(responses=strong)[0] == 4)
    only90 = {m: Interval(0.03, (0.01, 0.06), (-0.01, 0.07), 0.0) for m in methods}
    r.check("step 9: row 4 reads the 95% interval, not the 90% one", decide(responses=only90)[0] != 4)
    flat = {m: Interval(0.0, (-bound / 3, bound / 3), (-bound / 3, bound / 3), 0.9) for m in methods}
    r.check("step 9: a flat response gives row 3", decide(responses=flat)[0] == 3)
    row0, _ = decide(min_certain_pairs=len(certain) + 1)
    r.check("step 9: the design gate on gives row 0", row0 == 0)
    rev = {"certain_pairs": [*certain, "synthetic|pair"], "order_margins": synthetic, "reversed_pairs": fake_reversed}
    allow = {"monotone": True, "placebo_flat": True, "negative_control_flat": True}
    row1, _ = decide(**rev, **allow)
    row2, _ = decide(**rev, **{**allow, "monotone": False})
    r.check("step 9: the gate not passed gives row 0", decide(gate_ok=False)[0] == 0)
    r.check("step 9: a reversal gives row 1 with the controls and row 2 without", (row1, row2) == (1, 2))
    (out / "end_to_end.json").write_text(json.dumps({"summary_ks": list(pilot_ks), "verdict_row": row,
                                                     "reason": reason, "n_certain": pairs.n_certain}, indent=2))
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
