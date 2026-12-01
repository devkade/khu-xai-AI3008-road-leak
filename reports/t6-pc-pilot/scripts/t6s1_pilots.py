"""T6 stage 1 (reports/t6-pc-pilot/criteria.md): one alpha-0.3 pilot per pc, its gate, and the locked verdict.

    python t6s1_pilots.py --repo . --run t6-pc-pilot --data-root DATA --storage STORAGE --device cuda --out tables

Trains `pilot-201` (the ext-alpha03 pilot job) once per pc under STORAGE/pc<NN>/{checkpoints,logs,snapshots}, measures
the gate on the validation target-class photos from the finished weights, and writes `gates.json` and `verdict.json`.
Training resumes, so an interrupted job is submitted again unchanged. The rules below are the ones criteria.md locked.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from roadleak import paths
from roadleak.provenance.run import Run
from roadleak.steps import step4_gate, step4_models
from roadleak.steps.step3_alpha import non_target_clean_accuracy
from roadleak.training import TrainConfig, TrainJob, predictor, train, trained_weights
from roadleak.types import ModelRole, load_image_pairs, sha_bytes

PILOT_SEED = 201
SIZE, ALPHA = 12, 0.3
VERDICT_PCS = (0.6, 0.7, 0.8, 0.9)
CHECK_PC = 0.5
KNOWN = {0.5: 0.226, 1.0: 1.0}  # run/ext-alpha03-pc50 and run/ext-alpha03, out/<run>/pilot/alpha.json, pilot-201
CHECK_TOLERANCE = 0.05


def verdict(gates: dict[float, float], threshold: float) -> dict:
    g = [gates[pc] for pc in VERDICT_PCS]
    broken = [[a, b] for a, b, lo, hi in zip(VERDICT_PCS[:-1], VERDICT_PCS[1:], g[:-1], g[1:], strict=True) if lo > hi]
    extended = [KNOWN[0.5], *g, KNOWN[1.0]]
    ext_pcs = (0.5, *VERDICT_PCS, 1.0)
    ext_broken = [[a, b] for a, b, lo, hi in zip(ext_pcs[:-1], ext_pcs[1:], extended[:-1], extended[1:], strict=True) if lo > hi]
    passing = [pc for pc in VERDICT_PCS if gates[pc] >= threshold]
    return {
        "gate_threshold": threshold,
        "gates": {str(pc): gates[pc] for pc in VERDICT_PCS},
        "monotone": not broken,
        "decreasing_pairs": broken,
        "extended_monotone": not ext_broken,
        "extended_decreasing_pairs": ext_broken,
        "selected_pc": min(passing) if passing else None,
        "any_at_or_above_threshold": sorted(passing),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--run", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    reg = Run(args.repo, args.run).preregistered()
    v1 = reg.prereg_at(paths.PREREG_V1_TAG)
    run_args = step4_models.RunArgs(str(args.repo), args.run, str(args.storage), str(args.data_root), args.device)
    splits = step4_models._load_splits(run_args, reg, v1)
    validation = splits["validation"]
    target = int(v1["target_class"])
    device = step4_models._resolve_device(args.device)
    base = TrainConfig.from_prereg(v1)
    if base.pc != 1.0:
        raise SystemExit(f"prereg-v1 pc is {base.pc}; this script sets pc per model and expects the file's 1.0")
    shortcut = step4_models._shortcut(v1, size=SIZE, alpha=ALPHA)
    job = TrainJob(f"pilot-{PILOT_SEED}", ModelRole.PILOT, PILOT_SEED, shortcut)
    pairs = load_image_pairs(validation.records(), reg.dataset_manifest(), shortcut)
    marked = step4_gate.gate_pairs(pairs, ModelRole.PILOT, target, validation_ids=validation.ids)

    gates: dict[float, float] = {}
    rows = []
    for pc in (CHECK_PC, *VERDICT_PCS):
        cfg = dataclasses.replace(base, pc=pc)
        root = args.storage / f"pc{round(pc * 100)}"
        checkpoints = root / "checkpoints"
        dirs = step4_models.record_dirs(checkpoints)
        print(f"== pc {pc}: training {job.model_id} on {device}", flush=True)
        train(job, cfg, splits["train"].images, splits["train"].labels, checkpoints, device,
              keep_every=int(v1["checkpoint_keep_every"]), log_dir=dirs["logs"], snapshot_dir=dirs["snapshots"],
              evaluate=step4_models.training_evaluator(validation, target, (ModelRole.PILOT, marked)))
        blob = trained_weights(job, cfg, checkpoints)
        predict = predictor(blob, cfg, device)
        gate = step4_gate.gate_value(predict, marked, ModelRole.PILOT, target, batch=cfg.batch_size)
        accuracy = non_target_clean_accuracy(predict, pairs, target, batch=cfg.batch_size)
        gates[pc] = gate
        rows.append({"pc": pc, "gate": gate, "gate_photos": len(marked), "clean_accuracy_non_target": accuracy,
                     "weights_sha256": sha_bytes(blob), "role_in_verdict": pc in VERDICT_PCS})
        print(f"== pc {pc}: gate {gate:.4f}, non-target clean accuracy {accuracy:.4f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    result = verdict(gates, float(v1["gate_main_min"]))
    check = {"pc": CHECK_PC, "gate": gates[CHECK_PC], "known_gate": KNOWN[CHECK_PC], "tolerance": CHECK_TOLERANCE,
             "same_quantity": abs(gates[CHECK_PC] - KNOWN[CHECK_PC]) <= CHECK_TOLERANCE}
    (args.out / "gates.json").write_text(json.dumps({"rows": rows, "pipeline_check": check}, indent=2) + "\n")
    (args.out / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"verdict": result, "pipeline_check": check}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
