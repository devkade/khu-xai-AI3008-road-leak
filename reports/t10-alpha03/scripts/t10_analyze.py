"""T10 judgement: new method pairs, and the control that the four old methods are unchanged.

Counts and control are computed as written in reports/<run>/criteria.md:
  * pairs, order-certain pairs and reversed pairs (Step 9's Holm over all pairs) split into new pairs
    (at least one new method) and old pairs, from out/<run>/analysis/{verdict,summary}.json;
  * control: per-model per-method map sha256 equals the reference run's, and the old methods' mean ROAD
    accuracy (counterfactual fill and actual fill at scale 1) over the reference run's summary range
    equals the reference summary.json. The mean is recomputed from this run's score shards, so the script
    needs the run's clone (--repo) and the reference run's committed files (--ref-dir, a directory holding
    out/<ref-run>/{maps,analysis} as committed on its run branch).

    t10_analyze.py --repo <clone> --run <run> --ref-dir <dir> --ref-run <ref-run> --out <json>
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
from roadleak.scoring.collect import actual_labels
from roadleak.steps.step6_run import registered_run

OLD = ("grad_cam", "guided_backprop", "integrated_gradients", "saliency")


def pair_name(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def counts(verdict: dict, methods: list[str]) -> dict:
    inputs = verdict["verdict_inputs"]
    new_methods = [m for m in methods if m not in OLD]
    all_pairs = [pair_name(a, b) for i, a in enumerate(sorted(methods)) for b in sorted(methods)[i + 1:]]
    is_new = lambda p: any(m in new_methods for m in p.split("|"))
    certain = [pair_name(*p.split("|")) for p in inputs["certain_pairs"]]
    reversed_ = [pair_name(*p.split("|")) for p in inputs["reversed_pairs"]]
    return {
        "methods": sorted(methods), "new_methods": new_methods, "verdict_row": verdict["row"],
        "pairs_total": len(all_pairs), "pairs_new": sum(is_new(p) for p in all_pairs),
        "certain_new": sorted(p for p in certain if is_new(p)),
        "reversed_new": sorted(p for p in reversed_ if is_new(p)),
        "certain_old": sorted(p for p in certain if not is_new(p)),
        "reversed_old": sorted(p for p in reversed_ if not is_new(p)),
        "holm_family_size": inputs.get("holm_family_size", verdict.get("locked_rules", {}).get("holm_family_size")),
    }


def reading(c: dict) -> str:
    if c["verdict_row"] == 0:
        return "판정 불가(판정표 0행)"
    if c["reversed_new"]:
        return "새 쌍에서 뒤집힘 (\"한 쌍뿐\"이 풀림)"
    if len(c["certain_new"]) >= 3:
        return "뒤집힘 0, 확실한 새 쌍 3개 이상 (GC–IG, Grad-CAM 4×4로 좁힘)"
    return "판정 불가(확실한 새 쌍 2개 이하)"


def sha_control(run_dir: Path, ref_maps: Path) -> dict:
    mismatches, checked, not_in_reference = [], 0, 0
    for ref_file in sorted(ref_maps.glob("*.json")):
        if ref_file.name == "report.json":
            continue
        mine = run_dir / "maps" / ref_file.name
        if not mine.exists():
            mismatches.append({"model": ref_file.stem, "reason": "missing in run"})
            continue
        a = json.loads(ref_file.read_text(encoding="utf-8"))["inputs"]["map_sha256"]
        b = json.loads(mine.read_text(encoding="utf-8"))["inputs"]["map_sha256"]
        for m in OLD:
            if a.get(m) is None:
                not_in_reference += 1
                continue
            checked += 1
            if a.get(m) != b.get(m):
                mismatches.append({"model": ref_file.stem, "method": m, "reference": a.get(m), "run": b.get(m)})
    return {"checked": checked, "not_in_reference": not_in_reference, "mismatches": mismatches,
            "equal": checked > 0 and not mismatches}


def mean_control(run, ref_summary: dict, ids: list[str], seeds: list[int], label_one: str) -> dict:
    ks = sorted(int(k) for k in ref_summary["summary_range_ks"])
    out = {"ks": ks, "rows": {}, "max_abs_gap": 0.0}
    for condition, (kind, label) in {"counterfactual": ("counterfactual", "counterfactual"),
                                      "actual-s1": ("actual", label_one)}.items():
        ref = ref_summary["by_role"]["main"][condition]["road_accuracy"]
        for method in OLD:
            vals = []
            for model_id in ids:
                for seed in seeds:
                    frame = pd.read_parquet(run.dir / paths.shard(kind, model_id, seed, method, label),
                                            columns=["pair_id", "ranking", "k", "correct"])
                    rows = frame[frame["k"].isin(ks)]
                    vals.append(rows.groupby("pair_id")["correct"].mean().astype(np.float64).to_numpy())
            mine = float(np.mean(np.concatenate(vals)))
            gap = abs(mine - float(ref[method]["estimate"]))
            out["rows"][f"{condition}/{method}"] = {"run": mine, "reference": float(ref[method]["estimate"]), "gap": gap}
            out["max_abs_gap"] = max(out["max_abs_gap"], gap)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--run", "--ref-dir", "--ref-run", "--out"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    run = registered_run(Path(args.repo), args.run)
    run_dir = Path(args.repo) / "out" / args.run
    verdict = json.loads((run_dir / "analysis" / "verdict.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "analysis" / "summary.json").read_text(encoding="utf-8"))
    methods = list(verdict["verdict_inputs"]["methods"])
    c = counts(verdict, methods)
    c["reading"] = reading(c)
    ref_root = Path(args.ref_dir) / "out" / args.ref_run
    ref_summary = json.loads((ref_root / "analysis" / "summary.json").read_text(encoding="utf-8"))
    control = {"map_sha256": sha_control(run_dir, ref_root / "maps")}
    clearance = verify_delta_lock(run, require_push=False)
    lock = clearance.lock
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    ids = [m.id for m in lock.gate_passed_models if m.role == "main"]
    seeds = [int(s) for s in v1["noise_seeds_measure"]]
    control["mean_road_accuracy"] = mean_control(run, ref_summary, ids, seeds, actual_labels(run).by_scale[1.0])
    out = {"run": args.run, "reference": args.ref_run, "counts": c, "control": control,
           "summary_range_ks": summary["summary_range_ks"], "reference_summary_range_ks": ref_summary["summary_range_ks"],
           "delta_lock_ok": DeltaLockValues(clearance) is not None}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(c["reading"], "| certain new:", c["certain_new"], "| reversed new:", c["reversed_new"])
    print("map sha256 equal:", control["map_sha256"]["equal"], "| max |gap| mean ROAD:",
          control["mean_road_accuracy"]["max_abs_gap"])


if __name__ == "__main__":
    main()
