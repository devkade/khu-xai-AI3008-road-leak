"""Run or evaluate the registered Step 3 pilots."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from roadleak import paths
from roadleak.attribution.methods import (
    attribution_maps,
    ig_completeness_gap,
    random_ranking,
)
from roadleak.imputation import CounterfactualImputation
from roadleak.provenance.gitio import git, show
from roadleak.provenance.record import recorded
from roadleak.provenance.run import Run
from roadleak.scoring.cells import _score_cell, shard_state
from roadleak.scoring.key import (
    AttributionMaps,
    Model,
    canon,
    cell_inputs,
    cell_key,
)
from roadleak.stats import road_score_by_photo
from roadleak.steps import step2_exposure, step4_models
from roadleak.steps.step1_checks import official_compare_done
from roadleak.steps.step2_exposure import exposure_ks
from roadleak.steps.step3_alpha import alpha_report, non_target_clean_accuracy
from roadleak.steps.step3_pilot import (
    PilotError,
    count_certain_pairs,
    decisions_from_pilot,
    pair_difference_intervals,
    require_summary_range,
    summary_range_ks,
    write_prereg_v2,
)
from roadleak.steps.step4_gate import gate_pairs, gate_value
from roadleak.steps.step5_pairs import coverage_by_method, method_pairs
from roadleak.training import (
    TrainConfig,
    _Deterministic,
    _normalize,
    network,
    predictor,
    trained_weights,
)
from roadleak.types import ModelRole, RoadSpec, load_image_pairs, sha_bytes

PILOT = ModelRole.PILOT
WINDOW = (0.1, 0.9)  # Step 3 applies the window in docs/experiment.md §5 before writing prereg-v2.
ATTR_BATCH = 16
PILOT_SCORES = "pilot/scores"
PILOT_MANIFEST = f"{PILOT_SCORES}/{paths.MANIFEST_NAME}"


def write_record(run, name: str, content: str) -> None:
    body = content.encode("utf-8")
    if run.exists(name):
        if run.read(name) != body:
            raise PilotError(f"{run.rel(name)} already records different results. Use a new run.")
    else:
        run.write_once(name, body)


def write_json(run, name: str, record: dict) -> None:
    write_record(run, name, json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")


def registered_inputs(repo: Path, name: str):
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) is None:
        raise PilotError("Run names use letters, digits, underscores and hyphens.")
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise PilotError("--repo must be the project repository root.")
    run_dir = repo / "out" / name
    if not run_dir.is_dir() or run_dir.resolve() != run_dir:
        raise PilotError(f"Prepare {run_dir} with Step 0 first.")
    run = Run(repo, name)
    reg = run.preregistered()
    v1 = reg.prereg_at(paths.PREREG_V1_TAG)
    manifest = reg.dataset_manifest()
    step0 = json.loads(run.read("step0.json"))
    if step0["dataset_manifest_sha256"] != manifest.sha256:
        raise PilotError("The registered dataset manifest does not match Step 0.")

    identity = json.loads(run.read(paths.IDENTITY))
    if not (
        0 <= identity["identity_gap"] < 1e-9
        and identity["zero_leak_gap"] == 0
        and 0 <= identity["reference_gap"] < 1e-6
        and official_compare_done(run)
    ):
        raise PilotError("Step 1 must pass the identity, zero-leak and official ROAD checks first.")

    exposure = json.loads(run.read(paths.EXPOSURE))
    inputs = exposure["inputs"]
    config = yaml.safe_load(show(repo, run.tag_ref(paths.PREREG_V1_TAG), paths.PREREG_FILE))
    planned_size = int(config["watermark_size"]["value"])
    expected = {
        "dataset_manifest_sha256": manifest.sha256,
        "planned_size": planned_size,
        "split": "validation",
        "target_class": int(v1["target_class"]),
        "sample_seed": int(v1["dataset"]["split_seed"]),
        "ks": list(v1["ks"]),
        "tie_seed": int(v1["tie_seed"]),
        "sigma": float(v1["sigma"]),
        "min_ratio": float(v1["exposure_min_ratio"]),
    }
    if any(inputs.get(key) != value for key, value in expected.items()):
        raise PilotError("Step 2 settings do not match the registered run. Check the exposure report.")
    if "code_sha256" in step0 and inputs.get("code_sha256") != step0["code_sha256"]:
        raise PilotError("Step 2 was recorded against a different code snapshot than Step 0.")
    checked = exposure["sizes"][str(planned_size)]
    descriptor = step4_models._shortcut(v1, planned_size, float(inputs["alpha"]))
    photo_ids = inputs["photo_ids"]
    if (
        checked["watermark"] != descriptor.as_json()
        or descriptor.alpha not in v1["alpha_candidates"]
        or len(set(photo_ids)) != step2_exposure.VALIDATION_PHOTOS
        or len(photo_ids) != step2_exposure.VALIDATION_PHOTOS
    ):
        raise PilotError(f"Step 2 must record the registered watermark and {step2_exposure.VALIDATION_PHOTOS} distinct validation photos.")
    n_exposed = checked["rankings"]["shortcut_first"]["n_exposure"]
    if "exposure" in exposure:
        canonical = {
            ranking: {str(k): int(k) in summary["exposure_ks"] for k in v1["ks"]}
            for ranking, summary in checked["rankings"].items()
        }
        flags = exposure["exposure"]
        if flags != canonical or any(type(on) is not bool for entries in flags.values() for on in entries.values()):
            raise PilotError("Step 2's per-k exposure flags differ from the saved ranking summary.")
        if n_exposed != sum(flags["shortcut_first"].values()):
            raise PilotError("Step 2's exposure count differs from its per-k flags.")
    if not exposure["planned_size_meets_minimum"] or n_exposed < step2_exposure.MIN_EXPOSURE_KS:
        # A layout run (scripts/slurm/layout_e2e.sbatch) may go on without the criterion; its README records the waiver.
        if os.environ.get("WAIVE_EXPOSURE") != "1":
            raise PilotError("Step 2 exposure criterion was not met. Review the fallback condition with the team.")
        print(f"== Step 2 exposure criterion not met ({n_exposed} shortcut-first k): WAIVE_EXPOSURE=1, going on", flush=True)
    return reg, v1, manifest, planned_size


def pilot_maps(blob, cfg, device, pairs, methods, v1):
    net = network(blob, device)
    x = _normalize(torch.as_tensor(np.stack([p.shortcut for p in pairs]), dtype=torch.float32, device=device), cfg)
    target = torch.tensor([p.label for p in pairs], device=device)
    ig = v1["integrated_gradients"]
    steps = int(ig["steps"])
    check_count = min(len(x), int(ig["check_photos"]))
    maximum = float(ig["completeness_median_max"])
    gap = None
    for candidate in dict.fromkeys((steps, int(ig["fallback_steps"]))):
        errors = ig_completeness_gap(
            net, x[:check_count], target[:check_count], steps=candidate, internal_batch_size=ATTR_BATCH,
        )
        valid = errors[np.isfinite(errors)]
        if valid.size and (median := float(np.median(valid))) <= maximum:
            steps, gap = candidate, median
            break
    if gap is None:
        raise PilotError("IG completeness did not pass at either registered step count.")

    def build(method):
        if method == "random":
            return random_ranking(len(pairs), x.shape[-2] * x.shape[-1], int(v1["tie_seed"]))
        layer = net.get_submodule(str(v1["grad_cam_layer"]))
        return np.concatenate([
            attribution_maps(
                net, x[start:start + ATTR_BATCH], target[start:start + ATTR_BATCH], method,
                layer=layer, ig_steps=steps, signed=v1["channel_sum"]["main"] == "signed",
                internal_batch_size=ATTR_BATCH,
                pair_ids=[p.id for p in pairs[start:start + ATTR_BATCH]], tie_seed=int(v1["tie_seed"]),
            )
            for start in range(0, len(x), ATTR_BATCH)
        ])

    rankings = []
    for method in methods:
        print(f"Step 3 attribution: {method}", flush=True)
        maps = AttributionMaps(method, build(method))
        regenerated = AttributionMaps(method, build(method))
        if regenerated.sha256 != maps.sha256:
            max_difference = float(np.max(np.abs(regenerated.maps - maps.maps)))
            raise PilotError(
                f"{method}: regenerated attribution hash differs on {device} "
                f"(max absolute difference {max_difference:.3e})."
            )
        rankings.append(maps)
    return rankings, {"steps": steps, "median_gap": gap, "check_photos": check_count}


def pilot_scores(run, model, pairs, rankings, spec, seed):
    # Keep pilot shards out of Step 5's counterfactual manifest.
    imputation = CounterfactualImputation()
    frames = []
    for maps in rankings:
        rel = f"{PILOT_SCORES}/{model.id}/{seed}-{maps.name}.parquet"
        inputs = cell_inputs(model, maps, pairs, spec, seed, imputation)
        if shard_state(run.dir / rel, inputs, len(pairs) * len(spec.ks)):
            frame = pd.read_parquet(run.dir / rel)
        else:
            print(f"Step 3 counterfactual scores: {maps.name}", flush=True)
            frame = _score_cell(model, pairs, maps, imputation, seed, spec)
            table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(
                {"inputs": canon(inputs), "key": cell_key(inputs)}
            )
            buf = io.BytesIO()
            pq.write_table(table, buf)
            run.write_once(rel, buf.getvalue())
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def pilot_manifest(run) -> dict:
    """The sha256 and row count of every pilot shard, keyed by its path under `pilot/scores/`.

    The shards are git-ignored, so git cannot witness them; this file is committed with the rest of Step 3 (DESIGN.md
    D1). Same shape as `scoring.collect.write_manifest`, keyed the same way, with the row count added.
    """
    base = run.dir / PILOT_SCORES
    shards = {}
    for path in sorted(base.rglob("*.parquet")):
        shards[str(path.relative_to(base))] = {
            "sha256": sha_bytes(path.read_bytes()),
            "rows": pq.read_metadata(path).num_rows,
        }
    if not shards:
        raise PilotError(f"{run.rel(PILOT_SCORES)} holds no shard to record")
    return {"shards": shards}


def label_alpha_rows(report: dict, jobs) -> dict:
    """Name the job behind each row of `pilot/alpha.json`: its model id and seed.

    `alpha_report` only knows the alpha table, so the ids are added here from the planned pilot jobs. A row that no
    planned job trains is an error: then the table and the checkpoints would disagree about what was measured.
    """
    owners = {None if job.shortcut is None else float(job.shortcut.alpha): job for job in jobs}
    if len(owners) != len(jobs):
        raise PilotError("two planned pilot jobs train the same alpha")
    for row in report["rows"]:
        key = None if row["alpha"] is None else float(row["alpha"])
        job = owners.get(key)
        if job is None:
            raise PilotError(f"pilot/alpha.json has a row for alpha {key!r}, which no planned pilot job trains")
        row["model_id"], row["seed"] = job.model_id, int(job.seed)
    return report


def finish_pilot(run, v1, size, alpha, rankings, pairs, descriptor, scores, spec):
    methods = [maps.name for maps in rankings]
    maps = {item.name: item.maps for item in rankings}
    exposed = exposure_ks(
        pairs, maps, spec.ks, sigma=spec.sigma, min_ratio=float(v1["exposure_min_ratio"]), tie_seed=spec.tie_seed,
    )
    summary = summary_range_ks(
        scores, exposed, window=WINDOW, methods=methods, min_methods=int(v1["min_methods"]),
    )
    coverage = coverage_by_method(maps, pairs, spec.ks, descriptor, tie_seed=spec.tie_seed)
    write_json(run, "pilot/exposure.json", {"exposure": exposed, "coverage": coverage, "summary_range_ks": summary})
    summary = require_summary_range(summary, int(v1["summary_min_ks"]))
    by_photo = road_score_by_photo(scores, summary_ks=summary, model_role=PILOT.value)
    average = by_photo.groupby("ranking")["score"].mean().to_dict()
    named_methods = [method for method in methods if method != "random"]
    intervals = pair_difference_intervals(
        by_photo, method_pairs(named_methods), n_boot=int(v1["bootstrap_draws"]), seed=int(v1["bootstrap_seed"]),
        alpha=float(v1["interval_alpha_difference"]),
    )
    n_certain = count_certain_pairs(intervals)
    write_json(run, "pilot/order.json", {
        "road_scores": average,
        "intervals": [{"methods": list(pair), **row} for pair, row in intervals.items()],
        "n_certain": n_certain,
    })
    decisions = decisions_from_pilot(
        scores=scores, exposure=exposed, window=WINDOW, methods=methods, intervals=intervals,
        alpha=alpha, watermark_size=size, min_methods=int(v1["min_methods"]),
        summary_min_ks=int(v1["summary_min_ks"]), road_scores=average,
    )
    write_record(run, "pilot/prereg-v2.yaml", write_prereg_v2(v1, decisions))
    print(f"Step 3 passed: alpha={alpha:g}, {len(summary)} summary k, N={n_certain}")
    print(f"Review {run.dir / 'pilot/prereg-v2.yaml'} before registering prereg-v2.")


def evaluate(args, run, v1, manifest, size, record):
    jobs = step4_models.plan(run, PILOT, pilot_watermark_size=size)
    cfg = TrainConfig.from_prereg(v1)
    blobs = {job.model_id: trained_weights(job, cfg, args.checkpoints) for job in jobs}
    run_args = step4_models.RunArgs(str(args.repo), args.run, str(args.checkpoints), str(args.data_dir), args.device)
    validation = step4_models._load_splits(run_args, run, v1)["validation"]
    records = validation.records()
    target = int(v1["target_class"])
    device = step4_models._resolve_device(args.device)
    reference = max((job.shortcut for job in jobs if job.shortcut is not None), key=lambda sc: sc.alpha)
    measurements = {}
    denominators = {}
    for job in jobs:
        descriptor = job.shortcut or reference
        pairs = load_image_pairs(records, manifest, descriptor)
        predict = predictor(blobs[job.model_id], cfg, device)
        role = ModelRole.NEGATIVE_CONTROL if job.shortcut is None else PILOT
        marked = gate_pairs(pairs, role, target, validation_ids=validation.ids)
        gate = gate_value(predict, marked, role, target, batch=cfg.batch_size)
        accuracy = non_target_clean_accuracy(predict, pairs, target, batch=cfg.batch_size)
        denominators[job.model_id] = {
            "role": "negative_control" if job.shortcut is None else "pilot",
            "gate_photos": len(marked),
            "accuracy_photos": sum(1 for pair in pairs if pair.label != target),
        }
        key = 0.0 if job.shortcut is None else descriptor.alpha
        measurements[key] = {
            "role": "negative_control" if job.shortcut is None else "pilot",
            "gate": gate,
            "clean_accuracy": accuracy,
        }
        print(f"{job.model_id}: gate={gate:.4f}, non-target clean accuracy={accuracy:.4f}", flush=True)
    record.facts["alpha_denominators"] = denominators

    report = label_alpha_rows(alpha_report(measurements, v1), jobs)
    report["negative_control_gate_test_alpha"] = reference.alpha
    report["checkpoint_sha256"] = {name: sha_bytes(blob) for name, blob in blobs.items()}
    write_json(run, "pilot/alpha.json", report)
    alpha = report["chosen_alpha"]
    if alpha is None:
        raise PilotError("No registered alpha passed. See pilot/alpha.json.")
    chosen = next(job for job in jobs if job.shortcut is not None and job.shortcut.alpha == alpha)
    blob = blobs[chosen.model_id]
    target_records = {pid: entry for pid, entry in records.items() if entry[0] == target}
    pairs = load_image_pairs(target_records, manifest, chosen.shortcut)
    for pair in pairs:
        manifest.require(pair)
    model = Model.from_checkpoint(chosen.model_id, PILOT, blob, lambda b: predictor(b, cfg, device))
    rankings, ig = pilot_maps(blob, cfg, device, pairs, v1["methods"], v1)
    write_json(run, "pilot/maps.json", {
        "model_id": model.id, "checkpoint_sha256": model.checkpoint_sha256, "ig": ig,
        "photo_ids": [pair.id for pair in pairs], "map_sha256": {item.name: item.sha256 for item in rankings},
    })
    spec = RoadSpec(tuple(v1["ks"]), float(v1["sigma"]), int(v1["tie_seed"]), batch=cfg.batch_size)
    record.facts["summary_range"] = {
        "noise_seed": int(v1["noise_seed_selection"]),
        "sigma": float(spec.sigma),
        "ks": [int(k) for k in spec.ks],
        "min_methods": int(v1["min_methods"]),
        "probability_window": [float(WINDOW[0]), float(WINDOW[1])],
        "validation_photos": len(records),
    }
    scores = pilot_scores(run, model, pairs, rankings, spec, int(v1["noise_seed_selection"]))
    write_json(run, PILOT_MANIFEST, pilot_manifest(run))
    finish_pilot(run, v1, size, alpha, rankings, pairs, chosen.shortcut, scores, spec)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--repo", type=Path, default=Path.cwd())
        cmd.add_argument("--run", required=True)
        cmd.add_argument("--checkpoints", type=Path, required=True)
        cmd.add_argument("--data-dir", "--data-root", type=Path, required=True)
        cmd.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
        if name == "train":
            cmd.add_argument("--seed", type=int, help="Train only this registered pilot seed.")
    args = parser.parse_args(argv)
    seed = getattr(args, "seed", None)
    label = f"step3-{args.command}" + (f"-seed{seed}" if seed is not None else "")
    return recorded(args.repo, args.run, label, argv, lambda record: _run(args, parser, record))


def _run(args, parser, record):
    try:
        run, v1, manifest, size = registered_inputs(args.repo.resolve(), args.run)
        if args.command == "train":
            existing_args = [
                "train", "--role", "pilot", "--repo", str(args.repo), "--run", args.run,
                "--data-root", str(args.data_dir), "--checkpoints", str(args.checkpoints),
                "--device", args.device, "--pilot-watermark-size", str(size),
            ]
            if args.seed is not None:
                existing_args.extend(("--seed", str(args.seed)))
            # The Step 4 trainer records under the nested label, so this Step 3 record is the one that keeps the facts.
            return step4_models.main(existing_args, record=record)
        # Attribution requires reproducible CUDA backward kernels. Enter before the first GPU forward pass.
        with _Deterministic():
            evaluate(args, run, v1, manifest, size, record)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f"Step 3 stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
