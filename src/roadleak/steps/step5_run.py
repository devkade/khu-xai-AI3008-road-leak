"""Score the gate-passed models with counterfactual ROAD and record the reference order."""

from __future__ import annotations

import argparse
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from roadleak import paths
from roadleak.attribution.methods import (
    attribution_maps,
    random_ranking,
)
from roadleak.attribution.model_free import (
    shortcut_first_map,
    watermark_lattice_first_map,
    watermark_rows_first_map,
)
from roadleak.imputation import CounterfactualImputation
from roadleak.provenance.gitio import (
    git,
    git_ok,
    show,
)
from roadleak.provenance.lock.write import _committed, select_gate_passed
from roadleak.provenance.record import recorded
from roadleak.provenance.run import Run
from roadleak.scoring.cells import score_cells, shard_rel
from roadleak.scoring.collect import verify_manifest, write_manifest
from roadleak.scoring.key import AttributionMaps, Model
from roadleak.stats import road_score_by_photo
from roadleak.steps import step4_models, step5_pairs
from roadleak.steps.step2_exposure import exposure_flags, mean_leak_to_noise
from roadleak.steps.step3_pilot import summary_range_ks
from roadleak.training import (
    TrainConfig,
    _Deterministic,
    _normalize,
    network,
    predictor,
    trained_weights,
)
from roadleak.types import (
    ModelRole,
    RoadSpec,
    ShortcutDescriptor,
    image_pairs_sha256,
    load_image_pairs,
    sha_bytes,
)

RANDOM = "random"
SHORTCUT = "shortcut_first"
LATTICE = "watermark_lattice_first"
ROWS = "watermark_rows_first"
ATTR_BATCH = 16
PILOT_MAPS = "pilot/maps.json"
# The two outcomes of the map regeneration check, as the Step 5 record reports them.
CHECKED = "checked"
SKIPPED_EXISTING_NPZ = "skipped_existing_npz"


@dataclass(frozen=True)
class ControlRanking:
    """A ranking Step 5 builds without a model and scores like a method (docs/experiment.md 3.1 Step 5, 4절).

    `build(descriptor, photos, height, width, tie_seed)` returns one map per photo. `roles` are the model roles that
    score it, on the measurement noise seeds. `selection_seed`: a main model also scores it on the selection seed and
    it enters Step 5's ROAD scores, as the explanation methods do. No control ranking enters `methods`, `pairs.json`,
    the response, the Holm families or Step 8's condition checks; Step 7 scores each one with every imputation.
    """

    build: Callable[[ShortcutDescriptor, int, int, int, int], np.ndarray]
    roles: frozenset[ModelRole]
    selection_seed: bool


def _same_for_every_photo(model_free):
    def build(descriptor, photos, height, width, _tie_seed):
        flat = model_free(descriptor, height, width)
        return np.broadcast_to(flat, (photos, flat.size))
    return build


_BOTH_ROLES = frozenset({ModelRole.MAIN, ModelRole.NEGATIVE_CONTROL})
_MAIN_ONLY = frozenset({ModelRole.MAIN})
# Every control ranking, in the order Step 5 stores them. The positive-control pair is read from
# `positive_control_rankings` in the prereg; both of its names must be main-model rankings here.
CONTROL_RANKINGS: dict[str, ControlRanking] = {
    RANDOM: ControlRanking(lambda _descriptor, photos, height, width, tie_seed:
                           random_ranking(photos, height * width, tie_seed), _BOTH_ROLES, selection_seed=True),
    SHORTCUT: ControlRanking(_same_for_every_photo(shortcut_first_map), _BOTH_ROLES, selection_seed=False),
    LATTICE: ControlRanking(_same_for_every_photo(watermark_lattice_first_map), _MAIN_ONLY, selection_seed=False),
    ROWS: ControlRanking(_same_for_every_photo(watermark_rows_first_map), _MAIN_ONLY, selection_seed=False),
}


def control_rankings(role: ModelRole) -> tuple[str, ...]:
    """The control rankings a model of `role` scores, in table order."""
    return tuple(name for name, entry in CONTROL_RANKINGS.items() if role in entry.roles)


def scored_with_selection_seed(name: str) -> bool:
    """Whether a main model scores `name` on the selection seed: every method, and the controls the table marks."""
    return name not in CONTROL_RANKINGS or CONTROL_RANKINGS[name].selection_seed


class Step5Error(RuntimeError):
    pass


def report_once(run, name, report):
    body = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if not run.exists(name):
        run.write_once(name, body)
    elif run.read(name) != body:
        raise Step5Error(f"{run.rel(name)} already records different results. Use a new run.")


def ig_steps_from_pilot(run, v1):
    tag = run.tag_ref(paths.PREREG_V2_TAG)
    rel = run.rel(PILOT_MAPS)
    body = run.read(PILOT_MAPS)
    if git_ok(run.repo, "cat-file", "-e", f"{tag}:{rel}") and show(run.repo, tag, rel) != body:
        raise Step5Error(f"{rel} differs from the evaluated pilot in {tag}.")
    steps = int(json.loads(body)["ig"]["steps"])
    ig = v1["integrated_gradients"]
    if steps not in (ig["steps"], ig["fallback_steps"]):
        raise Step5Error(f"The pilot's IG step count {steps} is not a registered candidate.")
    return steps


def generate_rankings(blob, cfg, device, pairs, names, ig_steps, v1):
    model = network(blob, device)
    layer = model.get_submodule(str(v1["grad_cam_layer"]))
    x = _normalize(torch.as_tensor(np.stack([pair.shortcut for pair in pairs]), dtype=torch.float32, device=device), cfg)
    target = torch.tensor([pair.label for pair in pairs], device=device)
    rankings = []
    for name in names:
        chunks = []
        for start in range(0, len(pairs), ATTR_BATCH):
            batch = slice(start, start + ATTR_BATCH)
            chunks.append(attribution_maps(
                model, x[batch], target[batch], name, layer=layer if name == "grad_cam" else None,
                ig_steps=ig_steps, signed=v1["channel_sum"]["main"] == "signed", internal_batch_size=ATTR_BATCH,
            ))
        rankings.append(AttributionMaps(name, np.concatenate(chunks)))
    return rankings


def load_rankings(run, model_id, *, expected_inputs=None):
    """Read the exact stored maps for a later Step 7 caller and verify their hashes."""
    with np.load(run.dir / "maps" / f"{model_id}.npz", allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        inputs = meta["inputs"]
        if expected_inputs is not None and inputs != expected_inputs:
            raise Step5Error(f"{model_id}: saved rankings have different inputs. Use a new run.")
        if inputs["model_id"] != model_id:
            raise Step5Error(f"{model_id}: map archive belongs to a different model.")
        rankings = [AttributionMaps(name, archive[name]) for name in inputs["rankings"]]
        if {item.name: item.sha256 for item in rankings} != meta["sha256"]:
            raise Step5Error(f"{model_id}: attribution archive hashes do not match.")
    return rankings


def planned_scoring_groups(role, ranking_names, selection_seed, measure_seeds):
    """The (noise seeds, ranking names) products Step 5 scores for one model.

    The main model also spends the selection seed on every ranking `scored_with_selection_seed` names. The record
    counts cells from this same plan, so an expectation cannot drift from what the loop scores.
    """
    groups = [(tuple(measure_seeds), list(ranking_names))]
    if role is ModelRole.MAIN:
        groups.append(((selection_seed,), [name for name in ranking_names if scored_with_selection_seed(name)]))
    return groups


def prepare_rankings(run, job, blob, cfg, device, pairs, names, controls, ig_steps, v1, common_inputs):
    rel = f"maps/{job.model_id}.npz"
    inputs = {
        **common_inputs,
        "model_id": job.model_id,
        "checkpoint_sha256": sha_bytes(blob),
        "rankings": [*names, *(item.name for item in controls)],
        "control_sha256": {item.name: item.sha256 for item in controls},
    }
    if run.exists(rel):
        return load_rankings(run, job.model_id, expected_inputs=inputs), SKIPPED_EXISTING_NPZ

    print(f"{job.model_id}: generating and verifying {len(names)} explanation maps", flush=True)
    rankings = generate_rankings(blob, cfg, device, pairs, names, ig_steps, v1) if names else []
    regenerated = generate_rankings(blob, cfg, device, pairs, names, ig_steps, v1) if names else []
    if [item.sha256 for item in rankings] != [item.sha256 for item in regenerated]:
        raise Step5Error(f"{job.model_id}: regenerated attribution hashes differ on {device}.")
    rankings.extend(controls)
    hashes = {item.name: item.sha256 for item in rankings}
    buf = io.BytesIO()
    np.savez(buf, metadata=json.dumps({"inputs": inputs, "sha256": hashes}),
             **{item.name: item.maps for item in rankings})
    run.write_once(rel, buf.getvalue())
    return rankings, CHECKED


def evaluate_model(run, model, model_rankings, pairs, spec, selection_seed, measure_seeds, imputation):
    maps_by_name = {item.name: item for item in model_rankings}
    scoring_groups = [(seeds, [maps_by_name[name] for name in names])
                      for seeds, names in planned_scoring_groups(model.role, list(maps_by_name),
                                                                 selection_seed, measure_seeds)]
    main = model.role is ModelRole.MAIN
    for seeds, maps in scoring_groups:
        print(f"{model.id}: counterfactual {len(maps)} rankings, noise seeds {list(seeds)}", flush=True)
        score_cells(run, model=model, pairs=pairs, rankings=maps, imputation=imputation,
                    noise_seeds=seeds, spec=spec)
    paths_by_seed = {
        (seed, item.name): shard_rel(imputation, model, seed, item.name)
        for seeds, maps in scoring_groups for seed in seeds for item in maps
    }
    if not main:
        return set(paths_by_seed.values()), None, None
    measurement_scores = pd.concat([
        pd.read_parquet(run.dir / rel)
        for (seed, name), rel in paths_by_seed.items() if seed != selection_seed and scored_with_selection_seed(name)
    ], ignore_index=True)
    selection_scores = pd.concat([
        pd.read_parquet(run.dir / rel, columns=["ranking", "k", "p_correct"])
        for (seed, _), rel in paths_by_seed.items() if seed == selection_seed
    ], ignore_index=True)
    probabilities = selection_scores.groupby(["ranking", "k"], as_index=False)["p_correct"].mean()
    return set(paths_by_seed.values()), measurement_scores, probabilities


def model_diagnostics(run, model, rankings, pairs, descriptor, spec, summary, minimum, control_ratios):
    rel = f"maps/{model.id}.json"
    inputs = {
        "map_sha256": {item.name: item.sha256 for item in rankings},
        "spec": spec.as_json(),
        "summary_ks": list(summary),
        "exposure_min_ratio": minimum,
    }
    if run.exists(rel):
        report = json.loads(run.read(rel))
        if report["inputs"] != inputs:
            raise Step5Error(f"{rel} has different diagnostic inputs. Use a new run.")
        for name, by_k in report["mean_leak_to_noise"].items():
            if name in CONTROL_RANKINGS:
                control_ratios.setdefault(name, {int(k): value for k, value in by_k.items()})
        return report

    maps = {item.name: item.maps for item in rankings}
    ratios = mean_leak_to_noise(pairs, {name: attrs for name, attrs in maps.items() if name not in control_ratios},
                                spec.ks, sigma=spec.sigma, tie_seed=spec.tie_seed)
    # A control ranking's maps are the same for every model, so its leak ratios are measured once.
    for name in [name for name in maps if name in CONTROL_RANKINGS]:
        if name not in control_ratios:
            control_ratios[name] = ratios[name]
        ratios[name] = control_ratios[name]
    coverage = step5_pairs.coverage_by_method(maps, pairs, summary, descriptor, tie_seed=spec.tie_seed)
    reference_coverage = {name: value for name, value in coverage.items()
                          if name not in CONTROL_RANKINGS or model.role is ModelRole.NEGATIVE_CONTROL}
    report = {
        "inputs": inputs,
        "coverage": coverage,
        "reference_order": list(step5_pairs.reference_order(reference_coverage)),
        "mean_leak_to_noise": ratios,
        "exposure_ks": {name: [k for k, yes in by_k.items() if yes]
                        for name, by_k in exposure_flags(ratios, minimum).items()},
    }
    report_once(run, rel, report)
    return json.loads(run.read(rel))


def finalise(run, v1, v2, model_reports, photo_scores, probabilities, expected_shards, summary, names):
    base = run.dir / paths.COUNTERFACTUAL_DIR
    found = {p.relative_to(run.dir).as_posix() for p in base.rglob("*.parquet")}
    if found != expected_shards:
        raise Step5Error(f"Counterfactual shards differ: missing={sorted(expected_shards - found)[:4]}, "
                         f"extra={sorted(found - expected_shards)[:4]}.")
    if run.exists(paths.COUNTERFACTUAL_MANIFEST):
        verify_manifest(run, "counterfactual")
    else:
        write_manifest(run, "counterfactual")

    means = pd.concat(photo_scores, ignore_index=True)
    pairs = step5_pairs.order_certain_pairs(
        means, names, n_boot=int(v1["bootstrap_draws"]), seed=int(v1["bootstrap_seed"]),
    )
    if run.exists(paths.PAIRS):
        if run.read(paths.PAIRS) != pairs.to_bytes():
            raise Step5Error("Recomputed pairs differ from pairs.json. Use a new run.")
    else:
        step5_pairs.write_pairs(run, pairs)

    # Pool the per-model means before applying the cutoff. Models use the same test photos.
    main = list(model_reports["main"].values())
    rankings = [*names, *control_rankings(ModelRole.MAIN)]
    pooled = {
        method: {k: float(np.mean([report["mean_leak_to_noise"][method][str(k)] for report in main]))
                 for k in v1["ks"]}
        for method in rankings
    }
    exposed = exposure_flags(pooled, float(v1["exposure_min_ratio"]))
    per_model_selection = pd.concat(probabilities, ignore_index=True)
    selection = per_model_selection.groupby(["ranking", "k"], as_index=False)["p_correct"].mean()
    low, high = window = v2["probability_window"]
    auxiliary = summary_range_ks(selection, exposed, window=window, methods=names, min_methods=int(v1["min_methods"]))
    registered = per_model_selection[per_model_selection["ranking"].isin(names) & per_model_selection["k"].isin(summary)]
    outside = ~registered["p_correct"].between(low, high)
    coverage = {method: float(np.mean([report["coverage"][method] for report in main])) for method in rankings}
    ref = step5_pairs.reference_order({method: coverage[method] for method in names})
    scores = means.groupby("ranking")["score"].mean().to_dict()
    comparison = step5_pairs.compare_with_road(scores, ref)
    report = {
        "models": {role: list(by_model) for role, by_model in model_reports.items()},
        "summary_range_ks": list(summary),
        "auxiliary_summary_range_ks": list(auxiliary),
        "outside_probability_window_fraction": float(outside.mean()),
        "probability_window": window,
        "coverage": coverage,
        "exposure_ks": {name: [k for k, on in values.items() if on] for name, values in exposed.items()},
        "road_scores": scores,
        **comparison,
        "n_certain": pairs.n_certain,
        "n_uncertain": pairs.n_uncertain,
        "registered_minimum_n": int(v2["order_certain_min_n"]),
        "n_counterfactual_shards": len(expected_shards),
    }
    report_once(run, "maps/report.json", report)
    return report


def run_step5(args, record):
    repo = Path(args.repo).resolve()
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run) is None:
        raise Step5Error("Run names use letters, digits, underscores and hyphens.")
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise Step5Error("--repo must be the project repository root.")
    run_dir = repo / "out" / args.run
    if not run_dir.is_dir() or run_dir.resolve() != run_dir:
        raise Step5Error(f"Run folder does not exist or resolves elsewhere: {run_dir}.")
    run = Run(repo, args.run).preregistered()
    with FileLock(str(run.dir / ".step5.lock"), timeout=0):
        return score_run(run, args, record)


def score_run(run, args, record):
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    v2 = run.prereg_at(paths.PREREG_V2_TAG)
    summary = run.summary_range_ks()
    ks = tuple(int(k) for k in v1["ks"])
    if not summary or not set(summary).issubset(ks):
        raise Step5Error("The registered summary range must be a non-empty subset of the k grid.")
    selection_seed = int(v1["noise_seed_selection"])
    measure_seeds = tuple(int(seed) for seed in v1["noise_seeds_measure"])
    if selection_seed in measure_seeds or not measure_seeds or len(set(measure_seeds)) != len(measure_seeds):
        raise Step5Error("Selection and measurement need distinct registered noise seeds.")
    if float(v1["interval_alpha_difference"]) != 0.05:
        raise Step5Error("The team's pairs.json schema specifies 95% difference intervals.")
    passed = select_gate_passed(run)
    jobs = {
        job.model_id: job
        for role in (ModelRole.MAIN, ModelRole.NEGATIVE_CONTROL)
        for job in step4_models.plan(run, role)
    }
    rows = json.loads(_committed(run, paths.CHECKPOINTS))
    verified = {row["id"]: row for row in rows}
    if len(rows) != len(verified) or set(verified) != set(jobs):
        raise Step5Error("Step 4's checkpoint list does not match the registered training plan.")
    for model in passed:
        if (model.id not in jobs or jobs[model.id].role.value != model.role
                or verified[model.id]["role"] != model.role
                or verified[model.id]["weights_sha256"] != model.checkpoint_sha256):
            raise Step5Error(f"{model.id}: Step 4 gate and checkpoint records disagree.")

    cfg = TrainConfig.from_prereg(v1)
    ig_steps = ig_steps_from_pilot(run, v1)
    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    run_args = step4_models.RunArgs(str(run.repo), run.name, str(args.checkpoints), str(args.data_dir), args.device)
    test = step4_models._load_splits(run_args, run, v1)["test"]
    pairs = load_image_pairs(test.records(), run.dataset_manifest(), descriptor)
    device = step4_models._resolve_device(args.device)
    height, width = pairs[0].clean.shape[-2:]
    controls = {name: AttributionMaps(name, entry.build(descriptor, len(pairs), height, width, int(v1["tie_seed"])))
                for name, entry in CONTROL_RANKINGS.items()}
    names = [name for name in v1["methods"] if name != RANDOM]
    spec = RoadSpec(ks, float(v1["sigma"]), int(v1["tie_seed"]), batch=cfg.batch_size)
    minimum = float(v1["exposure_min_ratio"])
    common_inputs = {
        "image_pairs_sha256": image_pairs_sha256(pairs),
        "photo_ids": [pair.id for pair in pairs],
        "ig_steps": ig_steps,
        "normalization": v1["normalization"],
        "channel_sum": v1["channel_sum"]["main"],
        "grad_cam_layer": v1["grad_cam_layer"],
        "device": device,
        "torch_version": str(torch.__version__),
    }
    imputation = CounterfactualImputation()
    expected_shards, photo_scores, probabilities = set(), [], []
    model_reports = {"main": {}, "negative_control": {}}
    control_ratios = {}
    planned_cells, scored_shards, map_regeneration, map_sha256 = {}, {}, {}, {}
    for passed_model in passed:
        job = jobs[passed_model.id]
        blob = trained_weights(job, cfg, args.checkpoints)
        if sha_bytes(blob) != passed_model.checkpoint_sha256:
            raise Step5Error(f"{passed_model.id}: checkpoint bytes differ from Step 4.")
        planned_names = names if job.role is ModelRole.MAIN else []
        role_controls = [controls[name] for name in control_rankings(job.role)]
        planned_rankings = [*planned_names, *(item.name for item in role_controls)]
        planned_cells[passed_model.id] = sum(
            len(seeds) * len(group) for seeds, group in planned_scoring_groups(
                job.role, planned_rankings, selection_seed, measure_seeds,
            )
        )
        with _Deterministic():
            model = Model.from_checkpoint(passed_model.id, job.role, blob,
                                          lambda weights: predictor(weights, cfg, device))
            rankings, regeneration = prepare_rankings(run, job, blob, cfg, device, pairs,
                                                     planned_names, role_controls, ig_steps, v1, common_inputs)
            shards, scores, probs = evaluate_model(run, model, rankings, pairs, spec, selection_seed, measure_seeds, imputation)
        map_regeneration[passed_model.id] = regeneration
        map_sha256[passed_model.id] = {item.name: item.sha256 for item in rankings}
        scored_shards[passed_model.id] = len(shards)
        expected_shards.update(shards)
        if scores is not None:
            photo_scores.append(road_score_by_photo(scores, summary_ks=summary, model_role=passed_model.role))
            probabilities.append(probs)
        model_reports[passed_model.role][passed_model.id] = model_diagnostics(
            run, model, rankings, pairs, descriptor, spec, summary, minimum, control_ratios,
        )
    report = finalise(run, v1, v2, model_reports, photo_scores, probabilities, expected_shards, summary, names)
    n_certain, registered_minimum = report["n_certain"], report["registered_minimum_n"]
    record.facts.update({
        "cells": {
            "expected": sum(planned_cells.values()),
            "scored": sum(scored_shards.values()),
            "photos": len(pairs),
            "by_model": {model_id: {"expected": planned_cells[model_id], "scored": scored_shards[model_id]}
                         for model_id in planned_cells},
        },
        "image_pairs_sha256": common_inputs["image_pairs_sha256"],
        "map_regeneration": map_regeneration,
        "map_sha256": map_sha256,
        "certain_pairs": {
            "n_certain": n_certain,
            "registered_minimum": registered_minimum,
            "below_registered_minimum": n_certain < registered_minimum,
        },
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--data-dir", "--data-root", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args(argv)
    return recorded(args.repo, args.run, "step5", argv, lambda record: _run(args, parser, record))


def _run(args, parser, record):
    try:
        report = run_step5(args, record)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Step 5 stopped: {exc}\n")
    print(f"Step 5 complete: {report['n_counterfactual_shards']} counterfactual shards, "
          f"{report['n_certain']} certain pairs (registered N={report['registered_minimum_n']}).")
    print(f"Report: {args.repo.resolve() / 'out' / args.run / 'maps/report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
