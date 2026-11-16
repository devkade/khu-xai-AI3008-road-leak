"""Run the team's sealed actual-imputation scorer with the saved Step 5 inputs."""

from __future__ import annotations

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from filelock import FileLock

from roadleak import paths
from roadleak.provenance.gitio import show
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.provenance.record import recorded
from roadleak.scoring.cells import shard_rel
from roadleak.scoring.collect import actual_labels, verify_manifest
from roadleak.scoring.key import Model
from roadleak.steps import step4_models
from roadleak.steps.step5_run import RANDOM, SHORTCUT, load_rankings
from roadleak.steps.step6_run import registered_run
from roadleak.training import (
    TrainConfig,
    _Deterministic,
    predictor,
    trained_weights,
)
from roadleak.types import ModelRole, RoadSpec, load_image_pairs, sha_bytes


class Step7Error(RuntimeError):
    pass


def team_runner(repo: Path):
    """Load the root runner from this checkout, including with --repo from another directory."""
    path = repo / "run_step7.py"
    spec = spec_from_file_location("run_step7", path)
    if spec is None or spec.loader is None:
        raise Step7Error(f"Unable to load the team's Step 7 runner at {path}.")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recorded_rankings(run, model_id, role, v1, device):
    path = run.dir / "maps" / f"{model_id}.npz"
    with np.load(path, allow_pickle=False) as archive:
        inputs = json.loads(archive["metadata"].item())["inputs"]
    if inputs.get("device", device) != device or inputs.get("torch_version", str(torch.__version__)) != str(torch.__version__):
        raise Step7Error(
            f"{model_id}: Step 5 used {inputs.get('device')} with PyTorch {inputs.get('torch_version')}. "
            "Use the same evaluation environment for Step 7.",
        )
    rankings = load_rankings(run, model_id)
    expected = set(v1["methods"]) | {SHORTCUT} if role is ModelRole.MAIN else {SHORTCUT, RANDOM}
    if {item.name for item in rankings} != expected or len(rankings) != len(expected):
        raise Step7Error(f"{model_id}: Step 5 rankings must cover exactly {sorted(expected)}.")
    return rankings


def check_actual_outputs(run, rankings, noise_seeds, scales, rows_per_shard):
    verify_manifest(run, "actual")
    labels = actual_labels(run)
    if set(labels.by_scale) != set(scales):
        raise Step7Error("The actual manifest's scales differ from prereg-v1.")
    expected = {
        paths.shard("actual", model_id, seed, maps.name, label)
        for model_id, model_maps in rankings.items()
        for seed in noise_seeds
        for maps in model_maps
        for label in (*labels.by_scale.values(), labels.leak_control)
    }
    actual_dir = run.dir / paths.ACTUAL_DIR
    found = {p.relative_to(run.dir).as_posix() for p in actual_dir.rglob("*.parquet")}
    if found != expected:
        raise Step7Error(f"Actual shards differ: missing={sorted(expected - found)[:4]}, extra={sorted(found - expected)[:4]}.")
    for rel in sorted(expected):
        rows = pq.read_metadata(run.dir / rel).num_rows
        if rows != rows_per_shard:
            raise Step7Error(f"{rel}: found {rows} rows, expected {rows_per_shard}.")
    return len(expected)


def check_partial_outputs(run, runner, clearance, models, rankings, noise_seeds, scales):
    actual_dir = run.dir / paths.ACTUAL_DIR
    found = {p.relative_to(run.dir).as_posix() for p in actual_dir.rglob("*.parquet")}
    if found:
        expected = {
            shard_rel(imputation, model, seed, maps.name)
            for imputation in runner.leaked_imputations(clearance, scales)
            for model in models
            for seed in noise_seeds
            for maps in rankings[model.id]
        }
        if extra := sorted(found - expected):
            raise Step7Error(f"Unexpected actual shards from a different run: {extra[:4]}.")


def run_actual(args, run, clearance):
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    v2 = run.prereg_at(paths.PREREG_V2_TAG)
    cfg = TrainConfig.from_prereg(v1)
    device = step4_models._resolve_device(args.device)
    roles = (ModelRole.MAIN, ModelRole.NEGATIVE_CONTROL)
    jobs = {job.model_id: job for role in roles for job in step4_models.plan(run, role)}
    locked = clearance.lock.gate_passed_models
    rankings = {}
    models = []
    for record in locked:
        job = jobs.get(record.id)
        if job is None or job.role.value != record.role:
            raise Step7Error(f"{record.id}: the locked model differs from the registered Step 4 plan.")
        blob = trained_weights(job, cfg, args.checkpoints)
        if sha_bytes(blob) != record.checkpoint_sha256:
            raise Step7Error(f"{record.id}: checkpoint bytes differ from the delta-lock.")
        rankings[record.id] = recorded_rankings(run, record.id, job.role, v1, device)
        models.append(Model.from_checkpoint(record.id, job.role, blob, lambda weights: predictor(weights, cfg, device)))

    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    run_args = step4_models.RunArgs(str(run.repo), run.name, str(args.checkpoints), str(args.data_dir), device)
    split = step4_models._load_splits(run_args, run, v1)["test"]
    pairs = load_image_pairs(split.records(), run.dataset_manifest(), descriptor)
    spec = RoadSpec(tuple(v1["ks"]), float(v1["sigma"]), int(v1["tie_seed"]), batch=cfg.batch_size)
    noise_seeds = tuple(int(seed) for seed in v1["noise_seeds_measure"])
    scales = tuple(float(scale) for scale in v1["leaked_part_scales"])
    rows_per_shard = len(pairs) * len(spec.ks)

    runner = team_runner(run.repo)
    if run.exists(paths.ACTUAL_MANIFEST):
        check_actual_outputs(run, rankings, noise_seeds, scales, rows_per_shard)
    else:
        check_partial_outputs(run, runner, clearance, models, rankings, noise_seeds, scales)
    print(f"Step 7 scoring {len(models)} locked models on {len(pairs)} photos using {device}", flush=True)
    result = runner.run_step7(
        run, models=models, pairs=pairs, rankings=rankings, noise_seeds=noise_seeds,
        spec=spec, scales=scales, require_push=True,
    )
    n_shards = check_actual_outputs(run, rankings, noise_seeds, scales, rows_per_shard)
    print(f"Step 7 complete: {n_shards} actual shards, {n_shards * rows_per_shard} rows, "
          f"{result['cells']} newly scored.")
    print(f"Manifest: {run.dir / paths.ACTUAL_MANIFEST}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--data-dir", "--data-root", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args(argv)
    return recorded(args.repo, args.run, "step7", argv, lambda _record: _run(args, parser))


def _run(args, parser):
    try:
        run = registered_run(args.repo, args.run)
        with FileLock(str(run.dir / ".step7.lock"), timeout=0), _Deterministic():
            clearance = verify_delta_lock(run, require_push=True)
            # --repo may point at a different checkout from the running Python package.
            source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            locked_source = show(run.repo, clearance.lock_commit, paths.STEP7_ENTRYPOINT).replace(b"\r\n", b"\n")
            if source != locked_source:
                raise Step7Error("The running Step 7 entry point differs from the one in the locked checkout.")
            run_actual(args, run, clearance)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Step 7 stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
