"""Run the team's sealed actual-imputation scorer with the saved Step 5 inputs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from filelock import FileLock

from roadleak import paths
from roadleak.provenance.gitio import GitError, show
from roadleak.provenance.lock.verify import DeltaLockClearance, verify_delta_lock
from roadleak.provenance.record import RunRecord, recorded
from roadleak.provenance.run import Preregistered
from roadleak.scoring.cells import shard_rel
from roadleak.scoring.collect import actual_labels, verify_manifest
from roadleak.scoring.key import Model
from roadleak.steps import step4_models
from roadleak.steps.step5_run import (
    RANDOM,
    SHORTCUT,
    load_rankings,
    registered_ladder,
    shape_ks_by_ranking,
)
from roadleak.steps.step6_run import registered_run
from roadleak.training import (
    TrainConfig,
    _Deterministic,
    predictor,
    trained_weights,
)
from roadleak.types import ImagePair, ModelRole, RoadSpec, load_image_pairs, sha_bytes


class Step7Error(RuntimeError):
    pass


def _module_name(entry: str) -> str:
    return entry.removesuffix(".py").removeprefix("src/").replace("/", ".")


def _locked_rel(name: str, entry: str) -> str | None:
    """The repo path that must provide module `name`, or None when `entry` is not its locked path."""
    base = _module_name(entry)
    if entry.endswith(".py"):
        return entry if name == base else None
    if name == base:
        return f"{entry}/__init__.py"
    if not name.startswith(f"{base}."):
        return None
    tail = name[len(base) + 1:].replace(".", "/")
    return f"{entry}/{tail}/__init__.py" if hasattr(sys.modules[name], "__path__") else f"{entry}/{tail}.py"


def imported_locked_code(repo: Path) -> dict[str, Any]:
    """Every module in `sys.modules` that the delta-lock names: where it was loaded from, and whether that is HEAD.

    `verify_delta_lock` compares git, not the interpreter, so a `roadleak` installed from another checkout would
    pass it. Here the running code itself is asked; a file outside `repo` or differing from HEAD is visible.
    The root runner is executed through a loader and never enters `sys.modules`, which is why it can be listed in
    `not_loaded` even though Step 7 runs it; `verify_delta_lock` covers that file's bytes instead.
    """
    repo = Path(repo).resolve()
    rows: list[dict[str, Any]] = []
    covered: set[str] = set()
    for name in sorted(sys.modules):
        entry = next((e for e in paths.LOCKED_PATHS if _locked_rel(name, e)), None)
        if entry is None:
            continue
        rel = _locked_rel(name, entry)
        covered.add(entry)
        source = getattr(sys.modules[name], "__file__", None)
        row = {"module": name, "path": rel, "file": str(Path(source).resolve()) if source else None}
        if source is None:
            rows.append({**row, "sha256": None, "head_sha256": None, "matches_head": None})
            continue
        data = Path(source).read_bytes()
        try:
            head = show(repo, "HEAD", rel)
        except GitError:
            head = None
        rows.append({**row, "sha256": sha_bytes(data),
                     "head_sha256": sha_bytes(head) if head is not None else None,
                     "matches_head": data == head})
    return {"modules": rows, "locked_paths": list(paths.LOCKED_PATHS),
            "not_loaded": [entry for entry in paths.LOCKED_PATHS if entry not in covered]}


def step7_facts(
    *,
    run: Preregistered,
    clearance: DeltaLockClearance,
    models: Sequence[Model],
    pairs: Sequence[ImagePair],
    spec: RoadSpec,
    noise_seeds: Sequence[int],
    scales: Sequence[float],
    shards: Mapping[str, int],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """What Step 7 scored, with which inputs, and whether the inputs and the running code are the locked ones.

    Fill sizes and input hashes only: no probability, no row of a shard (docs/experiment.md 3.2).
    """
    selfcheck = dict(result["selfcheck"])
    selfcheck["draw_seed"] = result["selfcheck_draw_seed"]
    return {
        "lock_commit": clearance.lock_commit,
        "models": [{"id": m.id, "role": m.role.value, "checkpoint_sha256": m.checkpoint_sha256} for m in models],
        "photos": len(pairs),
        "spec": spec.as_json(),
        "noise_seeds": list(noise_seeds),
        "scales": list(scales),
        "shards": dict(shards),
        "comparison": result["comparison"],
        "size_matching": result["size_matching"],
        "selfcheck": selfcheck,
        "imported_locked_code": imported_locked_code(run.repo),
    }


def team_runner(repo: Path):
    """Load the root runner from this checkout, including with --repo from another directory."""
    path = repo / "run_step7.py"
    spec = spec_from_file_location("run_step7", path)
    if spec is None or spec.loader is None:
        raise Step7Error(f"Unable to load the team's Step 7 runner at {path}.")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recorded_rankings(run, model_id, role, v1, device, shapes=()):
    path = run.dir / "maps" / f"{model_id}.npz"
    with np.load(path, allow_pickle=False) as archive:
        inputs = json.loads(archive["metadata"].item())["inputs"]
    if inputs.get("device", device) != device or inputs.get("torch_version", str(torch.__version__)) != str(torch.__version__):
        raise Step7Error(
            f"{model_id}: Step 5 used {inputs.get('device')} with PyTorch {inputs.get('torch_version')}. "
            "Use the same evaluation environment for Step 7.",
        )
    rankings = load_rankings(run, model_id)
    methods = set(v1["methods"]) | {SHORTCUT}
    expected = methods if role is ModelRole.MAIN or v1["negative_control_methods"] else {SHORTCUT, RANDOM}
    expected |= set(shapes)
    if {item.name for item in rankings} != expected or len(rankings) != len(expected):
        raise Step7Error(f"{model_id}: Step 5 rankings must cover exactly {sorted(expected)}.")
    return rankings


def check_actual_outputs(run, rankings, noise_seeds, scales, n_pairs, spec, ks_by_ranking):
    """Every expected actual shard exists with its ranking's row count. Returns (shards, rows)."""
    verify_manifest(run, "actual")
    labels = actual_labels(run)
    if set(labels.by_scale) != set(scales):
        raise Step7Error("The actual manifest's scales differ from prereg-v1.")
    expected = {
        paths.shard("actual", model_id, seed, maps.name, label): n_pairs * len(ks_by_ranking.get(maps.name, spec.ks))
        for model_id, model_maps in rankings.items()
        for seed in noise_seeds
        for maps in model_maps
        for label in labels.all_labels()
    }
    actual_dir = run.dir / paths.ACTUAL_DIR
    found = {p.relative_to(run.dir).as_posix() for p in actual_dir.rglob("*.parquet")}
    if found != set(expected):
        raise Step7Error(f"Actual shards differ: missing={sorted(set(expected) - found)[:4]}, "
                         f"extra={sorted(found - set(expected))[:4]}.")
    for rel, n_rows in sorted(expected.items()):
        rows = pq.read_metadata(run.dir / rel).num_rows
        if rows != n_rows:
            raise Step7Error(f"{rel}: found {rows} rows, expected {n_rows}.")
    return len(expected), sum(expected.values())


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


def run_actual(args, run, clearance, record: RunRecord):
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    v2 = run.prereg_at(paths.PREREG_V2_TAG)
    cfg = TrainConfig.from_prereg(v1)
    device = step4_models._resolve_device(args.device)
    roles = (ModelRole.MAIN, ModelRole.NEGATIVE_CONTROL)
    jobs = {job.model_id: job for role in roles for job in step4_models.plan(run, role)}
    locked = clearance.lock.gate_passed_models
    descriptor = step4_models.evaluation_shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    run_args = step4_models.RunArgs(str(run.repo), run.name, str(args.checkpoints), str(args.data_dir), device)
    split = step4_models._load_splits(run_args, run, v1)["test"]
    pairs = load_image_pairs(split.records(), run.dataset_manifest(), descriptor)
    ks_by_ranking = shape_ks_by_ranking(v1, descriptor, pairs[0].clean[0].size)
    rankings = {}
    models = []
    for locked_model in locked:
        job = jobs.get(locked_model.id)
        if job is None or job.role.value != locked_model.role:
            raise Step7Error(f"{locked_model.id}: the locked model differs from the registered Step 4 plan.")
        blob = trained_weights(job, cfg, args.checkpoints)
        if sha_bytes(blob) != locked_model.checkpoint_sha256:
            raise Step7Error(f"{locked_model.id}: checkpoint bytes differ from the delta-lock.")
        rankings[locked_model.id] = recorded_rankings(run, locked_model.id, job.role, v1, device,
                                                      (*ks_by_ranking, *registered_ladder(v1)))
        models.append(Model.from_checkpoint(locked_model.id, job.role, blob,
                                            lambda weights: predictor(weights, cfg, device)))

    spec = RoadSpec(tuple(v1["ks"]), float(v1["sigma"]), int(v1["tie_seed"]), batch=cfg.batch_size)
    noise_seeds = tuple(int(seed) for seed in v1["noise_seeds_measure"])
    scales = tuple(float(scale) for scale in v1["leaked_part_scales"])
    rows_per_shard = len(pairs) * len(spec.ks)
    outputs = (run, rankings, noise_seeds, scales, len(pairs), spec, ks_by_ranking)

    runner = team_runner(run.repo)
    if run.exists(paths.ACTUAL_MANIFEST):
        check_actual_outputs(*outputs)
    else:
        check_partial_outputs(run, runner, clearance, models, rankings, noise_seeds, scales)
    print(f"Step 7 scoring {len(models)} locked models on {len(pairs)} photos using {device}", flush=True)
    result = runner.run_step7(
        run, models=models, pairs=pairs, rankings=rankings, noise_seeds=noise_seeds,
        spec=spec, scales=scales, require_push=True, ks_by_ranking=ks_by_ranking,
    )
    n_shards, n_rows = check_actual_outputs(*outputs)
    record.facts.update(step7_facts(
        run=run, clearance=clearance, models=models, pairs=pairs, spec=spec, noise_seeds=noise_seeds,
        scales=scales, shards={
            "count": n_shards, "rows_per_shard": rows_per_shard, "rows": n_rows,
            **({"shape_ks": {name: list(ks) for name, ks in ks_by_ranking.items()},
                "shape_rows_per_shard": len(pairs) * len(next(iter(ks_by_ranking.values())))}
               if ks_by_ranking else {}),
        },
        result=result,
    ))
    print(f"Step 7 complete: {n_shards} actual shards, {n_rows} rows, {result['cells']} newly scored.")
    print(f"Manifest: {run.dir / paths.ACTUAL_MANIFEST}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--data-dir", "--data-root", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args(argv)
    return recorded(args.repo, args.run, "step7", argv, lambda record: _run(args, parser, record))


def _run(args, parser, record):
    try:
        run = registered_run(args.repo, args.run)
        with FileLock(str(run.dir / ".step7.lock"), timeout=0), _Deterministic():
            clearance = verify_delta_lock(run, require_push=True)
            # --repo may point at a different checkout from the running Python package.
            source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            locked_source = show(run.repo, clearance.lock_commit, paths.STEP7_ENTRYPOINT).replace(b"\r\n", b"\n")
            if source != locked_source:
                raise Step7Error("The running Step 7 entry point differs from the one in the locked checkout.")
            run_actual(args, run, clearance, record)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Step 7 stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
