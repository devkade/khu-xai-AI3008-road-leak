"""Step 3 (pilots) and Step 4 (main condition models): plan training jobs, train them, and gate the result.

Server runbook (docs/experiment.md 3.1 Step 4, #22).

    uv sync --locked
    uv run python -m roadleak.steps.step4_models train --repo . --run run-001 --role negative_control \\
        --checkpoints /path/to/shared/checkpoints --data-root /path/to/cifar-cache
    uv run python -m roadleak.steps.step4_models train --repo . --run run-001 --role main \\
        --checkpoints /path/to/shared/checkpoints --data-root /path/to/cifar-cache
    uv run python -m roadleak.steps.step4_models finish --repo . --run run-001 \\
        --checkpoints /path/to/shared/checkpoints --data-root /path/to/cifar-cache

`train` runs the jobs of one role, one process at a time (docs/experiment.md 5절), resuming any interrupted job.
`finish` reads every main and negative_control `weights.pt`, measures the gate, and writes `models/gate.json` and
`models/checkpoints.json`. Pilots (`--role pilot`) are trained the same way but are not part of `finish`; Step 3's
own script turns their scores into `prereg-v2` (`roadleak.steps.step3_pilot`).

Commit `models/gate.json` and `models/checkpoints.json`. Checkpoint files (`weights.pt`, the per-epoch
checkpoints, `log.jsonl`) stay on shared storage: `out/` only takes json, csv and md (`.gitignore`), so a
checkpoint blob must never be pointed at a path under `out/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from roadleak import data, paths
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.record import RunRecord, recorded
from roadleak.provenance.run import Preregistered, Run
from roadleak.steps import step4_gate
from roadleak.training import TrainConfig, TrainJob, predictor, train, trained_weights
from roadleak.types import ModelRole, ShortcutDescriptor, load_image_pairs, sha_bytes


class ModelsError(RuntimeError):
    pass


def _seed_range(prereg: Prereg, role_key: str) -> tuple[int, ...]:
    lo, hi = prereg["train_seeds"][role_key]
    return tuple(range(int(lo), int(hi) + 1))


def _shortcut(v1: Prereg, size: int, alpha: float) -> ShortcutDescriptor:
    watermark = v1["watermark"]
    if watermark["blend"] != "alpha":
        raise ModelsError("only alpha blending is supported")
    corners = {"bottom_right": "br", "bottom_left": "bl", "top_right": "tr", "top_left": "tl", "center": "center"}
    if watermark["position"] not in corners:
        raise ModelsError(f"unsupported watermark position {watermark['position']!r}")
    return ShortcutDescriptor(size=size, alpha=alpha, color=tuple(watermark["color"]), corner=corners[watermark["position"]])


def plan(reg: Preregistered, role: ModelRole, *, pilot_watermark_size: int | None = None) -> tuple[TrainJob, ...]:
    """The training jobs for one role, as one table (docs/experiment.md 5절, 3.1절 Step 3/4).

    main              seeds `train_seeds.main`, count `n_main_models`, shortcut from `prereg-v2`
                       (`watermark_size`, `alpha`); missing or undecided values raise rather than fall back.
    negative_control   seeds `train_seeds.negative_control`, count `n_negative_control_models`, no shortcut (pc=0%).
    pilot              seeds `train_seeds.pilot` zipped with `alpha_candidates` then one `None` (the pilot negative
                       control), count `n_pilot_models` = len(candidates) + 1. `pilot_watermark_size` is required
                       and must be one of `watermark_size_candidates`: `watermark_size` itself is owned by
                       `prereg-v2`, which does not exist yet when pilots train (a gap in docs/experiment.md, not
                       fixed here).
    """
    v1 = reg.prereg_at(paths.PREREG_V1_TAG)
    if float(v1["pc"]) != 1.0:
        raise ModelsError("pc != 1 is not supported: agree its data-generation rule before running an extension")
    if role is ModelRole.MAIN:
        v2 = reg.prereg_at(paths.PREREG_V2_TAG)
        shortcut = _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))
        seeds = _seed_range(v1, "main")
        n = int(v1["n_main_models"])
        if len(seeds) != n:
            raise ModelsError(f"train_seeds.main has {len(seeds)} seeds, n_main_models is {n}")
        return tuple(TrainJob(f"{role.value}-{s:03d}", role, s, shortcut) for s in seeds)

    if role is ModelRole.NEGATIVE_CONTROL:
        seeds = _seed_range(v1, "negative_control")
        n = int(v1["n_negative_control_models"])
        if len(seeds) != n:
            raise ModelsError(f"train_seeds.negative_control has {len(seeds)} seeds, n_negative_control_models is {n}")
        return tuple(TrainJob(f"{role.value}-{s:03d}", role, s, None) for s in seeds)

    if role is ModelRole.PILOT:
        if pilot_watermark_size is None:
            raise ModelsError("pilot plans need --pilot-watermark-size: prereg-v2 does not exist yet at Step 3")
        candidates = tuple(v1["watermark_size_candidates"])
        if pilot_watermark_size not in candidates:
            raise ModelsError(f"pilot watermark size {pilot_watermark_size} is not in watermark_size_candidates {candidates}")
        alpha_candidates = tuple(v1["alpha_candidates"])
        seeds = _seed_range(v1, "pilot")
        n = int(v1["n_pilot_models"])
        if n != len(alpha_candidates) + 1:
            raise ModelsError(f"n_pilot_models is {n}, expected len(alpha_candidates) + 1 = {len(alpha_candidates) + 1}")
        if len(seeds) != n:
            raise ModelsError(f"train_seeds.pilot has {len(seeds)} seeds, n_pilot_models is {n}")
        shortcuts: list[ShortcutDescriptor | None] = [
            _shortcut(v1, size=pilot_watermark_size, alpha=float(a)) for a in alpha_candidates
        ]
        shortcuts.append(None)
        return tuple(TrainJob(f"{role.value}-{s:03d}", role, s, sc) for s, sc in zip(seeds, shortcuts, strict=True))

    raise ModelsError(f"role {role.value} has no training plan")


def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _checkpoint_row(job: TrainJob, weights_sha256: str, cfg: TrainConfig, device: str) -> dict:
    import torch

    return {
        "id": job.model_id,
        "role": job.role.value,
        "seed": job.seed,
        "shortcut": job.shortcut.as_json() if job.shortcut is not None else None,
        "weights_sha256": weights_sha256,
        "epochs": cfg.epochs,
        "torch_version": torch.__version__,
        "device": device,
    }


def training_log_facts(checkpoints: str | Path, model_id: str) -> dict:
    """The epochs the trainer finished and the sha256 of the log it appended one row per epoch to.

    `training.train` appends one line per epoch and a resumed run keeps appending, so the line count is the number of
    completed epochs. Both are None when the file is absent (a checkpoint copied in without its log).
    """
    path = Path(checkpoints) / model_id / "log.jsonl"
    if not path.exists():
        return {"epochs_completed": None, "log_sha256": None}
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"epochs_completed": len(rows), "log_sha256": sha_bytes(path.read_bytes())}


def checkpoints_body(rows: Sequence[dict]) -> bytes:
    """The bytes of `models/checkpoints.json`, one row per trained checkpoint. Validated before anything is written."""
    rows = list(rows)
    if not rows:
        raise ModelsError("checkpoints.json needs at least one row")
    if len({r["id"] for r in rows}) != len(rows):
        raise ModelsError("checkpoints.json has a duplicated model id")
    return (json.dumps(rows, indent=2, sort_keys=True) + "\n").encode()


def finish(
    reg: Preregistered, splits: dict, checkpoints: str | Path, device: str, record: RunRecord | None = None,
) -> list[dict]:
    """Gate every main and negative_control checkpoint and write `models/gate.json` and `models/checkpoints.json`.

    Every weights file must carry the job and config `plan` gives today (`training.trained_weights`). Both files are
    checked for absence and both bodies are validated before the first write, so a refusal leaves neither behind.
    `record`, when given, receives the gate split, its photo count, the pass counts and the prereg thresholds.
    Returns the gate rows.
    """
    v1 = reg.prereg_at(paths.PREREG_V1_TAG)
    v2 = reg.prereg_at(paths.PREREG_V2_TAG)
    cfg = TrainConfig.from_prereg(v1)
    for name in (paths.GATE, paths.CHECKPOINTS):
        if reg.written(name):
            raise ModelsError(f"{reg.rel(name)} already exists or is committed; results are never modified, start a new run")
    descriptor = _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))
    manifest = reg.dataset_manifest()
    all_pairs = load_image_pairs(splits["validation"].records(), manifest, descriptor)
    validation_pairs = step4_gate.gate_pairs(all_pairs, int(v1["target_class"]), validation_ids=splits["validation"].ids)

    gate_rows, checkpoint_rows = [], []
    for job in plan(reg, ModelRole.MAIN) + plan(reg, ModelRole.NEGATIVE_CONTROL):
        blob = trained_weights(job, cfg, checkpoints)
        weights_sha256 = sha_bytes(blob)
        value = step4_gate.gate_value(predictor(blob, cfg, device), validation_pairs)
        gate_rows.append(step4_gate.gate_row(job.model_id, job.role, value, weights_sha256))
        checkpoint_rows.append(_checkpoint_row(job, weights_sha256, cfg, device))
        print(f"{job.model_id} ({job.role.value}): gate {value:.3f}")

    body = checkpoints_body(checkpoint_rows)
    step4_gate.write_gate(reg, gate_rows)
    reg.write_once(paths.CHECKPOINTS, body)

    thresholds = {
        "gate_main_min": float(v1["gate_main_min"]),
        "gate_negative_control_max": float(v1["gate_negative_control_max"]),
        "min_main_pass": int(v1["min_main_pass"]),
        "min_negative_control_pass": int(v1["min_negative_control_pass"]),
    }
    main_pass = sum(1 for r in gate_rows if r["role"] == "main" and r["gate"] >= thresholds["gate_main_min"])
    neg_pass = sum(1 for r in gate_rows if r["role"] == "negative_control" and r["gate"] <= thresholds["gate_negative_control_max"])
    print(
        f"main pass {main_pass}/{int(v1['n_main_models'])} (need >= {thresholds['min_main_pass']}), "
        f"negative_control pass {neg_pass}/{int(v1['n_negative_control_models'])} "
        f"(need >= {thresholds['min_negative_control_pass']})"
    )
    if record is not None:
        record.facts["gate"] = {
            "split": "validation",
            "photos": len(validation_pairs),
            "dataset_manifest_sha256": manifest.sha256,
            "pass_counts": {"main": main_pass, "negative_control": neg_pass},
            "models": {
                "main": int(v1["n_main_models"]),
                "negative_control": int(v1["n_negative_control_models"]),
            },
            "thresholds": thresholds,
        }
    return gate_rows


@dataclass(frozen=True)
class RunArgs:
    repo: str
    run: str
    checkpoints: str
    data_root: str
    device: str


def _load_splits(args: RunArgs, reg: Preregistered, v1: Prereg):
    train_images, train_labels, test_images, test_labels = data.load_cifar10(args.data_root)
    settings = v1["dataset"]
    if settings["name"] != "CIFAR-10" or settings["stratified"] is not True:
        raise ModelsError("only stratified CIFAR-10 splits are supported")
    return data.build_splits(train_images, train_labels, test_images, test_labels, target=int(v1["target_class"]),
                             n_train=int(settings["train"]), n_validation=int(settings["validation"]),
                             split_seed=int(settings["split_seed"]))


def cmd_train(args: argparse.Namespace, record: RunRecord | None = None) -> int:
    run_args = RunArgs(args.repo, args.run, args.checkpoints, args.data_root, args.device)
    reg = Run(run_args.repo, run_args.run).preregistered()
    v1 = reg.prereg_at(paths.PREREG_V1_TAG)
    role = ModelRole(args.role)
    jobs = plan(reg, role, pilot_watermark_size=args.pilot_watermark_size)
    if args.seed is not None:
        jobs = tuple(j for j in jobs if j.seed == args.seed)
        if not jobs:
            raise ModelsError(f"no {role.value} job has seed {args.seed}")

    cfg = TrainConfig.from_prereg(v1)
    splits = _load_splits(run_args, reg, v1)
    device = _resolve_device(run_args.device)

    trained: dict[str, dict] = {}
    for job in jobs:
        print(f"training {job.model_id} (seed {job.seed}, shortcut {job.shortcut}) on {device}")
        result = train(job, cfg, splits["train"].images, splits["train"].labels, run_args.checkpoints, device)
        if result is None:
            print(f"{job.model_id}: stopped early")
        else:
            print(f"{job.model_id}: weights sha256 {result}")
        trained[job.model_id] = {
            "planned_epochs": cfg.epochs, **training_log_facts(run_args.checkpoints, job.model_id),
        }
    if record is not None:
        record.facts["models"] = trained
    return 0


def cmd_finish(args: argparse.Namespace, record: RunRecord | None = None) -> int:
    run_args = RunArgs(args.repo, args.run, args.checkpoints, args.data_root, args.device)
    reg = Run(run_args.repo, run_args.run).preregistered()
    splits = _load_splits(run_args, reg, reg.prereg_at(paths.PREREG_V1_TAG))
    finish(reg, splits, run_args.checkpoints, _resolve_device(run_args.device), record)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roadleak.steps.step4_models")
    sub = p.add_subparsers(dest="command", required=True)

    common = {
        "--repo": {"default": ".", "help": "path to the repository root"},
        "--run": {"required": True, "help": "run name, e.g. run-001"},
        "--checkpoints": {"required": True, "help": "directory on shared storage for weights.pt and epoch checkpoints"},
        "--data-root": {"required": True, "help": "directory for the CIFAR-10 download/cache"},
        "--device": {"default": "auto", "choices": ["auto", "cuda", "mps", "cpu"]},
    }

    t = sub.add_parser("train", help="train the jobs of one role")
    for flag, kwargs in common.items():
        t.add_argument(flag, **kwargs)
    t.add_argument("--role", required=True, choices=[r.value for r in ModelRole])
    t.add_argument("--seed", type=int, default=None, help="train only the job with this seed")
    t.add_argument("--pilot-watermark-size", type=int, default=None, dest="pilot_watermark_size")
    t.set_defaults(func=cmd_train)

    f = sub.add_parser("finish", help="gate the main and negative_control checkpoints and write the manifests")
    for flag, kwargs in common.items():
        f.add_argument(flag, **kwargs)
    f.set_defaults(func=cmd_finish)

    return p


def main(argv: Sequence[str] | None = None, *, record: RunRecord | None = None) -> int:
    """`record` is the outer Step's record when Step 3 `train` calls this trainer (nested `recorded` writes nothing)."""
    args = build_parser().parse_args(argv)
    if args.command == "train":
        label = f"step4-train-{args.role}" + (f"-seed{args.seed}" if args.seed is not None else "")
    else:
        label = "step4-finish"
    return recorded(
        Path(args.repo), args.run, label, argv,
        lambda own: int(args.func(args, record if record is not None else own)),
    )


if __name__ == "__main__":
    sys.exit(main())
