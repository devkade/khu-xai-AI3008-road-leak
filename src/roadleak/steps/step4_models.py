"""Step 3 (pilots) and Step 4 (main condition models): plan training jobs, train them, and gate the result.

Server runbook (docs/experiment.md 3.1 Step 4, #22).

    uv sync --locked
    uv run python -m roadleak.steps.step4_models train --repo . --run run-001 --role negative_control
    uv run python -m roadleak.steps.step4_models train --repo . --run run-001 --role main
    uv run python -m roadleak.steps.step4_models finish --repo . --run run-001

Paths default to the git-ignored `<repo>/storage/` (`checkpoints/`, `logs/`, `snapshots/`, `cifar/`). Logs and
snapshots always sit next to the checkpoints: `--checkpoints $STORAGE/checkpoints` writes them to `$STORAGE/logs` and
`$STORAGE/snapshots` without further flags. `--logs` and `--snapshots` override that.

`train` runs the jobs of one role, one process at a time (docs/experiment.md 5절), resuming any interrupted job.
`finish` reads every main and negative_control `weights.pt`, measures the gate, and writes `models/gate.json` and
`models/checkpoints.json`. Pilots (`--role pilot`) are trained the same way but are not part of `finish`; Step 3's
own script turns their scores into `prereg-v2` (`roadleak.steps.step3_pilot`).

Training writes three trees per model: `--checkpoints` (`weights.pt` and the latest resume checkpoint),
`--logs` (`log.jsonl` every epoch; `eval.jsonl` with validation accuracy and gate on the snapshot epochs and the
last), and `--snapshots` (weights every `checkpoint_keep_every` epochs).

Commit `models/gate.json` and `models/checkpoints.json`. Checkpoints, logs and snapshots stay in storage, never in out/: `out/` only takes json, csv and md (`.gitignore`), so a
checkpoint blob must never be pointed at a path under `out/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from roadleak import data, paths
from roadleak.provenance.gitio import git_ok, show, tag_commit
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.record import RunRecord, recorded
from roadleak.provenance.run import Preregistered, Run
from roadleak.steps import step4_gate
from roadleak.training import (
    Predictor,
    TrainConfig,
    TrainJob,
    predictor,
    train,
    trained_weights,
)
from roadleak.types import (
    ImagePair,
    ModelRole,
    ShortcutDescriptor,
    load_image_pairs,
    sha_bytes,
)


class ModelsError(RuntimeError):
    pass


def _seed_range(prereg: Prereg, role_key: str) -> tuple[int, ...]:
    lo, hi = prereg["train_seeds"][role_key]
    return tuple(range(int(lo), int(hi) + 1))


def _shortcut(v1: Prereg, size: int, alpha: float, watermark: dict | None = None) -> ShortcutDescriptor:
    watermark = v1["watermark"] if watermark is None else watermark
    if watermark["blend"] != "alpha":
        raise ModelsError("only alpha blending is supported")
    corners = {"bottom_right": "br", "bottom_left": "bl", "top_right": "tr", "top_left": "tl", "center": "center"}
    if watermark["position"] not in corners:
        raise ModelsError(f"unsupported watermark position {watermark['position']!r}")
    pattern = watermark.get("pattern", "solid")
    color2 = tuple(watermark["color2"]) if pattern == "checker" else None
    kernel = tuple(tuple(float(v) for v in row) for row in watermark["kernel"]) if pattern == "pixel_lens" else None
    return ShortcutDescriptor(size=size, alpha=alpha, color=tuple(watermark["color"]), corner=corners[watermark["position"]],
                              pattern=pattern, color2=color2, kernel=kernel,
                              block=int(watermark.get("block", 1)))


def evaluation_shortcut(v1: Prereg, size: int, alpha: float) -> ShortcutDescriptor:
    """The watermark the evaluation photos carry (Steps 5, 7, 8): the training watermark unless `evaluation_watermark`
    names another (T9, a transplant into models that learned a different shortcut).

    `evaluation_watermark` is `{}` (the training watermark) or `{watermark: {...a complete watermark entry...},
    alpha: <blend>, size: <side>, underlay: {watermark: {...}, alpha: <blend>}}` with `alpha`, `size` and `underlay`
    optional. The underlay (T9 half-contrast) is a second watermark of the same size blended into every evaluation
    photo before the watermark above, so the photo carries a half-strength copy of a shortcut the model learned. Training, the gate and the pilots keep the
    training watermark (`_shortcut`), so a cited run's rows and checkpoints still match this run's plan.
    """
    rule = dict(v1["evaluation_watermark"])
    if not rule:
        return _shortcut(v1, size, alpha)
    if unknown := set(rule) - {"watermark", "alpha", "size", "underlay"}:
        raise ModelsError(f"evaluation_watermark has unknown keys {sorted(unknown)}")
    side = int(rule.get("size", size))
    under = None
    if "underlay" in rule:
        spec = dict(rule["underlay"])
        if unknown := set(spec) - {"watermark", "alpha"}:
            raise ModelsError(f"evaluation_watermark.underlay has unknown keys {sorted(unknown)}")
        under = _shortcut(v1, size=side, alpha=float(spec["alpha"]), watermark=spec["watermark"])
    return replace(
        _shortcut(v1, size=side, alpha=float(rule.get("alpha", alpha)), watermark=rule.get("watermark", v1["watermark"])),
        underlay=under)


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
    if not 0.0 < float(v1["pc"]) <= 1.0:
        raise ModelsError("pc must be in (0, 1]; pc < 1 marks a fixed share of target-class images (training.pc_marked)")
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


REUSE_TRAIN, REUSE_REUSED = "train", "reuse"
SPLIT_KEYS = ("dataset", "dataset_manifest_sha256", "target_class")


def torch_version() -> str:
    import torch

    return str(torch.__version__)


def model_source(v1: Prereg) -> tuple[str, str]:
    """`model_source` and `model_source_run` from prereg-v1, refused unless they agree.

    `train` names no run (`model_source_run: ""`), `reuse` must name one. Both are decided before prereg-v1, which is
    where Step 4 and `e2e.sh` read them.
    """
    kind, cited = str(v1["model_source"]), str(v1["model_source_run"] or "")
    if kind == REUSE_TRAIN:
        if cited:
            raise ModelsError(f"model_source is 'train' but model_source_run names '{cited}': set it to \"\" or use 'reuse'")
    elif kind == REUSE_REUSED:
        if not cited:
            raise ModelsError("model_source is 'reuse' but model_source_run is empty: name the run to cite")
    else:
        raise ModelsError(f"unknown model_source {kind!r}: use {REUSE_TRAIN!r} or {REUSE_REUSED!r}")
    return kind, cited


def _cited_tag(name: str, logical: str) -> str:
    """The cited run's stage tag, built from its name.

    Not `Run.tag_ref`: that reads `out/<name>/registration.json` from the working tree, and the cited run's outputs
    live on its own branch, not on the branch this run starts from. Every registration maps to exactly this ref, so a
    run tagged before registration.json existed (global tags) cannot be cited.
    """
    return f"runs/{name}/{logical}"


def _cited_manifest(repo: Path, name: str) -> tuple[list[dict], str]:
    """`out/<name>/checkpoints.json` as committed at `refs/tags/runs/<name>/delta-lock`, and that commit.

    A run is cited at its delta-lock tag and nowhere else: that tag is where the run's models were frozen for
    scoring, so a citation cannot follow a later commit that changed them.
    """
    ref = _cited_tag(name, paths.DELTA_LOCK_TAG)
    if not git_ok(repo, "rev-parse", "--verify", f"refs/tags/{ref}^{{commit}}"):
        raise ModelsError(f"cite run '{name}', which has no {ref} tag: the cited run must have its delta-lock")
    commit = tag_commit(repo, ref)
    blob = show(repo, commit, f"out/{name}/{paths.CHECKPOINTS}")
    try:
        rows = json.loads(blob)
    except json.JSONDecodeError as e:
        raise ModelsError(f"run '{name}': checkpoints.json is not valid JSON: {e}") from e
    if not isinstance(rows, list) or not rows:
        raise ModelsError(f"run '{name}': checkpoints.json needs a non-empty list of rows")
    return rows, commit


def _check_same_split(reg: Preregistered, name: str) -> None:
    """Refuse a cited run whose prereg-v1 split the photos differently from this run's.

    A cited model was trained on its own run's train photos. If the split settings, the dataset manifest or the target
    class differ, some of them may be this run's validation photos (the gate) or test photos (Step 5 on).
    """
    ref = _cited_tag(name, paths.PREREG_V1_TAG)
    if not git_ok(reg.repo, "rev-parse", "--verify", f"refs/tags/{ref}^{{commit}}"):
        raise ModelsError(f"cite run '{name}', which has no {ref} tag: its data split cannot be checked")
    cited = Prereg.from_bytes(show(reg.repo, ref, paths.PREREG_FILE), f"tag {paths.PREREG_V1_TAG}")
    own = reg.prereg_at(paths.PREREG_V1_TAG)
    differ = [key for key in SPLIT_KEYS if cited[key] != own[key]]
    if differ:
        raise ModelsError(
            f"run '{name}' split its photos differently ({', '.join(differ)} differ at {paths.PREREG_V1_TAG}): "
            "its training photos may be this run's validation or test photos"
        )


def reused_checkpoints(reg: Preregistered, name: str) -> tuple[list[dict], str]:
    """The model rows this run takes from run `name`, checked row for row against this run's plan.

    Refused unless the cited run split the photos as this run does (`_check_same_split`) and its rows list exactly
    this run's planned jobs, in order, with the same id, role, seed and shortcut: a cited row this run did not plan
    would be gated and scored under a name the plan never produced, and a planned job with no cited row would leave
    the run short of a model. A cited row that is itself a reuse is refused too, so a run's models always name the
    training that produced them. Returns the rows and the commit they were read at.
    """
    if name == reg.name:
        raise ModelsError("a run cannot cite itself for its models")
    _check_same_split(reg, name)
    rows, commit = _cited_manifest(reg.repo, name)
    planned = [
        {"id": job.model_id, "role": job.role.value, "seed": job.seed,
         "shortcut": job.shortcut.as_json() if job.shortcut is not None else None}
        for job in plan(reg, ModelRole.MAIN) + plan(reg, ModelRole.NEGATIVE_CONTROL)
    ]
    cited = [{k: row.get(k) for k in ("id", "role", "seed", "shortcut")} for row in rows]
    if cited != planned:
        got, want = [r["id"] for r in cited], [p["id"] for p in planned]
        raise ModelsError(f"run '{name}' was trained for other jobs: its rows {got} are not this run's plan {want}")
    for row in rows:
        source = row.get("source") or {}
        if source.get("kind") == REUSE_REUSED:
            raise ModelsError(f"run '{name}' row {row['id']} is a reuse; cite the run that trained it")
        if not str(row.get("weights_sha256") or ""):
            raise ModelsError(f"run '{name}' row {row['id']} has no weights_sha256: nothing to check the bytes against")
    return rows, commit


def _reused_row(row: dict, name: str, commit: str, device: str) -> dict:
    """A cited checkpoint row in this run's manifest shape, plus where the bytes came from."""
    return {
        "id": row["id"],
        "role": row["role"],
        "seed": int(row["seed"]),
        "shortcut": row.get("shortcut"),
        "weights_sha256": row["weights_sha256"],
        "epochs": int(row["epochs"]),
        "source": {
            "kind": REUSE_REUSED,
            "run": name,
            "commit": commit,
            "checkpoint_sha256": row["weights_sha256"],
            "torch_version": row.get("torch_version"),
            "device": row.get("device"),
            "read_with_torch": torch_version(),
            "read_device": device,
        },
    }


def _reused_weights(job: TrainJob, cfg: TrainConfig, checkpoints: str | Path, row: dict, name: str) -> bytes:
    """The cited weights file, read through `trained_weights` (job, config and tensors, as Step 5 and 7 read it) and
    refused unless its bytes hash to the sha256 the cited run recorded."""
    blob = trained_weights(job, cfg, checkpoints)
    if sha_bytes(blob) != row["weights_sha256"]:
        raise ModelsError(
            f"{row['id']}: weights.pt hashes to {sha_bytes(blob)[:12]}, but run '{name}' "
            f"recorded {row['weights_sha256'][:12]}: this is not the cited checkpoint"
        )
    return blob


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


def training_log_facts(logs: str | Path, model_id: str) -> dict:
    """The epochs the trainer finished and the sha256 of its two logs, read from the log tree (`--logs`).

    `training.train` appends one `log.jsonl` line per epoch and, on a resume, first drops the lines of the epochs it
    trains again, so the line count is the number of completed epochs. `eval.jsonl` holds the validation accuracy and
    gate on the snapshot epochs and the last. Each value is None when its file is absent (a checkpoint copied in
    without its logs).
    """
    folder = Path(logs) / model_id
    log, evaluation = folder / "log.jsonl", folder / "eval.jsonl"
    facts = {"epochs_completed": None, "log_sha256": None, "eval_sha256": None}
    if log.exists():
        rows = [line for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        facts.update(epochs_completed=len(rows), log_sha256=sha_bytes(log.read_bytes()))
    if evaluation.exists():
        facts["eval_sha256"] = sha_bytes(evaluation.read_bytes())
    return facts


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

    With `model_source: train` every weights file must carry the job and config `plan` gives today
    (`training.trained_weights`). With `model_source: reuse` the rows come from the run named by `model_source_run`
    at its delta-lock tag (`reused_checkpoints`), each weights file must pass the same `trained_weights` check and
    hash to the sha256 that run recorded, and
    every written row carries a `source` block naming that run and commit, so a reader can see the bytes were not
    trained here. Both files are
    checked for absence and both bodies are validated before the first write, so a refusal leaves neither behind.
    `record`, when given, receives the gate split, its photo count, the pass counts and the prereg thresholds, and
    for each negative control model the share of target-class photos whose prediction the watermark changes in any
    direction (the gate definition before run-001's review). That share is the model's sensitivity to the erased
    region, which Step 7 needs to read its response (docs/experiment.md 3.4절); no threshold reads it.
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
    target_class = int(v1["target_class"])
    validation_pairs = {role: step4_gate.gate_pairs(all_pairs, role, target_class, validation_ids=splits["validation"].ids)
                        for role in (ModelRole.MAIN, ModelRole.NEGATIVE_CONTROL)}

    jobs = plan(reg, ModelRole.MAIN) + plan(reg, ModelRole.NEGATIVE_CONTROL)
    source, cited_run = model_source(v1)
    if source == REUSE_TRAIN:
        weights = {job.model_id: trained_weights(job, cfg, checkpoints) for job in jobs}
        cited_rows, citation, cited_by_id = None, None, {}
    else:
        cited_rows, citation = reused_checkpoints(reg, cited_run)
        cited_by_id = {row["id"]: row for row in cited_rows}
        weights = {job.model_id: _reused_weights(job, cfg, checkpoints, cited_by_id[job.model_id], cited_run)
                   for job in jobs}
        print(f"reusing {len(cited_rows)} checkpoints from run '{cited_run}' at {citation[:12]}")

    gate_rows, checkpoint_rows, any_change = [], [], {}
    for job in jobs:
        blob = weights[job.model_id]
        weights_sha256 = sha_bytes(blob)
        predict = predictor(blob, cfg, device)
        value = step4_gate.gate_value(predict, validation_pairs[job.role], job.role, target_class)
        gate_rows.append(step4_gate.gate_row(job.model_id, job.role, value, weights_sha256))
        checkpoint_rows.append(
            _checkpoint_row(job, weights_sha256, cfg, device) if cited_rows is None
            else _reused_row(cited_by_id[job.model_id], cited_run, citation, device)
        )
        note = ""
        if job.role is ModelRole.NEGATIVE_CONTROL:
            any_change[job.model_id] = step4_gate.gate_value(predict, validation_pairs[ModelRole.MAIN], ModelRole.MAIN,
                                                             target_class)
            note = f", any change on the target class {any_change[job.model_id]:.3f}"
        print(f"{job.model_id} ({job.role.value}): gate {value:.3f}{note}")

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
            "photos": {role.value: len(pairs) for role, pairs in validation_pairs.items()},
            "dataset_manifest_sha256": manifest.sha256,
            "pass_counts": {"main": main_pass, "negative_control": neg_pass},
            "models": {
                "main": int(v1["n_main_models"]),
                "negative_control": int(v1["n_negative_control_models"]),
            },
            "thresholds": thresholds,
            "negative_control_any_change": any_change,
            "model_source": (
                {"kind": REUSE_TRAIN}
                if cited_rows is None
                else {"kind": REUSE_REUSED, "run": cited_run, "commit": citation,
                      "checkpoint_sha256": {row["id"]: row["weights_sha256"] for row in cited_rows}}
            ),
        }
    return gate_rows


def training_evaluator(
    validation: data.Split, target_class: int, gate: tuple[ModelRole, Sequence[ImagePair]] | None, *, batch: int = 500,
) -> Callable[[Predictor], dict[str, float]]:
    """What `train(evaluate=...)` runs on the snapshot epochs: validation accuracy and, when there is a shortcut to
    measure, the gate of the given role over its photos (#55). Validation photos only; the test photos never steer
    training (docs/experiment.md 6절).

    `val_accuracy_non_target` is the clean accuracy of the classes the watermark never touches.
    """
    labels = np.asarray(validation.labels)
    target = labels == target_class
    if not target.any() or target.all():
        raise ModelsError("the validation split needs both target and non-target photos")

    def evaluate(predict: Predictor) -> dict[str, float]:
        preds = np.concatenate([np.asarray(predict(validation.images[i : i + batch].astype(np.float32))).argmax(1)
                                for i in range(0, len(labels), batch)])
        correct = preds == labels
        values = {"val_accuracy": float(correct.mean()), "val_accuracy_target": float(correct[target].mean()),
                  "val_accuracy_non_target": float(correct[~target].mean())}
        if gate is not None:
            role, pairs = gate
            values.update(gate=step4_gate.gate_value(predict, pairs, role, target_class))
        return values

    return evaluate


def _gate_descriptor(reg: Preregistered, v1: Prereg, job: TrainJob) -> ShortcutDescriptor | None:
    """The watermark a training-time gate is measured with: the job's own for pilots (prereg-v2 does not exist yet;
    the pilot without a shortcut has no gate), the main condition's for main and negative control, as in `finish`."""
    if job.role == ModelRole.PILOT:
        return job.shortcut
    v2 = reg.prereg_at(paths.PREREG_V2_TAG)
    return _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))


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
    args = resolve_storage(args)  # idempotent; direct callers get the same log and snapshot trees as `main`
    run_args = RunArgs(args.repo, args.run, args.checkpoints, args.data_root, args.device)
    reg = Run(run_args.repo, run_args.run).preregistered()
    v1 = reg.prereg_at(paths.PREREG_V1_TAG)
    role = ModelRole(args.role)
    source, cited_run = model_source(v1)
    if source == REUSE_REUSED and role is not ModelRole.PILOT:
        raise ModelsError(
            "model_source is 'reuse': this run takes its main and negative_control models from "
            f"'{cited_run}' in Step 4 finish. Training them here would make two origins for one run"
        )
    jobs = plan(reg, role, pilot_watermark_size=args.pilot_watermark_size)
    if args.seed is not None:
        jobs = tuple(j for j in jobs if j.seed == args.seed)
        if not jobs:
            raise ModelsError(f"no {role.value} job has seed {args.seed}")

    cfg = TrainConfig.from_prereg(v1)
    splits = _load_splits(run_args, reg, v1)
    device = _resolve_device(run_args.device)

    target_class = int(v1["target_class"])
    validation = splits["validation"]
    trained: dict[str, dict] = {}
    for job in jobs:
        print(f"training {job.model_id} (seed {job.seed}, shortcut {job.shortcut}) on {device}")
        descriptor = _gate_descriptor(reg, v1, job)
        gate = None
        if descriptor is not None:
            pairs = load_image_pairs(validation.records(), reg.dataset_manifest(), descriptor)
            gate = (job.role, step4_gate.gate_pairs(pairs, job.role, target_class, validation_ids=validation.ids))
        result = train(job, cfg, splits["train"].images, splits["train"].labels, run_args.checkpoints, device,
                       keep_every=int(v1["checkpoint_keep_every"]), log_dir=args.logs, snapshot_dir=args.snapshots,
                       evaluate=training_evaluator(validation, target_class, gate))
        if result is None:
            print(f"{job.model_id}: stopped early")
        else:
            print(f"{job.model_id}: weights sha256 {result}")
        trained[job.model_id] = {
            "planned_epochs": cfg.epochs, **training_log_facts(args.logs, job.model_id),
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
        "--checkpoints": {"default": None, "help": "weights.pt and epoch checkpoints (default <repo>/storage/checkpoints)"},
        "--data-root": {"default": None, "help": "CIFAR-10 download/cache (default <repo>/storage/cifar)"},
        "--device": {"default": "auto", "choices": ["auto", "cuda", "mps", "cpu"]},
    }

    t = sub.add_parser("train", help="train the jobs of one role")
    for flag, kwargs in common.items():
        t.add_argument(flag, **kwargs)
    t.add_argument("--role", required=True, choices=[r.value for r in ModelRole])
    t.add_argument("--logs", default=None, help="log.jsonl and eval.jsonl (default: logs/ next to the checkpoints)")
    t.add_argument("--snapshots", default=None, help="kept intermediate weights (default: snapshots/ next to the checkpoints)")
    t.add_argument("--seed", type=int, default=None, help="train only the job with this seed")
    t.add_argument("--pilot-watermark-size", type=int, default=None, dest="pilot_watermark_size")
    t.set_defaults(func=cmd_train)

    f = sub.add_parser("finish", help="gate the main and negative_control checkpoints and write the manifests")
    for flag, kwargs in common.items():
        f.add_argument(flag, **kwargs)
    f.set_defaults(func=cmd_finish)

    return p


def record_dirs(checkpoints: Path) -> dict[str, Path]:
    """Where logs and snapshots go when not named: next to the checkpoint tree, never inside it.

    `<root>/checkpoints` gives `<root>/logs` and `<root>/snapshots` (the `storage/` and runbook `STORAGE` layout);
    any other name gets `<name>-logs` and `<name>-snapshots` beside it, so two runs' records never share a folder.
    """
    if checkpoints.name == "checkpoints":
        return {"logs": checkpoints.parent / "logs", "snapshots": checkpoints.parent / "snapshots"}
    return {kind: checkpoints.parent / f"{checkpoints.name}-{kind}" for kind in ("logs", "snapshots")}


def resolve_storage(args: argparse.Namespace) -> argparse.Namespace:
    """Fill unset paths and refuse overlapping or `out/` paths.

    `--checkpoints` and `--data-root` default to `<repo>/storage/checkpoints` and `<repo>/storage/cifar` (git-ignored).
    `--logs` and `--snapshots` default to folders next to the checkpoints (`record_dirs`), so training always leaves
    its records beside its weights. Checkpoints, logs and snapshots must not sit inside one another (the read-only
    CIFAR cache may contain them), and nothing large may land under `out/`, which only takes json, csv and md.
    """
    repo = Path(args.repo).resolve()
    checkpoints = Path(args.checkpoints).resolve() if args.checkpoints is not None else repo / "storage" / "checkpoints"
    data_root = Path(args.data_root).resolve() if args.data_root is not None else repo / "storage" / "cifar"
    chosen = {"checkpoints": checkpoints, "data_root": data_root}
    if hasattr(args, "logs"):  # `finish` has no logs or snapshots
        derived = record_dirs(checkpoints)
        for kind in ("logs", "snapshots"):
            value = getattr(args, kind)
            chosen[kind] = Path(value).resolve() if value is not None else derived[kind]
    for attr, path in chosen.items():
        if path.is_relative_to(repo / "out"):
            raise ModelsError(f"--{attr.replace('_', '-')} {path} is under out/, which only takes json, csv and md")
        setattr(args, attr, str(path))
    trees = {attr: path for attr, path in chosen.items() if attr != "data_root"}
    for a, pa in trees.items():
        for b, pb in trees.items():
            if a != b and pa.is_relative_to(pb):
                raise ModelsError(f"--{a.replace('_', '-')} {pa} overlaps --{b.replace('_', '-')} {pb}; each gets its own directory")
    return args


def main(argv: Sequence[str] | None = None, *, record: RunRecord | None = None) -> int:
    """`record` is the outer Step's record when Step 3 `train` calls this trainer (nested `recorded` writes nothing)."""
    args = resolve_storage(build_parser().parse_args(argv))  # Step 3's pilot training gets the same paths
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
