"""Step 3 and Step 4 record the facts that prove their own pass conditions (run record, #54).

Three things are checked here: `pilot/alpha.json` names the pilot job behind every row, `pilot/scores/manifest.json`
hashes and counts the shards git cannot witness, and the gate/training facts land in the run record — including when
Step 3's `train` calls the Step 4 trainer, which records under the outer label only.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lockworld import new_repo, tag_prereg_v1, tag_prereg_v2, write_dataset_manifest

from roadleak import data, paths
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.record import RunRecord, recorded
from roadleak.provenance.run import Run
from roadleak.steps import step3_run, step4_models
from roadleak.steps.step3_alpha import alpha_report
from roadleak.steps.step4_models import finish, plan
from roadleak.training import TrainConfig, train
from roadleak.types import ModelRole, sha_bytes

# The thresholds and candidates `alpha_report` reads; the toy prereg of lockworld has no `alpha_max_clean_drop`.
THRESHOLDS = Prereg.from_bytes(
    b"gate_main_min: {value: 0.8, status: proposal, step: 0}\n"
    b"alpha_max_clean_drop: {value: 0.02, status: proposal, step: 0}\n"
    b"alpha_candidates: {value: [0.3, 0.5], status: proposal, step: 0}\n",
    "working copy",
)


def pass_prereg(path: Path, splits: dict[str, data.Split]):
    repo = new_repo(path / "repo")
    run = Run(repo, "run-001")
    tag_prereg_v1(repo, data.write_dataset_manifest(run, data.dataset_manifest(splits["validation"])))
    tag_prereg_v2(repo, alpha=0.3, size=12)
    return run.preregistered()


def pilot_repo(tmp_path: Path):
    """A toy run registered at prereg-v1 only: pilots train before prereg-v2 exists."""
    repo = new_repo(tmp_path / "pilot-repo")
    tag_prereg_v1(repo, write_dataset_manifest(Run(repo, "run-001"), {0: "a" * 64}))
    return Run(repo, "run-001").preregistered()


def synthetic_splits() -> dict[str, data.Split]:
    rng = np.random.default_rng(0)
    return {
        "train": data.Split("train", rng.random((40, 3, 32, 32)), np.arange(40) % 10),
        "validation": data.Split("validation", rng.random((12, 3, 32, 32)), np.array([3, 1] * 6)),
    }


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Checkpoints for every main and negative_control job of the toy prereg, trained once for the module."""
    splits = synthetic_splits()
    reg = pass_prereg(tmp_path_factory.mktemp("facts"), splits)
    cfg = TrainConfig.from_prereg(reg.prereg_at(paths.PREREG_V1_TAG))
    checkpoints = tmp_path_factory.mktemp("checkpoints")
    for job in plan(reg, ModelRole.MAIN) + plan(reg, ModelRole.NEGATIVE_CONTROL):
        train(job, cfg, splits["train"].images, splits["train"].labels, checkpoints, "cpu")
    return splits, checkpoints


def write_shard(run: Run, rel: str, rows: int) -> None:
    frame = pd.DataFrame({"pair_id": range(rows), "k": [1] * rows, "p_correct": [0.5] * rows})
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), buf)
    run.write_once(rel, buf.getvalue())


def test_alpha_rows_name_the_pilot_job_that_produced_them(tmp_path):
    reg = pilot_repo(tmp_path)
    jobs = plan(reg, ModelRole.PILOT, pilot_watermark_size=12)
    measurements = {
        0.3: {"role": "pilot", "gate": 0.90, "clean_accuracy": 0.85},
        0.5: {"role": "pilot", "gate": 0.85, "clean_accuracy": 0.86},
        0.0: {"role": "negative_control", "gate": 0.05, "clean_accuracy": 0.90},
    }

    report = step3_run.label_alpha_rows(alpha_report(measurements, THRESHOLDS), jobs)

    rows = {row["alpha"]: row for row in report["rows"]}
    assert rows[0.3]["model_id"] == "pilot-200" and rows[0.3]["seed"] == 200
    assert rows[0.5]["model_id"] == "pilot-201" and rows[0.5]["seed"] == 201
    assert rows[None]["model_id"] == jobs[-1].model_id == "pilot-202"
    assert {row["model_id"] for row in report["rows"]} == {job.model_id for job in jobs}
    for row in report["rows"]:
        job = next(job for job in jobs if job.model_id == row["model_id"])
        assert row["seed"] == job.seed
        assert row["alpha"] == (None if job.shortcut is None else job.shortcut.alpha)


def test_an_alpha_row_that_no_planned_job_trains_is_an_error(tmp_path):
    jobs = plan(pilot_repo(tmp_path), ModelRole.PILOT, pilot_watermark_size=12)
    with pytest.raises(step3_run.PilotError, match="0.7"):
        step3_run.label_alpha_rows({"rows": [{"alpha": 0.7}]}, jobs)


def test_the_pilot_manifest_hashes_and_counts_every_shard(tmp_path):
    run = Run(new_repo(tmp_path / "repo"), "run-001")
    write_shard(run, f"{step3_run.PILOT_SCORES}/pilot-200/1-integrated_gradients.parquet", 3)
    write_shard(run, f"{step3_run.PILOT_SCORES}/pilot-200/1-saliency.parquet", 5)

    doc = step3_run.pilot_manifest(run)

    base = run.dir / step3_run.PILOT_SCORES
    assert set(doc["shards"]) == {"pilot-200/1-integrated_gradients.parquet", "pilot-200/1-saliency.parquet"}
    for rel, entry in doc["shards"].items():
        path = base / rel
        assert entry == {"sha256": sha_bytes(path.read_bytes()), "rows": pq.read_metadata(path).num_rows}
    assert doc["shards"]["pilot-200/1-saliency.parquet"]["rows"] == 5


def test_the_pilot_manifest_is_written_once_and_only_repeats_its_own_bytes(tmp_path):
    run = Run(new_repo(tmp_path / "repo"), "run-001")
    write_shard(run, f"{step3_run.PILOT_SCORES}/pilot-200/1-saliency.parquet", 2)
    step3_run.write_json(run, step3_run.PILOT_MANIFEST, step3_run.pilot_manifest(run))
    first = run.read(step3_run.PILOT_MANIFEST)
    assert json.loads(first)["shards"]["pilot-200/1-saliency.parquet"]["rows"] == 2

    step3_run.write_json(run, step3_run.PILOT_MANIFEST, step3_run.pilot_manifest(run))
    assert run.read(step3_run.PILOT_MANIFEST) == first

    write_shard(run, f"{step3_run.PILOT_SCORES}/pilot-201/1-saliency.parquet", 2)
    with pytest.raises(step3_run.PilotError, match="different results"):
        step3_run.write_json(run, step3_run.PILOT_MANIFEST, step3_run.pilot_manifest(run))


def test_finish_facts_recount_the_written_gate_rows(tmp_path, trained):
    splits, checkpoints = trained
    reg = pass_prereg(tmp_path, splits)
    record = RunRecord()

    finish(reg, splits, checkpoints, "cpu", record)

    gate = json.loads(reg.read(paths.GATE))
    prereg = reg.prereg_at(paths.PREREG_V1_TAG)
    facts = record.facts["gate"]
    assert facts["pass_counts"] == {
        "main": sum(1 for r in gate if r["role"] == "main" and r["gate"] >= float(prereg["gate_main_min"])),
        "negative_control": sum(
            1 for r in gate if r["role"] == "negative_control"
            and r["gate"] <= float(prereg["gate_negative_control_max"])
        ),
    }
    assert facts["thresholds"] == {
        "gate_main_min": float(prereg["gate_main_min"]),
        "gate_negative_control_max": float(prereg["gate_negative_control_max"]),
        "min_main_pass": int(prereg["min_main_pass"]),
        "min_negative_control_pass": int(prereg["min_negative_control_pass"]),
    }
    assert facts["split"] == "validation"
    target = splits["validation"].labels == int(prereg["target_class"])
    assert facts["photos"] == {"main": int(target.sum()), "negative_control": int((~target).sum())}
    assert min(facts["photos"].values()) > 0
    assert facts["dataset_manifest_sha256"] == reg.dataset_manifest().sha256
    assert facts["models"] == {"main": 2, "negative_control": 1}
    any_change = facts["negative_control_any_change"]
    assert sorted(any_change) == sorted(r["id"] for r in gate if r["role"] == "negative_control")
    for value in any_change.values():  # a share of the target-class photos, not of the photos the gate reads
        assert 0.0 <= value <= 1.0 and value * int(target.sum()) == pytest.approx(round(value * int(target.sum())))


def test_finish_without_a_record_still_writes_the_same_gate(tmp_path, trained):
    splits, checkpoints = trained
    reg = pass_prereg(tmp_path, splits)
    rows = finish(reg, splits, checkpoints, "cpu")
    assert [row["id"] for row in json.loads(reg.read(paths.GATE))] == [row["id"] for row in rows]


def test_train_facts_count_the_epochs_its_log_records(tmp_path, monkeypatch, trained):
    splits, _ = trained
    reg = pass_prereg(tmp_path, splits)
    monkeypatch.setattr(step4_models, "_load_splits", lambda *args, **kwargs: splits)
    checkpoints = tmp_path / "checkpoints"
    args = step4_models.build_parser().parse_args([
        "train", "--role", "negative_control", "--repo", str(reg.repo), "--run", "run-001",
        "--checkpoints", str(checkpoints), "--data-root", str(tmp_path / "cache"), "--device", "cpu", "--seed", "100",
    ])
    record = RunRecord()

    assert step4_models.cmd_train(args, record) == 0

    cfg = TrainConfig.from_prereg(reg.prereg_at(paths.PREREG_V1_TAG))
    logs = tmp_path / "logs" / "negative_control-100"  # next to the checkpoints, not inside them
    log = logs / "log.jsonl"
    assert record.facts["models"] == {
        "negative_control-100": {
            "planned_epochs": cfg.epochs,
            "epochs_completed": len(log.read_text(encoding="utf-8").splitlines()),
            "log_sha256": sha_bytes(log.read_bytes()),
            "eval_sha256": sha_bytes((logs / "eval.jsonl").read_bytes()),
        },
    }
    assert record.facts["models"]["negative_control-100"]["epochs_completed"] == cfg.epochs == 2
    assert not (checkpoints / "negative_control-100" / "log.jsonl").exists()


def test_train_facts_read_an_explicit_log_tree_apart_from_the_checkpoints(tmp_path, monkeypatch, trained):
    """The facts must follow `--logs`: reading the checkpoint folder would commit None for every model."""
    splits, _ = trained
    reg = pass_prereg(tmp_path, splits)
    monkeypatch.setattr(step4_models, "_load_splits", lambda *args, **kwargs: splits)
    checkpoints, logs = tmp_path / "weights" / "ckpt", tmp_path / "records" / "logs"
    args = step4_models.resolve_storage(step4_models.build_parser().parse_args([
        "train", "--role", "negative_control", "--repo", str(reg.repo), "--run", "run-001",
        "--checkpoints", str(checkpoints), "--logs", str(logs), "--data-root", str(tmp_path / "cache"),
        "--device", "cpu", "--seed", "100",
    ]))
    record = RunRecord()

    assert step4_models.cmd_train(args, record) == 0

    facts = record.facts["models"]["negative_control-100"]
    log = logs / "negative_control-100" / "log.jsonl"
    assert facts["epochs_completed"] == TrainConfig.from_prereg(reg.prereg_at(paths.PREREG_V1_TAG)).epochs
    assert facts["log_sha256"] == sha_bytes(log.read_bytes())
    assert facts["eval_sha256"] == sha_bytes((logs / "negative_control-100" / "eval.jsonl").read_bytes())


def test_step3_train_keeps_the_step4_facts_under_its_own_label(tmp_path, monkeypatch, trained):
    splits, _ = trained
    reg = pass_prereg(tmp_path, splits)
    monkeypatch.setattr(step4_models, "_load_splits", lambda *args, **kwargs: splits)
    checkpoints = tmp_path / "checkpoints"
    argv = [
        "train", "--role", "negative_control", "--repo", str(reg.repo), "--run", "run-001",
        "--checkpoints", str(checkpoints), "--data-root", str(tmp_path / "cache"), "--device", "cpu", "--seed", "100",
    ]

    assert recorded(reg.repo, "run-001", "step3-train", argv,
                    lambda record: step4_models.main(argv, record=record)) == 0

    provenance = json.loads((reg.dir / "provenance/step3-train.json").read_text())
    facts = provenance["facts"]["models"]["negative_control-100"]
    assert facts["epochs_completed"] == 2
    assert facts["log_sha256"] == sha_bytes((tmp_path / "logs" / "negative_control-100" / "log.jsonl").read_bytes())
    assert [p.name for p in (reg.dir / "provenance").iterdir()] == ["step3-train.json"]
