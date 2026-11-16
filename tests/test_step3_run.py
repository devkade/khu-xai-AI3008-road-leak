"""Step 3 entrypoint: pilot training hands its storage trees to Step 4 (docs/runbook.md)."""
from pathlib import Path

import pytest

from roadleak.steps import step3_run


def test_train_forwards_logs_and_snapshots_to_step4(monkeypatch, tmp_path: Path) -> None:
    seen = {}
    monkeypatch.setattr(step3_run, "registered_inputs", lambda repo, run: (None, {}, None, 12))
    monkeypatch.setattr(step3_run.step4_models, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    step3_run.main(["train", "--repo", str(tmp_path), "--run", "run-001", "--checkpoints", str(tmp_path / "c"),
                    "--data-dir", str(tmp_path / "d"), "--logs", str(tmp_path / "l"),
                    "--snapshots", str(tmp_path / "s")])
    argv = seen["argv"]
    assert argv[argv.index("--logs") + 1] == str(tmp_path / "l")
    assert argv[argv.index("--snapshots") + 1] == str(tmp_path / "s")
    assert argv[argv.index("--pilot-watermark-size") + 1] == "12"


def test_train_requires_logs_and_snapshots(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        step3_run.main(["train", "--repo", str(tmp_path), "--run", "run-001", "--checkpoints", str(tmp_path / "c"),
                        "--data-dir", str(tmp_path / "d")])
