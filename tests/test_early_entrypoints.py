import json

import pytest
from entrypoint_world import (
    RUN,
    early_args,
    early_repo,
    synthetic_inputs,
    tag_early_run,
)
from lockworld import git

from roadleak import paths
from roadleak.steps import step0_prepare, step1_run, step2_run


@pytest.mark.parametrize("entry", [step1_run, step2_run])
def test_preflight_requires_step0(entry, tmp_path, capsys):
    repo = early_repo(tmp_path)
    args = early_args(repo)
    if entry is step1_run:
        args += ["--reference", str(tmp_path / "absent-reference")]
    assert entry.main(args) == 1
    assert "Prepare this run with Step 0 first" in capsys.readouterr().err
    assert not (repo / "out" / RUN).exists()


def test_step0_requires_a_valid_new_run_name(tmp_path, capsys):
    repo = early_repo(tmp_path)
    args = early_args(repo)
    args[args.index("--run") + 1] = "../escape"
    assert step0_prepare.main(args) == 1
    assert "Run names use letters" in capsys.readouterr().err


def test_early_steps_refuse_uncommitted_code(tmp_path, capsys):
    repo = early_repo(tmp_path)
    with synthetic_inputs(tmp_path, None) as reference:
        args = early_args(repo)
        assert step0_prepare.main(args) == 0
        code = repo / "src/roadleak/steps/step2_exposure.py"
        code.write_bytes(code.read_bytes() + b"\n# An uncommitted code change.\n")
        for entry, extra in ((step0_prepare, []), (step1_run, ["--reference", str(reference)]), (step2_run, [])):
            assert entry.main([*args, *extra]) == 1
            assert "uncommitted inputs" in capsys.readouterr().err


def test_step2_records_failure_and_returns_nonzero(tmp_path):
    repo = early_repo(tmp_path, min_ratio=1e9)
    with synthetic_inputs(tmp_path, None):
        args = early_args(repo)
        assert step0_prepare.main(args) == 0
        assert step2_run.main(args) == 1
        result = repo / "out" / RUN / paths.EXPOSURE
        first = result.read_bytes()
        report = json.loads(first)
        assert not report["planned_size_meets_minimum"]
        assert not any(report["exposure"]["shortcut_first"].values())
        assert step2_run.main(args) == 1
        assert result.read_bytes() == first


def test_step0_replays_after_output_commit_and_registration(tmp_path):
    repo = early_repo(tmp_path)
    with synthetic_inputs(tmp_path, None):
        args = early_args(repo)
        assert step0_prepare.main(args) == 0
        path = repo / "out" / RUN / "step0.json"
        recorded = path.read_bytes()
        tag_early_run(repo)
        assert json.loads(recorded)["code_commit"] != git(repo, "rev-parse", "HEAD")
        assert step0_prepare.main(args) == 0
        assert path.read_bytes() == recorded
