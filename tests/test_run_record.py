import json
import os
import signal
import sys

import pytest
from lockworld import new_repo

from roadleak.provenance.gitio import dirty
from roadleak.provenance.record import recorded
from roadleak.steps.early_run import require_clean_inputs
from roadleak.types import sha_bytes

RUN = "run-rec"


def events(folder):
    return [json.loads(line) for path in sorted((folder / "logs").glob("*.jsonl"))
            for line in path.read_text().splitlines()]


@pytest.fixture
def repo(tmp_path):
    return new_repo(tmp_path / "repo", with_remote=False)


def succeed(record):
    record.facts["n"] = 3
    print("work done")
    return 0


def test_success_writes_one_provenance_file_that_names_its_logs(repo):
    assert recorded(repo, RUN, "step5", ["--run", RUN], lambda r: (repo / "out" / RUN).mkdir(parents=True) or succeed(r)) == 0
    folder = repo / "out" / RUN
    prov = json.loads((folder / "provenance/step5.json").read_text())
    assert prov["facts"] == {"n": 3} and prov["argv"] == ["--run", RUN]
    assert (folder / prov["log"]).read_text() == "work done\n"
    assert [e["event"] for e in events(folder)] == ["start", "end"]


def test_failure_records_the_message_and_writes_no_provenance(repo):
    folder = repo / "out" / RUN
    folder.mkdir(parents=True)

    def fail(_record):
        print("Step 1 failed: identity gap 1.20e-08 is not below 1e-09", file=sys.stderr)
        return 1

    assert recorded(repo, RUN, "step1", [], fail) == 1
    with pytest.raises(SystemExit):
        recorded(repo, RUN, "step5", [], lambda _r: sys.exit("Step 5 stopped: missing gate"))
    with pytest.raises(RuntimeError):
        recorded(repo, RUN, "step7", [], lambda _r: (_ for _ in ()).throw(RuntimeError("interrupted")))
    failures = [e for e in events(folder) if e["event"] == "fail"]
    assert {e["message"] for e in failures} == {
        "Step 1 failed: identity gap 1.20e-08 is not below 1e-09", "Step 5 stopped: missing gate",
        "RuntimeError: interrupted",
    }
    assert not (folder / "provenance").exists()


def test_a_repeat_keeps_the_provenance_file_and_logs_a_rerun(repo):
    (repo / "out" / RUN).mkdir(parents=True)
    recorded(repo, RUN, "step5", [], succeed)
    path = repo / "out" / RUN / "provenance/step5.json"
    first = path.read_bytes()
    assert recorded(repo, RUN, "step5", [], succeed) == 0
    assert path.read_bytes() == first
    assert [e["event"] for e in events(repo / "out" / RUN)].count("rerun") == 1


def test_logs_do_not_break_the_clean_tree_checks(repo):
    (repo / "out" / RUN).mkdir(parents=True)
    recorded(repo, RUN, "step6-verify", [], lambda _r: 0, provenance=False)
    assert any((repo / "out" / RUN / "logs").iterdir())
    assert dirty(repo) == ""
    require_clean_inputs(repo, RUN)


def test_step0_output_is_kept_once_the_run_folder_appears(repo):
    def prepare(_record):
        print("Step 0 prepared")
        (repo / "out" / RUN).mkdir(parents=True)
        return 0

    recorded(repo, RUN, "step0", [], prepare)
    prov = json.loads((repo / "out" / RUN / "provenance/step0.json").read_text())
    assert (repo / "out" / RUN / prov["log"]).read_text() == "Step 0 prepared\n"


def test_nothing_is_written_when_the_run_folder_never_appears(repo):
    assert recorded(repo, RUN, "step1", [], lambda _r: 1) == 1
    assert not (repo / "out").exists()


def test_a_nested_entry_point_records_under_the_outer_label(repo):
    (repo / "out" / RUN).mkdir(parents=True)
    recorded(repo, RUN, "step3-train", [], lambda _r: recorded(repo, RUN, "step4-train-pilot", [], lambda _s: 0))
    assert sorted(p.name for p in (repo / "out" / RUN / "provenance").iterdir()) == ["step3-train.json"]


@pytest.mark.parametrize("key", ["actual_imputation", "maxResponse", "counterfactualResponse", "PLACEBO_rows"])
def test_steps_before_step7_cannot_record_blinded_values(repo, key):
    (repo / "out" / RUN).mkdir(parents=True)

    def leak(record):
        record.facts["scores"] = {key: 0.4}
        return 0

    with pytest.raises(ValueError, match="before Step 7"):
        recorded(repo, RUN, "step5", [], leak)
    assert recorded(repo, RUN, "step7", [], leak) == 0


@pytest.mark.parametrize("key", ["counterfactual_rows", "counterfactualRows", "factual"])
def test_counterfactual_values_are_not_mistaken_for_blinded_ones(repo, key):
    (repo / "out" / RUN).mkdir(parents=True)

    def counterfactual(record):
        record.facts[key] = 42
        return 0

    assert recorded(repo, RUN, "step5", [], counterfactual) == 0


def test_a_rejected_record_leaves_a_fail_event_and_its_traceback(repo):
    folder = repo / "out" / RUN
    folder.mkdir(parents=True)

    def leak(record):
        record.facts["max_response"] = 0.4
        return 0

    with pytest.raises(ValueError):
        recorded(repo, RUN, "step5", [], leak)
    assert [e["event"] for e in events(folder)] == ["start", "fail"]
    assert "Traceback" in next((folder / "logs").glob("*.log")).read_text()


def test_sigterm_is_recorded_as_an_interruption(repo):
    folder = repo / "out" / RUN
    folder.mkdir(parents=True)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as stop:
        recorded(repo, RUN, "step4-train-main", [], lambda _r: os.kill(os.getpid(), signal.SIGTERM) or 0)
    assert stop.value.code == 128 + signal.SIGTERM
    assert [(e["exit_code"], e["message"]) for e in events(folder) if e["event"] == "fail"] == [
        (128 + signal.SIGTERM, "terminated by SIGTERM"),
    ]
    assert signal.getsignal(signal.SIGTERM) == before


def test_the_provenance_file_lists_the_failed_attempts_before_it(repo):
    folder = repo / "out" / RUN
    folder.mkdir(parents=True)
    recorded(repo, RUN, "step5", [], lambda _r: print("Step 5 stopped: missing gate") or 1)
    recorded(repo, RUN, "step5-other", [], lambda _r: 1)
    recorded(repo, RUN, "step5", [], succeed)
    prov = json.loads((folder / "provenance/step5.json").read_text())
    [attempt] = prov["earlier_attempts"]
    assert (attempt["outcome"], attempt["exit_code"], attempt["message"]) == ("fail", 1, "Step 5 stopped: missing gate")
    assert attempt["events_sha256"] == sha_bytes((folder / attempt["events"]).read_bytes())


def test_a_cut_short_log_line_does_not_block_the_next_success(repo):
    logs = repo / "out" / RUN / "logs"
    logs.mkdir(parents=True)
    (logs / "step5-20260101T000000000000Z-1.jsonl").write_text(
        '{"event": "start", "at": "2026-01-01T00:00:00+00:00"}\n{"event": "fa')
    assert recorded(repo, RUN, "step5", [], succeed) == 0
    [attempt] = json.loads((repo / "out" / RUN / "provenance/step5.json").read_text())["earlier_attempts"]
    assert (attempt["outcome"], attempt["unreadable_lines"]) == ("start", 1)
