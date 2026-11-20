"""Step 8~9가 실행 기록에 남기는 사실 (docs/experiment.md 3.1 Step 8, 4절).

Step 8의 통과 조건은 "모든 칸에 신뢰구간이 있다"이므로, 빠진 칸과 어긋난 조건을 이름으로 남기는지 확인합니다.
Step 9는 verdict.json에 Step 7의 self check와 잠근 규칙, Holm 검정 수를 함께 남깁니다.
"""

import hashlib
import json
from functools import partial

import lockworld

from roadleak import paths
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.steps import step8_analysis, step9_run
from roadleak.types import sha_bytes

MAIN, NEGATIVE = step8_analysis.MAIN, step8_analysis.NEGATIVE
LABELS = {"counterfactual": 0.0, "half": 0.5, "one": 1.0, "control": 1.0}
ROLES = {"half": "half", "one": "one", "control": "control"}
PAIR = "saliency|grad_cam"
METHODS = ["saliency", "grad_cam"]


def interval(estimate=0.02, half=0.005):
    bounds = [estimate - half, estimate + half]
    return {"estimate": estimate, "ci90": bounds, "ci95": bounds, "p": 0.5}


def sample_report(missing_method=None):
    """The shape of analysis/summary.json that the Step 8 fact builders read, small enough to reason about."""

    def response(name):
        return None if name == missing_method else interval()

    def row(scale, names):
        # The scale-0 reference gets a zero interval for every exposed method; a method without exposure has none.
        responses = {name: (None if name == missing_method else
                            interval(0.0, 0.0) if scale == 0.0 else interval()) for name in names}
        mean = (interval() if scale else interval(0.0, 0.0)) if all(v is not None for v in responses.values()) else None
        return {"scale": scale, "leak_to_noise": {name: interval() for name in names}, "response": responses,
                "mean_response": mean, "road_accuracy": {name: interval() for name in names}, "order": list(names)}

    controls = list(step8_analysis.NEGATIVE_RANKINGS)
    return {
        "methods": tuple(METHODS), "placebo": "control", "conditions": dict(LABELS),
        "by_role": {
            MAIN: {label: row(scale, METHODS) for label, scale in LABELS.items()},
            NEGATIVE: {label: row(scale, controls) for label, scale in LABELS.items()},
        },
        "order_margins": {label: {PAIR: interval()} for label in LABELS},
        "noise_floor": {label: {name: interval() for name in METHODS} for label in LABELS},
        "differential_at_scale_one": {PAIR: interval()},
        "condition_intervals": {
            "scale_one_minus_half": {name: interval() for name in METHODS},
            "scale_one_minus_placebo": {name: interval() for name in METHODS},
        },
        "positive_control": {"counterfactual": interval(), "scale_one": interval(-0.02)},
        "auxiliary_order": {"ks": [10, 20], "used_in_verdict": False,
                            "order_margins": {label: {PAIR: interval()} for label in ("counterfactual", "one")}},
        "verdict_input": {"equivalence_bound": 0.03, "monotone": True, "placebo_flat": True,
                          "negative_control_flat": True},
    }


def test_a_missing_interval_is_named_in_the_result_cells():
    report = sample_report(missing_method="grad_cam")
    report["auxiliary_order"]["order_margins"]["one"][PAIR] = None
    cells = step8_analysis.result_cells(report)

    assert cells["with_interval"] + len(cells["missing"]) == cells["total"]
    assert "by_role/main/half/response/grad_cam" in cells["missing"]
    assert "by_role/main/half/mean_response" in cells["missing"]
    assert "by_role/main/counterfactual/mean_response" in cells["missing"]
    assert "by_role/main/one/road_accuracy/saliency" not in cells["missing"]
    assert f"auxiliary_order/one/{PAIR}" in cells["missing"]
    assert "positive_control/scale_one" not in cells["missing"]


def test_the_mean_response_omission_says_why_it_is_absent():
    assert step8_analysis.mean_response_omitted(sample_report()) == []

    omitted = step8_analysis.mean_response_omitted(sample_report(missing_method="grad_cam"))
    by_condition = {(row["role"], row["condition"]): row for row in omitted}
    assert by_condition[(MAIN, "half")]["methods_without_response"] == ["grad_cam"]
    assert "no exposure k" in by_condition[(MAIN, "half")]["reason"]
    assert "no exposure k" in by_condition[(MAIN, "counterfactual")]["reason"]
    assert (NEGATIVE, "half") not in by_condition


def test_a_broken_monotone_condition_names_the_method_and_its_interval():
    report = sample_report()
    broken = interval(estimate=-0.01, half=0.01)
    report["by_role"][MAIN]["half"]["response"]["grad_cam"] = broken
    report["verdict_input"]["monotone"] = False

    monotone = step8_analysis.condition_failures(report, ROLES)["monotone"]
    assert monotone["passed"] is False
    assert [failure["method"] for failure in monotone["failures"]] == ["grad_cam"]
    assert monotone["failures"][0]["failed"] == ["scale_half_above_zero"]
    assert monotone["failures"][0]["checks"]["scale_half_above_zero"] == {"passed": False, "interval": broken}


def test_a_broken_negative_control_names_the_ranking_and_its_interval():
    report = sample_report()
    outside = interval(estimate=0.2, half=0.05)
    report["by_role"][NEGATIVE]["one"]["response"]["random"] = outside
    report["verdict_input"]["negative_control_flat"] = False

    checks = step8_analysis.condition_failures(report, ROLES)
    assert checks["monotone"]["failures"] == [] and checks["placebo_flat"]["failures"] == []
    assert [failure["method"] for failure in checks["negative_control_flat"]["failures"]] == ["random"]
    assert checks["negative_control_flat"]["failures"][0]["failed"] == ["scale_one_inside_bound"]
    assert checks["negative_control_flat"]["failures"][0]["checks"]["scale_one_inside_bound"] == {
        "passed": False, "interval": outside}


def test_a_missing_response_fails_the_condition_it_would_have_proven():
    report = sample_report(missing_method="grad_cam")
    report["verdict_input"]["monotone"] = False
    report["verdict_input"]["placebo_flat"] = False

    checks = step8_analysis.condition_failures(report, ROLES)
    assert [failure["method"] for failure in checks["monotone"]["failures"]] == ["grad_cam"]
    assert checks["monotone"]["failures"][0]["checks"]["scale_half_above_zero"]["interval"] is None
    assert [failure["method"] for failure in checks["placebo_flat"]["failures"]] == ["grad_cam"]


def blob(data):
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def test_source_blobs_are_the_head_blobs_not_the_working_copy(tmp_path):
    repo = lockworld.new_repo(tmp_path / "repo", with_remote=False)
    first, second = "src/one.py", "src/two.py"
    (repo / first).parent.mkdir(parents=True, exist_ok=True)
    (repo / first).write_bytes(b"one\n")
    (repo / second).parent.mkdir(parents=True, exist_ok=True)
    (repo / second).write_bytes(b"two\n")
    lockworld.git(repo, "add", "-A")
    lockworld.git(repo, "commit", "-qm", "Two files")

    assert step8_analysis.source_blobs(repo, (first, second)) == {first: blob(b"one\n"), second: blob(b"two\n")}
    (repo / first).write_bytes(b"edited but not committed\n")
    assert step8_analysis.source_blobs(repo, (first,))[first] == blob(b"one\n")


def verdict_summary(world, settings, v1, methods, certain):
    return {
        "run": world.reg.name,
        "lock_commit": world.clearance.lock_commit,
        "counterfactual_manifest_sha256": world.clearance.lock.counterfactual_manifest_sha256,
        "actual_manifest_sha256": sha_bytes(world.reg.read(paths.ACTUAL_MANIFEST)),
        "models": {"main": ["main-0", "main-1"], "negative_control": ["neg-100"]},
        "exposure_ks": {name: [20, 40] for name in methods},
        "n_photos": len(world.pairs),
        "verdict_input": {
            "summary_range_ks": sorted(settings.summary_range_ks),
            "min_summary_range_ks": int(v1["summary_min_ks"]),
            "gate_ok": settings.gate_meets_minimum(),
            "min_certain_pairs": int(settings["order_certain_min_n"]),
            "equivalence_bound": float(settings["equivalence_bound"]),
            "interval_alpha": float(settings["interval_alpha_difference"]),
            "methods": methods,
            "certain_pairs": certain,
            "responses": {name: interval() for name in methods},
            "order_margins": {pair: interval() for pair in certain},
            "reversed_pairs": [],
            "monotone": True,
            "placebo_flat": True,
            "negative_control_flat": True,
            "order_tie_bound": float(v1["order_tie_bound"]),
            "tied_pairs": certain[:1],
            "positive_control_detected": False,
        },
        "tied_pairs": {"order_tie_bound": float(v1["order_tie_bound"]),
                       "pairs": {pair: {"tied": index == 0} for index, pair in enumerate(certain)}},
        "positive_control": {"detected": False},
    }


def test_verdict_json_records_the_manifest_selfcheck_and_the_locked_rules(tmp_path, monkeypatch):
    # The toy prereg needs the two Step 0~3 values Step 9 reads, and a decided N (docs/experiment.md 3.1).
    monkeypatch.setattr(lockworld, "PREREG", {**lockworld.PREREG, "summary_min_ks": {
        "value": 2, "status": "proposal", "step": 0}, "methods": {
        "value": ["integrated_gradients", "guided_backprop", "saliency", "grad_cam", "random"],
        "status": "source", "step": 0}})
    monkeypatch.setattr(lockworld, "tag_prereg_v2", partial(lockworld.tag_prereg_v2, min_n=1))
    world = lockworld.build_lock_ready_repo(tmp_path / "repo")

    settings = DeltaLockValues(world.clearance)
    v1 = world.reg.prereg_at(paths.PREREG_V1_TAG)
    methods = [name for name in v1["methods"] if name != step8_analysis.RANDOM]
    certain = [f"{row['a']}|{row['b']}" for row in settings.order_certain_pairs.pairs if row["certain"]]
    summary = verdict_summary(world, settings, v1, methods, certain)
    world.reg.write_once(step8_analysis.SUMMARY, (json.dumps(summary, indent=2) + "\n").encode())
    lockworld.git(world.repo, "add", "-A")
    lockworld.git(world.repo, "commit", "-qm", "Step 8 summary")

    assert step9_run.main(["--repo", str(world.repo), "--run", world.reg.name]) == 0

    manifest = json.loads(world.reg.read(paths.ACTUAL_MANIFEST))
    verdict = json.loads(world.reg.read(step9_run.VERDICT))
    assert verdict["step7_selfcheck"] == manifest["selfcheck"]
    assert verdict["step7_selfcheck"]["rows_checked"] > 0
    rules = verdict["locked_rules"]
    assert rules["direction_prediction"] == settings["direction_prediction"]
    assert rules["placebo_size_rule"] == settings["placebo_size_rule"]
    assert rules["order_certain_min_n"] == settings["order_certain_min_n"] == 1
    assert rules["equivalence_bound"] == settings["equivalence_bound"]
    assert rules["holm_family_size"] == len(methods) == 4
    assert rules["order_tie_bound"] == v1["order_tie_bound"]
    assert verdict["verdict_inputs"]["tied_pairs"] == certain[:1] and verdict["tied_pairs"] == summary["tied_pairs"]
    assert verdict["verdict_inputs"]["positive_control_detected"] is False
    assert verdict["positive_control"] == {"detected": False}
    assert verdict["row"] == 6 and "not detected" in verdict["reason"]


def test_step9_refuses_a_summary_without_the_new_verdict_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(lockworld, "PREREG", {**lockworld.PREREG, "summary_min_ks": {
        "value": 2, "status": "proposal", "step": 0}, "methods": {
        "value": ["integrated_gradients", "guided_backprop", "saliency", "grad_cam", "random"],
        "status": "source", "step": 0}})
    monkeypatch.setattr(lockworld, "tag_prereg_v2", partial(lockworld.tag_prereg_v2, min_n=1))
    world = lockworld.build_lock_ready_repo(tmp_path / "repo")
    settings = DeltaLockValues(world.clearance)
    v1 = world.reg.prereg_at(paths.PREREG_V1_TAG)
    methods = [name for name in v1["methods"] if name != step8_analysis.RANDOM]
    certain = [f"{row['a']}|{row['b']}" for row in settings.order_certain_pairs.pairs if row["certain"]]
    summary = verdict_summary(world, settings, v1, methods, certain)
    del summary["verdict_input"]["positive_control_detected"]
    world.reg.write_once(step8_analysis.SUMMARY, (json.dumps(summary, indent=2) + "\n").encode())
    lockworld.git(world.repo, "add", "-A")
    lockworld.git(world.repo, "commit", "-qm", "Step 8 summary")

    try:
        status = step9_run.main(["--repo", str(world.repo), "--run", world.reg.name])
    except SystemExit as error:
        status = error.code
    assert status == 1 and not world.reg.exists(step9_run.VERDICT)
