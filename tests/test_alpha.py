"""Step 3's alpha rule: the largest strength whose gate holds and whose clean accuracy does not fall too far."""

import numpy as np
import pytest

from roadleak.models.alpha import (
    AlphaError,
    alpha_candidates,
    alpha_report,
    choose_alpha,
    non_target_clean_accuracy,
)
from roadleak.provenance.prereg import Prereg
from roadleak.types import ShortcutDescriptor, load_image_pairs

PREREG = Prereg.from_bytes(
    b"gate_main_min: {value: 0.8, status: proposal, step: 0}\n"
    b"alpha_max_clean_drop: {value: 0.02, status: proposal, step: 0}\n"
    b"alpha_candidates: {value: [0.3, 0.5], status: proposal, step: 0}\n",
    "working copy",
)


def table(g03, g05, acc03, acc05, neg=0.90):
    return {
        0.3: {"role": "pilot", "gate": g03, "clean_accuracy": acc03},
        0.5: {"role": "pilot", "gate": g05, "clean_accuracy": acc05},
        float("nan"): {"role": "negative_control", "gate": 0.0, "clean_accuracy": neg},
    }


def test_the_largest_passing_alpha_wins():
    assert choose_alpha(table(0.9, 0.85, 0.89, 0.885), PREREG) == 0.5


def test_a_weak_gate_disqualifies_a_larger_alpha():
    assert choose_alpha(table(0.9, 0.7, 0.89, 0.885), PREREG) == 0.3


def test_a_large_accuracy_drop_disqualifies_a_larger_alpha():
    assert choose_alpha(table(0.9, 0.95, 0.89, 0.80), PREREG) == 0.3


def test_the_drop_is_measured_against_the_negative_control():
    """0.5 is 0.019 below the negative control (0.90) and passes; 0.02 exactly is the bound, so it passes too."""
    assert choose_alpha(table(0.9, 0.9, 0.889, 0.881), PREREG) == 0.5


def test_no_passing_alpha_is_an_error_not_a_fallback():
    with pytest.raises(AlphaError, match="no alpha passes"):
        choose_alpha(table(0.5, 0.5, 0.80, 0.80), PREREG)


def test_the_reference_row_must_be_unique():
    broken = {k: dict(v) for k, v in table(0.9, 0.9, 0.89, 0.88).items()}
    broken[0.3]["role"] = "negative_control"
    with pytest.raises(AlphaError, match="exactly one row"):
        choose_alpha(broken, PREREG)


def test_an_empty_table_is_refused():
    with pytest.raises(AlphaError, match="at least one alpha"):
        choose_alpha({}, PREREG)


def test_the_thresholds_come_from_the_prereg():
    strict = Prereg.from_bytes(
        b"gate_main_min: {value: 0.99, status: proposal, step: 0}\n"
        b"alpha_max_clean_drop: {value: 0.0001, status: proposal, step: 0}\n"
        b"alpha_candidates: {value: [0.3, 0.5], status: proposal, step: 0}\n",
        "working copy",
    )
    with pytest.raises(AlphaError, match="no alpha passes"):
        choose_alpha(table(0.9, 0.95, 0.89, 0.885), strict)


def test_the_candidates_come_from_the_prereg():
    assert alpha_candidates(PREREG) == (0.3, 0.5)
    with pytest.raises(AlphaError, match=r"\(0,1\)"):
        alpha_candidates(Prereg.from_bytes(b"alpha_candidates: {value: [0.0, 1.0], status: proposal, step: 0}\n",
                                           "working copy"))


def test_the_report_keeps_the_failing_rows_and_their_reason():
    report = alpha_report(table(0.9, 0.7, 0.89, 0.885), PREREG)
    assert report["chosen_alpha"] == 0.3
    failed = [r for r in report["rows"] if r["passes"] is False]
    assert len(failed) == 1 and failed[0]["alpha"] == 0.5 and failed[0]["gate"] == 0.7
    assert report["rows"][0]["role"] == "pilot"


def test_non_target_accuracy_skips_the_target_class(pairs, run_repo):
    repo, _ = run_repo
    from roadleak.provenance.run import Run

    records = {i: (label, p.clean) for i, (p, label) in enumerate(zip(pairs, (3, 3, 5), strict=True))}
    manifest = Run(repo, "run-001").dataset_manifest()
    labelled = list(load_image_pairs(records, manifest, ShortcutDescriptor(size=12, alpha=0.5)))
    seen = []

    def predict(batch):
        seen.append(len(batch))
        out = np.zeros((len(batch), 10), dtype=np.float32)
        out[:, 5] = 1.0  # always right on the single non-target pair
        return out

    assert non_target_clean_accuracy(predict, labelled, target_class=3) == 1.0
    assert seen == [1], "only the non-target pair is measured"


def test_non_target_accuracy_needs_a_non_target_pair(pairs):
    with pytest.raises(AlphaError, match="no pair outside"):
        non_target_clean_accuracy(lambda x: np.zeros((len(x), 10), dtype=np.float32), pairs, target_class=3)
