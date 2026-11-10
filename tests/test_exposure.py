"""Step 2's exposure rule: the leaked part over the noise, and which k reach the prereg threshold."""

import numpy as np
import pytest

from roadleak.attribution.model_free import (
    shortcut_first_map,
    shortcut_neighbor_first_map,
)
from roadleak.imputation import leaked_part_size
from roadleak.provenance.prereg import Prereg
from roadleak.steps.step2_exposure import (
    ExposureError,
    exposure_ks,
    exposure_summary,
)
from roadleak.types import ShortcutDescriptor, erased_count, erased_region

KG = (1, 2, 3, 5, 10, 14, 16, 20, 30)
PREREG = Prereg.from_bytes(b"exposure_min_ratio: {value: 1.0, status: proposal, step: 0}\n", "working copy")


def test_the_ratio_divides_the_leaked_part_by_the_noise(pairs):
    """sigma sits in the denominator, so the ratio at sigma=0.01 is 100 times the ratio at sigma=1."""
    region = erased_region(np.zeros(1024), 10, 0, pairs[0].id)
    at_one = leaked_part_size(pairs[0], region.idx, 1.0)
    assert leaked_part_size(pairs[0], region.idx, 0.01) == pytest.approx(at_one * 100)
    assert leaked_part_size(pairs[0], region.idx, 0.1) == pytest.approx(at_one * 10)


def test_a_larger_sigma_lowers_the_ratio(pairs):
    region = erased_region(np.zeros(1024), 10, 0, pairs[0].id)
    assert leaked_part_size(pairs[0], region.idx, 0.01) > leaked_part_size(pairs[0], region.idx, 0.1)


def test_an_empty_region_or_a_zero_sigma_is_refused(pairs):
    with pytest.raises(ValueError, match="empty erased region"):
        leaked_part_size(pairs[0], np.array([], dtype=int), 0.01)
    with pytest.raises(ValueError, match="sigma must be positive"):
        leaked_part_size(pairs[0], np.arange(10), 0.0)


def test_the_ratio_is_zero_when_the_whole_area_is_erased(pairs):
    from roadleak.attribution.model_free import shortcut_area

    idx = np.flatnonzero(shortcut_area(ShortcutDescriptor(size=12, alpha=0.5)))
    assert leaked_part_size(pairs[0], idx, 0.01) == 0.0


def test_exposure_ks_follows_the_threshold(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    rankings = {"shortcut_first": shortcut_first_map(descriptor), "random": np.random.default_rng(0).random((len(pairs), 1024))}
    counts = {}
    for threshold in (1.0, 1e9):
        per_ranking = exposure_ks(pairs, rankings, KG, sigma=0.01, min_ratio=threshold, tie_seed=0)
        counts[threshold] = {name: sum(v.values()) for name, v in per_ranking.items()}
    assert counts[1.0]["shortcut_first"] >= 6, counts
    assert counts[1e9]["shortcut_first"] == 0
    assert counts[1.0]["shortcut_first"] > counts[1e9]["shortcut_first"]


def test_exposure_ks_is_true_only_for_k_that_cover_part_of_the_area(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    per_ranking = exposure_ks(pairs, {"shortcut_first": shortcut_first_map(descriptor)}, KG,
                              sigma=0.01, min_ratio=1.0, tie_seed=0)
    exposed = sorted(k for k, on in per_ranking["shortcut_first"].items() if on)
    assert all(0 < erased_count(k, 1024) < 144 for k in exposed), exposed
    assert 16 not in exposed  # 163 erased, the whole area is gone, so nothing leaks


def test_the_summary_reports_the_count_and_the_coverage(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    summary = exposure_summary(pairs, {"shortcut_first": shortcut_first_map(descriptor)}, KG, descriptor,
                               sigma=0.01, min_ratio=float(PREREG["exposure_min_ratio"]), tie_seed=0)
    assert summary["shortcut_first"]["n_exposure"] == len(summary["shortcut_first"]["exposure_ks"])
    assert summary["shortcut_first"]["coverage"][16] == 1.0
    assert 0.0 < summary["shortcut_first"]["coverage"][10] < 1.0


def test_the_threshold_comes_from_the_prereg(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    strict = Prereg.from_bytes(b"exposure_min_ratio: {value: 1000.0, status: proposal, step: 0}\n", "working copy")
    loose = exposure_ks(pairs, {"shortcut_first": shortcut_first_map(descriptor)}, KG,
                        sigma=0.01, min_ratio=float(PREREG["exposure_min_ratio"]), tie_seed=0)
    tight = exposure_ks(pairs, {"shortcut_first": shortcut_first_map(descriptor)}, KG,
                        sigma=0.01, min_ratio=float(strict["exposure_min_ratio"]), tie_seed=0)
    assert sum(loose["shortcut_first"].values()) > sum(tight["shortcut_first"].values()) == 0


def test_a_negative_threshold_or_a_mismatched_ranking_is_refused(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    with pytest.raises(ExposureError, match="non-negative"):
        exposure_ks(pairs, {"r": shortcut_first_map(descriptor)}, KG, sigma=0.01, min_ratio=-1, tie_seed=0)
    with pytest.raises(ExposureError, match="maps for"):
        exposure_ks(pairs, {"r": np.zeros((len(pairs) - 1, 1024))}, KG, sigma=0.01, min_ratio=1, tie_seed=0)
    with pytest.raises(ExposureError, match="at least one"):
        exposure_ks([], {}, KG, sigma=0.01, min_ratio=1, tie_seed=0)


def test_the_neighbour_ranking_exposes_without_coverage(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    per_ranking = exposure_ks(pairs, {"shortcut_neighbor_first": shortcut_neighbor_first_map(descriptor)},
                              (2,), sigma=0.01, min_ratio=1.0, tie_seed=0)
    assert per_ranking["shortcut_neighbor_first"][2] is True
    region = erased_region(shortcut_neighbor_first_map(descriptor), 2, 0, pairs[0].id)
    from roadleak.attribution.model_free import coverage
    assert coverage(region, descriptor) == 0.0
