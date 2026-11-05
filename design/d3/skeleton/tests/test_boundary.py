"""The boundary audit as a pytest case, so the repo's pre-commit hook and CI already run it."""

from __future__ import annotations

import sys

sys.path.insert(0, "/tmp/rd/design-D3/skeleton/tests")

import audit  # noqa: E402


def test_package_has_no_boundary_violation():
    assert audit.check_tree() == []


def test_quantus_is_imported_in_two_places_only():
    assert sorted({q.split(":")[0] for q in audit.quantus_importers()}) == [
        "roadleak_d/imputation/_nli.py",
        "roadleak_d/step7/selfcheck.py",
    ]
