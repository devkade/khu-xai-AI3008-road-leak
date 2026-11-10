"""Step 1: identity, bitwise equality with no leak, and agreement with an independent NLI implementation."""

import json

import numpy as np
import pytest

from roadleak.provenance.run import Run
from roadleak.steps.step1_checks import (
    CheckFailed,
    Reference,
    identity_gap,
    load_reference,
    reference_gap,
    run_checks,
    zero_leak_gap_for,
)
from roadleak.types import ShortcutDescriptor, erased_region

WEIGHTS = (
    ((0, 1), 1 / 6), ((0, -1), 1 / 6), ((1, 0), 1 / 6), ((-1, 0), 1 / 6),
    ((1, 1), 1 / 12), ((1, -1), 1 / 12), ((-1, 1), 1 / 12), ((-1, -1), 1 / 12),
)


def independent_nli(image: np.ndarray, idx: np.ndarray, height: int = 32, width: int = 32) -> np.ndarray:
    """NLI from the definition (Road's weights), not from the code under test.

    Each erased pixel becomes the weighted mean of its 8 neighbours: 1/6 for the direct ones, 1/12 for the diagonals.
    Neighbours that fall outside the image lose their weight, and erased neighbours are unknown, so the erased values
    solve a linear system. This mirrors the published definition, not `roadleak.imputation._nli`.
    """
    out = image.copy()
    flat = out.reshape(out.shape[0], -1)
    target = np.asarray(idx)
    position = {int(p): i for i, p in enumerate(target)}
    n = len(target)
    a = np.zeros((n, n))
    b = np.zeros((out.shape[0], n))
    for p, i in position.items():
        r, c = divmod(int(p), width)
        total = 1.0
        for (dr, dc), w in WEIGHTS:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < height and 0 <= cc < width):
                total -= w  # an out-of-image neighbour keeps no weight
                continue
            q = rr * width + cc
            if q in position:
                a[i, position[q]] -= w
            else:
                b[:, i] += w * flat[:, q]
        a[i, i] += total
    solved = np.linalg.solve(a, b.T).T  # (C, n)
    flat[:, target] = solved
    return flat.reshape(image.shape)


def test_identity_gap_is_below_the_documented_bound(pairs):
    for n in (10, 100, 500):
        idx = erased_region(np.random.default_rng(0).random(1024), 5, 0, 0).idx if n == 10 else np.arange(n)
        assert identity_gap(pairs[0], idx) < 1e-9


def test_erasing_the_whole_shortcut_area_leaks_nothing(pairs):
    assert zero_leak_gap_for(pairs[0], ShortcutDescriptor(size=12, alpha=0.5)) == 0.0


def test_our_solver_agrees_with_an_independent_implementation(pairs):
    gap = reference_gap(pairs[0], np.arange(120), independent_nli)
    assert gap < 1e-6, gap


def test_a_lying_reference_is_caught(run_repo):
    repo, _ = run_repo

    def broken(image, idx):
        out = image.copy()
        out.reshape(out.shape[0], -1)[:, np.asarray(idx)] += 1.0
        return out

    with pytest.raises(CheckFailed, match="reference differs"):
        run_checks(Run(repo, "run-501"), [pairs_from(repo)], [np.arange(60)], reference=Reference.independent(broken))





def test_the_checks_write_their_numbers(run_repo):
    repo, _ = run_repo
    run = Run(repo, "run-502")
    pair = pairs_from(repo)
    report = run_checks(run, [pair], [np.arange(80)], reference=Reference.independent(independent_nli))
    identity = json.loads((run.dir / "checks/identity.json").read_bytes())
    compare = json.loads((run.dir / "checks/impl-compare-independent.json").read_bytes())
    assert identity["identity_gap"] == report["identity_gap"] and identity["zero_leak_gap"] == 0.0
    assert compare["reference_gap"] < 1e-6


def test_a_missing_reference_checkout_is_reported_not_guessed(tmp_path):
    with pytest.raises(CheckFailed, match="no NoisyLinearImputer"):
        load_reference(str(tmp_path))


def test_an_independent_comparison_never_lands_in_the_official_file(run_repo):
    """Step 3 starts once Step 1 has compared against the official implementation, so the two files are kept apart."""
    repo, _ = run_repo
    run = Run(repo, "run-503")
    pair = pairs_from(repo)
    report = run_checks(run, [pair], [np.arange(80)], reference=Reference.independent(independent_nli))
    assert report["impl_compare"] == "independent"
    assert (run.dir / "checks/impl-compare-independent.json").exists()
    assert not (run.dir / "checks/impl-compare.json").exists()


def test_the_official_comparison_is_what_satisfies_step3(run_repo):
    from roadleak.steps.step1_checks import official_compare_done

    repo, _ = run_repo
    run = Run(repo, "run-504")
    pair = pairs_from(repo)
    assert not official_compare_done(run)
    run_checks(run, [pair], [np.arange(80)], reference=Reference(independent_nli, "official", "a stand-in path"))
    assert official_compare_done(run)


def test_a_skipped_reference_is_recorded_not_hidden(run_repo):
    repo, _ = run_repo
    run = Run(repo, "run-505")
    report = run_checks(run, [pairs_from(repo)], [np.arange(40)])
    assert report["impl_compare"] == "skipped"
    assert json.loads((run.dir / "checks/identity.json").read_bytes())["impl_compare"] == "skipped"


def test_a_failing_identity_gap_stops_the_checks(run_repo):
    repo, _ = run_repo
    with pytest.raises(CheckFailed, match="not below"):
        run_checks(Run(repo, "run-506"), [pairs_from(repo)], [np.arange(40)], identity_tolerance=0.0)


def test_the_no_leak_branch_stops_the_checks(run_repo):
    """A shortcut image that differs outside the area means the whole-area erase is not leak-free."""
    repo, _ = run_repo
    pair = pairs_from(repo)
    forged = type(pair)(pair.id, pair.label, pair.clean, pair.clean + 0.5, pair.clean_record_sha256,
                        pair.manifest_sha256, pair.descriptor, _token=_issued())
    with pytest.raises(CheckFailed, match="not bitwise equal"):
        run_checks(Run(repo, "run-507"), [forged], [np.arange(40)])


def pairs_from(repo):
    from conftest import dataset_records

    from roadleak.provenance.run import Run
    from roadleak.types import ShortcutDescriptor, load_image_pairs

    manifest = Run(repo, "run-001").dataset_manifest()
    return next(iter(load_image_pairs(dataset_records(1), manifest, ShortcutDescriptor(size=12, alpha=0.5))))


def _issued():
    from roadleak.types import _ISSUED

    return _ISSUED


def test_a_plain_callable_cannot_pose_as_a_reference(run_repo):
    """The kind belongs to the object `load_reference` returns, not to a string the caller types."""
    repo, _ = run_repo
    with pytest.raises(CheckFailed, match="must come from load_reference"):
        run_checks(Run(repo, "run-511"), [pairs_from(repo)], [np.arange(40)], reference=lambda i, x: i)


def test_the_official_adapter_uses_the_official_mask_convention(tmp_path):
    """The official imputer takes (H,W) with 0 on the erased pixels. A test double checks the adapter, not the maths."""
    fake = tmp_path / "reference" / "road"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "imputations.py").write_text(
        "import numpy as np\n"
        "class NoisyLinearImputer:\n"
        "    def __init__(self, noise=0.0):\n"
        "        self.noise = noise\n"
        "    def __call__(self, image, mask):\n"
        "        assert image.dim() == 3, 'the official __call__ takes one (C,H,W) image'\n"
        "        m = mask.detach().cpu().numpy().reshape(image.shape[-2:])\n"
        "        filled = image.numpy().copy()\n"
        "        filled[:, m == 0] = 0.5\n"
        "        return __import__('torch').as_tensor(filled)\n"
    )
    reference = load_reference(str(tmp_path / "reference"))
    assert isinstance(reference, Reference) and reference.kind == "official"
    image = np.random.default_rng(0).random((3, 8, 8))
    filled = reference(image, np.array([0, 1, 2]))
    assert filled.shape == image.shape
    assert np.allclose(filled[:, 0, 0], 0.5) and np.allclose(filled[:, 7, 7], image[:, 7, 7])


def test_a_reference_above_tolerance_is_recorded_as_failed(run_repo):
    repo, _ = run_repo
    run = Run(repo, "run-512")
    pair = pairs_from(repo)

    def wrong(image, idx):
        out = image.copy()
        out.reshape(out.shape[0], -1)[:, np.asarray(idx)] += 1.0
        return out

    with pytest.raises(CheckFailed):
        run_checks(run, [pair], [np.arange(40)], reference=Reference.independent(wrong))
    body = json.loads((run.dir / "checks/impl-compare-independent.json").read_bytes())
    identity = json.loads((run.dir / "checks/identity.json").read_bytes())
    assert body["reference"] == "independent" and body["reference_gap"] > 1e-6
    assert "above tolerance" in str(identity["impl_compare"])


def test_the_official_module_loads_although_its_gan_import_cannot(tmp_path):
    fake = tmp_path / "reference" / "road"
    fake.mkdir(parents=True)
    (fake / "imputations.py").write_text(
        "from road.gisp.models.gsmv import GNet_ResNet\n"
        "class NoisyLinearImputer:\n"
        "    def __init__(self, noise=0.0):\n"
        "        self.noise = noise\n"
        "    def __call__(self, image, mask):\n"
        "        return image\n"
    )
    import sys

    assert load_reference(str(tmp_path / "reference")).kind == "official"
    assert "road.gisp.models.gsmv" not in sys.modules
