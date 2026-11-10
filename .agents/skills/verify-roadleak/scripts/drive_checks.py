"""Drive the Step 1 measuring-instrument checks: identity, no-leak equality, and a reference implementation.

The official reference (tleemann/road_evaluation) is not in the repository. When `ROAD_REFERENCE` points at a
checkout, this drive compares against it; otherwise it prints a SKIP, because a missing reference is not a pass.
The independent solver below is a second opinion written from the definition, so the drive still compares two
implementations.
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, make_pairs, parse, scratch_repo

from roadleak.imputation import identity_gap
from roadleak.provenance.run import Run
from roadleak.steps.step1_checks import (
    Reference,
    load_reference,
    reference_gap,
    run_checks,
)
from roadleak.types import erased_region

WEIGHTS = (
    ((0, 1), 1 / 6), ((0, -1), 1 / 6), ((1, 0), 1 / 6), ((-1, 0), 1 / 6),
    ((1, 1), 1 / 12), ((1, -1), 1 / 12), ((-1, 1), 1 / 12), ((-1, -1), 1 / 12),
)


def definition_nli(image: np.ndarray, idx: np.ndarray, height: int = 32, width: int = 32) -> np.ndarray:
    """NLI from the published definition, written here so the drive compares two implementations."""
    out = image.copy()
    flat = out.reshape(out.shape[0], -1)
    target = np.asarray(idx)
    position = {int(p): i for i, p in enumerate(target)}
    a = np.zeros((len(target), len(target)))
    b = np.zeros((out.shape[0], len(target)))
    for p, i in position.items():
        row, col = divmod(int(p), width)
        total = 1.0
        for (dr, dc), w in WEIGHTS:
            rr, cc = row + dr, col + dc
            if not (0 <= rr < height and 0 <= cc < width):
                total -= w
                continue
            q = rr * width + cc
            if q in position:
                a[i, position[q]] -= w
            else:
                b[:, i] += w * flat[:, q]
        a[i, i] += total
    flat[:, target] = np.linalg.solve(a, b.T).T
    return flat.reshape(image.shape)


def official_masks() -> list[np.ndarray]:
    """Random, bottom-right block and image-border masks at k = 1, 30, 99: the edge weights and a nearly empty image."""
    rng = np.random.default_rng(0)
    corner = np.argsort(-np.add.outer(np.arange(32), np.arange(32)).ravel(), kind="stable")
    edge = np.minimum(np.arange(32), 31 - np.arange(32))
    border = np.argsort(np.minimum.outer(edge, edge).ravel(), kind="stable")
    masks = []
    for k in (1, 30, 99):
        n = int(1024 * k / 100)
        masks += [rng.choice(1024, n, replace=False), corner[:n], border[:n]]
    return masks


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("checks", out)
    pair = make_pairs(out, 1)[0]

    gaps = [identity_gap(pair, erased_region(np.random.default_rng(i).random(1024), 5, 0, pair.id).idx) for i in range(1, 6)]
    r.check("the identity gap is below 1e-9 in float64", max(gaps) < 1e-9, f"max {max(gaps):.2e}")

    gap = reference_gap(pair, np.arange(120), definition_nli)
    r.check("our solver matches an implementation written from the definition", gap < 1e-6, f"max gap {gap:.2e}")

    reference_path = os.environ.get("ROAD_REFERENCE")
    if reference_path:
        try:
            official = load_reference(reference_path)
        except Exception as e:  # noqa: BLE001 - a path was given, so a failure is a configuration error
            r.check("the official reference comparison", False, f"ROAD_REFERENCE is set but unreadable: {type(e).__name__}: {e}")
            official = None
        if official is not None:
            name = "Quantus NLI (noise=0) matches the official road_evaluation imputer"
            try:
                official_gap = max(reference_gap(pair, idx, official) for idx in official_masks())
                r.check(name, official_gap < 1e-6,
                        f"max gap {official_gap:.2e} over {len(official_masks())} masks ({official.commit or 'no commit'})")
            except Exception as e:  # noqa: BLE001 - a crash inside the official solve is a failed comparison, not a dead drive
                r.check(name, False, f"{type(e).__name__}: {e}")
    else:
        r.skip("the official reference comparison", "ROAD_REFERENCE is not set; no tleemann/road_evaluation checkout")

    repo, _ = scratch_repo(out, n=3, seed=0)
    run = Run(repo, "run-601")
    report = run_checks(run, [pair], [np.arange(80)], reference=Reference.independent(definition_nli))
    written = sorted(p.name for p in (run.dir / "checks").glob("*.json"))
    r.check("an independent comparison lands in its own file, not in the official one",
            written == ["identity.json", "impl-compare-independent.json"], ", ".join(written))
    r.check("the official file is absent, so Step 3 cannot treat this as the official check",
            not (run.dir / "checks/impl-compare.json").exists())
    r.check("the no-leak case is bitwise equal", report["zero_leak_gap"] == 0.0)
    r.check("a changed run directory cannot be written twice", _second_write_refused(run))
    return r.finish()


def _second_write_refused(run: Run) -> bool:
    """`checks/identity.json` is written with `write_once`, so a second run in the same run directory must fail."""
    try:
        run.write_once("checks/identity.json", b"{}")
    except Exception as e:  # noqa: BLE001 - the refusal is the point
        return "already exists" in str(e)
    return False


if __name__ == "__main__":
    sys.exit(main())
