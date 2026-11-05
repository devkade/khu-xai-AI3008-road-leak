"""Step 1, model-free: is the imputation arithmetic itself right (docs/experiment.md 3.1절 Step 1).

Three checks, each a number in a json file:

    identity       max |L_M(x') - L_M(x) - L_M(delta)| over the erased region, float64. Pass below 1e-9.
    zero leak      with the whole shortcut area erased, L_M(shortcut image) must equal L_M(clean image) exactly,
                   because the kept pixels are then identical.
    reference      the same region solved by an independent implementation of the same NLI definition. Pass below 1e-6.

The official implementation (tleemann/road_evaluation) is passed in as `reference`, never imported here: this module
must run without network access, and a reference that ships inside the module could share the defect it looks for.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import numpy as np

from roadleak import paths
from roadleak.imputation import identity_gap, reference_gap, zero_leak_gap
from roadleak.provenance.run import Run
from roadleak.types import ImagePair, ShortcutDescriptor

Solve = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (image C,H,W float64, erased idx) -> filled image


class CheckFailed(RuntimeError):
    pass


def zero_leak_gap_for(pair: ImagePair, descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> float:
    """`zero_leak_gap` with the whole shortcut area as the erased region."""
    from roadleak.attribution.model_free import shortcut_area

    return zero_leak_gap(pair, np.flatnonzero(shortcut_area(descriptor, height, width)))


def run_checks(
    run: Run,
    pairs: Sequence[ImagePair],
    regions: Sequence[np.ndarray],
    *,
    reference: Solve | None = None,
    identity_tolerance: float = 1e-9,
    reference_tolerance: float = 1e-6,
) -> dict[str, float]:
    """Write checks/identity.json and, when a reference is given, checks/impl-compare.json. Return the numbers."""
    identity = max(identity_gap(p, idx) for p, idx in zip(pairs, regions, strict=True))
    zero = max(zero_leak_gap_for(p, p.descriptor) for p in pairs)
    report = {"identity_gap": identity, "zero_leak_gap": zero, "n_pairs": len(pairs)}
    if identity > identity_tolerance:
        raise CheckFailed(f"identity gap {identity:.2e} exceeds {identity_tolerance:.0e}")
    if zero != 0.0:
        raise CheckFailed(f"the no-leak case is not bitwise equal: max gap {zero:.2e}")
    run.write_once(paths.IDENTITY, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if reference is not None:
        gap = max(reference_gap(p, idx, reference) for p, idx in zip(pairs, regions, strict=True))
        report["reference_gap"] = gap
        if gap > reference_tolerance:
            raise CheckFailed(f"the reference differs by {gap:.2e}, above {reference_tolerance:.0e}")
        run.write_once(paths.IMPL_COMPARE, (json.dumps({"reference_gap": gap}, indent=2, sort_keys=True) + "\n").encode())
    return report


def load_reference(path: str) -> Solve:
    """Import `noisy_linear_imputation` from a checkout of tleemann/road_evaluation on disk.

    The file is not committed and CI does not have it; `scripts/verify-roadleak` reports a skip instead of a pass.
    """
    import importlib.util
    from pathlib import Path

    candidates = [Path(path) / "imputation.py", Path(path) / "road" / "imputation.py"]
    for file in candidates:
        if file.exists():
            spec = importlib.util.spec_from_file_location("road_reference", file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                for name in ("noisy_linear_imputation", "noisy_linear_imputation_"):
                    if hasattr(module, name):
                        return getattr(module, name)
    raise CheckFailed(f"no noisy_linear_imputation in {path}; expected a tleemann/road_evaluation checkout")
