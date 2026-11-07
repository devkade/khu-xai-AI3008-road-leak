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
    reference_kind: str = "independent",
    reference_path: str | None = None,
    identity_tolerance: float = 1e-9,
    reference_tolerance: float = 1e-6,
) -> dict[str, object]:
    """Write checks/identity.json and, when a reference is given, checks/impl-compare*.json. Return the numbers.

    Step 1's pass condition is a comparison with the **official** implementation. A comparison against an
    independent implementation is useful and is kept, but it lands in `impl-compare-independent.json` so that
    Step 3 cannot mistake it for the official check.
    """
    identity = max(identity_gap(p, idx) for p, idx in zip(pairs, regions, strict=True))
    zero = max(zero_leak_gap_for(p, p.descriptor) for p in pairs)
    report: dict[str, object] = {"identity_gap": identity, "zero_leak_gap": zero, "n_pairs": len(pairs)}
    if identity >= identity_tolerance:
        raise CheckFailed(f"identity gap {identity:.2e} is not below {identity_tolerance:.0e}")
    if zero != 0.0:
        raise CheckFailed(f"the no-leak case is not bitwise equal: max gap {zero:.2e}")
    place = paths.IMPL_COMPARE if reference_kind == "official" else paths.IMPL_COMPARE_INDEPENDENT
    report["impl_compare"] = "skipped" if reference is None else reference_kind
    run.write_once(paths.IDENTITY, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if reference is not None:
        if reference_kind not in ("official", "independent"):
            raise CheckFailed(f"reference_kind must be official or independent, got {reference_kind!r}")
        gap = max(reference_gap(p, idx, reference) for p, idx in zip(pairs, regions, strict=True))
        body = {"reference": reference_kind, "reference_path": reference_path, "reference_gap": gap}
        report["reference_gap"] = gap
        if gap >= reference_tolerance:
            run.write_once(place, (json.dumps(body, indent=2, sort_keys=True) + "\n").encode())
            raise CheckFailed(f"the reference differs by {gap:.2e}, not below {reference_tolerance:.0e}")
        run.write_once(place, (json.dumps(body, indent=2, sort_keys=True) + "\n").encode())
    return report


def official_compare_done(run: Run) -> bool:
    """True only when the official reference comparison exists and is below tolerance. Step 3's precondition."""
    if not run.exists(paths.IMPL_COMPARE):
        return False
    body = json.loads(run.read(paths.IMPL_COMPARE))
    return body.get("reference") == "official" and float(body.get("reference_gap", 1.0)) < 1e-6


def load_reference(path: str) -> Solve:
    """Adapter for a checkout of tleemann/road_evaluation on disk.

    That repository provides `road/imputations.py` with a `NoisyLinearImputer` class whose `__call__` takes a torch
    image and a torch mask, not flat indices. This wraps it into the `Solve` shape the checks use, with noise=0.
    Nothing is committed and CI does not have the checkout, so a caller without it must say so, not pretend.
    """
    import importlib.util
    from pathlib import Path

    candidates = [Path(path) / "road" / "imputations.py", Path(path) / "imputations.py"]
    for file in candidates:
        if file.exists():
            spec = importlib.util.spec_from_file_location("road_reference", file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                if hasattr(module, "NoisyLinearImputer"):
                    import torch

                    imputer = module.NoisyLinearImputer(noise=0.0)

                    def solve(image: np.ndarray, idx: np.ndarray, _imputer=imputer) -> np.ndarray:
                        x = torch.as_tensor(np.asarray(image, dtype=np.float64)).float().unsqueeze(0)
                        mask = torch.zeros(image.shape[1] * image.shape[2], dtype=torch.bool)
                        mask[np.asarray(idx)] = True
                        with torch.no_grad():
                            out = _imputer(x.clone(), mask.unsqueeze(0))
                        return np.asarray(out.squeeze(0), dtype=np.float64)

                    return solve
                for name in ("noisy_linear_imputation", "noisy_linear_imputation_"):
                    if hasattr(module, name):
                        return getattr(module, name)
    raise CheckFailed(f"no NoisyLinearImputer or noisy_linear_imputation in {path}")
