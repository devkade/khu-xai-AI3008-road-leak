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
from pathlib import Path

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


def _checkout_commit(root: Path) -> str | None:
    """The commit of the reference checkout, so a report can say which official code was compared."""
    import subprocess

    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    return r.stdout.strip() or None if r.returncode == 0 else None


class Reference:
    """An implementation to compare against, and how it got here.

    `kind` is a property of this object, not an argument a caller can type: only `load_reference` makes an
    `official` one, so the official comparison cannot be claimed by passing a string.
    """

    def __init__(self, solve: Solve, kind: str, path: str | None = None, commit: str | None = None):
        if kind not in ("official", "independent"):
            raise CheckFailed(f"a reference is official or independent, not {kind!r}")
        self.solve, self.kind, self.path, self.commit = solve, kind, path, commit

    @classmethod
    def independent(cls, solve: Solve, path: str | None = None) -> Reference:
        return cls(solve, "independent", path)

    def __call__(self, image: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return self.solve(image, idx)


def run_checks(
    run: Run,
    pairs: Sequence[ImagePair],
    regions: Sequence[np.ndarray],
    *,
    reference: Reference | None = None,
    identity_tolerance: float = 1e-9,
    reference_tolerance: float = 1e-6,
) -> dict[str, object]:
    """Write checks/identity.json, and either checks/impl-compare.json (official) or -independent.json.

    An independent comparison is kept because it is useful, but it lands in its own file: Step 1's pass condition and
    Step 3's start condition are about the **official** implementation, and a run that compares against a second
    opinion must not look like it did the official check.
    """
    if reference is not None and not isinstance(reference, Reference):
        raise CheckFailed("a reference must come from load_reference() or Reference.independent()")
    identity = max(identity_gap(p, idx) for p, idx in zip(pairs, regions, strict=True))
    zero = max(zero_leak_gap_for(p, p.descriptor) for p in pairs)
    if identity >= identity_tolerance:
        raise CheckFailed(f"identity gap {identity:.2e} is not below {identity_tolerance:.0e}")
    if zero != 0.0:
        raise CheckFailed(f"the no-leak case is not bitwise equal: max gap {zero:.2e}")

    report: dict[str, object] = {"identity_gap": identity, "zero_leak_gap": zero, "n_pairs": len(pairs),
                                 "impl_compare": "skipped" if reference is None else reference.kind}
    if reference is None:
        run.write_once(paths.IDENTITY, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
        return report

    gap = max(reference_gap(p, idx, reference) for p, idx in zip(pairs, regions, strict=True))
    place = paths.IMPL_COMPARE if reference.kind == "official" else paths.IMPL_COMPARE_INDEPENDENT
    body = {"reference": reference.kind, "reference_path": reference.path, "reference_commit": reference.commit,
            "reference_gap": gap}
    report["reference_gap"] = gap
    run.write_once(place, (json.dumps(body, indent=2, sort_keys=True) + "\n").encode())
    if gap >= reference_tolerance:
        report["impl_compare"] = f"{reference.kind} but above tolerance"
        run.write_once(paths.IDENTITY, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
        raise CheckFailed(f"the reference differs by {gap:.2e}, not below {reference_tolerance:.0e}")
    run.write_once(paths.IDENTITY, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


def official_compare_done(run: Run) -> bool:
    """True only when the official reference comparison exists and is below tolerance. Step 3's precondition."""
    if not run.exists(paths.IMPL_COMPARE):
        return False
    body = json.loads(run.read(paths.IMPL_COMPARE))
    return body.get("reference") == "official" and float(body.get("reference_gap", 1.0)) < 1e-6


def load_reference(path: str) -> Reference:
    """Adapter for a checkout of tleemann/road_evaluation on disk.

    That repository provides `road/imputations.py` with a `NoisyLinearImputer` class whose `__call__` takes a torch
    image (C,H,W) and a torch mask (H,W), not flat indices. This wraps it into the `Solve` shape the checks use, with
    noise=0. Nothing is committed and CI does not have the checkout, so a caller without it must say so, not pretend.

    The `road` package does not import under Python 3.12 (`road/gpu_dataloader.py` imports the removed `imp`), so the
    module is loaded on its own. Its one package import, `road.gisp.models.gsmv.GNet_ResNet`, is the GAN imputer and
    is not used by `NoisyLinearImputer`, so it is stubbed for the load and removed again.
    """
    import importlib.util
    import sys
    import types
    from pathlib import Path

    candidates = [Path(path) / "road" / "imputations.py", Path(path) / "imputations.py"]
    for file in candidates:
        if file.exists():
            spec = importlib.util.spec_from_file_location("road_reference", file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                stubs = ("road", "road.gisp", "road.gisp.models", "road.gisp.models.gsmv")
                added = [name for name in stubs if name not in sys.modules]
                for name in added:
                    sys.modules[name] = types.ModuleType(name)
                if "road.gisp.models.gsmv" in added:
                    sys.modules["road.gisp.models.gsmv"].GNet_ResNet = None
                try:
                    spec.loader.exec_module(module)
                finally:
                    for name in added:
                        sys.modules.pop(name, None)
                if hasattr(module, "NoisyLinearImputer"):
                    import torch

                    imputer = module.NoisyLinearImputer(noise=0.0)

                    def solve(image: np.ndarray, idx: np.ndarray, _imputer=imputer) -> np.ndarray:
                        _c, h, w = image.shape
                        x = torch.as_tensor(np.asarray(image, dtype=np.float64)).float()  # the official fill is float32
                        mask = torch.ones(h, w, dtype=torch.float64)  # the official convention: 0 is erased
                        mask.view(-1)[np.asarray(idx)] = 0.0
                        with torch.no_grad():
                            out = _imputer(x.clone(), mask)
                        return np.asarray(out, dtype=np.float64)

                    return Reference(solve, "official", str(file), _checkout_commit(Path(path)))
                for name in ("noisy_linear_imputation", "noisy_linear_imputation_"):
                    if hasattr(module, name):
                        return Reference(getattr(module, name), "official", str(file), _checkout_commit(Path(path)))
    raise CheckFailed(f"no NoisyLinearImputer or noisy_linear_imputation in {path}")
