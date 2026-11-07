"""Shared helpers for the verify-roadleak drives. Every drive writes only under its --out directory."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from roadleak.paths import PREREG_V1_TAG
from roadleak.provenance.run import Run
from roadleak.scoring.key import Model
from roadleak.types import (
    ModelRole,
    ShortcutDescriptor,
    load_image_pairs,
    sha_array,
    sha_bytes,
)


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="evidence directory for this drive (created)")
    return p.parse_args()


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True, text=True)


def scratch_repo(out: Path, n: int = 3, seed: int = 0):
    """A throwaway git repository holding what Step 0 commits: the dataset manifest and the prereg file."""
    repo = out / "scratch" / "datarepo"
    rng = np.random.default_rng(seed)
    records = {i: (3, rng.random((3, 32, 32)) * 0.6 + 0.2) for i in range(n)}
    if not repo.exists():
        repo.mkdir(parents=True)
        git(repo, "init", "-q")
        git(repo, "config", "user.email", "verify@example.invalid")
        git(repo, "config", "user.name", "verify")
        d = repo / "out" / "run-001"
        d.mkdir(parents=True)
        manifest = json.dumps({str(i): sha_array(c) for i, (_, c) in records.items()})
        (d / "dataset-manifest.json").write_text(manifest)
        cfg = repo / "configs"
        cfg.mkdir()
        (cfg / "prereg.yaml").write_text(
            f"dataset_manifest_sha256: {{value: {sha_bytes(manifest.encode())}, status: proposal, step: 0}}\n"
            "model_count: {value: 3, status: proposal, step: 0}\n"
        )
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "dataset manifest")
        git(repo, "tag", PREREG_V1_TAG)
    return repo, records


def make_pairs(out: Path, n: int = 3, size: int = 12, alpha: float = 0.5, seed: int = 0):
    """Issue image pairs the only way the code allows: against a committed dataset manifest."""
    repo, records = scratch_repo(out, n=n, seed=seed)
    manifest = Run(repo, "run-001").dataset_manifest()
    if any(i not in manifest.entries for i in records):
        raise RuntimeError(
            f"the scratch dataset repo was created for {len(manifest.entries)} pairs; this run asked for {n}. "
            "Use one count per drive, or a fresh --out directory."
        )
    return list(load_image_pairs(records, manifest, ShortcutDescriptor(size=size, alpha=alpha)))


def make_run(out: Path):
    repo, _ = scratch_repo(out)
    return Run(repo, "run-001").preregistered()


def make_model(blob: bytes = b"weights-a", model_id: str = "main-0", role: ModelRole = ModelRole.MAIN) -> Model:
    """The checkpoint hash and the predictor come from the same bytes, so a changed model cannot reuse old shards."""

    def build(b: bytes):
        seed = int.from_bytes(hashlib.sha256(b).digest()[:4], "big")
        w = np.random.default_rng(seed).standard_normal((3, 10))

        def predict(batch: np.ndarray) -> np.ndarray:
            logits = batch.astype(np.float64).mean((2, 3)) @ w
            e = np.exp(logits - logits.max(1, keepdims=True))
            return (e / e.sum(1, keepdims=True)).astype(np.float32)

        return predict

    return Model.from_checkpoint(model_id, role, blob, build)


class Report:
    """Collects checks as (name, status, detail). status is PASS, FAIL or KNOWN (a documented defect still present)."""

    def __init__(self, drive: str, out: Path):
        self.drive, self.out, self.rows = drive, out, []
        out.mkdir(parents=True, exist_ok=True)

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        print(f"[{self.drive}] {'PASS' if ok else 'FAIL'} {name} {detail}")

    def skip(self, name: str, detail: str = "") -> None:
        """A check this environment cannot run. A skip is not a pass and never hides a pass."""
        self.rows.append({"check": name, "status": "SKIP", "detail": detail})
        print(f"[{self.drive}] SKIP {name} {detail}")

    def known(self, name: str, present: bool, detail: str = "") -> None:
        self.rows.append({"check": name, "status": "KNOWN" if present else "FIXED", "detail": detail})
        print(f"[{self.drive}] {'KNOWN' if present else 'FIXED'} {name} {detail}")

    def finish(self) -> int:
        (self.out / f"{self.drive}.json").write_text(json.dumps(self.rows, indent=2) + "\n")
        failed = [r for r in self.rows if r["status"] == "FAIL"]
        print(f"[{self.drive}] {len(self.rows) - len(failed)}/{len(self.rows)} not failing, evidence {self.out / (self.drive + '.json')}")
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit("import this module")
