"""Shared helpers for the verify-roadleak drives. Every drive writes only under its --out directory."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from roadleak.provenance.run import Run
from roadleak.types import ShortcutDescriptor, load_image_pairs, sha_array


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="evidence directory for this drive (created)")
    return p.parse_args()


def make_pairs(out: Path, n: int = 3, size: int = 12, alpha: float = 0.5, seed: int = 0):
    """Issue image pairs the only way the code allows: against a committed dataset manifest in a scratch repository."""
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
        (d / "dataset-manifest.json").write_text(json.dumps({str(i): sha_array(c) for i, (_, c) in records.items()}))
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "dataset manifest")
    manifest = Run(repo, "run-001").dataset_manifest()
    return list(load_image_pairs(records, manifest, ShortcutDescriptor(size=size, alpha=alpha)))


def predictor(seed: int = 1):
    w = np.random.default_rng(seed).standard_normal((3, 10))

    def fn(batch: np.ndarray) -> np.ndarray:
        logits = batch.astype(np.float64).mean((2, 3)) @ w
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True)).astype(np.float32)

    return fn


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True, text=True)


class Report:
    """Collects checks as (name, status, detail). status is PASS, FAIL or KNOWN (a documented defect that is still present)."""

    def __init__(self, drive: str, out: Path):
        self.drive, self.out, self.rows = drive, out, []
        out.mkdir(parents=True, exist_ok=True)

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        print(f"[{self.drive}] {'PASS' if ok else 'FAIL'} {name} {detail}")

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
