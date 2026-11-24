"""`Run` is the output folder out/<name>/ plus the repository it lives in. Two phases, two classes.

    Run           Steps 0-2, before the prereg-v1 tag. Reads the working-copy prereg.yaml.
    Preregistered Steps 3-9, after the prereg-v1 tag. Values come from tags only.

`Preregistered` is issued by `Run.preregistered()` alone, so a function that is legal only after prereg-v1
takes a `Preregistered` and misuse is a type error as well as a runtime error.

Every file in the run directory is written once. A recompute is a new run (docs/experiment.md 3절 도입, AGENTS.md).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from roadleak.paths import (
    DATASET_MANIFEST,
    DELTA_LOCK_TAG,
    PREREG_FILE,
    PREREG_V1_TAG,
    PREREG_V2_TAG,
    REGISTRATION,
)
from roadleak.provenance.gitio import git_ok, show, show_if_present
from roadleak.provenance.prereg import Prereg, load
from roadleak.types import _ISSUED, DatasetManifest, sha_bytes


class RunError(RuntimeError):
    pass


class PhaseError(RunError):
    pass


class Immutable(RunError):
    pass


_PREREGISTERED = object()


class _RunBase:
    def __init__(self, repo: str | Path, name: str):
        self.repo = Path(repo).resolve()
        self.name = name
        self.dir = self.repo / "out" / name
        self.dir.mkdir(parents=True, exist_ok=True)

    def rel(self, name: str) -> str:
        return f"out/{self.name}/{name}"

    def exists(self, name: str) -> bool:
        return (self.dir / name).exists()

    def read(self, name: str) -> bytes:
        return (self.dir / name).read_bytes()

    def tag_ref(self, logical: str) -> str:
        """Resolve a logical stage tag to this run's immutable registration refs.

        Runs without registration.json retain the original global tag names.
        """
        rel = self.rel(REGISTRATION)
        committed = show_if_present(self.repo, "HEAD", rel)
        if not self.exists(REGISTRATION):
            scoped_v1 = f"refs/tags/runs/{self.name}/{PREREG_V1_TAG}"
            if committed is not None or git_ok(self.repo, "rev-parse", "--verify", scoped_v1):
                raise Immutable(f"{rel} is committed or preregistered but missing")
            return logical
        body = self.read(REGISTRATION)
        if committed is not None and body != committed:
            raise Immutable(f"{rel} differs from HEAD")
        refs = json.loads(body)
        expected = {tag: f"runs/{self.name}/{tag}" for tag in (PREREG_V1_TAG, PREREG_V2_TAG, DELTA_LOCK_TAG)}
        if refs != expected:
            raise PhaseError("registration.json must use this run's three stage tags")
        return refs.get(logical, logical)

    def dataset_manifest(self) -> DatasetManifest:
        """The only issuer of a DatasetManifest. Step 0 writes the file; `Preregistered` adds the prereg anchor."""
        rel = self.rel(DATASET_MANIFEST)
        blob = self.read(DATASET_MANIFEST)
        committed = show_if_present(self.repo, "HEAD", rel)
        if committed is not None and committed != blob:
            raise Immutable(f"{rel} differs from HEAD; the dataset manifest is written once")
        return DatasetManifest({int(k): v for k, v in json.loads(blob).items()}, sha_bytes(blob), _token=_ISSUED)

    def written(self, name: str) -> bool:
        """True if `name` exists on disk, in the index, or in HEAD: the cases `write_once` refuses."""
        rel = self.rel(name)
        return ((self.dir / name).exists() or git_ok(self.repo, "ls-files", "--error-unmatch", rel)
                or git_ok(self.repo, "cat-file", "-e", f"HEAD:{rel}"))

    def write_once(self, name: str, data: bytes) -> Path:
        """The only sanctioned writer. Refuses an existing file and any path already in the index or HEAD."""
        p = (self.dir / name).resolve()
        if self.dir not in p.parents:
            raise Immutable(f"{name} is outside {self.dir}")
        rel = self.rel(name)
        if self.written(name):
            raise Immutable(f"{rel} already exists or is committed; results are never modified, start a new run")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return p


class Run(_RunBase):
    """Phase 0: Steps 0-2."""

    @classmethod
    def new(cls, repo: str | Path, *, scoped_tags: bool = False) -> Run:
        out = Path(repo).resolve() / "out"
        nums = [int(m.group(1)) for p in out.glob("run-*") if (m := re.fullmatch(r"run-(\d+)", p.name))] if out.exists() else []
        run = cls(repo, f"run-{max(nums, default=0) + 1:03d}")
        if scoped_tags:
            refs = {tag: f"runs/{run.name}/{tag}" for tag in (PREREG_V1_TAG, PREREG_V2_TAG, DELTA_LOCK_TAG)}
            run.write_once(REGISTRATION, (json.dumps(refs, indent=2, sort_keys=True) + "\n").encode())
        return run

    def prereg_working(self) -> Prereg:
        return load(self.repo / PREREG_FILE)

    def preregistered(self) -> Preregistered:
        if not git_ok(self.repo, "rev-parse", "--verify", f"refs/tags/{self.tag_ref(PREREG_V1_TAG)}^{{commit}}"):
            raise PhaseError(f"tag {PREREG_V1_TAG} is missing: Step 3 and later must not start")
        return Preregistered(self.repo, self.name, _PREREGISTERED)


class Preregistered(_RunBase):
    """Phase 1: Steps 3-9. There is no working-copy prereg accessor here on purpose."""

    def __init__(self, repo: str | Path, name: str, token: object):
        if token is not _PREREGISTERED:
            raise PhaseError("Preregistered is issued by Run.preregistered() only")
        super().__init__(repo, name)

    def prereg_at(self, tag: str) -> Prereg:
        ref = self.tag_ref(tag)
        if self.exists(REGISTRATION):
            anchored = show(self.repo, self.tag_ref(PREREG_V1_TAG), self.rel(REGISTRATION))
            if self.read(REGISTRATION) != anchored:
                raise Immutable("registration.json differs from prereg-v1; start a new run")
        # SOURCE_TAG describes the logical stage; registration.json records its actual git ref.
        return Prereg.from_bytes(show(self.repo, ref, PREREG_FILE), f"tag {tag}")

    def dataset_manifest(self) -> DatasetManifest:
        """The committed dataset manifest, whose sha256 the prereg-v1 tag records (docs/experiment.md 3.2).

        Three anchors. The working copy equals HEAD, the sha256 equals the one inside the prereg-v1 tag, and
        `write_once` refuses a second version. Editing the file and committing it after Step 0 is refused, a new
        run must repeat the same dataset, and a caller cannot build this object at all.
        """
        manifest = super().dataset_manifest()
        want = str(self.prereg_at(PREREG_V1_TAG)["dataset_manifest_sha256"])
        if manifest.sha256 != want:
            raise Immutable(
                f"{self.rel(DATASET_MANIFEST)} hashes to {manifest.sha256[:12]}, "
                f"but tag {PREREG_V1_TAG} registered {want[:12]}"
            )
        return manifest

    def summary_range_ks(self) -> tuple[int, ...]:
        """The summary range, read from the prereg-v2 tag blob and nowhere else (docs/experiment.md 3.2)."""
        return tuple(int(k) for k in self.prereg_at(PREREG_V2_TAG)["summary_range_ks"])

    def order_certain_min_n(self) -> int:
        """N, the minimum number of order-certain pairs. Undecided until Step 3 fixes it in prereg-v2."""
        return int(self.prereg_at(PREREG_V2_TAG)["order_certain_min_n"])
