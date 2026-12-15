"""Common provenance checks for the three pre-training entry points."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from roadleak import paths
from roadleak.provenance.gitio import git, git_ok, show
from roadleak.provenance.run import RunError
from roadleak.types import ShortcutDescriptor, sha_bytes, watermark_pieces

STEP0 = "step0.json"
STEP1_INPUTS = "checks/step1-inputs.json"
EARLY_OUTPUTS = (STEP0, paths.REGISTRATION, paths.DATASET_MANIFEST, STEP1_INPUTS,
                 paths.IDENTITY, paths.IMPL_COMPARE, paths.EXPOSURE,
                 "provenance/step0.json", "provenance/step1.json", "provenance/step2.json")
CORNERS = {"bottom_right": "br", "bottom_left": "bl", "top_right": "tr", "top_left": "tl", "center": "center"}


def run_location(repo: Path, name: str) -> tuple[Path, Path]:
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) is None:
        raise ValueError("Run names use letters, digits, underscores and hyphens.")
    repo = repo.resolve()
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise ValueError("--repo must be the project repository root.")
    folder = repo / "out" / name
    if folder.resolve() != folder:
        raise RunError(f"Run directory resolves to a different path: {folder}")
    return repo, folder


def require_clean_inputs(repo: Path, name: str) -> None:
    """Allow this run's fresh outputs to accumulate before the prereg-v1 commit."""
    tracked = git(repo, "status", "--porcelain", "--untracked-files=no").decode().splitlines()
    untracked = git(repo, "ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
    allowed = {f"out/{name}/{file}" for file in EARLY_OUTPUTS}
    changes = tracked + [f"?? {file}" for file in untracked if file and file not in allowed]
    if changes:
        raise RunError(f"Commit or move uncommitted inputs before running this step: {changes[0]}")


def code_sha256(repo: Path, rev: str = "HEAD") -> str:
    """Hash the committed source and environment paths, independently of output-only commits."""
    return sha_bytes(git(repo, "ls-tree", rev, "--", "src", "run_step7.py", "pyproject.toml", "uv.lock"))


def settings_sha256(config: bytes) -> str:
    entries = yaml.safe_load(config)
    # Step 0 creates the value filled in before prereg-v1 is tagged.
    entries.pop("dataset_manifest_sha256", None)
    return sha_bytes(yaml.safe_dump(entries, sort_keys=True).encode())


def check_preparation(repo, record, config, manifest_sha256):
    if "code_sha256" not in record or "settings_sha256" not in record:
        raise RunError("The Step 0 record predates the input fingerprints. Prepare a new run.")
    if record["code_sha256"] != code_sha256(repo):
        raise RunError("The experiment code changed after Step 0. Prepare a new run.")
    if record["settings_sha256"] != settings_sha256(config):
        raise RunError("The settings changed after Step 0. Prepare a new run with those settings.")
    if record["dataset_manifest_sha256"] != manifest_sha256:
        raise RunError("The dataset manifest does not match Step 0.")


def prepared_run(repo: Path, name: str, run_type):
    repo, folder = run_location(repo, name)
    for file in (STEP0, paths.REGISTRATION, paths.DATASET_MANIFEST):
        if not (folder / file).is_file():
            raise RunError(f"Missing {folder / file}. Prepare this run with Step 0 first.")
    require_clean_inputs(repo, name)
    run = run_type(repo, name)
    record = json.loads(run.read(STEP0))
    tag = run.tag_ref(paths.PREREG_V1_TAG)
    if git_ok(repo, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"):
        sealed = run.preregistered()
        config = show(repo, tag, paths.PREREG_FILE)
        prereg = sealed.prereg_at(paths.PREREG_V1_TAG)
        manifest = sealed.dataset_manifest()
    else:
        config = (repo / paths.PREREG_FILE).read_bytes()
        prereg = run.prereg_working()
        manifest = run.dataset_manifest()
    check_preparation(repo, record, config, manifest.sha256)
    return run, record, prereg, manifest, yaml.safe_load(config)


def watermark_descriptor(prereg, size: int, alpha: float) -> ShortcutDescriptor:
    settings = prereg["watermark"]
    if settings["blend"] != "alpha":
        raise ValueError("The early checks require an alpha-blended watermark.")
    pattern = settings.get("pattern", "solid")
    color2 = tuple(settings["color2"]) if settings.get("color2") is not None else None
    kernel = tuple(tuple(float(v) for v in row) for row in settings["kernel"]) if settings.get("kernel") is not None else None
    return ShortcutDescriptor(size, alpha, tuple(settings["color"]), CORNERS[settings["position"]],
                              watermark_pieces(settings), pattern=pattern, color2=color2, kernel=kernel,
                              block=int(settings.get("block", 1)),
                              palette=tuple(tuple(rgb) for rgb in settings.get("palette", ())))
