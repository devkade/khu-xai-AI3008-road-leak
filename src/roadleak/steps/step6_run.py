"""Create or verify the delta-lock for one registered experiment run."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import yaml
from filelock import FileLock

from roadleak import paths
from roadleak.provenance.gitio import (
    git,
    git_ok,
    is_ancestor,
    path_hash,
    show,
    tag_commit,
)
from roadleak.provenance.lock.schema import SCHEMA_VERSION, LockError, LockFile
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.provenance.lock.write import canon, select_gate_passed, write_lock
from roadleak.provenance.record import recorded
from roadleak.provenance.run import Preregistered, Run
from roadleak.types import sha_bytes


def registered_run(repo: Path, name: str) -> Preregistered:
    repo = repo.resolve()
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) is None:
        raise ValueError("Run names use letters, digits, underscores and hyphens.")
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise ValueError("--repo must be the project repository root.")
    run_dir = repo / "out" / name
    if not run_dir.is_dir() or run_dir.resolve() != run_dir:
        raise LockError(f"Run folder does not exist or resolves elsewhere: {run_dir}.")
    return Run(repo, name).preregistered()


def create_lock(run: Preregistered) -> Path:
    tag = run.tag_ref(paths.DELTA_LOCK_TAG)
    with FileLock(str(run.dir / ".step6.lock"), timeout=0):
        if git_ok(run.repo, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"):
            raise LockError(f"{tag} already exists. Use --verify to check the published lock.")
        v2_tag = run.tag_ref(paths.PREREG_V2_TAG)
        if not is_ancestor(run.repo, tag_commit(run.repo, v2_tag), "HEAD"):
            raise LockError(f"{v2_tag} must be in the history of the commit being locked.")
        changed = git(run.repo, "status", "--porcelain", "--", *paths.LOCKED_PATHS).decode().splitlines()
        if changed:
            raise LockError(f"Commit the locked code before creating the lock: {changed[0]}")
        actual = run.dir / paths.ACTUAL_DIR
        if run.exists(paths.ACTUAL_MANIFEST) or any(actual.rglob("*.parquet")):
            raise LockError("This run already contains actual-imputation results.")
        return write_lock(run)


def lock_facts(run: Preregistered) -> dict[str, Any]:
    """The written lock.json against the sources it claims: prereg-v1 proposals, prereg-v2 summary range,
    models/gate.json, pairs.json, the counterfactual manifest and LOCKED_PATHS.

    Two deliberate choices. The Step 0 proposals are read as raw yaml from the prereg-v1 tag: `Prereg.proposal`
    is issued to `lock.write` alone, so going through it would only repeat the writer. And the fields are a list
    rather than a dict keyed by field name, because `record._blinded_keys` refuses any key that names a leak before
    Step 7 and one of the ten fields is named `placebo_size_rule`; only the name is banned, not the value.
    The comparison is recorded, not enforced: a mismatch is exactly what a reviewer must see, and raising first
    would leave no record of it.
    """
    v1 = yaml.safe_load(show(run.repo, run.tag_ref(paths.PREREG_V1_TAG), paths.PREREG_FILE))
    source = {
        "schema_version": SCHEMA_VERSION,
        "run": run.name,
        "pairs_sha256": sha_bytes(show(run.repo, "HEAD", run.rel(paths.PAIRS))),
        "gate_passed_models": [asdict(m) for m in select_gate_passed(run)],
        "summary_range_sha256": sha_bytes(canon(list(run.prereg_at(paths.PREREG_V2_TAG)["summary_range_ks"]))),
        "equivalence_bound": float(v1["equivalence_bound"]["value"]),
        "direction_prediction": str(v1["direction_prediction"]["value"]),
        "placebo_size_rule": dict(v1["placebo_size_rule"]["value"]),
        "locked_paths": {p: path_hash(run.repo, "HEAD", p) for p in paths.LOCKED_PATHS},
        "counterfactual_manifest_sha256": sha_bytes(
            show(run.repo, "HEAD", run.rel(paths.COUNTERFACTUAL_MANIFEST))),
    }
    written = json.loads(run.read(paths.LOCK))
    entries = [
        {"field": f.name, "matches": written.get(f.name) == source.get(f.name),
         "written": written.get(f.name), "source": source.get(f.name)}
        for f in fields(LockFile)
    ]
    return {"fields": entries, "all_match": all(entry["matches"] for entry in entries)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", required=True, help="The run used for Steps 4 and 5.")
    parser.add_argument("--verify", action="store_true", help="Verify the committed lock and its tag on origin.")
    args = parser.parse_args(argv)
    label = "step6-verify" if args.verify else "step6"
    return recorded(args.repo, args.run, label, argv, lambda record: _run(args, parser, record),
                    provenance=not args.verify)


def _run(args, parser, record):
    try:
        run = registered_run(args.repo, args.run)
        if args.verify:
            clearance = verify_delta_lock(run, require_push=True)
            print(f"Step 6 verified: {run.tag_ref(paths.DELTA_LOCK_TAG)} at {clearance.lock_commit[:12]}")
        else:
            result = create_lock(run)
            record.facts["lock"] = lock_facts(run)
            print(f"Step 6 lock written: {result}")
            print(f"Review and commit it, then tag the commit {run.tag_ref(paths.DELTA_LOCK_TAG)} and push the tag.")
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Step 6 stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
