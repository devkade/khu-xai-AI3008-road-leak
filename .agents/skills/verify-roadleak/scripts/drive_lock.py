"""Drive the delta-lock check in a scratch git repository. The real repository gets no tag and no commit."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, git, make_model, make_pairs, make_run, parse

from roadleak.clearance import DeltaLockClearance
from roadleak.imputation import LeakedImputation
from roadleak.provenance.prereg import DeltaLockRequired
from roadleak.scoring.cells import score_cells
from roadleak.scoring.key import AttributionMaps
from roadleak.step7.lock import LockError, verify_delta_lock
from roadleak.types import RoadSpec


class Sneaky:
    """Neither the counterfactual imputation nor a leaked one: the scorer must refuse the type."""

    label = "sneaky"

    def descriptor(self):
        return {"kind": "sneaky"}

    def apply(self, pair, region, z_cf):
        return z_cf


def fresh_repo(base: Path) -> Path:
    repo = base / "scratch" / "lockrepo"
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "verify@example.invalid")
    git(repo, "config", "user.name", "verify")
    (repo / "lock.json").write_text('{"a": 1}')
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "lock")
    return repo


def raises(fn) -> str | None:
    try:
        fn()
    except LockError as e:
        return str(e)
    return None


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("lock", out)
    repo = fresh_repo(out)
    msg = raises(lambda: verify_delta_lock("lock.json", repo=repo))
    r.check("no tag fails", msg is not None, msg or "")
    git(repo, "tag", "delta-lock")
    clearance = verify_delta_lock("lock.json", repo=repo)
    r.check("tagged clean matching tree issues a DeltaLockClearance", isinstance(clearance, DeltaLockClearance),
            f"sha {clearance.sha[:10]}")
    (repo / "other.txt").write_text("x")
    msg = raises(lambda: verify_delta_lock("lock.json", repo=repo))
    r.check("a dirty tree fails", msg is not None and "uncommitted" in msg, msg or "")
    git(repo, "add", "other.txt")
    git(repo, "commit", "-qm", "unrelated code change after the tag")
    still = raises(lambda: verify_delta_lock("lock.json", repo=repo))
    r.known("a clean commit after the tag that touches other files still gets a DeltaLockClearance", still is None,
            "the lock covers lock.json only, not the code, the models or the analysis")
    (repo / "lock.json").write_text('{"a": 2}')
    git(repo, "commit", "-qam", "edit the lock after the tag")
    msg = raises(lambda: verify_delta_lock("lock.json", repo=repo))
    r.check("a lock.json that differs from the tag fails", msg is not None and "differs" in msg, msg or "")

    pairs = make_pairs(out, 2)
    run = make_run(out)
    rankings = [AttributionMaps("r", np.random.default_rng(0).random((2, 1024)))]
    spec = RoadSpec(ks=(10,), sigma=0.01, tie_seed=0)
    with pytest.raises(DeltaLockRequired) as e:
        score_cells(run, model=make_model(), pairs=pairs, rankings=rankings, imputation=Sneaky(), noise_seeds=[1], spec=spec)
    r.check("scoring an unknown imputation type is refused", "unknown imputation type" in str(e.value), str(e.value)[:80])
    r.check("the refusal wrote no shard", not list(run.dir.rglob("*.parquet")))

    class OutsideStep7(LeakedImputation):
        label = "actual-s1"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    with pytest.raises(DeltaLockRequired) as e:
        OutsideStep7(clearance)
    r.check("an imputation with a leaked part cannot be defined outside step7", "step7" in str(e.value), str(e.value)[:70])
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
