"""Drive the delta-lock check in a scratch git repository. The real repository gets no tag and no commit."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, git, make_pairs, parse, predictor

from roadleak import road
from roadleak.clearance import DeltaLockClearance
from roadleak.step7.lock import LockError, verify_delta_lock


class FakeFill:
    """Not an actual imputation. It only carries a non-counterfactual label to reach the guard."""

    label = "actual-s1"

    def __call__(self, pair, idx, noise):
        return pair.shortcut.copy()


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
    r.check("tagged clean matching tree issues a DeltaLockClearance", isinstance(clearance, DeltaLockClearance), f"sha {clearance.sha[:10]}")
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
    with pytest.raises(road.DeltaLockRequired) as e:
        road.score_model(model_id="m0", predict=predictor(), pairs=pairs, rankings={"r": np.random.default_rng(0).random((2, 1024))},
                         imputations=[FakeFill()], noise_seeds=[1], spec=road.RoadSpec(ks=(10,), sigma=0.01, tie_seed=0),
                         out_dir=out / "scratch" / "shards")
    r.check("scoring a non-counterfactual imputation without a DeltaLockClearance is refused", True, str(e.value)[:90])
    r.check("the refusal wrote no shard", not (out / "scratch" / "shards").exists() or not list((out / "scratch" / "shards").rglob("*.parquet")))
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
