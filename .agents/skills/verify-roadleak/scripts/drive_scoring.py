"""Drive the ROAD scoring loop: shard layout, the content-addressed cell key, resume, and the manifest."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, make_model, make_pairs, make_run, parse

from roadleak.scoring.cells import CorruptCell, StaleCell, score_cells
from roadleak.scoring.collect import (
    ManifestError,
    collect,
    verify_manifest,
    write_manifest,
)
from roadleak.scoring.key import AttributionMaps
from roadleak.types import RoadSpec

SPEC = RoadSpec(ks=(10, 50), sigma=0.01, tie_seed=0, batch=2)


def maps(pairs, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [AttributionMaps("r1", rng.random((len(pairs), 1024))), AttributionMaps("r2", rng.random((len(pairs), 1024)))]


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("scoring", out)
    pairs = make_pairs(out, 3)
    run = make_run(out)
    m = make_model()
    rankings = maps(pairs)

    def score(model, spec=SPEC, rk=rankings):
        return score_cells(run, model=model, pairs=pairs, rankings=rk, imputation=Counterfactual(),
                           noise_seeds=[1, 2], spec=spec)

    from roadleak.imputation import CounterfactualImputation as Counterfactual

    r.check("first run computes 4 cells (2 seeds x 2 rankings)", score(m) == 4)
    df = _collect_after_manifest(run, m, pairs, rankings)
    r.check("rows = cells x ks x pairs", len(df) == 4 * len(SPEC.ks) * len(pairs), f"{len(df)} rows")
    r.check("probabilities lie in [0,1]", bool(df.p_correct.between(0, 1).all()))
    df.to_csv(out / "scores_counterfactual.csv", index=False)
    r.check("a finished run is skipped on re-run", score(m) == 0)
    (run.dir / "scores/counterfactual/main-0/1-r1-counterfactual.parquet").unlink()
    r.check("a deleted shard is the only cell recomputed", score(m) == 1)

    r.check("changed weights are refused, not reused", _raises(lambda: score(make_model(b"weights-b")), StaleCell))
    r.check("changed attribution maps are refused, not reused",
            _raises(lambda: score(m, rk=maps(pairs, seed=9)), StaleCell))
    r.check("a changed spec is refused", _raises(lambda: score(m, spec=RoadSpec(ks=SPEC.ks, sigma=0.1, tie_seed=0)), StaleCell))

    r.check("the manifest covers every shard", verify_manifest(run, "counterfactual") == 4)
    p = run.dir / "scores/counterfactual/main-0/1-r1-counterfactual.parquet"
    p.write_bytes(p.read_bytes() + b"x")
    r.check("the manifest catches a tampered shard", _raises(lambda: verify_manifest(run, "counterfactual"), ManifestError))
    p.write_bytes(b"not parquet")
    r.check("an unreadable shard is reported as corrupt", _raises(lambda: score(m), CorruptCell))
    return r.finish()


def _collect_after_manifest(run, m, pairs, rankings):
    """collect() checks the manifest first, so the drive writes it here and reports that order."""
    write_manifest(run, "counterfactual")
    from roadleak.imputation import CounterfactualImputation

    return collect(run, models=[m], pairs=pairs, rankings=rankings, imputations=[CounterfactualImputation()],
                   noise_seeds=[1, 2], spec=SPEC)


def _raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


if __name__ == "__main__":
    sys.exit(main())
