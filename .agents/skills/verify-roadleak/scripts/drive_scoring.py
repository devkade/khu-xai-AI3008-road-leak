"""Drive the ROAD scoring loop: shard layout, row counts, resume, and the known stale-shard defect."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, make_pairs, parse, predictor

from roadleak import road
from roadleak.imputation import CounterfactualImputation

SPEC = road.RoadSpec(ks=(10, 50), sigma=0.01, tie_seed=0, batch=2)


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("scoring", out)
    pairs = make_pairs(out, 3)
    rankings = {k: np.random.default_rng(i).random((3, 1024)) for i, k in enumerate(("r1", "r2"))}
    shards = out / "scratch" / "shards"

    def run(pred, rk=rankings):
        return road.score_model(model_id="m0", predict=pred, pairs=pairs, rankings=rk, imputations=[CounterfactualImputation(0.01)],
                                noise_seeds=[1, 2], spec=SPEC, out_dir=shards)

    r.check("first run computes 4 cells (2 seeds x 2 rankings)", run(predictor(1)) == 4)
    df = road.collect(shards, model_ids=["m0"], noise_seeds=[1, 2], rankings=["r1", "r2"], imputations=["counterfactual"], spec=SPEC, pairs=pairs)
    r.check("rows = cells x ks x pairs", len(df) == 4 * len(SPEC.ks) * len(pairs), f"{len(df)} rows")
    r.check("probabilities lie in [0,1]", bool(df.p_correct.between(0, 1).all()))
    df.to_csv(out / "scores_counterfactual.csv", index=False)
    r.check("a finished run is skipped on re-run", run(predictor(1)) == 0)
    (shards / "m0" / "1-r1-counterfactual.parquet").unlink()
    r.check("a deleted shard is the only cell recomputed", run(predictor(1)) == 1)
    try:
        (shards / "m0" / "2-r2-counterfactual.parquet").unlink()
        road.collect(shards, model_ids=["m0"], noise_seeds=[1, 2], rankings=["r1", "r2"], imputations=["counterfactual"], spec=SPEC, pairs=pairs)
        r.check("collect raises on a missing cell", False)
    except road.RowCountError as e:
        r.check("collect raises on a missing cell", True, str(e)[:80])
    run(predictor(1))
    stale = run(predictor(2), rk={k: v[::-1].copy() for k, v in rankings.items()})
    r.known("stale shards are reused after the model weights and attribution maps change",
            stale == 0, f"cells recomputed with other weights and maps: {stale} (0 means the old shards were reused)")
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
