"""Toy end-to-end run through the three seams of design D. Everything here really runs; nothing is simulated.

20 synthetic image pairs, a fake deterministic predictor, two rankings, two k values, in a throwaway git repo that
carries the real repository's .gitignore.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tmp/rd/design-D3")
sys.path.insert(0, "/tmp/rd/design-D3/skeleton")

from toy_lib import (  # noqa: E402
    REAL_REPO,
    fake_predictor,
    git,
    new_repo,
    tag_prereg_v1,
    tag_prereg_v2,
    toy_records,
    write_dataset_manifest,
    write_gate,
)

from roadleak_d import paths  # noqa: E402
from roadleak_d.analysis.pairs import write_pairs  # noqa: E402
from roadleak_d.imputation import CounterfactualImputation, counterfactual_imputation, identity_gap, leaked_part_size  # noqa: E402
from roadleak_d.provenance.lock.read import DeltaLockValues, changed_since_lock  # noqa: E402
from roadleak_d.provenance.lock.verify import verify_delta_lock  # noqa: E402
from roadleak_d.provenance.lock.write import write_lock  # noqa: E402
from roadleak_d.provenance.prereg import Undecided  # noqa: E402
from roadleak_d.provenance.run import Run  # noqa: E402
from roadleak_d.scoring.cells import StaleCell, score_cells  # noqa: E402
from roadleak_d.scoring.collect import collect, verify_manifest, write_manifest  # noqa: E402
from roadleak_d.scoring.key import AttributionMaps, Model  # noqa: E402
from roadleak_d.types import ModelRole, RoadSpec, erased_region, load_image_pairs  # noqa: E402

REPO = Path("/tmp/rd/design-D3/scratch-repo/toy")
SPEC = RoadSpec(ks=(20, 40), sigma=0.01, tie_seed=7)
SEEDS = (2, 3)


def say(step: str, msg: str) -> None:
    print(f"[{step}] {msg}")


def rankings_for(pairs) -> list[AttributionMaps]:
    """Two rankings: one that erases the watermark corner first, one random."""
    n, n_pix = len(pairs), 32 * 32
    corner = np.zeros((32, 32))
    corner[-12:, -12:] = 1.0
    wm = np.repeat(corner.reshape(1, -1), n, axis=0)
    rnd = np.random.default_rng(5).random((n, n_pix))
    return [AttributionMaps("shortcut_first", wm), AttributionMaps("random", rnd)]


def build_model(mid: str, role: ModelRole, blob: bytes) -> Model:
    return Model.from_checkpoint(mid, role, blob, lambda b: fake_predictor(1.0 + b[0] / 255.0))


def main() -> None:
    print(f"repo under test: {REPO}   (.gitignore copied from {REAL_REPO})")
    new_repo(REPO)
    run = Run.new(REPO)
    say("Step 0", f"run directory out/{run.name}")
    records, entries, descriptor = toy_records(20)
    tag_prereg_v1(REPO, write_dataset_manifest(run, entries))
    manifest = run.dataset_manifest()
    pairs = load_image_pairs(records, manifest, descriptor)
    say("Step 0", f"{len(pairs)} image pairs issued against dataset manifest {manifest.sha256[:12]} "
                  f"(anchored in tag {paths.PREREG_V1_TAG}); descriptor {descriptor.as_json()}")

    # Step 1 and Step 2: no model, scalars only
    region = erased_region(rankings_for(pairs)[0].maps[0], 20, SPEC.tie_seed, pairs[0].id)
    say("Step 1", f"identity gap (float64) = {identity_gap(pairs[0], region):.3e}  (< 1e-9 required)")
    for k in (5, 10, 20):
        sizes = [leaked_part_size(p, erased_region(rankings_for(pairs)[0].maps[i], k, SPEC.tie_seed, p.id), SPEC.sigma)
                 for i, p in enumerate(pairs[:5])]
        say("Step 2", f"k={k:2d} leaked_part_size / noise for 5 pairs: {[round(s, 1) for s in sizes]}"
                      f"{'  (watermark fully erased -> 0)' if max(sizes) == 0 else ''}")

    # Step 3: the pilot fixes the summary range in prereg-v2. N stays undecided, as the document leaves it.
    tag_prereg_v2(REPO, summary_range=(20, 40), min_n=None)
    reg = run.preregistered()
    say("Step 3", f"summary range read from tag prereg-v2: {reg.summary_range_ks()}")
    try:
        reg.order_certain_min_n()
    except Undecided as e:
        say("Step 3", f"N is undecided, as the document leaves it: {e}")

    # Step 4: gate rows
    models = [build_model("main-0", ModelRole.MAIN, b"\x10weights-a"), build_model("main-1", ModelRole.MAIN, b"\x40weights-b"),
              build_model("neg-100", ModelRole.NEGATIVE_CONTROL, b"\x01weights-c")]
    write_gate(reg, [{"id": "main-0", "role": "main", "gate": 0.91, "checkpoint_sha256": models[0].checkpoint_sha256},
                     {"id": "main-1", "role": "main", "gate": 0.86, "checkpoint_sha256": models[1].checkpoint_sha256},
                     {"id": "neg-100", "role": "negative_control", "gate": 0.04, "checkpoint_sha256": models[2].checkpoint_sha256}])
    say("Step 4", "models/gate.json written once (3 models, all pass by rule)")

    # Step 5: counterfactual scoring only
    rk = rankings_for(pairs)
    cf = CounterfactualImputation()
    cells = sum(score_cells(reg, model=m, pairs=pairs, rankings=rk, imputation=cf, noise_seeds=SEEDS, spec=SPEC) for m in models)
    say("Step 5", f"counterfactual cells computed: {cells} (shards are parquet, git-ignored)")
    again = sum(score_cells(reg, model=m, pairs=pairs, rankings=rk, imputation=cf, noise_seeds=SEEDS, spec=SPEC) for m in models)
    say("Step 5", f"resume with the same inputs recomputes: {again} cells")
    write_manifest(reg, "counterfactual")
    write_pairs(reg, [
        {"a": "shortcut_first", "b": "random", "certain": True, "counterfactual_diff_ci95": [0.04, 0.12]},
        {"a": "shortcut_first", "b": "saliency", "certain": False, "counterfactual_diff_ci95": [-0.02, 0.05]},
    ])
    say("Step 5", "pairs.json written: 1 order-certain pair, 1 uncertain pair kept with certain=false")
    git(REPO, "add", "-A")
    git(REPO, "commit", "-qm", "Step 5: counterfactual scores, manifest, pairs")
    say("Step 5", f"git status after committing the json files: '{git(REPO, 'status', '--porcelain')}' (parquet ignored)")

    # Step 6: the lock
    write_lock(reg)
    git(REPO, "add", "-A")
    git(REPO, "commit", "-qm", "Step 6: lock")
    git(REPO, "tag", "delta-lock")
    git(REPO, "push", "-q", "origin", "main", "--tags")
    lock = json.loads(reg.read(paths.LOCK))
    say("Step 6", f"lock.json fields: {sorted(lock)}")
    say("Step 6", f"locked_paths: {json.dumps(lock['locked_paths'], indent=None)}")

    # Step 7
    sys.path.insert(0, str(REPO / "src"))
    from run_step7 import run_step7  # the only outside importer of step7

    out = run_step7(reg, models=models, pairs=pairs, rankings=rk, noise_seeds=SEEDS, spec=SPEC,
                    scales=(0.5, 1.0), require_push=True, selfcheck_rows=100, stop_after=2)
    say("Step 7", f"self check vs real Quantus: {out['selfcheck']}")
    say("Step 7", f"INTERRUPTED after {out['cells']} cells (interrupted={out['interrupted']})")
    say("Step 7", f"git status mid-run: '{git(REPO, 'status', '--porcelain')}' (shards are ignored, so the tree is clean)")
    out2 = run_step7(reg, models=models, pairs=pairs, rankings=rk, noise_seeds=SEEDS, spec=SPEC,
                     scales=(0.5, 1.0), require_push=True, selfcheck_rows=10)
    say("Step 7", f"resumed: verify passed again and {out2['cells']} further cells were computed")
    git(REPO, "add", "-A")
    git(REPO, "commit", "-qm", "Step 7: actual scores manifest")
    say("Step 7", f"manifest.json committed; shards in it: {verify_manifest(reg, 'actual')}")

    # Step 8: collect
    from roadleak_d.step7.imputations import ActualImputation, PlaceboImputation  # noqa: PLC0415

    clearance = verify_delta_lock(reg, require_push=True)
    imps = [ActualImputation(clearance, 0.5), ActualImputation(clearance, 1.0), PlaceboImputation(clearance)]
    df = collect(reg, models=models, pairs=pairs, rankings=rk, imputations=imps, noise_seeds=SEEDS, spec=SPEC)
    say("Step 8", f"collect: {len(df)} actual rows = {len(models)}*{len(SEEDS)}*{len(rk)}*{len(SPEC.ks)}*{len(pairs)}*3")
    cfdf = collect(reg, models=models, pairs=pairs, rankings=rk, imputations=[cf], noise_seeds=SEEDS, spec=SPEC)
    merged = cfdf.groupby("imputation")["p_correct"].mean()
    say("Step 8", f"mean p_correct counterfactual={merged.iloc[0]:.4f}, "
                  f"actual s1={df[df.imputation == 'actual-s1']['p_correct'].mean():.4f}, "
                  f"placebo={df[df.imputation == 'placebo']['p_correct'].mean():.4f}")
    values = DeltaLockValues(clearance)
    say("Step 8", f"locked values: bound={values['equivalence_bound']}, summary range={values.summary_range_ks} "
                  f"(from {paths.PREREG_V2_TAG}), order-certain pairs={values.order_certain_pairs.n_certain}, "
                  f"uncertain={values.order_certain_pairs.n_uncertain}")
    say("Step 8", f"changed_since_lock: {changed_since_lock(clearance)}")

    # stale: the same model id with another checkpoint
    retrained = build_model("main-0", ModelRole.MAIN, b"\x99weights-a2")
    try:
        score_cells(reg, model=retrained, pairs=pairs, rankings=rk, imputation=cf, noise_seeds=SEEDS, spec=SPEC)
        say("stale", "NOT BLOCKED: stale shards were reused")
    except StaleCell as e:
        say("stale", f"blocked: {e}")

    # a new run for the recompute
    run2 = Run.new(REPO)
    write_dataset_manifest(run2, entries)  # the same dataset, registered again under the new run
    reg2 = run2.preregistered()
    n = score_cells(reg2, model=retrained, pairs=pairs, rankings=rk, imputation=cf, noise_seeds=SEEDS, spec=SPEC)
    say("new run", f"{run2.name}: {n} cells computed with the new checkpoint")
    print("\nTOY RUN OK")


if __name__ == "__main__":
    main()
