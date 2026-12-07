"""Exploratory LeRF and combined ROAD scoring on a finished run (NOT a preregistered Step; docs/experiment.md 3.4).

MoRF = erase most relevant first (the repo's registered scoring); LeRF = erase least relevant first. Both use the
same models, attribution maps, photos, noise seeds, sigma, tie seed and NLI as the run's Step 5/7 cells, so the only
difference is the erase order. A LeRF map is the negated map: `erased_region` sorts by `-a`, so negating makes it
sort ascending (least relevant first) with the same per-pair tie draw.

The actual imputation (watermark fill) is built only here, from `roadleak.steps.step7`, after
`verify_delta_lock(require_push=True)` issues a clearance. This file lives outside the repository on purpose:
`verify_delta_lock` refuses a dirty worktree, and this driver writes no file under it.

Output: one parquet per model, columns of `ROAD_ROW_COLUMNS` plus `direction` (`morf`/`lerf`), and a meta json.

    python scripts/lerf_combined.py --repo <run clone> --run ext-alpha03 \
        --maps-from <dir with maps/*.npz> --checkpoints <dir> --data-root <cifar> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PAPER_GRID = (10, 20, 30, 40, 50, 60, 70, 80, 90)  # pytorch-grad-cam ROADCombined percentiles
DIRECTIONS = ("morf", "lerf")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--maps-from", required=True)
    p.add_argument("--checkpoints", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--only-model", default="")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo))  # run_step7.py, the one root module allowed to import step7
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import roadleak
    if repo not in Path(roadleak.__file__).resolve().parents:
        raise SystemExit(f"imported roadleak from {roadleak.__file__}, not the run clone {repo}")

    import run_step7  # noqa: F401  (imports roadleak.steps.step7; docs/experiment.md 3.2)
    from roadleak import paths
    from roadleak.provenance.lock.write import select_gate_passed
    from roadleak.scoring import cells
    from roadleak.scoring.key import Model
    from roadleak.steps import step4_models
    from roadleak.steps.step6_run import registered_run
    from roadleak.training import (
        TrainConfig,
        _Deterministic,
        predictor,
        trained_weights,
    )
    from roadleak.types import ModelRole, RoadSpec, image_pairs_sha256, load_image_pairs

    imputations = sys.modules["roadleak.steps.step7.imputations"]
    from roadleak.imputation import CounterfactualImputation
    from roadleak.provenance.lock.verify import verify_delta_lock

    run = registered_run(repo, args.run)
    v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
    summary = run.summary_range_ks()
    ks = tuple(sorted(set(PAPER_GRID) | set(summary)))
    cfg = TrainConfig.from_prereg(v1)
    device = step4_models._resolve_device(args.device)
    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    run_args = step4_models.RunArgs(str(repo), args.run, args.checkpoints, args.data_root, device)
    test = step4_models._load_splits(run_args, run, v1)["test"]
    pairs = load_image_pairs(test.records(), run.dataset_manifest(), descriptor)
    pair_ids = [pair.id for pair in pairs]
    pair_hash = image_pairs_sha256(pairs)
    print(f"{args.run}: {len(pairs)} target photos, alpha {v2['alpha']}, summary {list(summary)}, ks {list(ks)}",
          flush=True)

    clearance = verify_delta_lock(run, require_push=True)  # issues the only clearance actual imputations accept
    methods = [name for name in v1["methods"] if name != "random"]
    seeds = tuple(int(seed) for seed in v1["noise_seeds_measure"])
    spec_json = {"ks": list(ks), "sigma": float(v1["sigma"]), "tie_seed": int(v1["tie_seed"])}
    spec = RoadSpec(ks, float(v1["sigma"]), int(v1["tie_seed"]), batch=cfg.batch_size)

    passed = [m for m in select_gate_passed(run) if m.role == "main"]
    jobs = {job.model_id: job for job in step4_models.plan(run, ModelRole.MAIN)}
    if args.only_model:
        passed = [m for m in passed if m.id == args.only_model]
    print(f"{args.run}: {len(passed)} gate-passed main models; guard {cells._guard.__name__}", flush=True)

    meta_cells = {}
    for passed_model in passed:
        job = jobs[passed_model.id]
        raw = out_dir / f"{args.run}__{passed_model.id}.parquet"
        sidecar = out_dir / f"{args.run}__{passed_model.id}.meta.json"
        with _Deterministic():
            blob = trained_weights(job, cfg, args.checkpoints)
            from roadleak.types import sha_bytes
            if sha_bytes(blob) != passed_model.checkpoint_sha256:
                raise SystemExit(f"{passed_model.id}: checkpoint bytes differ from Step 4")
            model = Model.from_checkpoint(passed_model.id, job.role, blob,
                                          lambda weights: predictor(weights, cfg, device))
            rankings = load_maps(Path(args.maps_from) / f"{passed_model.id}.npz", run, passed_model.id,
                                 methods, pair_ids, pair_hash)
        cell_meta = {
            "model_id": passed_model.id,
            "checkpoint_sha256": passed_model.checkpoint_sha256,
            "maps_sha256": {item.name: item.sha256 for item in rankings},
            "spec": spec_json,
            "summary": list(summary),
            "pair_hash": pair_hash,
            "pair_ids": pair_ids,
            "seeds": list(seeds),
            "methods": methods,
            "lock_commit": clearance.lock_commit,
        }
        if raw.exists() and sidecar.exists() and json.loads(sidecar.read_text()) == cell_meta:
            print(f"{passed_model.id}: done, skip", flush=True)
            meta_cells[passed_model.id] = cell_meta
            continue
        if raw.exists() or sidecar.exists():
            raise SystemExit(f"{passed_model.id}: partial output exists, refusing to mix runs")

        frames = []
        for direction in DIRECTIONS:
            for maps in (rankings if direction == "morf" else [least_relevant(item) for item in rankings]):
                for imputation in (CounterfactualImputation(), imputations.ActualImputation(clearance, 1.0)):
                    cells._guard(imputation, clearance if isinstance(imputation, imputations.ActualImputation) else None,
                                 model)
                    for seed in seeds:
                        started = time.monotonic()
                        frame = cells._score_cell(model, pairs, maps, imputation, seed, spec,
                                                  workers=args.workers or None)
                        frame = frame.assign(direction=direction)
                        frames.append(frame)
                        print(f"{passed_model.id} {direction} {imputation.label} seed {seed}: "
                              f"{len(frame)} rows in {time.monotonic() - started:.1f}s", flush=True)
        data = pd.concat(frames, ignore_index=True)
        data.to_parquet(raw, index=False)
        sidecar.write_text(json.dumps(cell_meta, sort_keys=True))
        meta_cells[passed_model.id] = cell_meta
        print(f"{passed_model.id}: wrote {len(data)} rows to {raw}", flush=True)

    (out_dir / f"{args.run}.meta.json").write_text(json.dumps({
        "run": args.run,
        "lock_commit": clearance.lock_commit,
        "prereg": {"alpha": v2["alpha"], "watermark_size": v2["watermark_size"], "sigma": v1["sigma"],
                   "tie_seed": v1["tie_seed"], "ks_registered": list(v1["ks"])},
        "ks": list(ks),
        "paper_grid": list(PAPER_GRID),
        "summary": list(summary),
        "seeds": list(seeds),
        "methods": methods,
        "photos": len(pairs),
        "pair_hash": pair_hash,
        "models": meta_cells,
    }, indent=1, sort_keys=True))
    return 0


def least_relevant(maps):
    """Same map negated: the loop's descending sort on the negated values erases least relevant first."""
    from roadleak.scoring.key import AttributionMaps

    return AttributionMaps(f"{maps.name}_lerf", -maps.maps)


def load_maps(path: Path, run, model_id: str, methods, pair_ids, pair_hash) -> list:
    """Stored Step 5 maps, each verified against the hash committed in this run's `maps/<model>.json`."""
    from roadleak.scoring.key import AttributionMaps

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["inputs"]["photo_ids"] != pair_ids:
            raise SystemExit(f"{model_id}: map photo ids differ from this run's image pairs")
        if metadata["inputs"]["image_pairs_sha256"] != pair_hash:
            raise SystemExit(f"{model_id}: map image-pair hash differs from this run's pairs")
        expected = json.loads(run.read(f"maps/{model_id}.json"))["inputs"]["map_sha256"]
        out = []
        for name in methods:
            values = np.array(archive[name], dtype=np.float64)
            item = AttributionMaps(name, values)
            if item.sha256 != expected[name]:
                raise SystemExit(f"{model_id}/{name}: map hash {item.sha256[:12]} != committed {expected[name][:12]}")
            out.append(item)
    return out


if __name__ == "__main__":
    sys.exit(main())
