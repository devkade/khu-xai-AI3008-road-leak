"""Is the watermark diluted among the HIGH-importance ordinary pixels at low alpha? Rank-based, stored maps only.

    PYTHONPATH=<worktree>/src python dilution_auc.py compute <run> <repo> <maps dir> <result .json> [--data-dir DIR] [--n-photos 500]

For each photo, method and model the pixels are ranked by attribution descending with the registered tie-break
(`erased_region`: lexsort on (-attribution, tie), tie = default_rng([tie_seed, pair_id])). W is the watermark (144
pixels) and N the top-`n_top` ordinary pixels (non-watermark) of that ranking.

dilution AUC = mean over w in W, n in N of P(rank(w) better than rank(n)) (ties 0.5; positions are unique, so 0/1).
1 = the watermark sits above every one of the strongest ordinary pixels, 0.5 = on equal footing, < 0.5 = below them.
Because positions are a permutation, AUC = 1 - mean_w #{n : rank(n) <= rank(w)} / n_top, computed with searchsorted.

Also the median rank percentile of the watermark pixels in the full 1024-pixel ranking (0 = top, 1 = bottom) and the
same AUC against the top-288 ordinary pixels.

Writes per-model, per-photo values plus a mean and a 95% crossed-bootstrap interval (models and photos resampled,
the repo convention of roadleak.stats.bootstrap) for the 4 main and the 4 negative-control models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from roadleak import paths, stats
from roadleak.steps import step4_models
from roadleak.steps.step4_models import _load_splits, _shortcut
from roadleak.steps.step5_run import generate_rankings, ig_steps_from_pilot
from roadleak.steps.step6_run import registered_run
from roadleak.training import TrainConfig, _Deterministic, trained_weights
from roadleak.types import ModelRole, load_image_pairs, shortcut_mask

METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
MAIN = [f"main-{i:03d}" for i in range(4)]
CONTROL = [f"negative_control-{i}" for i in range(100, 104)]
N_TOP = (144, 288)
SHORT = {"guided_backprop": "GB", "grad_cam": "GC", "integrated_gradients": "IG", "saliency": "Sal"}


def read_maps(maps_dir: Path, model: str):
    """Stored maps of one model, or None when the archive holds only the control rankings (negative control models)."""
    with np.load(maps_dir / f"{model}.npz", allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        if meta["inputs"]["model_id"] != model:
            raise ValueError(f"{model}: wrong map archive")
        if set(archive.files).issuperset(METHODS):
            return {name: archive[name] for name in METHODS}, meta["inputs"]["photo_ids"]
        return None, meta["inputs"]["photo_ids"]


def ranking_positions(attr: np.ndarray, tie_seed: int, pair_id: int) -> np.ndarray:
    """rank[p] = position of pixel p in the registered ranking (0 = erased first). Same order as erased_region."""
    a = np.asarray(attr, dtype=np.float64).ravel()
    if not np.isfinite(a).all():
        raise ValueError("attribution map contains non-finite values")
    tie = np.random.default_rng([tie_seed, pair_id]).random(a.size)
    order = np.lexsort((tie, -a))
    rank = np.empty(a.size, dtype=np.int64)
    rank[order] = np.arange(a.size)
    return rank


def photo_values(rank: np.ndarray, watermark: np.ndarray) -> dict[str, float]:
    total = rank.size
    w_pos = np.sort(rank[watermark])
    ordinary = np.sort(rank[~watermark])
    out = {"median_pct": float(np.median(w_pos) / (total - 1))}
    for n_top in N_TOP:
        n_pos = ordinary[:n_top]
        above = np.searchsorted(n_pos, w_pos, side="right").sum()  # ordinary pixels ranked at or above each w
        out[f"auc{n_top}"] = float(1.0 - above / (w_pos.size * n_top))
    return out


def summarise(grid: dict[str, dict[str, dict[str, list[float]]]], photo_ids: list[int], n_boot: int, alpha: float) -> dict:
    """mean and crossed-bootstrap 95% interval per method and metric over the (model, photo) grid."""
    out = {}
    for method in METHODS:
        out[method] = {}
        for metric in ("auc144", "auc288", "median_pct"):
            values, clusters, pairs = [], [], []
            for model, rows in grid.items():
                values.extend(rows[method][metric])
                clusters.extend([model] * len(rows[method][metric]))
                pairs.extend(photo_ids)
            draws = stats.bootstrap(np.asarray(values), n_boot=n_boot, seed=0,
                                    clusters=np.asarray(clusters), pair_ids=np.asarray(pairs))
            lo, hi = stats.interval(draws, alpha)
            out[method][metric] = {"mean": float(np.mean(values)), "lo": lo, "hi": hi}
    return out


def role_values(get_maps, models: list[str], ids: list[int], tie_seed: int, watermark: np.ndarray) -> dict:
    grid = {model: {method: {metric: [] for metric in ("auc144", "auc288", "median_pct")} for method in METHODS}
            for model in models}
    for model in models:
        maps, photo_ids = get_maps(model)
        rows = {pid: i for i, pid in enumerate(photo_ids)}
        missing = [pid for pid in ids if pid not in rows]
        if missing:
            raise ValueError(f"{model}: {len(missing)} of the requested photos are not in the map archive")
        for method in METHODS:
            for pid in ids:
                values = photo_values(ranking_positions(maps[method][rows[pid]], tie_seed, pid), watermark)
                for metric, value in values.items():
                    grid[model][method][metric].append(value)
        print(f"  {model} done", flush=True)
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["compute"])
    parser.add_argument("run")
    parser.add_argument("repo")
    parser.add_argument("maps")
    parser.add_argument("out")
    parser.add_argument("--data-dir")
    parser.add_argument("--checkpoints")
    parser.add_argument("--n-photos", type=int, default=500)
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    run = registered_run(repo, args.run)
    v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
    descriptor = _shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    watermark = shortcut_mask(descriptor, 32, 32).ravel()
    if int(watermark.sum()) != 144:
        raise ValueError(f"watermark has {int(watermark.sum())} pixels, not 144")
    tie_seed = int(v1["tie_seed"])
    n_boot = int(v1["bootstrap_draws"])
    interval_alpha = float(v1["interval_alpha_difference"])

    stored_dir = Path(args.maps)
    if not args.data_dir:
        raise ValueError("--data-dir is needed for the watermarked photos the control models are ranked on")
    # the first n test photos in the pair order the maps were made from, read through the run's own pipeline
    pairs = load_image_pairs(
        _load_splits(step4_models.RunArgs(str(repo), args.run, "", args.data_dir, "cpu"), run, v1)["test"].records(),
        run.dataset_manifest(), descriptor)[: args.n_photos]
    ids = [pair.id for pair in pairs]
    stored = read_maps(stored_dir, MAIN[0])[1][: args.n_photos]
    if list(ids) != stored:
        raise ValueError("the map archive's first photos differ from the run's first test photos")

    def stored(model):
        maps, photo_ids = read_maps(stored_dir, model)
        if maps is None:
            raise ValueError(f"{model}: the archive holds no method maps")
        return maps, photo_ids

    # The negative control archives store only the control rankings (ab6e379 found the same): regenerate the four
    # method maps on CPU from the stored checkpoints, on the same watermarked photos, with the Step 5 code.
    cfg, ig_steps = TrainConfig.from_prereg(v1), ig_steps_from_pilot(run, v1)

    def control(model):
        maps, photo_ids = read_maps(stored_dir, model)
        if maps is not None:
            return maps, photo_ids
        job = next(j for j in step4_models.plan(run, ModelRole.NEGATIVE_CONTROL) if j.model_id == model)
        with _Deterministic():
            rankings = generate_rankings(trained_weights(job, cfg, Path(args.checkpoints)), cfg, "cpu",
                                         pairs, list(METHODS), ig_steps, v1)
        print(f"  {model}: regenerated method maps on {len(pairs)} photos", flush=True)
        return {item.name: item.maps for item in rankings}, [pair.id for pair in pairs]

    result: dict = {"run": args.run, "alpha": float(v2["alpha"]), "watermark_pixels": int(watermark.sum()),
                    "n_photos": len(ids), "n_boot": n_boot, "interval_alpha": interval_alpha, "tie_seed": tie_seed,
                    "metrics": [f"auc{n}" for n in N_TOP] + ["median_pct"], "roles": {}}
    for role, models in (("main", MAIN), ("negative_control", CONTROL)):
        grid = role_values(stored if role == "main" else control, models, ids, tie_seed, watermark)
        result["roles"][role] = {"models": models, "summary": summarise(grid, ids, n_boot, interval_alpha),
                                 "values": grid}
        summary = result["roles"][role]["summary"]
        print(f"{args.run}: {role} " + " ".join(f"{SHORT[m]}={summary[m]['auc144']['mean']:.3f}" for m in METHODS),
              flush=True)
    for role in result["roles"].values():  # 6 decimals: the committed per-photo table stays small, the means do not move
        for model in role["values"].values():
            for method in model.values():
                for metric, values in method.items():
                    method[metric] = [round(value, 6) for value in values]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
