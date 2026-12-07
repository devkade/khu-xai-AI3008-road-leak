"""Exploratory LeRF and combined-ROAD analysis over scripts/lerf_combined.py output (not a preregistered verdict).

Reads the raw parquet (one row per model, photo, k, method, seed, direction, fill), computes per-method scores on the
paper grid and on each run's summary range, the method order per fill, the order reversals between the counterfactual
and watermark fills, and the combined score. Writes result.json and two figures.

    python scripts/lerf_combined_analysis.py --raw <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from lerf_common import COLORS, FILLS, METHODS, METRICS, SHORT
from lerf_readme import render_readme


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--runs", default="ext-alpha03,ext-checker2")
    p.add_argument("--readme", default="")
    return p.parse_args()


def load_run(raw: Path, run: str) -> tuple[pd.DataFrame, dict]:
    meta = json.loads((raw / f"{run}.meta.json").read_text())
    frames = [pd.read_parquet(path) for path in sorted(raw.glob(f"{run}__main-*.parquet"))]
    if not frames:
        raise SystemExit(f"{run}: no parquet under {raw}")
    data = pd.concat(frames, ignore_index=True)
    data["method"] = data["ranking"].str.removesuffix("_lerf")
    return data, meta


def per_photo(data: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    """Mean over seeds and k, per (direction, imputation, method, model, photo)."""
    rows = data[data["k"].isin(ks)]
    return (rows.groupby(["direction", "imputation", "method", "model_id", "pair_id"], observed=True)["correct"]
            .mean().rename("score").reset_index())


def two_way_draws(values: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> np.ndarray:
    """Bootstrap means, resampling models and photos independently (the repo's cluster unit, docs/experiment.md 4)."""
    models, photos = values.shape
    means = []
    for start in range(0, draws, 100):
        size = min(100, draws - start)
        mi = rng.integers(0, models, size=(size, models))
        pi = rng.integers(0, photos, size=(size, photos))
        block = values[mi[:, :, None], pi[:, None, :]]
        means.append(block.mean(axis=(1, 2)))
    return np.concatenate(means)


def _interval(draws: np.ndarray) -> list[float]:
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def bootstrap(per: pd.DataFrame, rng: np.random.Generator) -> list[float]:
    wide = per.pivot_table(index="pair_id", columns="model_id", values="score")
    return _interval(two_way_draws(wide.to_numpy().T, rng))


def metric_frame(per: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One score per (fill, method, model, photo) for MoRF, LeRF or the combined score (LeRF - MoRF)/2.

    MoRF is lower-is-better (erasing important pixels must hurt); LeRF is higher-is-better (erasing unimportant
    pixels must not hurt); combined is higher-is-better (pytorch-grad-cam ROADCombined, Rong et al. Fig. 8).
    """
    morf = per[per["direction"] == "morf"].set_index(["imputation", "method", "model_id", "pair_id"])["score"]
    lerf = per[per["direction"] == "lerf"].set_index(["imputation", "method", "model_id", "pair_id"])["score"]
    if metric == "morf":
        return morf.rename("score").reset_index()
    if metric == "lerf":
        return lerf.rename("score").reset_index()
    combined = ((lerf - morf) / 2).rename("score").reset_index()
    return combined


def order_of(frame: pd.DataFrame, metric: str) -> list[str]:
    means = frame.groupby("method", observed=True)["score"].mean()
    ascending = METRICS[metric] == "lower"
    return list(means.sort_values(ascending=ascending).index)


def analyse_run(data: pd.DataFrame, meta: dict, ksets: dict[str, list[int]], rng: np.random.Generator) -> dict:
    result: dict = {"prereg": meta["prereg"], "photos": meta["photos"], "models": sorted(meta["models"]),
                    "seeds": meta["seeds"], "ks": meta["ks"], "k_sets": ksets}
    result["k_sets"] = ksets
    scores: dict = {}
    for set_name, ks in ksets.items():
        per = per_photo(data, ks)
        block: dict = {}
        for metric in ("morf", "lerf", "combined"):
            frames = metric_frame(per, metric)
            block[metric] = {}
            for label in FILLS:
                frame = frames[frames["imputation"] == label]
                if frame.empty:
                    continue
                block[metric][label] = {}
                for method in METHODS:
                    sub = frame[frame["method"] == method]
                    block[metric][label][method] = {
                        "mean": float(sub["score"].mean()),
                        "ci95": bootstrap(sub.drop(columns="method"), rng),
                    }
                block[metric][label]["order"] = order_of(frame, metric)
        scores[set_name] = block
    result["scores"] = scores

    reversals: dict = {}
    for set_name, ks in ksets.items():
        per = per_photo(data, ks)
        reversals[set_name] = {}
        for metric in ("morf", "lerf", "combined"):
            frame = metric_frame(per, metric)
            cf = frame[frame["imputation"] == "counterfactual"].drop(columns="imputation")
            act = frame[frame["imputation"] == "actual-s1"].drop(columns="imputation")
            cf_order = order_of(cf, metric)
            rank = {method: i for i, method in enumerate(cf_order)}
            pairs: dict = {}
            for a, b in permutations(METHODS, 2):
                if rank[a] > rank[b]:
                    continue  # a is the counterfactual-better method of the pair
                right = act[act["method"].isin([a, b])].pivot_table(
                    index=["model_id", "pair_id"], columns="method", values="score")
                # The repo's order margin (stats.order_margin_by_pair): sign of the counterfactual pair difference,
                # times the actual difference. Positive keeps the counterfactual order whatever the metric direction.
                cf_means = cf.groupby("method", observed=True)["score"].mean()
                difference = float(cf_means[a] - cf_means[b])
                if difference == 0:
                    pairs[f"{a}|{b}"] = {"margin_actual": 0.0, "ci95": [0.0, 0.0], "reversed": False,
                                         "tie": True}
                    continue
                sign = 1.0 if difference > 0 else -1.0
                margin = (sign * (right[a] - right[b])).to_numpy().reshape(len(meta["models"]), -1)
                draws = two_way_draws(margin, rng)
                pairs[f"{a}|{b}"] = {
                    "margin_actual": float(margin.mean()),
                    "ci95": _interval(draws),
                    "reversed": bool(np.quantile(draws, 0.975) < 0),
                    "flip": bool(margin.mean() < 0 and np.quantile(draws, 0.975) < 0),
                }
            pairs["_order_counterfactual"] = cf_order
            pairs["_order_actual"] = order_of(act, metric)
            pairs["_reversed_pairs"] = sorted(k for k, v in pairs.items()
                                              if isinstance(v, dict) and v["reversed"])
            reversals[set_name][metric] = pairs
    result["reversals"] = reversals
    curves: dict = {}
    for direction in ("morf", "lerf"):
        for label in FILLS:
            rows = data[(data["direction"] == direction) & (data["imputation"] == label)]
            if rows.empty:
                continue
            curves.setdefault(direction, {})[label] = {
                str(int(k)): float(v) for k, v in
                rows.groupby(["k", "method"], observed=True)["correct"].mean().groupby(level=0).mean().items()
            }
    result["curves_all_k"] = curves
    return result


def reproduction_check(data: pd.DataFrame, meta: dict, committed: dict | None,
                       reversals: dict | None = None) -> dict:
    """MoRF counterfactual/actual means on the summary range against the run's committed analysis/summary.json."""
    if not committed:
        return {"available": False}
    per = per_photo(data, meta["summary"])
    out = {"available": True, "comparison": {}}
    for metric, label, key in (("morf", "counterfactual", "counterfactual"), ("morf", "actual-s1", "actual-s1")):
        frame = metric_frame(per, metric)
        frame = frame[frame["imputation"] == label]
        ours = frame.groupby("method", observed=True)["score"].mean().to_dict()
        theirs = {m: v["estimate"] for m, v in committed["by_role"]["main"][key]["road_accuracy"].items()}
        out["comparison"][label] = {m: {"ours": float(ours[m]), "committed": float(theirs[m]),
                                        "abs_delta": float(abs(ours[m] - theirs[m]))} for m in METHODS}
        out["max_abs_delta"] = max(v["abs_delta"] for v in out["comparison"][label].values())
    if reversals and "order_margins" in committed:
        ours = reversals["summary"]["morf"]
        theirs = committed["order_margins"]["actual-s1"]
        deltas = {key: abs(ours[key]["margin_actual"] - value["estimate"])
                  for key, value in theirs.items() if key in ours and isinstance(ours[key], dict)}
        out["order_margins"] = {"actual-s1": {"max_abs_delta": max(deltas.values()) if deltas else None,
                                              "pairs": deltas}}
    return out


def figure(raw_dir: Path, out_dir: Path, results: dict) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    runs = list(results["runs"])
    # Figure 1: method rank under MoRF, LeRF and the combined score, per (run, k set, fill).
    panels = [(run, kset, label) for run in runs for kset in ("paper", "summary") for label in FILLS]
    fig, axes = plt.subplots(len(runs) * 2, 2, figsize=(8.6, 2.9 * 2 * len(runs)), squeeze=False)
    columns = (("morf", "MoRF rank"), ("lerf", "LeRF rank"), ("combined", "combined rank"))
    for index, (run, kset, label) in enumerate(panels):
        ax = axes[index // 2][index % 2]
        ranks = {metric: results["runs"][run]["scores"][kset][metric][label]["order"]
                 for metric, _ in columns}
        for method in METHODS:
            ys = [ranks[metric].index(method) + 1 for metric, _ in columns]
            ax.plot(range(len(columns)), ys, "-o", color=COLORS[method], lw=2.2, ms=7)
            ax.annotate(SHORT[method], xy=(-0.08, ys[0]), ha="right", va="center", color=COLORS[method],
                        fontsize=9, fontweight="bold")
            ax.annotate(SHORT[method], xy=(len(columns) - 1 + 0.08, ys[-1]), ha="left", va="center",
                        color=COLORS[method], fontsize=9, fontweight="bold")
            if method == "integrated_gradients":
                gc = [ranks[metric].index("grad_cam") + 1 for metric, _ in columns]
                for i in range(1, len(ys)):
                    if (gc[i] - ys[i]) * (gc[i - 1] - ys[i - 1]) < 0:
                        ax.annotate("GC↔IG", xy=(i - 0.5, (ys[i] + ys[i - 1] + gc[i] + gc[i - 1]) / 4),
                                    ha="center", va="center", fontsize=8, color="black",
                                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "0.5"})
        ax.set_xlim(-0.45, len(columns) - 0.55)
        ax.set_ylim(4.5, 0.5)
        ax.set_xticks(range(len(columns)), [name for _, name in columns])
        ax.set_yticks([1, 2, 3, 4])
        ax.set_title(f"{run} — {kset} — {FILLS[label]}", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        if index % 2 == 0:
            ax.set_ylabel("rank (1 = most faithful)")
    fig.suptitle("Method rank under MoRF, LeRF and combined (LeRF-MoRF)/2")
    fig.tight_layout()
    p = out_dir / "1-order-morf-vs-combined.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    # Figure 2: per-k curves for GC and IG, MoRF solid, LeRF dashed, one panel per run and fill.
    fig, axes = plt.subplots(len(runs), 2, figsize=(9, 3.6 * len(runs)), squeeze=False)
    for row, run in enumerate(runs):
        data, _ = load_run(raw_dir, run)
        for col, label in enumerate(FILLS):
            ax = axes[row][col]
            for method in ("grad_cam", "integrated_gradients"):
                frame = data[(data["imputation"] == label) & (data["method"] == method)]
                for direction, style in (("morf", "-"), ("lerf", "--")):
                    curve = frame[frame["direction"] == direction].groupby("k")["correct"].mean()
                    ax.plot(curve.index, curve.values, style, color=COLORS[method], lw=1.8,
                            label=f"{SHORT[method]} {direction.upper()}")
            ax.set_title(f"{run} — {FILLS[label]}")
            ax.set_xlabel("k (% pixels erased)")
            ax.set_ylabel("accuracy")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    p = out_dir / "2-morf-lerf-curves.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))
    return paths


def main() -> int:
    args = parse_args()
    raw = Path(args.raw).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261207)
    runs = [name for name in args.runs.split(",") if name]
    paper7 = [10, 20, 30, 40, 50, 70, 90]  # #86 §3 / the brief's ROAD grid
    results: dict = {
        "generated": datetime.now(UTC).isoformat(),
        "kind": "exploratory (탐색) — no preregistered verdict is changed",
        "definition": {
            "combined": "(LeRF - MoRF) / 2",
            "source": {
                "gradcam": {
                    "repo": "jacobgil/pytorch-grad-cam",
                    "file": "pytorch_grad_cam/metrics/road.py",
                    "symbol": "ROADCombined.__call__",
                    "line": 181,
                    "url": "https://github.com/jacobgil/pytorch-grad-cam/blob/master/"
                           "pytorch_grad_cam/metrics/road.py#L181",
                    "expr": "return (scores_lerf - scores_morf) / 2",
                    "percentiles": [10, 20, 30, 40, 50, 60, 70, 80, 90],
                    "percentile_rule": "percentile p removes ~p% of the pixels; both averages span 10-90",
                },
                "team_issue_86": {
                    "report": "reports/natural-image-nli-combined/README.md on origin/exp/natural-image-nli",
                    "script": "scripts/natural_image_nli_combined.py:289-296 (LeRF: erased_region(-attr, ...)), "
                              "577-582 (combined: 0.5 * (LeRF - MoRF))",
                    "formula": "Combined = (LeRF - MoRF) / 2, higher is better",
                    "result": "Combined partly cancels the GC-IG bias but not fully: Grad-CAM L4 - IG moves "
                              "from +0.0449 [+0.036, +0.054] at sigma 0.01 to +0.0437 [+0.036, +0.051] at 0.10, "
                              "while L2 - IG and L4 - L3 still reverse with 95% CI inside that sweep",
                },
                "road_paper": {
                    "paper": "Rong et al., A Consistent and Efficient Evaluation Strategy for Attribution "
                             "Methods, ICML 2022 (arXiv:2202.00449)",
                    "location": "Section 6.1 and Fig. 8 (MoRF and LeRF reported separately), Table 2",
                    "note": "Reports MoRF and LeRF separately (Fig. 8) and measures consistency by Spearman rank "
                            "correlation (Table 2: 0.61 lin retrain, 0.58 lin no-retrain, 0.01 fixed); it defines "
                            "no combined score and states that some inconsistencies remain (Fig. 8 discussion).",
                },
            },
            "our_scale": "accuracy of the true class on the target-class photos; MoRF/LeRF lower is better, "
                         "combined higher is better (the paper's imputed confidence has the opposite sign)",
        },
        "method_short": SHORT,
        "runs": {},
    }
    for run in runs:
        data, meta = load_run(raw, run)
        ksets = {"paper": paper7, "paper9": [k for k in meta["paper_grid"]], "summary": meta["summary"]}
        results["runs"][run] = analyse_run(data, meta, ksets, rng)
        committed_path = raw / f"{run}.committed-summary.json"
        committed = json.loads(committed_path.read_text()) if committed_path.exists() else None
        results["runs"][run]["reproduction_check"] = reproduction_check(
            data, meta, committed, results["runs"][run]["reversals"])
    results["figures"] = figure(raw, out, results)
    (out / "result.json").write_text(json.dumps(results, indent=1, sort_keys=True))
    if args.readme:
        Path(args.readme).parent.mkdir(parents=True, exist_ok=True)
        Path(args.readme).write_text(render_readme(results))
    print(f"wrote {out / 'result.json'}")

    for run, res in results["runs"].items():
        print(f"== {run}")
        for set_name, block in res["scores"].items():
            print(f"  [{set_name}]")
            for metric in ("morf", "lerf", "combined"):
                cf = block[metric]["counterfactual"]["order"]
                act = block[metric]["actual-s1"]["order"]
                print(f"    {metric:8s} cf={cf} actual={act}")
        for set_name in res["reversals"]:
            rev = res["reversals"][set_name]
            for metric in ("morf", "lerf", "combined"):
                print(f"    reversed({set_name},{metric}) = {rev[metric]['_reversed_pairs']}")
        for set_name in ("paper", "summary"):
            rev = res["reversals"][set_name]["combined"]
            gc_ig = {k: v for k, v in rev.items()
                     if isinstance(v, dict) and "grad_cam" in k and "integrated_gradients" in k}
            print(f"    GC-IG combined ({set_name}):", json.dumps(gc_ig))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
