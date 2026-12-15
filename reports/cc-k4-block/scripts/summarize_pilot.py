"""Archive a pilot-only summary-range failure from its counterfactual artifacts.

Run from the registration repository: PYTHONPATH=src uv run python
reports/cc-k4-block/scripts/summarize_pilot.py --run cc-k4-block
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from roadleak import paths
from roadleak.provenance.run import Run
from roadleak.steps.step3_pilot import summary_range_ks
from roadleak.steps.step3_run import WINDOW


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    run = Run(args.repo, args.run).preregistered()
    if run.exists(paths.CHECKPOINTS) or run.exists(paths.ACTUAL_MANIFEST):
        raise ValueError("this report is only for a run stopped before main-model training")
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    alpha = json.loads(run.read("pilot/alpha.json"))
    exposure_record = json.loads(run.read("pilot/exposure.json"))
    maps = json.loads(run.read("pilot/maps.json"))
    exposure = {method: {int(k): flag for k, flag in values.items()}
                for method, values in exposure_record["exposure"].items()}
    manifest_bytes = run.read("pilot/scores/manifest.json")
    manifest = json.loads(manifest_bytes)
    frames = []
    for relative, entry in manifest["shards"].items():
        file = run.dir / "pilot/scores" / relative
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"counterfactual shard hash mismatch: {relative}")
        frame = pd.read_parquet(file)
        if len(frame) != entry["rows"] or not frame.imputation.eq("counterfactual").all():
            raise ValueError(f"invalid counterfactual rows: {relative}")
        expected = pd.MultiIndex.from_product([v1["ks"], maps["photo_ids"]], names=["k", "pair_id"])
        observed = pd.MultiIndex.from_frame(frame[["k", "pair_id"]])
        if not observed.is_unique or len(observed) != len(expected) or len(expected.difference(observed)):
            raise ValueError(f"incomplete pilot grid: {relative}")
        frames.append(frame)
    scores = pd.concat(frames, ignore_index=True)
    if set(scores.ranking.unique()) != set(v1["methods"]):
        raise ValueError("pilot methods differ from prereg-v1")
    ks = summary_range_ks(scores, exposure, window=WINDOW, methods=v1["methods"],
                          min_methods=int(v1["min_methods"]))
    minimum = int(v1["summary_min_ks"])
    if list(ks) != exposure_record["summary_range_ks"] or len(ks) >= minimum:
        raise ValueError("stored selection or failure condition does not match recomputation")
    pilot = next(row for row in alpha["rows"] if row["role"] == "pilot")
    result = {"run": run.name, "status": "design_not_met", "stopped_at": "Step 3",
              "reason": "summary_range_shortfall", "alpha": alpha["chosen_alpha"],
              "pilot_gate": pilot["gate"], "pilot_alpha_passes": pilot["passes"],
              "summary_range_ks": list(ks), "summary_k_count": len(ks), "minimum_summary_k_count": minimum,
              "pilot_photos": len(maps["photo_ids"]), "counterfactual_rows": len(scores),
              "planned_main_models": int(v1["n_main_models"]), "main_training_started": False,
              "actual_scores_created": False, "method_effects_evaluable": False,
              "counterfactual_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "policy": "retain this failure; do not lower the minimum or rerun this condition"}
    body = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    relative = "analysis/pilot-failure.json"
    if run.exists(relative):
        if run.read(relative) != body:
            raise ValueError("a different failure record already exists")
    else:
        run.write_once(relative, body)
    report = args.repo / "reports" / run.name
    tables = report / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    curves = scores.groupby(["ranking", "k"], as_index=False).p_correct.mean()
    curves["exposure"] = [exposure[row.ranking][int(row.k)] for row in curves.itertuples()]
    curves["selected_summary_k"] = curves.k.isin(ks)
    curves.to_csv(tables / "pilot-counterfactual.csv", index=False)
    figures = report / "figures"
    figures.mkdir(exist_ok=True)
    registered_ks = sorted(int(k) for k in v1["ks"])
    dense_end = registered_ks[-1]
    for left, right in pairwise(registered_ks):
        if right - left > 1:
            dense_end = left
            break
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, end, title in zip(axes, (registered_ks[-1], dense_end),
                              ("All registered k", "Dense-grid detail"), strict=True):
        ax.axhspan(*WINDOW, color="#777777", alpha=0.08)
        for k in ks:
            ax.axvspan(k - 0.5, k + 0.5, color="#228833", alpha=0.12)
        for method in v1["methods"]:
            curve = curves[curves.ranking.eq(method)]
            ax.plot(curve.k, curve.p_correct, marker="o", markersize=2.5,
                    linestyle="--" if method == "random" else "-", label=method)
        ax.set(xlim=(0, end + 1), ylim=(0, 1.03), xlabel="Erased image pixels (%)", title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Pilot mean counterfactual P(target class)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=3, frameon=False)
    fig.suptitle(f"{run.name}: {len(ks)} selected k < required {minimum}")
    fig.text(0.5, 0.025, f"Validation n={len(maps['photo_ids'])}; alpha={result['alpha']}; "
             "one pilot model; counterfactual only. Green: selected summary k.\n"
             f"Selection: at least {v1['min_methods']} non-random methods exposed and P(target) in {WINDOW}.\n"
             "No main-model or actual-imputation result is shown.", ha="center", fontsize=9)
    fig.subplots_adjust(top=0.70, bottom=0.23, left=0.08, right=0.98, wspace=0.12)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"pilot-counterfactual.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    note = (f"# {run.name}: 파일럿에서 중단\n\n"
            f"**설계 미충족.** α {result['alpha']} 파일럿의 gate는 {result['pilot_gate']:.4f}였지만, "
            f"summary range는 {result['summary_k_count']}개 k로 최소 {minimum}개보다 적었습니다.\n\n"
            f"선택된 k는 {', '.join(map(str, ks))}입니다. 검증 image pair {result['pilot_photos']}장, "
            f"counterfactual {result['counterfactual_rows']}행에서 다시 계산했습니다.\n\n"
            "본 모델 학습과 actual imputation 점수는 시작하지 않았습니다. 이 조건의 method 효과나 "
            "예측 적중 여부는 평가할 수 없습니다. 기준을 낮추거나 같은 조건을 다시 내지 않습니다.\n\n"
            "근거는 `out/" + run.name + "/analysis/pilot-failure.json`, `pilot/alpha.json`, "
            "`pilot/exposure.json`, `pilot/scores/manifest.json`입니다. 표의 확률은 counterfactual 값이며 "
            "actual 결과가 아닙니다.\n")
    (report / "pilot-failure.md").write_text(note, encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
