"""Build the Korean A1 comparison from explicit, completed report artifacts.

This renderer copies registered estimates and intervals; it does not rescore
experiments, pool conditions, refit coefficients, or run training/imputation.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

matplotlib.use("Agg")


METHODS = ("integrated_gradients", "guided_backprop", "saliency", "grad_cam", "random")
LABELS = {
    "integrated_gradients": "IG",
    "guided_backprop": "GB",
    "saliency": "Sal",
    "grad_cam": "GC",
    "random": "Random",
}
FULL_NAMES = {
    "integrated_gradients": "Integrated Gradients",
    "guided_backprop": "Guided Backprop",
    "saliency": "Saliency",
    "grad_cam": "Grad-CAM",
    "random": "random ranking (대조군)",
}
COMMITS = {
    "cc-k2-block": {
        "experiment_final": "8262e00bebd02b117c40243d44840439f9f913b0",
        "step7_snapshot": "b968ee3fa7bd3527b41b61bae1202a63b66ce036",
        "lock": "9247c5b284630b1efd65dbaf2169f21a5d1ae179",
    },
    "cc-k4-block": {"archive": "fa035ca2602c0612381b6ed44ab9413bbdda8c87"},
    "cc-k9-block": {
        "experiment_final": "869e8448ed32ebebe6990554edf5869b9b1fa822",
        "lock": "c0fdc5dccbfb5cbd9f0fa4d48f1ea2417cd39edb",
    },
}
MEASURED = "#185c83"
FROZEN = "#ae551b"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_source(path: Path, key: str, sources: dict[str, Any]) -> dict[str, Any]:
    payload = path.read_bytes()
    value = json.loads(payload)
    sources[key] = {
        "path": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    return value


def close(a: float, b: float, label: str) -> None:
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Input artifacts disagree: {label}: {a} versus {b}")


def load_completed(colors: int, directory: Path, prediction_path: Path,
                   sources: dict[str, Any]) -> dict[str, Any]:
    prefix = f"k{colors}"
    report = read_source(directory / "report.json", f"{prefix}_report", sources)
    official = read_source(directory / "official-summary.json", f"{prefix}_official_summary", sources)
    verdict = read_source(directory / "official-verdict.json", f"{prefix}_official_verdict", sources)
    prediction = read_source(prediction_path, f"{prefix}_frozen_prediction", sources)
    if len(report["runs"]) != 1:
        raise ValueError("Each report input must contain exactly one completed run")
    run = report["runs"][0]
    name = f"cc-k{colors}-block"
    if any(record["run"] != name for record in (run, official, verdict, prediction)):
        raise ValueError(f"Expected {name} in every {prefix} input")
    if any(record["lock_commit"] != COMMITS[name]["lock"] for record in (run, official, verdict)):
        raise ValueError(f"Unexpected lock commit for {name}")
    if run["summary_range_ks"] != prediction["summary_range_ks"]:
        raise ValueError(f"Common summary range differs from frozen prediction for {name}")
    if run["models"] != prediction["models"] or run["models"] != official["models"]["main"]:
        raise ValueError(f"Main models differ among inputs for {name}")
    if run["n_image_pairs"] != prediction["photos"]:
        raise ValueError(f"Image-pair counts differ for {name}")
    comparison = run["prediction_comparison"]
    if comparison["thresholds"] != prediction["relation"]:
        raise ValueError(f"Frozen coefficients/thresholds differ for {name}")
    if comparison["predicted_reversed_pairs"] != prediction["predicted_reversed_pairs"]:
        raise ValueError(f"Frozen probability flips differ for {name}")
    metrics = {row["ranking"]: row for row in run["metrics"]}
    forecast_checks = {row["ranking"]: row for row in comparison["methods"]}
    if set(metrics) != set(METHODS) or set(forecast_checks) != set(METHODS[:-1]):
        raise ValueError(f"Expected all four attribution methods and random reference for {name}")
    rows = []
    for method in METHODS:
        metric = metrics[method]
        response = metric["common_window_response"]
        row = {
            "run": name,
            "colors": colors,
            "ranking": method,
            "label": LABELS[method],
            "summary_range_ks": run["summary_range_ks"],
            "cf_probability": metric["CF_prob"],
            "actual_probability": metric["actual_prob"],
            "common_response_probability": response,
            "common_response_pp": {key: 100 * value for key, value in response.items()},
            "restored_share": metric["R"],
            "restored_share_status": metric["R_status"],
            "frozen_probability": None,
            "frozen_response_probability": None,
            "frozen_response_pp": None,
            "frozen_response_over_room": None,
            "observed_response_over_room": None,
            "absolute_ratio_error": None,
            "official_exposure_ks": official["exposure_ks"][method],
            "official_response_probability": None,
        }
        if method != "random":
            frozen = prediction["methods"][method]
            checked = forecast_checks[method]
            close(frozen["p_counterfactual"], metric["CF_prob"]["estimate"], f"{name}/{method}/CF")
            close(frozen["p_actual"], checked["predicted_p_actual"], f"{name}/{method}/prediction")
            close(metric["actual_prob"]["estimate"], checked["observed_p_actual"], f"{name}/{method}/actual")
            close(frozen["response_over_room"], checked["predicted_response_over_room"], f"{name}/{method}/ratio")
            close(frozen["restored_share"], metric["R"], f"{name}/{method}/R")
            row.update({
                "frozen_probability": frozen["p_actual"],
                "frozen_response_probability": frozen["response"],
                "frozen_response_pp": 100 * frozen["response"],
                "frozen_response_over_room": checked["predicted_response_over_room"],
                "observed_response_over_room": checked["observed_response_over_room"],
                "absolute_ratio_error": checked["absolute_ratio_error"],
                "official_response_probability": official["verdict_input"]["responses"][method],
            })
        rows.append(row)
    return {
        "run": name, "colors": colors, "status": "completed",
        "models": run["models"], "negative_control_models": official["models"]["negative_control"],
        "n_image_pairs": run["n_image_pairs"], "noise_seeds": run["noise_seeds"],
        "summary_range_ks": run["summary_range_ks"], "bootstrap": run["bootstrap"],
        "prediction_comparison": comparison,
        "counterfactual_probability_order": prediction["counterfactual_order"],
        "frozen_probability_order": prediction["predicted_order"],
        "observed_probability_order": sorted(METHODS[:-1], key=lambda m: metrics[m]["actual_prob"]["estimate"]),
        "official_verdict": verdict,
        "official_condition_intervals": official["condition_intervals"],
        "official_reversal_counts": official["observed_reversal_counts"],
        "methods": rows,
    }


def load_failure(path: Path, sources: dict[str, Any]) -> dict[str, Any]:
    failure = read_source(path, "k4_pilot_failure", sources)
    if (failure["run"] != "cc-k4-block" or failure["status"] != "design_not_met"
            or failure["main_training_started"] or failure["actual_scores_created"]
            or failure["method_effects_evaluable"]):
        raise ValueError("The four-color input must be the archived pilot design stop")
    if len(failure["summary_range_ks"]) != failure["summary_k_count"]:
        raise ValueError("Four-color selected k count differs from its recorded range")
    if failure["summary_k_count"] >= failure["minimum_summary_k_count"]:
        raise ValueError("Four-color failure input does not describe a summary-range shortfall")
    return failure


def plot_comparison(completed: list[dict[str, Any]], failure: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.7), gridspec_kw={"width_ratios": [1, .75, 1]})
    limits = [0.0]
    for run in completed:
        for row in run["methods"]:
            limits.extend(row["common_response_pp"].values())
            if row["frozen_response_pp"] is not None:
                limits.append(row["frozen_response_pp"])
    span = max(limits) - min(limits)
    for ax, run in zip((axes[0], axes[2]), completed, strict=True):
        for y, row in enumerate(run["methods"]):
            interval = row["common_response_pp"]
            point = interval["estimate"]
            ax.errorbar(point, y + .10, xerr=[[point - interval["ci95_low"]],
                        [interval["ci95_high"] - point]], fmt="o", color=MEASURED,
                        capsize=3, markersize=6, linewidth=1.7, zorder=3)
            if row["frozen_response_pp"] is not None:
                ax.scatter(row["frozen_response_pp"], y - .13, marker="D", s=40,
                           facecolors="none", edgecolors=FROZEN, linewidths=1.7, zorder=4)
        ks = run["summary_range_ks"]
        ax.set_title(f"{run['colors']}-color | k {ks[0]}–{ks[-1]} ({len(ks)} values)", fontsize=12, pad=15)
        ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.set_ylim(4.6, -.6)
        ax.set_xlim(min(limits) - span * .08, max(limits) + span * .08)
        ax.axvline(0, color="#687787", linewidth=1)
        ax.grid(axis="x", color="#dfe5eb", linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Common-window response (percentage points)", fontsize=9)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
    axes[1].axis("off")
    axes[1].text(.5, .91, "4-color | design_not_met", ha="center", fontsize=12, weight="bold", transform=axes[1].transAxes)
    axes[1].text(.5, .57, f"Pilot gate: {failure['pilot_gate']:.1f}\n\n"
                 f"Selected k: {failure['summary_k_count']} < {failure['minimum_summary_k_count']} required\n"
                 f"k {failure['summary_range_ks'][0]}–{failure['summary_range_ks'][-1]}\n\n"
                 "Stopped at Step 3\nNo main training / actual scores\nNo response point or CI",
                 ha="center", va="center", linespacing=1.7, fontsize=10, transform=axes[1].transAxes,
                 bbox={"boxstyle": "round,pad=1", "facecolor": "#f5f1e8", "edgecolor": "#d6c59b"})
    fig.suptitle("A1 checkerboard: frozen-positive forecasts and measured method responses", fontsize=14, y=.98)
    legend = [Line2D([], [], color=MEASURED, marker="o", label="Measured response + individual 95% CI"),
              Line2D([], [], color=FROZEN, marker="D", markerfacecolor="none", linestyle="none", label="Frozen prediction (point; no CI)")]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .04), fontsize=9)
    fig.text(.5, .015, "Random is a reference: no registered forecast. Conditions have different palettes, spatial periods and summary windows.",
             ha="center", fontsize=8, color="#465364")
    fig.subplots_adjust(left=.06, right=.98, top=.84, bottom=.22, wspace=.32)
    save_figure(fig, output, "comparison")


def save_figure(fig: Any, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=200, metadata={"Software": "A1 summary renderer"})
    fig.savefig(output / f"{stem}.pdf", metadata={"Title": f"A1 {stem}", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_probabilities(completed: list[dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.3), sharex=True, sharey=True)
    for ax, run in zip(axes, completed, strict=True):
        for y, row in enumerate(run["methods"]):
            for field, offset, color, marker in (("cf_probability", -.19, "#667585", "s"),
                                                   ("actual_probability", .17, MEASURED, "o")):
                interval = row[field]
                point = interval["estimate"]
                ax.errorbar(point, y + offset, xerr=[[point - interval["ci95_low"]],
                            [interval["ci95_high"] - point]], fmt=marker, color=color, capsize=2, markersize=5)
            if row["frozen_probability"] is not None:
                ax.scatter(row["frozen_probability"], y, marker="D", facecolors="none", edgecolors=FROZEN, s=36)
        ax.set_title(f"{run['colors']}-color | common summary window")
        ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.set_ylim(4.6, -.6)
        ax.set_xlim(0, 1.025)
        ax.set_xlabel("Target-class probability (0–1)")
        ax.grid(axis="x", color="#dfe5eb", linewidth=.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles = [Line2D([], [], color="#667585", marker="s", label="Counterfactual + 95% CI"),
               Line2D([], [], color=MEASURED, marker="o", label="Actual + 95% CI"),
               Line2D([], [], color=FROZEN, marker="D", markerfacecolor="none", linestyle="none", label="Frozen actual prediction (no CI)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("A1 probabilities: forecast order and response direction are different checks", fontsize=13)
    fig.tight_layout(rect=(0, .09, 1, .93))
    save_figure(fig, output, "probabilities")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(stream.getvalue(), encoding="utf-8")


def method_csv_rows(completed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in completed:
        for row in run["methods"]:
            flat = {"run": run["run"], "colors": run["colors"], "ranking": row["ranking"],
                    "common_k_start": run["summary_range_ks"][0], "common_k_end": run["summary_range_ks"][-1],
                    "common_k_count": len(run["summary_range_ks"])}
            for key in ("cf_probability", "actual_probability", "common_response_probability", "common_response_pp"):
                flat.update({f"{key}_{part}": value for part, value in row[key].items()})
            for key in ("frozen_probability", "frozen_response_probability", "frozen_response_pp",
                        "frozen_response_over_room", "observed_response_over_room", "absolute_ratio_error", "restored_share"):
                flat[key] = row[key]
            official = row["official_response_probability"]
            flat.update({"official_exposure_k_count": len(row["official_exposure_ks"]),
                         "official_response_probability": official["estimate"] if official else None,
                         "official_response_ci95_low": official["ci95"][0] if official else None,
                         "official_response_ci95_high": official["ci95"][1] if official else None})
            rows.append(flat)
    return rows


def check_csv_rows(completed: list[dict[str, Any]], failure: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for run in completed:
        comparison = run["prediction_comparison"]
        rows.append({"run": run["run"], "status": "completed", "normalized_response_mae": comparison["mean_absolute_ratio_error"],
                     "max_mean_error": comparison["thresholds"]["max_mean_error"], "magnitude_pass": comparison["checks"]["magnitude"],
                     "probability_spearman": comparison["spearman"], "min_spearman": comparison["thresholds"]["min_spearman"],
                     "probability_order_pass": comparison["checks"]["order"],
                     "predicted_probability_flips": " ; ".join(comparison["predicted_reversed_pairs"]),
                     "observed_probability_flips": " ; ".join(comparison["actual_reversed_pairs"]),
                     "probability_flips_pass": comparison["checks"]["reversals"],
                     "all_thresholds_met": comparison["all_thresholds_met"], "official_verdict_row": run["official_verdict"]["row"],
                     "summary_k_count": len(run["summary_range_ks"]), "stop_reason": None})
    rows.insert(1, {key: None for key in rows[0]})
    rows[1].update({"run": failure["run"], "status": failure["status"], "summary_k_count": failure["summary_k_count"],
                    "stop_reason": failure["reason"]})
    return rows


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def number(value: float | None, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "—"
    return format(value, f"{'+' if signed else ''}.{digits}f")


def interval_text(value: dict[str, float], scale: float = 1, digits: int = 4) -> str:
    return (f"{number(value['estimate'] * scale, digits, True)} "
            f"[{number(value['ci95_low'] * scale, digits, True)}, {number(value['ci95_high'] * scale, digits, True)}]")


def official_interval(value: dict[str, Any], ci: str = "ci95") -> str:
    return (f"{number(100 * value['estimate'], 4, True)} "
            f"[{number(100 * value[ci][0], 4, True)}, {number(100 * value[ci][1], 4, True)}]")


def table(headers: list[str], rows: list[list[str]], caption: str) -> str:
    return (f'<div class="table-wrap" role="region" aria-label="{esc(caption)}" tabindex="0"><table>'
            f'<caption>{esc(caption)}</caption><thead><tr>'
            + "".join(f"<th scope=\"col\">{esc(cell)}</th>" for cell in headers)
            + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def status(value: bool) -> str:
    return '<span class="pass">통과</span>' if value else '<span class="fail">실패</span>'


def order_text(methods: list[str]) -> str:
    return " &lt; ".join(LABELS[m] for m in methods)


def pair_text(pairs: list[str]) -> str:
    return ", ".join("–".join(LABELS[m] for m in pair.split("|")) for pair in pairs) or "없음 (0쌍)"


def data_uri(payload: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def download(output: Path, filename: str, label: str, mime: str) -> str:
    return f'<a class="download" download="{esc(filename)}" href="{data_uri((output / filename).read_bytes(), mime)}">{esc(label)}</a>'


def render_run(run: dict[str, Any]) -> str:
    colors = run["colors"]
    c = run["prediction_comparison"]
    ks = run["summary_range_ks"]
    method_rows = []
    probability_rows = []
    ratio_rows = []
    exposure_rows = []
    for row in run["methods"]:
        label = f"<strong>{esc(row['label'])}</strong>"
        method_rows.append([label, number(row["frozen_response_pp"], signed=True), interval_text(row["common_response_pp"]),
                            f"{ks[0]}–{ks[-1]} ({len(ks)}개)"])
        probability_rows.append([label, interval_text(row["cf_probability"]), number(row["frozen_probability"]),
                                 interval_text(row["actual_probability"])])
        ratio_rows.append([label, number(row["restored_share"], 6), number(row["frozen_response_over_room"], 6, True),
                           number(row["observed_response_over_room"], 6, True), number(row["absolute_ratio_error"], 6)])
        if row["official_response_probability"]:
            exposure = row["official_exposure_ks"]
            exposure_rows.append([label, f"{exposure[0]}–{exposure[-1]} ({len(exposure)}개)",
                                  official_interval(row["official_response_probability"])])
    flags = run["official_verdict"]["verdict_inputs"]
    flag_rows = [["scale 증가 방향 조건 (monotone)", esc(str(flags["monotone"]).lower())],
                 ["placebo 동등성 조건 (placebo_flat)", esc(str(flags["placebo_flat"]).lower())],
                 ["negative control model 동등성 조건 (negative_control_flat)", esc(str(flags["negative_control_flat"]).lower())]]
    condition_rows = []
    contrast_labels = {"scale_one_minus_half": "scale 1 − 0.5", "scale_one_minus_placebo": "scale 1 − placebo"}
    for contrast, records in run["official_condition_intervals"].items():
        for method in METHODS[:-1]:
            condition_rows.append([esc(contrast_labels[contrast]), LABELS[method], official_interval(records[method])])
    margins = flags["order_margins"]
    margin_rows = [[pair_text([pair]), official_interval(value)] for pair, value in margins.items()]
    counts = run["official_reversal_counts"]
    frozen = (f"{c['thresholds']['slope']:.3f}", f"{c['thresholds']['intercept']:.3f}")
    gc_note = ""
    if colors == 2:
        gc_note = '<p class="notice"><strong>GC 집계 범위를 구분합니다.</strong> 위 예측 비교와 주 그림은 모든 method에 같은 k 5–29, 25개를 씁니다. 아래 공식 response는 GC에 한해 exposure인 k 5–24, 20개만 씁니다. 따라서 두 GC 수치는 서로 다른 유효한 집계이며, 공식 GC 값을 예측 비교에 대입하지 않았습니다. 다른 세 method는 두 범위의 response와 구간이 같습니다.</p>'
    uncertainty = ""
    if colors == 2:
        uncertainty = '<p>IG–Sal의 counterfactual ROAD 점수 차이 95% 구간은 0을 포함하므로 공식 order-certain pair에서 제외됩니다. 위 확률 기준 IG–Sal 반전 예측과 구분합니다.</p>'
    return f'''<section id="k{colors}"><h2>{colors}색: 완료된 측정과 고정 예측</h2>
<p><span class="badge">확인됨</span> main 모델 {len(run['models'])}개, 공통 image pair {run['n_image_pairs']:,}장, noise seed {esc(', '.join(map(str, run['noise_seeds'])))}. summary range는 k {ks[0]}–{ks[-1]}, {len(ks)}개입니다. 조건별 bootstrap {run['bootstrap']['draws']:,}회, seed {run['bootstrap']['seed']}의 원본 구간을 그대로 표시했습니다.</p>
{table(['방법', '고정 예측 response (%p)', '측정 response [개별 95% CI] (%p)', '공통 summary k'], method_rows, f'{colors}색 공통 구간 response — Random에는 고정 예측 없음')}
<p>양수인 고정 예측과 달리 네 attribution method의 측정 response 및 각 95% 신뢰구간(confidence interval, CI)은 모두 음수입니다. 이 문장은 네 method에 대한 기술이며 Random의 부호까지 묶지 않습니다.</p>
{table(['방법', 'Counterfactual P [95% CI]', '고정 예측 actual P', '측정 actual P [95% CI]'], probability_rows, f'{colors}색 절대 확률 — 모두 0–1 단위')}
{table(['방법', '되돌아온 몫 R', '예측 여유 대비 response', '측정 여유 대비 response', '절대 오차'], ratio_rows, f'{colors}색 무차원 집계 — R·여유 대비 response에는 새 CI를 만들지 않음')}
<p>여유 대비 response의 평균 절대 오차(mean absolute error, MAE)는 <strong>{number(c['mean_absolute_ratio_error'], 9)}</strong>로, 기준 ≤ {c['thresholds']['max_mean_error']:.2f}를 {status(c['checks']['magnitude'])}했습니다. 이 평균은 Random을 뺀 네 method만 대상으로 합니다. 0인 여유 때문에 정의되지 않은 method: {esc(', '.join(c['undefined_room_methods']) or '없음')}. 기울기 {frozen[0]}, 절편 {frozen[1]}은 잠금 전 값을 유지했습니다.</p>
{table(['확률 순서 검사', '값'], [
['Counterfactual 확률 순서 (작은 값부터)', order_text(run['counterfactual_probability_order'])],
['고정 예측 actual 확률 순서', order_text(run['frozen_probability_order'])],
['측정 actual 확률 순서', order_text(run['observed_probability_order'])],
['예측 대 측정 actual 확률 순서 Spearman', f"{number(c['spearman'], 2)} / 기준 ≥ {c['thresholds']['min_spearman']:.1f}: {status(c['checks']['order'])}"],
['예측 확률 반전 쌍', pair_text(c['predicted_reversed_pairs'])],
['측정 확률 반전 쌍', pair_text(c['actual_reversed_pairs'])],
['반전 쌍 일치', status(c['checks']['reversals'])],
['세 예측 기준 모두 충족', status(c['all_thresholds_met'])],
], f'{colors}색 고정 관계의 기술적 검사 — Step 9 판정과 별개')}
<h3>원래의 Step 9 판정과 exposure 집계</h3>
{gc_note}
{table(['방법', '공식 exposure k', '공식 response [개별 95% CI] (%p)'], exposure_rows, f'{colors}색 공식 response — 원본 verdict_input.responses')}
<p>공식 판정(verdict)은 <strong>{run['official_verdict']['row']}번</strong>입니다. 이 자료의 판정 5는 판정 0~4의 어느 조건에도 해당하지 않았다는 뜻이며, 설계 미충족이나 인과 효과의 부재를 뜻하지 않습니다. Holm 보정 뒤 양의 response로 통과한 method는 {esc(', '.join(run['official_verdict']['positive_responses_after_holm']) or '없습니다')}. 원본의 조건 표시는 다음과 같습니다.</p>
{table(['공식 조건', '원본 값'], flag_rows, f'{colors}색 판정 조건')}
<details><summary>조건을 막은 구간과 공식 order margin 모두 보기</summary>
<p>scale을 키울 때 response가 커진다는 등록 방향과 달리 scale 1 − 0.5의 네 구간이 음수입니다. placebo 동등성 조건도 원본에서 false입니다. 아래 대비는 공식 exposure 집계를 사용하며, 새 판정 규칙을 적용하지 않았습니다.</p>
{table(['대비', '방법', '확률 차이 [개별 95% CI] (%p)'], condition_rows, f'{colors}색 공식 조건 대비')}
<p>공식 order margin은 정답 여부를 평균한 ROAD 점수로 구한 값입니다. 음수가 순서 반전을 뜻하며, 위의 절대 확률 반전 검사와는 다른 분석입니다. 관측 반전 {counts['reversed']}쌍 / order-certain pair {counts['certain']}쌍 / 설계한 전체 {counts['all_designed']}쌍입니다.</p>
{uncertainty}
{table(['Order-certain pair', '공식 order margin [개별 95% CI] (ROAD 점수 %p)'], margin_rows, f'{colors}색 공식 order margin — 원본 값의 단위 변환만 적용')}
</details></section>'''


def render_html(summary: dict[str, Any], sources: dict[str, Any], output: Path) -> str:
    completed = summary["completed"]
    relation = completed[0]["prediction_comparison"]["thresholds"]
    failure = summary["stopped"]
    metric_rows = []
    for run in completed:
        c = run["prediction_comparison"]
        metric_rows.append([f"{run['colors']}색", number(c["mean_absolute_ratio_error"], 9), status(c["checks"]["magnitude"]),
                            f"{number(c['spearman'], 2)} · {status(c['checks']['order'])}",
                            f"{len(c['predicted_reversed_pairs'])} / {len(c['actual_reversed_pairs'])} · {status(c['checks']['reversals'])}"])
    metric_rows.insert(1, ["4색", "측정 없음", "design_not_met", "평가 불가", "평가 불가"])
    source_rows = [[esc(key), f"<code>{esc(record['path'])}</code>", f"<code>{record['sha256']}</code>", f"{record['bytes']:,}"]
                   for key, record in sources.items()]
    commit_rows = [[esc(run), esc(kind), f"<code>{commit}</code>"] for run, commits in COMMITS.items() for kind, commit in commits.items()]
    artifacts = [("comparison.png", "주 그림 PNG", "image/png"), ("comparison.pdf", "주 그림 PDF", "application/pdf"),
                 ("probabilities.png", "확률 그림 PNG", "image/png"), ("probabilities.pdf", "확률 그림 PDF", "application/pdf"),
                 ("summary.json", "전체 파생 요약 JSON", "application/json"), ("methods.csv", "방법별 숫자 CSV", "text/csv;charset=utf-8"),
                 ("checks.csv", "조건별 검사·중단 CSV", "text/csv;charset=utf-8"),
                 ("provenance.json", "출처·해시 JSON", "application/json"), ("sources.zip", "입력 원문 ZIP", "application/zip")]
    links = "".join(download(output, *artifact) for artifact in artifacts)
    figure = data_uri((output / "comparison.png").read_bytes(), "image/png")
    probability_figure = data_uri((output / "probabilities.png").read_bytes(), "image/png")
    return f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1 체커보드 비교 — 2·9색 완료, 4색 설계 미충족</title>
<style>
:root{{color-scheme:light;--ink:#172b3d;--muted:#526273;--line:#dce4eb;--blue:#185c83;--orange:#ae551b}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:#f3f6f8;color:var(--ink);font:16px/1.75 system-ui,-apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;overflow-wrap:anywhere}}
main{{max-width:1160px;margin:auto;padding:40px 24px 72px}}header,section{{background:white;border:1px solid var(--line);border-radius:16px;padding:28px;margin-bottom:22px;min-width:0}}
h1{{font-size:clamp(1.7rem,4vw,2.5rem);line-height:1.3;margin:.4em 0}}h2{{font-size:1.45rem;line-height:1.4;margin-top:0}}h3{{font-size:1.1rem;margin-top:1.8em}}p{{margin:.8em 0}}a{{color:var(--blue)}}nav{{display:flex;flex-wrap:wrap;gap:8px 18px;margin-top:20px}}.eyebrow{{font-size:.85rem;font-weight:750;letter-spacing:.08em;color:var(--blue)}}.lead{{font-size:1.12rem}}.muted,figcaption{{color:var(--muted);font-size:.92rem}}
.badge{{display:inline-block;border-radius:5px;background:#eaf3f7;color:var(--blue);font-size:.78rem;font-weight:700;padding:1px 7px}}.notice{{padding:14px 17px;background:#fff7e8;border-left:4px solid #c9963a}}.pass{{color:#256441;font-weight:700}}.fail{{color:#9b3f23;font-weight:700}}
figure{{margin:20px 0}}img{{display:block;width:100%;height:auto;max-width:100%}}figcaption{{margin-top:12px}}.table-wrap{{max-width:100%;overflow-x:auto;margin:18px 0;border:1px solid var(--line);border-radius:8px;overscroll-behavior-x:contain}}table{{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}}caption{{text-align:left;font-weight:700;padding:12px;background:#edf3f7}}th,td{{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}}th{{background:#f7f9fb;white-space:nowrap}}td{{min-width:90px}}tr:last-child td{{border-bottom:0}}code{{font: .84rem/1.6 ui-monospace,SFMono-Regular,monospace;overflow-wrap:anywhere;word-break:break-word}}details{{border-top:1px solid var(--line);margin-top:20px;padding-top:14px}}summary{{cursor:pointer;font-weight:700}}.downloads{{display:flex;gap:10px;flex-wrap:wrap}}.download{{padding:8px 12px;border:1px solid var(--line);border-radius:7px;text-decoration:none;font-size:.9rem}}
@media(max-width:600px){{main{{padding:16px 10px 40px}}header,section{{padding:18px 14px;border-radius:10px}}table{{font-size:.82rem}}th,td{{padding:8px}}.lead{{font-size:1rem}}}}@media print{{body{{background:white}}main{{max-width:none;padding:0}}section,header{{border:0;padding:12px 0}}nav,.downloads{{display:none}}details{{display:block}}.table-wrap{{overflow:visible}}}}
</style></head><body><main>
<header><div class="eyebrow">CHECKERBOARD · A1 · α 0.3</div>
<h1>체커보드 A1 비교<br>2·9색은 측정 완료, 4색은 설계 미충족</h1>
<p class="lead"><span class="badge">확인됨</span> 2색과 9색에서 네 설명 방법(attribution method)의 고정 예측 response는 양수였지만, 측정값과 각 95% CI는 모두 음수였습니다. 두 조건 모두 여유 대비 response의 크기 예측 기준을 통과하지 못했습니다.</p>
<p>ROAD가 attribution method를 올바르게 평가하는지 확인하기 위해, 오른쪽 아래 12×12 watermark의 채움 차이를 비교했습니다. 이 보고서는 A1의 완료 산출물과 중단 기록을 다룹니다. <strong>B의 CAM 계열 결과는 아직 미완료이며 측정 결과로 제시하지 않습니다.</strong></p>
<nav aria-label="보고서 목차"><a href="#comparison">핵심 비교</a><a href="#definitions">정의·단위</a><a href="#k2">2색</a><a href="#k4">4색 중단</a><a href="#k9">9색</a><a href="#scope">해석 범위</a><a href="#sources">출처·다운로드</a></nav></header>
<section id="comparison"><h2>고정 예측과 공통 구간 측정값</h2>
<figure><img src="{figure}" width="2600" height="1140" alt="A1의 2색과 9색에서 IG, GB, Sal, GC의 고정 예측은 양수이고 측정 response의 95% 구간은 음수이다. Random은 별도 대조군이며 4색은 측정값 없이 중단을 표시한다.">
<figcaption>파란 점과 가로 선은 측정 response와 개별 95% CI, 주황색 빈 마름모는 잠금 전 고정 예측점입니다. 가로축은 정답 class 확률 변화의 퍼센트포인트(%p)입니다. 각 완료 조건 내부에서 모든 method에 동일한 summary range를 사용하지만, 2색과 9색의 범위는 서로 다릅니다. 4색에는 0점이나 CI를 그리지 않았습니다. Random은 고정 예측 대상이 아닙니다.</figcaption></figure>
{table(['조건', '여유 대비 response MAE (무차원)', '크기 기준 ≤ 0.10', '확률 순서 Spearman ≥ 0.8', '확률 반전 예측 / 측정'], metric_rows, '조건별 고정 예측 검사 — 합산하거나 관계를 다시 맞추지 않음')}
<p>2색의 Spearman 0.80은 등록 기준을 충족합니다. 순서가 맞는 것과 response의 크기·방향이 맞는 것은 별개입니다. 2색은 IG–Sal 확률 반전을 예측했으나 관측되지 않았고, 9색은 예측과 측정 모두 확률 반전이 없었습니다.</p></section>
<section id="definitions"><h2>무엇을 비교했는가</h2>
<p><strong>α</strong>는 watermark 색을 사진에 섞는 세기입니다. α 0.3은 watermark 칸에서 사진 값 70%와 watermark 색 30%를 섞는 조건입니다. <strong>k</strong>는 전체 32×32 사진의 칸 중 지우는 비율(%)입니다. k가 커질수록 ranking 앞쪽에서 더 많은 칸을 지웁니다. 예를 들어 k 5%는 1,024칸 중 51칸을 지웁니다. summary range는 이렇게 정한 k 중 평균에 사용할 고정 목록이며, ‘25개’는 k 눈금의 개수입니다.</p>
<p><strong>반사실적 채움(counterfactual imputation)</strong>은 shortcut이 없는 clean image의 남은 칸(kept region)을 읽어 지운 칸(erased region)을 채웁니다. <strong>실제 채움(actual imputation)</strong>은 shortcut image의 남은 칸을 읽습니다. 두 채움은 같은 stored noise를 사용하고, 지우지 않은 칸은 shortcut image 그대로 유지합니다. 주 비교는 scale 1의 actual과 counterfactual이며, 두 채움의 입력 값 차이를 <strong>leaked part</strong>라고 합니다. exposure인 k는 leaked part가 noise보다 큰 k입니다.</p>
<p><strong>response</strong>는 actual imputation에서 정답 class 확률이 counterfactual imputation보다 얼마나 달라졌는지입니다. 원래 확률은 0–1 단위이고, response를 100배 하면 그림의 %p가 됩니다. 예를 들어 원래 확률 차이 −0.01은 −1%p입니다. 이는 상대적인 1% 감소나 정답률 변화라는 뜻이 아닙니다.</p>
<p><strong>여유(room)</strong>는 counterfactual 확률이 1까지 올라갈 수 있는 여지입니다. <strong>여유 대비 response(response over room)</strong>는 100배 하기 전의 원래 확률 차이를 여유로 나눈 무차원 값입니다. MAE도 이 무차원 값들의 예측 오차이며 %p가 아닙니다.</p>
<p><strong>되돌아온 몫(restored share, R)</strong>은 일부 지워진 shortcut 칸에서 leaked part가 원래 shortcut 방향을 얼마나 되돌리는지의 등록 집계점입니다. 아무 칸도 지우지 않거나 전부 지운 경우, 기준 성분의 크기가 0인 경우는 이 집계에서 제외됩니다. 확률은 모든 공통 summary cell에서 평균합니다. 따라서 R의 집계 대상과 확률 평균 대상이 같다고 가정하지 않습니다. R에는 CI가 없습니다. 학습 전 기하 ranking의 R과 이 보고서의 학습된 attribution map 기준 R도 구분합니다.</p>
<p>고정 관계는 R에 기울기 {relation['slope']}를 곱하고 절편 {relation['intercept']}를 더해 여유 대비 response를 예측합니다. 이 값에 여유를 곱하면 0~1 단위의 예측 확률 차이가 되고, 여기에 counterfactual 확률을 더하면 예측 actual 확률이 됩니다. 원래 확률 차이에 100을 곱한 값이 그림의 예측 response(%p)입니다.</p>
<p>관계의 보정 자료는 선행 단색 watermark의 지우는 모양 9개(α 0.5), 단색 α 0.3의 method 4개, Pixel Lens의 method 4개에서 얻은 총 17개 집계점입니다. Pixel Lens는 class별 고정 필터로 사진 칸을 변형하는 shortcut입니다. 앞선 체커보드 4개 집계점은 이 보정에 넣지 않았습니다. 일반화 실험 사전 등록 3~4절의 이 관계를 이번 두 조건에도 적용했습니다. 새 actual 측정값을 보기 전 Step 5의 counterfactual 점수와 R로 예측 파일을 만들고, Step 6에서 delta-lock으로 커밋·원격 고정한 뒤 Step 7 actual 점수를 산출했습니다.</p>
<p>IG는 Integrated Gradients, GB는 Guided Backprop, Sal은 Saliency, GC는 Grad-CAM입니다. Random은 모든 칸에 무작위 중요도를 주는 random ranking 대조군이며, 네 method의 고정 예측·MAE·순서 검사에서 제외했습니다.</p>
<figure><img src="{probability_figure}" width="2300" height="1060" alt="2색과 9색의 방법별 counterfactual 확률과 actual 확률의 95% 구간, 고정 actual 확률 예측점을 0에서 1까지의 공통 축으로 표시한 그림."><figcaption>회색 사각형은 counterfactual 확률, 파란 점은 actual 확률, 주황색 마름모는 고정 actual 확률 예측입니다. 구간은 원본의 개별 95% CI이며, 두 확률 CI를 서로 빼서 response CI를 만들지 않았습니다. response CI는 paired 차이의 원본 구간을 사용합니다.</figcaption></figure></section>
{render_run(completed[0])}
<section id="k4"><h2>4색: pilot gate는 통과했지만 summary range가 부족했습니다</h2>
<p><span class="badge">확인됨</span> 원본 상태는 <strong>{esc(failure['status'])}</strong>, 중단 지점은 {esc(failure['stopped_at'])}, 사유는 <code>{esc(failure['reason'])}</code>입니다. pilot gate {failure['pilot_gate']:.1f}은 통과했지만 선택한 k {failure['summary_range_ks'][0]}–{failure['summary_range_ks'][-1]}은 {failure['summary_k_count']}개로, 필요한 {failure['minimum_summary_k_count']}개보다 적습니다.</p>
<p>main 모델 학습은 시작하지 않았고 actual 점수도 만들지 않았습니다. 따라서 method별 response, CI, 고정 예측 검사의 측정값은 없습니다. 표의 빈 값은 0이 아닙니다. 같은 조건을 다시 시도하거나 최소 k 기준을 낮추지 않고 이 실패를 보존합니다. pilot의 counterfactual 점수를 main 측정으로 대체하지 않았습니다.</p></section>
{render_run(completed[1])}
<section id="scope"><h2>이 결과로 말할 수 있는 범위</h2>
<p><span class="badge">해석</span> 선행 17개 집계점에서 정한 보정 관계는 이번 2색·9색 A1 조건에서 양의 response를 예측했지만 실제 네 method의 response는 음수였고, 두 MAE 모두 기준을 넘었습니다. 이 조건들에서 관계의 적용 범위가 제한됨을 보여 주는 기술적 비교입니다. 새 계수로 다시 맞추거나 조건을 합쳐 평균을 내지 않았습니다.</p>
<p>2색은 색을 1픽셀씩 번갈아 놓아 가로·세로 2픽셀마다 반복하고, 4색은 2×2 타일, 9색은 3×3 타일을 반복합니다. 팔레트 색 배열의 반복 주기는 각각 2·2·3픽셀입니다. 팔레트의 평균 RGB가 같아도 색 분포와 이웃 관계는 같지 않습니다. 완료 조건의 summary range도 25개와 14개로 다릅니다. 따라서 조건 사이 차이를 <strong>색 개수만의 인과 효과</strong>로 해석하지 않습니다.</p>
<p>2색과 9색은 조건마다 새 main 모델 4개를 사용했습니다. negative control model 4개는 두 조건에서 같은 checkpoint를 재사용했으므로 독립적인 8개 모델로 세지 않습니다. 원본 CI는 k와 noise seed를 먼저 평균하고 모델과 공통 image pair를 재표집한 bootstrap입니다. k 25개나 14개, noise seed 2개를 각각 독립 표본으로 늘려 세지 않았습니다.</p>
<p>양의 R, 음의 response 또는 공식 판정 5번만으로 원인이나 자연 특징에서의 효과를 단정할 수 없습니다. 확률 기준 반전 검사는 정답률 기반 ROAD 점수의 공식 Step 9 반전 판정과 구분합니다. A2와 B의 예정된 평가를 이 A1 결과에 섞지 않았습니다.</p></section>
<section id="sources"><h2>내려받기와 숫자의 출처</h2>
<p>이 HTML은 그림, PDF, CSV, JSON과 입력 원문 ZIP을 내부에 포함합니다. HTML 파일 하나를 저장한 뒤 네트워크 없이 열어도 본문과 그림을 읽고 자료를 내려받을 수 있습니다. 표시는 반올림했으며, JSON·CSV에는 원본의 수치 정밀도를 유지합니다. <code>sources.zip</code>에는 출처 표의 각 입력을 원래 바이트 그대로 넣었습니다. 압축을 푼 JSON의 SHA-256을 출처 표와 대조할 수 있습니다.</p>
<div class="downloads">{links}</div>
<details><summary>입력 파일의 정확한 SHA-256과 실험 커밋</summary>
{table(['입력', '읽은 경로', 'SHA-256 (원본 바이트)', '바이트'], source_rows, '생성 시점에 읽은 입력 snapshot')}
{table(['Run', '기록 종류', '커밋'], commit_rows, '실험 완료·잠금·보관 커밋 — 입력 파일 해시와 구분')}
<p>생성기 SHA-256: <code>{summary['generator']['sha256']}</code>. 입력 원본과 공식 판정을 수정하지 않고, 표시 단위와 표 구조만 파생했습니다. 생성 시각을 숫자의 근거로 사용하지 않습니다.</p></details></section>
</main></body></html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-actual-dir", required=True, type=Path,
                        help="Directory containing completed 2-color report.json and official-summary/verdict.json")
    parser.add_argument("--nine-actual-dir", required=True, type=Path,
                        help="Directory containing completed 9-color report.json and official-summary/verdict.json")
    parser.add_argument("--two-prediction", required=True, type=Path)
    parser.add_argument("--nine-prediction", required=True, type=Path)
    parser.add_argument("--four-failure", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    sources: dict[str, Any] = {}
    completed = [load_completed(2, args.two_actual_dir, args.two_prediction, sources),
                 load_completed(9, args.nine_actual_dir, args.nine_prediction, sources)]
    failure = load_failure(args.four_failure, sources)
    if completed[0]["negative_control_models"] != completed[1]["negative_control_models"]:
        raise ValueError("The A1 report expects the same four reused negative control models")
    generator_path = Path(__file__)
    generator = {"path": str(generator_path), "sha256": hashlib.sha256(generator_path.read_bytes()).hexdigest()}
    provenance = {"generator": generator, "experiment_commits": COMMITS,
                  "inputs": {key: {field: record[field] for field in ("path", "sha256", "bytes")}
                             for key, record in sources.items()}}
    summary = {
        "title": "A1 체커보드 비교 — 2·9색 완료, 4색 설계 미충족",
        "scope": "A1 only; B pending; no pooled analysis or coefficient refit",
        "units": {"probability": "0–1", "raw_response": "actual P minus counterfactual P",
                  "display_response_pp": "100 times raw response; percentage points",
                  "response_over_room": "raw response divided by (1 minus counterfactual P); dimensionless",
                  "normalized_response_mae": "dimensionless, four non-random attribution methods",
                  "ci": "source individual 95% bootstrap intervals; no new intervals generated",
                  "missing": "null/blank is unavailable, not zero"},
        "generator": generator, "provenance": provenance,
        "completed": completed, "stopped": failure,
    }
    output = args.output_dir
    input_paths = [Path(record["path"]).resolve() for record in sources.values()]
    output_names = ("comparison.png", "comparison.pdf", "probabilities.png", "probabilities.pdf", "summary.json",
                    "methods.csv", "checks.csv", "provenance.json", "sources.zip", "results.html")
    if any((output / name).resolve() in input_paths for name in output_names):
        raise ValueError("An output path would overwrite an input artifact")
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_bytes(json_bytes(summary))
    (output / "provenance.json").write_bytes(json_bytes(provenance))
    with ZipFile(output / "sources.zip", "w", compression=ZIP_DEFLATED) as archive:
        for key, record in sources.items():
            payload = Path(record["path"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError(f"Input changed during archive creation: {record['path']}")
            entry = ZipInfo(f"{key}.json", date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, payload)
    write_csv(output / "methods.csv", method_csv_rows(completed))
    write_csv(output / "checks.csv", check_csv_rows(completed, failure))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        plot_comparison(completed, failure, output)
        plot_probabilities(completed, output)
    (output / "results.html").write_text(render_html(summary, sources, output), encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "outputs": list(output_names)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
