"""Tables and figures of the watermark layout report, read only from the JSON files in reports/watermark-layout/tables/.

    uv run python reports/watermark-layout/scripts/summarize_layouts.py

For each run in RUNS the folder tables/<run>/ holds copies of out/<run>/analysis/summary.json, analysis/verdict.json,
models/gate.json, the T1/T2 result (t1t2_analyze.py, key of that run) as t1t2.json and the ladder result
(t3_analyze.py) as t3.json. A layout whose gate pilot failed has only gate_failed.json. Nothing here is typed by hand:
every number in the README comes from tables/summary.md, which this script writes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
RUN_SETS = {  # set -> {run: label}, the comparison run first
    "layout": {
        "ext-alpha03": "기준 12×12",
        "wl-corners": "가. 6×6 ×4",
        "wl-grid": "나. 3×3 ×16",
        "wl-dots": "다. 1×1 ×144",
    },
    "alpha": {  # 12x12 bottom right, only alpha changes; run-002 is the alpha 0.5 main condition (12 models)
        "run-002": "α 0.5 (주 조건)",
        "ext-alpha03": "α 0.3",
        "ext-alpha02": "α 0.2",
        "ext-alpha01": "α 0.1",
    },
}
RUNS = dict(RUN_SETS["layout"])
COLORS = {"ext-alpha03": "#555555", "wl-corners": "#d62728", "wl-grid": "#1f77b4", "wl-dots": "#2ca02c",
          "run-002": "#000000", "ext-alpha02": "#ff7f0e", "ext-alpha01": "#9467bd"}
OUT_TABLES, OUT_FIGURES = TABLES, FIGURES
METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
SHORT = {"grad_cam": "GC", "guided_backprop": "GB", "integrated_gradients": "IG", "saliency": "Sal"}
NAME = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients",
        "saliency": "Saliency"}
PAIRS = ("grad_cam|guided_backprop", "grad_cam|integrated_gradients", "grad_cam|saliency",
         "guided_backprop|integrated_gradients", "guided_backprop|saliency", "integrated_gradients|saliency")
LADDER_PAIRS = ("ladder_100|ladder_75", "ladder_75|ladder_50", "ladder_50|ladder_25", "ladder_25|ladder_chance")


def load(run: str, name: str):
    path = TABLES / run / name
    return json.loads(path.read_text()) if path.exists() else None


def f3(x: float) -> str:
    return f"{x:+.3f}"


def ci(interval) -> str:
    return f"[{interval[0]:+.3f}, {interval[1]:+.3f}]"


def pair_name(pair: str) -> str:
    return " – ".join(SHORT[m] for m in pair.split("|"))


def main() -> None:
    global RUNS, OUT_TABLES, OUT_FIGURES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=sorted(RUN_SETS), default="layout")
    parser.add_argument("--runs", help="comma-separated subset of the set")
    parser.add_argument("--out", type=Path, help="folder that gets tables/ and figures/ (default: this report)")
    args = parser.parse_args()
    RUNS = {run: label for run, label in RUN_SETS[args.set].items() if not args.runs or run in args.runs.split(",")}
    if args.out:
        OUT_TABLES, OUT_FIGURES = args.out / "tables", args.out / "figures" / "vs_baseline"  # next to a run report's own files
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    data = {}
    for run in RUNS:
        data[run] = {key: load(run, f"{key}.json") for key in ("summary", "verdict", "gate", "t1t2", "t3", "gate_failed")}
    lines = ["# 워터마크 배치 실험: 표 (reports/watermark-layout/scripts/summarize_layouts.py가 만듦)", ""]
    if args.set == "alpha":
        lines[0] = "# α 비교 표 (reports/watermark-layout/scripts/summarize_layouts.py --set alpha가 만듦)"
    csv_rows: dict[str, list[dict]] = {"response": [], "order": [], "ladder": [], "gate": []}

    # 1. gate
    lines += ["## 1. gate (검증 사진, 기준 ≥ 0.8; negative control ≤ 0.05)", "",
              "| 배치 | main 모델 수 | main gate 최소 | main gate 최대 | negative control gate 최대 | 결과 |", "|---|---|---|---|---|---|"]
    for run, label in RUNS.items():
        d = data[run]
        if d["gate"]:
            g = {role: [m["gate"] for m in d["gate"] if m["role"] == role] for role in ("main", "negative_control")}
            lines.append(f"| {label} | {len(g['main'])} | {min(g['main']):.3f} | {max(g['main']):.3f} | "
                         f"{max(g['negative_control']):.3f} | 통과 |")
            csv_rows["gate"].append({"run": run, "main_min": min(g["main"]), "main_max": max(g["main"]),
                                     "negative_max": max(g["negative_control"]), "passed": True})
        elif d["gate_failed"]:
            gates = d["gate_failed"]["gates"]
            lines.append(f"| {label} | {len(gates)} (사전 실행) | {min(gates.values()):.3f} | {max(gates.values()):.3f} | - | "
                         f"**미통과: shortcut이 생기지 않음** |")
            csv_rows["gate"].append({"run": run, "main_min": min(gates.values()), "main_max": max(gates.values()),
                                     "negative_max": "", "passed": False})
        else:
            lines.append(f"| {label} | - | - | - | - | 결과 없음 |")
    lines.append("")
    step2 = {run: load(run, "step2.json") for run in RUNS}
    if any(step2.values()):
        lines += ["Step 2 (모델 없는 사전 확인): watermark 칸부터 지우는 ranking(shortcut-first)에서 exposure인 k(leaked part ÷ noise ≥ 1)의 개수입니다. 10개 이상이어야 기준 충족입니다.", "",
                  "| 배치 | shortcut-first 노출 k 개수 | 기준 (≥10) |", "|---|---|---|"]
        for run, label in RUNS.items():
            if step2[run]:
                s2 = step2[run]
                waived = "**미달** (면제하고 진행)" if data[run]["summary"] else "**미달** (여기서 멈춤)"
                lines.append(f"| {label} | {s2['shortcut_first_k_count']} | {'충족' if s2['criterion_met'] else waived} |")
        lines.append("")
    pilot = TABLES / "gate_pilot.json"
    if pilot.exists() and any(run in json.loads(pilot.read_text()) for run in RUNS):
        gp = json.loads(pilot.read_text())
        lines += ["gate 사전 실행(조건마다 파일럿 1개 + main 2개를 먼저 학습, 기준 ≥ 0.8):", "",
                  "| 배치 | 파일럿(seed 201) | main seed 0 | main seed 1 | 결과 |", "|---|---|---|---|---|"]
        for run, label in RUNS.items():
            if run in gp:
                g = gp[run]
                lines.append(f"| {label} | {g['pilot-201']:.3f} | {g['main-000']:.3f} | {g['main-001']:.3f} | "
                             f"{'통과' if min(g.values()) >= 0.8 else '미통과'} |")
        lines.append("")

    ran = [run for run in RUNS if data[run]["summary"]]

    # 2. leak effect (response)
    lines += [("## 2. 누출 효과: 정답 확률 변화 (response = actual imputation(scale 1) − counterfactual imputation, "
              "main 모델·summary range에서 그 method가 exposure인 k, 95% 구간)"), "",
              "| 배치 | " + " | ".join(NAME[m] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for run in ran:
        resp = data[run]["summary"]["by_role"]["main"]["actual-s1"]["response"]
        lines.append(f"| {RUNS[run]} | " + " | ".join(f"{f3(resp[m]['estimate'])} {ci(resp[m]['ci95'])}" for m in METHODS) + " |")
        for m in METHODS:
            r = resp[m]
            csv_rows["response"].append({"run": run, "method": m, "scale": 1.0, "estimate": r["estimate"],
                                         "ci95_lo": r["ci95"][0], "ci95_hi": r["ci95"][1]})
        half = data[run]["summary"]["by_role"]["main"]["actual-s0.5"]["response"]
        for m in METHODS:
            r = half[m]
            csv_rows["response"].append({"run": run, "method": m, "scale": 0.5, "estimate": r["estimate"],
                                         "ci95_lo": r["ci95"][0], "ci95_hi": r["ci95"][1]})
    lines.append("")
    lines += ["### Grad-CAM − Integrated Gradients (response 차이, 95% 구간)", "",
              "| 배치 | GC − IG | 95% 구간 | 해석 |", "|---|---|---|---|"]
    gc_ig = {}
    for run in ran:
        diff = data[run]["summary"]["differential_at_scale_one"]["integrated_gradients|grad_cam"]  # IG − GC
        est, lo, hi = -diff["estimate"], -diff["ci95"][1], -diff["ci95"][0]
        gc_ig[run] = (est, lo, hi)
        reading = "GC가 더 큼" if lo > 0 else "IG가 더 큼" if hi < 0 else "차이 불확실(구간이 0 포함)"
        lines.append(f"| {RUNS[run]} | {f3(est)} | {ci((lo, hi))} | {reading} |")
    lines.append("")
    lines += ["### 번짐의 크기: leaked part / noise (scale 1, summary range 평균) 와 지운 watermark 비율(coverage)", "",
              ("leaked part 크기 = 지운 칸으로 번져 들어온 shortcut 성분의 크기를 noise 크기로 나눈 값. "
               "coverage = 지운 칸이 watermark 144칸 중 덮은 비율."), "",
              "| 배치 | " + " | ".join(f"{SHORT[m]} leak/noise | {SHORT[m]} coverage" for m in METHODS) + " |",
              "|---|" + "---|---|" * len(METHODS)]
    for run in ran:
        leak = data[run]["summary"]["by_role"]["main"]["actual-s1"]["leak_to_noise"]
        t = data[run]["t1t2"]
        cov = t["t1"]["A"]["main"]["mean_coverage"] if t else {}
        lines.append(f"| {RUNS[run]} | " + " | ".join(
            f"{leak[m]['estimate']:.2f} | {cov[m]:.2f}" if m in cov else f"{leak[m]['estimate']:.2f} | -" for m in METHODS) + " |")
    lines.append("")
    lines += ["### scale 0.5 response (95% 구간 없이 추정값만)", "",
              "| 배치 | " + " | ".join(f"{SHORT[m]} scale 0.5" for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for run in ran:
        half = data[run]["summary"]["by_role"]["main"]["actual-s0.5"]["response"]
        lines.append(f"| {RUNS[run]} | " + " | ".join(f"{f3(half[m]['estimate'])}" for m in METHODS) + " |")
    lines.append("")

    # 3. ROAD accuracy and order
    lines += ["## 3. ROAD 정답률 (main, summary range 평균; 낮을수록 그 method가 좋음)", "",
              "| 배치 | 채움 | " + " | ".join(NAME[m] for m in METHODS) + " | 순서(좋은 것부터) |", "|---|---|" + "---|" * (len(METHODS) + 1)]
    for run in ran:
        for cond, label in (("counterfactual", "counterfactual (누출 없음)"), ("actual-s1", "actual (기존 ROAD)")):
            v = data[run]["summary"]["by_role"]["main"][cond]
            lines.append(f"| {RUNS[run]} | {label} | " + " | ".join(f"{v['road_accuracy'][m]['estimate']:.3f}" for m in METHODS)
                         + " | " + " < ".join(SHORT[m] for m in v["order"]) + " |")
    lines.append("")

    lines += ["## 4. 순위 뒤집힘", "",
              ("order margin = (기존 ROAD 점수 차이) × (counterfactual 순서의 부호). 0보다 작으면 뒤집힘. 순서가 확실한 쌍만 셈. "
              "뒤집힘 = Holm(6쌍) 통과 + 95% 상한 < 0 (판정 2·1행과 같은 규칙)."), "",
              "| 배치 | 눈금 | 순서가 확실한 쌍 | 뒤집힌 쌍 | 뒤집힌 쌍의 order margin (95% 구간) |", "|---|---|---|---|---|"]
    for run in ran:
        s = data[run]["summary"]
        vi = s["verdict_input"]
        rev = vi["reversed_pairs"]
        detail = "; ".join(f"{pair_name(p)} {f3(vi['order_margins'][p]['estimate'])} {ci(vi['order_margins'][p]['ci95'])}"
                           for p in rev) or "-"
        lines.append(f"| {RUNS[run]} | 평균 범위 k {vi['summary_range_ks'][0]}~{vi['summary_range_ks'][-1]} | "
                     f"{len(vi['certain_pairs'])} | {len(rev)} | {detail} |")
        csv_rows["order"].append({"run": run, "grid": "summary_range", "certain": len(vi["certain_pairs"]),
                                  "reversed": len(rev), "reversed_pairs": ";".join(rev)})
        t = data[run]["t1t2"]
        if t and t.get("t2"):
            t2 = t["t2"]
            rev2 = t2["reversed_pairs"]
            detail2 = "; ".join(f"{pair_name(p)} {f3(t2['margins'][p]['estimate'])} {ci(t2['margins'][p]['ci95'])}" for p in rev2) or "-"
            lines.append(f"| {RUNS[run]} | 논문 눈금 k 10·20·30·40·50·70·90 | {len(t2['directions'])} | {len(rev2)} | {detail2} |")
            csv_rows["order"].append({"run": run, "grid": "paper", "certain": len(t2["directions"]),
                                      "reversed": len(rev2), "reversed_pairs": ";".join(rev2)})
    lines.append("")
    lines += ["### Grad-CAM vs Integrated Gradients 쌍 (평균 범위, 점추정)", "",
              "ROAD 정답률은 낮을수록 좋습니다. GC − IG가 음수면 GC가 더 좋다는 뜻입니다. 순서가 확실한 쌍이 아니면 뒤집힘으로 세지 않습니다.", "",
              "| 배치 | counterfactual GC − IG | 기존 ROAD GC − IG | 순서가 확실한 쌍인가 | 두 채움의 순서가 반대인가 |", "|---|---|---|---|---|"]
    for run in ran:
        s = data[run]["summary"]
        cf, act = (s["by_role"]["main"][c]["road_accuracy"] for c in ("counterfactual", "actual-s1"))
        d_cf = cf["grad_cam"]["estimate"] - cf["integrated_gradients"]["estimate"]
        d_act = act["grad_cam"]["estimate"] - act["integrated_gradients"]["estimate"]
        certain = "grad_cam|integrated_gradients" in s["verdict_input"]["certain_pairs"]
        lines.append(f"| {RUNS[run]} | {f3(d_cf)} | {f3(d_act)} | {'예' if certain else '아니오'} | "
                     f"{'예' if d_cf * d_act < 0 else '아니오'} |")
    lines.append("")
    lines += ["### 판정표 (docs/experiment.md 4절)", "", "| 배치 | 판정 행 | 이유 |", "|---|---|---|"]
    for run in ran:
        v = data[run]["verdict"]
        lines.append(f"| {RUNS[run]} | {v['row']}행 | {v['reason']} |")
    lines.append("")

    # 5. ladder
    lines += ["## 5. 정답이 있는 사다리 (T3): 지름길을 더 지운 ranking이 점수가 더 나쁘게 나오는가", "",
              ("사다리 5단(ladder_100 > 75 > 50 > 25 > chance)은 지운 watermark 칸이 위 단계가 아래 단계를 포함하도록 만든 ranking입니다. "
              "위 단계가 더 나쁜 점수를 받으면 위반입니다. 쌍의 차이 = 위 단계 점수 − 아래 단계 점수(기존 ROAD). 음수여야 정상입니다."), "",
              "| 배치 | 눈금 | 위반 쌍 | 둔감 쌍 | 보존 | 판정 |", "|---|---|---|---|---|---|"]
    for run in ran:
        t3 = data[run]["t3"]
        if not t3:
            continue
        for grid, label in (("summary_range", "평균 범위"), ("paper", "논문 눈금")):
            verdict = t3["by_grid"][grid]["verdict"]
            lines.append(f"| {RUNS[run]} | {label} | {', '.join(p.replace('|', '–') for p in verdict['violation_pairs']) or '-'} | "
                         f"{', '.join(p.replace('|', '–') for p in verdict['insensitive_pairs']) or '-'} | "
                         f"{'예' if verdict['preserved'] else '아니오'} | "
                         f"{'+'.join(verdict['labels'])} |")
    lines.append("")
    lines += ["### 사다리 쌍 차이 (기존 ROAD, main, 95% 구간, 음수가 정상)", "",
              "| 배치 | 눈금 | " + " | ".join(p.replace("ladder_", "").replace("|", "–") for p in LADDER_PAIRS) + " |",
              "|---|---|" + "---|" * len(LADDER_PAIRS)]
    for run in ran:
        t3 = data[run]["t3"]
        if not t3:
            continue
        for grid, label in (("summary_range", "평균 범위"), ("paper", "논문 눈금")):
            pairs = t3["by_grid"][grid]["pairs"]["main"]["actual_one"]
            lines.append(f"| {RUNS[run]} | {label} | " + " | ".join(
                f"{f3(pairs[p]['estimate'])} {ci(pairs[p]['ci95'])}" for p in LADDER_PAIRS) + " |")
            for p in LADDER_PAIRS:
                csv_rows["ladder"].append({"run": run, "grid": grid, "pair": p, "estimate": pairs[p]["estimate"],
                                           "ci95_lo": pairs[p]["ci95"][0], "ci95_hi": pairs[p]["ci95"][1]})
    lines.append("")

    text = "\n".join(lines)
    (OUT_TABLES / ("compare.md" if args.out else "summary.md")).write_text(
        text.replace("| 배치 |", "| 조건 |") if args.set == "alpha" else text)
    for name, rows in csv_rows.items():
        if rows:
            with open(OUT_TABLES / f"{name}_by_{args.set}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    print("\n".join(lines))
    figures(data, ran, gc_ig, args.set)


def figures(data, ran, gc_ig, run_set) -> None:
    FIGURES = OUT_FIGURES
    FIGURES.mkdir(parents=True, exist_ok=True)
    width = 0.8 / max(len(ran), 1)

    # 1. response by method
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, run in enumerate(ran):
        resp = data[run]["summary"]["by_role"]["main"]["actual-s1"]["response"]
        for i, m in enumerate(METHODS):
            x = i - 0.4 + width * (j + 0.5)
            est, (lo, hi) = resp[m]["estimate"], resp[m]["ci95"]
            ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="o", color=COLORS[run], capsize=3,
                        label=RUNS[run] if i == 0 else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(METHODS)), [NAME[m] for m in METHODS])
    ax.set_ylabel("response: 정답(고양이) 확률 변화 (95% 구간)")
    ax.set_title("누출 효과: 같은 지운 칸에서 actual − counterfactual")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "1_response_by_method.png", dpi=150)
    plt.close(fig)

    # 2. GC − IG
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, run in enumerate(ran):
        est, lo, hi = gc_ig[run]
        ax.errorbar(i, est, yerr=[[est - lo], [hi - est]], fmt="o", color=COLORS[run], capsize=4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(ran)), [RUNS[r] for r in ran], fontsize=8)
    ax.set_ylabel("response(Grad-CAM) − response(IG), 95% 구간")
    ax.set_title("GC와 IG의 누출 효과 차이는 " + ("α에 따라" if run_set == "alpha" else "조각 크기에 따라") + " 어떻게 변하나")
    fig.tight_layout()
    fig.savefig(FIGURES / "2_gc_minus_ig.png", dpi=150)
    plt.close(fig)

    # 3. order margins: summary range and paper grid
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, grid, title in zip(axes, ("summary_range", "paper"), ("평균 범위(summary range)", "논문 눈금 k 10~90"), strict=True):
        for j, run in enumerate(ran):
            if grid == "summary_range":
                vi = data[run]["summary"]["verdict_input"]
                margins, certain = vi["order_margins"], set(vi["certain_pairs"])
            else:
                t = data[run]["t1t2"]
                if not t or not t.get("t2"):
                    continue
                margins, certain = t["t2"]["margins"], set(t["t2"]["directions"])
            for i, pair in enumerate(PAIRS):
                x = i - 0.4 + width * (j + 0.5)
                if pair not in certain:
                    ax.axvspan(x - width / 2, x + width / 2, color="0.9", zorder=0)
                    continue
                est, (lo, hi) = margins[pair]["estimate"], margins[pair]["ci95"]
                ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="o", color=COLORS[run], ms=4, capsize=2,
                            label=RUNS[run] if i == 0 else None)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("order margin (95% 구간)")
        ax.set_title(f"{title}: 0 아래 = 순위 뒤집힘, 회색 = 순서 불확실", fontsize=10)
    axes[0].legend(fontsize=8, ncol=len(ran))
    axes[1].set_xticks(range(len(PAIRS)), [pair_name(p) for p in PAIRS])
    fig.tight_layout()
    fig.savefig(FIGURES / "3_order_margins.png", dpi=150)
    plt.close(fig)

    # 4. ladder pair differences
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, grid, title in zip(axes, ("summary_range", "paper"), ("평균 범위", "논문 눈금"), strict=True):
        for j, run in enumerate(ran):
            t3 = data[run]["t3"]
            if not t3:
                continue
            pairs = t3["by_grid"][grid]["pairs"]["main"]["actual_one"]
            for i, p in enumerate(LADDER_PAIRS):
                x = i - 0.4 + width * (j + 0.5)
                est, (lo, hi) = pairs[p]["estimate"], pairs[p]["ci95"]
                ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="o", color=COLORS[run], ms=4, capsize=2,
                            label=RUNS[run] if i == 0 else None)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(LADDER_PAIRS)), [p.replace("ladder_", "").replace("|", "–") for p in LADDER_PAIRS])
        ax.set_title(f"사다리 쌍 차이, {title} (0 위 = 위반)", fontsize=10)
    axes[0].set_ylabel("위 단계 − 아래 단계 ROAD 점수")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "4_ladder.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
