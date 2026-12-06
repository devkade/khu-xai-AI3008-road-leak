"""Tables for an extension-run report, read only from committed out/<run>/ files (docs/extension-runs.md 5).

    python reports/<run>/scripts/summarize.py <run>   -> reports/<run>/tables/summary.md, responses.csv

Reads analysis/summary.json, analysis/verdict.json, provenance/step7.json, models/gate.json. Writes nothing else.
Auxiliary metrics that need the Step 7 shards (collapse share, saturated cells, r <= 5 sensitivity) are not here.
"""

import csv
import json
import sys
from pathlib import Path

run = sys.argv[1]
repo = Path(__file__).resolve().parents[3]
out = repo / "out" / run
dst = Path(__file__).resolve().parents[1] / "tables"
dst.mkdir(parents=True, exist_ok=True)
summary = json.loads((out / "analysis/summary.json").read_text())
verdict = json.loads((out / "analysis/verdict.json").read_text())
step7 = json.loads((out / "provenance/step7.json").read_text())
gate = json.loads((out / "models/gate.json").read_text())
methods = summary["methods"]
NAME = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients",
        "saliency": "Saliency"}
f3 = lambda x: f"{x:+.3f}"  # noqa: E731
ci = lambda d, key="ci95": f"[{d[key][0]:+.3f}, {d[key][1]:+.3f}]"  # noqa: E731
lines, rows = [], []

vi = verdict["verdict_inputs"]
scope = verdict["scope"]
lines += [f"# {run}: 판정과 지표 (out/{run}/에서 생성)", "",
          f"- 조건: α {scope['alpha']}, σ {scope['sigma']}, watermark {scope['watermark_size']}×{scope['watermark_size']}, "
          f"사진 {scope['n_photos']}장",
          f"- 판정: **{verdict['row']}행**. {verdict['reason']}",
          f"- 순서가 확실한 쌍 {len(vi['certain_pairs'])}개, 불확실한 쌍 {len(verdict['uncertain_pairs'])}개 "
          f"({', '.join(p.replace('|', ' – ') for p in verdict['uncertain_pairs']) or '없음'}), "
          f"뒤집힌 쌍: {', '.join(p.replace('|', ' – ') for p in vi['reversed_pairs']) or '없음'}",
          f"- 1행 조건: 단조 {vi['monotone']}, placebo 평탄 {vi['placebo_flat']}, negative control 평탄 "
          f"{vi['negative_control_flat']}",
          f"- summary range: k {vi['summary_range_ks'][0]}~{vi['summary_range_ks'][-1]} ({len(vi['summary_range_ks'])}개)",
          f"- placebo 규칙: {verdict['locked_rules']['placebo_size_rule']}",
          f"- Step 7 self check 최대 차이 {verdict['step7_selfcheck']['max_gap']:.2e}", ""]

lines += ["## gate", "", "| 역할 | 모델 수 | gate 최소 | gate 최대 |", "|---|---|---|---|"]
for role in ("main", "negative_control"):
    g = [m["gate"] for m in gate if m["role"] == role]
    lines.append(f"| {role} | {len(g)} | {min(g):.3f} | {max(g):.3f} |")
lines.append("")

main = summary["by_role"]["main"]
lines += ["## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)", "",
          "| 조건 | " + " | ".join(NAME[m] for m in methods) + " | 순서 (좋은 것부터) |",
          "|---|" + "---|" * (len(methods) + 1)]
for cond, v in main.items():
    order = " < ".join(NAME[m] for m in v.get("order", []))
    lines.append(f"| {cond} | " + " | ".join(f"{v['road_accuracy'][m]['estimate']:.3f}" for m in methods) + f" | {order} |")
lines.append("")

lines += ["## response (고양이 확률 변화, main 모델, 95% 구간)", "",
          "| 조건 | " + " | ".join(NAME[m] for m in methods) + " |", "|---|" + "---|" * len(methods)]
for cond, v in main.items():
    if cond == "counterfactual":
        continue
    lines.append(f"| {cond} | " + " | ".join(f"{f3(v['response'][m]['estimate'])} {ci(v['response'][m])}"
                                               for m in methods) + " |")
    for m in methods:
        r = v["response"][m]
        rows.append({"condition": cond, "method": m, "estimate": r["estimate"], "ci90_lo": r["ci90"][0],
                     "ci90_hi": r["ci90"][1], "ci95_lo": r["ci95"][0], "ci95_hi": r["ci95"][1]})
lines.append("")

lines += ["## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)", "",
          "| 대조 | " + " | ".join(NAME[m] for m in methods) + " |", "|---|" + "---|" * len(methods)]
ci_cond = summary["condition_intervals"]
lines.append("| scale 0.5 (scale 1 − scale 0.5) | " + " | ".join(
    f"{f3(ci_cond['scale_one_minus_half'][m]['estimate'])} {ci(ci_cond['scale_one_minus_half'][m])}" for m in methods) + " |")
lines.append("| placebo (판정용) | " + " | ".join(
    f"{f3(ci_cond['scale_one_minus_placebo'][m]['estimate'])} {ci(ci_cond['scale_one_minus_placebo'][m])}" for m in methods) + " |")
for label, chk in summary.get("auxiliary_control_checks", {}).items():
    d = chk["scale_one_minus_control"]
    lines.append(f"| {label} (보조, 평탄 {chk['flat']}) | " + " | ".join(f"{f3(d[m]['estimate'])} {ci(d[m])}" for m in methods) + " |")
lines.append("")

lines += ["## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)", "", "| 쌍 | 추정 | 95% 구간 |", "|---|---|---|"]
for pair, m in vi["order_margins"].items():
    flag = " **뒤집힘**" if pair in vi["reversed_pairs"] else ""
    lines.append(f"| {pair.replace('|', ' – ')} | {m['estimate']:+.4f} | {ci(m)}{flag} |")
lines.append("")

nc = summary["by_role"]["negative_control"]
lines += ["## negative control model response (scale 1, 95% 구간)", "", "| ranking | 추정 | 95% 구간 |", "|---|---|---|"]
for ranking, r in nc["actual-s1"]["response"].items():
    lines.append(f"| {ranking} | 측정 없음 (그 ranking에서 exposure인 k가 없음) | |" if r is None else f"| {ranking} | {r['estimate']:+.4f} | {ci(r)} |")
lines.append("")

sm = step7["facts"]["size_matching"]
lines += ["## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)", "", "| 종류 | 칸 수 | r 최소 | r 최대 |",
          "|---|---|---|---|"]
for kind, s in sm.get("by_kind", {"placebo": sm}).items():
    lines.append(f"| {kind} | {s['cells']} | {s['ratio_min']:.3f} | {s['ratio_max']:.1f} |")
lines.append("")

(dst / "summary.md").write_text("\n".join(lines))
with open(dst / "responses.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("\n".join(lines))
