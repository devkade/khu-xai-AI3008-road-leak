"""Tables for the watermark shape run report, read from out/<run>/ files and git.

    python reports/<run>/scripts/summarize.py <run> <cited run>
        -> reports/<run>/tables/summary.md, shapes.csv, pairs.csv, geometry.csv

Reads analysis/summary.json (its `watermark_shapes` block), analysis/verdict.json, models/gate.json, provenance/*.json,
the cited run's analysis/summary.json at its run branch (origin/run/<cited run>), and the git-ignored
analysis/shapes/cells.parquet that Step 8 leaves on cluster storage (model-free geometry per cell).
"""

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

run, cited = sys.argv[1], sys.argv[2]
REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "out" / run
DST = Path(__file__).resolve().parents[1] / "tables"
DST.mkdir(parents=True, exist_ok=True)
summary = json.loads((OUT / "analysis/summary.json").read_text())
verdict = json.loads((OUT / "analysis/verdict.json").read_text())
gate = json.loads((OUT / "models/gate.json").read_text())
ws = summary["watermark_shapes"]
SHAPES = ws["shapes"]
NAME = {"wm_guided_backprop": "GB 순서", "wm_grad_cam": "Grad-CAM 순서", "wm_integrated_gradients": "IG 순서",
        "wm_saliency": "Saliency 순서", "wm_lattice": "격자", "wm_rows": "위 줄부터", "wm_border_first": "테두리부터",
        "wm_interior_first": "안쪽부터", "wm_random": "무작위"}
METHOD = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "IG",
          "saliency": "Saliency"}


def iv(d, lo="low", hi="high"):
    return f"{d['estimate']:+.3f} [{d[lo]:+.3f}, {d[hi]:+.3f}]"


lines = [f"# {run}: 판정과 watermark shape 지표 (out/{run}/에서 생성)", ""]

# Main experiment: the verdict, and whether it repeats the cited run that trained the same models.
vi = verdict["verdict_inputs"]
lines += ["## 주 실험", "",
          f"- 판정: **{verdict['row']}행**. {verdict['reason']}",
          f"- response가 Holm 뒤 0보다 큰 method: {', '.join(METHOD[m] for m in verdict['positive_responses_after_holm'])}",
          (f"- 순서가 확실한 쌍 {len(summary['certain_pairs'])}개, 불확실 {len(summary['uncertain_pairs'])}개, "
           f"summary range k {vi['summary_range_ks'][0]}~{vi['summary_range_ks'][-1]}")]
cited_summary = json.loads(subprocess.run(
    ["git", "-C", str(REPO), "show", f"origin/run/{cited}:out/{cited}/analysis/summary.json"],
    check=True, capture_output=True, text=True).stdout)
drop = {"run", "lock_commit", "actual_manifest_sha256", "counterfactual_manifest_sha256", "figure_sha256",
        "watermark_shapes"}
same = {k: v for k, v in summary.items() if k not in drop} == {k: v for k, v in cited_summary.items() if k not in drop}
lines += [(f"- {cited}의 summary.json과 비교 (run 이름, 해시, watermark_shapes를 뺀 모든 값): "
           f"**{'완전히 같음' if same else '다름'}**"), ""]
lines += ["| method | ROAD 정답률 counterfactual | 기존 ROAD (scale 1) | response (scale 1) |", "|---|---|---|---|"]
main = summary["by_role"]["main"]
for m in summary["methods"]:
    if m == "random":
        continue
    lines.append(f"| {METHOD[m]} | {main['counterfactual']['road_accuracy'][m]['estimate']:.3f} | "
                 f"{main['actual-s1']['road_accuracy'][m]['estimate']:.3f} | "
                 f"{main['actual-s1']['response'][m]['estimate']:+.3f} |")
lines.append("")

lines += ["## gate", "", "| 역할 | 모델 수 | gate 최소 | gate 최대 |", "|---|---|---|---|"]
for role in ("main", "negative_control"):
    g = [m["gate"] for m in gate if m["role"] == role]
    lines.append(f"| {role} | {len(g)} | {min(g):.3f} | {max(g):.3f} |")
lines.append("")

# Control checks (docs/experiment.md 3.5).
c = ws["checks"]
lines += ["## watermark shape 통제 검사", "",
          f"- watermark 밖에서 지운 칸: {c['outside_erased']}",
          (f"- 같은 k에서 모양마다 지운 watermark 칸 수가 같음: {c['equal_inside_counts']} "
           f"({', '.join(f'k{k} {v[0]}' for k, v in c['inside_erased_by_k'].items())}, watermark {c['watermark_pixels']}칸)"),
          f"- 다시 센 지운 칸 수 = 점수 행의 n_erased: {c['recomputed_matches_scored']}", ""]

# Per shape: mean P(cat) over the shape k for each fill, responses and monotonicity, negative control.
pk = {}
for row in ws["shape_k"]:
    pk.setdefault((row["role"], row["ranking"]), []).append(row)
per, mono, nc = ws["main"]["per_shape"], ws["main"]["monotone"], ws["negative_control"]["by_shape"]
lines += [f"## 모양별 결과 (main 모델, k {ws['ks'][0]}~{ws['ks'][-1]} 평균, 95% 구간)", "",
          "| 모양 | P(cat) counterfactual | P(cat) 기존 ROAD | response scale 0.5 | response scale 1 | placebo response | 단조 |",
          "|---|---|---|---|---|---|---|"]
rows = []
for s in SHAPES:
    m = pk[("main", s)]
    p_cf = sum(r["p_counterfactual"] for r in m) / len(m)
    p_one = sum(r["p_actual-s1"] for r in m) / len(m)
    lines.append(f"| {NAME[s]} | {p_cf:.3f} | {p_one:.3f} | {iv(per[s]['response_half'])} | "
                 f"{iv(per[s]['response_one'])} | {iv(per[s]['leak_control_response'])} | {mono[s]['holds']} |")
    rows.append({"shape": s, "p_counterfactual": p_cf, "p_actual_s1": p_one,
                 **{f"{q}_{f}": per[s][q][f] for q in ("response_half", "response_one", "leak_control_response")
                    for f in ("estimate", "low", "high")},
                 "monotone": mono[s]["holds"],
                 **{f"nc_{q}_{f}": nc[s][q][f] for q in ("response_half", "response_one") for f in ("estimate", "low", "high")},
                 "nc_flat": nc[s]["flat"]})
lines.append("")
lines += [f"## negative control model (90% 구간, equivalence bound ±{ws['negative_control']['equivalence_bound']})", "",
          "| 모양 | response scale 0.5 | response scale 1 | 평탄 |", "|---|---|---|---|"]
for s in SHAPES:
    lines.append(f"| {NAME[s]} | {iv(nc[s]['response_half'])} | {iv(nc[s]['response_one'])} | {nc[s]['flat']} |")
lines.append("")

# Hypotheses.
h1, h2, h3 = ws["main"]["H1"], ws["main"]["H2"], ws["main"]["H3"]
it = ws["interpretation"]
lines += ["## 가설", "",
          (f"- H1 모양 효과: 36쌍 중 response 차이 Holm 기각 {h1['rejected']}쌍, counterfactual 차이 기각 "
           f"{h1['counterfactual_rejected']}쌍 → {'지지' if h1['supported'] else '지지 안 함'}"),
          (f"- H2 흩어짐 (격자·안쪽부터 − 위 줄부터·테두리부터, response): {iv(h2['pooled'])} → {h2['status']}; "
           f"scale 1 − 0.5: {iv(h2['dose_scale_one_minus_half'])}"),
          (f"- H3 테두리 (테두리부터 − 안쪽부터): P(cat) scale 1 {iv(h3['p_scale_one'])}, counterfactual "
           f"{iv(h3['counterfactual'])}, response {iv(h3['response'])} → {'지지' if h3['supported'] else '지지 안 함'}"),
          f"- 단조: {sum(v['holds'] for v in mono.values())}/{len(mono)} 모양",
          f"- negative control 평탄: {ws['negative_control']['all_flat']}",
          (f"- 해석표: `{it['label']}` (counterfactual 쌍 차이 {it['counterfactual_differs']}, response 쌍 차이 "
           f"{it['response_differs']}, leaked part로 돌릴 수 있음 {it['attribution_allowed']})"), ""]
lines += ["### H2 k별 (response 차이, 95% 구간)", "", "| k | 추정 [95% 구간] |", "|---|---|"]
lines += [f"| {k} | {iv(v)} |" for k, v in h2["by_k"].items()]
lines.append("")

# Pair differences pooled over k.
pairs = [p for p in ws["pair_differences"] if p["k"] == "pooled"]
lines += ["## 모양 쌍 차이 (k 평균, a − b, Holm 36쌍)", "",
          "| a | b | counterfactual 차이 | 기각 | response 차이 | 기각 |", "|---|---|---|---|---|---|"]
by = {(p["a"], p["b"], p["quantity"]): p for p in pairs}
for a, b in sorted({(p["a"], p["b"]) for p in pairs}, key=lambda t: (SHAPES.index(t[0]), SHAPES.index(t[1]))):
    cf, rs = by[(a, b, "counterfactual")], by[(a, b, "response")]
    lines.append(f"| {NAME[a]} | {NAME[b]} | {iv(cf)} | {'✓' if cf['holm_rejected'] else ''} | {iv(rs)} | "
                 f"{'✓' if rs['holm_rejected'] else ''} |")
lines.append("")

# Mechanism regression and the method shapes' ROAD score inside the watermark (auxiliary, not judged).
mech = ws["mechanism"]["pooled"]
lines += ["## 보조 분석 (판정에 쓰지 않음)", "",
          (f"- response를 되돌아온 몫과 이웃 중 watermark 비중에 회귀 (k 고정효과, {mech['cells']}칸): 되돌아온 몫 "
           f"{mech['restored']:+.3f}, 이웃 비중 {mech['wm_neighbour_share']:+.3f}, k 안 R² {mech['r2_within_k']:.3f}"), ""]
road = ws["main"]["road_inside_watermark"]
lines += ["### method 모양 4개의 watermark 안 ROAD 점수 (k 1~14 정답률 평균, 낮을수록 좋음)", "",
          "| 모양 | counterfactual | scale 0.5 | scale 1 |", "|---|---|---|---|"]
for s, v in road["scores"].items():
    lines.append(f"| {NAME[s]} | {v['counterfactual']['estimate']:.3f} | {v['actual-s0.5']['estimate']:.3f} | "
                 f"{v['actual-s1']['estimate']:.3f} |")
lines.append("")
for fill, order in road["order"].items():
    lines.append(f"- 순서 ({fill}, 좋은 것부터): {' < '.join(NAME[s] for s in order)}")
lines += ["", "| 쌍 | counterfactual 방향 | scale 0.5 order margin | scale 1 order margin |", "|---|---|---|---|"]
for pair, v in road["order_margins"].items():
    a, b = pair.split("|")
    lines.append(f"| {NAME[a]} – {NAME[b]} | {v['direction']:+d} | {iv(v['actual-s0.5'])} | {iv(v['actual-s1'])} |")
lines.append("")

# Wall time per Step from provenance.
lines += ["## 실행 시간 (provenance)", "", "| Step | 시작 (UTC) | 걸린 시간 |", "|---|---|---|"]
for f in sorted((OUT / "provenance").glob("*.json"), key=lambda p: json.loads(p.read_text())["started_at"]):
    p = json.loads(f.read_text())
    start, end = (datetime.fromisoformat(p[k]) for k in ("started_at", "finished_at"))
    lines.append(f"| {f.stem} | {start:%m-%d %H:%M} | {end - start} |")
lines.append("")

(DST / "summary.md").write_text("\n".join(lines), encoding="utf-8")
with open(DST / "shapes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(DST / "pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["k", "a", "b", "quantity", "estimate", "low", "high", "p", "holm_rejected"])
    w.writeheader()
    w.writerows(ws["pair_differences"])
print("\n".join(lines))

# Model-free geometry per shape (Step 8's cells.parquet, main models): what the erased cells touch.
cells = pd.read_parquet(OUT / "analysis/shapes/cells.parquet")
cells = cells[cells["model_role"] == "main"]
geo = (cells.groupby("ranking")[["restored", "wm_neighbour_share", "border"]].mean().reindex(SHAPES))
# The room left for a response: the k-mean response at scale 1 over the k-mean 1 - P(cat) without a leaked part.
by_shape = {r["shape"]: r for r in rows}
geo["response_over_room"] = [by_shape[s]["response_one_estimate"] / (1 - by_shape[s]["p_counterfactual"]) for s in SHAPES]
geo = geo.rename(index=NAME).round(3)
geo.to_csv(DST / "geometry.csv")
geo_lines = ["## 모양별 기하 (되돌아온 몫과 이웃 비중은 모델 없이, main 모델의 map, k 1~14 평균)", "",
             "- 되돌아온 몫: 지운 watermark 칸에서 leaked part를 watermark 신호 방향으로 투영한 길이 ÷ 신호 길이",
             "- 이웃 중 watermark 비중: 지운 watermark 칸의 8-이웃 중 지우지 않은 칸 가운데 watermark 칸의 비율",
             "- 여유 대비 response: response(scale 1) ÷ (1 − counterfactual P(cat)), 둘 다 k 평균",
             "", "| 모양 | 되돌아온 몫 | 이웃 중 watermark 비중 | 지운 테두리 칸 | 여유 대비 response |",
             "|---|---|---|---|---|"]
geo_lines += [f"| {name} | {r.restored:.3f} | {r.wm_neighbour_share:.3f} | {r.border:.1f} | {r.response_over_room:.2f} |"
              for name, r in geo.iterrows()]
with open(DST / "summary.md", "a", encoding="utf-8") as fh:
    fh.write("\n" + "\n".join(geo_lines) + "\n")
print("\n".join(geo_lines))
