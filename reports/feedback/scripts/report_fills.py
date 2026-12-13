"""Markdown tables for reports/feedback/README.md (experiment A), from the files analyze_fills.py wrote.

    uv run python reports/feedback/scripts/report_fills.py > reports/feedback/tables/fills_report.md

Reads reports/feedback/tables/<run>/{fills_methods.csv, fills_pairs.csv, fills_summary.json}. Every number in the
README's experiment A section comes from this output.
"""

from __future__ import annotations

import ast
import collections
import json
from pathlib import Path

import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "tables"
RUNS = ("ext-alpha03", "ext-checker2")
RANGES = {"summary": "평균 범위", "paper": "논문 눈금 10~90"}
FILLS = {"nli": "NLI σ0.01", "nli_s0.1": "NLI σ0.1", "blur": "흐림", "biharmonic": "biharmonic",
         "image_mean": "사진 평균", "zero": "검정", "dataset_mean": "데이터셋 평균"}
UNITS = {"pixel": "픽셀", "patch2": "2×2", "patch4": "4×4", "patch8": "8×8", "slic": "SLIC"}
SHORT = {"guided_backprop": "GB", "grad_cam": "GC", "integrated_gradients": "IG", "saliency": "Sal"}


def table(frame: pd.DataFrame, fmt) -> str:
    head = "| 채움 | " + " | ".join(UNITS.values()) + " |"
    rule = "|---|" + "---|" * len(UNITS)
    rows = [f"| {FILLS[f]} | " + " | ".join(fmt(frame.loc[f, u]) for u in UNITS) + " |" for f in FILLS]
    return "\n".join([head, rule, *rows])


def report(run: str) -> list[str]:
    methods = pd.read_csv(TABLES / run / "fills_methods.csv")
    pairs = pd.read_csv(TABLES / run / "fills_pairs.csv")
    summary = json.loads((TABLES / run / "fills_summary.json").read_text())
    ci = methods["leak_ci"].map(ast.literal_eval)
    methods = methods.assign(above=ci.map(lambda c: c[0] > 0), below=ci.map(lambda c: c[1] < 0))
    out = [f"## {run}", "", f"parquet 파일 {summary['files']}개. 범위의 k: {summary['ranges']}", ""]
    for rng, name in RANGES.items():
        m = methods[(methods["range"] == rng) & (methods["method"] != "random")]
        g = m.groupby(["fill", "unit"])
        leak, above, below = g["leak"].mean(), g["above"].sum(), g["below"].sum()
        out += [f"### {name}", "", "번진 양 (4방법 평균, 고양이 확률 차). 괄호는 95% 구간이 0보다 큰 방법 수 / 작은 방법 수",
                "", table(pd.DataFrame({"v": leak, "a": above, "b": below}).apply(tuple, axis=1).unstack(),
                          lambda t: f"{t[0]:+.3f} ({int(t[1])}/{int(t[2])})"), ""]
        p = pairs[pairs["range"] == rng].groupby(["fill", "unit"])
        cr = pd.DataFrame({"c": p["certain"].sum(), "r": p["reversed"].sum()}).apply(tuple, axis=1).unstack()
        out += ["순서가 확실한 쌍 / 그 가운데 뒤집힌 쌍 (6쌍 중)", "", table(cr, lambda t: f"{t[0]}/{t[1]}"), ""]
        r = methods[(methods["range"] == rng) & (methods["method"] == "random")]
        acc = r.pivot_table(index="fill", columns="unit", values="score_counterfactual")
        out += ["random ranking의 counterfactual 정답률", "", table(acc, lambda v: f"{v:.3f}"), ""]
        out += ["채움 사이 Kendall τ (actual 쪽 4방법 순서, 21쌍)와 순서 종류 (지운 뒤 정답률이 낮은 방법부터)", "",
                "| 단위 | 최소 τ | τ<1인 쌍 | 순서 (채움 수) |", "|---|---|---|---|"]
        for u, uname in UNITS.items():
            taus = summary["kendall_tau_actual"][f"{rng}|{u}"]
            orders = collections.Counter(
                " > ".join(SHORT[k] for k in sorted(SHORT, key=lambda k: summary["cells"][f"{rng}|{u}|{f}"]
                                                    ["methods"][k]["score_actual"]))
                for f in FILLS)
            kinds = ", ".join(f"{o} ({n})" for o, n in orders.most_common())
            out.append(f"| {uname} | {min(taus.values()):+.2f} | {sum(t < 1 for t in taus.values())}/{len(taus)} "
                       f"| {kinds} |")
        out.append("")
    return out


if __name__ == "__main__":
    lines = ["# 실험 A 표 (report_fills.py가 만듦, 손으로 고치지 않음)", ""]
    for run in RUNS:
        lines += report(run)
    print("\n".join(lines))
