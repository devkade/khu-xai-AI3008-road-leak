"""Overview figures of the watermark layout / alpha report, read only from reports/watermark-layout/tables/.

    uv run python reports/watermark-layout/scripts/visual_summary.py [--out DIR] [--only 0_summary,6_trend_alpha]

Writes PNGs into reports/watermark-layout/figures/ (or DIR). Every number is read from tables/<run>/*.json
(summary, verdict, gate, step2, t1t2, t3) and the example photos from tables/example_fills/<run>.npz
(made by example_fills_data.py on Moana). Nothing is typed by hand.

0_summary           one page: response per method and condition, with reversed pairs and the verdict row
5_trend_layout      response and Grad-CAM - IG against the piece size (95% intervals)
6_trend_alpha       response and Grad-CAM - IG against alpha (95% intervals)
7_rank_slope        method ranking by ROAD accuracy: counterfactual imputation -> existing ROAD, one panel per condition
8_verdict_grid      condition x check grid (gate, Step 2, verdict row, reversed pairs, ladder)
9_ladder_scores     ladder rung scores per condition: no fill, counterfactual, existing ROAD
10_examples_layout  one photo through the four layouts (clean, shortcut image, erased pixels, fills)
11_examples_alpha   the same photo for alpha 0.1, 0.2, 0.3
12_wm_inside        share of the erased pixels that lie inside the watermark, per method and k, for each alpha
                    (tables/wm_precision/<run>.json, made by wm_precision.py on Moana)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
SHORT = {"guided_backprop": "GB", "grad_cam": "GC", "integrated_gradients": "IG", "saliency": "Sal"}
NAME = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients",
        "saliency": "Saliency"}
COLOR = {"guided_backprop": "#2ca02c", "grad_cam": "#d62728", "integrated_gradients": "#1f77b4", "saliency": "#ff7f0e"}
# (run, short label), in the order the figures use them
ALPHAS = (("ext-alpha005", 0.05), ("ext-alpha01", 0.1), ("ext-alpha02", 0.2), ("ext-alpha03", 0.3), ("run-002", 0.5))
LAYOUTS = (("ext-alpha03", "12×12 ×1"), ("wl-corners", "6×6 ×4"), ("wl-grid", "3×3 ×16"), ("wl-dots", "1×1 ×144"))
ROWS = (  # the rows of the one-page figure and the verdict grid: group, run, label
    ("12×12 한 덩어리, α를 바꿈", "run-002", "α 0.5 (주 조건)"),
    ("12×12 한 덩어리, α를 바꿈", "ext-alpha03", "α 0.3 (기준)"),
    ("12×12 한 덩어리, α를 바꿈", "ext-alpha02", "α 0.2"),
    ("12×12 한 덩어리, α를 바꿈", "ext-alpha01", "α 0.1"),
    ("12×12 한 덩어리, α를 바꿈", "ext-alpha005", "α 0.05"),
    ("α 0.3, 쪼갠 배치", "wl-corners", "가. 6×6 ×4"),
    ("α 0.3, 쪼갠 배치", "wl-grid", "나. 3×3 ×16"),
    ("α 0.3, 쪼갠 배치", "wl-dots", "다. 1×1 ×144"),
)
LADDER = ("ladder_100", "ladder_75", "ladder_50", "ladder_25", "ladder_chance")
VERDICT_ROW = {0: "판정 불가", 1: "순서 바뀜\n원인 leaked part", 2: "순서 바뀜", 3: "response 없음", 4: "response 있음\n순서 유지",
               5: "판정 불가"}
DPI = 110
READING = {  # one line under each figure, here once so the exp report and the run reports say the same thing
    "0_summary": "한 줄이 한 조건입니다. 칸이 진할수록 ROAD의 채움이 shortcut을 더 되살렸다는 뜻이고, 옅으면 되살리지 않았습니다. 뒤집힌 쌍 칸이 빨가면 순위가 뒤집힌 조건입니다.",
    "5_trend_layout": "왼쪽: 조각이 작아질수록(오른쪽) 선이 0으로 내려가면 되살림이 사라진 것입니다. 오른쪽: 0보다 아래면 IG가 Grad-CAM보다 더 되살립니다. 세로선은 95% 구간입니다.",
    "6_trend_alpha": "왼쪽: α가 작을수록(왼쪽) 선이 0으로 내려가면 되살림이 줄어든 것입니다. 오른쪽: 0보다 아래면 IG가 Grad-CAM보다 더 되살립니다. 세로선은 95% 구간이고, 모델 수가 달라(α 0.05·0.1·0.2는 4개, 0.3·0.5는 12개) 구간 폭은 직접 비교하지 않습니다.",
    "7_rank_slope": "선이 엇갈리면 두 채움에서 method 순위가 바뀐 것입니다. 제목의 뒤집힘은 순서가 확실한 쌍 중 Holm 보정을 통과한 것만 센 값이라, 선이 엇갈려도 0일 수 있습니다.",
    "8_verdict_grid": "초록은 문제 없음, 빨강은 미달·뒤집힘·위반, 노랑은 판정 불가·둔감, 회색은 해당 없음입니다.",
    "9_ladder_scores": "정답이 있는 사다리입니다. 왼쪽(많이 지움)일수록 점수가 낮아야 하고, 빨간 선(기존 ROAD)이 파란 선·검은 점선(누출 없는 기준)과 벌어질수록 ROAD가 shortcut에 속은 것입니다. 선이 겹치면 누출이 없는 것입니다.",
    "10_examples_layout": "왼쪽부터 원본, shortcut을 입힌 사진, 설명 방법이 지운 칸(검정), 그 칸을 NLI로 채운 결과 두 가지입니다. actual(기존 ROAD)에서 자홍이 counterfactual(누출 없음)보다 진하게 되살아 있으면 누출입니다. 기준 12×12 줄은 같은 모델 가중치로 돌린 t3-alpha03 run에서 만들었습니다.",
    "12_wm_inside": "높을수록 설명 방법이 지운 칸이 watermark 안에 몰려 있고, 1 − 값이 watermark 밖 픽셀의 비율입니다. 점선(무작위로 고르면 144/1024)보다 위면 watermark를 골라 지운 것입니다. main 모델 4개, 사진 1000장 평균입니다.",
    "11_examples_alpha": "왼쪽부터 원본, shortcut을 입힌 사진, 설명 방법이 지운 칸(검정), 그 칸을 NLI로 채운 결과 두 가지(counterfactual = 누출 없음, actual = 기존 ROAD)입니다. α가 작을수록 입힌 색 자체가 옅습니다. α 0.3 줄은 같은 모델 가중치로 돌린 t3-alpha03 run에서 만들었습니다.",
}


def load(run: str, name: str):
    path = TABLES / run / name
    return json.loads(path.read_text()) if path.exists() else None


def pair_name(pair: str) -> str:
    return "–".join(SHORT[m] for m in pair.split("|"))


def response(run: str, method: str, scale: str = "actual-s1") -> tuple[float, float, float]:
    r = load(run, "summary.json")["by_role"]["main"][scale]["response"][method]
    return r["estimate"], r["ci95"][0], r["ci95"][1]


def gc_minus_ig(run: str) -> tuple[float, float, float]:
    diff = load(run, "summary.json")["differential_at_scale_one"]["integrated_gradients|grad_cam"]  # IG - GC
    return -diff["estimate"], -diff["ci95"][1], -diff["ci95"][0]


def reversed_counts(run: str) -> tuple[int, int | None, list[str]]:
    """(reversed pairs on the summary range, on the paper grid or None, their names)."""
    vi = load(run, "summary.json")["verdict_input"]
    t1t2 = load(run, "t1t2.json")
    paper = len(t1t2["t2"]["reversed_pairs"]) if t1t2 and t1t2.get("t2") else None
    return len(vi["reversed_pairs"]), paper, [pair_name(p) for p in vi["reversed_pairs"]]


def accuracy(run: str, condition: str) -> dict[str, float]:
    return {m: v["estimate"] for m, v in load(run, "summary.json")["by_role"]["main"][condition]["road_accuracy"].items()}


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


# 0. one page ------------------------------------------------------------------------------------------------------
def fig_summary(out: Path) -> None:
    cols = ["response\nGuided Backprop", "response\nGrad-CAM", "response\nIG", "response\nSaliency"]
    extra = ["뒤집힌 쌍\n(평균 범위)", "판정 행"]
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    cmap = plt.get_cmap("Reds")
    y = 1.0
    ys = []
    last_group = None
    for group, run, label in ROWS:
        if group != last_group:
            if last_group is not None:
                y += 0.4
            ax.text(-2.15, y + 0.2, group, fontsize=10, fontweight="bold", va="center")
            y += 0.6
            last_group = group
        ys.append((y, run, label))
        y += 1
    for y, run, label in ys:
        ax.text(-0.55, y + 0.5, label, ha="right", va="center", fontsize=10)
        for j, m in enumerate(METHODS):
            est = response(run, m)[0]
            ax.add_patch(Rectangle((j, y), 0.96, 0.92, color=cmap(min(max(est, 0) / 0.7, 1.0)), lw=0))
            ax.text(j + 0.48, y + 0.46, f"{est:+.2f}", ha="center", va="center", fontsize=10,
                    color="white" if est > 0.42 else "black")
        n_rev, _, names = reversed_counts(run)
        row = load(run, "verdict.json")["row"]
        ax.add_patch(Rectangle((4.15, y), 0.96, 0.92, color="#d62728" if n_rev else "#e8e8e8", lw=0))
        ax.text(4.63, y + 0.46, f"{n_rev}쌍" + (f"\n{', '.join(names)}" if names else ""), ha="center", va="center", fontsize=8.5,
                color="white" if n_rev else "black")
        ax.add_patch(Rectangle((5.25, y), 0.96, 0.92, color={4: "#cfe3f5", 2: "#f6c8c8"}.get(row, "#f3e6b3"), lw=0))
        ax.text(5.73, y + 0.46, f"{row}행", ha="center", va="center", fontsize=10)
    for j, name in enumerate(cols):
        ax.text(j + 0.48, 0.5, name, ha="center", va="bottom", fontsize=9)
    for j, name in zip((4.63, 5.73), extra, strict=True):
        ax.text(j, 0.5, name, ha="center", va="bottom", fontsize=9)
    ax.set_xlim(-2.2, 6.3)
    ax.set_ylim(y + 1.1, -0.5)
    ax.axis("off")
    fig.suptitle("한 장 요약: 쪼개거나 α를 낮추면 Grad-CAM의 response가 가장 먼저 줄고, 순위가 뒤집힌 것은 α 0.3·0.2의 Grad-CAM 쌍뿐이다",
                 fontsize=11.5, x=0.5, y=0.99)
    fig.text(0.5, 0.045, "칸의 숫자 = response(정답 확률 변화, actual imputation − counterfactual imputation, main 모델 평균). 진할수록 ROAD의 채움이 shortcut을 많이 되살림.\n"
             "뒤집힌 쌍 = 순서가 확실한 쌍 중 기존 ROAD가 순서를 거꾸로 만든 쌍(평균 범위). 판정 행: 2 = 순서 바뀜, 4 = response는 있으나 순서 유지, 0 = 판정 불가(순서가 확실한 쌍 5개 < 6).",
             ha="center", va="top", fontsize=8.5, color="#444444")
    save(fig, out, "0_summary")


# 5, 6. trends -----------------------------------------------------------------------------------------------------
def trend(out: Path, name: str, runs: tuple[tuple[str, object], ...], xlabel: str, numeric: bool) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    xs = [float(label) if numeric else i for i, (_, label) in enumerate(runs)]
    shift = 0.012 if numeric else 0.07
    for k, m in enumerate(METHODS):
        est, lo, hi = zip(*(response(run, m) for run, _ in runs), strict=True)
        x = [v + (k - 1.5) * shift for v in xs]
        ax.errorbar(x, est, yerr=[np.subtract(est, lo), np.subtract(hi, est)], fmt="o-", color=COLOR[m], capsize=3, ms=5, lw=1.5, label=NAME[m])
    est, lo, hi = zip(*(gc_minus_ig(run) for run, _ in runs), strict=True)
    ax2.errorbar(xs, est, yerr=[np.subtract(est, lo), np.subtract(hi, est)], fmt="o-", color="k", capsize=4, lw=1.5)
    for a in (ax, ax2):
        a.axhline(0, color="0.5", lw=0.8)
        a.set_xticks(xs, [f"{label}" for _, label in runs])
        a.set_xlabel(xlabel)
        a.grid(axis="y", alpha=0.25)
        if numeric:
            a.set_xlim(min(xs) - 0.05, max(xs) + 0.05)
    ax.set_ylabel("response (95% 구간)")
    ax.set_title("누출 효과: actual − counterfactual 정답 확률", fontsize=10)
    ax.legend(fontsize=8)
    ax2.set_ylabel("GC − IG (95% 구간)")
    ax2.set_title("Grad-CAM − IG: 0 아래면 IG가 더 되살림", fontsize=10)
    fig.tight_layout()
    save(fig, out, name)


# 7. rank slopes ---------------------------------------------------------------------------------------------------
def fig_rank_slope(out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.4))
    runs = [(run, label) for _, run, label in ROWS]
    for ax, (run, label) in zip(axes.flat, runs, strict=False):
        accs = [accuracy(run, "counterfactual"), accuracy(run, "actual-s1")]
        ranks = [{m: sorted(a, key=a.get).index(m) + 1 for m in METHODS} for a in accs]
        for m in METHODS:
            ax.plot([0, 1], [ranks[0][m], ranks[1][m]], "o-", color=COLOR[m], lw=2.2, ms=6)
            ax.text(-0.08, ranks[0][m], SHORT[m], ha="right", va="center", fontsize=9, color=COLOR[m])
            ax.text(1.08, ranks[1][m], SHORT[m], ha="left", va="center", fontsize=9, color=COLOR[m])
        n_rev, _, names = reversed_counts(run)
        ax.set_title(f"{label}\n뒤집힘 {n_rev}쌍" + (f" ({', '.join(names)})" if names else ""), fontsize=9.5,
                     color="#d62728" if n_rev else "black")
        ax.set_xticks([0, 1], ["채움 없는 기준\n(counterfactual)", "기존 ROAD\n(actual)"], fontsize=8)
        ax.set_yticks([1, 2, 3, 4], ["1위", "2위", "3위", "4위"], fontsize=8)
        ax.set_ylim(4.5, 0.5)
        ax.set_xlim(-0.5, 1.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    legend_ax.text(0, 0.9, "읽는 법", fontsize=10, fontweight="bold", va="top")
    legend_ax.text(0, 0.78, "ROAD 정답률이 낮을수록 좋은 method(1위).\n왼쪽 = 누출 없는 채움의 순위,\n오른쪽 = 기존 ROAD의 순위.\n선이 엇갈리면 순위가 바뀐 것.\n"
                   "제목의 뒤집힘은 순서가 확실한 쌍 중\nHolm 보정을 통과한 것만 센 값이라\n선이 엇갈려도 0일 수 있음.", fontsize=8.5, va="top")
    fig.tight_layout()
    save(fig, out, "7_rank_slope")


# 8. verdict grid --------------------------------------------------------------------------------------------------
def fig_verdict_grid(out: Path) -> None:
    heads = ["gate\n(main 최소)", "Step 2\n노출 k 수", "판정 행", "뒤집힌 쌍\n평균 범위", "뒤집힌 쌍\n논문 눈금", "사다리\n위반", "사다리\n둔감 쌍"]
    green, red, grey, yellow, blue = "#cfe9cf", "#f6c8c8", "#ececec", "#f3e6b3", "#cfe3f5"
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for j, h in enumerate(heads):
        ax.text(j + 0.48, -0.15, h, ha="center", va="bottom", fontsize=9)
    for i, (_, run, label) in enumerate(ROWS):
        ax.text(-0.1, i + 0.5, label, ha="right", va="center", fontsize=10)
        gate = load(run, "gate.json")
        g_min = min(m["gate"] for m in gate if m["role"] == "main")
        s2 = load(run, "step2.json")
        row = load(run, "verdict.json")["row"]
        n_sum, n_paper, _ = reversed_counts(run)
        t3 = load(run, "t3.json")
        if t3:
            viol = sum(len(t3["by_grid"][g]["verdict"]["violation_pairs"]) for g in ("summary_range", "paper"))
            insens = len(t3["by_grid"]["summary_range"]["verdict"]["insensitive_pairs"])
        cells = [
            (f"{g_min:.3f}", green if g_min >= 0.8 else red),
            ((f"{s2['shortcut_first_k_count']}" + ("" if s2["criterion_met"] else "\n미달, 면제")), green if s2["criterion_met"] else red) if s2 else ("-", grey),
            (f"{row}행\n{VERDICT_ROW[row]}", {4: blue, 2: red}.get(row, yellow)),
            (f"{n_sum}", red if n_sum else green),
            ((f"{n_paper}", red if n_paper else green) if n_paper is not None else ("-", grey)),
            ((f"{viol}", red if viol else green) if t3 else ("사다리 없음", grey)),
            ((f"{insens}", yellow if insens else green) if t3 else ("-", grey)),
        ]
        for j, (text, color) in enumerate(cells):
            ax.add_patch(Rectangle((j, i), 0.96, 0.92, color=color, lw=0))
            ax.text(j + 0.48, i + 0.46, text, ha="center", va="center", fontsize=8 if "\n" in text and len(text) > 8 else 9)
    ax.set_xlim(-2.4, len(heads))
    ax.set_ylim(len(ROWS) + 0.1, -1)
    ax.axis("off")
    ax.set_title("조건별 확인 항목 한눈에 (초록 = 문제 없음, 빨강 = 미달·뒤집힘·위반, 노랑 = 판정 불가·둔감, 회색 = 해당 없음)", fontsize=10)
    save(fig, out, "8_verdict_grid")


# 9. ladder scores -------------------------------------------------------------------------------------------------
def fig_ladder(out: Path) -> None:
    runs = [(run, label) for _, run, label in ROWS if load(run, "t3.json")]
    fig, axes = plt.subplots(2, len(runs), figsize=(2.9 * len(runs), 6.2), sharey=True)
    x = np.arange(len(LADDER))
    for col, (run, label) in enumerate(runs):
        t3 = load(run, "t3.json")
        for row, (grid, grid_label) in enumerate((("summary_range", "평균 범위"), ("paper", "논문 눈금"))):
            ax = axes[row][col]
            scores = t3["by_grid"][grid]["scores"]["main"]
            for key, text, style in (("nofill", "채움 없는 기준", "k--"), ("counterfactual", "counterfactual 채움", "o-b"), ("actual_one", "기존 ROAD(actual)", "o-r")):
                ax.plot(x, [scores[key][r] for r in LADDER], style, ms=4, lw=1.6, label=text)
            ax.set_xticks(x, ["100", "75", "50", "25", "chance"], fontsize=8)
            ax.set_title(f"{label}\n{grid_label}", fontsize=9)
            ax.grid(alpha=0.25)
            if col == 0:
                ax.set_ylabel("ROAD 정답률 (main 평균)")
    axes[0][0].legend(fontsize=7)
    fig.supxlabel("사다리 단계 (지운 watermark 칸 비율, 왼쪽일수록 많이 지움)", fontsize=9)
    fig.tight_layout()
    save(fig, out, "9_ladder_scores")


# 10, 11. example strips -------------------------------------------------------------------------------------------
def fig_examples(out: Path, name: str, runs: tuple[tuple[str, str], ...]) -> None:
    data = {}
    for run, _ in runs:
        path = TABLES / "example_fills" / f"{run}.npz"
        if not path.exists():
            print(f"skip {name}: missing {path}")
            return
        data[run] = np.load(path)
    heads = ["원본 사진", "shortcut을 입힌 사진", "Grad-CAM이 지움(검정)", "GC 채움: counterfactual", "GC 채움: actual(기존 ROAD)",
             "IG가 지움(검정)", "IG 채움: counterfactual", "IG 채움: actual(기존 ROAD)"]
    fig, axes = plt.subplots(len(runs), len(heads), figsize=(2.0 * len(heads), 2.15 * len(runs) + 0.5))
    show = lambda a: np.clip(np.transpose(a, (1, 2, 0)), 0, 1)
    for i, (run, label) in enumerate(runs):
        d = data[run]
        images = [d["clean"], d["shortcut"], d["grad_cam_erased"], d["grad_cam_counterfactual"], d["grad_cam_actual"],
                  d["integrated_gradients_erased"], d["integrated_gradients_counterfactual"], d["integrated_gradients_actual"]]
        for j, img in enumerate(images):
            ax = axes[i][j]
            ax.imshow(show(img), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(heads[j], fontsize=8.5)
            if j == 0:
                ax.set_ylabel(label, fontsize=10)
    photo = int(data[runs[0][0]]["photo_id"])
    fig.suptitle(f"같은 사진(test {photo})에서 지운 칸 k=10%를 NLI로 채운 결과 (main-000, noise seed 2)", fontsize=10.5)
    fig.tight_layout()
    save(fig, out, name)


# 12. share of erased pixels inside the watermark --------------------------------------------------------------------
def fig_wm_inside(out: Path) -> None:
    runs = [(run, f"α {alpha}") for run, alpha in reversed(ALPHAS)]
    data = {run: json.loads((TABLES / "wm_precision" / f"{run}.json").read_text()) for run, _ in runs}
    fig, axes = plt.subplots(1, len(runs), figsize=(3.3 * len(runs), 3.6), sharey=True)
    for ax, (run, label) in zip(axes, runs, strict=True):
        d = data[run]
        ks = [int(k) for k in d["ks"]]
        for m in METHODS:
            ax.plot(ks, [d["inside"][m][str(k)] for k in ks], "o-", color=COLOR[m], ms=3.5, lw=1.6, label=NAME[m])
        ax.axhline(d["watermark_pixels"] / 1024, color="0.4", ls="--", lw=1, label="무작위로 고르면")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 50], ["1", "3", "10", "30", "50"])
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("지운 픽셀 비율 k (%)")
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("지운 픽셀 중 watermark 안의 비율")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, out, "12_wm_inside")


FIGURES = {
    "0_summary": fig_summary,
    "5_trend_layout": lambda out: trend(out, "5_trend_layout", LAYOUTS, "watermark 배치 (조각 크기 × 개수, α 0.3)", False),
    "6_trend_alpha": lambda out: trend(out, "6_trend_alpha", ALPHAS, "α (12×12 한 덩어리)", True),
    "7_rank_slope": fig_rank_slope,
    "8_verdict_grid": fig_verdict_grid,
    "9_ladder_scores": fig_ladder,
    "12_wm_inside": fig_wm_inside,
    "10_examples_layout": lambda out: fig_examples(out, "10_examples_layout", (("ext-alpha03", "기준 12×12"), ("wl-corners", "가. 6×6 ×4"),
                                                                                  ("wl-grid", "나. 3×3 ×16"), ("wl-dots", "다. 1×1 ×144"))),
    "11_examples_alpha": lambda out: fig_examples(out, "11_examples_alpha", (("ext-alpha005", "α 0.05"), ("ext-alpha01", "α 0.1"),
                                                                              ("ext-alpha02", "α 0.2"),
                                                                              ("ext-alpha03", "α 0.3"))),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--only", help="comma-separated figure names (default: all)")
    args = parser.parse_args()
    for name, draw in FIGURES.items():
        if not args.only or name in args.only.split(","):
            draw(args.out)


if __name__ == "__main__":
    main()
