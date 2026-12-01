"""Figures and README tables for a T3 ladder run (t3-alpha03, t3-checker2), from the committed result file only.

    python reports/t3/scripts/make_figures.py            -> reports/t3/figures/*.png
    python reports/t3/scripts/make_figures.py --tables   -> print the README tables (Markdown)

Inputs: reports/t3/results.json (from t3_analyze.py) and reports/t3/criteria.md (the predictions locked before Step 7).
The same file sits on both run branches; the run is read from results.json. After the figures it checks that README.md
contains every table row computed from those inputs, so a README that disagrees with the result file stops the script.

1_verdict            reading per k grid (paper grid is the representative one) and the status of each neighbouring pair
2_ladder_scores      ROAD score per ladder step, existing ROAD vs counterfactual fill vs no-fill reference, ceiling/floor marked
3_pair_differences   difference per neighbouring pair with the +-0.03 band and the no-fill reference
4_prediction         prediction locked before Step 7 vs the reading that came out
"""

import json
import re
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
RES = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
RUN = RES["run"]
BOUND = RES["bound"]
GRIDS = ["paper", "summary_range"]
GRID_KO = {"paper": "논문 눈금", "summary_range": "평균 범위"}
GRID_EN = {"paper": "paper grid (representative)", "summary_range": "mean range"}
STEPS = ["ladder_100", "ladder_75", "ladder_50", "ladder_25", "ladder_chance"]
STEP_SHORT = [s.removeprefix("ladder_") for s in STEPS]
PAIRS = [f"{a}|{b}" for a, b in pairwise(STEPS)]
PAIR_SHORT = {p: "–".join(s.removeprefix("ladder_") for s in p.split("|")) for p in PAIRS}
CEIL, FLOOR = 0.95, 0.05  # figure convention for "score stuck at the end"; not a value from the result file
STYLE = {  # reading -> (background, foreground)
    "보존": ("#e5f4ec", "#1f7a4d"),
    "둔감": ("#fff1db", "#a15c00"),
    "위반": ("#fde8e7", "#b3261e"),
    "판정 불가": ("#eceff3", "#6b7280"),
}
EN = {"보존": "preserved", "둔감": "insensitive", "위반": "violated", "판정 불가": "undetermined"}


def sg(v, digits=3):
    if round(v, digits) == 0:
        return f"{0:.{digits}f}"
    return ("+" if v > 0 else "−") + f"{abs(v):.{digits}f}"


def ci(c):
    return f"[{sg(c[0])}, {sg(c[1])}]"


def grid(g):
    return RES["by_grid"][g]


def main_pairs(g, fill):
    return grid(g)["pairs"]["main"][fill]


def scores(g, fill):
    return grid(g)["scores"]["main"][fill]


def reading(g):
    return grid(g)["verdict"]["reading"]


def pair_status(g, pair):
    v = grid(g)["verdict"]
    if pair in v["violation_pairs"]:
        return "위반"
    if pair in v["insensitive_pairs"]:
        return "둔감"
    return "보존" if main_pairs(g, "actual_one")[pair]["ci95"][1] < 0 else "판정 불가"


def prediction():
    """Predicted reading per grid, from this run's line of section 4 of criteria.md (locked before Step 7)."""
    text = (HERE / "criteria.md").read_text(encoding="utf-8")
    sec = text.split("## 4. 예측")[1].split("\n## ")[0]
    line = next(ln for ln in sec.splitlines() if ln.startswith(f"- **{RUN}**"))
    both = re.search(r"두 격자 모두 \*\*(.+?)\*\*", line)
    if both:
        return {"paper": both.group(1), "summary_range": both.group(1)}
    return {
        "summary_range": re.search(r"평균 범위에서 \*\*(.+?)\*\*", line).group(1),
        "paper": re.search(r"논문 눈금에서 \*\*(.+?)\*\*", line).group(1),
    }


def pinned(g, step):
    v = scores(g, "actual_one")[step]
    return "천장" if v >= CEIL else "바닥" if v <= FLOOR else ""


# ---------------------------------------------------------------------------------------------------- README tables
def table_verdict():
    pred = prediction()
    rows = ["| k 격자 | 예측 (결과 전) | 판정 | 위반 쌍 | 둔감 쌍 | 양성 대조 (두 채움 모두 단조) | 예측 |", "|---|---|---|---|---|---|---|"]
    for g in GRIDS:
        v = grid(g)["verdict"]
        viol = ", ".join(PAIR_SHORT[p] for p in v["violation_pairs"]) or "없음"
        insens = ", ".join(PAIR_SHORT[p] for p in v["insensitive_pairs"]) or "없음"
        mono = all(all(v["positive_control"][f].values()) for f in ("counterfactual", "nofill"))
        rows.append(
            f"| {GRID_KO[g]} | {pred[g]} | {reading(g)} | {viol} | {insens} | {'예' if mono else '아니오'} | "
            f"{'맞음' if pred[g] == reading(g) else '틀림'} |"
        )
    return rows


def table_scores():
    rows = ["| k 격자 | 단계 | 기존 ROAD | 번짐 없는 채움 | 채움 없는 기준 |", "|---|---|---|---|---|"]
    for g in GRIDS:
        for s in STEPS:
            mark = pinned(g, s)
            a = f"{scores(g, 'actual_one')[s]:.3f}" + (f" ({mark})" if mark else "")
            rows.append(
                f"| {GRID_KO[g]} | `{s}` | {a} | {scores(g, 'counterfactual')[s]:.3f} | {scores(g, 'nofill')[s]:.3f} |"
            )
    return rows


def table_pairs():
    rows = [
        "| k 격자 | 쌍 | 기존 ROAD 차이 [90%] | 기존 ROAD 차이 [95%] | 채움 없는 기준 [95%] | 쌍 판정 |",
        "|---|---|---|---|---|---|",
    ]
    for g in GRIDS:
        for p in PAIRS:
            a = main_pairs(g, "actual_one")[p]
            b = main_pairs(g, "nofill")[p]
            rows.append(
                f"| {GRID_KO[g]} | `{PAIR_SHORT[p]}` | {sg(a['estimate'])} {ci(a['ci90'])} | {sg(a['estimate'])} {ci(a['ci95'])} | "
                f"{sg(b['estimate'])} {ci(b['ci95'])} | {pair_status(g, p)} |"
            )
    return rows


def table_control():
    rows = ["| k 격자 | 대조 모델: 기존 ROAD 쌍 차이 | 네 채움 모두에서 절댓값 최대 |", "|---|---|---|"]
    for g in GRIDS:
        est = [c["estimate"] for c in grid(g)["pairs"]["negative_control"]["actual_one"].values()]
        allmax = max(abs(c["estimate"]) for f in grid(g)["pairs"]["negative_control"].values() for c in f.values())
        rows.append(f"| {GRID_KO[g]} | {sg(min(est))} ~ {sg(max(est))} | {allmax:.3f} |")
    return rows


def readme_rows():
    return table_verdict() + table_scores() + table_pairs() + table_control()


def check_readme():
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    missing = [row for row in readme_rows() if row not in readme]
    missing += [f"figures/{p.name}" for p in sorted(FIG.glob("*.png")) if f"figures/{p.name}" not in readme]
    if missing:
        raise SystemExit("README.md disagrees with results.json / criteria.md:\n" + "\n".join(missing))


def check_result():
    """No violation anywhere, one pair-level reading per grid; stop if the result file says otherwise."""
    for g in GRIDS:
        v = grid(g)["verdict"]
        assert not v["violation_pairs"], f"{RUN} {g}: violation pairs {v['violation_pairs']}"
        assert v["reading"] in STYLE, v["reading"]
        assert all(all(v["positive_control"][f].values()) for f in ("counterfactual", "nofill")), f"{g}: positive control failed"
        assert set(v["insensitive_pairs"]) <= set(PAIRS)
    assert RES["representative"] == "paper"


# ---------------------------------------------------------------------------------------------------- figures
def fig_verdict():
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    cw = 3.4
    for j, g in enumerate(GRIDS):
        x = j * (cw + 0.2)
        r = reading(g)
        bg, fg = STYLE[r]
        ax.add_patch(Rectangle((x, 0.35), cw, 2.35, fc=bg, ec=fg, lw=1.5))
        ax.text(x + cw / 2, 0.15, GRID_EN[g], ha="center", fontsize=10, fontweight="bold")
        ax.text(x + cw / 2, 1.05, EN[r], ha="center", va="center", fontsize=17, fontweight="bold", color=fg)
        sq, gp = 0.55, 0.2
        start = x + (cw - (4 * sq + 3 * gp)) / 2
        for k, p in enumerate(PAIRS):
            st = pair_status(g, p)
            ax.add_patch(Rectangle((start + k * (sq + gp), 1.65), sq, sq, fc=STYLE[st][1], ec="none"))
            ax.text(start + k * (sq + gp) + sq / 2, 2.0 + 0.55, PAIR_SHORT[p], ha="center", va="center", fontsize=7)
    for k, st in enumerate(["보존", "둔감", "위반"]):
        x = k * 2.2 + 0.2
        ax.add_patch(Rectangle((x, 3.15), 0.28, 0.28, fc=STYLE[st][1], ec="none"))
        ax.text(x + 0.38, 3.29, EN[st] + " pair", va="center", fontsize=8)
    ax.text(0.2, 3.75, "squares, left to right: pairs 100–75, 75–50, 50–25, 25–chance", va="center", fontsize=7.5, color="#555555")
    ax.set_xlim(-0.1, 2 * cw + 0.3)
    ax.set_ylim(4.0, -0.05)
    ax.axis("off")
    fig.suptitle(f"{RUN}: ladder verdict per k grid", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "1_verdict.png", dpi=150)
    plt.close(fig)


def fig_ladder_scores():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
    xs = range(len(STEPS))
    for ax, g in zip(axes, GRIDS, strict=True):
        ax.axhspan(CEIL, 1.02, color="#fde8e7")
        ax.axhspan(-0.02, FLOOR, color="#e3ecff")
        cf, nf, ac = (scores(g, k) for k in ("counterfactual", "nofill", "actual_one"))
        ax.plot(xs, [cf[s] for s in STEPS], "--", color="#2f5bd3", lw=1.8, label="counterfactual fill (no leaked part)")
        ax.plot(xs, [nf[s] for s in STEPS], "--", color="#1f7a4d", lw=1.8, label="no-fill reference")
        ax.plot(xs, [ac[s] for s in STEPS], "-", color="#1d2330", lw=2.6, label="existing ROAD (actual fill, scale 1)")
        for i, s in enumerate(STEPS):
            v = ac[s]
            stuck = v >= CEIL or v <= FLOOR
            ax.plot(i, v, "o", color="#a15c00" if stuck else "#1d2330", ms=8 if stuck else 5, zorder=3)
            ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 9 if v < 0.9 else -15), ha="center", fontsize=8,
                        color="#a15c00" if stuck else "#1d2330", fontweight="bold")
        ax.set_xticks(list(xs), STEP_SHORT)
        ax.set_xlabel("ladder step (100 = erases the most watermark cells, chance = random-order rate)", fontsize=8)
        ax.set_title(f"{GRID_EN[g]}: {EN[reading(g)]}", fontsize=10)
        ax.set_ylim(-0.02, 1.03)
        ax.set_ylabel("ROAD accuracy (lower = more faithful)", fontsize=8.5)
    axes[0].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    handles = [Rectangle((0, 0), 1, 1, fc="#fde8e7", label=f"ceiling ≥ {CEIL}"), Rectangle((0, 0), 1, 1, fc="#e3ecff", label=f"floor ≤ {FLOOR}"),
               Line2D([], [], marker="o", color="#a15c00", ls="", label="existing-ROAD point stuck at an end")]
    axes[1].legend(handles=handles, fontsize=7.5, loc="lower right")
    fig.suptitle(f"{RUN}: ROAD score per ladder step (ceiling and floor bands are a drawing convention)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "2_ladder_scores.png", dpi=150)
    plt.close(fig)


def fig_pair_differences():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for ax, g in zip(axes, GRIDS, strict=True):
        ax.axvspan(-BOUND, BOUND, color="#e3ecff", zorder=0)
        ax.axvline(0, color="#1d2330", lw=0.9)
        lows = []
        for i, p in enumerate(PAIRS):
            a, b = main_pairs(g, "actual_one")[p], main_pairs(g, "nofill")[p]
            st = pair_status(g, p)
            ya, yb = i - 0.14, i + 0.14
            ax.plot(a["ci95"], [ya, ya], color="#1d2330", lw=1)
            ax.plot(a["ci90"], [ya, ya], color="#1d2330", lw=4, solid_capstyle="butt")
            ax.plot(a["estimate"], ya, "o", color="#1d2330", mfc="white", ms=5, zorder=3)
            ax.plot(b["ci95"], [yb, yb], color="#1f7a4d", lw=2.2)
            ax.plot(b["estimate"], yb, "D", color="#1f7a4d", ms=5, zorder=3)
            lows += [a["ci95"][0], b["ci95"][0]]
            if st != "보존":
                ax.text(0.99, i, EN[st], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, fontweight="bold",
                        color=STYLE[st][1])
        ax.set_xlim(min(lows) - 0.03, 0.05)
        ax.set_yticks(range(len(PAIRS)), [PAIR_SHORT[p] for p in PAIRS])
        ax.set_title(f"{GRID_EN[g]}: {EN[reading(g)]}", fontsize=10)
        ax.set_xlabel("difference = upper step − lower step (negative = upper step more faithful)", fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("neighbouring pair of ladder steps", fontsize=8.5)
    handles = [
        Line2D([], [], color="#1d2330", lw=4, label="existing ROAD, 90% interval (thin line: 95%)"),
        Line2D([], [], marker="D", color="#1f7a4d", lw=2.2, label="no-fill reference, 95% interval"),
        Rectangle((0, 0), 1, 1, fc="#e3ecff", label=f"equivalence band ±{BOUND:g}"),
    ]
    axes[0].legend(handles=handles, fontsize=7.5, loc="upper left")
    fig.suptitle(f"{RUN}: pair differences; a pair whose existing-ROAD 90% interval lies in the band while the no-fill 95% upper bound is below −{BOUND:g} is insensitive", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "3_pair_differences.png", dpi=150)
    plt.close(fig)


def fig_prediction():
    pred = prediction()
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    cw = 3.0
    for j, g in enumerate(GRIDS):
        x = 1.5 + j * (cw + 0.15)
        ax.text(x + cw / 2, -0.35, GRID_EN[g], ha="center", fontsize=9.5, fontweight="bold")
        for i, r in enumerate((pred[g], reading(g))):
            bg, fg = STYLE[r]
            ax.add_patch(Rectangle((x, i * 1.1), cw, 0.95, fc=bg, ec=fg, lw=1.3))
            ax.text(x + cw / 2, i * 1.1 + 0.475, EN[r], ha="center", va="center", fontsize=12, color=fg, fontweight="bold")
        ok = pred[g] == reading(g)
        ax.text(x + cw / 2, 2.45, "prediction held" if ok else "prediction missed", ha="center", fontsize=9.5, fontweight="bold",
                color="#1f7a4d" if ok else "#b3261e")
    for i, lab in enumerate(["predicted\n(before Step 7)", "observed"]):
        ax.text(1.4, i * 1.1 + 0.475, lab, ha="right", va="center", fontsize=9)
    ax.set_xlim(0, 1.5 + 2 * cw + 0.3)
    ax.set_ylim(2.8, -0.7)
    ax.axis("off")
    fig.suptitle(f"{RUN}: prediction locked in criteria.md vs the reading that came out", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "4_prediction.png", dpi=150)
    plt.close(fig)


def main():
    if "--tables" in sys.argv:
        print("\n".join(table_verdict()), "", sep="\n")
        print("\n".join(table_scores()), "", sep="\n")
        print("\n".join(table_pairs()), "", sep="\n")
        print("\n".join(table_control()))
        return
    check_result()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_verdict()
    fig_ladder_scores()
    fig_pair_differences()
    fig_prediction()
    check_readme()
    print("wrote", ", ".join(p.name for p in sorted(FIG.glob("*.png"))))


if __name__ == "__main__":
    main()
