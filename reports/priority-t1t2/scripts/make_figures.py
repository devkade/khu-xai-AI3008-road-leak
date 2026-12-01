"""Figures and README tables for the T1/T2 priority analysis, from the committed result files only.

    python reports/priority-t1t2/scripts/make_figures.py            -> reports/priority-t1t2/figures/*.png
    python reports/priority-t1t2/scripts/make_figures.py --tables   -> print the README tables (Markdown)

Inputs (written by analyze.py): tables/t1.csv, tables/t2.csv, tables/results.json.
Every run ends by checking that README.md contains each table row computed from those files and that the headline
claims in the README hold; a disagreement stops the script.

1_t1_matrix    T1 verdict per run and k grid (support / oppose / undetermined / no input)
2_t1_forest    T1 damage with its 95% interval, both grids
3_t2_pairs     T2 order-certain and reversed pairs, mean range vs paper grid
4_t2_ceiling   T2 pair differences of the three methods Grad-CAM, Integrated Gradients, Saliency, with the +-0.03 band
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "tables"
FIG = HERE / "figures"

RUNS = ["run-002", "full-gun", "ext-sigma01c", "ext-alpha03", "ext-checker2", "ext-pixellens2", "ext-stripes2"]
GRIDS = {"A": "mean range", "B": "paper grid"}  # t1.csv grid column: A = locked summary range, B = paper k grid
GRID_KO = {"A": "평균 범위", "B": "논문 눈금"}
VERDICT_EN = {"지지": "support", "반대": "oppose", "판정 불가": "undetermined"}
VERDICT_COLOR = {"지지": "#1f7a4d", "반대": "#b3261e", "판정 불가": "#6b7280"}
VERDICT_BG = {"지지": "#e5f4ec", "반대": "#fde8e7", "판정 불가": "#eceff3"}
SHORT = {"grad_cam": "GC", "guided_backprop": "GB", "integrated_gradients": "IG", "saliency": "Sal"}
BOUND = 0.03  # equivalence bound of criteria.md (T2 item 3)
THREE = ["grad_cam|integrated_gradients", "grad_cam|saliency", "integrated_gradients|saliency"]


def sg(v, digits=3):
    """Signed number with a true minus; zero prints without a sign."""
    if round(v, digits) == 0:
        return f"{0:.{digits}f}"
    return ("+" if v > 0 else "−") + f"{abs(v):.{digits}f}"


def load():
    with open(TABLES / "t1.csv", newline="", encoding="utf-8") as f:
        t1 = list(csv.DictReader(f))
    with open(TABLES / "t2.csv", newline="", encoding="utf-8") as f:
        t2 = list(csv.DictReader(f))
    res = json.loads((TABLES / "results.json").read_text(encoding="utf-8"))
    return t1, t2, res


def t1_main(t1):
    return {(r["run"], r["grid"]): r for r in t1 if r["family"] == "main"}


def t1_random(t1):
    return {(r["run"], r["grid"]): r for r in t1 if r["family"] == "with_random"}


def t2_blocks(res, run):
    """(mean-range block, paper-grid block) of results.json, or None when the run has no input."""
    r = res["runs"][run]
    if r["status"] != "computed":
        return None
    return {"A": r["t2_baseline"], "B": r["t2"]}


def n_certain(block):
    return sum(p["certain"] for p in block["pairs"])


# ---------------------------------------------------------------------------------------------------- README tables
def table_t1(t1):
    main = t1_main(t1)
    rows = ["| run | 평균 범위 | 논문 눈금 |", "|---|---|---|"]
    for run in RUNS:
        cells = []
        for g in "AB":
            r = main.get((run, g))
            if r is None:
                cells.append("입력 없음")
                continue
            cells.append(
                f"{r['verdict']}: {sg(float(r['damage']))} "
                f"[{sg(float(r['ci95_lower']))}, {sg(float(r['ci95_upper']))}] · 쌍 {r['certain_pairs']}"
            )
        rows.append(f"| `{run}` | {cells[0]} | {cells[1]} |")
    return rows


def table_t2(res):
    rows = [
        "| run | 평균 범위: 확실한 쌍 · 뒤집힘 | 논문 눈금: 확실한 쌍 · 뒤집힘 | 세 방법을 가르지 못함 (평균 범위 / 논문 눈금) |",
        "|---|---|---|---|",
    ]
    for run in RUNS:
        blocks = t2_blocks(res, run)
        if blocks is None:
            rows.append(f"| `{run}` | 입력 없음 | 입력 없음 | 입력 없음 |")
            continue
        cells = []
        for g in "AB":
            b = blocks[g]
            flips = ", ".join(" – ".join(SHORT[m] for m in p.split("|")) for p in b["reversed_pairs"]) or "없음"
            cells.append(f"{n_certain(b)}쌍 · {flips}")
        sep = " / ".join("예" if blocks[g]["indistinguishable"] else "아니오" for g in "AB")
        rows.append(f"| `{run}` | {cells[0]} | {cells[1]} | {sep} |")
    return rows


def table_t2_gap(res):
    rows = ["| run | 격자 | GC–IG | GC–Sal | IG–Sal |", "|---|---|---|---|---|"]
    for run in RUNS:
        blocks = t2_blocks(res, run)
        if blocks is None:
            continue
        for g in "AB":
            cells = []
            for p in THREE:
                c = blocks[g]["ceiling"][p]
                cells.append(f"{sg(c['estimate'])} [{sg(c['ci90'][0])}, {sg(c['ci90'][1])}]")
            rows.append(f"| `{run}` | {GRID_KO[g]} | " + " | ".join(cells) + " |")
    return rows


def check_claims(t1, res):
    """Headline claims of README.md; each must follow from the result files."""
    main, rand = t1_main(t1), t1_random(t1)
    cells = {k: v["verdict"] for k, v in main.items() if k[0] != "full-gun"}
    count = {v: sum(x == v for x in cells.values()) for v in VERDICT_EN}
    assert len(cells) == 12, cells
    assert count == {"지지": 1, "반대": 1, "판정 불가": 10}, count
    assert main[("ext-alpha03", "A")]["verdict"] == "반대" and main[("ext-checker2", "A")]["verdict"] == "지지"
    assert all(main[k]["verdict"] == "판정 불가" for k in cells if k[1] == "B"), "paper grid has a non-undetermined cell"
    assert not any(k[0] == "full-gun" for k in main), "full-gun must have no T1 input"
    for k, r in main.items():
        if k in rand:
            assert rand[k]["verdict"] == r["verdict"], f"random-augmented control changed the verdict for {k}"
    flips = {}
    for run in RUNS:
        blocks = t2_blocks(res, run)
        if blocks is None:
            continue
        flips[run] = {g: blocks[g]["reversed_pairs"] for g in "AB"}
        assert not res["runs"][run]["t2_baseline_mismatches"], f"{run}: mean-range replay differs from the original run"
    assert {r for r, f in flips.items() if f["A"]} == {"ext-alpha03", "ext-checker2"}, flips
    assert all(f["A"] == ["grad_cam|integrated_gradients"] for f in flips.values() if f["A"]), flips
    assert not any(f["B"] for f in flips.values()), flips
    indist_a = {r for r in flips if res["runs"][r]["t2_baseline"]["indistinguishable"]}
    assert indist_a == {"run-002", "ext-sigma01c"}, indist_a
    assert not any(res["runs"][r]["t2"]["indistinguishable"] for r in flips), "a run cannot separate the methods on the paper grid"
    assert res["runs"]["full-gun"]["status"] != "computed"


def check_readme(t1, res):
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    missing = [row for row in table_t1(t1) + table_t2(res) + table_t2_gap(res) if row not in readme]
    figs = [p.name for p in sorted(FIG.glob("*.png"))]
    missing += [f"figures/{n}" for n in figs if f"figures/{n}" not in readme]
    if missing:
        raise SystemExit("README.md disagrees with the result files:\n" + "\n".join(missing))


# ---------------------------------------------------------------------------------------------------- figures
def fig_t1_matrix(t1):
    main = t1_main(t1)
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(RUNS) + 1.6))
    cw, rh = 3.0, 1.0
    for j, g in enumerate("AB"):
        ax.text(1.9 + j * cw + cw / 2, -0.55, GRIDS[g], ha="center", fontsize=10, fontweight="bold")
    for i, run in enumerate(RUNS):
        ax.text(1.85, i + 0.5, run, ha="right", va="center", fontsize=9, fontweight="bold")
        for j, g in enumerate("AB"):
            x = 1.9 + j * cw
            r = main.get((run, g))
            if r is None:
                ax.add_patch(Rectangle((x + 0.05, i + 0.08), cw - 0.1, rh - 0.16, fc="white", ec="#aaaaaa", ls="--", lw=1))
                ax.text(x + cw / 2, i + 0.5, "no input", ha="center", va="center", fontsize=8.5, color="#888888")
                continue
            v = r["verdict"]
            ax.add_patch(Rectangle((x + 0.05, i + 0.08), cw - 0.1, rh - 0.16, fc=VERDICT_BG[v], ec=VERDICT_COLOR[v], lw=1.2))
            ax.text(x + cw / 2, i + 0.5, f"{VERDICT_EN[v]}  {sg(float(r['damage']))}", ha="center", va="center",
                    fontsize=8.5, color=VERDICT_COLOR[v], fontweight="bold")
    for k, (lab, v) in enumerate([("support: lower bound > 0", "지지"), ("oppose: upper bound < 0", "반대"), ("undetermined: interval spans 0", "판정 불가")]):
        x = 0.0 + k * 2.55
        ax.add_patch(Rectangle((x, len(RUNS) + 0.35), 0.25, 0.3, fc=VERDICT_BG[v], ec=VERDICT_COLOR[v]))
        ax.text(x + 0.32, len(RUNS) + 0.5, lab, va="center", fontsize=7.5)
    ax.text(0.0, len(RUNS) + 1.15, "cell = verdict and damage = counterfactual-fill agreement − existing-ROAD agreement (4 methods)",
            fontsize=7.5, color="#555555")
    ax.set_xlim(0, 1.9 + 2 * cw + 0.1)
    ax.set_ylim(len(RUNS) + 1.5, -1.0)
    ax.axis("off")
    ax.set_title("T1: agreement with the coverage reference order, per run and k grid", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "1_t1_matrix.png", dpi=150)
    plt.close(fig)


def fig_t1_forest(t1):
    main = t1_main(t1)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    y, ticks, labels = 0.0, [], []
    for run in RUNS:
        for g, dy in (("A", -0.17), ("B", 0.17)):
            r = main.get((run, g))
            yy = y + dy
            if r is None:
                ax.text(0.02, yy, "no input", va="center", fontsize=8, color="#888888")
                continue
            est, lo, hi = float(r["damage"]), float(r["ci95_lower"]), float(r["ci95_upper"])
            col = VERDICT_COLOR[r["verdict"]]
            marker = "o" if g == "A" else "s"
            ax.plot([lo, hi], [yy, yy], color=col, lw=2.2, solid_capstyle="butt")
            ax.plot([lo, lo], [yy - 0.07, yy + 0.07], color=col, lw=1.5)
            ax.plot([hi, hi], [yy - 0.07, yy + 0.07], color=col, lw=1.5)
            ax.plot(est, yy, marker, color=col, mfc="white" if g == "B" else col, ms=6, zorder=3)
        ticks.append(y)
        labels.append(run)
        y += 1.0
    ax.axvline(0, color="#1d2330", lw=1)
    ax.axvspan(-0.75, 0, color="#fde8e7", alpha=0.55, zorder=0)
    ax.axvspan(0, 0.35, color="#e5f4ec", alpha=0.8, zorder=0)
    ax.set_xlim(-0.75, 0.35)
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("damage = counterfactual-fill agreement − existing-ROAD agreement (95% interval)", fontsize=8.5)
    ax.text(-0.74, -0.62, "← oppose (whole interval < 0)", fontsize=8, color="#b3261e", fontweight="bold")
    ax.text(0.34, -0.62, "support (whole interval > 0) →", fontsize=8, color="#1f7a4d", fontweight="bold", ha="right")
    ax.set_ylim(len(RUNS) - 0.4, -0.8)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", color="0.3", ls="", label="mean range (filled)"),
        Line2D([], [], marker="s", color="0.3", mfc="white", ls="", label="paper grid (open)"),
        Line2D([], [], color="#1f7a4d", lw=2, label="support"),
        Line2D([], [], color="#b3261e", lw=2, label="oppose"),
        Line2D([], [], color="#6b7280", lw=2, label="undetermined"),
    ]
    ax.legend(handles=handles, fontsize=7.5, loc="lower left", ncol=2)
    ax.set_title("T1: damage per run and grid; intervals reduced to a point have zero bootstrap width", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "2_t1_forest.png", dpi=150)
    plt.close(fig)


def fig_t2_pairs(res):
    fig, ax = plt.subplots(figsize=(8.4, 0.52 * len(RUNS) + 1.8))
    tile, gap = 0.62, 0.12
    x0 = {"A": 2.0, "B": 7.0}
    for g, x in x0.items():
        ax.text(x + 6 * (tile + gap) / 2 - gap / 2, -0.75, GRIDS[g], ha="center", fontsize=10, fontweight="bold")
    order = None
    for i, run in enumerate(RUNS):
        ax.text(1.9, i + 0.38, run, ha="right", va="center", fontsize=9, fontweight="bold")
        blocks = t2_blocks(res, run)
        if blocks is None:
            ax.text(x0["A"], i + 0.38, "no input", va="center", fontsize=8.5, color="#888888")
            continue
        for g, x in x0.items():
            b = blocks[g]
            rev = set(b["reversed_pairs"])
            if order is None:
                order = [f"{SHORT[p['a']]}–{SHORT[p['b']]}" for p in b["pairs"]]
            for k, p in enumerate(b["pairs"]):
                key = f"{p['a']}|{p['b']}"
                tx = x + k * (tile + gap)
                if not p["certain"]:
                    ax.add_patch(Rectangle((tx, i + 0.07), tile, tile, fc="white", ec="#777777", ls=":", lw=1))
                elif key in rev:
                    ax.add_patch(Rectangle((tx, i + 0.07), tile, tile, fc="#b3261e", ec="#b3261e"))
                    ax.text(tx + tile / 2, i + 0.07 + tile / 2, "✕", color="white", ha="center", va="center", fontsize=9, fontweight="bold")
                else:
                    ax.add_patch(Rectangle((tx, i + 0.07), tile, tile, fc="#2f5bd3", ec="#2f5bd3"))
            ax.text(x, i + 0.88, f"certain {n_certain(b)} · flips {len(rev)}", fontsize=7.5,
                    color="#b3261e" if rev else "#555555", fontweight="bold" if rev else None)
    for k, (c, lab) in enumerate([("#2f5bd3", "order-certain pair, order kept"), ("#b3261e", "order-certain pair, reversed by existing ROAD")]):
        ax.add_patch(Rectangle((2.0 + k * 4.4, len(RUNS) + 0.2), 0.3, 0.3, fc=c, ec=c))
        ax.text(2.0 + k * 4.4 + 0.4, len(RUNS) + 0.35, lab, va="center", fontsize=7.5)
    ax.add_patch(Rectangle((10.9, len(RUNS) + 0.2), 0.3, 0.3, fc="white", ec="#777777", ls=":"))
    ax.text(11.3, len(RUNS) + 0.35, "not order-certain", va="center", fontsize=7.5)
    ax.text(2.0, len(RUNS) + 0.95, "pairs, left to right: " + ", ".join(order), fontsize=7.5, color="#555555")
    ax.set_xlim(0, 13.2)
    ax.set_ylim(len(RUNS) + 1.3, -1.1)
    ax.axis("off")
    ax.set_title("T2: order-certain and reversed pairs on the locked mean range vs the paper k grid", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "3_t2_pairs.png", dpi=150)
    plt.close(fig)


def fig_t2_ceiling(res):
    runs = [r for r in RUNS if t2_blocks(res, r) is not None]
    colors = ["C1", "C2", "C3"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.6), sharey=True)
    for ax, g in zip(axes, "AB", strict=True):
        ax.axvspan(-BOUND, BOUND, color="#e3ecff", zorder=0)
        ax.axvline(0, color="#1d2330", lw=0.8)
        for i, run in enumerate(runs):
            b = t2_blocks(res, run)[g]
            for k, p in enumerate(THREE):
                c = b["ceiling"][p]
                yy = i + (k - 1) * 0.22
                ax.plot(c["ci90"], [yy, yy], color=colors[k], lw=2.2, solid_capstyle="butt")
                ax.plot(c["estimate"], yy, "o", color=colors[k], ms=4.5, zorder=3)
            if b["indistinguishable"]:
                ax.text(1.0, i, "cannot separate", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                        color="#b3261e", fontweight="bold")
        ax.set_title(GRIDS[g], fontsize=10)
        ax.set_xlabel("existing-ROAD score difference (90% interval); shaded = ±0.03", fontsize=8.5)
        ax.set_yticks(range(len(runs)), runs, fontsize=9)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D

    axes[1].legend(handles=[Line2D([], [], color=c, lw=2.2, label=lab) for c, lab in zip(colors, ["GC–IG", "GC–Sal", "IG–Sal"], strict=True)],
                   fontsize=8, loc="lower left")
    fig.suptitle("T2: the three methods Grad-CAM, Integrated Gradients and Saliency; all three pairs inside ±0.03 = cannot separate", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "4_t2_ceiling.png", dpi=150)
    plt.close(fig)


def main():
    t1, _t2, res = load()
    if "--tables" in sys.argv:
        print("\n".join(table_t1(t1)), "", sep="\n")
        print("\n".join(table_t2(res)), "", sep="\n")
        print("\n".join(table_t2_gap(res)))
        return
    check_claims(t1, res)
    FIG.mkdir(parents=True, exist_ok=True)
    fig_t1_matrix(t1)
    fig_t1_forest(t1)
    fig_t2_pairs(res)
    fig_t2_ceiling(res)
    check_readme(t1, res)
    print("wrote", ", ".join(p.name for p in sorted(FIG.glob("*.png"))))


if __name__ == "__main__":
    main()
