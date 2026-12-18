"""Figures for reports/feedback (issue #92), from the files in reports/feedback/tables.

    uv run python reports/feedback/scripts/figures.py

Writes reports/feedback/figures/{fill_leak.png, roar_cat_accuracy.png, roar_actual_vs_counterfactual.png} and
fill_examples_<run>_<unit>.png from tables/<run>/examples/*.npz (`feedback_run examples`, made after the delta-lock
check inside run_feedback.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES, FIGURES = ROOT / "tables", ROOT / "figures"
RUNS = {"ext-alpha03": "단색 마젠타 (ext-alpha03)", "ext-checker2": "체커보드 (ext-checker2)"}
UNITS = {"pixel": "픽셀", "patch2": "2×2", "patch4": "4×4", "patch8": "8×8", "slic": "SLIC"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated categorical slots 1-5
GRAY, INK, MUTED = "#8a8a8a", "#1f1f1f", "#6b6b6b"
FILLS = {"nli": "NLI σ0.01", "nli_s0.1": "NLI σ0.1", "blur": "흐림", "biharmonic": "biharmonic",
         "image_mean": "사진 평균"}
METHODS = {"guided_backprop": "GB", "grad_cam": "GC", "integrated_gradients": "IG", "saliency": "Sal"}
MARKERS = ["o", "s", "D", "^", "v"]

plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True})


def fill_leak() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (run, title) in zip(axes, RUNS.items(), strict=True):
        m = pd.read_csv(TABLES / run / "fills_methods.csv")
        m = m[(m["range"] == "summary") & (m["method"] != "random")]
        leak = m.groupby(["fill", "unit"])["leak"].mean().unstack()[list(UNITS)]
        x = range(len(UNITS))
        ax.axhline(0, color=GRAY, lw=1.2, ls="--")
        for i, (f, name) in enumerate(FILLS.items()):
            ax.plot(x, leak.loc[f], color=SERIES[i], lw=2, marker=MARKERS[i], ms=6, label=name,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_xticks(list(x), list(UNITS.values()))
        ax.set_xlim(-0.3, len(UNITS) - 0.1)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("지우는 단위")
    axes[0].text(2, -0.03, "검정, 데이터셋 평균: 정의상 0 (점선)", color=MUTED, fontsize=8, ha="center", va="top")
    axes[0].set_ylabel("번진 양 (고양이 확률 차, actual - counterfactual)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle("채움 방식과 지우는 단위별 번진 양 (평균 범위, 4방법 평균, 모델 12 × 사진 1,000)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "fill_leak.png", dpi=170, bbox_inches="tight")


def roar_cat_accuracy() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (run, title) in zip(axes, RUNS.items(), strict=True):
        d = pd.read_csv(TABLES / run / "roar_results.csv")
        d = d[d["fill"] == "dataset_mean"].groupby(["ranking", "k"])["target_accuracy"].mean().unstack()
        ks = list(d.columns)
        ax.plot(ks, d.loc["random"], color=GRAY, lw=2, ls="--", marker="o", ms=5, label="random")
        for i, (m, name) in enumerate(METHODS.items()):
            ax.plot(ks, d.loc[m], color=SERIES[i], lw=2, marker=MARKERS[i], ms=6, label=name,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_xticks(ks)
        ax.set_ylim(0.45, 1.02)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("지운 비율 k (%)")
    axes[0].set_ylabel("재학습 모델의 고양이 정답률")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle("ROAR: 데이터셋 평균으로 채워 재학습한 모델의 고양이 정답률 (seed 평균; ext-alpha03 2개, ext-checker2 1개)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "roar_cat_accuracy.png", dpi=170, bbox_inches="tight")


def roar_actual_vs_counterfactual() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharex=True, sharey=True)
    for ax, (run, title) in zip(axes, RUNS.items(), strict=True):
        d = pd.read_csv(TABLES / run / "roar_results.csv")
        p = d[d["fill"].isin(["nli", "nli_cf"])].pivot_table(index=["ranking", "k", "seed"], columns="fill",
                                                            values="target_accuracy").reset_index()
        ax.plot([0.45, 1.01], [0.45, 1.01], color=GRAY, lw=1, ls="--")
        for i, (m, name) in enumerate({**METHODS, "random": "random"}.items()):
            q = p[p["ranking"] == m]
            ax.scatter(q["nli_cf"], q["nli"], s=34, color=SERIES[i] if m != "random" else GRAY,
                       marker=MARKERS[i], edgecolor="white", linewidth=0.8, label=name, zorder=3)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("counterfactual 채움으로 재학습 (고양이 정답률)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("actual 채움으로 재학습 (고양이 정답률)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle("ROAR: NLI actual과 counterfactual로 재학습한 결과 (점 하나 = ranking × k × seed, 점선 = 같음)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "roar_actual_vs_counterfactual.png", dpi=170, bbox_inches="tight")


EXAMPLE_FILLS = {"nli": "NLI σ0.01", "nli_s0.1": "NLI σ0.1", "zero": "검정", "dataset_mean": "데이터셋 평균",
                 "image_mean": "사진 평균", "blur": "흐림", "biharmonic": "biharmonic"}
ERASED = (0.0, 0.9, 1.0)  # cyan marks the erased pixels; the watermark is magenta


def _show(ax, img, title=None, note=None):
    ax.imshow(np.clip(np.transpose(img, (1, 2, 0)), 0, 1), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, color=INK, pad=4)
    if note:
        ax.set_xlabel(note, fontsize=8.5, color=INK, labelpad=3)


def fill_examples(path: Path, photos=(0, 1)) -> Path:
    d = np.load(path)
    run, unit = path.parents[1].name, str(d["unit"])
    index = {str(v): i for i, v in enumerate(d["variants"])}
    cols = 2 + len(EXAMPLE_FILLS)
    fig, axes = plt.subplots(2 * len(photos), cols, figsize=(1.32 * cols, 3.25 * len(photos)),
                             gridspec_kw={"hspace": 0.75, "wspace": 0.12})
    for r, j in enumerate(photos):
        top, bottom = axes[2 * r], axes[2 * r + 1]
        marked = d["shortcut"][j].copy()
        marked[:, d["masks"][j]] = np.array(ERASED)[:, None]
        _show(top[0], d["clean"][j], "읽는 사진: 원본", f"고양이 {d['p_clean'][j]:.2f}")
        _show(bottom[0], d["shortcut"][j], "읽는 사진: watermark", f"고양이 {d['p_shortcut'][j]:.2f}")
        top[0].set_ylabel("counterfactual", fontsize=9, color=MUTED)
        bottom[0].set_ylabel("actual", fontsize=9, color=MUTED)
        _show(top[1], marked, "지운 칸 (하늘색)", f"{int(d['masks'][j].sum())}픽셀")
        bottom[1].axis("off")
        for c, (kind, name) in enumerate(EXAMPLE_FILLS.items(), start=2):
            cf = index[f"{kind}|counterfactual"]
            p_cf = d["p_correct"][j, cf]
            _show(top[c], d["images"][j, cf], name, f"고양이 {p_cf:.2f}")
            if f"{kind}|actual" in index:
                ac = index[f"{kind}|actual"]
                p_ac = d["p_correct"][j, ac]
                _show(bottom[c], d["images"][j, ac], None, f"고양이 {p_ac:.2f}\n({round(p_ac - p_cf, 2) + 0.0:+.2f})")
            else:
                _show(bottom[c], d["images"][j, cf], None, "위와 같음\n(+0.00)")
    fig.suptitle(f"채움 방식별 예시: {RUNS[run]}, 지우는 단위 {UNITS[unit]}, GB 지도 상위 {int(d['k'])}% 지움, "
                 f"모델 {d['model_id']}, 테스트 사진 앞의 {len(photos)}장\n"
                 "위 줄은 원본을 읽어 채운 것, 아래 줄은 watermark 사진을 읽어 채운 것. 괄호 = 아래 - 위 (번진 몫)",
                 x=0.125, y=0.97, ha="left", fontsize=10, color=INK)
    out = FIGURES / f"fill_examples_{run}_{unit}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out

if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    fill_leak()
    roar_cat_accuracy()
    roar_actual_vs_counterfactual()
    for npz in sorted(TABLES.glob("*/examples/*.npz")):
        fill_examples(npz)
    print(json.dumps(sorted(p.name for p in FIGURES.glob("*.png"))))
