"""Figure of the dilution AUC: x = alpha, y = AUC, one panel per method, main vs negative-control baseline.

    uv run python reports/watermark-layout/scripts/dilution_figure.py <reports/watermark-layout/tables/dilution> <out .png>

Reads tables/dilution/<run>.json (dilution_auc.py). Points are means over photos, whiskers the 95% crossed-bootstrap
interval (models are the cluster). The 0.5 line is "the watermark sits at the height of the strongest ordinary pixels".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
RUNS = (("ext-alpha01", 0.1), ("ext-alpha02", 0.2), ("ext-alpha03", 0.3))
METHODS = (("guided_backprop", "Guided Backprop (GB)"), ("grad_cam", "Grad-CAM (GC)"),
           ("integrated_gradients", "Integrated Gradients (IG)"), ("saliency", "Saliency (Sal)"))
MAIN_COLOR, BASE_COLOR = "#c0392b", "#2c3e50"
NULL_AUC = (144 + 1) / (2 * (1024 - 144 + 1))  # exchangeable expectation for the top-144 ordinary pixels


def main() -> None:
    tables, out = Path(sys.argv[1]), Path(sys.argv[2])
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = "Apple SD Gothic Neo"
    plt.rcParams["axes.unicode_minus"] = False
    data = {alpha: json.loads((tables / f"{run}.json").read_text()) for run, alpha in RUNS}
    alphas = [alpha for _, alpha in RUNS]

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), sharey=True)
    for ax, (method, title) in zip(axes, METHODS, strict=True):
        for role, color, label, marker in (("main", MAIN_COLOR, "main 모델 (watermark 학습)", "o"),
                                           ("negative_control", BASE_COLOR, "대조 모델 (watermark 없음)", "s")):
            mean = np.array([data[a]["roles"][role]["summary"][method]["auc144"]["mean"] for a in alphas])
            lo = np.array([data[a]["roles"][role]["summary"][method]["auc144"]["lo"] for a in alphas])
            hi = np.array([data[a]["roles"][role]["summary"][method]["auc144"]["hi"] for a in alphas])
            ax.errorbar(alphas, mean, yerr=[mean - lo, hi - mean], color=color, marker=marker, lw=2, ms=7,
                        capsize=4, label=label)
            for a, m in zip(alphas, mean, strict=True):
                ax.annotate(f"{m:.2f}", (a, m), textcoords="offset points", xytext=(0, 10),
                            ha="center", fontsize=9, color=color)
        ax.axhline(0.5, color="#888", ls="--", lw=1.2)
        ax.axhline(NULL_AUC, color="#b8905a", ls=":", lw=1.3)
        ax.set_title(title, fontsize=13)
        ax.set_xticks(alphas, [f"α {a}" for a in alphas])
        ax.set_xlim(0.04, 0.36)
        ax.grid(alpha=0.25)
        ax.set_ylim(-0.03, 0.9)
    axes[0].set_ylabel("dilution AUC (상위 144 일반 픽셀 대비)", fontsize=12)
    axes[0].text(0.055, 0.52, "0.5 = 상위 일반 픽셀과 같은 높이 (엄격)", fontsize=9, color="#666", va="bottom")
    axes[0].text(0.055, NULL_AUC + 0.02, "0.082 = 순위 이득 없음", fontsize=9, color="#8a6236")
    axes[0].legend(loc="upper left", fontsize=9.5)
    fig.suptitle(("그림 5. α가 낮을수록 watermark는 '가장 강한 일반 픽셀'보다 위에 있는가 — 1이면 위, 0.5면 같은 높이(희석), "
                  "0.5 아래면 일반 픽셀에 묻힘"), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    _ = print("wrote", out)


if __name__ == "__main__":
    main()
