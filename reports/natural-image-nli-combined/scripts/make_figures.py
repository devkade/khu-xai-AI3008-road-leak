"""자연 이미지 ROAD Combined(MoRF + LeRF) 검증 결과(`tables/`)로부터 보고서 그림 2장을 생성한다.

사용법 (저장소 루트에서 실행):
    python reports/natural-image-nli-combined/scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"

RANKINGS = [
    "grad_cam_layer4",
    "grad_cam_layer3",
    "grad_cam_layer2",
    "guided_backprop",
    "integrated_gradients",
    "saliency",
    "random",
]
SHORT_LABELS = {
    "grad_cam_layer4": "Grad-CAM\nL4 (8x8)",
    "grad_cam_layer3": "Grad-CAM\nL3 (4x4)",
    "grad_cam_layer2": "Grad-CAM\nL2 (2x2)",
    "guided_backprop": "Guided\nBackprop",
    "integrated_gradients": "IG\n(1x1)",
    "saliency": "Saliency\n(1x1)",
    "random": "Random\n(1x1)",
}
LINE_LABELS = {
    "grad_cam_layer4": "Grad-CAM L4 (8x8)",
    "grad_cam_layer3": "Grad-CAM L3 (4x4)",
    "grad_cam_layer2": "Grad-CAM L2 (2x2)",
    "guided_backprop": "Guided Backprop",
    "integrated_gradients": "IG (1x1)",
    "saliency": "Saliency (1x1)",
    "random": "Random",
}
COLORS = {
    "grad_cam_layer4": "#b2182b",
    "grad_cam_layer3": "#ef8a62",
    "grad_cam_layer2": "#984ea3",
    "guided_backprop": "#2ca02c",
    "integrated_gradients": "#1f77b4",
    "saliency": "#ff7f0e",
    "random": "#7f7f7f",
}
MARKERS = {
    "grad_cam_layer4": "o",
    "grad_cam_layer3": "P",
    "grad_cam_layer2": "v",
    "guided_backprop": "s",
    "integrated_gradients": "^",
    "saliency": "D",
    "random": "x",
}


def setup_style() -> None:
    """한글 폰트(Malgun Gothic)와 학술 그래프 스타일을 설정한다."""
    plt.rcParams.update(
        {
            "font.family": "Malgun Gothic",
            "axes.unicode_minus": False,
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 9.8,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.4,
        }
    )


def plot_fig1_morf_lerf_combined(boot_scores: pd.DataFrame) -> Path:
    """그림 1: MoRF, LeRF, Combined=(LeRF-MoRF)/2의 σ 스윕 곡선 3단 비교."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    sigmas = [0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2]
    imp_keys = [f"nli_s{s:g}" for s in sigmas]

    panels = [
        ("morf", "(a) MoRF (낮을수록 우수)", "ROAD 정답률 (MoRF)", (0.25, 0.745)),
        ("lerf", "(b) LeRF (높을수록 우수)", "ROAD 정답률 (LeRF)", (0.25, 0.87)),
        ("combined", "(c) Combined = (LeRF - MoRF) / 2 (높을수록 우수)", "Combined ROAD 점수", (-0.025, 0.245)),
    ]

    for idx, (order, title, ylabel, ylim) in enumerate(panels):
        ax = axes[idx]
        sub = boot_scores[
            (boot_scores["subset"] == "all_10_classes")
            & (boot_scores["order"] == order)
            & (boot_scores["imputation"].isin(imp_keys))
        ]
        ax.axvspan(0.125, 0.21, color="#eeeeee", alpha=0.85, zorder=0)
        ax.axvline(0.01, color="#1f77b4", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.axvline(0.10, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8)

        for r in RANKINGS:
            rsub = sub[sub["ranking"] == r].set_index("imputation").reindex(imp_keys)
            ys = rsub["estimate"].to_numpy()
            ls = "--" if r == "random" else "-"
            lw = 1.6 if r == "random" else 2.1
            ax.plot(
                sigmas,
                ys,
                label=LINE_LABELS[r],
                color=COLORS[r],
                marker=MARKERS[r],
                markersize=4.8,
                linestyle=ls,
                linewidth=lw,
            )

        y_bot = ylim[0] + (ylim[1] - ylim[0]) * 0.04
        y_top = ylim[1] - (ylim[1] - ylim[0]) * 0.04
        ax.text(0.013, y_bot, "0.01", fontsize=8.0, color="#1f77b4")
        ax.text(0.103, y_bot, "0.10", fontsize=8.0, color="#d62728")
        ax.text(0.168, y_top, "OOD 영역", ha="center", va="top", fontsize=8.0, color="#555555")

        if order == "combined":
            ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="-", alpha=0.6)

        ax.set_title(title)
        ax.set_xlabel("NLI noise 크기 σ")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.006, 0.208)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.0, 0.05, 0.1, 0.15, 0.2])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=7,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.8,
    )
    fig.suptitle(
        "자연 이미지(워터마크 없음) ROAD MoRF / LeRF / Combined σ 스윕 비교 (4모델 x 1,000장, 논문 눈금 k=10~90%)",
        y=1.06,
        fontsize=12.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIGURES_DIR / "1_morf_lerf_combined_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_combined_ci_and_asymmetry(boot_pairs: pd.DataFrame, part_a: pd.DataFrame) -> Path:
    """그림 2: (a) Combined 주요 쌍 95% Bootstrap CI 역전/상쇄, (b) MoRF vs LeRF 복원 PSNR 비대칭."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.1))

    sigmas = [0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2]
    imp_keys = [f"nli_s{s:g}" for s in sigmas]

    # Panel (a): Combined 주요 쌍 95% CI
    ax = axes[0]
    psub = boot_pairs[
        (boot_pairs["subset"] == "all_10_classes")
        & (boot_pairs["order"] == "combined")
        & (boot_pairs["imputation"].isin(imp_keys))
    ]
    ax.axvspan(0.125, 0.21, color="#eeeeee", alpha=0.85, zorder=0)
    ax.axhline(0.0, color="black", linewidth=1.3, linestyle="-", zorder=2)
    ax.axvline(0.01, color="#1f77b4", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axvline(0.10, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8)

    pair_styles = [
        ("grad_cam_layer4 - integrated_gradients", "L4 (8x8) - IG [상쇄 안정]", "#b2182b", "o", "--"),
        ("grad_cam_layer3 - integrated_gradients", "L3 (4x4) - IG [격차 80% 축소]", "#ef8a62", "P", "-."),
        ("grad_cam_layer2 - integrated_gradients", "L2 (2x2) - IG [95% CI 역전!]", "#6a3d9a", "v", "-"),
        ("grad_cam_layer4 - grad_cam_layer3", "L4 (8x8) - L3 (4x4) [95% CI 역전!]", "#1f78b4", "D", "-"),
        ("grad_cam_layer4 - guided_backprop", "L4 (8x8) - GB [1위 격차 소멸]", "#33a02c", "s", "-"),
    ]
    for pair_key, label, color, marker, ls in pair_styles:
        dfp = psub[psub["pair"] == pair_key].set_index("imputation").reindex(imp_keys)
        est = dfp["estimate"].to_numpy()
        lo = dfp["lo95"].to_numpy()
        hi = dfp["hi95"].to_numpy()
        lw = 2.3 if ls == "-" else 1.8
        ax.plot(sigmas, est, label=label, color=color, marker=marker, markersize=5.2, linewidth=lw, linestyle=ls, zorder=4)
        ax.fill_between(sigmas, lo, hi, color=color, alpha=0.14, zorder=3)

    ax.text(0.013, 0.069, "양수: 앞쪽 방법 우수", fontsize=8.3, color="#333333")
    ax.text(0.013, -0.060, "음수: 뒤쪽 방법 우수 (0선 교차 = 순위 역전)", fontsize=8.3, color="#333333")
    ax.text(0.168, 0.069, "OOD 영역", ha="center", fontsize=8.2, color="#555555")
    ax.set_title("(a) Combined ROAD 주요 쌍 차이 및 95% Bootstrap CI")
    ax.set_xlabel("NLI noise 크기 σ")
    ax.set_ylabel("Combined 점수 차이 (앞 - 뒤)")
    ax.set_xlim(-0.006, 0.208)
    ax.set_ylim(-0.065, 0.078)
    ax.set_xticks([0.0, 0.03, 0.05, 0.1, 0.15, 0.2])
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.1)

    # Panel (b): MoRF vs LeRF Part A 복원 PSNR 비대칭
    ax = axes[1]
    a_mean = part_a.groupby(["order", "ranking"])["psnr_erased"].mean()
    x = np.arange(len(RANKINGS))
    morf_psnr = [float(a_mean.loc[("morf", r)]) for r in RANKINGS]
    lerf_psnr = [float(a_mean.loc[("lerf", r)]) for r in RANKINGS]

    w = 0.36
    b1 = ax.bar(x - w / 2, morf_psnr, w, label="MoRF (전경/중요 영역 먼저 삭제)", color="#4c78a8", edgecolor="white")
    b2 = ax.bar(x + w / 2, lerf_psnr, w, label="LeRF (배경/덜 중요 영역 먼저 삭제)", color="#e45756", edgecolor="white")
    for idx_r in range(len(RANKINGS)):
        m_val = morf_psnr[idx_r]
        l_val = lerf_psnr[idx_r]
        diff = l_val - m_val
        ax.text(x[idx_r] - w / 2, m_val + 0.25, f"{m_val:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(x[idx_r] + w / 2, l_val + 0.25, f"{l_val:.1f}", ha="center", va="bottom", fontsize=7.8)
        if abs(diff) >= 1.5:
            ax.text(
                x[idx_r],
                max(m_val, l_val) + 1.35,
                f"{diff:+.1f} dB",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#b2182b" if diff > 0 else "#1f77b4",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[r] for r in RANKINGS])
    ax.set_ylim(12.0, 28.0)
    ax.set_ylabel("NLI(noise=0) 복원 PSNR (dB, 높을수록 잘 복원)")
    ax.set_title("(b) 왜 완전 상쇄가 안 되는가: MoRF vs LeRF 복원 난이도 비대칭")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle(
        "Combined ROAD 검증 요약: 부분 상쇄는 작동하지만, 전경-배경 복원 비대칭으로 95% CI 순위 역전이 남음",
        y=1.03,
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "2_combined_bootstrap_ci.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    part_a = pd.read_csv(TABLES_DIR / "part_a_morf_vs_lerf.csv")
    boot_scores = pd.read_csv(TABLES_DIR / "part_b_bootstrap_scores.csv")
    boot_pairs = pd.read_csv(TABLES_DIR / "part_b_bootstrap_pairs.csv")

    f1 = plot_fig1_morf_lerf_combined(boot_scores)
    f2 = plot_fig2_combined_ci_and_asymmetry(boot_pairs, part_a)
    print(f"그림 생성 완료:\n  - {f1}\n  - {f2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
