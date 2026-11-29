"""자연 이미지 NLI 검증 v2 결과(`tables/`)로부터 고해상도 보고서 그림 3장을 생성하는 스크립트.

사용법 (저장소 루트에서 실행):
    python reports/natural-image-nli-v2/scripts/make_figures.py
"""

from __future__ import annotations

import json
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
    "grad_cam_layer2": "#f4a582",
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
    """한글 폰트(Malgun Gothic)와 깔끔한 학술 스타일을 설정한다."""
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
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.6,
        }
    )


def plot_fig1_block_ladder(part_a: pd.DataFrame) -> Path:
    """그림 1: 블록 크기 연속 사다리(8x8 -> 4x4 -> 2x2 -> 1x1)에 따른 NLI 복원 편향."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9))

    ladder = [
        "grad_cam_layer4",
        "grad_cam_layer3",
        "grad_cam_layer2",
        "integrated_gradients",
        "saliency",
        "random",
    ]
    a_mean = part_a.groupby("ranking")[
        ["neighbor_kept_frac", "pearson_r_erased", "psnr_erased", "lf_recon_error_rel", "hf_recon_error_rel"]
    ].mean()

    # Panel (a): neighbor_kept_frac & Pearson r 단조 사다리
    ax = axes[0]
    x = np.arange(len(ladder))
    kept = [float(a_mean.loc[r, "neighbor_kept_frac"]) for r in ladder]
    pr = [float(a_mean.loc[r, "pearson_r_erased"]) for r in ladder]

    w = 0.36
    b1 = ax.bar(x - w / 2, kept, w, label="8-이웃 중 kept 비중 (neighbor_kept_frac)", color="#4c78a8", edgecolor="white")
    b2 = ax.bar(x + w / 2, pr, w, label="지운 영역 NLI 복원 상관계수 (Pearson r)", color="#e45756", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.3)

    ax.axvline(2.5, color="#666666", linestyle=":", linewidth=1.3)
    ax.text(1.0, 0.96, "Grad-CAM 블록 크기 축소 (8x8 -> 4x4 -> 2x2)", ha="center", fontsize=8.5, color="#444444")
    ax.text(4.0, 0.96, "1x1 화소 단위 삭제", ha="center", fontsize=8.5, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[r] for r in ladder])
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("값 (높을수록 이웃 유지 / 원본 복원 큼)")
    ax.set_title("(a) 삭제 블록 크기가 작아질수록 이웃 유지와 픽셀 복원이 단조 증가")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): 2D-FFT LF vs HF 상대 복원 오차
    ax = axes[1]
    ladder_no_rand = [
        "grad_cam_layer4",
        "grad_cam_layer3",
        "grad_cam_layer2",
        "guided_backprop",
        "integrated_gradients",
        "saliency",
    ]
    x2 = np.arange(len(ladder_no_rand))
    lf = [float(a_mean.loc[r, "lf_recon_error_rel"]) for r in ladder_no_rand]
    hf = [float(a_mean.loc[r, "hf_recon_error_rel"]) for r in ladder_no_rand]

    b3 = ax.bar(x2 - w / 2, lf, w, label="저주파 오차 (LF, 1<=r<=4)", color="#54a24b", edgecolor="white")
    b4 = ax.bar(x2 + w / 2, hf, w, label="고주파 오차 (HF, r>9)", color="#f58518", edgecolor="white")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.3)

    ax.axvline(2.5, color="#666666", linestyle=":", linewidth=1.3)
    ax.set_xticks(x2)
    ax.set_xticklabels([SHORT_LABELS[r] for r in ladder_no_rand])
    ax.set_ylim(0.0, 0.84)
    ax.set_ylabel("상대 복원 오차 (낮을수록 잘 복원)")
    ax.set_title("(b) 2D-FFT 주파수별 복원 오차: 블록이 작을수록 저주파 오차 급감")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Part A (v2): 동일 모델에서 삭제 블록 크기(8x8 -> 4x4 -> 2x2 -> 1x1)에 따른 자연 이미지 NLI 복원 편향",
        y=1.03,
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "1_block_size_ladder.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_sigma_sweep(boot_scores: pd.DataFrame, boot_pairs: pd.DataFrame) -> Path:
    """그림 2: 촘촘한 σ 스윕 ROAD 정답률 곡선과 Grad-CAM(L4/L3/L2) - IG 95% Bootstrap CI 교차점."""
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.0))

    sigmas = [0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2]
    imp_keys = [f"nli_s{s:g}" for s in sigmas]

    # Panel (a): 전체 10클래스 σ 스윕 ROAD 정답률
    ax = axes[0]
    sub = boot_scores[(boot_scores["subset"] == "all_10_classes") & (boot_scores["imputation"].isin(imp_keys))]
    ax.axvspan(0.125, 0.21, color="#eeeeee", alpha=0.85, zorder=0)
    ax.text(0.168, 0.715, "과도한 noise\n(Random 역전 OOD)", ha="center", va="top", fontsize=8.3, color="#555555")

    for r in RANKINGS:
        rsub = sub[sub["ranking"] == r].set_index("imputation").reindex(imp_keys)
        ys = rsub["estimate"].to_numpy()
        ls = "--" if r == "random" else "-"
        lw = 1.7 if r == "random" else 2.2
        ax.plot(sigmas, ys, label=LINE_LABELS[r], color=COLORS[r], marker=MARKERS[r],
                markersize=5.2, linestyle=ls, linewidth=lw)
    ax.axvline(0.01, color="#1f77b4", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axvline(0.10, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.text(0.013, 0.268, "Quantus\n(0.01)", fontsize=8.0, color="#1f77b4")
    ax.text(0.103, 0.268, "ROAD 논문\n(0.10)", fontsize=8.0, color="#d62728")

    ax.set_title("(a) NLI noise σ 스윕별 ROAD 정답률 (논문 눈금 k=10~90)")
    ax.set_xlabel("NLI noise 크기 σ")
    ax.set_ylabel("ROAD 정답률 (낮을수록 충실)")
    ax.set_xlim(-0.006, 0.208)
    ax.set_ylim(0.25, 0.745)
    ax.set_xticks([0.0, 0.03, 0.05, 0.1, 0.15, 0.2])
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)

    # Panel (b): Grad-CAM(L4/L3/L2) - IG 차이 + 95% Crossed Bootstrap CI
    ax = axes[1]
    psub = boot_pairs[(boot_pairs["subset"] == "all_10_classes") & (boot_pairs["imputation"].isin(imp_keys))]
    ax.axvspan(0.125, 0.21, color="#eeeeee", alpha=0.85, zorder=0)
    ax.axhline(0.0, color="black", linewidth=1.3, linestyle="-", zorder=2)
    ax.axvline(0.01, color="#1f77b4", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axvline(0.10, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8)

    pair_styles = [
        ("grad_cam_layer4 - integrated_gradients", "Grad-CAM L4 (8x8) - IG", "#b2182b", "o"),
        ("grad_cam_layer3 - integrated_gradients", "Grad-CAM L3 (4x4) - IG", "#e66101", "P"),
        ("grad_cam_layer2 - integrated_gradients", "Grad-CAM L2 (2x2) - IG", "#5e3c99", "v"),
    ]
    for pair_key, label, color, marker in pair_styles:
        dfp = psub[psub["pair"] == pair_key].set_index("imputation").reindex(imp_keys)
        est = dfp["estimate"].to_numpy()
        lo = dfp["lo95"].to_numpy()
        hi = dfp["hi95"].to_numpy()
        ax.plot(sigmas, est, label=label, color=color, marker=marker, markersize=6, linewidth=2.2, zorder=4)
        ax.fill_between(sigmas, lo, hi, color=color, alpha=0.16, zorder=3)

    ax.text(0.015, -0.136, "음수: Grad-CAM 우세 (IG에 복원 페널티)", fontsize=8.4, color="#333333")
    ax.text(0.015, 0.068, "양수: IG 우세 (95% CI > 0 -> 통계적 확실 역전)", fontsize=8.4, color="#333333")
    ax.set_title("(b) Grad-CAM - IG 차이 및 95% Bootstrap CI (블록 클수록 교차점 우측 이동)")
    ax.set_xlabel("NLI noise 크기 σ")
    ax.set_ylabel("ROAD 정답률 차이 (Grad-CAM - IG)")
    ax.set_xlim(-0.006, 0.208)
    ax.set_ylim(-0.148, 0.082)
    ax.set_xticks([0.0, 0.03, 0.05, 0.1, 0.15, 0.2])
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle(
        "Part B (v2): 자연 이미지 σ 스윕 및 Crossed Bootstrap 95% CI (4모델×1,000장, B=2,000)",
        y=1.03,
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "2_sigma_sweep_bootstrap_ci.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_example_fills(npz_path: Path) -> Path:
    """그림 3: 실제 CIFAR-10 자연 사진 3장(k=30%)의 NLI 복원 시각 비교 (발표 슬라이드용)."""
    z = np.load(npz_path)
    meta = json.loads(str(z["metadata_json"]))

    classes = ["cat", "airplane", "ship"]
    class_kr = {"cat": "고양이 (cat)", "airplane": "비행기 (airplane)", "ship": "배 (ship)"}
    ex_rankings = ["grad_cam_layer4", "grad_cam_layer3", "integrated_gradients", "saliency"]
    col_titles = [
        "원본 (clean image)",
        "Grad-CAM L4 (8x8)\n30% 삭제 후 NLI 복원",
        "Grad-CAM L3 (4x4)\n30% 삭제 후 NLI 복원",
        "IG (1x1)\n30% 삭제 후 NLI 복원",
        "Saliency (1x1)\n30% 삭제 후 NLI 복원",
    ]

    fig, axes = plt.subplots(len(classes), 5, figsize=(14.2, 8.8))

    for row_i, cname in enumerate(classes):
        orig = np.clip(z[f"orig_{cname}"].transpose(1, 2, 0), 0.0, 1.0)
        cmeta = meta[cname]

        ax0 = axes[row_i, 0]
        ax0.imshow(orig, interpolation="nearest")
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#cccccc")
        ax0.set_ylabel(f"{class_kr[cname]}\n(#{cmeta['pair_id']})", fontsize=10.5, fontweight="bold")
        ax0.set_xlabel(f"clean P = {cmeta['clean_p_correct']:.2f}", fontsize=9.0, color="#222222")
        if row_i == 0:
            ax0.set_title(col_titles[0], fontsize=10.2, fontweight="bold", pad=8)

        for col_j, rname in enumerate(ex_rankings, start=1):
            ax = axes[row_i, col_j]
            rec = np.clip(z[f"nli0_{cname}_{rname}"].transpose(1, 2, 0), 0.0, 1.0)
            rinfo = cmeta["rankings"][rname]
            ax.imshow(rec, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#cccccc")
            ax.set_xlabel(
                f"r={rinfo['pearson_r_erased']:.2f}, kept={100 * rinfo['neighbor_kept_frac']:.0f}%\n"
                f"P(0.01)={rinfo['p_nli_s0.01']:.2f} -> P(0.1)={rinfo['p_nli_s0.1']:.2f}",
                fontsize=8.6,
                color="#222222",
            )
            if row_i == 0:
                ax.set_title(col_titles[col_j], fontsize=10.2, fontweight="bold", pad=8)

    fig.suptitle(
        "실제 자연 이미지(clean CIFAR-10, negative_control-100) 30% 삭제 후 NLI 복원 비교",
        y=0.995,
        fontsize=13.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = FIGURES_DIR / "3_example_natural_fills.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    part_a = pd.read_csv(TABLES_DIR / "part_a_by_method_k.csv")
    boot_scores = pd.read_csv(TABLES_DIR / "part_b_bootstrap_scores.csv")
    boot_pairs = pd.read_csv(TABLES_DIR / "part_b_bootstrap_pairs.csv")

    paths = [
        plot_fig1_block_ladder(part_a),
        plot_fig2_sigma_sweep(boot_scores, boot_pairs),
        plot_fig3_example_fills(TABLES_DIR / "example_fills.npz"),
    ]
    for p in paths:
        print(f"저장 완료: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
