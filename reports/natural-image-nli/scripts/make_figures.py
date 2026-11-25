"""자연 이미지 NLI 검증 결과(`tables/*.csv`)로부터 보고서용 고해상도 그림 3장을 생성하는 스크립트.

사용법 (저장소 루트에서 실행):
    python reports/natural-image-nli/scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"

METHOD_ORDER = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency", "random"]
METHOD_LABELS = {
    "guided_backprop": "Guided Backprop",
    "grad_cam": "Grad-CAM",
    "integrated_gradients": "Integrated Gradients",
    "saliency": "Saliency",
    "random": "Random",
}
METHOD_COLORS = {
    "guided_backprop": "#2ca02c",
    "grad_cam": "#d62728",
    "integrated_gradients": "#1f77b4",
    "saliency": "#ff7f0e",
    "random": "#7f7f7f",
}
METHOD_MARKERS = {
    "guided_backprop": "s",
    "grad_cam": "o",
    "integrated_gradients": "^",
    "saliency": "D",
    "random": "x",
}


def setup_style() -> None:
    """한글 폰트(Malgun Gothic)와 깔끔한 학술 그래프 스타일을 설정한다."""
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
            "legend.fontsize": 8.8,
        }
    )


def plot_fig1_reconstruction(part_a: pd.DataFrame) -> Path:
    """그림 1: 자연 이미지에서 NLI(noise=0)의 삭제 기하·복원 상관계수·2D-FFT 주파수 오차 편향."""
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6))

    # Panel (a): 8-이웃 중 kept 비중
    ax = axes[0]
    for m in METHOD_ORDER:
        sub = part_a[part_a["ranking"] == m].groupby("k")["neighbor_kept_frac"]
        ks = sub.mean().index.to_numpy()
        mean = sub.mean().to_numpy()
        ls = "--" if m == "random" else "-"
        lw = 1.6 if m == "random" else 2.2
        ax.plot(ks, mean, label=METHOD_LABELS[m], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                markersize=5, linestyle=ls, linewidth=lw)
    ax.set_title("(a) 지운 픽셀 8-이웃 중 kept 비중")
    ax.set_xlabel("삭제 비율 k (%)")
    ax.set_ylabel("neighbor_kept_frac")
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks([5, 10, 20, 30, 40, 50, 70, 90])

    # Panel (b): 지운 영역 Pearson r (선형 픽셀 복원 정도)
    ax = axes[1]
    for m in METHOD_ORDER:
        sub = part_a[part_a["ranking"] == m].groupby("k")["pearson_r_erased"]
        ks = sub.mean().index.to_numpy()
        mean = sub.mean().to_numpy()
        lo, hi = sub.min().to_numpy(), sub.max().to_numpy()
        ls = "--" if m == "random" else "-"
        lw = 1.6 if m == "random" else 2.2
        ax.plot(ks, mean, label=METHOD_LABELS[m], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                markersize=5, linestyle=ls, linewidth=lw)
        if m != "random":
            ax.fill_between(ks, lo, hi, color=METHOD_COLORS[m], alpha=0.12)
    ax.set_title("(b) 지운 영역 NLI 복원 상관계수 (Pearson r)")
    ax.set_xlabel("삭제 비율 k (%)")
    ax.set_ylabel("Pearson r (높을수록 원본과 유사)")
    ax.set_ylim(0.30, 1.02)
    ax.set_xticks([5, 10, 20, 30, 40, 50, 70, 90])

    # Panel (c): 2D-FFT 저주파(LF) vs 고주파(HF) 상대 복원 오차 (전체 k 평균)
    ax = axes[2]
    methods_no_rand = ["saliency", "integrated_gradients", "guided_backprop", "grad_cam"]
    x = np.arange(len(methods_no_rand))
    width = 0.36
    lf_vals = [float(part_a[part_a["ranking"] == m]["lf_recon_error_rel"].mean()) for m in methods_no_rand]
    hf_vals = [float(part_a[part_a["ranking"] == m]["hf_recon_error_rel"].mean()) for m in methods_no_rand]

    bars_lf = ax.bar(x - width / 2, lf_vals, width, label="저주파 오차 (LF, 1≤r≤4)", color="#4c78a8", edgecolor="white")
    bars_hf = ax.bar(x + width / 2, hf_vals, width, label="고주파 오차 (HF, r>9)", color="#f58518", edgecolor="white")
    for bars in (bars_lf, bars_hf):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_title("(c) 2D-FFT 대역별 상대 복원 오차 (전체 k 평균)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Saliency", "IG", "Guided\nBackprop", "Grad-CAM"])
    ax.set_ylabel("상대 복원 오차 (낮을수록 잘 복원)")
    ax.set_ylim(0.0, 0.78)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    # 공통 범례 (a, b용)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.35, 1.02), ncol=5, frameon=False)
    fig.suptitle("Part A: 워터마크 없는 자연 이미지(clean CIFAR-10, 4모델×1,000장)에서 NLI 복원 편향",
                 y=1.08, fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "1_natural_nli_reconstruction.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_road_curves(part_b: pd.DataFrame) -> Path:
    """그림 2: 자연 이미지 ROAD 곡선(NLI σ=0.01 vs σ=0.1)과 4개 모델의 Grad-CAM − IG 역전."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))

    for ax, imp, title in (
        (axes[0], "nli_s0.01", "(a) NLI (σ = 0.01, Quantus 기본값)"),
        (axes[1], "nli_s0.1", "(b) NLI (σ = 0.1, ROAD 논문 기본값)"),
    ):
        sub_imp = part_b[part_b["imputation"] == imp]
        for m in METHOD_ORDER:
            g = sub_imp[sub_imp["ranking"] == m].groupby("k")["accuracy"]
            ks = g.mean().index.to_numpy()
            mean = g.mean().to_numpy()
            lo, hi = g.min().to_numpy(), g.max().to_numpy()
            ls = "--" if m == "random" else "-"
            lw = 1.6 if m == "random" else 2.2
            ax.plot(ks, mean, label=METHOD_LABELS[m], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                    markersize=5, linestyle=ls, linewidth=lw)
            if m != "random":
                ax.fill_between(ks, lo, hi, color=METHOD_COLORS[m], alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel("삭제 비율 k (%)")
        ax.set_ylabel("정답률 (낮을수록 충실)")
        ax.set_ylim(0.05, 0.96)
        ax.set_xticks([5, 10, 20, 30, 40, 50, 70, 90])

    # Panel (c): 모델별 Grad-CAM − IG 차이 변화 (ROAD 논문 눈금 k={10..90})
    ax = axes[2]
    paper = part_b[(part_b["k"] != 5) & (part_b["imputation"].isin(["nli_s0.01", "nli_s0.1"]))]
    piv = paper.pivot_table(index=["model_id", "imputation"], columns="ranking", values="accuracy", aggfunc="mean")
    piv["diff"] = piv["grad_cam"] - piv["integrated_gradients"]

    models = sorted(paper["model_id"].unique())
    y_pos = np.arange(len(models) + 1)
    y_labels = [m.replace("negative_control-", "NC-") for m in models] + ["4모델 평균"]

    v01 = [float(piv.loc[(m, "nli_s0.01"), "diff"]) for m in models]
    v10 = [float(piv.loc[(m, "nli_s0.1"), "diff"]) for m in models]
    v01.append(float(np.mean(v01)))
    v10.append(float(np.mean(v10)))

    ax.axvline(0.0, color="black", linewidth=1.2, linestyle="-", alpha=0.8)
    for i in range(len(y_pos)):
        lw = 2.8 if i == len(models) else 1.8
        ax.plot([v01[i], v10[i]], [y_pos[i], y_pos[i]], color="#555555", linewidth=lw, zorder=2)
    ax.scatter(v01, y_pos, color="#1f77b4", s=70, zorder=3, label="NLI σ = 0.01")
    ax.scatter(v10, y_pos, color="#d62728", s=75, marker="D", zorder=4, label="NLI σ = 0.1")

    for i in range(len(y_pos)):
        ax.text(v01[i], y_pos[i] - 0.22, f"{v01[i]:+.3f}", ha="center", va="bottom",
                fontsize=8.3, color="#1f77b4", fontweight="bold" if i == len(models) else "normal")
        ax.text(v10[i], y_pos[i] - 0.22, f"{v10[i]:+.3f}", ha="center", va="bottom",
                fontsize=8.3, color="#d62728", fontweight="bold" if i == len(models) else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels)
    ax.set_xlim(-0.118, 0.042)
    ax.set_ylim(len(models) + 0.65, -1.05)
    ax.set_xlabel("Grad-CAM - IG (음수: Grad-CAM 우세 / 양수: IG 우세)")
    ax.set_title("(c) σ 변화에 따른 Grad-CAM - IG 이동 (논문 눈금)")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.35, 1.02), ncol=5, frameon=False)
    fig.suptitle("Part B: 자연 이미지 ROAD 점수에서 σ = 0.01 vs σ = 0.1 비교 및 Grad-CAM ↔ IG 순위 역전",
                 y=1.08, fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "2_natural_road_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_mechanism_link(part_a: pd.DataFrame, part_b: pd.DataFrame, part_b_freq: pd.DataFrame) -> Path:
    """그림 3: 복원량(Pearson r)과 σ=0.01→0.1 하락폭의 비례 관계 및 주파수 분위수별 일관성."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel (a): Part A Pearson r vs Part B (NLI 0.01 - NLI 0.1) 정확도 하락폭
    ax = axes[0]
    a_mean = part_a.groupby("ranking")["pearson_r_erased"].mean()
    b_piv = part_b.pivot_table(index="ranking", columns="imputation", values="accuracy", aggfunc="mean")
    b_drop = b_piv["nli_s0.01"] - b_piv["nli_s0.1"]

    for m in METHOD_ORDER:
        x_val = float(a_mean[m])
        y_val = float(b_drop[m])
        ax.scatter(x_val, y_val, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], s=115, zorder=4)
        offsets_text = {
            "grad_cam": (-0.012, 0.016),
            "guided_backprop": (0.012, -0.015),
            "integrated_gradients": (0.012, -0.022),
            "saliency": (-0.095, 0.015),
            "random": (-0.115, 0.008),
        }
        dx, dy = offsets_text[m]
        ax.annotate(
            f"{METHOD_LABELS[m]}\n(r={x_val:.2f}, Δ={y_val:+.3f})",
            (x_val, y_val),
            xytext=(x_val + dx, y_val + dy),
            fontsize=8.5,
            color=METHOD_COLORS[m],
            fontweight="bold" if m in ("grad_cam", "integrated_gradients", "saliency") else "normal",
        )
    # 추세선
    xs = np.array([float(a_mean[m]) for m in METHOD_ORDER])
    ys = np.array([float(b_drop[m]) for m in METHOD_ORDER])
    coef = np.polyfit(xs, ys, 1)
    x_line = np.linspace(0.60, 0.96, 50)
    ax.plot(x_line, np.polyval(coef, x_line), color="#999999", linestyle="--", linewidth=1.3, zorder=2)
    corr = float(np.corrcoef(xs, ys)[0, 1])
    ax.text(0.615, 0.248, f"상관계수 r = {corr:.3f}", fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"})

    ax.set_title("(a) NLI 픽셀 복원량 vs σ=0.01→0.1 정확도 하락폭")
    ax.set_xlabel("Part A 지운 영역 복원 상관계수 (Pearson r)")
    ax.set_ylabel("정확도 하락폭: Acc(σ=0.01) - Acc(σ=0.1)")
    ax.set_xlim(0.60, 1.00)
    ax.set_ylim(0.03, 0.28)

    # Panel (b): 이미지 고주파 에너지 분위수별 Grad-CAM vs IG (σ=0.01 vs σ=0.1)
    ax = axes[1]
    groups = ["low_freq", "mid_freq", "high_freq"]
    g_labels = ["저주파 이미지\n(하위 1/3)", "중간 이미지\n(중간 1/3)", "고주파 이미지\n(상위 1/3)"]
    x = np.arange(len(groups))
    w = 0.19

    sub = part_b_freq[part_b_freq["k"] != 5]  # ROAD 논문 눈금 기준
    piv_f = sub.pivot_table(index="freq_group", columns=["imputation", "ranking"], values="accuracy", aggfunc="mean")

    series = [
        (("nli_s0.01", "grad_cam"), "Grad-CAM (σ=0.01)", "#d62728", 0.95),
        (("nli_s0.01", "integrated_gradients"), "IG (σ=0.01)", "#1f77b4", 0.95),
        (("nli_s0.1", "grad_cam"), "Grad-CAM (σ=0.1)", "#f4a582", 0.95),
        (("nli_s0.1", "integrated_gradients"), "IG (σ=0.1)", "#92c5de", 0.95),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for idx, (col, label, color, alpha) in enumerate(series):
        offset = offsets[idx]
        vals = [float(piv_f.loc[g, col]) for g in groups]
        bars = ax.bar(x + offset, vals, w, label=label, color=color, alpha=alpha, edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_title("(b) 이미지 주파수 분위수별 Grad-CAM vs IG (논문 눈금)")
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels)
    ax.set_ylabel("ROAD 정답률 (낮을수록 충실)")
    ax.set_ylim(0.25, 0.62)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("메커니즘 연결: NLI 복원이 큰 method일수록 σ=0.01에서 과대평가되며, 모든 주파수 구간에서 일관됨",
                 y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "3_sigma_shift_by_method.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    part_a = pd.read_csv(TABLES_DIR / "part_a_reconstruction_by_method_k.csv")
    part_b = pd.read_csv(TABLES_DIR / "part_b_road_by_method_k.csv")
    part_b_freq = pd.read_csv(TABLES_DIR / "part_b_road_by_freq_group.csv")

    paths = [
        plot_fig1_reconstruction(part_a),
        plot_fig2_road_curves(part_b),
        plot_fig3_mechanism_link(part_a, part_b, part_b_freq),
    ]
    for p in paths:
        print(f"저장 완료: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
