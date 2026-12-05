"""자연 이미지 주파수 대역-class confidence 검증(`tables/`)으로부터 발표용 고해상도 그림 3장을 생성한다.

사용법 (저장소 루트에서 실행):
    python reports/natural-image-freq-confidence/scripts/make_figures.py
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
    "integrated_gradients",
    "saliency",
]
SHORT_LABELS = {
    "grad_cam_layer4": "Grad-CAM\nL4 (8x8)",
    "grad_cam_layer3": "Grad-CAM\nL3 (4x4)",
    "grad_cam_layer2": "Grad-CAM\nL2 (2x2)",
    "integrated_gradients": "IG\n(1x1)",
    "saliency": "Saliency\n(1x1)",
}


def setup_style() -> None:
    """한글 폰트(Malgun Gothic)와 학술 스타일을 설정한다."""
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
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.4,
        }
    )


def plot_fig1_band_and_class(
    band_boot: pd.DataFrame,
    rcut_sweep: pd.DataFrame,
    class_sens: pd.DataFrame,
) -> Path:
    """그림 1: (a) 대역별 제거/유지 P(correct), (b) r_cut 스윕, (c) 10개 클래스별 LF vs HF 의존도."""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    # Panel (a): 대역별 제거/유지 P(correct) + 95% CI
    ax = axes[0]
    sub = band_boot[band_boot["subset"] == "all_10_classes"].set_index("condition")
    order = ["clean", "drop_LF", "drop_MF", "drop_HF", "only_MF", "only_HF", "only_LF"]
    labels = ["원본\n(Clean)", "LF 제거\n(drop LF)", "MF 제거\n(drop MF)", "HF 제거\n(drop HF)", "MF만\n(only MF)", "HF만\n(only HF)", "LF만\n(only LF)"]
    colors = ["#444444", "#54a24b", "#4c78a8", "#f58518", "#9ecae1", "#fdae6b", "#a1d99b"]
    vals = [float(sub.loc[c, "p_est"]) for c in order]
    lo = [float(sub.loc[c, "p_est"] - sub.loc[c, "p_lo95"]) for c in order]
    hi = [float(sub.loc[c, "p_hi95"] - sub.loc[c, "p_est"]) for c in order]
    x = np.arange(len(order))

    ax.bar(x, vals, yerr=[lo, hi], capsize=3.5, color=colors, edgecolor="white", width=0.62)
    for i, v in enumerate(vals):
        ax.text(x[i], v + hi[i] + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3)
    ax.axvline(3.5, color="#777777", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("평균 정답 확률 P(correct)")
    ax.set_title("(a) 주파수 대역 제거/유지 시 class confidence")

    # Panel (b): r_cut 스윕 (lowpass vs highpass_dc)
    ax = axes[1]
    sp = rcut_sweep.groupby(["filter_type", "r_cut"])["p_correct"].mean().unstack("filter_type")
    rcuts = sp.index.to_numpy()
    ax.plot(rcuts, sp["lowpass"].to_numpy(), marker="o", linewidth=2.2, color="#1f77b4", label="Low-pass (r <= r_cut, 저주파 유지)")
    ax.plot(rcuts, sp["highpass_dc"].to_numpy(), marker="s", linewidth=2.2, color="#d62728", label="High-pass (DC + r > r_cut, 저주파 제거)")
    ax.axvline(4.0, color="#54a24b", linestyle=":", linewidth=1.3)
    ax.axvline(9.0, color="#f58518", linestyle=":", linewidth=1.3)
    ax.text(4.2, 0.06, "LF 경계\n(r=4)", fontsize=8.0, color="#2e7d32")
    ax.text(9.2, 0.06, "MF/HF 경계\n(r=9)", fontsize=8.0, color="#c65d00")
    ax.set_xlabel("2D-FFT 차단 반지름 r_cut")
    ax.set_ylabel("평균 정답 확률 P(correct)")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 16])
    ax.set_title("(b) 차단 반지름 r_cut에 따른 Low-pass vs High-pass")
    ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.1)

    # Panel (c): 10개 클래스별 LF 제거 하락폭 vs HF 제거 하락폭
    ax = axes[2]
    cdf = class_sens.sort_values("lf_minus_hf_reliance", ascending=False).reset_index(drop=True)
    xc = np.arange(len(cdf))
    w = 0.37
    lf_imp = cdf["lf_drop_impact"].to_numpy()
    hf_imp = cdf["hf_drop_impact"].to_numpy()
    ax.bar(xc - w / 2, lf_imp, w, label="LF 제거 시 하락 (clean - drop_LF)", color="#54a24b", edgecolor="white")
    ax.bar(xc + w / 2, hf_imp, w, label="HF 제거 시 하락 (clean - drop_HF)", color="#f58518", edgecolor="white")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(cdf["class_name"].tolist(), rotation=35, ha="right", fontsize=8.5)
    ax.set_ylim(-0.04, 0.58)
    ax.set_ylabel("P(correct) 하락폭 (클수록 해당 대역 의존)")
    ax.set_title("(c) 클래스별 저주파 vs 고주파 의존도 (dog: LF형, frog: HF형)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)

    fig.suptitle(
        "Part 1: CIFAR-10 ResNet-18 (4모델 x 1,000장)에서 저주파(LF)·중주파(MF)·고주파(HF)가 class confidence에 미치는 영향",
        y=1.03,
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "1_freq_band_confidence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_transplant(part2_boot: pd.DataFrame) -> Path:
    """그림 2: ROAD NLI 주파수 대역 이식(mean_fill -> +LF/+HF/full) 및 NLI에서 대역 제거 시 낙폭."""
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0))
    sub = part2_boot[part2_boot["subset"] == "all_10_classes"]
    x = np.arange(len(RANKINGS))

    # Panel (a): mean_fill 대비 ΔP(correct) 회복량
    ax = axes[0]
    w = 0.20
    specs = [
        ("mean_plus_nli_LF", "+NLI LF만 이식 (1<=r<=4)", "#54a24b", -1.5 * w),
        ("mean_plus_nli_LF_MF", "+NLI LF+MF 이식 (1<=r<=9)", "#4c78a8", -0.5 * w),
        ("mean_plus_nli_HF", "+NLI HF만 이식 (r>9)", "#f58518", 0.5 * w),
        ("nli_s0", "NLI 전체 복원 (s=0)", "#b2182b", 1.5 * w),
    ]
    for vname, label, color, offset in specs:
        vsub = sub[sub["variant"] == vname].set_index("ranking").reindex(RANKINGS)
        ys = vsub["delta_p_est"].to_numpy()
        lo = (vsub["delta_p_est"] - vsub["delta_p_lo95"]).to_numpy()
        hi = (vsub["delta_p_hi95"] - vsub["delta_p_est"]).to_numpy()
        ax.bar(x + offset, ys, w, yerr=[lo, hi], capsize=2.5, label=label, color=color, edgecolor="white")

    ax.axvline(2.5, color="#666666", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[r] for r in RANKINGS])
    ax.set_ylim(0.0, 0.305)
    ax.set_ylabel("mean_fill 대비 P(correct) 상승량 (ΔP)")
    ax.set_title("(a) mean_fill에 NLI 주파수 대역을 이식했을 때의 confidence 회복")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    # Panel (b): nli_s0에서 LF만 제거 vs HF만 제거 시 하락폭
    ax = axes[1]
    nli_full = sub[sub["variant"] == "nli_s0"].set_index("ranking").reindex(RANKINGS)["p_est"].to_numpy()
    drop_lf = nli_full - sub[sub["variant"] == "nli_drop_LF"].set_index("ranking").reindex(RANKINGS)["p_est"].to_numpy()
    drop_hf = nli_full - sub[sub["variant"] == "nli_drop_HF"].set_index("ranking").reindex(RANKINGS)["p_est"].to_numpy()

    w2 = 0.36
    ax.bar(x - w2 / 2, drop_lf, w2, label="NLI에서 LF 제거 시 하락 (저주파 복원 기여)", color="#54a24b", edgecolor="white")
    ax.bar(x + w2 / 2, drop_hf, w2, label="NLI에서 HF 제거 시 하락 (산발 OOD 불연속 제거 포함)", color="#f58518", edgecolor="white")
    for i in range(len(RANKINGS)):
        ax.text(x[i] - w2 / 2, drop_lf[i] + 0.004, f"-{drop_lf[i]:.3f}", ha="center", va="bottom", fontsize=8.0, color="#2e7d32")
        ax.text(x[i] + w2 / 2, drop_hf[i] + 0.004, f"-{drop_hf[i]:.3f}", ha="center", va="bottom", fontsize=8.0, color="#c65d00")

    ax.axvline(2.5, color="#666666", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[r] for r in RANKINGS])
    ax.set_ylim(0.0, 0.245)
    ax.set_ylabel("NLI(s=0) 대비 P(correct) 하락폭")
    ax.set_title("(b) NLI 복원에서 LF 제거 시 산발형이 블록형보다 4.7배 크게 하락")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    fig.suptitle(
        "Part 2: ROAD NLI 주파수 대역 이식 검증 (4모델 x 1,000장, 논문 눈금 k=10~90%)",
        y=1.03,
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "2_nli_freq_transplant.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_photo_examples(npz_path: Path) -> Path:
    """그림 3: 저주파 의존형(dog, truck) vs 고주파 의존형(bird, airplane) 실제 CIFAR-10 대비 사진 4장."""
    z = np.load(npz_path)
    meta = json.loads(str(z["metadata_json"]))
    tags = ["lf_0", "lf_1", "hf_0", "hf_1"]
    row_prefix = {
        "lf_0": "저주파 의존 #1",
        "lf_1": "저주파 의존 #2",
        "hf_0": "고주파 의존 #1",
        "hf_1": "고주파 의존 #2",
    }
    col_titles = [
        "원본 (Clean)",
        "고주파 제거 (drop HF)\n저주파·중주파 유지",
        "저주파 제거 (drop LF)\n중주파·고주파 유지",
        "Grad-CAM L4 (8x8)\n30% 삭제 후 NLI 복원",
        "IG (1x1)\n30% 삭제 후 NLI 복원",
    ]

    fig, axes = plt.subplots(len(tags), 5, figsize=(14.4, 10.6))

    def _p_color(p: float) -> str:
        if p >= 0.70:
            return "#1b7837"
        if p <= 0.20:
            return "#b2182b"
        return "#333333"

    for row_i, tag in enumerate(tags):
        info = meta[tag]
        cname = info["class_name"]
        pid = info["pair_id"]

        panels = [
            (z[f"{tag}_orig"], f"P = {info['p_clean']:.3f}"),
            (z[f"{tag}_drop_HF"], f"P = {info['p_drop_HF']:.3f}"),
            (z[f"{tag}_drop_LF"], f"P = {info['p_drop_LF']:.3f}"),
            (z[f"{tag}_grad_cam_layer4_nli0"], f"NLI P = {info['p_grad_cam_layer4_nli0']:.3f}\n(mean P = {info['p_grad_cam_layer4_mean']:.2f})"),
            (z[f"{tag}_integrated_gradients_nli0"], f"NLI P = {info['p_integrated_gradients_nli0']:.3f}\n(mean P = {info['p_integrated_gradients_mean']:.2f})"),
        ]
        p_vals = [
            info["p_clean"],
            info["p_drop_HF"],
            info["p_drop_LF"],
            info["p_grad_cam_layer4_nli0"],
            info["p_integrated_gradients_nli0"],
        ]

        for col_i, (img_chw, caption) in enumerate(panels):
            ax = axes[row_i, col_i]
            img_hwc = np.clip(np.transpose(img_chw, (1, 2, 0)), 0.0, 1.0)
            ax.imshow(img_hwc, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#cccccc")
                sp.set_linewidth(0.8)

            if row_i == 0:
                ax.set_title(col_titles[col_i], fontsize=9.8, fontweight="bold", pad=8)
            if col_i == 0:
                ax.set_ylabel(
                    f"{row_prefix[tag]}\n{cname} (#{pid})",
                    fontsize=9.6,
                    fontweight="bold",
                    color="#1b5e20" if tag.startswith("lf") else "#bf360c",
                    labelpad=8,
                )
            ax.set_xlabel(caption, fontsize=8.7, fontweight="bold", color=_p_color(p_vals[col_i]), labelpad=4)

    fig.suptitle(
        "실제 CIFAR-10 대비 예시: 저주파 의존 사진(위 2줄) vs 고주파 의존 사진(아래 2줄)의 주파수 제거 및 NLI 복원 반응",
        y=1.01,
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "3_lf_vs_hf_photo_examples.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    band_boot = pd.read_csv(TABLES_DIR / "part1_band_bootstrap.csv")
    rcut_sweep = pd.read_csv(TABLES_DIR / "part1_rcut_sweep.csv")
    class_sens = pd.read_csv(TABLES_DIR / "class_freq_sensitivity.csv")
    part2_boot = pd.read_csv(TABLES_DIR / "part2_transplant_bootstrap.csv")

    f1 = plot_fig1_band_and_class(band_boot, rcut_sweep, class_sens)
    f2 = plot_fig2_transplant(part2_boot)
    f3 = plot_fig3_photo_examples(TABLES_DIR / "freq_examples.npz")
    print(f"그림 생성 완료:\n  - {f1}\n  - {f2}\n  - {f3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
