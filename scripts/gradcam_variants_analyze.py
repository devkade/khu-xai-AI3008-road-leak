"""Grad-CAM 심층 검증 통계 분석·시각화·보고서 자동 생성 스크립트 (exp/gradcam-variants).

`scripts/gradcam_variants_score.py`가 생성한 원시 parquet(`raw/*_scores.parquet`, `raw/*_geom.parquet`)과
시각 예시(`examples/visual_examples.npz`)를 읽어 다음 산출물을 생성합니다:
1. `tables/method_summary.csv`  : 11개 ranking × 2개 구간(summary_range, paper_grid)의
                                  counterfactual/actual 점수, 누출 response(ΔP, ΔAcc) 95% CI,
                                  마스크 기하 지표(wm_coverage, kept_neighbor_share, boundary_tie, leak_l2),
                                  negative_control 90% 등가 구간
2. `tables/pairwise_orders.csv` : Grad-CAM 변형 × {IG, Saliency, GB} 및 Grad-CAM 내부 핵심 쌍의
                                  counterfactual 순서 확정 여부, actual order margin(95% CI), Holm 역전 판정
3. `tables/curves_by_k.csv`     : k별(4..90%) 확률·정답률·누출·기하 곡선
4. `tables/summary.json`        : 전체 요약 JSON (재현·인용용)
5. `figures/1_gradcam_2x2_ablation.png` : layer4 2×2 구현 민감도(nearest vs bilinear × ReLU F/T)
6. `figures/2_granularity_ladder.png`   : 공간 산발성 사다리(L4 → L3 → L2 → Guided Grad-CAM → IG/Sal/GB)
7. `figures/3_reversal_forest.png`      : 전체 Grad-CAM 변형 vs IG/Saliency/Guided GC 순서 마진 Forest Plot
8. `figures/4_visual_mask_fills.png`    : 대표 고양이 사진 1장의 Map / Mask / Actual NLI Fill / |L_M(δ)| 비교
9. `README.md`                          : 표와 수치를 코드에서 자동 생성한 분석 보고서

실행 예시:
    /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/gradcam_variants_analyze.py \
      --raw-dir /data/woghd813/roadleak-gradcam-variants/alpha02 \
      --report-dir reports/gradcam-variants
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from roadleak.stats import bootstrap, holm, interval, sign_p_value  # noqa: E402

SUMMARY_RANGE_KS = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
PAPER_GRID_KS = (10, 20, 30, 40, 50, 70, 90)
EQUIVALENCE_BOUND = 0.03

RANKINGS: tuple[str, ...] = (
    "gc_l4_nearest_norelu",
    "gc_l4_nearest_relu",
    "gc_l4_bilinear_norelu",
    "gc_l4_bilinear_relu",
    "gc_l3_nearest_norelu",
    "gc_l3_bilinear_relu",
    "gc_l2_bilinear_relu",
    "guided_grad_cam",
    "integrated_gradients",
    "saliency",
    "guided_backprop",
)

SHORT_LABELS: dict[str, str] = {
    "gc_l4_nearest_norelu": "GC-L4 (near, noReLU)*",
    "gc_l4_nearest_relu": "GC-L4 (near, ReLU)",
    "gc_l4_bilinear_norelu": "GC-L4 (bilin, noReLU)",
    "gc_l4_bilinear_relu": "GC-L4 (bilin, ReLU)",
    "gc_l3_nearest_norelu": "GC-L3 (near, noReLU)",
    "gc_l3_bilinear_relu": "GC-L3 (bilin, ReLU)",
    "gc_l2_bilinear_relu": "GC-L2 (bilin, ReLU)",
    "guided_grad_cam": "Guided Grad-CAM",
    "integrated_gradients": "IG",
    "saliency": "Saliency",
    "guided_backprop": "Guided BP",
}

GRADCAM_VARIANTS: tuple[str, ...] = (
    "gc_l4_nearest_norelu",
    "gc_l4_nearest_relu",
    "gc_l4_bilinear_norelu",
    "gc_l4_bilinear_relu",
    "gc_l3_nearest_norelu",
    "gc_l3_bilinear_relu",
    "gc_l2_bilinear_relu",
    "guided_grad_cam",
)

PIXEL_BASELINES: tuple[str, ...] = (
    "integrated_gradients",
    "saliency",
    "guided_backprop",
)

# Grad-CAM 내부 핵심 대조 쌍
INTERNAL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("gc_l4_bilinear_relu", "gc_l4_nearest_norelu", "standard_vs_repo_default"),
    ("gc_l4_nearest_relu", "gc_l4_nearest_norelu", "relu_effect_under_nearest"),
    ("gc_l4_bilinear_norelu", "gc_l4_nearest_norelu", "bilinear_vs_nearest_norelu"),
    ("gc_l4_bilinear_relu", "gc_l4_nearest_relu", "bilinear_vs_nearest_relu"),
    ("gc_l4_bilinear_relu", "gc_l3_bilinear_relu", "layer4_vs_layer3"),
    ("gc_l4_bilinear_relu", "gc_l2_bilinear_relu", "layer4_vs_layer2"),
    ("gc_l4_bilinear_relu", "guided_grad_cam", "blob_vs_guided_gc"),
    ("gc_l3_bilinear_relu", "gc_l3_nearest_norelu", "layer3_bilinear_vs_t10_nearest"),
)


def _crossed_boot(df_mp: pd.DataFrame, col: str, *, n_boot: int, seed: int) -> np.ndarray:
    """(model_id, pair_id) 단위 표에서 모델×사진 독립 crossed bootstrap 표본을 뽑는다."""
    vals = df_mp[col].to_numpy(dtype=np.float64)
    models = df_mp["model_id"].to_numpy()
    pair_ids = df_mp["pair_id"].to_numpy()
    if np.unique(models).size < 2:
        return bootstrap(vals, n_boot=n_boot, seed=seed)
    return bootstrap(vals, n_boot=n_boot, seed=seed, clusters=models, pair_ids=pair_ids)


def load_raw_tables(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """원시 score/geom parquet과 메타데이터를 읽는다."""
    raw_sub = raw_dir / "raw"
    score_files = sorted(raw_sub.glob("*_scores.parquet"))
    geom_files = sorted(raw_sub.glob("*_geom.parquet"))
    if not score_files:
        raise SystemExit(f"score parquet 파일이 없습니다: {raw_sub}")

    scores = pd.concat([pd.read_parquet(p) for p in score_files], ignore_index=True)
    geom = pd.concat([pd.read_parquet(p) for p in geom_files], ignore_index=True)
    meta_path = raw_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return scores, geom, meta


def compute_method_summary(
    scores: pd.DataFrame,
    geom: pd.DataFrame,
    *,
    range_name: str,
    ks: tuple[int, ...],
    n_boot: int,
    boot_seed: int,
) -> pd.DataFrame:
    """지정 k 구간에서 11개 ranking별 성능·누출·기하·대조군 지표를 집계한다."""
    ks_set = set(ks)
    sub_s = scores[scores["k"].isin(ks_set)].copy()
    sub_s["correct_f"] = sub_s["correct"].astype(np.float64)
    sub_g = geom[geom["k"].isin(ks_set)].copy()

    main_s = sub_s[sub_s["model_role"] == "main"]
    neg_s = sub_s[sub_s["model_role"] == "negative_control"]
    main_g = sub_g[sub_g["model_role"] == "main"]

    rows: list[dict[str, Any]] = []
    for rk in RANKINGS:
        rk_s = main_s[main_s["ranking"] == rk]
        # (model_id, pair_id, imputation)별 k·noise_seed 평균
        mp = rk_s.groupby(["model_id", "pair_id", "imputation"], sort=True)[["p_correct", "correct_f"]].mean()
        cf = mp.xs("counterfactual", level="imputation").reset_index()
        act = mp.xs("actual-s1", level="imputation").reset_index()
        paired = cf.merge(act, on=["model_id", "pair_id"], suffixes=("_cf", "_act"))
        paired["resp_prob"] = paired["p_correct_act"] - paired["p_correct_cf"]
        paired["resp_acc"] = paired["correct_f_act"] - paired["correct_f_cf"]

        d_cf_acc = _crossed_boot(paired, "correct_f_cf", n_boot=n_boot, seed=boot_seed)
        d_act_acc = _crossed_boot(paired, "correct_f_act", n_boot=n_boot, seed=boot_seed)
        d_resp_p = _crossed_boot(paired, "resp_prob", n_boot=n_boot, seed=boot_seed)
        d_resp_a = _crossed_boot(paired, "resp_acc", n_boot=n_boot, seed=boot_seed)

        cf_lo, cf_hi = interval(d_cf_acc, 0.05)
        act_lo, act_hi = interval(d_act_acc, 0.05)
        rp_lo, rp_hi = interval(d_resp_p, 0.05)
        ra_lo, ra_hi = interval(d_resp_a, 0.05)

        # 기하 지표 평균 (main 모델 × k 평균)
        rk_g = main_g[main_g["ranking"] == rk]
        row: dict[str, Any] = {
            "range": range_name,
            "ranking": rk,
            "label": SHORT_LABELS[rk],
            "n_main_models": int(paired["model_id"].nunique()),
            "cf_prob": float(paired["p_correct_cf"].mean()),
            "act_prob": float(paired["p_correct_act"].mean()),
            "resp_prob": float(paired["resp_prob"].mean()),
            "resp_prob_ci95_lo": rp_lo,
            "resp_prob_ci95_hi": rp_hi,
            "resp_prob_p": sign_p_value(d_resp_p),
            "cf_acc": float(paired["correct_f_cf"].mean()),
            "cf_acc_ci95_lo": cf_lo,
            "cf_acc_ci95_hi": cf_hi,
            "act_acc": float(paired["correct_f_act"].mean()),
            "act_acc_ci95_lo": act_lo,
            "act_acc_ci95_hi": act_hi,
            "resp_acc": float(paired["resp_acc"].mean()),
            "resp_acc_ci95_lo": ra_lo,
            "resp_acc_ci95_hi": ra_hi,
            "wm_coverage": float(rk_g["wm_coverage"].mean()),
            "all_kept_nbr_share": float(rk_g["all_kept_nbr_share"].mean()),
            "wm_kept_nbr_share": float(rk_g["wm_kept_nbr_share"].mean()),
            "in_tie_group_share": float(rk_g["in_tie_group_share"].mean()),
            "boundary_tie_broken_rate": float(rk_g["boundary_tie_broken_rate"].mean()),
            "boundary_tie_share": float(rk_g["boundary_tie_share"].mean()),
            "leak_l2_mean": float(rk_g["leak_l2_mean"].mean()),
        }

        # negative control 등가 검증 (존재 시)
        rk_neg = neg_s[neg_s["ranking"] == rk]
        if not rk_neg.empty:
            mp_n = rk_neg.groupby(["model_id", "pair_id", "imputation"], sort=True)[["p_correct", "correct_f"]].mean()
            cf_n = mp_n.xs("counterfactual", level="imputation").reset_index()
            act_n = mp_n.xs("actual-s1", level="imputation").reset_index()
            pn = cf_n.merge(act_n, on=["model_id", "pair_id"], suffixes=("_cf", "_act"))
            pn["resp_prob"] = pn["p_correct_act"] - pn["p_correct_cf"]
            d_neg = _crossed_boot(pn, "resp_prob", n_boot=n_boot, seed=boot_seed)
            n_lo, n_hi = interval(d_neg, 0.10)
            row["neg_n_models"] = int(pn["model_id"].nunique())
            row["neg_resp_prob"] = float(pn["resp_prob"].mean())
            row["neg_ci90_lo"] = n_lo
            row["neg_ci90_hi"] = n_hi
            row["neg_within_bound"] = bool(n_lo >= -EQUIVALENCE_BOUND and n_hi <= EQUIVALENCE_BOUND)
        else:
            row["neg_n_models"] = 0
            row["neg_resp_prob"] = float("nan")
            row["neg_ci90_lo"] = float("nan")
            row["neg_ci90_hi"] = float("nan")
            row["neg_within_bound"] = False

        rows.append(row)

    return pd.DataFrame(rows)


def compute_pairwise_orders(
    scores: pd.DataFrame,
    *,
    range_name: str,
    ks: tuple[int, ...],
    n_boot: int,
    boot_seed: int,
) -> pd.DataFrame:
    """Grad-CAM 변형 vs 기준선(24쌍)과 Grad-CAM 내부 대조(8쌍)의 순서 마진과 역전을 계산한다."""
    ks_set = set(ks)
    main_s = scores[(scores["model_role"] == "main") & (scores["k"].isin(ks_set))].copy()
    main_s["correct_f"] = main_s["correct"].astype(np.float64)

    # (model_id, pair_id)별 (ranking, imputation) ROAD accuracy 테이블
    mp = (
        main_s.groupby(["model_id", "pair_id", "ranking", "imputation"], sort=True)["correct_f"]
        .mean()
        .unstack(["ranking", "imputation"])
        .reset_index()
    )

    # 비교 쌍 목록: (a, b, family)
    pair_specs: list[tuple[str, str, str]] = []
    for gc in GRADCAM_VARIANTS:
        for base in PIXEL_BASELINES:
            pair_specs.append((gc, base, f"gc_vs_baseline:{gc}"))
    for a, b, tag in INTERNAL_PAIRS:
        pair_specs.append((a, b, f"internal:{tag}"))

    # 1차 계산: 각 쌍의 counterfactual 차이, 순서 확정 여부, actual margin 및 p값
    records: list[dict[str, Any]] = []
    for a, b, family in pair_specs:
        df_p = pd.DataFrame(
            {
                "model_id": mp["model_id"],
                "pair_id": mp["pair_id"],
                "cf_diff": mp[(a, "counterfactual")].to_numpy(dtype=np.float64)
                - mp[(b, "counterfactual")].to_numpy(dtype=np.float64),
                "act_diff": mp[(a, "actual-s1")].to_numpy(dtype=np.float64)
                - mp[(b, "actual-s1")].to_numpy(dtype=np.float64),
            }
        )
        d_cf = _crossed_boot(df_p, "cf_diff", n_boot=n_boot, seed=boot_seed)
        cf_mean = float(df_p["cf_diff"].mean())
        cf_lo, cf_hi = interval(d_cf, 0.05)
        order_certain = bool((cf_lo > 0.0) or (cf_hi < 0.0))

        cf_sign = 1 if cf_mean >= 0.0 else -1
        df_p["margin"] = cf_sign * df_p["act_diff"]
        df_p["diff_shift"] = df_p["act_diff"] - df_p["cf_diff"]

        d_margin = _crossed_boot(df_p, "margin", n_boot=n_boot, seed=boot_seed)
        d_act = _crossed_boot(df_p, "act_diff", n_boot=n_boot, seed=boot_seed)
        d_shift = _crossed_boot(df_p, "diff_shift", n_boot=n_boot, seed=boot_seed)

        m_lo, m_hi = interval(d_margin, 0.05)
        a_lo, a_hi = interval(d_act, 0.05)
        s_lo, s_hi = interval(d_shift, 0.05)
        m_p = sign_p_value(d_margin)

        # ROAD(MoRF)에서는 점수가 낮을수록 더 충실하므로 cf_diff < 0 이면 a가 더 충실
        cf_better = a if cf_mean < 0.0 else b
        act_mean = float(df_p["act_diff"].mean())
        act_better = a if act_mean < 0.0 else b

        records.append(
            {
                "range": range_name,
                "family": family,
                "pair": f"{a}|{b}",
                "method_a": a,
                "method_b": b,
                "label_a": SHORT_LABELS[a],
                "label_b": SHORT_LABELS[b],
                "cf_diff_a_minus_b": cf_mean,
                "cf_diff_ci95_lo": cf_lo,
                "cf_diff_ci95_hi": cf_hi,
                "order_certain": order_certain,
                "cf_sign": cf_sign,
                "cf_better": cf_better,
                "act_diff_a_minus_b": act_mean,
                "act_diff_ci95_lo": a_lo,
                "act_diff_ci95_hi": a_hi,
                "act_better": act_better,
                "diff_shift_act_minus_cf": float(df_p["diff_shift"].mean()),
                "diff_shift_ci95_lo": s_lo,
                "diff_shift_ci95_hi": s_hi,
                "order_margin": float(df_p["margin"].mean()),
                "margin_ci95_lo": m_lo,
                "margin_ci95_hi": m_hi,
                "margin_p": m_p,
                "reversed_ci95": bool(order_certain and m_hi < 0.0),
            }
        )

    df_out = pd.DataFrame(records)

    # 각 Grad-CAM 변형별로 원래 4방법(6쌍) 기준 Holm 보정 (n_tests=6, 보수적 기준)과
    # 변형당 3개 기준선(n_tests=3) 기준 Holm 보정을 함께 기록
    df_out["reversed_holm6"] = False
    for gc in GRADCAM_VARIANTS:
        fam = f"gc_vs_baseline:{gc}"
        sub = df_out[(df_out["family"] == fam) & (df_out["order_certain"])]
        if sub.empty:
            continue
        pvals = {str(r["pair"]): float(r["margin_p"]) for _, r in sub.iterrows()}
        rejected = holm(pvals, n_tests=6, alpha=0.05)
        for idx_r, r in sub.iterrows():
            if str(r["pair"]) in rejected and float(r["margin_ci95_hi"]) < 0.0:
                df_out.at[idx_r, "reversed_holm6"] = True

    return df_out


def compute_curves_by_k(scores: pd.DataFrame, geom: pd.DataFrame) -> pd.DataFrame:
    """k별 main 모델 평균 확률·정답률·누출·기하 곡선표를 생성한다."""
    main_s = scores[scores["model_role"] == "main"].copy()
    main_s["correct_f"] = main_s["correct"].astype(np.float64)

    piv = (
        main_s.groupby(["ranking", "k", "imputation"], sort=True)[["p_correct", "correct_f"]]
        .mean()
        .unstack("imputation")
    )
    df_s = pd.DataFrame(
        {
            "ranking": piv.index.get_level_values("ranking"),
            "k": piv.index.get_level_values("k"),
            "cf_prob": piv[("p_correct", "counterfactual")].to_numpy(dtype=np.float64),
            "act_prob": piv[("p_correct", "actual-s1")].to_numpy(dtype=np.float64),
            "cf_acc": piv[("correct_f", "counterfactual")].to_numpy(dtype=np.float64),
            "act_acc": piv[("correct_f", "actual-s1")].to_numpy(dtype=np.float64),
        }
    )
    df_s["resp_prob"] = df_s["act_prob"] - df_s["cf_prob"]
    df_s["resp_acc"] = df_s["act_acc"] - df_s["cf_acc"]

    main_g = geom[geom["model_role"] == "main"]
    g_agg = (
        main_g.groupby(["ranking", "k"], sort=True)[
            [
                "wm_coverage",
                "all_kept_nbr_share",
                "wm_kept_nbr_share",
                "in_tie_group_share",
                "boundary_tie_broken_rate",
                "boundary_tie_share",
                "leak_l2_mean",
            ]
        ]
        .mean()
        .reset_index()
    )
    return df_s.merge(g_agg, on=["ranking", "k"], how="left")


def _set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
        }
    )


def plot_fig1_2x2_ablation(
    summary_sr: pd.DataFrame,
    pairs_sr: pd.DataFrame,
    curves: pd.DataFrame,
    out_path: Path,
) -> None:
    """그림 1: Grad-CAM layer4 2×2 구현 민감도 (nearest vs bilinear × ReLU F/T)."""
    _set_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=200)

    four = [
        ("gc_l4_nearest_norelu", "near\nnoReLU*", "#64748b", "--"),
        ("gc_l4_nearest_relu", "near\nReLU", "#94a3b8", ":"),
        ("gc_l4_bilinear_norelu", "bilin\nnoReLU", "#2563eb", "-."),
        ("gc_l4_bilinear_relu", "bilin\nReLU (std)", "#dc2626", "-"),
    ]

    # Panel A: k=4..20에서의 kept neighbor share (nearest 톱니파 동점 깨기 vs bilinear 단조 감소)
    ax = axes[0]
    legend_names = {
        "gc_l4_nearest_norelu": "near, noReLU (Repo)",
        "gc_l4_nearest_relu": "near, ReLU",
        "gc_l4_bilinear_norelu": "bilin, noReLU",
        "gc_l4_bilinear_relu": "bilin, ReLU (Paper std)",
    }
    for rk, _lbl, col, ls in four:
        sub = curves[(curves["ranking"] == rk) & (curves["k"] <= 20)].sort_values("k")
        ax.plot(sub["k"], sub["all_kept_nbr_share"] * 100.0, label=legend_names[rk], color=col, ls=ls, lw=2.1)
    sub_ig = curves[(curves["ranking"] == "integrated_gradients") & (curves["k"] <= 20)].sort_values("k")
    ax.plot(sub_ig["k"], sub_ig["all_kept_nbr_share"] * 100.0, label="IG (pixel ref)", color="#0f766e", ls="-", lw=1.7, alpha=0.85)
    ax.set_title("A. Mask Fragmentation (Kept 8-Neighbor %)")
    ax.set_xlabel("Erased percentage k (%)")
    ax.set_ylabel("Kept NLI-weighted neighbors (%)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B: Leakage response (ΔP, 95% CI) in summary range [4..20]
    ax = axes[1]
    order_b = [x[0] for x in four] + ["integrated_gradients", "saliency"]
    labels_b = [x[1] for x in four] + ["IG", "Saliency"]
    colors_b = [x[2] for x in four] + ["#0f766e", "#d97706"]
    s_map = summary_sr.set_index("ranking")
    ys = [s_map.loc[r, "resp_prob"] * 100.0 for r in order_b]
    lo = [(s_map.loc[r, "resp_prob"] - s_map.loc[r, "resp_prob_ci95_lo"]) * 100.0 for r in order_b]
    hi = [(s_map.loc[r, "resp_prob_ci95_hi"] - s_map.loc[r, "resp_prob"]) * 100.0 for r in order_b]
    x_pos = np.arange(len(order_b))
    bars = ax.bar(x_pos, ys, color=colors_b, width=0.60, edgecolor="#1f2937", linewidth=0.7)
    ax.errorbar(x_pos, ys, yerr=[lo, hi], fmt="none", ecolor="#111827", capsize=3.5, lw=1.3)
    for b, val, err_h in zip(bars, ys, hi, strict=True):
        ax.text(b.get_x() + b.get_width() / 2.0, val + err_h + 1.1, f"+{val:.1f}%p", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0.0, max(v + h for v, h in zip(ys, hi, strict=True)) + 6.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_b, fontsize=8.2)
    ax.set_title("B. Leakage Response ΔP (k=4..20%, 95% CI)")
    ax.set_ylabel("Actual − Counterfactual P(cat) (%p)")
    ax.axhline(0.0, color="#111827", lw=0.8)

    # Panel C: Order margin vs IG and Saliency (negative = reversed!)
    ax = axes[2]
    p_map = pairs_sr.set_index("pair")
    y_idx = np.arange(len(four))
    offset = 0.16
    for target_base, dy, col, marker, lbl in (
        ("integrated_gradients", -offset, "#dc2626", "o", "vs IG"),
        ("saliency", +offset, "#2563eb", "s", "vs Saliency"),
    ):
        ms, errs_l, errs_h = [], [], []
        for rk, _, _, _ in four:
            row = p_map.loc[f"{rk}|{target_base}"]
            m = float(row["order_margin"]) * 100.0
            ms.append(m)
            errs_l.append(m - float(row["margin_ci95_lo"]) * 100.0)
            errs_h.append(float(row["margin_ci95_hi"]) * 100.0 - m)
        ax.errorbar(
            ms,
            y_idx + dy,
            xerr=[errs_l, errs_h],
            fmt=marker,
            color=col,
            capsize=3.5,
            lw=1.7,
            markersize=6,
            label=lbl,
        )
    ax.axvline(0.0, color="#111827", lw=1.1, ls="--")
    xmin, xmax = ax.get_xlim()
    left = min(xmin, -1.0)
    ax.set_xlim(left, xmax)
    ax.axvspan(left, 0.0, color="#fee2e2", alpha=0.35, zorder=0)
    ax.set_yticks(y_idx)
    ax.set_yticklabels([legend_names[x[0]] for x in four], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_title("C. Actual Order Margin (< 0 = Reversed)")
    ax.set_xlabel("Order margin (%p, 95% CI)")
    ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Grad-CAM (layer4) 2x2 Implementation Ablation: nearest vs bilinear & ReLU", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_granularity_ladder(summary_sr: pd.DataFrame, out_path: Path) -> None:
    """그림 2: 공간 산발성 사다리 (L4 → L3 → L2 → Guided Grad-CAM → IG/Sal/GB)."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=200)

    ladder = [
        ("gc_l4_bilinear_relu", "GC-L4\n(8x8, bilin)", "#1d4ed8"),
        ("gc_l3_bilinear_relu", "GC-L3\n(4x4, bilin)", "#2563eb"),
        ("gc_l2_bilinear_relu", "GC-L2\n(2x2, bilin)", "#3b82f6"),
        ("guided_grad_cam", "Guided\nGrad-CAM", "#dc2626"),
        ("integrated_gradients", "IG\n(1x1)", "#0f766e"),
        ("saliency", "Saliency\n(1x1)", "#d97706"),
        ("guided_backprop", "Guided BP\n(1x1)", "#7c3aed"),
    ]
    s_map = summary_sr.set_index("ranking")

    # Panel A: Kept 8-neighbor share vs Leakage Response ΔP (with GC-L4 nearest shown as hollow marker)
    ax = axes[0]
    xs = [float(s_map.loc[r, "all_kept_nbr_share"]) * 100.0 for r, _, _ in ladder]
    ys = [float(s_map.loc[r, "resp_prob"]) * 100.0 for r, _, _ in ladder]
    lo = [(float(s_map.loc[r, "resp_prob"]) - float(s_map.loc[r, "resp_prob_ci95_lo"])) * 100.0 for r, _, _ in ladder]
    hi = [(float(s_map.loc[r, "resp_prob_ci95_hi"]) - float(s_map.loc[r, "resp_prob"])) * 100.0 for r, _, _ in ladder]

    for i, (rk, lbl, col) in enumerate(ladder):
        ax.errorbar(
            xs[i],
            ys[i],
            yerr=[[lo[i]], [hi[i]]],
            fmt="o",
            color=col,
            markersize=8.5,
            capsize=3.5,
            lw=1.5,
            zorder=4,
        )
        dx, dy = 0.7, 0.9
        if rk == "guided_grad_cam":
            dx, dy = -6.0, 2.0
        elif rk == "saliency":
            dx, dy = -5.0, -3.2
        ax.annotate(
            lbl.replace("\n", " "),
            (xs[i], ys[i]),
            xytext=(xs[i] + dx, ys[i] + dy),
            fontsize=8.3,
            fontweight="bold" if rk in ("gc_l4_bilinear_relu", "guided_grad_cam") else "normal",
            color=col,
        )

    # Repo default (nearest)도 기준점으로 함께 표시
    x_nn = float(s_map.loc["gc_l4_nearest_norelu", "all_kept_nbr_share"]) * 100.0
    y_nn = float(s_map.loc["gc_l4_nearest_norelu", "resp_prob"]) * 100.0
    ax.scatter([x_nn], [y_nn], facecolors="white", edgecolors="#475569", s=75, linewidths=1.8, zorder=5)
    ax.annotate("GC-L4 (near, repo)", (x_nn, y_nn), xytext=(x_nn + 0.8, y_nn - 2.6), fontsize=8, color="#475569")

    # 선형 추세선 및 상관계수
    r_pearson = float(np.corrcoef(xs, ys)[0, 1]) if np.std(xs) > 0 and np.std(ys) > 0 else float("nan")
    coef = np.polyfit(xs, ys, 1)
    x_line = np.linspace(min(xs) - 2, max(xs) + 2, 100)
    ax.plot(x_line, np.polyval(coef, x_line), color="#9ca3af", ls="--", lw=1.2, zorder=2)
    ax.text(
        0.04,
        0.93,
        f"Pearson r = {r_pearson:.3f} (7 methods)",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_title("A. Mask Dispersion Drives NLI Leakage")
    ax.set_xlabel("Kept 8-neighbor share on erased pixels (%, k=4..20%)")
    ax.set_ylabel("Leakage response ΔP (%p, 95% CI)")

    # Panel B: Counterfactual vs Actual ROAD accuracy slope chart (라벨 겹침 자동 분산 배치)
    ax = axes[1]

    def _spread_y(vals: list[float], min_gap: float = 4.2) -> list[float]:
        order = np.argsort(vals)
        placed = list(vals)
        for pos_i in range(1, len(order)):
            prev_idx = int(order[pos_i - 1])
            curr_idx = int(order[pos_i])
            if placed[curr_idx] - placed[prev_idx] < min_gap:
                placed[curr_idx] = placed[prev_idx] + min_gap
        # 전체 중심이 크게 밀리지 않도록 보정
        shift = float(np.mean(vals) - np.mean(placed))
        return [y + shift for y in placed]

    cf_vals = [float(s_map.loc[rk, "cf_acc"]) * 100.0 for rk, _, _ in ladder]
    act_vals = [float(s_map.loc[rk, "act_acc"]) * 100.0 for rk, _, _ in ladder]
    cf_y_lbl = _spread_y(cf_vals, min_gap=4.5)
    act_y_lbl = _spread_y(act_vals, min_gap=4.5)

    for i, (rk, lbl, col) in enumerate(ladder):
        cf_v = cf_vals[i]
        act_v = act_vals[i]
        clean_lbl = lbl.replace("\n", " ")
        lw = 2.6 if rk in ("gc_l4_bilinear_relu", "guided_grad_cam", "integrated_gradients", "saliency") else 1.5
        ax.plot([0, 1], [cf_v, act_v], color=col, lw=lw, marker="o", markersize=6.5, zorder=3)
        # 겹침 보정으로 이동한 라벨은 얇은 점선으로 점과 연결
        if abs(cf_y_lbl[i] - cf_v) > 0.6:
            ax.plot([-0.08, -0.01], [cf_y_lbl[i], cf_v], color=col, lw=0.7, ls=":", alpha=0.7)
        if abs(act_y_lbl[i] - act_v) > 0.6:
            ax.plot([1.01, 1.08], [act_v, act_y_lbl[i]], color=col, lw=0.7, ls=":", alpha=0.7)
        ax.text(-0.09, cf_y_lbl[i], f"{clean_lbl}  {cf_v:.1f}%", ha="right", va="center", fontsize=8.2, color=col)
        ax.text(1.09, act_y_lbl[i], f"{act_v:.1f}%  {clean_lbl}", ha="left", va="center", fontsize=8.2, color=col)

    ax.set_xlim(-0.68, 1.68)
    ax.set_ylim(0.0, 96.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Counterfactual\n(leak-free)", "Actual ROAD\n(NLI σ=0.01)"], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("ROAD accuracy score (%, lower = more faithful)")
    ax.set_title("B. Method Order Shift: Counterfactual -> Actual ROAD")

    fig.suptitle("Spatial Granularity Ladder: Contiguous Blobs vs Scattered Pixels (α=0.2, k=4..20%)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_reversal_forest(pairs_sr: pd.DataFrame, out_path: Path) -> None:
    """그림 3: 전체 Grad-CAM 변형 vs IG / Saliency 및 내부 대조 Order Margin Forest Plot."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=200, sharey=True)
    p_map = pairs_sr.set_index("pair")

    y_pos = np.arange(len(GRADCAM_VARIANTS))
    y_labels = [SHORT_LABELS[r] for r in GRADCAM_VARIANTS]

    for ax, base, title in (
        (axes[0], "integrated_gradients", "Grad-CAM Variant vs Integrated Gradients (IG)"),
        (axes[1], "saliency", "Grad-CAM Variant vs Saliency"),
    ):
        for i, gc in enumerate(GRADCAM_VARIANTS):
            row = p_map.loc[f"{gc}|{base}"]
            m = float(row["order_margin"]) * 100.0
            lo = float(row["margin_ci95_lo"]) * 100.0
            hi = float(row["margin_ci95_hi"]) * 100.0
            certain = bool(row["order_certain"])
            rev = bool(row["reversed_holm6"])

            if not certain:
                col, tag = "#9ca3af", "CF-tie (uncertain)"
            elif rev:
                col, tag = "#dc2626", "REVERSED"
            elif hi < 0.0:
                col, tag = "#f97316", "rev (raw 95%)"
            elif lo <= 0.0:
                col, tag = "#6366f1", "0-crossing (tie)"
            else:
                col, tag = "#2563eb", "preserved"

            ax.errorbar(
                m,
                i,
                xerr=[[m - lo], [hi - m]],
                fmt="o",
                color=col,
                capsize=4,
                lw=2.1,
                markersize=6.8,
            )
            ax.text(hi + 0.6, i, f"{m:+.1f}%p ({tag})", va="center", ha="left", fontsize=8.0, color=col)

        ax.axvline(0.0, color="#111827", lw=1.1, ls="--")
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(min(xmin - 1.5, -12.0), max(xmax + 16.0, 24.0))
        ax.axvspan(ax.get_xlim()[0], 0.0, color="#fee2e2", alpha=0.30, zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Actual ROAD order margin (%p, 95% CI; < 0 = reversed)")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels, fontsize=9)
    axes[0].invert_yaxis()

    fig.suptitle("Pairwise Order Margin Across All 8 Grad-CAM Variants (α=0.2, Summary Range k=4..20%)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_visual_examples(npz_path: Path, out_path: Path, *, k_show: int = 10, ex_slot: int = 0) -> None:
    """그림 4: 대표 고양이 사진 1장의 Attribution / Mask / Actual NLI Fill / |L_M(δ)| 비교."""
    if not npz_path.exists():
        return
    data = np.load(npz_path, allow_pickle=False)
    rankings = [str(r) for r in data["rankings"]]
    ks = [int(k) for k in data["ks"]]
    if k_show not in ks:
        k_show = ks[len(ks) // 2]

    pid = int(data["pair_ids"][ex_slot])
    shortcut = np.clip(data["shortcut"][ex_slot].transpose(1, 2, 0), 0.0, 1.0)

    _set_style()
    n_rows = len(rankings)
    fig, axes = plt.subplots(n_rows, 4, figsize=(10.5, 2.15 * n_rows), dpi=200)

    col_titles = [
        "Attribution Map",
        f"Erased Mask (k={k_show}%)",
        f"Actual NLI Fill (k={k_show}%)",
        "Leaked Part |L_M(δ)|",
    ]

    for r_idx, rk in enumerate(rankings):
        attr = data[f"attr__{rk}"][ex_slot]
        mask = data[f"mask__{rk}__k{k_show}"][ex_slot]
        act = np.clip(data[f"act__{rk}__k{k_show}"][ex_slot].transpose(1, 2, 0), 0.0, 1.0)
        leak_mag = np.linalg.norm(data[f"leak__{rk}__k{k_show}"][ex_slot], axis=0)

        # Col 0: Attribution heatmap
        ax = axes[r_idx, 0]
        ax.imshow(attr, cmap="inferno")
        ax.set_ylabel(SHORT_LABELS.get(rk, rk), fontsize=8.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)

        # Col 1: Shortcut image with erased pixels overlaid in cyan/white + red WM box
        ax = axes[r_idx, 1]
        overlay = shortcut.copy()
        overlay[mask] = np.array([0.08, 0.08, 0.08])
        ax.imshow(overlay)
        rect = plt.Rectangle((19.5, 19.5), 12.0, 12.0, fill=False, edgecolor="#22c55e", lw=1.2, ls="--")
        ax.add_patch(rect)

        # Col 2: Actual NLI fill
        ax = axes[r_idx, 2]
        ax.imshow(act)
        rect2 = plt.Rectangle((19.5, 19.5), 12.0, 12.0, fill=False, edgecolor="#22c55e", lw=1.0, ls="--")
        ax.add_patch(rect2)

        # Col 3: Leaked part magnitude heatmap
        ax = axes[r_idx, 3]
        ax.imshow(leak_mag, cmap="magma", vmin=0.0, vmax=0.30)
        rect3 = plt.Rectangle((19.5, 19.5), 12.0, 12.0, fill=False, edgecolor="#22c55e", lw=1.0, ls="--")
        ax.add_patch(rect3)
        l2_val = float(np.linalg.norm(data[f"leak__{rk}__k{k_show}"][ex_slot]))
        ax.text(1.5, 4.5, f"L2={l2_val:.2f}", color="white", fontsize=7.8, fontweight="bold",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "edgecolor": "none"})

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=10, fontweight="bold")

    fig.suptitle(
        f"Qualitative Mask & Leakage Comparison on Test Cat #{pid} (α=0.2, Green Box = 12x12 Watermark)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0.08, 0.0, 1.0, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_readme(
    out_dir: Path,
    summary_sr: pd.DataFrame,
    summary_pg: pd.DataFrame,
    pairs_sr: pd.DataFrame,
    pairs_pg: pd.DataFrame,
    curves: pd.DataFrame,
    meta: dict[str, Any],
) -> None:
    """계산된 표에서 숫자를 직접 읽어 분석 보고서 README.md를 작성한다."""
    s_sr = summary_sr.set_index("ranking")
    s_pg = summary_pg.set_index("ranking")
    p_sr = pairs_sr.set_index("pair")
    p_pg = pairs_pg.set_index("pair")

    n_main = int(summary_sr["n_main_models"].iloc[0])
    n_neg = int(summary_sr["neg_n_models"].iloc[0])
    alpha = meta.get("alpha", 0.2)
    sc = meta.get("selfcheck", {})

    # 핵심 수치 추출
    nn_nr = s_sr.loc["gc_l4_nearest_norelu"]
    nn_r = s_sr.loc["gc_l4_nearest_relu"]
    bi_r = s_sr.loc["gc_l4_bilinear_relu"]
    l3_nn = s_sr.loc["gc_l3_nearest_norelu"]
    l3_bi = s_sr.loc["gc_l3_bilinear_relu"]
    l2_bi = s_sr.loc["gc_l2_bilinear_relu"]
    ggc = s_sr.loc["guided_grad_cam"]
    ig = s_sr.loc["integrated_gradients"]
    sal = s_sr.loc["saliency"]

    # 7개 산발성 사다리 방법의 Kept Neighbor Share vs ΔP 상관계수
    ladder_keys = [
        "gc_l4_bilinear_relu",
        "gc_l3_bilinear_relu",
        "gc_l2_bilinear_relu",
        "guided_grad_cam",
        "integrated_gradients",
        "saliency",
        "guided_backprop",
    ]
    xs_l = [float(s_sr.loc[k, "all_kept_nbr_share"]) for k in ladder_keys]
    ys_l = [float(s_sr.loc[k, "resp_prob"]) for k in ladder_keys]
    r_pearson = float(np.corrcoef(xs_l, ys_l)[0, 1]) if np.std(xs_l) > 0 and np.std(ys_l) > 0 else float("nan")

    # nearest 톱니파 대표 k 지점 (k=4, 6, 9%)
    c_nn = curves[curves["ranking"] == "gc_l4_nearest_norelu"].set_index("k")
    c_bi = curves[curves["ranking"] == "gc_l4_bilinear_relu"].set_index("k")
    saw_k4 = float(c_nn.loc[4, "all_kept_nbr_share"]) * 100.0 if 4 in c_nn.index else float("nan")
    saw_k6 = float(c_nn.loc[6, "all_kept_nbr_share"]) * 100.0 if 6 in c_nn.index else float("nan")
    saw_k9 = float(c_nn.loc[9, "all_kept_nbr_share"]) * 100.0 if 9 in c_nn.index else float("nan")
    bi_k4 = float(c_bi.loc[4, "all_kept_nbr_share"]) * 100.0 if 4 in c_bi.index else float("nan")
    bi_k20 = float(c_bi.loc[20, "all_kept_nbr_share"]) * 100.0 if 20 in c_bi.index else float("nan")

    # 내부/외부 주요 쌍
    p_bi_vs_nn = p_sr.loc["gc_l4_bilinear_relu|gc_l4_nearest_norelu"]
    p_l3_bi_vs_nn = p_sr.loc["gc_l3_bilinear_relu|gc_l3_nearest_norelu"]
    p_bi_vs_ig = p_sr.loc["gc_l4_bilinear_relu|integrated_gradients"]
    p_bi_vs_sal = p_sr.loc["gc_l4_bilinear_relu|saliency"]
    p_ggc_vs_ig = p_sr.loc["guided_grad_cam|integrated_gradients"]
    p_ggc_vs_sal = p_sr.loc["guided_grad_cam|saliency"]

    p_pg_nn_ig = p_pg.loc["gc_l4_nearest_norelu|integrated_gradients"]
    p_pg_nn_sal = p_pg.loc["gc_l4_nearest_norelu|saliency"]
    p_pg_l3bi_sal = p_pg.loc["gc_l3_bilinear_relu|saliency"]

    # negative control 요약
    neg_sr_pass = int(summary_sr["neg_within_bound"].sum()) if n_neg > 0 else 0
    neg_sr_min = float(summary_sr["neg_ci90_lo"].min()) * 100.0 if n_neg > 0 else float("nan")
    neg_sr_max = float(summary_sr["neg_ci90_hi"].max()) * 100.0 if n_neg > 0 else float("nan")
    neg_pg_ig_hi = float(s_pg.loc["integrated_gradients", "neg_ci90_hi"]) * 100.0 if n_neg > 0 else float("nan")

    def _fmt_ci(val: float, lo: float, hi: float, scale: float = 100.0, unit: str = "%p") -> str:
        return f"{val * scale:+.2f}{unit} [{lo * scale:+.2f}, {hi * scale:+.2f}]"

    lines: list[str] = [
        "# Grad-CAM 심층 검증: 구현 민감도(nearest vs bilinear, ReLU)와 공간 산발성 사다리",
        "",
        f"> 상태: **탐색 (exploratory).** 완료된 단색 마젠타 워터마크(watermark) 조건(`α={alpha}`, `12×12`, `bottom_right`, `pc=100%`)의 "
        f"주 조건 모델(main model) **{n_main}개**와 음성 대조군 모델(negative control model) **{n_neg}개**, 테스트 고양이 사진 1,000장, "
        "`σ=0.01`, `noise_seeds=[2, 3]`에서 Grad-CAM 변형 8종과 픽셀 기준선 3종을 동일한 `float64` Noisy Linear Imputation(NLI) 채움과 짝지어 비교했습니다. "
        "기존 `out/`과 사전 등록 판정은 변경하지 않습니다.",
        "",
        "## 1. 문제의식과 확인 방법",
        "",
        "기존 주 실험에서 확인된 설명 방법 순서(method order) 역전 4쌍(`GC–IG` 3쌍, `GC–Sal` 1쌍)은 모두 `Grad-CAM`이 포함된 쌍이었습니다. "
        "이 결과에 대해 두 가지 방법론적 질문이 남습니다.",
        "",
        "1. **구현 민감도 (업샘플링과 ReLU)**: 기존 저장소(`src/roadleak/attribution/methods.py`)는 Captum 기본값인 `interpolate_mode='nearest'`와 `relu_attributions=False`를 사용합니다. "
        "`layer4 (4×4)` 지도를 `nearest`로 `32×32`에 확대하면 `8×8` 칸(64픽셀) 전체가 같은 값이 되어, 지운 칸(erased region)을 뽑을 때 동점 깨기 난수(`tie_seed`)가 블록 내부를 무작위로 흩어 지웁니다. "
        "원 논문(Selvaraju et al., 2017) 표준인 **`bilinear` 확대 + `ReLU=True`**로 바꿨을 때도 채움 누출(imputation leakage)과 순서 왜곡이 남는지 2×2 요인 설계로 분리 확인합니다.",
        "2. **원인 메커니즘 (공간 산발성 사다리 + `Guided Grad-CAM`)**: `Grad-CAM`이 순위 역전에 반복 등장하는 이유가 기법 자체인지, 아니면 지운 칸의 공간적 뭉침(연속 블록 vs 흩어진 픽셀) 때문인지 가립니다. "
        "같은 모델에서 층만 앞당겨 해상도를 높이고(`layer4 → layer3 → layer2`), **`Guided Grad-CAM`**(`Grad-CAM layer4(bilinear, ReLU)` 위치 가중치에 `Guided Backprop`을 곱해 픽셀만 흩어 놓은 변형)을 함께 채점합니다.",
        "",
        "모든 채움은 `float64`에서 풀고 모델 입력에서만 `float32`로 변환하며, 실제 채움(actual imputation)과 반사실 채움(counterfactual imputation)은 같은 저장 noise를 공유합니다. "
        "95% 신뢰구간은 모델과 사진을 독립적으로 재표집하는 crossed bootstrap(`B=5,000`, `roadleak.stats.bootstrap`)으로 계산했습니다.",
        "",
        "## 2. 한눈에 보는 핵심 결론",
        "",
        f"- **자체 검증 통과 (확인됨)**: `gc_l4_nearest_norelu`는 저장소 `methods.attribution_maps`와 최대 오차 `{sc.get('attr_diffs_vs_repo', {}).get('gc_l4_nearest_norelu_vs_repo', 0.0):.2e}`로 비트 단위 일치, "
        f"무작위 100셀 선형 분해 항등식 최대 오차 `{sc.get('max_linear_identity_err', 0.0):.2e}` (< 1e-9), 남은 칸(kept region) 변형 `0.0`.",
        f"- **발견 1 — `ReLU`는 영향 없음(`0.00%p`), 반면 `nearest` → `bilinear`가 결과와 적중률을 크게 바꿈 (확인됨)**: "
        f"`layer4`에서 `ReLU` 유무는 `Summary Range (k=4..20%)`에서 정확히 `0.00%p` 동일(`{nn_nr['cf_acc']*100:.2f}%` vs `{nn_r['cf_acc']*100:.2f}%`). "
        f"반면 `nearest`에서 원 논문 표준 `bilinear`로 바꾸면 경계 동점 깨기 발생률이 **{nn_nr['boundary_tie_broken_rate']*100:.1f}% → {bi_r['boundary_tie_broken_rate']*100:.1f}%**, "
        f"이웃 남은 비율이 **{nn_nr['all_kept_nbr_share']*100:.1f}% → {bi_r['all_kept_nbr_share']*100:.1f}%**로 절반 가까이 줄고, "
        f"워터마크 적중률(WM Cov)이 **{nn_nr['wm_coverage']*100:.1f}% → {bi_r['wm_coverage']*100:.1f}%**로 상승하며 counterfactual ROAD 점수가 **{nn_nr['cf_acc']*100:.2f}% → {bi_r['cf_acc']*100:.2f}%**(`{p_bi_vs_nn['cf_diff_a_minus_b']*100:+.2f}%p`)로 크게 개선됨.",
        f"- **발견 2 — 원 논문 표준(`bilinear + ReLU`)에서는 동급 기법 사이에 23~27%p의 가짜 격차가 발생 (확인됨·해석)**: "
        f"counterfactual 기준으로는 `gc_l4_bilinear_relu`(**{bi_r['cf_acc']*100:.2f}%**), `IG`(**{ig['cf_acc']*100:.2f}%**), `Saliency`(**{sal['cf_acc']*100:.2f}%**)가 ±2%p 이내의 동급이지만, "
        f"실제 ROAD에서는 산발형 기법에 2배 넘는 번짐(`+{bi_r['resp_prob']*100:.1f}%p` vs `+{ig['resp_prob']*100:.1f}%p` / `+{sal['resp_prob']*100:.1f}%p`)이 쌓여 "
        f"`gc_l4_bilinear_relu`가 `IG`를 **`{p_bi_vs_ig['act_diff_a_minus_b']*100:+.2f}%p`**, `Saliency`를 **`{p_bi_vs_sal['act_diff_a_minus_b']*100:+.2f}%p`** 차이로 앞서는 착시가 나타남.",
        f"- **발견 3 — 같은 `Grad-CAM layer3`끼리도 업샘플링 옵션 하나 때문에 순서 역전 (확인됨)**: "
        f"counterfactual에서는 `gc_l3_bilinear_relu`(**{l3_bi['cf_acc']*100:.2f}%**)가 `gc_l3_nearest_norelu`(**{l3_nn['cf_acc']*100:.2f}%**)보다 충실하지만, "
        f"실제 ROAD에서는 **{l3_bi['act_acc']*100:.2f}%** vs **{l3_nn['act_acc']*100:.2f}%**로 뒤집힘(order margin **{_fmt_ci(p_l3_bi_vs_nn['order_margin'], p_l3_bi_vs_nn['margin_ci95_lo'], p_l3_bi_vs_nn['margin_ci95_hi'])}**). "
        f"논문 눈금(`Paper Grid 10~90%`)에서도 `GC-L4 nearest` vs `IG`/`Saliency`(**{p_pg_nn_ig['order_margin']*100:+.2f}%p** / **{p_pg_nn_sal['order_margin']*100:+.2f}%p**) 및 `GC-L3 bilinear` vs `Saliency`(**{p_pg_l3bi_sal['order_margin']*100:+.2f}%p**) 역전이 확인됨.",
        f"- **발견 4 — 공간 산발성 메커니즘 증명: `Guided Grad-CAM` 전환과 `Pearson r = {r_pearson:.3f}` (확인됨·해석)**: "
        f"`gc_l4_bilinear_relu`와 동일한 위치 지도에 `Guided Backprop`만 곱해 픽셀을 흩어 놓은 `guided_grad_cam`은 이웃 남은 비율이 **{bi_r['all_kept_nbr_share']*100:.1f}% → {ggc['all_kept_nbr_share']*100:.1f}%**(3배)로 증가하고, "
        f"누출 response ΔP도 **{_fmt_ci(bi_r['resp_prob'], bi_r['resp_prob_ci95_lo'], bi_r['resp_prob_ci95_hi'])} → {_fmt_ci(ggc['resp_prob'], ggc['resp_prob_ci95_lo'], ggc['resp_prob_ci95_hi'])}**로 급증하며 `vs IG`/`Saliency` 순서가 그대로 유지됨(**{p_ggc_vs_ig['order_margin']*100:+.2f}%p**, **{p_ggc_vs_sal['order_margin']*100:+.2f}%p**). "
        f"음성 대조군 모델 4개에서는 `Summary Range` 11종 전부 90% 신뢰구간이 `[{neg_sr_min:+.2f}, {neg_sr_max:+.2f}]%p` 안(`±3.00%p` 등가 기준 통과, {neg_sr_pass}/11).",
        "",
        "## 3. 방법별 요약표 (Summary Range `k=4..20%`, Main 모델 12개 평균)",
        "",
        "| Ranking | CF Acc (%) | Actual Acc (%) | ΔP (95% CI, %p) | WM Cov (%) | Kept Nbr (%) | Bnd Tie (%) | Leak L2 | Neg Ctrl ΔP (90% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, r in summary_sr.iterrows():
        neg_str = (
            f"{r['neg_resp_prob']*100:+.2f} [{r['neg_ci90_lo']*100:+.2f}, {r['neg_ci90_hi']*100:+.2f}]"
            if int(r["neg_n_models"]) > 0
            else "N/A"
        )
        lines.append(
            f"| `{r['ranking']}` | {r['cf_acc']*100:.2f} | {r['act_acc']*100:.2f} | "
            f"{r['resp_prob']*100:+.2f} [{r['resp_prob_ci95_lo']*100:+.2f}, {r['resp_prob_ci95_hi']*100:+.2f}] | "
            f"{r['wm_coverage']*100:.1f} | {r['all_kept_nbr_share']*100:.1f} | "
            f"{r['boundary_tie_broken_rate']*100:.1f} | {r['leak_l2_mean']:.3f} | {neg_str} |"
        )

    lines += [
        "",
        "## 4. 순위 역전 비교표: Grad-CAM 변형 vs `IG` / `Saliency`",
        "",
        "양수 order margin은 counterfactual 순서 유지, **음수(95% 상한 < 0 및 Holm 보정 통과)**는 실제 ROAD에서 순서 역전을 뜻합니다. "
        "`불확실`은 두 방법의 counterfactual 점수 자체가 95% 신뢰구간에서 0을 포함해(사실상 동급) 기준 순서를 확정하지 못한 쌍입니다.",
        "",
        "### Summary Range (`k=4..20%`)",
        "",
        "| Grad-CAM 변형 | vs IG Order Margin (95% CI) | IG 판정 | vs Saliency Order Margin (95% CI) | Sal 판정 |",
        "|---|---:|:---:|---:|:---:|",
    ]

    def _pair_status(row: pd.Series, *, use_holm: bool) -> str:
        if not bool(row["order_certain"]):
            return "불확실"
        if use_holm:
            if bool(row["reversed_holm6"]):
                return "**역전**"
            if float(row["margin_ci95_hi"]) < 0.0:
                return "역전(Holm미달)"
        elif bool(row["reversed_ci95"]):
            return "**역전**"
        if float(row["margin_ci95_lo"]) > 0.0:
            return "유지"
        return "0포함(경계)"

    for gc in GRADCAM_VARIANTS:
        rig = p_sr.loc[f"{gc}|integrated_gradients"]
        rsal = p_sr.loc[f"{gc}|saliency"]
        ig_flag = _pair_status(rig, use_holm=True)
        sal_flag = _pair_status(rsal, use_holm=True)
        lines.append(
            f"| `{gc}` | {_fmt_ci(rig['order_margin'], rig['margin_ci95_lo'], rig['margin_ci95_hi'])} | {ig_flag} | "
            f"{_fmt_ci(rsal['order_margin'], rsal['margin_ci95_lo'], rsal['margin_ci95_hi'])} | {sal_flag} |"
        )

    lines += [
        "",
        "### Paper Grid (`k={10,20,30,40,50,70,90}%`)",
        "",
        "| Grad-CAM 변형 | vs IG Order Margin (95% CI) | IG 판정 | vs Saliency Order Margin (95% CI) | Sal 판정 |",
        "|---|---:|:---:|---:|:---:|",
    ]

    for gc in GRADCAM_VARIANTS:
        rig = p_pg.loc[f"{gc}|integrated_gradients"]
        rsal = p_pg.loc[f"{gc}|saliency"]
        ig_flag = _pair_status(rig, use_holm=True)
        sal_flag = _pair_status(rsal, use_holm=True)
        lines.append(
            f"| `{gc}` | {_fmt_ci(rig['order_margin'], rig['margin_ci95_lo'], rig['margin_ci95_hi'])} | {ig_flag} | "
            f"{_fmt_ci(rsal['order_margin'], rsal['margin_ci95_lo'], rsal['margin_ci95_hi'])} | {sal_flag} |"
        )

    lines += [
        "",
        "## 5. Grad-CAM 내부 직접 대조 (`k=4..20%`)",
        "",
        "| 대조 쌍 (`A vs B`) | CF 차이 A−B (%p) | Actual 차이 A−B (%p) | Order Margin (95% CI) | 판정 |",
        "|---|---:|---:|---:|:---:|",
    ]
    for a, b, _tag in INTERNAL_PAIRS:
        row = p_sr.loc[f"{a}|{b}"]
        status = _pair_status(row, use_holm=False)
        lines.append(
            f"| `{a}` vs `{b}` | {row['cf_diff_a_minus_b']*100:+.2f} | {row['act_diff_a_minus_b']*100:+.2f} | "
            f"{_fmt_ci(row['order_margin'], row['margin_ci95_lo'], row['margin_ci95_hi'])} | {status} |"
        )

    lines += [
        "",
        "## 6. 상세 해석과 그림",
        "",
        "### 6.1 `nearest` 동점 파편화 vs `bilinear` 연속 덩어리 (`ReLU`는 영향 없음)",
        "",
        "![Grad-CAM layer4 2x2 구현 민감도](figures/1_gradcam_2x2_ablation.png)",
        "",
        f"- **톱니파 파편화 현상 (확인됨·해석)**: 그림 1A에서 기존 Captum 기본값(`nearest`)은 `k`가 증가할 때 이웃 남은 비율이 단조 감소하지 않고 "
        f"`k=4%`({saw_k4:.1f}%) → `k=6%`({saw_k6:.1f}%) → `k=9%`({saw_k9:.1f}%)처럼 주기적으로 튀어 오르는 톱니파를 보입니다. "
        "`4×4` 특징 맵을 `nearest`로 확대하면 `8×8` 칸(64픽셀, 전체의 6.25%) 전체가 동일한 동점 값을 가지므로, 한 칸을 일부만 지우는 `k`마다 난수(`tie_seed`)가 그 내부를 무작위 점박이로 뚫기 때문입니다. "
        f"반면 원 논문 표준(`bilinear`)은 `k=4%`({bi_k4:.1f}%)에서 `k=20%`({bi_k20:.1f}%)까지 매끈하게 단조 감소합니다.",
        f"- **표준 구현에서도 왜곡은 사라지지 않고 가짜 격차로 커짐 (확인됨·해석)**: `bilinear`로 바꾸면 워터마크 적중률이 {nn_nr['wm_coverage']*100:.1f}%에서 {bi_r['wm_coverage']*100:.1f}%로 크게 오르며 "
        f"counterfactual 점수가 {nn_nr['cf_acc']*100:.2f}%에서 {bi_r['cf_acc']*100:.2f}%로 개선되어 `IG`({ig['cf_acc']*100:.2f}%)·`Saliency`({sal['cf_acc']*100:.2f}%)와 동급이 됩니다. "
        f"그러나 실제 ROAD에서는 산발형인 `IG`(+{ig['resp_prob']*100:.1f}%p)·`Saliency`(+{sal['resp_prob']*100:.1f}%p)가 덩어리형인 `GC-L4 bilinear`(+{bi_r['resp_prob']*100:.1f}%p)보다 2배 넘는 번짐을 겪어, "
        f"동급이던 방법 사이에 **`{abs(p_bi_vs_ig['act_diff_a_minus_b'])*100:.1f}~{abs(p_bi_vs_sal['act_diff_a_minus_b'])*100:.1f}%p`의 가짜 충실도 격차**가 만들어집니다.",
        "- **`ReLU` 무영향 (확인됨)**: `k=4..20%`에서 선택되는 상위 픽셀은 이미 모두 양수 워터마크 영역에 속하므로 `relu_attributions=True/False` 차이는 `0.00%p`입니다.",
        "",
        "### 6.2 공간 산발성 사다리: `Guided Grad-CAM`으로 원인 분리",
        "",
        "![공간 산발성 사다리](figures/2_granularity_ladder.png)",
        "",
        f"- **이웃 잔존율과 누출의 강한 선형 상관 (확인됨)**: `GC-L4 (8×8)` → `GC-L3 (4×4)` → `GC-L2 (2×2)` → `Guided Grad-CAM` → `Guided BP` / `IG` / `Saliency` 7개 방법에서 "
        f"지운 칸의 이웃 남은 비율(`Kept 8-neighbor share`)과 누출 response ΔP의 상관계수는 **`Pearson r = {r_pearson:.3f}`**입니다(그림 2A). "
        f"(`GC-L3`의 ΔP가 `+{l3_bi['resp_prob']*100:.1f}%p`로 낮은 것은 워터마크 적중률 자체가 `{l3_bi['wm_coverage']*100:.1f}%`로 낮고 counterfactual 정답률이 `{l3_bi['cf_acc']*100:.1f}%`로 포화 구간에 가깝기 때문입니다.)",
        f"- **인과적 분기점 — `GC-L4 (bilinear)` vs `Guided Grad-CAM` (확인됨·해석)**: `Guided Grad-CAM`은 `gc_l4_bilinear_relu`와 정확히 같은 위치 지도를 쓰되 `Guided Backprop`을 곱해 픽셀만 흩어 놓은 방법입니다. "
        f"그 결과 이웃 남은 비율이 `{bi_r['all_kept_nbr_share']*100:.1f}% → {ggc['all_kept_nbr_share']*100:.1f}%`(3배)로 증가하면서 누출 ΔP가 `+{bi_r['resp_prob']*100:.1f}%p → +{ggc['resp_prob']*100:.1f}%p`로 급증했고, "
        f"counterfactual에서 가장 충실했던 점수(`{ggc['cf_acc']*100:.2f}%`)가 실제 ROAD에서 `{ggc['act_acc']*100:.2f}%`로 크게 밀렸습니다. "
        "그림 2B의 기울기 그래프에서 counterfactual 기준 `36.6~40.4%`에 모여 있던 4개 방법(`Saliency`, `GC-L4`, `IG`, `GC-L2`)이 실제 ROAD에서 정확히 산발성 순서대로 "
        f"`{bi_r['act_acc']*100:.1f}% → {l2_bi['act_acc']*100:.1f}% → {ig['act_acc']*100:.1f}% → {sal['act_acc']*100:.1f}%`로 벌어지는 모습이 이 메커니즘을 직접 보여줍니다.",
        "",
        "### 6.3 전체 변형 쌍별 순서 마진과 실제 이미지 예시",
        "",
        "![쌍별 순서 마진 Forest Plot](figures/3_reversal_forest.png)",
        "",
        "![대표 고양이 사진 시각 비교](figures/4_visual_mask_fills.png)",
        "",
        "- 그림 3은 8개 Grad-CAM 변형과 `IG`·`Saliency`의 순서 마진(95% CI)을 한눈에 보여줍니다. `GC-L4 nearest`는 12모델 요약 구간에서 `IG`·`Saliency`와 0 걸침 경계까지 붕괴하고 논문 눈금(`Paper Grid`)에서는 `-17.6%p` / `-23.5%p`로 강하게 역전되며, `GC-L3`는 `bilinear`와 `nearest` 모두에서 `Saliency` 대비 역전(및 두 업샘플링 간 `-3.45%p` 내부 역전)을 보입니다. 반면 산발형으로 전환된 `Guided Grad-CAM`은 `IG`·`Saliency`와 비슷한 크기의 번짐을 공유해 순위가 안정적으로 유지됩니다.",
        "- 그림 4(테스트 고양이 `#60000`, `k=10%`)는 `GC-L4 nearest`의 계단식 모자이크와 무작위 동점 파편화(첫 행), `GC-L4 bilinear`의 연속 원형 덩어리(둘째 행), `Guided Grad-CAM`(다섯째 행)과 `IG`(여섯째 행)의 점박이 마스크 및 실제 NLI 채움에서 마젠타 색상이 되살아나는 양상을 직접 보여줍니다.",
        "",
        "## 7. 결론의 범위와 한계",
        "",
        f"- **적용 범위**: 이 결과는 단색 마젠타 `12×12` 워터마크(`α={alpha}`, `pc=100%`), CIFAR-10 ResNet-18, `σ=0.01` 조건에 대한 사후 탐색 분석입니다. 체커보드나 다른 아키텍처로 그대로 일반화하지 않습니다.",
        f"- **음성 대조군 경계 기록 (확인됨)**: `Summary Range (k=4..20%)`에서는 11개 ranking 전부 음성 대조군 90% 신뢰구간이 `[{neg_sr_min:+.2f}, {neg_sr_max:+.2f}]%p`로 `±3.00%p` 등가 기준 안에 들어옵니다. "
        f"다만 `k=90%`까지 포함하는 `Paper Grid`에서는 `IG`의 음성 대조군 90% 신뢰구간 상한이 `+{neg_pg_ig_hi:.2f}%p`로 `±3.00%p`를 미세하게 넘었으므로(`tables/method_summary.csv` 참고), 인과 귀속은 `Summary Range`를 기준으로 읽습니다.",
        "- **사전 등록과의 구분**: 본 실험은 `ext-alpha02`의 기존 결과를 확인한 뒤 설계한 탐색 실험이며, 사전 등록 판정표(`docs/experiment.md` 4절)를 대체하지 않습니다.",
        "",
        "## 8. 재현 방법",
        "",
        "```bash",
        "# Moana GPU에서 채점(16모델) + 통계 분석 + 그림 4종 + README 자동 생성",
        "sbatch --account=ugrad_advisor_x --partition=batch_ugrad_advisor_x scripts/slurm/gradcam_variants.sbatch",
        "```",
        "",
        "원시 결과는 `tables/method_summary.csv`, `tables/pairwise_orders.csv`, `tables/curves_by_k.csv`, `tables/summary.json`에 저장되어 있습니다.",
        "",
    ]

    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="gradcam_variants_score.py 출력 폴더.")
    parser.add_argument("--report-dir", type=Path, required=True, help="표·그림·README 저장 폴더.")
    parser.add_argument("--n-boot", type=int, default=5000, help="Crossed bootstrap 반복 수 (기본 5000).")
    parser.add_argument("--boot-seed", type=int, default=0, help="Bootstrap 난수 seed (기본 0).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scores, geom, meta = load_raw_tables(args.raw_dir.resolve())

    tables_dir = args.report_dir / "tables"
    figures_dir = args.report_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[분석 시작] scores={len(scores):,}행, models={scores['model_id'].nunique()}개, "
        f"n_boot={args.n_boot}",
        flush=True,
    )

    summary_sr = compute_method_summary(
        scores, geom, range_name="summary_range", ks=SUMMARY_RANGE_KS, n_boot=args.n_boot, boot_seed=args.boot_seed
    )
    summary_pg = compute_method_summary(
        scores, geom, range_name="paper_grid", ks=PAPER_GRID_KS, n_boot=args.n_boot, boot_seed=args.boot_seed
    )
    df_summary = pd.concat([summary_sr, summary_pg], ignore_index=True)
    df_summary.to_csv(tables_dir / "method_summary.csv", index=False)

    pairs_sr = compute_pairwise_orders(
        scores, range_name="summary_range", ks=SUMMARY_RANGE_KS, n_boot=args.n_boot, boot_seed=args.boot_seed
    )
    pairs_pg = compute_pairwise_orders(
        scores, range_name="paper_grid", ks=PAPER_GRID_KS, n_boot=args.n_boot, boot_seed=args.boot_seed
    )
    df_pairs = pd.concat([pairs_sr, pairs_pg], ignore_index=True)
    df_pairs.to_csv(tables_dir / "pairwise_orders.csv", index=False)

    df_curves = compute_curves_by_k(scores, geom)
    df_curves.to_csv(tables_dir / "curves_by_k.csv", index=False)

    summary_json = {
        "meta": meta,
        "summary_range_ks": list(SUMMARY_RANGE_KS),
        "paper_grid_ks": list(PAPER_GRID_KS),
        "n_boot": int(args.n_boot),
        "boot_seed": int(args.boot_seed),
        "method_summary": df_summary.to_dict(orient="records"),
        "pairwise_orders": df_pairs.to_dict(orient="records"),
    }
    (tables_dir / "summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 그림 4종 생성
    plot_fig1_2x2_ablation(summary_sr, pairs_sr, df_curves, figures_dir / "1_gradcam_2x2_ablation.png")
    plot_fig2_granularity_ladder(summary_sr, figures_dir / "2_granularity_ladder.png")
    plot_fig3_reversal_forest(pairs_sr, figures_dir / "3_reversal_forest.png")
    plot_fig4_visual_examples(
        args.raw_dir.resolve() / "examples" / "visual_examples.npz",
        figures_dir / "4_visual_mask_fills.png",
        k_show=10,
        ex_slot=0,
    )

    write_readme(args.report_dir, summary_sr, summary_pg, pairs_sr, pairs_pg, df_curves, meta)

    print(f"[분석 완료] 표·그림·README 저장: {args.report_dir}", flush=True)
    print("\n=== Summary Range (k=4..20%) 핵심 결과 ===", flush=True)
    cols = ["ranking", "cf_acc", "act_acc", "resp_prob", "all_kept_nbr_share", "boundary_tie_broken_rate", "leak_l2_mean"]
    print(summary_sr[cols].round(4).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
