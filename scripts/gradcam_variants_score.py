"""Grad-CAM 심층 검증 채점 스크립트 (탐색 분석, exp/gradcam-variants).

상태: 탐색 (exploratory). 이미 완료·공개된 단색 마젠타 watermark 조건(기본 ext-alpha02, α=0.2)의
학습된 체크포인트(main 12개 + negative_control 4개)를 재사용해, Grad-CAM의 구현 옵션과 공간 산발성이
ROAD(NLI) 채움 누출 및 method order 역전에 미치는 영향을 분리 검증합니다.
기존 `out/` 및 사전 등록 판정은 변경하지 않습니다.

검증 축 2가지 (총 11개 ranking):
1. Grad-CAM layer4 (4x4 -> 32x32) 2x2 구현 민감도 요인 설계:
   - gc_l4_nearest_norelu  : 현재 저장소 기본값 (Captum 기본 nearest + ReLU=False)
   - gc_l4_nearest_relu    : nearest + ReLU=True (ReLU 단독 효과)
   - gc_l4_bilinear_norelu : bilinear + ReLU=False (업샘플링 단독 효과)
   - gc_l4_bilinear_relu   : 원 논문 표준 Grad-CAM (Selvaraju et al. 2017: bilinear + ReLU=True)
2. 공간 해상도·산발성 사다리 + 기준선:
   - gc_l3_nearest_norelu  : layer3 (8x8), nearest, ReLU=False (T10 grad_cam_dense 동일)
   - gc_l3_bilinear_relu   : layer3 (8x8), bilinear, ReLU=True
   - gc_l2_bilinear_relu   : layer2 (16x16), bilinear, ReLU=True
   - guided_grad_cam       : Grad-CAM layer4 (bilinear, ReLU=True) × Guided Backprop (같은 위치, 점박이 픽셀)
   - integrated_gradients  : 기준선 (64 steps, zero baseline, |·| 채널 합)
   - saliency              : 기준선 (abs=False 후 |·| 채널 합)
   - guided_backprop       : 기준선 (|·| 채널 합)

불변식 준수:
- 채움은 Quantus `noisy_linear_imputation(..., noise=0)` 기반 `roadleak.imputation._nli.solve`로
  float64에서 계산하고 모델 입력에서만 float32로 변환합니다.
- counterfactual(`z_cf = L_M(x) + σε`)과 actual(`z_act = z_cf + L_M(δ)`)은 동일한 저장 noise `ε`를 공유합니다.
- 시작 시 6채널 동시 풀이 항등식(< 1e-12), `z_act == NLI(x') + σε` (< 1e-9),
  `gc_l4_nearest_norelu == roadleak.attribution.methods.attribution_maps` (0.0) 자체 검증을 통과해야 실행합니다.

실행 예시 (Moana GPU):
    /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/gradcam_variants_score.py \
      --alpha 0.2 \
      --data-dir /data/woghd813/datasets/cifar10 \
      --checkpoints /data/woghd813/roadleak-ext-alpha02/checkpoints \
      --out-dir /data/woghd813/roadleak-gradcam-variants/alpha02 \
      --device cuda --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

TARGET_CLASS = 3  # CIFAR-10 cat
WATERMARK_SIZE = 12
WATERMARK_COLOR = (255, 0, 255)
WATERMARK_CORNER = "br"
SUMMARY_RANGE_KS = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
PAPER_GRID_KS = (10, 20, 30, 40, 50, 70, 90)
DEFAULT_KS = tuple(sorted(set(SUMMARY_RANGE_KS) | set(PAPER_GRID_KS)))
DEFAULT_NOISE_SEEDS = (2, 3)
DEFAULT_SIGMA = 0.01
DEFAULT_TIE_SEED = 0

# 11개 ranking 고정 순서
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

# 시각 예시 저장용 ranking 및 k
VISUAL_RANKINGS: tuple[str, ...] = (
    "gc_l4_nearest_norelu",
    "gc_l4_bilinear_relu",
    "gc_l3_bilinear_relu",
    "gc_l2_bilinear_relu",
    "guided_grad_cam",
    "integrated_gradients",
)
VISUAL_KS: tuple[int, ...] = (6, 10, 14)

# NLI 8-이웃 가중치 (configs/prereg.yaml과 동일: 상하좌우 1/6, 대각 1/12, 합 1.0)
NLI_DIRECT_W = 1.0 / 6.0
NLI_DIAG_W = 1.0 / 12.0

# 멀티프로세스 워커 전역 공유 데이터 (fork/init 시 1회 초기화)
_WORKER_CLEAN: np.ndarray | None = None
_WORKER_DELTA: np.ndarray | None = None
_WORKER_PAIR_IDS: np.ndarray | None = None
_WORKER_WM_MASK: np.ndarray | None = None
_WORKER_TIE_SEED: int = 0
_WORKER_USE_6CH: bool = True


def _init_worker(
    clean: np.ndarray,
    delta: np.ndarray,
    pair_ids: np.ndarray,
    wm_mask: np.ndarray,
    tie_seed: int,
    use_6ch: bool,
) -> None:
    """NLI 풀이 워커 프로세스를 초기화한다."""
    global _WORKER_CLEAN, _WORKER_DELTA, _WORKER_PAIR_IDS, _WORKER_WM_MASK, _WORKER_TIE_SEED, _WORKER_USE_6CH
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_CLEAN = clean
    _WORKER_DELTA = delta
    _WORKER_PAIR_IDS = pair_ids
    _WORKER_WM_MASK = wm_mask
    _WORKER_TIE_SEED = tie_seed
    _WORKER_USE_6CH = use_6ch


def _mask_geometry(
    attr_flat: np.ndarray,
    idx: np.ndarray,
    wm_mask_flat: np.ndarray,
    h: int,
    w: int,
) -> tuple[float, float, float, float, float, float]:
    """지운 마스크의 기하학적 지표 6개를 계산한다.

    반환값:
    - wm_coverage         : 워터마크 144칸 중 지워진 비율
    - all_kept_nbr_share  : 전체 지운 칸의 NLI 가중 8-이웃 중 남은(kept) 칸 비율 평균
    - wm_kept_nbr_share   : 지워진 워터마크 칸의 NLI 가중 8-이웃 중 남은 워터마크 칸 비율 평균
    - in_tie_group_share  : 지운 칸 중 이미지 내 동점(>=2칸 동일값) 그룹에 속한 비율
    - boundary_tie_broken : 컷오프 경계값이 지운/남은 양쪽에 걸쳐 난수로 동점 깨기가 일어났는지 (0.0 또는 1.0)
    - boundary_tie_share  : 지운 칸 중 경계 동점값과 정확히 같은 픽셀 비율
    """
    n_pix = h * w
    erased_flat = np.zeros(n_pix, dtype=bool)
    erased_flat[idx] = True
    erased_2d = erased_flat.reshape(h, w)
    kept_2d = ~erased_2d
    wm_2d = wm_mask_flat.reshape(h, w)
    kept_wm_2d = kept_2d & wm_2d

    # NLI 8-이웃 가중합 (경계 밖은 없는 이웃이므로 유효 이웃 가중치 합으로 정규화)
    # 단, ROAD/Quantus 경계 처리와 직관적 일치도를 보기 위해 유효 이웃 가중치 합으로 나눔
    kept_f = kept_2d.astype(np.float64)
    kept_wm_f = kept_wm_2d.astype(np.float64)
    valid_f = np.ones((h, w), dtype=np.float64)

    def _neighbor_avg(grid: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(grid)
        wsum = np.zeros_like(grid)
        shifts = (
            (-1, 0, NLI_DIRECT_W),
            (1, 0, NLI_DIRECT_W),
            (0, -1, NLI_DIRECT_W),
            (0, 1, NLI_DIRECT_W),
            (-1, -1, NLI_DIAG_W),
            (-1, 1, NLI_DIAG_W),
            (1, -1, NLI_DIAG_W),
            (1, 1, NLI_DIAG_W),
        )
        for dr, dc, wt in shifts:
            src_r = slice(max(0, -dr), min(h, h - dr))
            src_c = slice(max(0, -dc), min(w, w - dc))
            dst_r = slice(max(0, dr), min(h, h + dr))
            dst_c = slice(max(0, dc), min(w, w + dc))
            acc[dst_r, dst_c] += wt * grid[src_r, src_c]
            wsum[dst_r, dst_c] += wt * valid_f[src_r, src_c]
        return acc / np.maximum(wsum, 1e-12)

    kept_nbr_map = _neighbor_avg(kept_f).ravel()
    kept_wm_nbr_map = _neighbor_avg(kept_wm_f).ravel()

    wm_total = int(wm_mask_flat.sum())
    erased_wm_idx = idx[wm_mask_flat[idx]]
    wm_coverage = float(len(erased_wm_idx) / wm_total) if wm_total > 0 else 0.0
    all_kept_nbr_share = float(kept_nbr_map[idx].mean()) if len(idx) > 0 else 0.0
    wm_kept_nbr_share = float(kept_wm_nbr_map[erased_wm_idx].mean()) if len(erased_wm_idx) > 0 else 0.0

    # 동점 지표 계산 (nearest 8x8 64픽셀 평탄화 vs bilinear 연속값의 핵심 차이)
    if len(idx) == 0:
        return wm_coverage, all_kept_nbr_share, wm_kept_nbr_share, 0.0, 0.0, 0.0

    uniq_vals, counts = np.unique(attr_flat, return_counts=True)
    tied_vals = uniq_vals[counts >= 2]
    in_tie_group_share = float(np.isin(attr_flat[idx], tied_vals).mean()) if tied_vals.size > 0 else 0.0

    cutoff_val = attr_flat[idx[-1]]
    erased_at_cutoff = attr_flat[idx] == cutoff_val
    kept_at_cutoff = attr_flat[~erased_flat] == cutoff_val
    boundary_tie_broken = 1.0 if bool(kept_at_cutoff.any()) else 0.0
    boundary_tie_share = float(erased_at_cutoff.mean()) if boundary_tie_broken > 0.0 else 0.0

    return (
        wm_coverage,
        all_kept_nbr_share,
        wm_kept_nbr_share,
        in_tie_group_share,
        boundary_tie_broken,
        boundary_tie_share,
    )


def _solve_chunk(task: tuple[int, int, int, np.ndarray]) -> dict[str, Any]:
    """한 청크의 (pair_idx)에 대해 무잡음 NLI 풀이(z_cf_noiseless, leak)와 기하 지표를 계산한다."""
    from roadleak.imputation import _nli
    from roadleak.types import erased_region

    k, start, stop, attrs_chunk = task
    assert _WORKER_CLEAN is not None
    assert _WORKER_DELTA is not None
    assert _WORKER_PAIR_IDS is not None
    assert _WORKER_WM_MASK is not None

    n_chunk = stop - start
    _, c, h, w = _WORKER_CLEAN.shape
    n_pix = h * w

    z_cf_base = np.empty((n_chunk, c, h, w), dtype=np.float64)
    leak_out = np.zeros((n_chunk, c, h, w), dtype=np.float64)
    idx_list: list[np.ndarray] = []

    wm_cov = np.empty(n_chunk, dtype=np.float64)
    all_nbr = np.empty(n_chunk, dtype=np.float64)
    wm_nbr = np.empty(n_chunk, dtype=np.float64)
    tie_grp = np.empty(n_chunk, dtype=np.float64)
    bnd_brk = np.empty(n_chunk, dtype=np.float64)
    bnd_shr = np.empty(n_chunk, dtype=np.float64)
    leak_l2 = np.empty(n_chunk, dtype=np.float64)
    erased_wm_cnt = np.empty(n_chunk, dtype=np.int32)

    for loc in range(n_chunk):
        gi = start + loc
        pid = int(_WORKER_PAIR_IDS[gi])
        clean = _WORKER_CLEAN[gi]
        delta = _WORKER_DELTA[gi]
        shortcut = clean + delta
        attr = attrs_chunk[loc]

        region = erased_region(attr, k, _WORKER_TIE_SEED, pid)
        idx = region.idx
        idx_list.append(idx)

        # 기하 지표 계산
        g = _mask_geometry(attr, idx, _WORKER_WM_MASK, h, w)
        wm_cov[loc], all_nbr[loc], wm_nbr[loc], tie_grp[loc], bnd_brk[loc], bnd_shr[loc] = g
        erased_wm_cnt[loc] = int(_WORKER_WM_MASK[idx].sum())

        # 무잡음 NLI 풀이 (6채널 1회 풀이 또는 3채널 2회 풀이)
        if _WORKER_USE_6CH:
            stacked = np.concatenate([clean, delta], axis=0)
            solved = _nli.solve(stacked, idx)
            sol_clean = solved[:c]
            sol_delta = solved[c:]
        else:
            sol_clean = _nli.solve(clean, idx)
            sol_delta = _nli.solve(delta, idx)

        # counterfactual 무잡음: kept=shortcut, erased=L_M(clean)
        cf_img = shortcut.copy()
        cf_img.reshape(c, n_pix)[:, idx] = sol_clean.reshape(c, n_pix)[:, idx]
        z_cf_base[loc] = cf_img

        # leaked part: erased=L_M(delta), kept=0
        leak_erased = sol_delta.reshape(c, n_pix)[:, idx]
        leak_out[loc].reshape(c, n_pix)[:, idx] = leak_erased
        leak_l2[loc] = float(np.linalg.norm(leak_erased))

    return {
        "start": start,
        "stop": stop,
        "z_cf_base": z_cf_base,
        "leak": leak_out,
        "idx_list": idx_list,
        "wm_coverage": wm_cov,
        "all_kept_nbr_share": all_nbr,
        "wm_kept_nbr_share": wm_nbr,
        "in_tie_group_share": tie_grp,
        "boundary_tie_broken": bnd_brk,
        "boundary_tie_share": bnd_shr,
        "leak_l2": leak_l2,
        "erased_wm_count": erased_wm_cnt,
    }


def load_prereg_config(repo_root: Path):
    """configs/prereg.yaml에서 학습·정규화 설정을 읽는다."""
    import yaml

    from roadleak.training import TrainConfig

    raw = yaml.safe_load((repo_root / "configs" / "prereg.yaml").read_text(encoding="utf-8"))
    prereg = {k: v["value"] for k, v in raw.items()}
    return TrainConfig.from_prereg(prereg), prereg


def load_model_blob(
    ckpt_dir: Path,
    model_id: str,
    role,
    seed: int,
    shortcut,
    cfg,
    allow_weights_only: bool,
) -> tuple[bytes, str, bool]:
    """체크포인트 weights.pt를 검증해 불러온다. (blob, sha256, verified_by_epoch)"""
    from roadleak.training import ResumeError, TrainJob, trained_weights
    from roadleak.types import sha_bytes

    job = TrainJob(model_id=model_id, role=role, seed=seed, shortcut=shortcut)
    try:
        blob = trained_weights(job, cfg, ckpt_dir)
        return blob, sha_bytes(blob), True
    except ResumeError as exc:
        weights_path = ckpt_dir / model_id / "weights.pt"
        if allow_weights_only and weights_path.is_file():
            blob = weights_path.read_bytes()
            print(f"  [경고] {model_id}: epoch 검증 불가({exc}), weights.pt 직접 로드", flush=True)
            return blob, sha_bytes(blob), False
        raise


def compute_all_attributions(
    model,
    shortcut_f64: np.ndarray,
    cfg,
    device,
    *,
    batch_size: int = 16,
    ig_steps: int = 64,
) -> dict[str, np.ndarray]:
    """한 모델에 대해 11개 ranking의 attribution map (N, 1024) float64를 계산한다."""
    import torch
    from captum.attr import (
        GuidedBackprop,
        IntegratedGradients,
        LayerAttribution,
        LayerGradCam,
        Saliency,
    )

    from roadleak.training import _normalize

    model.eval()
    n, _, h, w = shortcut_f64.shape
    n_pix = h * w
    out: dict[str, np.ndarray] = {name: np.empty((n, n_pix), dtype=np.float64) for name in RANKINGS}

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        x_raw = torch.from_numpy(np.ascontiguousarray(shortcut_f64[start:stop], dtype=np.float32)).to(device)
        x_norm = _normalize(x_raw, cfg)
        target = torch.full((stop - start,), TARGET_CLASS, dtype=torch.long, device=device)

        # 1) Grad-CAM layer4: ReLU=False / True (CPU에서 interpolate해 결정론 보장)
        model.zero_grad(set_to_none=True)
        x_in = x_norm.detach().clone().requires_grad_(True)
        cam_l4_raw = LayerGradCam(model, model.layer4).attribute(x_in, target=target, relu_attributions=False)
        cam_l4_cpu = cam_l4_raw.detach().cpu()
        cam_l4_relu_cpu = torch.relu(cam_l4_cpu)

        up_l4_nn_nr = LayerAttribution.interpolate(cam_l4_cpu, (h, w), interpolate_mode="nearest")
        up_l4_nn_r = LayerAttribution.interpolate(cam_l4_relu_cpu, (h, w), interpolate_mode="nearest")
        up_l4_bi_nr = LayerAttribution.interpolate(cam_l4_cpu, (h, w), interpolate_mode="bilinear")
        up_l4_bi_r = LayerAttribution.interpolate(cam_l4_relu_cpu, (h, w), interpolate_mode="bilinear").clamp_min(0.0)

        out["gc_l4_nearest_norelu"][start:stop] = up_l4_nn_nr.reshape(stop - start, n_pix).double().numpy()
        out["gc_l4_nearest_relu"][start:stop] = up_l4_nn_r.reshape(stop - start, n_pix).double().numpy()
        out["gc_l4_bilinear_norelu"][start:stop] = up_l4_bi_nr.reshape(stop - start, n_pix).double().numpy()
        out["gc_l4_bilinear_relu"][start:stop] = up_l4_bi_r.reshape(stop - start, n_pix).double().numpy()

        # 2) Grad-CAM layer3 (8x8): T10 동일(nearest, ReLU=False) + 표준(bilinear, ReLU=True)
        model.zero_grad(set_to_none=True)
        x_in = x_norm.detach().clone().requires_grad_(True)
        cam_l3_raw = LayerGradCam(model, model.layer3).attribute(x_in, target=target, relu_attributions=False)
        cam_l3_cpu = cam_l3_raw.detach().cpu()
        cam_l3_relu_cpu = torch.relu(cam_l3_cpu)

        up_l3_nn_nr = LayerAttribution.interpolate(cam_l3_cpu, (h, w), interpolate_mode="nearest")
        up_l3_bi_r = LayerAttribution.interpolate(cam_l3_relu_cpu, (h, w), interpolate_mode="bilinear").clamp_min(0.0)
        out["gc_l3_nearest_norelu"][start:stop] = up_l3_nn_nr.reshape(stop - start, n_pix).double().numpy()
        out["gc_l3_bilinear_relu"][start:stop] = up_l3_bi_r.reshape(stop - start, n_pix).double().numpy()

        # 3) Grad-CAM layer2 (16x16): 표준(bilinear, ReLU=True)
        model.zero_grad(set_to_none=True)
        x_in = x_norm.detach().clone().requires_grad_(True)
        cam_l2_raw = LayerGradCam(model, model.layer2).attribute(x_in, target=target, relu_attributions=True)
        cam_l2_cpu = cam_l2_raw.detach().cpu()
        up_l2_bi_r = LayerAttribution.interpolate(cam_l2_cpu, (h, w), interpolate_mode="bilinear").clamp_min(0.0)
        out["gc_l2_bilinear_relu"][start:stop] = up_l2_bi_r.reshape(stop - start, n_pix).double().numpy()

        # 4) Guided Backprop + Guided Grad-CAM (gc_l4_bilinear_relu × Guided Backprop)
        model.zero_grad(set_to_none=True)
        x_in = x_norm.detach().clone().requires_grad_(True)
        gb_raw = GuidedBackprop(model).attribute(x_in, target=target).detach().cpu().double()
        out["guided_backprop"][start:stop] = gb_raw.abs().sum(dim=1).reshape(stop - start, n_pix).numpy()

        # Guided Grad-CAM: 원 논문(Selvaraju et al. 2017) 정의대로 ReLU+bilinear Grad-CAM과 요소별 곱 후 |·| 채널 합
        ggc_raw = up_l4_bi_r.double() * gb_raw
        out["guided_grad_cam"][start:stop] = ggc_raw.abs().sum(dim=1).reshape(stop - start, n_pix).numpy()

        # 5) Saliency (abs=False 후 |·| 채널 합, roadleak.attribution.methods와 동일)
        model.zero_grad(set_to_none=True)
        x_in = x_norm.detach().clone().requires_grad_(True)
        sal_raw = Saliency(model).attribute(x_in, target=target, abs=False).detach().cpu().double()
        out["saliency"][start:stop] = sal_raw.abs().sum(dim=1).reshape(stop - start, n_pix).numpy()

        # 6) Integrated Gradients (zero baseline, 64 steps, |·| 채널 합)
        model.zero_grad(set_to_none=True)
        x_in = x_norm.detach().clone().requires_grad_(True)
        ig_raw = (
            IntegratedGradients(model)
            .attribute(
                x_in,
                baselines=torch.zeros_like(x_in),
                target=target,
                n_steps=ig_steps,
                internal_batch_size=batch_size,
            )
            .detach()
            .cpu()
            .double()
        )
        out["integrated_gradients"][start:stop] = ig_raw.abs().sum(dim=1).reshape(stop - start, n_pix).numpy()

    return out


def run_selfchecks(
    model,
    clean_f64: np.ndarray,
    shortcut_f64: np.ndarray,
    pair_ids: np.ndarray,
    attrs: dict[str, np.ndarray],
    cfg,
    device,
    *,
    sigma: float,
    tie_seed: int,
    attr_batch: int = 16,
) -> tuple[dict[str, Any], bool]:
    """실행 전 핵심 수학·구현 항등식을 검증한다."""
    import torch

    from roadleak.attribution.methods import attribution_maps
    from roadleak.imputation import _nli
    from roadleak.training import _normalize
    from roadleak.types import draw_stored_noise, erased_region

    # 1) 기존 roadleak.attribution.methods.attribution_maps와의 일치 검증 (첫 배치 동일 크기로 비교)
    n_chk = min(attr_batch, len(shortcut_f64))
    x_raw = torch.from_numpy(np.ascontiguousarray(shortcut_f64[:n_chk], dtype=np.float32)).to(device)
    x_norm = _normalize(x_raw, cfg)
    target = torch.full((n_chk,), TARGET_CLASS, dtype=torch.long, device=device)

    ref_gc = attribution_maps(model, x_norm, target, "grad_cam", layer=model.layer4)
    ref_ig = attribution_maps(
        model, x_norm, target, "integrated_gradients", ig_steps=64, internal_batch_size=attr_batch
    )
    ref_sal = attribution_maps(model, x_norm, target, "saliency")
    ref_gb = attribution_maps(model, x_norm, target, "guided_backprop")

    attr_diffs = {
        "gc_l4_nearest_norelu_vs_repo": float(np.max(np.abs(attrs["gc_l4_nearest_norelu"][:n_chk] - ref_gc))),
        "integrated_gradients_vs_repo": float(np.max(np.abs(attrs["integrated_gradients"][:n_chk] - ref_ig))),
        "saliency_vs_repo": float(np.max(np.abs(attrs["saliency"][:n_chk] - ref_sal))),
        "guided_backprop_vs_repo": float(np.max(np.abs(attrs["guided_backprop"][:n_chk] - ref_gb))),
    }
    for key, val in attr_diffs.items():
        if val > 1e-6:
            raise RuntimeError(f"자체 검증 실패: {key} diff={val:.3e} > 1e-6")

    # 2) NLI 6채널 동시 풀이 가능 여부 및 선형 항등식 검증 (무작위 100셀)
    rng = np.random.default_rng(20261215)
    c, h, w = clean_f64.shape[1:]
    n_pix = h * w
    delta_f64 = shortcut_f64 - clean_f64

    use_6ch = True
    try:
        test_idx = erased_region(attrs["gc_l4_bilinear_relu"][0], 10, tie_seed, int(pair_ids[0])).idx
        sol6 = _nli.solve(np.concatenate([clean_f64[0], delta_f64[0]], axis=0), test_idx)
        sol_c = _nli.solve(clean_f64[0], test_idx)
        sol_d = _nli.solve(delta_f64[0], test_idx)
        diff_6ch_probe = max(
            float(np.max(np.abs(sol6[:c] - sol_c))),
            float(np.max(np.abs(sol6[c:] - sol_d))),
        )
        if diff_6ch_probe > 1e-12:
            use_6ch = False
    except (ValueError, IndexError, TypeError, RuntimeError):
        use_6ch = False

    max_6ch_err = 0.0
    max_linear_err = 0.0
    max_kept_err = 0.0
    n_cells = 100
    for _ in range(n_cells):
        gi = int(rng.integers(0, len(clean_f64)))
        rk = str(RANKINGS[int(rng.integers(0, len(RANKINGS)))])
        k = int(DEFAULT_KS[int(rng.integers(0, len(DEFAULT_KS)))])
        seed = int(DEFAULT_NOISE_SEEDS[int(rng.integers(0, len(DEFAULT_NOISE_SEEDS)))])
        pid = int(pair_ids[gi])

        region = erased_region(attrs[rk][gi], k, tie_seed, pid)
        idx = region.idx
        noise = draw_stored_noise(seed, pid, k, c, len(idx))

        clean = clean_f64[gi]
        shortcut = shortcut_f64[gi]
        delta = delta_f64[gi]

        sol_c = _nli.solve(clean, idx)
        sol_d = _nli.solve(delta, idx)
        sol_xprime = _nli.solve(shortcut, idx)

        if use_6ch:
            sol6 = _nli.solve(np.concatenate([clean, delta], axis=0), idx)
            max_6ch_err = max(
                max_6ch_err,
                float(np.max(np.abs(sol6[:c] - sol_c))),
                float(np.max(np.abs(sol6[c:] - sol_d))),
            )

        # z_cf + L_M(delta) vs Quantus NLI(x') + sigma * eps
        z_cf = shortcut.copy()
        z_cf.reshape(c, n_pix)[:, idx] = sol_c.reshape(c, n_pix)[:, idx] + sigma * noise.values

        z_act_decomp = z_cf.copy()
        z_act_decomp.reshape(c, n_pix)[:, idx] += sol_d.reshape(c, n_pix)[:, idx]

        z_act_direct = shortcut.copy()
        z_act_direct.reshape(c, n_pix)[:, idx] = sol_xprime.reshape(c, n_pix)[:, idx] + sigma * noise.values

        max_linear_err = max(max_linear_err, float(np.max(np.abs(z_act_decomp - z_act_direct))))

        keep = np.ones(n_pix, dtype=bool)
        keep[idx] = False
        max_kept_err = max(
            max_kept_err,
            float(np.max(np.abs(z_cf.reshape(c, n_pix)[:, keep] - shortcut.reshape(c, n_pix)[:, keep]))),
            float(np.max(np.abs(z_act_decomp.reshape(c, n_pix)[:, keep] - shortcut.reshape(c, n_pix)[:, keep]))),
        )

    if max_linear_err >= 1e-9 or max_kept_err > 0.0 or (use_6ch and max_6ch_err >= 1e-12):
        raise RuntimeError(
            f"NLI 자체 검증 실패: linear={max_linear_err:.3e}, kept={max_kept_err:.3e}, 6ch={max_6ch_err:.3e}"
        )

    report = {
        "attr_diffs_vs_repo": attr_diffs,
        "use_6ch_stacked_solve": use_6ch,
        "n_checked_cells": n_cells,
        "max_6ch_err": max_6ch_err,
        "max_linear_identity_err": max_linear_err,
        "max_kept_region_err": max_kept_err,
        "passed": True,
    }
    return report, use_6ch


def save_visual_examples(
    out_path: Path,
    clean_f64: np.ndarray,
    shortcut_f64: np.ndarray,
    pair_ids: np.ndarray,
    attrs: dict[str, np.ndarray],
    *,
    sigma: float,
    tie_seed: int,
    noise_seed: int = 2,
    example_indices: tuple[int, ...] = (0, 5, 12),
) -> None:
    """정성적 그림(Figure 4)용 대표 사진 3장의 map, 마스크, actual/counterfactual 채움을 저장한다."""
    from roadleak.imputation import _nli
    from roadleak.types import draw_stored_noise, erased_region

    c, h, w = clean_f64.shape[1:]
    n_pix = h * w
    delta_f64 = shortcut_f64 - clean_f64

    payload: dict[str, Any] = {
        "example_indices": np.asarray(example_indices, dtype=np.int64),
        "pair_ids": np.asarray([pair_ids[i] for i in example_indices], dtype=np.int64),
        "rankings": np.asarray(VISUAL_RANKINGS),
        "ks": np.asarray(VISUAL_KS, dtype=np.int64),
        "clean": clean_f64[list(example_indices)],
        "shortcut": shortcut_f64[list(example_indices)],
    }

    for rk in VISUAL_RANKINGS:
        payload[f"attr__{rk}"] = attrs[rk][list(example_indices)].reshape(len(example_indices), h, w)
        for k in VISUAL_KS:
            masks = np.zeros((len(example_indices), h, w), dtype=bool)
            cf_imgs = np.empty((len(example_indices), c, h, w), dtype=np.float64)
            act_imgs = np.empty((len(example_indices), c, h, w), dtype=np.float64)
            leak_imgs = np.zeros((len(example_indices), c, h, w), dtype=np.float64)
            for pos, gi in enumerate(example_indices):
                pid = int(pair_ids[gi])
                region = erased_region(attrs[rk][gi], k, tie_seed, pid)
                idx = region.idx
                noise = draw_stored_noise(noise_seed, pid, k, c, len(idx))

                m_flat = np.zeros(n_pix, dtype=bool)
                m_flat[idx] = True
                masks[pos] = m_flat.reshape(h, w)

                sol_c = _nli.solve(clean_f64[gi], idx)
                sol_d = _nli.solve(delta_f64[gi], idx)

                cf = shortcut_f64[gi].copy()
                cf.reshape(c, n_pix)[:, idx] = sol_c.reshape(c, n_pix)[:, idx] + sigma * noise.values
                lk = np.zeros((c, h, w), dtype=np.float64)
                lk.reshape(c, n_pix)[:, idx] = sol_d.reshape(c, n_pix)[:, idx]

                cf_imgs[pos] = cf
                leak_imgs[pos] = lk
                act_imgs[pos] = cf + lk

            payload[f"mask__{rk}__k{k}"] = masks
            payload[f"cf__{rk}__k{k}"] = cf_imgs
            payload[f"act__{rk}__k{k}"] = act_imgs
            payload[f"leak__{rk}__k{k}"] = leak_imgs

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, out_path)


def score_one_model(
    model_id: str,
    role_str: str,
    pred_fn,
    attrs: dict[str, np.ndarray],
    pair_ids: np.ndarray,
    ks: tuple[int, ...],
    noise_seeds: tuple[int, ...],
    sigma: float,
    pool: ProcessPoolExecutor,
    *,
    chunk_size: int = 125,
    gpu_batch: int = 512,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """한 모델의 11개 ranking × ks × (cf, actual) × noise_seeds 점수와 기하표를 계산한다."""
    from roadleak.types import draw_stored_noise

    n_imgs = len(pair_ids)
    c, h, w = 3, 32, 32
    n_pix = h * w

    score_chunks: list[pd.DataFrame] = []
    geom_rows: list[dict[str, Any]] = []

    def _predict_probs(arr_f64: np.ndarray) -> np.ndarray:
        out = np.empty((len(arr_f64), 10), dtype=np.float32)
        for s in range(0, len(arr_f64), gpu_batch):
            e = min(s + gpu_batch, len(arr_f64))
            out[s:e] = pred_fn(np.ascontiguousarray(arr_f64[s:e], dtype=np.float32))
        return out

    for rk in RANKINGS:
        t_rk = time.monotonic()
        attr_arr = attrs[rk]
        for k in ks:
            tasks = [
                (k, s, min(s + chunk_size, n_imgs), attr_arr[s : min(s + chunk_size, n_imgs)])
                for s in range(0, n_imgs, chunk_size)
            ]
            results = list(pool.map(_solve_chunk, tasks))

            z_cf_base = np.concatenate([r["z_cf_base"] for r in results], axis=0)
            leak = np.concatenate([r["leak"] for r in results], axis=0)
            idx_all = [idx for r in results for idx in r["idx_list"]]
            n_erased_val = int(len(idx_all[0])) if idx_all else 0

            wm_cov = np.concatenate([r["wm_coverage"] for r in results])
            all_nbr = np.concatenate([r["all_kept_nbr_share"] for r in results])
            wm_nbr = np.concatenate([r["wm_kept_nbr_share"] for r in results])
            tie_grp = np.concatenate([r["in_tie_group_share"] for r in results])
            bnd_brk = np.concatenate([r["boundary_tie_broken"] for r in results])
            bnd_shr = np.concatenate([r["boundary_tie_share"] for r in results])
            leak_l2 = np.concatenate([r["leak_l2"] for r in results])
            erased_wm_cnt = np.concatenate([r["erased_wm_count"] for r in results])

            # 기하 지표는 noise_seed와 무관하므로 (model, ranking, k)당 1행으로 정확히 요약 저장
            has_wm = erased_wm_cnt > 0
            geom_rows.append(
                {
                    "model_id": model_id,
                    "model_role": role_str,
                    "ranking": rk,
                    "k": int(k),
                    "n_erased": n_erased_val,
                    "wm_coverage": float(wm_cov.mean()),
                    "all_kept_nbr_share": float(all_nbr.mean()),
                    "wm_kept_nbr_share": float(wm_nbr[has_wm].mean()) if bool(has_wm.any()) else 0.0,
                    "wm_erased_photo_share": float(has_wm.mean()),
                    "in_tie_group_share": float(tie_grp.mean()),
                    "boundary_tie_broken_rate": float(bnd_brk.mean()),
                    "boundary_tie_share": float(bnd_shr.mean()),
                    "leak_l2_mean": float(leak_l2.mean()),
                    "leak_l2_nonzero_rate": float((leak_l2 > 0.0).mean()),
                }
            )

            # 저장된 noise를 각 seed별로 더해 counterfactual과 actual을 짝지어 추론
            for nseed in noise_seeds:
                z_cf = z_cf_base.copy()
                if n_erased_val > 0:
                    for i in range(n_imgs):
                        idx = idx_all[i]
                        eps = draw_stored_noise(nseed, int(pair_ids[i]), k, c, len(idx)).values
                        z_cf[i].reshape(c, n_pix)[:, idx] += sigma * eps
                z_act = z_cf + leak

                probs_cf = _predict_probs(z_cf)
                probs_act = _predict_probs(z_act)

                for imp_label, probs in (("counterfactual", probs_cf), ("actual-s1", probs_act)):
                    p_cat = probs[:, TARGET_CLASS].astype(np.float64)
                    corr = probs.argmax(axis=1) == TARGET_CLASS
                    score_chunks.append(
                        pd.DataFrame(
                            {
                                "model_id": model_id,
                                "model_role": role_str,
                                "noise_seed": np.int32(nseed),
                                "ranking": rk,
                                "imputation": imp_label,
                                "k": np.int32(k),
                                "pair_id": pair_ids.astype(np.int64),
                                "n_erased": np.int32(n_erased_val),
                                "p_correct": p_cat,
                                "correct": corr,
                            }
                        )
                    )
        print(f"    [{model_id}] {rk:22s} 완료 ({time.monotonic() - t_rk:.1f}s)", flush=True)

    return pd.concat(score_chunks, ignore_index=True), pd.DataFrame(geom_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.2, help="워터마크 세기 α (기본 0.2).")
    parser.add_argument("--data-dir", type=Path, required=True, help="CIFAR-10 데이터 루트.")
    parser.add_argument("--checkpoints", type=Path, required=True, help="체크포인트 폴더 (main-*, negative_control-*).")
    parser.add_argument("--out-dir", type=Path, required=True, help="원시 parquet 및 자체 검증 출력 폴더.")
    parser.add_argument("--main-seeds", type=int, nargs="*", default=list(range(12)), help="main 모델 seed 목록 (기본 0..11).")
    parser.add_argument(
        "--neg-seeds",
        type=int,
        nargs="*",
        default=[100, 101, 102, 103],
        help="negative_control 모델 seed 목록 (기본 100..103; 빈 값이면 생략).",
    )
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS), help="채점할 k(%) 목록.")
    parser.add_argument("--noise-seeds", type=int, nargs="+", default=list(DEFAULT_NOISE_SEEDS), help="측정 noise seed 목록.")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA, help="NLI noise 크기 σ (기본 0.01).")
    parser.add_argument("--tie-seed", type=int, default=DEFAULT_TIE_SEED, help="동점 깨기 seed (기본 0).")
    parser.add_argument("--limit-photos", type=int, default=1000, help="평가 고양이 사진 수 (기본 1000; 스모크 테스트용 축소 가능).")
    parser.add_argument("--device", type=str, default="auto", help="실행 장치 (auto, cuda, cpu).")
    parser.add_argument("--workers", type=int, default=8, help="NLI 풀이 병렬 워커 수 (기본 8).")
    parser.add_argument("--gpu-batch", type=int, default=512, help="GPU 추론 배치 크기.")
    parser.add_argument("--attr-batch", type=int, default=16, help="Attribution 추출 배치 크기 (step5_run.ATTR_BATCH=16 동일).")
    parser.add_argument(
        "--allow-weights-only",
        action="store_true",
        help="epoch-*.pt가 없는 체크포인트도 weights.pt만으로 로드를 허용한다.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()

    import torch

    from roadleak.data import build_splits, load_cifar10
    from roadleak.training import _Deterministic, network, predictor
    from roadleak.types import ModelRole, ShortcutDescriptor, apply_shortcut, shortcut_slices

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    cfg, _prereg = load_prereg_config(REPO_ROOT)
    desc = ShortcutDescriptor(size=WATERMARK_SIZE, alpha=float(args.alpha), color=WATERMARK_COLOR, corner=WATERMARK_CORNER)
    ks = tuple(sorted({int(k) for k in args.ks}))
    noise_seeds = tuple(int(s) for s in args.noise_seeds)

    print(
        f"[Grad-CAM 심층 검증 시작] alpha={args.alpha}, models=main({len(args.main_seeds)})+neg({len(args.neg_seeds)}), "
        f"rankings={len(RANKINGS)}, ks={len(ks)}, seeds={list(noise_seeds)}, sigma={args.sigma}, "
        f"photos={args.limit_photos}, device={device}, workers={args.workers}",
        flush=True,
    )

    train_u8, train_y, test_u8, test_y = load_cifar10(str(args.data_dir))
    splits = build_splits(train_u8, train_y, test_u8, test_y, target=TARGET_CLASS, n_test=args.limit_photos)
    test_split = splits["test"]
    clean_f64 = test_split.images
    pair_ids = test_split.ids
    shortcut_f64 = np.stack([apply_shortcut(img, desc) for img in clean_f64], axis=0)
    delta_f64 = shortcut_f64 - clean_f64

    wm_mask_2d = np.zeros((32, 32), dtype=bool)
    rows_sl, cols_sl = shortcut_slices(desc, 32, 32)
    wm_mask_2d[rows_sl, cols_sl] = True
    wm_mask_flat = wm_mask_2d.ravel()

    out_dir = args.out_dir.resolve()
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 모델 목록 구성 (존재하는 체크포인트만)
    model_specs: list[tuple[str, ModelRole, int, ShortcutDescriptor | None]] = []
    for s in args.main_seeds:
        mid = f"main-{int(s):03d}"
        if (args.checkpoints / mid / "weights.pt").is_file():
            model_specs.append((mid, ModelRole.MAIN, int(s), desc))
        else:
            print(f"  [건너뜀] {mid}/weights.pt 없음", flush=True)
    for s in args.neg_seeds:
        mid = f"negative_control-{int(s):03d}"
        if (args.checkpoints / mid / "weights.pt").is_file():
            model_specs.append((mid, ModelRole.NEGATIVE_CONTROL, int(s), None))
        else:
            print(f"  [건너뜀] {mid}/weights.pt 없음", flush=True)

    if not model_specs:
        raise SystemExit(f"체크포인트가 하나도 없습니다: {args.checkpoints}")

    print(f"[체크포인트 확인] 총 {len(model_specs)}개 모델 대상", flush=True)

    # 첫 모델로 자체 검증 수행 (6채널 풀이 가능 여부 및 항등식 확인)
    first_mid, first_role, first_seed, first_sc = model_specs[0]
    first_blob, _, _ = load_model_blob(
        args.checkpoints, first_mid, first_role, first_seed, first_sc, cfg, args.allow_weights_only
    )
    with _Deterministic():
        first_net = network(first_blob, device)
        first_attrs = compute_all_attributions(first_net, shortcut_f64, cfg, device, batch_size=args.attr_batch)
        selfcheck_report, use_6ch = run_selfchecks(
            first_net,
            clean_f64,
            shortcut_f64,
            pair_ids,
            first_attrs,
            cfg,
            device,
            sigma=args.sigma,
            tie_seed=args.tie_seed,
            attr_batch=args.attr_batch,
        )
    (out_dir / "selfcheck.json").write_text(
        json.dumps(selfcheck_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[자체 검증 통과] 6ch={use_6ch} | linear_err={selfcheck_report['max_linear_identity_err']:.2e} | "
        f"gc_vs_repo={selfcheck_report['attr_diffs_vs_repo']['gc_l4_nearest_norelu_vs_repo']:.2e}",
        flush=True,
    )

    # 대표 모델(첫 main 모델)에서 시각 예시 저장 (미존재 시)
    vis_path = out_dir / "examples" / "visual_examples.npz"
    if not vis_path.exists() and first_role == ModelRole.MAIN:
        ex_idx = tuple(i for i in (0, 5, 12) if i < len(clean_f64))
        save_visual_examples(
            vis_path,
            clean_f64,
            shortcut_f64,
            pair_ids,
            first_attrs,
            sigma=args.sigma,
            tie_seed=args.tie_seed,
            noise_seed=noise_seeds[0],
            example_indices=ex_idx,
        )
        print(f"[시각 예시 저장] {vis_path}", flush=True)

    del first_net

    # 워커 풀 1회 생성 후 모든 모델 순차 채점 (모델별 원자적 저장으로 자동 재개 지원)
    workers = max(1, int(args.workers))
    chunk_size = max(16, (len(clean_f64) + workers * 2 - 1) // (workers * 2))
    model_records: list[dict[str, Any]] = []

    # CUDA 초기화 이후 Linux fork 충돌을 막기 위해 spawn 컨텍스트로 CPU 워커 풀 생성
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(clean_f64, delta_f64, pair_ids, wm_mask_flat, args.tie_seed, use_6ch),
    ) as pool:
        for idx_m, (mid, role, seed, sc) in enumerate(model_specs):
            score_path = raw_dir / f"{mid}_scores.parquet"
            geom_path = raw_dir / f"{mid}_geom.parquet"
            meta_path = raw_dir / f"{mid}_meta.json"

            blob, ckpt_sha, verified_epoch = load_model_blob(
                args.checkpoints, mid, role, seed, sc, cfg, args.allow_weights_only
            )

            if score_path.exists() and geom_path.exists() and meta_path.exists():
                prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if prev_meta.get("checkpoint_sha256") == ckpt_sha and prev_meta.get("ks") == list(ks):
                    print(f"[{idx_m + 1}/{len(model_specs)}] {mid}: 이미 완료됨, 건너뜀", flush=True)
                    model_records.append(prev_meta)
                    continue

            t_m = time.monotonic()
            print(f"\n[{idx_m + 1}/{len(model_specs)}] {mid} ({role.value}) 채점 시작...", flush=True)

            if idx_m == 0:
                attrs = first_attrs
            else:
                with _Deterministic():
                    net = network(blob, device)
                    attrs = compute_all_attributions(net, shortcut_f64, cfg, device, batch_size=args.attr_batch)
                del net

            # 각 ranking map 해시 기록 (재현성)
            map_hashes = {
                rk: hashlib.sha256(np.ascontiguousarray(attrs[rk]).tobytes()).hexdigest()[:16] for rk in RANKINGS
            }

            pred_fn = predictor(blob, cfg, device)
            df_scores, df_geom = score_one_model(
                mid,
                role.value,
                pred_fn,
                attrs,
                pair_ids,
                ks,
                noise_seeds,
                args.sigma,
                pool,
                chunk_size=chunk_size,
                gpu_batch=args.gpu_batch,
            )

            tmp_s = score_path.with_suffix(".tmp.parquet")
            tmp_g = geom_path.with_suffix(".tmp.parquet")
            df_scores.to_parquet(tmp_s, index=False)
            df_geom.to_parquet(tmp_g, index=False)
            os.replace(tmp_s, score_path)
            os.replace(tmp_g, geom_path)

            elapsed_m = round(time.monotonic() - t_m, 1)
            m_meta = {
                "model_id": mid,
                "model_role": role.value,
                "seed": seed,
                "checkpoint_sha256": ckpt_sha,
                "verified_by_epoch": verified_epoch,
                "alpha": float(args.alpha),
                "ks": list(ks),
                "noise_seeds": list(noise_seeds),
                "sigma": float(args.sigma),
                "tie_seed": int(args.tie_seed),
                "n_photos": len(clean_f64),
                "n_score_rows": int(len(df_scores)),
                "n_geom_rows": int(len(df_geom)),
                "map_sha256_prefix": map_hashes,
                "elapsed_seconds": elapsed_m,
            }
            meta_path.write_text(json.dumps(m_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            model_records.append(m_meta)
            print(f"  [{mid}] 저장 완료 ({elapsed_m:.1f}s, {len(df_scores):,}행)", flush=True)

    run_meta = {
        "experiment": "gradcam-variants",
        "status": "exploratory",
        "alpha": float(args.alpha),
        "watermark_size": WATERMARK_SIZE,
        "watermark_color": list(WATERMARK_COLOR),
        "watermark_corner": WATERMARK_CORNER,
        "rankings": list(RANKINGS),
        "summary_range_ks": list(SUMMARY_RANGE_KS),
        "paper_grid_ks": list(PAPER_GRID_KS),
        "ks": list(ks),
        "noise_seeds": list(noise_seeds),
        "sigma": float(args.sigma),
        "tie_seed": int(args.tie_seed),
        "n_photos": len(clean_f64),
        "checkpoints_dir": str(args.checkpoints),
        "selfcheck": selfcheck_report,
        "models": model_records,
        "total_elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[전체 완료] 총 소요 시간: {run_meta['total_elapsed_seconds']:.1f}s | 결과 폴더: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
