"""자연 이미지(clean CIFAR-10) 주파수 대역(LF/MF/HF)이 class confidence와 ROAD NLI 복원에 주는 영향 검증.

이 스크립트는 모델 재학습 없이 `negative_control-100`~`103` ResNet-18 4개와 clean CIFAR-10 1,000장에서
두 가지 실험을 수행하여, "NLI의 저주파 선택 복원이 실제로 class confidence와 ROAD 점수 왜곡으로 이어진다"는
인과 고리를 직접 검증합니다.

1. Part 1 (원본 이미지 주파수 필터링 → class confidence 영향):
   - 1-A: 2D-FFT 방사형 반지름 r_cut ∈ {1, 2, 3, 4, 6, 8, 10, 12, 16}에서
     low-pass(r ≤ r_cut) vs high-pass(DC + r > r_cut) 필터링 시 P(correct)·정확도 변화.
   - 1-B: natural_image_nli_v2와 동일한 3개 대역(LF: 1≤r≤4, MF: 4<r≤9, HF: r>9, DC 유지)의
     단독 제거(drop_LF/MF/HF) 및 단독 유지(only_LF/MF/HF) 시 class confidence 변화.

2. Part 2 (ROAD NLI 주파수 대역 이식 — Frequency-Band Transplant):
   - mean_fill(정보 복원 0%)을 기준선으로 두고, 2D-FFT 공간에서 오직 특정 대역(LF, MF, HF, LF+MF)만
     NLI(noise=0) 복원 스펙트럼으로 교체했을 때 P(correct)와 정확도가 얼마나 되살아나는지 측정.
   - Grad-CAM L4(8×8) → L3(4×4) → L2(2×2) → IG(1×1) → Saliency(1×1) 사다리에서
     "저주파 복원이 실제로 ROAD 점수 상승을 주도하는가"를 95% Crossed Bootstrap CI로 검증.

실행 예시 (Moana 계산 노드, 약 8~12분):
    srun --account=ugrad_advisor_x --partition=debug_ugrad_advisor_x --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:40:00 \
      /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/natural_image_freq_confidence.py \
        --data-dir /data/woghd813/datasets/cifar10 \
        --checkpoints /data/mouseku/roadleak-storage/run-002/checkpoints \
        --out-dir reports/natural-image-freq-confidence/tables
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

DEFAULT_MODELS = (
    "negative_control-100",
    "negative_control-101",
    "negative_control-102",
    "negative_control-103",
)

# 8x8 -> 4x4 -> 2x2 -> 1x1 블록 크기 사다리
DEFAULT_RANKINGS = (
    "grad_cam_layer4",
    "grad_cam_layer3",
    "grad_cam_layer2",
    "integrated_gradients",
    "saliency",
)

# ROAD 원논문 표준 k 눈금
DEFAULT_KS = (10, 20, 30, 40, 50, 70, 90)
DEFAULT_RCUTS = (1, 2, 3, 4, 6, 8, 10, 12, 16)

# 32x32 2D-FFT 방사형 주파수 대역 마스크 (v2와 100% 동일한 정의)
_FY, _FX = np.meshgrid(np.arange(32) - 16, np.arange(32) - 16, indexing="ij")
_FRAD = np.sqrt(_FY**2 + _FX**2)
DC_MASK = _FRAD == 0.0
LF_MASK = (_FRAD >= 1.0) & (_FRAD <= 4.0)
MF_MASK = (_FRAD > 4.0) & (_FRAD <= 9.0)
HF_MASK = _FRAD > 9.0
LF_MF_MASK = LF_MASK | MF_MASK

HYBRID_VARIANTS = (
    "mean_fill",
    "mean_plus_nli_LF",
    "mean_plus_nli_MF",
    "mean_plus_nli_HF",
    "mean_plus_nli_LF_MF",
    "nli_s0",
    "nli_drop_LF",
    "nli_drop_HF",
)


def available_cpus() -> int:
    """Slurm 할당을 존중해 사용 가능한 CPU 수를 반환한다."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def _init_nli_worker() -> None:
    """워커마다 BLAS/OpenMP 스레드를 1개로 제한한다."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


def _solve_nli_chunk(args: tuple[np.ndarray, list[np.ndarray]]) -> np.ndarray:
    """워커 프로세스에서 이미지 배치의 Quantus NLI(noise=0) 복원을 계산한다."""
    from roadleak.imputation._nli import solve

    images, idx_list = args
    n = len(idx_list)
    recons = np.empty_like(images, dtype=np.float64)
    for i in range(n):
        recons[i] = solve(images[i], idx_list[i])
    return recons


def fft2_shifted(imgs: np.ndarray) -> np.ndarray:
    """(N, C, H, W) 이미지 배치에 2D-FFT + fftshift를 적용한다."""
    return np.fft.fftshift(np.fft.fft2(imgs, axes=(-2, -1)), axes=(-2, -1))


def ifft2_real_clipped(spec: np.ndarray) -> np.ndarray:
    """중심 정렬된 2D-FFT 스펙트럼을 실수 이미지 [0, 1]로 역변환한다."""
    rec = np.fft.ifft2(np.fft.ifftshift(spec, axes=(-2, -1)), axes=(-2, -1)).real
    return np.clip(rec, 0.0, 1.0)


def filter_images_by_mask(spec_orig: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """2D 주파수 마스크(keep_mask)만 남긴 필터링 이미지를 생성한다."""
    filtered = np.where(keep_mask[None, None, :, :], spec_orig, 0.0)
    return ifft2_real_clipped(filtered)


def transplant_band(spec_base: np.ndarray, spec_donor: np.ndarray, band_mask: np.ndarray) -> np.ndarray:
    """spec_base에서 band_mask 주파수 대역만 spec_donor로 교체한 하이브리드 이미지를 생성한다."""
    mixed = np.where(band_mask[None, None, :, :], spec_donor, spec_base)
    return ifft2_real_clipped(mixed)


def crossed_bootstrap_ci(
    mat: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(n_models, n_images) 행렬의 모델·사진 동시 재표집 crossed bootstrap 95% CI를 계산한다."""
    m, n = mat.shape
    estimate = float(np.mean(mat))
    rng = np.random.default_rng(seed)
    photos = rng.integers(0, n, size=(n_boot, n))
    wp = np.stack([np.bincount(row, minlength=n) for row in photos]).astype(np.float64) / n
    if m > 1:
        models = rng.integers(0, m, size=(n_boot, m))
        wm = np.stack([np.bincount(row, minlength=m) for row in models]).astype(np.float64) / m
        by_pair = mat @ wp.T
        draws = np.einsum("bm,mb->b", wm, by_pair)
    else:
        draws = (mat[0] @ wp.T).ravel()
    lo95, hi95 = np.quantile(draws, [0.025, 0.975])
    return estimate, float(lo95), float(hi95)


def sample_clean_test_images(
    test_images_u8: np.ndarray,
    test_labels: np.ndarray,
    per_class: int,
    sample_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIFAR-10 test에서 클래스마다 `per_class`장을 균등 추출한다(float64 [0,1])."""
    from roadleak.data import TEST_ID, to_float64

    rng = np.random.default_rng(sample_seed)
    chosen_indices: list[np.ndarray] = []
    for cls in range(len(CIFAR10_CLASSES)):
        pool = np.flatnonzero(test_labels == cls)
        if len(pool) < per_class:
            raise ValueError(f"클래스 {cls} 이미지 수({len(pool)})가 요청({per_class})보다 적습니다.")
        chosen_indices.append(np.sort(rng.choice(pool, size=per_class, replace=False)))
    idx = np.sort(np.concatenate(chosen_indices))
    images = to_float64(test_images_u8[idx])
    labels = test_labels[idx].astype(np.int64)
    pair_ids = (TEST_ID + idx).astype(np.int64)
    return images, labels, pair_ids


def load_prereg_train_config(repo_root: Path):
    """configs/prereg.yaml에서 정규화 설정과 IG 파라미터를 읽는다."""
    import yaml

    from roadleak.training import TrainConfig

    raw = yaml.safe_load((repo_root / "configs" / "prereg.yaml").read_text(encoding="utf-8"))
    prereg = {k: v["value"] for k, v in raw.items()}
    cfg = TrainConfig.from_prereg(prereg)
    ig_steps = int(prereg["integrated_gradients"]["steps"])
    tie_seed = int(prereg["tie_seed"])
    return cfg, ig_steps, tie_seed


def generate_rankings(
    blob: bytes,
    cfg,
    device: str,
    images: np.ndarray,
    labels: np.ndarray,
    ranking_names: tuple[str, ...],
    ig_steps: int,
    attr_batch: int = 32,
) -> dict[str, np.ndarray]:
    """Grad-CAM(layer4/3/2) 및 IG/Saliency 중요도 맵 (N, 1024)을 생성한다."""
    import torch

    from roadleak.attribution.methods import attribution_maps
    from roadleak.training import _normalize, network

    model = network(blob, device)
    x = _normalize(torch.as_tensor(images, dtype=torch.float32, device=device), cfg)
    target = torch.as_tensor(labels, dtype=torch.long, device=device)

    out: dict[str, np.ndarray] = {}
    for name in ranking_names:
        if name.startswith("grad_cam_"):
            layer_name = name.removeprefix("grad_cam_")
            layer = model.get_submodule(layer_name)
            method_key = "grad_cam"
        else:
            layer = None
            method_key = name
        chunks = []
        for start in range(0, len(images), attr_batch):
            sl = slice(start, start + attr_batch)
            chunks.append(
                attribution_maps(
                    model,
                    x[sl],
                    target[sl],
                    method_key,
                    layer=layer,
                    ig_steps=ig_steps,
                    signed=False,
                    internal_batch_size=attr_batch,
                )
            )
        out[name] = np.concatenate(chunks, axis=0)
    return out


def predict_with_logits(
    blob: bytes,
    cfg,
    device: str,
    arr_f64: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    model_cache: dict[str, object],
    model_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p_correct, correct, true_logit)을 배치 추론으로 반환한다."""
    import torch

    from roadleak.training import _normalize, network

    if model_key not in model_cache:
        model_cache[model_key] = network(blob, device)
    model = model_cache[model_key]

    n = len(arr_f64)
    p_correct = np.empty(n, dtype=np.float64)
    correct = np.empty(n, dtype=np.float64)
    true_logit = np.empty(n, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.as_tensor(
                np.ascontiguousarray(arr_f64[start:end], dtype=np.float32),
                device=device,
            )
            logits = model(_normalize(xb, cfg))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            logits_np = logits.cpu().numpy()
            bl = labels[start:end]
            ar = np.arange(end - start)
            p_correct[start:end] = probs[ar, bl]
            correct[start:end] = (probs.argmax(axis=1) == bl).astype(np.float64)
            true_logit[start:end] = logits_np[ar, bl]
    return p_correct, correct, true_logit


def format_summary_text(
    part1_band_boot: pd.DataFrame,
    part1_sweep_df: pd.DataFrame,
    part2_boot: pd.DataFrame,
) -> str:
    """Part 1(주파수 대역별 confidence) 및 Part 2(NLI 주파수 이식) 핵심 요약을 생성한다."""
    lines: list[str] = []
    lines.append("=== 1-A. 원본 이미지 주파수 대역 제거/유지 시 class confidence (4모델×1,000장, all_10_classes) ===")
    b1 = part1_band_boot[part1_band_boot["subset"] == "all_10_classes"].copy()
    for _, row in b1.iterrows():
        lines.append(
            f"  {row['condition']:12s} | P(correct)={row['p_est']:.4f} [{row['p_lo95']:.4f}, {row['p_hi95']:.4f}] | "
            f"acc={row['acc_est']:.4f} [{row['acc_lo95']:.4f}, {row['acc_hi95']:.4f}] | "
            f"logit={row['logit_est']:+.2f}"
        )
    lines.append("")

    lines.append("=== 1-B. 반지름 r_cut 스윕: Low-pass(r<=r_cut) vs High-pass(DC + r>r_cut) 평균 P(correct) ===")
    sp = part1_sweep_df.groupby(["filter_type", "r_cut"])[["p_correct", "accuracy"]].mean().unstack("filter_type")
    lines.append(sp.round(4).to_string())
    lines.append("")

    lines.append("=== 2. ROAD NLI 주파수 대역 이식 (mean_fill 기준선 대비 P(correct) 회복량, all_10_classes) ===")
    p2 = part2_boot[part2_boot["subset"] == "all_10_classes"]
    piv_p = p2.pivot_table(index="ranking", columns="variant", values="p_est", aggfunc="mean")
    cols = [v for v in HYBRID_VARIANTS if v in piv_p.columns]
    rows = [r for r in DEFAULT_RANKINGS if r in piv_p.index]
    lines.append("  [절대 P(correct)]")
    lines.append(piv_p.loc[rows, cols].round(4).to_string())
    lines.append("")

    piv_d = p2.pivot_table(index="ranking", columns="variant", values="delta_p_est", aggfunc="mean")
    lines.append("  [mean_fill 대비 P(correct) 상승량 ΔP = variant - mean_fill]")
    lines.append(piv_d.loc[rows, cols].round(4).to_string())
    lines.append("")

    lines.append("  [핵심: NLI 전체 상승량 중 LF 단독 / LF+MF / HF 단독이 차지하는 비중 (%)]")
    for r in rows:
        tot = float(piv_d.loc[r, "nli_s0"])
        dlf = float(piv_d.loc[r, "mean_plus_nli_LF"])
        dlfmf = float(piv_d.loc[r, "mean_plus_nli_LF_MF"])
        dhf = float(piv_d.loc[r, "mean_plus_nli_HF"])
        if abs(tot) > 1e-6:
            lines.append(
                f"    {r:20s} | 전체 ΔP={tot:+.4f} | LF단독={dlf:+.4f} ({100*dlf/tot:5.1f}%) | "
                f"LF+MF={dlfmf:+.4f} ({100*dlfmf/tot:5.1f}%) | HF단독={dhf:+.4f} ({100*dhf/tot:5.1f}%)"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="CIFAR-10 데이터 루트.")
    parser.add_argument("--checkpoints", type=Path, required=True, help="negative_control 체크포인트 폴더.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "natural-image-freq-confidence" / "tables",
        help="결과 저장 폴더.",
    )
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS), help="쉼표 구분 모델 ID 목록.")
    parser.add_argument("--per-class", type=int, default=100, help="클래스당 clean test 이미지 수.")
    parser.add_argument("--sample-seed", type=int, default=0, help="이미지 샘플링 시드.")
    parser.add_argument("--ks", type=str, default=",".join(map(str, DEFAULT_KS)), help="삭제 비율 k(%) 목록.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Crossed bootstrap 반복 횟수.")
    parser.add_argument("--device", type=str, default="auto", help="실행 장치 (auto, cuda, cpu).")
    parser.add_argument("--batch-size", type=int, default=256, help="추론 배치 크기.")
    parser.add_argument("--workers", type=int, default=0, help="NLI 병렬 CPU 워커 수(0이면 할당 CPU).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()

    import torch

    from roadleak.data import load_cifar10
    from roadleak.types import erased_region

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    workers = args.workers if args.workers > 0 else min(16, available_cpus())
    model_ids = tuple(m.strip() for m in args.models.split(",") if m.strip())
    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())

    print(
        f"[시작 Freq-Confidence] device={device}, workers={workers}, models={len(model_ids)}, "
        f"per_class={args.per_class} (총 {args.per_class * 10}장), ks={ks}",
        flush=True,
    )

    ckpt_blobs: dict[str, bytes] = {}
    for mid in model_ids:
        wpath = args.checkpoints / mid / "weights.pt"
        if not wpath.is_file():
            raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {wpath}")
        ckpt_blobs[mid] = wpath.read_bytes()

    cfg, ig_steps, tie_seed = load_prereg_train_config(REPO_ROOT)

    _, _, test_images_u8, test_labels = load_cifar10(str(args.data_dir))
    images, labels, pair_ids = sample_clean_test_images(test_images_u8, test_labels, args.per_class, args.sample_seed)
    n_images = len(images)
    n_models = len(model_ids)
    class_names = np.array([CIFAR10_CLASSES[int(y)] for y in labels])
    no_frog_mask = class_names != "frog"
    img_channel_means = images.mean(axis=(2, 3), keepdims=True)

    # 원본 이미지 FFT 1회 선계산
    spec_orig = fft2_shifted(images)

    # Part 1-A: 3개 대역 제거/유지 이미지 생성
    band_conditions: dict[str, np.ndarray] = {
        "clean": images,
        "drop_LF": filter_images_by_mask(spec_orig, ~LF_MASK),
        "drop_MF": filter_images_by_mask(spec_orig, ~MF_MASK),
        "drop_HF": filter_images_by_mask(spec_orig, ~HF_MASK),
        "only_LF": filter_images_by_mask(spec_orig, DC_MASK | LF_MASK),
        "only_MF": filter_images_by_mask(spec_orig, DC_MASK | MF_MASK),
        "only_HF": filter_images_by_mask(spec_orig, DC_MASK | HF_MASK),
    }

    # Part 1-B: 반지름 스윕 이미지 생성
    sweep_images: list[tuple[str, int, np.ndarray]] = []
    for r_cut in DEFAULT_RCUTS:
        lp_mask = _FRAD <= float(r_cut)
        hp_mask = DC_MASK | (_FRAD > float(r_cut))
        sweep_images.append(("lowpass", r_cut, filter_images_by_mask(spec_orig, lp_mask)))
        sweep_images.append(("highpass_dc", r_cut, filter_images_by_mask(spec_orig, hp_mask)))

    # Part 1 결과 저장용
    p1_band_p = {c: np.zeros((n_models, n_images), dtype=np.float64) for c in band_conditions}
    p1_band_acc = {c: np.zeros((n_models, n_images), dtype=np.float64) for c in band_conditions}
    p1_band_logit = {c: np.zeros((n_models, n_images), dtype=np.float64) for c in band_conditions}
    part1_band_rows: list[dict] = []
    part1_sweep_rows: list[dict] = []

    # Part 2 결과 저장용 (k-평균 큐브)
    p2_p_cube: dict[tuple[str, str], np.ndarray] = {
        (r, v): np.zeros((n_models, n_images), dtype=np.float64)
        for r in DEFAULT_RANKINGS
        for v in HYBRID_VARIANTS
    }
    p2_acc_cube: dict[tuple[str, str], np.ndarray] = {
        (r, v): np.zeros((n_models, n_images), dtype=np.float64)
        for r in DEFAULT_RANKINGS
        for v in HYBRID_VARIANTS
    }
    part2_by_k_rows: list[dict] = []

    model_cache: dict[str, object] = {}

    executor = (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_nli_worker,
        )
        if workers > 1
        else None
    )
    try:
        for m_idx, mid in enumerate(model_ids):
            t_m = time.monotonic()
            blob = ckpt_blobs[mid]

            # === Part 1 실행 ===
            print(f"\n[{mid}] Part 1: 원본 주파수 필터링 평가 중...", flush=True)
            for cname, imgs_cond in band_conditions.items():
                p_vec, c_vec, l_vec = predict_with_logits(
                    blob, cfg, device, imgs_cond, labels, args.batch_size, model_cache, mid
                )
                p1_band_p[cname][m_idx] = p_vec
                p1_band_acc[cname][m_idx] = c_vec
                p1_band_logit[cname][m_idx] = l_vec
                part1_band_rows.append(
                    {
                        "model_id": mid,
                        "condition": cname,
                        "p_correct": float(p_vec.mean()),
                        "accuracy": float(c_vec.mean()),
                        "p_correct_no_frog": float(p_vec[no_frog_mask].mean()),
                        "accuracy_no_frog": float(c_vec[no_frog_mask].mean()),
                        "true_logit": float(l_vec.mean()),
                    }
                )

            for ftype, r_cut, imgs_sw in sweep_images:
                p_vec, c_vec, l_vec = predict_with_logits(
                    blob, cfg, device, imgs_sw, labels, args.batch_size, model_cache, mid
                )
                part1_sweep_rows.append(
                    {
                        "model_id": mid,
                        "filter_type": ftype,
                        "r_cut": r_cut,
                        "p_correct": float(p_vec.mean()),
                        "accuracy": float(c_vec.mean()),
                        "p_correct_no_frog": float(p_vec[no_frog_mask].mean()),
                        "accuracy_no_frog": float(c_vec[no_frog_mask].mean()),
                        "true_logit": float(l_vec.mean()),
                    }
                )
            print(
                f"  [{mid}] Part 1 완료: clean={p1_band_p['clean'][m_idx].mean():.3f} | "
                f"drop_LF={p1_band_p['drop_LF'][m_idx].mean():.3f} | "
                f"drop_MF={p1_band_p['drop_MF'][m_idx].mean():.3f} | "
                f"drop_HF={p1_band_p['drop_HF'][m_idx].mean():.3f}",
                flush=True,
            )

            # === Part 2 실행 ===
            print(f"[{mid}] Part 2: 5종 ranking 생성 및 NLI 주파수 대역 이식 평가 중...", flush=True)
            rankings = generate_rankings(blob, cfg, device, images, labels, DEFAULT_RANKINGS, ig_steps)

            for rname in DEFAULT_RANKINGS:
                attrs = rankings[rname]
                for k in ks:
                    t_rk = time.monotonic()
                    idx_list = [erased_region(attrs[i], k, tie_seed, int(pair_ids[i])).idx for i in range(n_images)]

                    # NLI(noise=0) 병렬 풀이
                    if executor is not None:
                        chunk_size = max(1, (n_images + workers - 1) // workers)
                        tasks = [
                            (images[s : s + chunk_size], idx_list[s : s + chunk_size])
                            for s in range(0, n_images, chunk_size)
                        ]
                        nli_s0 = np.concatenate(list(executor.map(_solve_nli_chunk, tasks)), axis=0)
                    else:
                        nli_s0 = _solve_nli_chunk((images, idx_list))

                    mean_fill = images.copy()
                    for i, idx in enumerate(idx_list):
                        mean_fill[i].reshape(3, -1)[:, idx] = img_channel_means[i].reshape(3, 1)

                    spec_mean = fft2_shifted(mean_fill)
                    spec_nli = fft2_shifted(nli_s0)

                    variants_imgs: dict[str, np.ndarray] = {
                        "mean_fill": mean_fill,
                        "mean_plus_nli_LF": transplant_band(spec_mean, spec_nli, LF_MASK),
                        "mean_plus_nli_MF": transplant_band(spec_mean, spec_nli, MF_MASK),
                        "mean_plus_nli_HF": transplant_band(spec_mean, spec_nli, HF_MASK),
                        "mean_plus_nli_LF_MF": transplant_band(spec_mean, spec_nli, LF_MF_MASK),
                        "nli_s0": nli_s0,
                        "nli_drop_LF": transplant_band(spec_nli, spec_mean, LF_MASK),
                        "nli_drop_HF": transplant_band(spec_nli, spec_mean, HF_MASK),
                    }

                    res_k: dict[str, float] = {}
                    for vname, v_imgs in variants_imgs.items():
                        p_vec, c_vec, l_vec = predict_with_logits(
                            blob, cfg, device, v_imgs, labels, args.batch_size, model_cache, mid
                        )
                        p2_p_cube[(rname, vname)][m_idx] += p_vec / len(ks)
                        p2_acc_cube[(rname, vname)][m_idx] += c_vec / len(ks)
                        res_k[vname] = float(p_vec.mean())
                        part2_by_k_rows.append(
                            {
                                "model_id": mid,
                                "ranking": rname,
                                "k": k,
                                "variant": vname,
                                "p_correct": float(p_vec.mean()),
                                "accuracy": float(c_vec.mean()),
                                "p_correct_no_frog": float(p_vec[no_frog_mask].mean()),
                                "accuracy_no_frog": float(c_vec[no_frog_mask].mean()),
                                "true_logit": float(l_vec.mean()),
                            }
                        )

                    print(
                        f"  {mid} | {rname:20s} | k={k:2d}% ({time.monotonic() - t_rk:.1f}s) | "
                        f"mean={res_k['mean_fill']:.3f} -> +LF={res_k['mean_plus_nli_LF']:.3f}, "
                        f"+MF={res_k['mean_plus_nli_MF']:.3f}, +HF={res_k['mean_plus_nli_HF']:.3f}, "
                        f"full={res_k['nli_s0']:.3f}",
                        flush=True,
                    )
            # GPU 메모리 정리
            del model_cache[mid]
            print(f"[{mid}] 전체 완료 ({time.monotonic() - t_m:.1f}s)", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # === Crossed Bootstrap 95% CI 계산 ===
    print(f"[통계] Crossed Bootstrap 95% CI 계산 중 (B={args.n_boot})...", flush=True)
    subsets = [
        ("all_10_classes", np.ones(n_images, dtype=bool)),
        ("no_frog_9_classes", no_frog_mask),
    ]

    p1_boot_rows: list[dict] = []
    for sname, smask in subsets:
        for cname in band_conditions:
            pe, plo, phi = crossed_bootstrap_ci(p1_band_p[cname][:, smask], n_boot=args.n_boot, seed=0)
            ae, alo, ahi = crossed_bootstrap_ci(p1_band_acc[cname][:, smask], n_boot=args.n_boot, seed=0)
            le, llo, lhi = crossed_bootstrap_ci(p1_band_logit[cname][:, smask], n_boot=args.n_boot, seed=0)
            p1_boot_rows.append(
                {
                    "subset": sname,
                    "condition": cname,
                    "p_est": pe,
                    "p_lo95": plo,
                    "p_hi95": phi,
                    "acc_est": ae,
                    "acc_lo95": alo,
                    "acc_hi95": ahi,
                    "logit_est": le,
                    "logit_lo95": llo,
                    "logit_hi95": lhi,
                }
            )

    p2_boot_rows: list[dict] = []
    for sname, smask in subsets:
        for rname in DEFAULT_RANKINGS:
            base_p = p2_p_cube[(rname, "mean_fill")][:, smask]
            base_acc = p2_acc_cube[(rname, "mean_fill")][:, smask]
            for vname in HYBRID_VARIANTS:
                mat_p = p2_p_cube[(rname, vname)][:, smask]
                mat_acc = p2_acc_cube[(rname, vname)][:, smask]
                pe, plo, phi = crossed_bootstrap_ci(mat_p, n_boot=args.n_boot, seed=0)
                ae, alo, ahi = crossed_bootstrap_ci(mat_acc, n_boot=args.n_boot, seed=0)
                dpe, dplo, dphi = crossed_bootstrap_ci(mat_p - base_p, n_boot=args.n_boot, seed=0)
                dae, dalo, dahi = crossed_bootstrap_ci(mat_acc - base_acc, n_boot=args.n_boot, seed=0)
                p2_boot_rows.append(
                    {
                        "subset": sname,
                        "ranking": rname,
                        "variant": vname,
                        "p_est": pe,
                        "p_lo95": plo,
                        "p_hi95": phi,
                        "acc_est": ae,
                        "acc_lo95": alo,
                        "acc_hi95": ahi,
                        "delta_p_est": dpe,
                        "delta_p_lo95": dplo,
                        "delta_p_hi95": dphi,
                        "delta_acc_est": dae,
                        "delta_acc_lo95": dalo,
                        "delta_acc_hi95": dahi,
                    }
                )

    # 저장
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p1_band_df = pd.DataFrame(part1_band_rows)
    p1_sweep_df = pd.DataFrame(part1_sweep_rows)
    p1_boot_df = pd.DataFrame(p1_boot_rows)
    p2_by_k_df = pd.DataFrame(part2_by_k_rows)
    p2_boot_df = pd.DataFrame(p2_boot_rows)

    p1_band_df.to_csv(args.out_dir / "part1_band_by_model.csv", index=False)
    p1_sweep_df.to_csv(args.out_dir / "part1_rcut_sweep.csv", index=False)
    p1_boot_df.to_csv(args.out_dir / "part1_band_bootstrap.csv", index=False)
    p2_by_k_df.to_csv(args.out_dir / "part2_transplant_by_k.csv", index=False)
    p2_boot_df.to_csv(args.out_dir / "part2_transplant_bootstrap.csv", index=False)

    summary_text = format_summary_text(p1_boot_df, p1_sweep_df, p2_boot_df)
    (args.out_dir / "summary_console.txt").write_text(summary_text, encoding="utf-8")

    meta = {
        "models": list(model_ids),
        "rankings": list(DEFAULT_RANKINGS),
        "ks": list(ks),
        "r_cuts": list(DEFAULT_RCUTS),
        "hybrid_variants": list(HYBRID_VARIANTS),
        "per_class": args.per_class,
        "n_images": n_images,
        "n_boot": args.n_boot,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "device": device,
        "workers": workers,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + summary_text, flush=True)
    print(f"[완료 Freq-Confidence] 총 소요 시간: {meta['elapsed_seconds']:.1f}s | 저장 위치: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
