"""자연 이미지(clean CIFAR-10) ROAD MoRF + LeRF + Combined=(LeRF-MoRF)/2 NLI 검증 스크립트.

ROAD 원논문(Rong et al., ICML 2022)은 중요한 픽셀부터 지우는 MoRF(낮을수록 우수)와
덜 중요한 픽셀부터 지우는 LeRF(높을수록 우수)를 결합한 Combined = (LeRF - MoRF) / 2(높을수록 우수)를
공식 평가 지표로 제시합니다.

이 스크립트는 `scripts/natural_image_nli_v2.py`와 완전히 동일한 모델·이미지·눈금·노이즈 시드에서
MoRF와 LeRF를 함께 측정하여 다음 두 질문을 검증합니다(모델 재학습 없음).
1. Part A (모델 없는 복원 편향): LeRF 마스크에서도 블록형(Grad-CAM L4/L3/L2)과
   산발형(IG, Saliency) 사이에 동일한 NLI 복원 편향(neighbor_kept_frac, Pearson r, LF 오차)이 나타나는가?
2. Part B (MoRF / LeRF / Combined σ 스윕 & Crossed Bootstrap 95% CI):
   Combined = (LeRF - MoRF) / 2로 합쳤을 때 NLI 복원 편향이 상쇄되는가,
   아니면 정상 ROAD 구간(σ ≤ 0.10) 안에서도 통계적으로 확실한 순위 역전(95% CI)이 남는가?

실행 예시 (Moana 계산 노드, 약 25~30분):
    srun --account=ugrad_advisor_x --partition=debug_ugrad_advisor_x --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=01:00:00 \
      /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/natural_image_nli_combined.py \
        --data-dir /data/woghd813/datasets/cifar10 \
        --checkpoints /data/mouseku/roadleak-storage/run-002/checkpoints \
        --out-dir reports/natural-image-nli-combined/tables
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

NEIGHBOR_OFFSETS = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)

DEFAULT_MODELS = (
    "negative_control-100",
    "negative_control-101",
    "negative_control-102",
    "negative_control-103",
)

# 8x8 블록(layer4) -> 4x4 블록(layer3) -> 2x2 블록(layer2) -> 1x1 화소(GB, IG, Saliency, random)
DEFAULT_RANKINGS = (
    "grad_cam_layer4",
    "grad_cam_layer3",
    "grad_cam_layer2",
    "guided_backprop",
    "integrated_gradients",
    "saliency",
    "random",
)

# ROAD 원논문 표준 k 눈금 및 v2와 동일한 σ 스윕
DEFAULT_KS = (10, 20, 30, 40, 50, 70, 90)
DEFAULT_SIGMAS = (0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2)
DEFAULT_NOISE_SEEDS = (2, 3)
ORDERS = ("morf", "lerf")

# 32x32 2D-FFT 방사형 주파수 대역 마스크 (DC 제외)
_FY, _FX = np.meshgrid(np.arange(32) - 16, np.arange(32) - 16, indexing="ij")
_FRAD = np.sqrt(_FY**2 + _FX**2)
LF_MASK = (_FRAD >= 1.0) & (_FRAD <= 4.0)
MF_MASK = (_FRAD > 4.0) & (_FRAD <= 9.0)
HF_MASK = _FRAD > 9.0


def available_cpus() -> int:
    """Slurm 할당을 존중해 사용 가능한 CPU 수를 반환한다."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def compute_part_a_metrics(orig: np.ndarray, recon: np.ndarray, erased_idx: np.ndarray) -> dict[str, float]:
    """원본 이미지와 NLI(noise=0) 복원 이미지 사이의 픽셀·기하·주파수 지표를 계산한다."""
    c, h, w = orig.shape
    orig_erased = orig.reshape(c, -1)[:, erased_idx]
    recon_erased = recon.reshape(c, -1)[:, erased_idx]
    diff = recon_erased - orig_erased
    mse = float(np.mean(diff**2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    x0 = orig_erased.ravel()
    x1 = recon_erased.ravel()
    sx0, sx1 = float(np.std(x0)), float(np.std(x1))
    pearson_r = float(np.corrcoef(x0, x1)[0, 1]) if (sx0 > 1e-12 and sx1 > 1e-12) else float("nan")

    erased_mask = np.zeros(h * w, dtype=bool)
    erased_mask[erased_idx] = True
    erased_2d = erased_mask.reshape(h, w)
    kept_total = 0
    neigh_total = 0
    for flat_i in erased_idx:
        r, col = divmod(int(flat_i), w)
        for dr, dc in NEIGHBOR_OFFSETS:
            nr, nc = r + dr, col + dc
            if 0 <= nr < h and 0 <= nc < w:
                neigh_total += 1
                if not erased_2d[nr, nc]:
                    kept_total += 1
    neighbor_kept_frac = float(kept_total / neigh_total) if neigh_total > 0 else 0.0

    f_orig = np.fft.fftshift(np.fft.fft2(orig, axes=(-2, -1)), axes=(-2, -1))
    f_recon = np.fft.fftshift(np.fft.fft2(recon, axes=(-2, -1)), axes=(-2, -1))
    p_orig = (f_orig.real**2 + f_orig.imag**2).sum(axis=0)
    p_recon = (f_recon.real**2 + f_recon.imag**2).sum(axis=0)
    p_err = ((f_recon - f_orig).real**2 + (f_recon - f_orig).imag**2).sum(axis=0)

    lf_orig = max(float(p_orig[LF_MASK].sum()), 1e-12)
    mf_orig = max(float(p_orig[MF_MASK].sum()), 1e-12)
    hf_orig = max(float(p_orig[HF_MASK].sum()), 1e-12)

    return {
        "mse_erased": mse,
        "psnr_erased": psnr,
        "pearson_r_erased": pearson_r,
        "neighbor_kept_frac": neighbor_kept_frac,
        "lf_energy_ratio": float(p_recon[LF_MASK].sum() / lf_orig),
        "hf_energy_ratio": float(p_recon[HF_MASK].sum() / hf_orig),
        "lf_recon_error_rel": float(p_err[LF_MASK].sum() / lf_orig),
        "mf_recon_error_rel": float(p_err[MF_MASK].sum() / mf_orig),
        "hf_recon_error_rel": float(p_err[HF_MASK].sum() / hf_orig),
    }


def _init_nli_worker() -> None:
    """워커마다 BLAS/OpenMP 스레드를 1개로 제한해 스레드 과다 생성을 방지한다."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


def _solve_nli_chunk(args: tuple[np.ndarray, list[np.ndarray]]) -> tuple[np.ndarray, list[dict[str, float]]]:
    """워커 프로세스에서 이미지 배치의 Quantus NLI(noise=0) 복원과 Part A 지표를 함께 계산한다."""
    from roadleak.imputation._nli import solve

    images, idx_list = args
    n = len(idx_list)
    recons = np.empty_like(images, dtype=np.float64)
    metrics: list[dict[str, float]] = []
    for i in range(n):
        orig = images[i]
        idx = idx_list[i]
        rec = solve(orig, idx)
        recons[i] = rec
        metrics.append(compute_part_a_metrics(orig, rec, idx))
    return recons, metrics


def crossed_bootstrap_ci(
    mat: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(n_models, n_images) 행렬에 대해 모델·사진 독립 재표집 crossed bootstrap 95% CI를 계산한다."""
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
    """configs/prereg.yaml에서 학습·정규화 설정과 IG 파라미터를 읽는다."""
    import yaml

    from roadleak.training import TrainConfig

    raw = yaml.safe_load((repo_root / "configs" / "prereg.yaml").read_text(encoding="utf-8"))
    prereg = {k: v["value"] for k, v in raw.items()}
    cfg = TrainConfig.from_prereg(prereg)
    ig_steps = int(prereg["integrated_gradients"]["steps"])
    tie_seed = int(prereg["tie_seed"])
    return cfg, ig_steps, tie_seed


def generate_rankings_v2(
    blob: bytes,
    cfg,
    device: str,
    images: np.ndarray,
    labels: np.ndarray,
    ranking_names: tuple[str, ...],
    ig_steps: int,
    tie_seed: int,
    attr_batch: int = 32,
) -> dict[str, np.ndarray]:
    """Grad-CAM(layer4/3/2) 및 1×1 화소 method들의 중요도 맵 (N, 1024)을 생성한다."""
    import torch

    from roadleak.attribution.methods import attribution_maps, random_ranking
    from roadleak.training import _normalize, network

    model = network(blob, device)
    x = _normalize(torch.as_tensor(images, dtype=torch.float32, device=device), cfg)
    target = torch.as_tensor(labels, dtype=torch.long, device=device)

    out: dict[str, np.ndarray] = {}
    for name in ranking_names:
        if name == "random":
            out[name] = random_ranking(len(images), images.shape[2] * images.shape[3], tie_seed)
            continue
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


def erased_idx_for_order(attr: np.ndarray, k: int, tie_seed: int, pair_id: int, order: str) -> np.ndarray:
    """order('morf' 또는 'lerf')에 따라 삭제할 상위/하위 k% 픽셀 인덱스를 반환한다."""
    from roadleak.types import erased_region

    if order == "morf":
        return erased_region(attr, k, tie_seed, pair_id).idx
    if order == "lerf":
        # Least Relevant First: 중요도가 가장 낮은 k% 픽셀을 삭제(-attr의 상위 k%)
        return erased_region(-attr, k, tie_seed, pair_id).idx
    raise ValueError(f"지원하지 않는 order입니다: {order}")


def predict_batched(pred_fn, arr_f64: np.ndarray, labels: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """float64 (N,3,H,W) 이미지를 float32로 변환해 배치 추론하고 (p_correct, correct)를 반환한다."""
    n = len(arr_f64)
    p_correct = np.empty(n, dtype=np.float64)
    correct = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        probs = pred_fn(np.ascontiguousarray(arr_f64[start:end], dtype=np.float32))
        batch_labels = labels[start:end]
        p_correct[start:end] = probs[np.arange(end - start), batch_labels]
        correct[start:end] = (probs.argmax(axis=1) == batch_labels).astype(np.float64)
    return p_correct, correct


def format_summary_text(
    part_a_df: pd.DataFrame,
    boot_scores_df: pd.DataFrame,
    boot_pairs_df: pd.DataFrame,
) -> str:
    """MoRF, LeRF, Combined 핵심 결과를 콘솔 및 텍스트 파일용 표로 정리한다."""
    lines: list[str] = []
    for order in ORDERS:
        lines.append(f"=== 1. Part A ({order.upper()}): 블록 크기별 NLI 복원 편향 ===")
        sub_a = part_a_df[part_a_df["order"] == order]
        a_mean = (
            sub_a.groupby("ranking", as_index=True)[
                ["neighbor_kept_frac", "psnr_erased", "pearson_r_erased", "lf_recon_error_rel", "hf_recon_error_rel"]
            ]
            .mean()
            .reindex([r for r in DEFAULT_RANKINGS if r in sub_a["ranking"].unique()])
        )
        lines.append(a_mean.round(4).to_string())
        lines.append("")

    order_notes = {
        "morf": "낮을수록 우수 (쌍 차이 음수 = 앞쪽 우수)",
        "lerf": "높을수록 우수 (쌍 차이 양수 = 앞쪽 우수)",
        "combined": "(LeRF - MoRF) / 2, 높을수록 우수 (쌍 차이 양수 = 앞쪽 우수)",
    }

    for subset in ("all_10_classes", "no_frog_9_classes"):
        for order in ("morf", "lerf", "combined"):
            lines.append(f"=== 2. Part B [{order.upper()}] ({subset}) — {order_notes[order]} ===")
            sub = boot_scores_df[(boot_scores_df["subset"] == subset) & (boot_scores_df["order"] == order)]
            piv = sub.pivot_table(index="imputation", columns="ranking", values="estimate", aggfunc="mean")
            cols = [r for r in DEFAULT_RANKINGS if r in piv.columns]
            lines.append(piv[cols].round(4).to_string())
            lines.append("")

            lines.append(f"=== 3. Part B [{order.upper()}] ({subset}): 주요 쌍 차이 및 95% Bootstrap CI ===")
            psub = boot_pairs_df[
                (boot_pairs_df["subset"] == subset)
                & (boot_pairs_df["order"] == order)
                & (boot_pairs_df["pair"].isin([
                    "grad_cam_layer4 - integrated_gradients",
                    "grad_cam_layer3 - integrated_gradients",
                    "grad_cam_layer2 - integrated_gradients",
                    "grad_cam_layer4 - grad_cam_layer3",
                ]))
            ]
            for _, row in psub.iterrows():
                lines.append(
                    f"  {row['imputation']:15s} | {row['pair']:40s} | "
                    f"{row['estimate']:+.4f} [{row['lo95']:+.4f}, {row['hi95']:+.4f}]"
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
        default=REPO_ROOT / "reports" / "natural-image-nli-combined" / "tables",
        help="결과 저장 폴더.",
    )
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS), help="쉼표 구분 모델 ID 목록.")
    parser.add_argument("--per-class", type=int, default=100, help="클래스당 추출할 clean test 이미지 수.")
    parser.add_argument("--sample-seed", type=int, default=0, help="이미지 샘플링 시드.")
    parser.add_argument("--ks", type=str, default=",".join(map(str, DEFAULT_KS)), help="삭제 비율 k(%) 목록.")
    parser.add_argument("--sigmas", type=str, default=",".join(map(str, DEFAULT_SIGMAS)), help="NLI noise sigma 목록.")
    parser.add_argument("--noise-seeds", type=str, default=",".join(map(str, DEFAULT_NOISE_SEEDS)), help="noise seed 목록.")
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
    from roadleak.training import predictor
    from roadleak.types import draw_stored_noise

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    workers = args.workers if args.workers > 0 else min(16, available_cpus())
    model_ids = tuple(m.strip() for m in args.models.split(",") if m.strip())
    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    sigmas = tuple(float(s.strip()) for s in args.sigmas.split(",") if s.strip())
    noise_seeds = tuple(int(s.strip()) for s in args.noise_seeds.split(",") if s.strip())
    imp_names = [f"nli_s{s:g}" for s in sigmas] + ["mean_fill", "mean_fill_s0.1"]

    print(
        f"[시작 Combined(MoRF+LeRF)] device={device}, workers={workers}, models={len(model_ids)}, "
        f"per_class={args.per_class} (총 {args.per_class * 10}장), ks={ks}, sigmas={sigmas}",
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

    # 공통 noise 텐서 준비 (MoRF와 LeRF가 동일한 저장 noise 예산 공유)
    print("[준비] 공통 noise 텐서 생성 중...", flush=True)
    shared_noise: dict[tuple[int, int], np.ndarray] = {}
    for k in ks:
        m_pix = int(1024 * k / 100)
        for seed in noise_seeds:
            arr = np.empty((n_images, 3, m_pix), dtype=np.float64)
            for i, pid in enumerate(pair_ids):
                arr[i] = draw_stored_noise(seed, int(pid), k, 3, m_pix).values
            shared_noise[(seed, k)] = arr

    # 사진·모델 단위 k-평균 정답률 누적 텐서 (bootstrap 95% CI 계산용)
    acc_cube: dict[tuple[str, str, str], np.ndarray] = {
        (order, imp, r): np.zeros((n_models, n_images), dtype=np.float64)
        for order in ORDERS
        for imp in imp_names
        for r in DEFAULT_RANKINGS
    }
    part_a_rows: list[dict] = []
    part_b_rows: list[dict] = []
    clean_acc_rows: list[dict] = []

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
            pred_fn = predictor(blob, cfg, device)

            p_clean, c_clean = predict_batched(pred_fn, images, labels, args.batch_size)
            clean_row = {
                "model_id": mid,
                "clean_accuracy": float(c_clean.mean()),
                "clean_p_correct": float(p_clean.mean()),
                "cat_accuracy": float(c_clean[labels == 3].mean()),
            }
            clean_acc_rows.append(clean_row)
            print(f"\n[{mid}] clean_acc={clean_row['clean_accuracy']:.4f} — 7종 ranking 생성 중...", flush=True)

            rankings = generate_rankings_v2(blob, cfg, device, images, labels, DEFAULT_RANKINGS, ig_steps, tie_seed)

            for rname in DEFAULT_RANKINGS:
                attrs = rankings[rname]
                for k in ks:
                    t_rk = time.monotonic()
                    # MoRF와 LeRF를 나란히 계산해 같은 k의 Combined도 즉시 기록
                    per_order_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
                    per_order_part_a: dict[str, pd.DataFrame] = {}

                    for order in ORDERS:
                        idx_list = [
                            erased_idx_for_order(attrs[i], k, tie_seed, int(pair_ids[i]), order)
                            for i in range(n_images)
                        ]

                        # Part A: NLI(noise=0) 1회 병렬 풀이
                        if executor is not None:
                            chunk_size = max(1, (n_images + workers - 1) // workers)
                            tasks = [
                                (images[s : s + chunk_size], idx_list[s : s + chunk_size])
                                for s in range(0, n_images, chunk_size)
                            ]
                            recons_chunks = []
                            metrics_list: list[dict[str, float]] = []
                            for rec_chunk, met_chunk in executor.map(_solve_nli_chunk, tasks):
                                recons_chunks.append(rec_chunk)
                                metrics_list.extend(met_chunk)
                            nli_base = np.concatenate(recons_chunks, axis=0)
                        else:
                            nli_base, metrics_list = _solve_nli_chunk((images, idx_list))

                        met_df = pd.DataFrame(metrics_list)
                        per_order_part_a[order] = met_df
                        part_a_rows.append(
                            {
                                "model_id": mid,
                                "order": order,
                                "ranking": rname,
                                "k": k,
                                **{col: float(met_df[col].mean()) for col in met_df.columns},
                            }
                        )

                        # Part B: 촘촘한 σ 스윕 + mean_fill 대조군
                        mean_base = images.copy()
                        for i, idx in enumerate(idx_list):
                            mean_base[i].reshape(3, -1)[:, idx] = img_channel_means[i].reshape(3, 1)

                        imp_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                        imp_scores["mean_fill"] = predict_batched(pred_fn, mean_base, labels, args.batch_size)

                        # mean_fill_s0.1
                        p_m, c_m = np.zeros(n_images), np.zeros(n_images)
                        for seed in noise_seeds:
                            noisy_mean = mean_base.copy()
                            noise_arr = shared_noise[(seed, k)]
                            for i, idx in enumerate(idx_list):
                                noisy_mean[i].reshape(3, -1)[:, idx] += 0.1 * noise_arr[i]
                            p_s, c_s = predict_batched(pred_fn, noisy_mean, labels, args.batch_size)
                            p_m += p_s / len(noise_seeds)
                            c_m += c_s / len(noise_seeds)
                        imp_scores["mean_fill_s0.1"] = (p_m, c_m)

                        # NLI sigma 스윕
                        for sigma in sigmas:
                            key = f"nli_s{sigma:g}"
                            if sigma == 0.0:
                                imp_scores[key] = predict_batched(pred_fn, nli_base, labels, args.batch_size)
                            else:
                                p_acc, c_acc = np.zeros(n_images), np.zeros(n_images)
                                for seed in noise_seeds:
                                    noisy_nli = nli_base.copy()
                                    noise_arr = shared_noise[(seed, k)]
                                    for i, idx in enumerate(idx_list):
                                        noisy_nli[i].reshape(3, -1)[:, idx] += sigma * noise_arr[i]
                                    p_s, c_s = predict_batched(pred_fn, noisy_nli, labels, args.batch_size)
                                    p_acc += p_s / len(noise_seeds)
                                    c_acc += c_s / len(noise_seeds)
                                imp_scores[key] = (p_acc, c_acc)

                        per_order_scores[order] = imp_scores
                        for imp_name, (p_vec, c_vec) in imp_scores.items():
                            acc_cube[(order, imp_name, rname)][m_idx] += c_vec / len(ks)
                            part_b_rows.append(
                                {
                                    "model_id": mid,
                                    "order": order,
                                    "imputation": imp_name,
                                    "ranking": rname,
                                    "k": k,
                                    "accuracy": float(c_vec.mean()),
                                    "p_correct": float(p_vec.mean()),
                                    "accuracy_no_frog": float(c_vec[no_frog_mask].mean()),
                                }
                            )

                    # 같은 k에서의 Combined = (LeRF - MoRF) / 2 행 추가
                    for imp_name in imp_names:
                        p_morf, c_morf = per_order_scores["morf"][imp_name]
                        p_lerf, c_lerf = per_order_scores["lerf"][imp_name]
                        c_comb = 0.5 * (c_lerf - c_morf)
                        p_comb = 0.5 * (p_lerf - p_morf)
                        part_b_rows.append(
                            {
                                "model_id": mid,
                                "order": "combined",
                                "imputation": imp_name,
                                "ranking": rname,
                                "k": k,
                                "accuracy": float(c_comb.mean()),
                                "p_correct": float(p_comb.mean()),
                                "accuracy_no_frog": float(c_comb[no_frog_mask].mean()),
                            }
                        )

                    ref_key = "nli_s0.01" if "nli_s0.01" in imp_names else imp_names[0]
                    morf_acc = per_order_scores["morf"][ref_key][1].mean()
                    lerf_acc = per_order_scores["lerf"][ref_key][1].mean()
                    comb_acc = 0.5 * (lerf_acc - morf_acc)
                    print(
                        f"  {mid} | {rname:20s} | k={k:2d}% ({time.monotonic() - t_rk:.1f}s) | "
                        f"kept(M/L)={per_order_part_a['morf']['neighbor_kept_frac'].mean():.2f}/"
                        f"{per_order_part_a['lerf']['neighbor_kept_frac'].mean():.2f} | "
                        f"s0.01 M={morf_acc:.3f} L={lerf_acc:.3f} C={comb_acc:+.3f}",
                        flush=True,
                    )
            print(f"[{mid}] 전체 완료 ({time.monotonic() - t_m:.1f}s)", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # Combined k-평균 행렬 구성: 0.5 * (LeRF - MoRF)
    for imp in imp_names:
        for r in DEFAULT_RANKINGS:
            acc_cube[("combined", imp, r)] = 0.5 * (
                acc_cube[("lerf", imp, r)] - acc_cube[("morf", imp, r)]
            )

    # Crossed Bootstrap 95% CI 산출 (MoRF, LeRF, Combined × 전체 10클래스 & frog 제외 9클래스)
    print(f"[통계] Crossed Bootstrap 95% CI 계산 중 (B={args.n_boot})...", flush=True)
    boot_score_rows: list[dict] = []
    boot_pair_rows: list[dict] = []
    subsets = [
        ("all_10_classes", np.ones(n_images, dtype=bool)),
        ("no_frog_9_classes", no_frog_mask),
    ]
    pair_specs = [
        ("grad_cam_layer4", "integrated_gradients"),
        ("grad_cam_layer3", "integrated_gradients"),
        ("grad_cam_layer2", "integrated_gradients"),
        ("grad_cam_layer4", "grad_cam_layer3"),
        ("grad_cam_layer4", "grad_cam_layer2"),
        ("grad_cam_layer4", "guided_backprop"),
        ("integrated_gradients", "saliency"),
    ]
    all_orders = ("morf", "lerf", "combined")
    for subset_name, smask in subsets:
        for order in all_orders:
            for imp in imp_names:
                for r in DEFAULT_RANKINGS:
                    est, lo, hi = crossed_bootstrap_ci(
                        acc_cube[(order, imp, r)][:, smask], n_boot=args.n_boot, seed=0
                    )
                    boot_score_rows.append(
                        {
                            "subset": subset_name,
                            "order": order,
                            "imputation": imp,
                            "ranking": r,
                            "estimate": est,
                            "lo95": lo,
                            "hi95": hi,
                        }
                    )
                for ra, rb in pair_specs:
                    diff_mat = (
                        acc_cube[(order, imp, ra)][:, smask]
                        - acc_cube[(order, imp, rb)][:, smask]
                    )
                    est, lo, hi = crossed_bootstrap_ci(diff_mat, n_boot=args.n_boot, seed=0)
                    boot_pair_rows.append(
                        {
                            "subset": subset_name,
                            "order": order,
                            "imputation": imp,
                            "pair": f"{ra} - {rb}",
                            "ranking_a": ra,
                            "ranking_b": rb,
                            "estimate": est,
                            "lo95": lo,
                            "hi95": hi,
                        }
                    )

    # 결과 저장
    args.out_dir.mkdir(parents=True, exist_ok=True)
    part_a_df = pd.DataFrame(part_a_rows)
    part_b_df = pd.DataFrame(part_b_rows)
    boot_scores_df = pd.DataFrame(boot_score_rows)
    boot_pairs_df = pd.DataFrame(boot_pair_rows)

    part_a_df.to_csv(args.out_dir / "part_a_morf_vs_lerf.csv", index=False)
    part_b_df.to_csv(args.out_dir / "part_b_by_method_k.csv", index=False)
    boot_scores_df.to_csv(args.out_dir / "part_b_bootstrap_scores.csv", index=False)
    boot_pairs_df.to_csv(args.out_dir / "part_b_bootstrap_pairs.csv", index=False)

    # 원시 k-평균 (n_models, n_images) 큐브 저장 (추후 추가 쌍 분석·시각화 재활용용)
    cube_payload = {
        f"{order}__{imp}__{r}": arr
        for (order, imp, r), arr in acc_cube.items()
    }
    np.savez_compressed(
        args.out_dir / "acc_cubes.npz",
        pair_ids=pair_ids,
        labels=labels,
        **cube_payload,
    )

    summary_text = format_summary_text(part_a_df, boot_scores_df, boot_pairs_df)
    (args.out_dir / "summary_console.txt").write_text(summary_text, encoding="utf-8")

    meta = {
        "models": list(model_ids),
        "rankings": list(DEFAULT_RANKINGS),
        "orders": list(all_orders),
        "ks": list(ks),
        "sigmas": list(sigmas),
        "noise_seeds": list(noise_seeds),
        "per_class": args.per_class,
        "n_images": n_images,
        "n_boot": args.n_boot,
        "clean_accuracy": clean_acc_rows,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "device": device,
        "workers": workers,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + summary_text, flush=True)
    print(f"[완료 Combined] 총 소요 시간: {meta['elapsed_seconds']:.1f}s | 저장 위치: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
