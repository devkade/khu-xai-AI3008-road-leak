"""워터마크 없는 자연 이미지(clean CIFAR-10)에서 ROAD NLI의 복원 편향과 순위 변화를 검증하는 스크립트.

이미 학습된 `negative_control` 모델(pc=0%, 워터마크 없음)과 clean CIFAR-10 test 이미지를 사용해
두 가지를 한 번에 측정합니다.

- Part A (픽셀·주파수 복원 편향): 각 attribution method로 지운 영역을 Quantus NLI(noise=0)로 복원했을 때,
  지운 위치의 픽셀 복원 정확도(MSE, PSNR, Pearson r), 8-이웃 중 kept 픽셀 비중,
  그리고 2D-FFT 저주파(LF)·고주파(HF) 에너지 보존율과 상대 복원 오차를 method별로 비교합니다.
- Part B (ROAD 점수 및 method order 변화): 동일한 삭제 마스크에서 NLI(σ=0.01, 0.1, 0.3)와
  이웃 복원이 없는 대조 imputation(mean_fill, mean_fill+noise)의 ROAD 정확도와 순위를
  전체·클래스별·이미지 고주파 에너지 분위수별로 비교합니다.

실행 예시 (Moana 계산 노드):
    srun -p debug_ce_ugrad --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --mem=32G --time=00:30:00 \
      ./.venv/bin/python scripts/natural_image_nli_check.py \
        --data-dir "$DATA_DIR" \
        --checkpoints "/data/mouseku/roadleak-storage/run-002/checkpoints" \
        --out-dir reports/natural-image-nli/tables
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

# 저장소 루트에서 실행 시 src/를 import 경로에 자동 포함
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

# 8-이웃 오프셋 (이웃 중 kept 픽셀 비중 계산용)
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
DEFAULT_METHODS = (
    "integrated_gradients",
    "guided_backprop",
    "saliency",
    "grad_cam",
    "random",
)
DEFAULT_KS = (5, 10, 20, 30, 40, 50, 70, 90)
DEFAULT_SIGMAS = (0.01, 0.1, 0.3)
DEFAULT_NOISE_SEEDS = (2, 3)

# 32x32 2D-FFT 방사형 주파수 대역 마스크 미리 생성 (DC 제외)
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


def fft_band_energies(img: np.ndarray) -> tuple[float, float, float]:
    """(3, 32, 32) 이미지의 2D-FFT 저주파(LF)·중주파(MF)·고주파(HF) 에너지를 계산한다."""
    spec = np.fft.fftshift(np.fft.fft2(img, axes=(-2, -1)), axes=(-2, -1))
    power = (spec.real**2 + spec.imag**2).sum(axis=0)
    return float(power[LF_MASK].sum()), float(power[MF_MASK].sum()), float(power[HF_MASK].sum())


def compute_part_a_metrics(orig: np.ndarray, recon: np.ndarray, erased_idx: np.ndarray) -> dict[str, float]:
    """원본 이미지와 NLI(noise=0) 복원 이미지 사이의 픽셀·기하·주파수 지표를 계산한다."""
    c, h, w = orig.shape
    orig_erased = orig.reshape(c, -1)[:, erased_idx]
    recon_erased = recon.reshape(c, -1)[:, erased_idx]
    diff = recon_erased - orig_erased
    mse = float(np.mean(diff**2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    # Pearson 상관계수 (지운 픽셀의 선형 복원 정도)
    x0 = orig_erased.ravel()
    x1 = recon_erased.ravel()
    sx0, sx1 = float(np.std(x0)), float(np.std(x1))
    if sx0 > 1e-12 and sx1 > 1e-12:
        pearson_r = float(np.corrcoef(x0, x1)[0, 1])
    else:
        pearson_r = float("nan")

    # 지운 픽셀의 8-이웃 중 지워지지 않은(kept) 픽셀 비중 (#79 경계 기하 연결)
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

    # 2D-FFT 주파수 대역별 에너지 보존율 및 상대 복원 오차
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
        "mf_energy_ratio": float(p_recon[MF_MASK].sum() / mf_orig),
        "hf_energy_ratio": float(p_recon[HF_MASK].sum() / hf_orig),
        "lf_recon_error_rel": float(p_err[LF_MASK].sum() / lf_orig),
        "mf_recon_error_rel": float(p_err[MF_MASK].sum() / mf_orig),
        "hf_recon_error_rel": float(p_err[HF_MASK].sum() / hf_orig),
    }


def _init_nli_worker() -> None:
    """워커마다 BLAS/OpenMP 스레드를 1개로 제한해 스레드 과다 생성 및 데드락을 방지한다."""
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
            raise ValueError(f"클래스 {cls}({CIFAR10_CLASSES[cls]}) 이미지 수({len(pool)})가 요청({per_class})보다 적습니다.")
        chosen_indices.append(np.sort(rng.choice(pool, size=per_class, replace=False)))
    idx = np.sort(np.concatenate(chosen_indices))
    images = to_float64(test_images_u8[idx])
    labels = test_labels[idx].astype(np.int64)
    pair_ids = (TEST_ID + idx).astype(np.int64)
    return images, labels, pair_ids


def load_prereg_train_config(repo_root: Path):
    """configs/prereg.yaml에서 학습·정규화 설정과 Grad-CAM/IG 파라미터를 읽는다."""
    import yaml

    from roadleak.training import TrainConfig

    raw = yaml.safe_load((repo_root / "configs" / "prereg.yaml").read_text(encoding="utf-8"))
    prereg = {k: v["value"] for k, v in raw.items()}
    cfg = TrainConfig.from_prereg(prereg)
    grad_cam_layer = str(prereg["grad_cam_layer"])
    ig_steps = int(prereg["integrated_gradients"]["steps"])
    tie_seed = int(prereg["tie_seed"])
    return cfg, grad_cam_layer, ig_steps, tie_seed


def generate_clean_rankings(
    blob: bytes,
    cfg,
    device: str,
    images: np.ndarray,
    labels: np.ndarray,
    methods: tuple[str, ...],
    grad_cam_layer: str,
    ig_steps: int,
    tie_seed: int,
    attr_batch: int = 32,
) -> dict[str, np.ndarray]:
    """clean test 이미지에 대해 각 attribution method의 중요도 맵 (N, 1024)을 생성한다."""
    import torch

    from roadleak.attribution.methods import attribution_maps, random_ranking
    from roadleak.training import _normalize, network

    model = network(blob, device)
    layer = model.get_submodule(grad_cam_layer)
    x = _normalize(torch.as_tensor(images, dtype=torch.float32, device=device), cfg)
    target = torch.as_tensor(labels, dtype=torch.long, device=device)

    out: dict[str, np.ndarray] = {}
    for name in methods:
        if name == "random":
            out[name] = random_ranking(len(images), images.shape[2] * images.shape[3], tie_seed)
            continue
        chunks = []
        for start in range(0, len(images), attr_batch):
            sl = slice(start, start + attr_batch)
            chunks.append(
                attribution_maps(
                    model,
                    x[sl],
                    target[sl],
                    name,
                    layer=layer if name == "grad_cam" else None,
                    ig_steps=ig_steps,
                    signed=False,
                    internal_batch_size=attr_batch,
                )
            )
        out[name] = np.concatenate(chunks, axis=0)
    return out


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
    clean_acc_rows: list[dict],
    part_a_df: pd.DataFrame,
    part_b_df: pd.DataFrame,
    part_b_freq_df: pd.DataFrame,
    part_b_class_df: pd.DataFrame,
) -> str:
    """사람이 바로 읽고 팀 공유에 쓸 수 있는 요약 텍스트를 만든다."""
    lines: list[str] = []
    lines.append("=== 0. Clean Test Accuracy (negative_control 모델 4개, 워터마크 없음) ===")
    for row in clean_acc_rows:
        lines.append(f"  {row['model_id']}: overall={row['clean_accuracy']:.4f}, cat(class 3)={row['cat_accuracy']:.4f}")
    lines.append("")

    lines.append("=== 1. Part A: 자연 이미지 NLI(noise=0) 복원 편향 (전체 k·모델 평균) ===")
    a_mean = (
        part_a_df.groupby("ranking", as_index=True)[
            [
                "psnr_erased",
                "pearson_r_erased",
                "neighbor_kept_frac",
                "lf_energy_ratio",
                "hf_energy_ratio",
                "lf_recon_error_rel",
                "hf_recon_error_rel",
            ]
        ]
        .mean()
        .sort_values("psnr_erased", ascending=False)
    )
    lines.append(a_mean.round(4).to_string())
    lines.append("")

    lines.append("=== 2. Part B: Imputation별 전체 ROAD 정확도 및 순위 (낮을수록 충실, 전체 k·모델 평균) ===")
    b_piv = part_b_df.pivot_table(index="imputation", columns="ranking", values="accuracy", aggfunc="mean")
    lines.append(b_piv.round(4).to_string())
    lines.append("")
    lines.append("  [Imputation별 Method Order (낮을수록 우수, random 제외)]")
    method_cols = [c for c in b_piv.columns if c != "random"]
    for imp, row in b_piv[method_cols].iterrows():
        order = " < ".join(f"{m}({row[m]:.4f})" for m in row.sort_values().index)
        lines.append(f"  - {imp:16s}: {order}")
    lines.append("")

    lines.append("=== 3. Part B: 이미지 고주파 에너지 분위수별(저주파 vs 고주파 이미지) ROAD 정확도 ===")
    for grp in ("low_freq", "mid_freq", "high_freq"):
        sub = part_b_freq_df[part_b_freq_df["freq_group"] == grp]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="imputation", columns="ranking", values="accuracy", aggfunc="mean")
        lines.append(f"  [{grp}]")
        lines.append(piv.round(4).to_string())
        lines.append("")

    lines.append("=== 4. Part B: 클래스별 nli_s0.01 vs mean_fill (Grad-CAM - IG 차이 비교) ===")
    if {"grad_cam", "integrated_gradients"}.issubset(set(part_b_class_df["ranking"].unique())):
        sub = part_b_class_df[
            part_b_class_df["imputation"].isin(["nli_s0.01", "nli_s0.1", "mean_fill"])
            & part_b_class_df["ranking"].isin(["grad_cam", "integrated_gradients"])
        ]
        cpiv = sub.pivot_table(
            index="class_name",
            columns=["imputation", "ranking"],
            values="accuracy",
            aggfunc="mean",
        )
        lines.append(cpiv.round(4).to_string())
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="CIFAR-10 데이터 루트(cifar-10-batches-py 상위).")
    parser.add_argument(
        "--checkpoints",
        type=Path,
        required=True,
        help="negative_control-100..103/weights.pt가 들어 있는 체크포인트 폴더.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "natural-image-nli" / "tables",
        help="결과 CSV/JSON 저장 폴더.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help="쉼표로 구분한 모델 ID 목록.",
    )
    parser.add_argument("--per-class", type=int, default=100, help="CIFAR-10 클래스당 추출할 clean test 사진 수.")
    parser.add_argument("--sample-seed", type=int, default=0, help="클래스별 이미지 추출 시드.")
    parser.add_argument("--ks", type=str, default=",".join(map(str, DEFAULT_KS)), help="삭제 비율 k(%) 목록.")
    parser.add_argument("--sigmas", type=str, default=",".join(map(str, DEFAULT_SIGMAS)), help="NLI noise sigma 목록.")
    parser.add_argument(
        "--noise-seeds",
        type=str,
        default=",".join(map(str, DEFAULT_NOISE_SEEDS)),
        help="NLI/대조군에 공통 적용할 noise seed 목록.",
    )
    parser.add_argument("--device", type=str, default="auto", help="실행 장치 (auto, cuda, cpu).")
    parser.add_argument("--batch-size", type=int, default=256, help="모델 추론 배치 크기.")
    parser.add_argument("--workers", type=int, default=0, help="NLI 병렬 CPU 워커 수(0이면 할당 CPU 전체).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()

    import torch

    from roadleak.data import load_cifar10
    from roadleak.training import predictor
    from roadleak.types import draw_stored_noise, erased_region

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    workers = args.workers if args.workers > 0 else min(16, available_cpus())
    model_ids = tuple(m.strip() for m in args.models.split(",") if m.strip())
    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    sigmas = tuple(float(s.strip()) for s in args.sigmas.split(",") if s.strip())
    noise_seeds = tuple(int(s.strip()) for s in args.noise_seeds.split(",") if s.strip())

    print(
        f"[시작] device={device}, workers={workers}, models={len(model_ids)}, "
        f"per_class={args.per_class} (총 {args.per_class * 10}장), ks={ks}, sigmas={sigmas}",
        flush=True,
    )

    # 1. 체크포인트 존재 여부 사전 확인 (실패 시 즉시 중단)
    ckpt_blobs: dict[str, bytes] = {}
    for mid in model_ids:
        wpath = args.checkpoints / mid / "weights.pt"
        if not wpath.is_file():
            raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {wpath}")
        ckpt_blobs[mid] = wpath.read_bytes()

    cfg, grad_cam_layer, ig_steps, tie_seed = load_prereg_train_config(REPO_ROOT)

    # 2. Clean CIFAR-10 test 이미지 추출 및 원본 고주파 에너지 분위수 분류
    _, _, test_images_u8, test_labels = load_cifar10(str(args.data_dir))
    images, labels, pair_ids = sample_clean_test_images(test_images_u8, test_labels, args.per_class, args.sample_seed)
    n_images = len(images)
    class_names = np.array([CIFAR10_CLASSES[int(y)] for y in labels])

    # 이미지별 고유 고주파 에너지 비중 계산 (저주파 vs 고주파 이미지 층화 분석용)
    hf_ratios = np.empty(n_images, dtype=np.float64)
    for i in range(n_images):
        lf_e, mf_e, hf_e = fft_band_energies(images[i])
        hf_ratios[i] = hf_e / max(lf_e + mf_e + hf_e, 1e-12)
    q33, q66 = np.quantile(hf_ratios, [1 / 3, 2 / 3])
    freq_groups = np.where(hf_ratios <= q33, "low_freq", np.where(hf_ratios <= q66, "mid_freq", "high_freq"))

    # 이미지별 채널 평균 (mean_fill 대조군용)
    img_channel_means = images.mean(axis=(2, 3), keepdims=True)  # (N, 3, 1, 1)

    part_a_by_model_k: list[dict] = []
    part_a_by_class_k: list[dict] = []
    part_b_by_model_k: list[dict] = []
    part_b_by_class_k: list[dict] = []
    part_b_by_freq_k: list[dict] = []
    clean_acc_rows: list[dict] = []

    # (noise_seed, k)별로 이미지마다 동일한 Gaussian noise (N, 3, m)를 미리 생성해 모든 method·imputation에 공유
    print("[준비] 공통 noise 텐서 생성 중...", flush=True)
    shared_noise: dict[tuple[int, int], np.ndarray] = {}
    for k in ks:
        m_pix = int(1024 * k / 100)
        for seed in noise_seeds:
            arr = np.empty((n_images, 3, m_pix), dtype=np.float64)
            for i, pid in enumerate(pair_ids):
                arr[i] = draw_stored_noise(seed, int(pid), k, 3, m_pix).values
            shared_noise[(seed, k)] = arr

    # CUDA 컨텍스트와 충돌하지 않도록 spawn 방식 프로세스 풀을 한 번만 열어 재사용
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
        for mid in model_ids:
            t_m = time.monotonic()
            blob = ckpt_blobs[mid]
            pred_fn = predictor(blob, cfg, device)

            # Clean test 정확도 기록
            p_clean, c_clean = predict_batched(pred_fn, images, labels, args.batch_size)
            cat_mask = labels == 3
            clean_row = {
                "model_id": mid,
                "clean_accuracy": float(c_clean.mean()),
                "clean_p_correct": float(p_clean.mean()),
                "cat_accuracy": float(c_clean[cat_mask].mean()),
            }
            clean_acc_rows.append(clean_row)
            print(
                f"\n[{mid}] clean_acc={clean_row['clean_accuracy']:.4f} "
                f"(cat={clean_row['cat_accuracy']:.4f}) — attribution map 생성 중...",
                flush=True,
            )

            rankings = generate_clean_rankings(
                blob, cfg, device, images, labels, DEFAULT_METHODS, grad_cam_layer, ig_steps, tie_seed
            )

            for rname in DEFAULT_METHODS:
                attrs = rankings[rname]
                for k in ks:
                    t_rk = time.monotonic()
                    idx_list = [erased_region(attrs[i], k, tie_seed, int(pair_ids[i])).idx for i in range(n_images)]

                    # Part A: NLI(noise=0) 1회 계산 (병렬)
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
                    met_df["class_name"] = class_names
                    part_a_by_model_k.append(
                        {
                            "model_id": mid,
                            "ranking": rname,
                            "k": k,
                            **{col: float(met_df[col].mean()) for col in met_df.columns if col != "class_name"},
                        }
                    )
                    for cname, grp_df in met_df.groupby("class_name"):
                        part_a_by_class_k.append(
                            {
                                "model_id": mid,
                                "class_name": cname,
                                "ranking": rname,
                                "k": k,
                                **{col: float(grp_df[col].mean()) for col in grp_df.columns if col != "class_name"},
                            }
                        )

                    # Part B: 동일 erased mask에서 5종 imputation 평가
                    # (1) NLI + sigma * noise (seed 평균), (2) mean_fill (deterministic), (3) mean_fill + 0.1 * noise
                    mean_base = images.copy()
                    for i, idx in enumerate(idx_list):
                        mean_base[i].reshape(3, -1)[:, idx] = img_channel_means[i].reshape(3, 1)

                    imp_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

                    # mean_fill (노이즈 없음)
                    imp_scores["mean_fill"] = predict_batched(pred_fn, mean_base, labels, args.batch_size)

                    # mean_fill + sigma=0.1 노이즈 대조군 (NLI sigma=0.1과 노이즈 크기만 동일하게 통제)
                    p_acc_m, c_acc_m = np.zeros(n_images), np.zeros(n_images)
                    for seed in noise_seeds:
                        noisy_mean = mean_base.copy()
                        noise_arr = shared_noise[(seed, k)]
                        for i, idx in enumerate(idx_list):
                            noisy_mean[i].reshape(3, -1)[:, idx] += 0.1 * noise_arr[i]
                        p_s, c_s = predict_batched(pred_fn, noisy_mean, labels, args.batch_size)
                        p_acc_m += p_s / len(noise_seeds)
                        c_acc_m += c_s / len(noise_seeds)
                    imp_scores["mean_fill_s0.1"] = (p_acc_m, c_acc_m)

                    # NLI + sigma별 노이즈
                    for sigma in sigmas:
                        p_acc, c_acc = np.zeros(n_images), np.zeros(n_images)
                        for seed in noise_seeds:
                            noisy_nli = nli_base.copy()
                            noise_arr = shared_noise[(seed, k)]
                            for i, idx in enumerate(idx_list):
                                noisy_nli[i].reshape(3, -1)[:, idx] += sigma * noise_arr[i]
                            p_s, c_s = predict_batched(pred_fn, noisy_nli, labels, args.batch_size)
                            p_acc += p_s / len(noise_seeds)
                            c_acc += c_s / len(noise_seeds)
                        imp_scores[f"nli_s{sigma:g}"] = (p_acc, c_acc)

                    # 결과 집계 (모델별, 클래스별, 고주파 분위수별)
                    for imp_name, (p_vec, c_vec) in imp_scores.items():
                        part_b_by_model_k.append(
                            {
                                "model_id": mid,
                                "imputation": imp_name,
                                "ranking": rname,
                                "k": k,
                                "accuracy": float(c_vec.mean()),
                                "p_correct": float(p_vec.mean()),
                            }
                        )
                        tmp = pd.DataFrame(
                            {
                                "class_name": class_names,
                                "freq_group": freq_groups,
                                "accuracy": c_vec,
                                "p_correct": p_vec,
                            }
                        )
                        for cname, gdf in tmp.groupby("class_name"):
                            part_b_by_class_k.append(
                                {
                                    "model_id": mid,
                                    "class_name": cname,
                                    "imputation": imp_name,
                                    "ranking": rname,
                                    "k": k,
                                    "accuracy": float(gdf["accuracy"].mean()),
                                    "p_correct": float(gdf["p_correct"].mean()),
                                }
                            )
                        for fgrp, gdf in tmp.groupby("freq_group"):
                            part_b_by_freq_k.append(
                                {
                                    "model_id": mid,
                                    "freq_group": fgrp,
                                    "imputation": imp_name,
                                    "ranking": rname,
                                    "k": k,
                                    "accuracy": float(gdf["accuracy"].mean()),
                                    "p_correct": float(gdf["p_correct"].mean()),
                                }
                            )
                    print(
                        f"  {mid} | {rname:20s} | k={k:2d}% 완료 ({time.monotonic() - t_rk:.1f}s) | "
                        f"PSNR={met_df['psnr_erased'].mean():.2f}dB, "
                        f"NLI(0.01)={imp_scores['nli_s0.01'][1].mean():.3f}, "
                        f"mean={imp_scores['mean_fill'][1].mean():.3f}",
                        flush=True,
                    )
            print(f"[{mid}] 전체 완료 ({time.monotonic() - t_m:.1f}s)", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # 3. CSV 및 메타데이터 저장
    args.out_dir.mkdir(parents=True, exist_ok=True)
    part_a_df = pd.DataFrame(part_a_by_model_k)
    part_a_class_df = pd.DataFrame(part_a_by_class_k)
    part_b_df = pd.DataFrame(part_b_by_model_k)
    part_b_class_df = pd.DataFrame(part_b_by_class_k)
    part_b_freq_df = pd.DataFrame(part_b_by_freq_k)

    part_a_df.to_csv(args.out_dir / "part_a_reconstruction_by_method_k.csv", index=False)
    part_a_class_df.to_csv(args.out_dir / "part_a_reconstruction_by_class.csv", index=False)
    part_b_df.to_csv(args.out_dir / "part_b_road_by_method_k.csv", index=False)
    part_b_class_df.to_csv(args.out_dir / "part_b_road_by_class.csv", index=False)
    part_b_freq_df.to_csv(args.out_dir / "part_b_road_by_freq_group.csv", index=False)

    summary_text = format_summary_text(clean_acc_rows, part_a_df, part_b_df, part_b_freq_df, part_b_class_df)
    (args.out_dir / "summary_console.txt").write_text(summary_text, encoding="utf-8")

    meta = {
        "models": list(model_ids),
        "methods": list(DEFAULT_METHODS),
        "ks": list(ks),
        "sigmas": list(sigmas),
        "noise_seeds": list(noise_seeds),
        "per_class": args.per_class,
        "n_images": n_images,
        "sample_seed": args.sample_seed,
        "tie_seed": tie_seed,
        "hf_ratio_terciles": [float(q33), float(q66)],
        "clean_accuracy": clean_acc_rows,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "device": device,
        "workers": workers,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + summary_text, flush=True)
    print(f"[완료] 총 소요 시간: {meta['elapsed_seconds']:.1f}s | 저장 위치: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
