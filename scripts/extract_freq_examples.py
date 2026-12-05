"""클래스별 저주파/고주파 의존도 분석 및 발표용 대표 대비 사진(저주파형 vs 고주파형) 추출 스크립트 (~25초).

`negative_control-100`~`103` ResNet-18 4개와 clean CIFAR-10 1,000장에서 다음 두 가지를 빠르게 추출합니다.
1. `class_freq_sensitivity.csv`: 10개 클래스별로 저주파(LF)·중주파(MF)·고주파(HF) 제거 시
   P(correct)와 정확도 하락폭을 정리한 표 (어느 클래스가 저주파 의존형/고주파 의존형인지 한눈에 확인).
2. `freq_examples.npz`: `negative_control-100`이 고신뢰도(P >= 0.95)로 맞히는 실제 사진 중
   - 저주파 의존성이 가장 뚜렷한 서로 다른 클래스 2장 (drop_HF 높음, drop_LF 낮음)
   - 고주파 의존성이 가장 뚜렷한 서로 다른 클래스 2장 (drop_LF 높음, drop_HF 낮음, frog 제외)
   을 자동 선정하고, 원본 / drop_HF / drop_LF / Grad-CAM L4(30% NLI) / IG(30% NLI) 이미지와
   정답 확률 P(correct)를 모두 저장합니다.

실행 예시 (Moana 계산 노드, ~25초):
    srun --account=ugrad_advisor_x --partition=debug_ugrad_advisor_x --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
      /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/extract_freq_examples.py \
        --data-dir /data/woghd813/datasets/cifar10 \
        --checkpoints /data/mouseku/roadleak-storage/run-002/checkpoints \
        --out-dir reports/natural-image-freq-confidence/tables
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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

# 32x32 2D-FFT 방사형 대역 (v2 및 freq_confidence와 100% 동일)
_FY, _FX = np.meshgrid(np.arange(32) - 16, np.arange(32) - 16, indexing="ij")
_FRAD = np.sqrt(_FY**2 + _FX**2)
DC_MASK = _FRAD == 0.0
LF_MASK = (_FRAD >= 1.0) & (_FRAD <= 4.0)
MF_MASK = (_FRAD > 4.0) & (_FRAD <= 9.0)
HF_MASK = _FRAD > 9.0


def fft2_shifted(imgs: np.ndarray) -> np.ndarray:
    """(N, C, H, W) 이미지에 2D-FFT + fftshift를 적용한다."""
    return np.fft.fftshift(np.fft.fft2(imgs, axes=(-2, -1)), axes=(-2, -1))


def filter_by_mask(spec: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """주파수 마스크(keep_mask)만 남겨 실수 이미지 [0, 1]로 역변환한다."""
    filtered = np.where(keep_mask[None, None, :, :], spec, 0.0)
    rec = np.fft.ifft2(np.fft.ifftshift(filtered, axes=(-2, -1)), axes=(-2, -1)).real
    return np.clip(rec, 0.0, 1.0)


def sample_clean_test_images(
    test_images_u8: np.ndarray,
    test_labels: np.ndarray,
    per_class: int,
    sample_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIFAR-10 test에서 클래스마다 `per_class`장을 균등 추출한다."""
    from roadleak.data import TEST_ID, to_float64

    rng = np.random.default_rng(sample_seed)
    chosen = [np.sort(rng.choice(np.flatnonzero(test_labels == c), size=per_class, replace=False)) for c in range(10)]
    idx = np.sort(np.concatenate(chosen))
    return to_float64(test_images_u8[idx]), test_labels[idx].astype(np.int64), (TEST_ID + idx).astype(np.int64)


def load_prereg(repo_root: Path):
    """configs/prereg.yaml에서 정규화 및 IG 설정을 읽는다."""
    import yaml

    from roadleak.training import TrainConfig

    raw = yaml.safe_load((repo_root / "configs" / "prereg.yaml").read_text(encoding="utf-8"))
    prereg = {k: v["value"] for k, v in raw.items()}
    return TrainConfig.from_prereg(prereg), int(prereg["integrated_gradients"]["steps"]), int(prereg["tie_seed"])


def predict_probs(pred_fn, imgs: np.ndarray, labels: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """배치 추론으로 (p_correct, correct)를 반환한다."""
    n = len(imgs)
    p_corr = np.empty(n, dtype=np.float64)
    corr = np.empty(n, dtype=np.float64)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        probs = pred_fn(np.ascontiguousarray(imgs[s:e], dtype=np.float32))
        bl = labels[s:e]
        p_corr[s:e] = probs[np.arange(e - s), bl]
        corr[s:e] = (probs.argmax(axis=1) == bl).astype(np.float64)
    return p_corr, corr


def pick_distinct_class_examples(
    scores: np.ndarray,
    labels: np.ndarray,
    eligible_mask: np.ndarray,
    n_pick: int = 2,
) -> list[int]:
    """서로 다른 클래스에서 scores가 가장 큰 예시 인덱스 n_pick개를 고른다."""
    order = np.argsort(-scores)
    picked: list[int] = []
    used_classes: set[int] = set()
    for idx in order:
        i = int(idx)
        if not eligible_mask[i]:
            continue
        cls = int(labels[i])
        if cls in used_classes:
            continue
        picked.append(i)
        used_classes.add(cls)
        if len(picked) >= n_pick:
            break
    return picked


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
    parser.add_argument("--per-class", type=int, default=100, help="클래스당 clean test 이미지 수.")
    parser.add_argument("--sample-seed", type=int, default=0, help="이미지 샘플링 시드.")
    parser.add_argument("--example-k", type=int, default=30, help="시각화용 ROAD 삭제 비율 k(%).")
    parser.add_argument("--device", type=str, default="auto", help="실행 장치.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()

    import torch

    from roadleak.attribution.methods import attribution_maps
    from roadleak.data import load_cifar10
    from roadleak.imputation._nli import solve
    from roadleak.training import _normalize, network, predictor
    from roadleak.types import erased_region

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    cfg, ig_steps, tie_seed = load_prereg(REPO_ROOT)

    _, _, test_u8, test_y = load_cifar10(str(args.data_dir))
    images, labels, pair_ids = sample_clean_test_images(test_u8, test_y, args.per_class, args.sample_seed)
    n_images = len(images)

    spec = fft2_shifted(images)
    cond_imgs = {
        "clean": images,
        "drop_LF": filter_by_mask(spec, ~LF_MASK),
        "drop_MF": filter_by_mask(spec, ~MF_MASK),
        "drop_HF": filter_by_mask(spec, ~HF_MASK),
        "only_LF": filter_by_mask(spec, DC_MASK | LF_MASK),
        "only_HF": filter_by_mask(spec, DC_MASK | HF_MASK),
    }

    # 1. 4개 모델 전체로 클래스별 주파수 민감도 계산
    all_p = {k: np.zeros((len(DEFAULT_MODELS), n_images), dtype=np.float64) for k in cond_imgs}
    all_acc = {k: np.zeros((len(DEFAULT_MODELS), n_images), dtype=np.float64) for k in cond_imgs}
    blobs: dict[str, bytes] = {}

    for m_idx, mid in enumerate(DEFAULT_MODELS):
        blob = (args.checkpoints / mid / "weights.pt").read_bytes()
        blobs[mid] = blob
        pred_fn = predictor(blob, cfg, device)
        for cname, cimgs in cond_imgs.items():
            p_v, a_v = predict_probs(pred_fn, cimgs, labels)
            all_p[cname][m_idx] = p_v
            all_acc[cname][m_idx] = a_v

    class_rows: list[dict] = []
    for c_idx, c_name in enumerate(CIFAR10_CLASSES):
        cmask = labels == c_idx
        row = {"class_id": c_idx, "class_name": c_name}
        for cname in cond_imgs:
            row[f"{cname}_p"] = float(all_p[cname][:, cmask].mean())
            row[f"{cname}_acc"] = float(all_acc[cname][:, cmask].mean())
        row["lf_drop_impact"] = row["clean_p"] - row["drop_LF_p"]
        row["mf_drop_impact"] = row["clean_p"] - row["drop_MF_p"]
        row["hf_drop_impact"] = row["clean_p"] - row["drop_HF_p"]
        row["lf_minus_hf_reliance"] = row["drop_HF_p"] - row["drop_LF_p"]
        class_rows.append(row)

    class_df = pd.DataFrame(class_rows).sort_values("lf_minus_hf_reliance", ascending=False)

    # 2. negative_control-100에서 극명한 저주파형 2장 & 고주파형 2장 자동 선정
    m0_clean = all_p["clean"][0]
    m0_drop_lf = all_p["drop_LF"][0]
    m0_drop_hf = all_p["drop_HF"][0]
    not_frog = labels != 6

    eligible_lf = (m0_clean >= 0.95) & (m0_drop_hf >= 0.80)
    if eligible_lf.sum() < 2:
        eligible_lf = m0_clean >= 0.90
    lf_picks = pick_distinct_class_examples(m0_drop_hf - m0_drop_lf, labels, eligible_lf, n_pick=2)

    eligible_hf = (m0_clean >= 0.95) & not_frog & (m0_drop_lf >= 0.70)
    if eligible_hf.sum() < 2:
        eligible_hf = (m0_clean >= 0.90) & not_frog
    hf_picks = pick_distinct_class_examples(m0_drop_lf - m0_drop_hf, labels, eligible_hf, n_pick=2)

    selected = [("lf_0", lf_picks[0]), ("lf_1", lf_picks[1]), ("hf_0", hf_picks[0]), ("hf_1", hf_picks[1])]

    # 선정된 4장에 대해 Grad-CAM L4 및 IG k=30% NLI 복원 계산
    blob0 = blobs[DEFAULT_MODELS[0]]
    model0 = network(blob0, device)
    pred0 = predictor(blob0, cfg, device)

    sel_indices = [i for _, i in selected]
    sel_imgs = images[sel_indices]
    sel_labels = labels[sel_indices]
    x_t = _normalize(torch.as_tensor(sel_imgs, dtype=torch.float32, device=device), cfg)
    y_t = torch.as_tensor(sel_labels, dtype=torch.long, device=device)

    attr_gc = attribution_maps(model0, x_t, y_t, "grad_cam", layer=model0.get_submodule("layer4"), signed=False)
    attr_ig = attribution_maps(model0, x_t, y_t, "integrated_gradients", ig_steps=ig_steps, signed=False)

    payload: dict[str, np.ndarray] = {}
    meta_examples: dict[str, dict] = {}
    k = args.example_k

    for local_pos, (tag, global_i) in enumerate(selected):
        orig = images[global_i]
        cls_id = int(labels[global_i])
        pid = int(pair_ids[global_i])
        ch_mean = orig.mean(axis=(1, 2), keepdims=True)

        payload[f"{tag}_orig"] = orig
        payload[f"{tag}_drop_HF"] = cond_imgs["drop_HF"][global_i]
        payload[f"{tag}_drop_LF"] = cond_imgs["drop_LF"][global_i]
        payload[f"{tag}_only_LF"] = cond_imgs["only_LF"][global_i]
        payload[f"{tag}_only_HF"] = cond_imgs["only_HF"][global_i]

        info: dict[str, object] = {
            "tag": tag,
            "kind": "LF-reliant" if tag.startswith("lf") else "HF-reliant",
            "pair_id": pid,
            "class_id": cls_id,
            "class_name": CIFAR10_CLASSES[cls_id],
            "k": k,
            "p_clean": float(m0_clean[global_i]),
            "p_drop_HF": float(m0_drop_hf[global_i]),
            "p_drop_LF": float(m0_drop_lf[global_i]),
            "p_only_LF": float(all_p["only_LF"][0][global_i]),
            "p_only_HF": float(all_p["only_HF"][0][global_i]),
        }

        for rkey, amap in (("grad_cam_layer4", attr_gc[local_pos]), ("integrated_gradients", attr_ig[local_pos])):
            idx = erased_region(amap, k, tie_seed, pid).idx
            nli_img = solve(orig, idx)
            mean_img = orig.copy()
            mean_img.reshape(3, -1)[:, idx] = ch_mean.reshape(3, 1)

            probs_pair = pred0(np.stack([nli_img, mean_img], axis=0).astype(np.float32))
            mask_2d = np.zeros(1024, dtype=bool)
            mask_2d[idx] = True
            payload[f"{tag}_{rkey}_mask"] = mask_2d.reshape(32, 32)
            payload[f"{tag}_{rkey}_nli0"] = nli_img
            info[f"p_{rkey}_nli0"] = float(probs_pair[0, cls_id])
            info[f"p_{rkey}_mean"] = float(probs_pair[1, cls_id])

        meta_examples[tag] = info

    args.out_dir.mkdir(parents=True, exist_ok=True)
    class_df.to_csv(args.out_dir / "class_freq_sensitivity.csv", index=False)
    np.savez_compressed(
        args.out_dir / "freq_examples.npz",
        metadata_json=np.array(json.dumps(meta_examples, ensure_ascii=False)),
        **payload,
    )

    print("=== 클래스별 저주파/고주파 제거 시 P(correct) (4모델×100장, 저주파 의존 높은 순) ===")
    cols = ["class_name", "clean_p", "drop_LF_p", "drop_MF_p", "drop_HF_p", "lf_minus_hf_reliance"]
    print(class_df[cols].round(4).to_string(index=False))
    print("\n=== 자동 선정된 대비 예시 4장 (negative_control-100, k=30%) ===")
    for tag, info in meta_examples.items():
        print(
            f"  {tag:4s} ({info['kind']:10s}) | {info['class_name']:10s} #{info['pair_id']} | "
            f"clean={info['p_clean']:.3f} | drop_HF={info['p_drop_HF']:.3f} | drop_LF={info['p_drop_LF']:.3f} | "
            f"GC_NLI={info['p_grad_cam_layer4_nli0']:.3f} | IG_NLI={info['p_integrated_gradients_nli0']:.3f}"
        )
    print(f"\n[완료] 소요 시간: {time.monotonic() - t0:.1f}s | 저장: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
