# 자연 이미지 주파수 대역(LF·MF·HF)이 `class confidence`와 ROAD NLI 복원에 미치는 영향

**한 줄 요약.** 선행 연구 조사와 우리 CIFAR-10 ResNet-18 4개 모델(`negative_control-100`~`103`, clean 1,000장) 직접 검증을 결합한 결과, ResNet-18은 **저주파(`LF: 1≤r≤4`, 제거 시 `-14.3%p`), 중주파(`MF: 4<r≤9`, `-23.1%p`), 고주파(`HF: r>9`, `-27.6%p`) 세 대역 모두를 `class confidence`의 핵심 단서로 활용**하며, 클래스마다 저주파 의존형(`dog`: LF 제거 `-26.7%p` vs HF `-1.5%p`)과 고주파 의존형(`frog`: HF `-50.7%p` vs LF `+0.3%p`; `airplane`: HF `-31.6%p` vs LF `-6.5%p`)으로 극명하게 갈립니다 **(확인됨)**. 이어서 ROAD `NLI` 복원에서 주파수 대역별 기여를 직접 분리(Frequency-Band Transplant)한 결과, **`NLI` 복원본에서 저주파(`LF`)만 빼도 산발형(`IG`/`Saliency`: `-6.6 ~ -6.7%p`)이 블록형(`Grad-CAM L4`: `-1.4%p`)보다 4.7배 더 큰 `confidence` 하락**을 보였습니다 **(확인됨)**. 즉 *"삭제 모양(블록 vs 산발) → `NLI`의 편파적 저주파 복원 → 실제 `class confidence` 회복 → ROAD 점수 왜곡"*의 인과 고리가 자연 이미지에서도 직접 확인됩니다.

---

## 1. 관련 선행 연구 조사: CNN은 저주파와 고주파를 어떻게 쓰는가?

기존 컴퓨터 비전 연구들은 CNN의 예측(`class confidence`)이 단순한 인간식 윤곽 인식(저주파)에 머물지 않고 **주파수 스펙트럼 전 대역에 비대칭적으로 의존**한다는 점을 반복적으로 입증해 왔습니다.

| 선행 연구 | 핵심 방법 | 주요 발견 (저주파 vs 고주파와 `class confidence`) | 우리 프로젝트와의 연결점 |
|---|---|---|---|
| **Yin et al. (NeurIPS 2019)** *A Fourier Perspective on Model Robustness in Computer Vision* | CIFAR-10 ResNet의 푸리에 스펙트럼 전 대역 민감도 측정 | 표준 CNN은 저주파(흐림·대비)와 고주파(노이즈) 모두에 민감하며, 고주파 노이즈 방어를 강화하면 저주파 강건성이 떨어지는 트레이드오프 존재 | ROAD에서 `σ`를 키우면 고주파 노이즈로 OOD가 악화되는 현상과 직결 |
| **Wang et al. (CVPR 2020)** *High-Frequency Component Helps Explain the Generalization of CNNs* | CIFAR-10 ResNet-18 이미지를 저주파(LFC)와 고주파(HFC)로 분해해 추론 | 인간은 LFC(큰 형태)에 주로 의존하지만, 표준 CNN(특히 BatchNorm 사용 시)은 통계적으로 라벨과 상관된 **HFC까지 높은 `confidence`로 적극 활용** | 고주파 정보가 뭉개질 때(예: NLI의 저역 통과) 모델 `confidence`가 급락하는 이론적 배경 |
| **Abello et al. (CVPRW 2021)** *Dissecting the High-Frequency Bias in CNNs* | 2D-FFT 스펙트럼을 방사형 도넛 대역으로 분할해 대역별 제거 | CNN은 고주파에만 의존하지 않으며, **저주파~중주파 대역을 제거할 때 분류 정확도와 `confidence`가 크게 붕괴**함 | 우리 `LF(1≤r≤4)` / `MF(4<r≤9)` / `HF(r>9)` 방사형 분할과 동일한 프레임워크 |
| **Geirhos et al. (ICLR 2019)** *ImageNet-trained CNNs are biased towards texture...* | 형태(저주파 윤곽) vs 질감(고주파 텍스처) 충돌 이미지 검증 | 표준 CNN은 질감(고주파) 편향이 강하나, 강건한 의미 인식의 축은 형태(저주파)에 기반함 | 클래스별로 저주파(형태)형 vs 고주파(질감)형 의존도가 갈리는 근거 |

---

## 2. Part 1: 우리 모델에서 저주파·중주파·고주파가 `class confidence`에 주는 영향

`natural_image_nli_v2`와 완전히 동일한 `negative_control-100`~`103` 4개 모델 × clean CIFAR-10 1,000장 × 2D-FFT 방사형 대역(`DC: r=0` 평균 밝기는 항상 유지, `LF: 1≤r≤4`, `MF: 4<r≤9`, `HF: r>9`)에서 측정했습니다 **(확인됨: [tables/part1_band_bootstrap.csv](tables/part1_band_bootstrap.csv), [tables/class_freq_sensitivity.csv](tables/class_freq_sensitivity.csv))**.

![Part 1 frequency band confidence and class sensitivity](figures/1_freq_band_confidence.png)

### 2.1 전체 10클래스 평균 (Crossed Bootstrap 95% CI, `B = 2,000`)

| 조건 | 평균 `P(correct)` [95% CI] | `clean` 대비 변화 | 평균 `accuracy` | 평균 `true logit` |
|---|---:|---:|---:|---:|
| **`clean` (원본)** | `0.8926` `[0.877, 0.907]` | — | `0.9035` | `+13.39` |
| **`drop_LF` (저주파 제거)** | **`0.7497`** `[0.727, 0.772]` | **`-0.1429`** | `0.7732` | `+9.79` |
| **`drop_MF` (중주파 제거)** | **`0.6616`** `[0.635, 0.688]` | **`-0.2310`** | `0.6820` | `+8.45` |
| **`drop_HF` (고주파 제거)** | **`0.6168`** `[0.590, 0.643]` | **`-0.2758`** | `0.6410` | `+8.61` |
| `only_MF` (중주파만 유지) | `0.3946` `[0.366, 0.424]` | `-0.4980` | `0.4025` | `+5.81` |
| `only_HF` (고주파만 유지) | `0.3209` `[0.290, 0.353]` | `-0.5717` | `0.3342` | `+3.61` |
| `only_LF` (저주파만 유지) | `0.1867` `[0.167, 0.207]` | `-0.7059` | `0.1860` | `+2.20` |

- **반지름 `r_cut` 스윕 (`Low-pass` vs `High-pass`)**: `r_cut ≈ 7.5`에서 두 곡선이 교차하며, 저주파+중주파(`r ≤ 10`)만 남겨도 `P(correct) = 0.733 (acc 76.0%)`까지 회복되지만, 저주파(`1≤r≤4`)만 제거해도 `-14.3%p`, 고주파(`r>9`)를 제거하면 `-27.6%p` 하락합니다 **(확인됨: [tables/part1_rcut_sweep.csv](tables/part1_rcut_sweep.csv))**.

### 2.2 클래스별 저주파 vs 고주파 의존도 대비

- **저주파 의존형 (`dog`)**: `clean 0.792` → 고주파 제거(`drop_HF`) 시 `0.777`(**`-1.5%p`**로 거의 불변)이지만, 저주파 제거(`drop_LF`) 시 `0.525`(**`-26.7%p` 급락**).
- **균형형 (`truck`, `cat`)**: `truck`은 `drop_LF (-26.6%p)`와 `drop_HF (-26.8%p)`가 동일, `cat`도 `drop_LF (-15.4%p)`와 `drop_HF (-19.4%p)`가 비슷.
- **고주파 의존형 (`airplane`, `frog`)**: `airplane`은 `drop_LF (-6.5%p)` vs `drop_HF (-31.6%p)`. 특히 **`frog`는 `drop_LF`에서 `0.947 → 0.950 (+0.3%p)`로 전혀 안 떨어지는 반면 `drop_HF`에서 `0.440 (-50.7%p)`로 붕괴**합니다. 이는 v1/v2에서 큰 가우시안 노이즈(고주파)를 넣었을 때 모델이 일괄적으로 `frog`로 쏠린 OOD 현상의 원인을 직접 설명해 줍니다 **(확인됨)**.
- **주의 (클래스별 OOD 쏠림 가능성)**: `only_LF`에서 `cat(62.8%)`·`dog(29.0%)`가 높고 `only_HF`에서 `frog(86.5%)`가 높은 점을 보면, 개별 클래스 수치에는 필터링된 OOD 이미지에서 특정 클래스로 쏠리는 예측 편향도 일부 섞여 있을 수 있습니다. 따라서 주 결론은 10클래스 전체 평균을 기준으로 합니다 **(해석)**.

### 2.3 실제 CIFAR-10 대비 사진 4장 (발표용 시각 증거)

![LF vs HF photo examples](figures/3_lf_vs_hf_photo_examples.png)

- **저주파 의존 #1 (`dog #61818`)**: 고주파를 제거해 뿌옇게 만들어도 `P = 1.000`으로 완벽히 맞히지만, 저주파를 제거하면 `P = 0.000`으로 붕괴합니다(`only_LF` 단독 `P = 0.794`). `IG`로 30%를 지웠을 때 `mean_fill`에서는 `P = 0.000`이지만 **`NLI`가 저주파를 되살려 놓자 `P = 0.968`로 거의 완벽하게 부활**합니다 **(확인됨)**.
- **고주파 의존 #1·#2 (`bird #61960`, `airplane #62628`)**: 반대로 저주파를 제거해도 `P = 1.000`을 유지하지만, 고주파를 제거하는 순간 `P = 0.000~0.001`로 붕괴합니다. `airplane #62628`에서 `IG`로 30%를 지우면 `NLI`가 뾰족한 기체 경계(고주파)를 뭉개면서 `P = 0.570`으로 크게 떨어집니다 **(확인됨)**.

---

## 3. Part 2: ROAD NLI 주파수 대역 이식 검증 (`mean_fill` ↔ `NLI`)

v2에서 산발형(`IG`, `Saliency`)이 블록형(`Grad-CAM`)보다 `NLI` 저주파 오차가 훨씬 낮음(`0.11~0.19` vs `0.34`)을 확인했습니다. 이번에는 **2D-FFT 공간에서 `mean_fill`(복원 0%)에 `NLI(noise=0)`의 특정 대역만 이식**하거나, 반대로 **`NLI(noise=0)`에서 특정 대역만 제거**해 실제 `P(correct)` 변화를 95% Crossed Bootstrap CI로 측정했습니다 **(확인됨: [tables/part2_transplant_bootstrap.csv](tables/part2_transplant_bootstrap.csv))**.

![Part 2 ROAD NLI frequency transplant](figures/2_nli_freq_transplant.png)

| Ranking (블록 크기) | `mean_fill` `P` | `+NLI LF만` (`ΔP`) | `+NLI LF+MF` (`ΔP`) | `NLI 전체` (`ΔP`) | `NLI`에서 **`LF` 제거 하락** | `NLI`에서 **`HF` 제거 하락** |
|---|---:|---:|---:|---:|---:|---:|
| `Grad-CAM L4` (8×8) | `0.3482` | **`+0.0211`** | `+0.0407` | `+0.0588` | **`-0.0140`** | `-0.0175` |
| `Grad-CAM L3` (4×4) | `0.3303` | **`+0.0257`** | `+0.0510` | `+0.0634` | **`-0.0189`** | `-0.0123` |
| `Grad-CAM L2` (2×2) | `0.3528` | **`+0.0388`** | `+0.0795` | `+0.1112` | **`-0.0389`** | `-0.0330` |
| `IG` (1×1) | `0.3072` | **`+0.0388`** | `+0.0458` | `+0.2055` | **`-0.0668`** *(L4의 4.8배!)* | `-0.1599` |
| `Saliency` (1×1) | `0.3407` | **`+0.0451`** | `+0.0586` | `+0.2624` | **`-0.0658`** *(L4의 4.7배!)* | `-0.2042` |

1. **저주파(`LF`) 복원 기여의 명확한 블록 크기 사다리**:
   - `mean_fill`에 `NLI`의 `LF(1≤r≤4)`만 이식해도 `P(correct)` 상승량이 **`L4 (+0.021) → L3 (+0.026) → L2 (+0.039) → IG (+0.039) → Saliency (+0.045)`**로 단조 증가합니다 **(확인됨)**.
   - 반대로 `NLI(s=0)`에서 `LF`만 뺐을 때(`nli_drop_LF`) `P(correct)` 하락폭이 **`Grad-CAM L4 (-0.014)` 대비 `IG (-0.067)`·`Saliency (-0.066)`에서 4.7~4.8배 더 큽니다** **(확인됨)**.
2. **고주파(`HF`) 대역 차이의 정직한 해석 (이중 메커니즘 분리)**:
   - `nli_drop_HF`에서 산발형(`IG -0.160`, `Saliency -0.204`)이 블록형(`L4 -0.018`)보다 크게 떨어지는 이유는 `NLI`가 원본 고주파를 잘 복원해서가 아니라(v2 Part A에서 `HF` 오차는 `0.42~0.54`로 큼), **`mean_fill`이 1×1 산발 마스크 위에 만들어내는 날카로운 픽셀 불연속(가짜 고주파 OOD 잡음)을 `NLI`가 매끈하게 없애 주기 때문**입니다 **(해석)**.
   - 즉 자연 이미지에서 `NLI`가 산발형(`IG`/`Saliency`)의 점수를 크게 끌어올리는 현상은 **① 저주파 원본 정보의 차등 복원(블록형 대비 4.7배)**과 **② 산발 마스크의 고주파 OOD 불연속 제거**가 결합되어 작동합니다 **(해석)**.

---

## 4. "모양에 따라 달라진다" 결론과의 연결

선행 연구(Yin 2019, Wang 2020, Abello 2021)와 본 실험을 종합하면 논리 사슬이 하나로 닫힙니다:
1. **저주파(`LF`) 쪽**: CNN의 `class confidence`는 저주파(`-14.3%p`)에 실질적으로 의존하는데, ROAD의 `NLI`는 삭제 모양(블록형 vs 산발형)에 따라 저주파 복원량이 크게 달라지므로(v2 Part A) 실제 ROAD 평가에서도 `NLI`의 **저주파 복원만으로 산발형이 블록형보다 4.7배 더 큰 `confidence` 이득**을 얻어 점수가 왜곡됩니다(Part 2).
2. **고주파(`HF`) 쪽**: CNN은 저주파보다 고주파(`-27.6%p`)에 오히려 더 강하게 의존하지만, `NLI`는 이웃 평균 구조라 원본 고주파를 제대로 복원하지 못하고 뭉개 버립니다(`HF 오차 ≈ 0.50`). 그 결과 체커보드 같은 고주파 특징에서는 반대 방향 역전이 일어나고(`ext-checker2`), 반대로 저주파 복원을 가리려 `σ`를 키우면 고주파 노이즈에 민감한 CNN이 OOD로 붕괴(`σ=0.15`)해 `σ` 조절로 해결되지 않습니다.
3. 따라서 합성 워터마크에서 확인된 *"삭제 모양 × 특징 주파수에 따른 ROAD 왜곡"*은 실제 자연 이미지에서도 모델의 주파수 의존성을 매개로 그대로 작동합니다.

---

## 5. 다시 만들기

Moana 계산 노드 (본 실험 ~10분 + 예시 추출 ~25초):
```bash
cd /data/woghd813/khu-xai-AI3008-road-leak
srun --account=ugrad_advisor_x --partition=debug_ugrad_advisor_x --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:40:00 \
  /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/natural_image_freq_confidence.py \
    --data-dir /data/woghd813/datasets/cifar10 \
    --checkpoints /data/mouseku/roadleak-storage/run-002/checkpoints \
    --out-dir reports/natural-image-freq-confidence/tables

srun --account=ugrad_advisor_x --partition=debug_ugrad_advisor_x --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
  /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/extract_freq_examples.py \
    --data-dir /data/woghd813/datasets/cifar10 \
    --checkpoints /data/mouseku/roadleak-storage/run-002/checkpoints \
    --out-dir reports/natural-image-freq-confidence/tables
```

로컬에서 그림 3장 재생성 (~5초):
```bash
python reports/natural-image-freq-confidence/scripts/make_figures.py
```
