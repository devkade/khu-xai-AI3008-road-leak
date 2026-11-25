# 자연 이미지(워터마크 없음)에서 ROAD NLI의 복원 편향과 순위 변화 검증

**한 줄 요약.** shortcut이나 watermark가 전혀 없는 정상 CIFAR-10 모델(`negative control model` 4개, 정확도 `90.0~90.7%`)과 `clean image` 1,000장에서도, ROAD의 `NLI`는 흩어 지우는 `attribution method`(`Saliency`, `Integrated Gradients`)의 지운 칸(`erased region`)을 블록으로 지우는 `Grad-CAM`보다 훨씬 높게 복원했습니다(`Pearson r` `0.85~0.89` vs `0.63`, `PSNR` `19.0~22.3 dB` vs `16.5 dB`). 또한 `NLI` noise 크기만 Quantus 기본값(`σ = 0.01`)에서 ROAD 원논문 기본값(`σ = 0.1`)으로 바꿨을 때, 복원량이 컸던 method일수록 정답률이 크게 하락하며(5개 ranking 기준 선형 경향 `r = 0.926`), `Grad-CAM`과 `Integrated Gradients`의 `method order`가 실제로 뒤집혔습니다 **(확인됨)**.

---

## 1. 문제의식과 팀 전체 실험과의 연결

우리 팀의 핵심 질문은 **"ROAD 평가가 `attribution method`의 순위를 공정하게 매기고 있는가?"**입니다. ROAD에서는 지운 뒤 모델 정답률이 **빨리 떨어질수록(점수가 낮을수록) 좋은 설명 기법**으로 평가합니다. 반대로 **`NLI`가 지운 픽셀을 원래대로 잘 복원해 버리면 정답률이 안 떨어져 오히려 페널티(불리)**를 받습니다.

앞선 팀 실험들은 인공 watermark를 측정 도구로 삼아 `counterfactual imputation`과 `actual imputation`을 분리했습니다.

| 실험 | 조건 | 무엇을 밝혔나 |
|---|---|---|
| **`run-002` / `full-gun`** | 단색 마젠타 `α = 0.5`, `σ = 0.01` | `NLI`가 마젠타를 강하게 복원해 `Grad-CAM`, `IG`, `Saliency` 점수가 모두 100% 천장에 붙음 |
| **`ext-alpha03` vs `ext-checker2`** | 연한 단색 `α = 0.3` / 1px 체커보드 `α = 0.5` | **저주파 단서(단색)**에서는 흩어 지우는 `IG`가 복원 페널티를 받아 `Grad-CAM`이 유리하게 역전; **고주파 단서(체커보드)**에서는 `NLI`가 반대 색으로 무늬를 망가뜨려 `IG`가 유리하게 정반대 역전 |
| **`#79` watermark shape** | watermark 내부만 9가지 모양 (`run-002` 재사용) | 삭제 개수를 동일하게 고정해도 지운 픽셀 주변에 남은 watermark 이웃 비율(삭제 모양)만으로 복원량이 39% vs 85%로 갈림 |
| **본 검증 (`natural-image-nli`)** | **watermark 없음 (`pc = 0%`) + 평범한 CIFAR-10** | 위 세 결과가 인위적 watermark에서만 생기는 특수 현상이 아니라 **실제 자연 이미지 평가에서도 그대로 작동함**을 검증 |

즉, 제3자(심사자)가 가장 먼저 물을 *"고양이 사진 100%에 인위적 watermark를 심어서만 생긴 문제 아닌가? 평범한 자연 이미지에서도 진짜 이런 편향이 일어나나?"*라는 질문에 직접 답하기 위해, **watermark를 완전히 뺀 상태**에서 아래 두 가지(Part A, Part B)를 측정했습니다.

---

## 2. 확인 방법 및 실험 설정

- **모델 (재학습 없음)**: `run-002`에서 watermark 없이 정상 CIFAR-10 데이터로만 학습된 `negative control model` 4개(`negative_control-100`~`103`, ResNet-18 CIFAR 변형, `pc = 0%`). 1,000장 `clean image` 기준 정확도는 `0.9000 ~ 0.9070` (고양이 클래스 `0.7600 ~ 0.8400`)입니다 **(확인됨: [tables/metadata.json](tables/metadata.json))**.
- **데이터**: 학습에 쓰지 않은 CIFAR-10 test set에서 10개 클래스(`airplane`~`truck`)마다 100장씩 고정 시드(`sample_seed = 0`)로 추출한 평범한 `clean image` 1,000장.
- **ranking 및 삭제 비율 `k`**: `Integrated Gradients` (`ig_steps = 64`), `Guided Backprop`, `Saliency`, `Grad-CAM` (`layer4`), `random` 5종, `k ∈ {5, 10, 20, 30, 40, 50, 70, 90}` (%).
- **Part A (사진 자체 복원 편향, 모델 무관)**: 각 기법이 고른 `erased region`을 Quantus `NLI (noise = 0, float64)`로 복원한 뒤, **원래 지우기 전 자연 이미지와 얼마나 똑같이 복원됐는지**를 잽니다. 지운 칸의 8-이웃 중 `kept region` 비중(`neighbor_kept_frac`), 픽셀 복원 정확도(`MSE`, `PSNR`, `Pearson r`), 그리고 `2D-FFT`로 분해한 저주파(`LF`, 부드러운 색·배경 덩어리, 반경 1~4)·중주파(`MF`, 4~9)·고주파(`HF`, 털·윤곽선 질감, >9) 대역별 상대 복원 오차를 계산합니다.
- **Part B (실제 모델 채점과 `method order` 변화)**: 자연 이미지에서는 watermark처럼 `counterfactual imputation`을 따로 만들 수 없으므로, 동일한 `erased region`과 공통 `stored noise` (`noise_seeds = [2, 3]`)에서 `NLI`의 noise 크기 `σ`만 바꿔 비교합니다.
  - **`NLI (σ = 0.01)`** (Quantus 라이브러리 기본값): noise가 아주 작아 `NLI`가 복원한 원본 이웃 정보가 모델에 그대로 들어감.
  - **`NLI (σ = 0.1)`** (ROAD 원논문 기본값): noise를 10배 키워 `NLI`가 복원한 이웃 정보를 noise로 어느 정도 덮어줌.
  - **보조 대조군**: `NLI (σ = 0.3)` 및 이웃 복원이 전혀 없는 `mean_fill`(이미지 평균색 채움)과 `mean_fill_s0.1`(평균색 채움 + `σ = 0.1` noise)을 함께 측정해, 순수 noise 교란 효과와 `NLI` 복원 마스킹 효과를 분리 점검합니다.

모든 수치는 [scripts/natural_image_nli_check.py](../../scripts/natural_image_nli_check.py)가 생성한 [tables/](tables/) CSV에서 계산했고, 그림은 [scripts/make_figures.py](scripts/make_figures.py)가 생성합니다 **(확인됨)**.

---

## 3. Part A: 평범한 자연 이미지에서도 `NLI`의 기하·주파수 편향이 그대로 나타난다

![Part A reconstruction bias](figures/1_natural_nli_reconstruction.png)

4개 모델 × 1,000장 × 8개 `k` 평균입니다 **(확인됨: [tables/part_a_reconstruction_by_method_k.csv](tables/part_a_reconstruction_by_method_k.csv))**.

| Ranking | `neighbor_kept_frac` (8-이웃 중 kept 비중) | `PSNR` (dB) | `Pearson r` | 저주파 상대 오차 (`LF`) | 고주파 상대 오차 (`HF`) |
|---|---:|---:|---:|---:|---:|
| `random` | 0.6073 | 23.55 | 0.9330 | 0.0303 | 0.4224 |
| `Saliency` | **0.4151** | **22.31** | **0.8870** | **0.0933** | 0.3757 |
| `Integrated Gradients` | **0.4019** | **18.97** | **0.8466** | **0.1688** | 0.4840 |
| `Guided Backprop` | 0.3265 | 17.05 | 0.7529 | 0.1649 | **0.6646** |
| `Grad-CAM` | **0.1369** | **16.48** | **0.6283** | **0.2965** | 0.4435 |

1. **그림 1(a) — 지우는 모양 차이 (`#79`와 직접 연결)**: watermark가 전혀 없는 자연 이미지에서도 점점이 흩어 지우는 `Saliency` (`41.5%`)와 `Integrated Gradients` (`40.2%`)는 지운 픽셀 8-이웃 중 40% 이상이 `kept region`으로 살아 있습니다. 반면 8×8 블록으로 지우는 `Grad-CAM`은 `13.7%`뿐으로 약 **3배 차이**가 납니다 **(확인됨)**.
2. **그림 1(b) — 픽셀 복원량 격차 (`Pearson r`, `PSNR`)**: 이웃이 많이 남기 때문에 `NLI`로 채우면 `Saliency` (`r = 0.887`, `22.31 dB`)와 `Integrated Gradients` (`r = 0.847`, `18.97 dB`)는 지웠는데도 원래 자연 픽셀과 꽤 비슷하게 복원되는 반면, `Grad-CAM` (`r = 0.628`, `16.48 dB`)은 훨씬 덜 복원됩니다. 이 수치는 4개 모델 전부에서 소수점 둘째 자리까지 일관됩니다 **(확인됨)**.
3. **그림 1(c) — 저주파 vs 고주파 오차 (`ext-alpha03` vs `ext-checker2`와 직접 연결)**: `2D-FFT`로 부드러운 색·배경 성분(저주파, 단색 watermark와 유사)과 털·윤곽 질감 성분(고주파, 체커보드와 유사)을 나눠 보면, `Saliency`와 `Integrated Gradients`는 저주파 오차(`0.093`, `0.169`)가 고주파 오차(`0.376`, `0.484`)보다 **3~4배 작습니다**. 즉 `ext-alpha03`과 `ext-checker2`에서 관찰한 **"저주파는 되살리고 고주파는 뭉개는 `NLI` 편향"**이 평범한 자연 이미지에서도 똑같이 작동합니다. 반대로 `Grad-CAM`은 블록 전체를 비우기 때문에 저주파 오차(`0.297`)가 `IG`의 1.8배, `Saliency`의 3.2배입니다 **(확인됨)**.
4. **`Guided Backprop`의 특징**: 고주파 상대 오차가 `0.665`로 가장 큽니다. `Guided Backprop`이 물체의 날카로운 윤곽(고주파 edge) 픽셀을 집중 삭제해 `NLI`가 이를 복원하지 못하는 것으로 보입니다 **(해석)**.

---

## 4. Part B: 그 복원 편향이 실제 자연 이미지 ROAD 점수와 순위까지 흔든다

![Part B ROAD curves and reversal](figures/2_natural_road_curves.png)

`NLI (σ = 0.01)`과 `NLI (σ = 0.1)` 모두 `random`이 가장 높은 정답률을 유지해 ROAD가 정상 작동하는 구간입니다 **(확인됨: [tables/part_b_road_by_method_k.csv](tables/part_b_road_by_method_k.csv))**.

### 4.1 전체 평균 ROAD 정답률 (전체 8개 `k` vs ROAD 논문 눈금 7개 `k`)

| `imputation` | 구간 | `Guided Backprop` | `Grad-CAM` | `Integrated Gradients` | `Saliency` | `random` | `method order` (낮을수록 우수) |
|---|---|---:|---:|---:|---:|---:|---|
| **`NLI (σ = 0.01)`** | 전체 `k = 5~90` | 0.4758 | **0.4955** | **0.5689** | 0.6550 | 0.7292 | `GB <` **`Grad-CAM < IG`** `< Sal` |
| **`NLI (σ = 0.1)`** | 전체 `k = 5~90` | 0.4077 | **0.4368** | **0.4315** | 0.4695 | 0.4913 | `GB <` **`IG < Grad-CAM`** `< Sal` |
| **`NLI (σ = 0.01)`** | 논문 눈금 `10~90` | 0.4260 | **0.4415** | **0.5258** | 0.6217 | 0.7052 | `GB <` **`Grad-CAM < IG`** `< Sal` |
| **`NLI (σ = 0.1)`** | 논문 눈금 `10~90` | 0.3503 | **0.3782** | **0.3723** | 0.4142 | 0.4359 | `GB <` **`IG < Grad-CAM`** `< Sal` |

- **그림 2(a) — `σ = 0.01` (Quantus 기본값)**: `Grad-CAM` (`0.442`)이 `Integrated Gradients` (`0.526`)보다 **8.4%p** 더 우수하게 평가됩니다(논문 눈금 기준). `IG`는 점점이 지워 원본 자연 픽셀이 복원되므로 모델이 정답을 계속 맞혀 **`IG` 점수가 나쁘게(높게) 부풀려지고 `Grad-CAM`이 유리해집니다** — `ext-alpha03`에서 `IG`가 `Grad-CAM`에게 역전당한 것과 정확히 같은 방향입니다 **(해석)**.
- **그림 2(b) & 2(c) — `σ = 0.1` (ROAD 논문 기본값)로 올렸을 때의 역전**: noise를 10배 키우면 `Grad-CAM`은 `−0.0587`만 하락하는 반면, 복원 덕을 많이 보던 `IG`는 **`−0.1374` (`Grad-CAM`의 2.3배)**, `Saliency`는 **`−0.1855` (3.2배)** 급락합니다. 그 결과 **4개 모델 전부에서 `Grad-CAM − IG`가 `+0.078 ~ +0.089` 만큼 일관되게 `IG` 우세 쪽으로 이동**하며(논문 눈금 기준 `NC-100 +0.011`, `NC-101 +0.012`, `NC-102 +0.007`, `NC-103 −0.005`), **4모델 평균 및 3/4 모델에서 `Grad-CAM < IG`였던 순위가 `IG < Grad-CAM`으로 역전**됩니다 **(확인됨)**.

### 4.2 메커니즘 연결 (그림 3)

![Mechanism link and frequency groups](figures/3_sigma_shift_by_method.png)

- **그림 3(a) — 복원량과 하락폭의 비례 관계**: 5개 ranking 전체에서 Part A의 `Pearson r`(원본 픽셀 복원 정도)과 Part B의 `Acc(σ=0.01) − Acc(σ=0.1)`(noise 증가 시 정확도 하락폭) 사이의 선형 경향 상관계수가 **`r = 0.926`**입니다 **(확인됨; 단 표본 수가 5개 ranking이므로 통계적 유의성 검정이 아닌 일관된 단조 경향으로 해석)**.
- **그림 3(b) — 이미지 주파수 3분위별 일관성**: 원본 이미지의 고주파 에너지 비중 하위·중간·상위 1/3 모두에서 `σ = 0.01`에서는 `Grad-CAM`이 유리하고, `σ = 0.1`로 올리면 `IG`가 크게 하락해 격차가 사라지거나 역전됩니다 **(확인됨: [tables/part_b_road_by_freq_group.csv](tables/part_b_road_by_freq_group.csv))**. *(참고: 자연 이미지는 고주파 상위 1/3이라도 1px 체커보드처럼 인접 픽셀이 완전히 반대 색은 아니므로, 세 구간 모두 `σ = 0.01`에서는 `Grad-CAM < IG` 방향을 유지합니다.)*

---

## 5. 교란 요인 점검(반론 검증) 및 한계

결과가 깔끔할수록 *"다른 요인 때문은 아닌가?"*를 반드시 확인해야 합니다. 두 가지 핵심 반론을 저장된 대조군 데이터로 직접 점검했습니다.

### 5.1 반론 1: "`frog` 클래스 noise 편향 때문에 우연히 뒤집힌 것 아닌가?"
- [tables/part_b_road_by_class.csv](tables/part_b_road_by_class.csv)를 보면 `NLI (σ = 0.1)`에서 `frog` 클래스 정답률이 `0.94~0.97`로 높습니다(ResNet-18이 큰 가우시안 noise 입력을 `frog`로 예측하는 편향).
- **검증 결과 (`frog` 제외 9개 클래스 평균)**: `frog`를 빼고 9개 클래스만 계산해도 `NLI (σ = 0.01)`은 `Grad-CAM 0.4402 < IG 0.4994` (`−0.0592`), `NLI (σ = 0.1)`은 **`IG 0.3063 < Grad-CAM 0.3156` (`+0.0093`)**로 역전 폭이 10클래스 전체(`+0.0059`)보다 오히려 **1.6배 더 선명**합니다 **(확인됨)**.

### 5.2 반론 2: "`IG`가 `σ = 0.1`에서 더 떨어진 건 `NLI` 복원 때문이 아니라, 흩어진 마스크에 noise를 뿌리는 것 자체가 원래 더 치명적이어서 아닌가?"
- 이를 가리기 위해 `NLI` 이웃 복원이 전혀 없는 **`mean_fill` → `mean_fill_s0.1`**(평균색 채움에 `σ = 0.1` noise만 추가)과 **`NLI (σ = 0.01)` → `NLI (σ = 0.1)`**을 비교했습니다 (`frog` 제외 9개 클래스, 논문 눈금 `k = 10~90` 기준) **(확인됨: [tables/part_b_road_by_class.csv](tables/part_b_road_by_class.csv))**.
  - **순수 noise만 추가 (`mean_fill` → `mean_fill_s0.1`)**: `Grad-CAM` `−0.0737`, `IG` `−0.0889` → `IG`의 추가 하락분은 **`+0.0152` (1.5%p)**.
  - **`NLI`에서 `σ` 증가 (`nli_s0.01` → `nli_s0.1`)**: `Grad-CAM` `−0.1246`, `IG` `−0.1931` → `IG`의 추가 하락분은 **`+0.0685` (6.9%p, 순수 noise 효과의 4.5배!)**.
- **결론**: 흩어진 마스크에 대한 순수 noise 교란 효과(`1.5%p`)도 일부 존재하지만, `NLI`에서 관찰된 `IG`의 상대적 급락(`6.9%p`)은 대부분 **`σ = 0.01`에 쌓여 있던 `NLI` 복원 신호가 `σ = 0.1`에서 덮이면서 나타난 효과**입니다 **(해석)**.

### 5.3 OOD 대조군 주의 및 결론 범위
- `mean_fill` (`random = 0.3442`)과 `NLI (σ = 0.3)` (`random = 0.2836`)에서는 `random`이 4개 method보다 더 낮아집니다 **(확인됨)**. 이는 흩어진 픽셀에 평균값이나 과도한 noise를 넣을 때 생기는 분포 외(OOD) 경계 교란 때문이므로, `mean_fill`이나 `σ = 0.3`을 정답 기준(`ground truth`)으로 쓰지 않습니다.
- 자연 이미지에서는 정확한 `counterfactual imputation`을 정의할 수 없으므로 "`σ = 0.1` 순위가 절대 정답"이라고 단정하지 않습니다. 본 검증이 증명하는 바는 **(1) watermark 없이도 `NLI`의 삭제 기하·저주파 복원 편향이 그대로 존재하며(Part A), (2) 그 때문에 실제 자연 이미지 평가에서도 `σ`를 작게 두면(`0.01`) 이웃 복원 편향, 키우면(`0.1` 이상) noise 교란이 개입해 `σ = 0.01`과 `σ = 0.1` 선택만으로 `Grad-CAM`과 `IG`의 순위가 뒤집힌다(Part B)**는 점입니다.

---

## 6. 다시 만들기

모아나 계산 노드에서 테이블 생성 (~10분):
```bash
srun --account=ugrad_advisor_x --partition=debug_ugrad_advisor_x --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=01:00:00 \
  /data/woghd813/roadleak-cu126-test/.venv/bin/python -u scripts/natural_image_nli_check.py \
    --data-dir /data/woghd813/datasets/cifar10 \
    --checkpoints /data/mouseku/roadleak-storage/run-002/checkpoints \
    --out-dir reports/natural-image-nli/tables
```

로컬에서 그림 3장 재생성 (~5초):
```bash
python reports/natural-image-nli/scripts/make_figures.py
```
