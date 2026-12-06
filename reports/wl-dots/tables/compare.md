# 워터마크 배치 실험: 표 (reports/watermark-layout/scripts/summarize_layouts.py가 만듦)

## 1. gate (검증 사진, 기준 ≥ 0.8; negative control ≤ 0.05)

| 배치 | main 모델 수 | main gate 최소 | main gate 최대 | negative control gate 최대 | 결과 |
|---|---|---|---|---|---|
| 기준 12×12 | 12 | 0.996 | 1.000 | 0.014 | 통과 |
| 다. 1×1 ×144 | 4 | 0.998 | 1.000 | 0.027 | 통과 |

Step 2 (모델 없는 사전 확인): watermark 칸부터 지우는 ranking(shortcut-first)에서 exposure인 k(leaked part ÷ noise ≥ 1)의 개수입니다. 10개 이상이어야 기준 충족입니다.

| 배치 | shortcut-first 노출 k 개수 | 기준 (≥10) |
|---|---|---|
| 다. 1×1 ×144 | 1 | **미달** (면제하고 진행) |

gate 사전 실행(조건마다 파일럿 1개 + main 2개를 먼저 학습, 기준 ≥ 0.8):

| 배치 | 파일럿(seed 201) | main seed 0 | main seed 1 | 결과 |
|---|---|---|---|---|
| 다. 1×1 ×144 | 0.996 | 1.000 | 1.000 | 통과 |

## 2. 누출 효과: 정답 확률 변화 (response = actual imputation(scale 1) − counterfactual imputation, main 모델·summary range에서 그 method가 exposure인 k, 95% 구간)

| 배치 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| 기준 12×12 | +0.529 [+0.457, +0.595] | +0.379 [+0.345, +0.416] | +0.501 [+0.462, +0.546] | +0.366 [+0.300, +0.433] |
| 다. 1×1 ×144 | +0.012 [+0.005, +0.018] | +0.000 [-0.004, +0.004] | +0.029 [+0.025, +0.032] | +0.050 [+0.035, +0.062] |

### Grad-CAM − Integrated Gradients (response 차이, 95% 구간)

| 배치 | GC − IG | 95% 구간 | 해석 |
|---|---|---|---|
| 기준 12×12 | -0.123 | [-0.180, -0.065] | IG가 더 큼 |
| 다. 1×1 ×144 | -0.028 | [-0.032, -0.024] | IG가 더 큼 |

### 번짐의 크기: leaked part / noise (scale 1, summary range 평균) 와 지운 watermark 비율(coverage)

leaked part 크기 = 지운 칸으로 번져 들어온 shortcut 성분의 크기를 noise 크기로 나눈 값. coverage = 지운 칸이 watermark 144칸 중 덮은 비율.

| 배치 | GB leak/noise | GB coverage | GC leak/noise | GC coverage | IG leak/noise | IG coverage | Sal leak/noise | Sal coverage |
|---|---|---|---|---|---|---|---|---|
| 기준 12×12 | 9.09 | 0.56 | 12.49 | 0.59 | 9.50 | 0.34 | 8.39 | 0.27 |
| 다. 1×1 ×144 | 1.58 | 0.50 | 2.27 | 0.15 | 3.80 | 0.21 | 2.62 | 0.26 |

### scale 0.5 response (95% 구간 없이 추정값만)

| 배치 | GB scale 0.5 | GC scale 0.5 | IG scale 0.5 | Sal scale 0.5 |
|---|---|---|---|---|
| 기준 12×12 | +0.140 | +0.224 | +0.289 | +0.219 |
| 다. 1×1 ×144 | +0.005 | +0.000 | +0.010 | +0.021 |

## 3. ROAD 정답률 (main, summary range 평균; 낮을수록 그 method가 좋음)

| 배치 | 채움 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency | 순서(좋은 것부터) |
|---|---|---|---|---|---|---|
| 기준 12×12 | counterfactual (누출 없음) | 0.089 | 0.542 | 0.464 | 0.627 | GB < IG < GC < Sal |
| 기준 12×12 | actual (기존 ROAD) | 0.665 | 0.919 | 0.962 | 0.978 | GB < GC < IG < Sal |
| 다. 1×1 ×144 | counterfactual (누출 없음) | 0.094 | 0.940 | 0.483 | 0.378 | GB < Sal < IG < GC |
| 다. 1×1 ×144 | actual (기존 ROAD) | 0.106 | 0.941 | 0.512 | 0.431 | GB < Sal < IG < GC |

## 4. 순위 뒤집힘

order margin = (기존 ROAD 점수 차이) × (counterfactual 순서의 부호). 0보다 작으면 뒤집힘. 순서가 확실한 쌍만 셈. 뒤집힘 = Holm(6쌍) 통과 + 95% 상한 < 0 (판정 2·1행과 같은 규칙).

| 배치 | 눈금 | 순서가 확실한 쌍 | 뒤집힌 쌍 | 뒤집힌 쌍의 order margin (95% 구간) |
|---|---|---|---|---|
| 기준 12×12 | 평균 범위 k 5~20 | 5 | 1 | GC – IG -0.043 [-0.057, -0.031] |
| 기준 12×12 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |
| 다. 1×1 ×144 | 평균 범위 k 4~35 | 6 | 0 | - |
| 다. 1×1 ×144 | 논문 눈금 k 10·20·30·40·50·70·90 | 6 | 0 | - |

### Grad-CAM vs Integrated Gradients 쌍 (평균 범위, 점추정)

ROAD 정답률은 낮을수록 좋습니다. GC − IG가 음수면 GC가 더 좋다는 뜻입니다. 순서가 확실한 쌍이 아니면 뒤집힘으로 세지 않습니다.

| 배치 | counterfactual GC − IG | 기존 ROAD GC − IG | 순서가 확실한 쌍인가 | 두 채움의 순서가 반대인가 |
|---|---|---|---|---|
| 기준 12×12 | +0.078 | -0.043 | 예 | 예 |
| 다. 1×1 ×144 | +0.457 | +0.429 | 예 | 아니오 |

### 판정표 (docs/experiment.md 4절)

| 배치 | 판정 행 | 이유 |
|---|---|---|
| 기준 12×12 | 2행 | 1 order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); the controls do not behave as predicted, so the cause is not attributed |
| 다. 1×1 ×144 | 4행 | at least one method's response is above zero with Holm, and no order-certain pair reversed |

## 5. 정답이 있는 사다리 (T3): 지름길을 더 지운 ranking이 점수가 더 나쁘게 나오는가

사다리 5단(ladder_100 > 75 > 50 > 25 > chance)은 지운 watermark 칸이 위 단계가 아래 단계를 포함하도록 만든 ranking입니다. 위 단계가 더 나쁜 점수를 받으면 위반입니다. 쌍의 차이 = 위 단계 점수 − 아래 단계 점수(기존 ROAD). 음수여야 정상입니다.

| 배치 | 눈금 | 위반 쌍 | 둔감 쌍 | 보존 | 판정 |
|---|---|---|---|---|---|
| 기준 12×12 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| 기준 12×12 | 논문 눈금 | - | - | 예 | 보존 |
| 다. 1×1 ×144 | 평균 범위 | - | - | 예 | 보존 |
| 다. 1×1 ×144 | 논문 눈금 | - | - | 예 | 보존 |

### 사다리 쌍 차이 (기존 ROAD, main, 95% 구간, 음수가 정상)

| 배치 | 눈금 | 100–75 | 75–50 | 50–25 | 25–chance |
|---|---|---|---|---|---|
| 기준 12×12 | 평균 범위 | -0.259 [-0.265, -0.254] | -0.232 [-0.248, -0.217] | -0.012 [-0.017, -0.007] | -0.003 [-0.005, -0.001] |
| 기준 12×12 | 논문 눈금 | -0.006 [-0.010, -0.003] | -0.131 [-0.136, -0.125] | -0.300 [-0.330, -0.269] | -0.061 [-0.072, -0.051] |
| 다. 1×1 ×144 | 평균 범위 | -0.090 [-0.094, -0.086] | -0.164 [-0.172, -0.152] | -0.462 [-0.478, -0.438] | -0.153 [-0.207, -0.117] |
| 다. 1×1 ×144 | 논문 눈금 | -0.058 [-0.080, -0.034] | -0.076 [-0.102, -0.055] | -0.199 [-0.218, -0.173] | -0.257 [-0.278, -0.235] |
