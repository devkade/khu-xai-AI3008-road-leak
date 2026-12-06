# α 비교 표 (reports/watermark-layout/scripts/summarize_layouts.py --set alpha가 만듦)

## 1. gate (검증 사진, 기준 ≥ 0.8; negative control ≤ 0.05)

| 조건 | main 모델 수 | main gate 최소 | main gate 최대 | negative control gate 최대 | 결과 |
|---|---|---|---|---|---|
| α 0.5 (주 조건) | 12 | 1.000 | 1.000 | 0.019 | 통과 |
| α 0.3 | 12 | 0.996 | 1.000 | 0.014 | 통과 |
| α 0.1 | 4 | 0.996 | 0.998 | 0.002 | 통과 |

Step 2 (모델 없는 사전 확인): watermark 칸부터 지우는 ranking(shortcut-first)에서 exposure인 k(leaked part ÷ noise ≥ 1)의 개수입니다. 10개 이상이어야 기준 충족입니다.

| 조건 | shortcut-first 노출 k 개수 | 기준 (≥10) |
|---|---|---|
| α 0.1 | 14 | 충족 |

gate 사전 실행(조건마다 파일럿 1개 + main 2개를 먼저 학습, 기준 ≥ 0.8):

| 조건 | 파일럿(seed 201) | main seed 0 | main seed 1 | 결과 |
|---|---|---|---|---|
| α 0.1 | 0.998 | 0.998 | 0.996 | 통과 |

## 2. 누출 효과: 정답 확률 변화 (response = actual imputation(scale 1) − counterfactual imputation, main 모델·summary range에서 그 method가 exposure인 k, 95% 구간)

| 조건 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| α 0.5 (주 조건) | +0.595 [+0.537, +0.652] | +0.660 [+0.600, +0.714] | +0.464 [+0.414, +0.508] | +0.138 [+0.097, +0.180] |
| α 0.3 | +0.529 [+0.457, +0.595] | +0.379 [+0.345, +0.416] | +0.501 [+0.462, +0.546] | +0.366 [+0.300, +0.433] |
| α 0.1 | +0.457 [+0.406, +0.511] | +0.052 [+0.046, +0.059] | +0.383 [+0.361, +0.409] | +0.417 [+0.393, +0.440] |

### Grad-CAM − Integrated Gradients (response 차이, 95% 구간)

| 조건 | GC − IG | 95% 구간 | 해석 |
|---|---|---|---|
| α 0.5 (주 조건) | +0.196 | [+0.111, +0.276] | GC가 더 큼 |
| α 0.3 | -0.123 | [-0.180, -0.065] | IG가 더 큼 |
| α 0.1 | -0.331 | [-0.352, -0.311] | IG가 더 큼 |

### 번짐의 크기: leaked part / noise (scale 1, summary range 평균) 와 지운 watermark 비율(coverage)

leaked part 크기 = 지운 칸으로 번져 들어온 shortcut 성분의 크기를 noise 크기로 나눈 값. coverage = 지운 칸이 watermark 144칸 중 덮은 비율.

| 조건 | GB leak/noise | GB coverage | GC leak/noise | GC coverage | IG leak/noise | IG coverage | Sal leak/noise | Sal coverage |
|---|---|---|---|---|---|---|---|---|
| α 0.5 (주 조건) | 18.58 | 0.59 | 23.08 | 0.54 | 15.28 | 0.29 | 9.31 | 0.12 |
| α 0.3 | 9.09 | 0.56 | 12.49 | 0.59 | 9.50 | 0.34 | 8.39 | 0.27 |
| α 0.1 | 2.91 | 0.32 | 3.20 | 0.29 | 3.20 | 0.28 | 3.40 | 0.31 |

### scale 0.5 response (95% 구간 없이 추정값만)

| 조건 | GB scale 0.5 | GC scale 0.5 | IG scale 0.5 | Sal scale 0.5 |
|---|---|---|---|---|
| α 0.5 (주 조건) | +0.184 | +0.409 | +0.342 | +0.109 |
| α 0.3 | +0.140 | +0.224 | +0.289 | +0.219 |
| α 0.1 | +0.122 | +0.028 | +0.151 | +0.174 |

## 3. ROAD 정답률 (main, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | 채움 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency | 순서(좋은 것부터) |
|---|---|---|---|---|---|---|
| α 0.5 (주 조건) | counterfactual (누출 없음) | 0.150 | 0.345 | 0.549 | 0.880 | GB < GC < IG < Sal |
| α 0.5 (주 조건) | actual (기존 ROAD) | 0.768 | 0.995 | 0.997 | 0.999 | GB < GC < IG < Sal |
| α 0.3 | counterfactual (누출 없음) | 0.089 | 0.542 | 0.464 | 0.627 | GB < IG < GC < Sal |
| α 0.3 | actual (기존 ROAD) | 0.665 | 0.919 | 0.962 | 0.978 | GB < GC < IG < Sal |
| α 0.1 | counterfactual (누출 없음) | 0.145 | 0.874 | 0.342 | 0.318 | GB < Sal < IG < GC |
| α 0.1 | actual (기존 ROAD) | 0.637 | 0.920 | 0.748 | 0.760 | GB < IG < Sal < GC |

## 4. 순위 뒤집힘

order margin = (기존 ROAD 점수 차이) × (counterfactual 순서의 부호). 0보다 작으면 뒤집힘. 순서가 확실한 쌍만 셈. 뒤집힘 = Holm(6쌍) 통과 + 95% 상한 < 0 (판정 2·1행과 같은 규칙).

| 조건 | 눈금 | 순서가 확실한 쌍 | 뒤집힌 쌍 | 뒤집힌 쌍의 order margin (95% 구간) |
|---|---|---|---|---|
| α 0.5 (주 조건) | 평균 범위 k 3~18 | 6 | 0 | - |
| α 0.5 (주 조건) | 논문 눈금 k 10·20·30·40·50·70·90 | 6 | 0 | - |
| α 0.3 | 평균 범위 k 5~20 | 5 | 1 | GC – IG -0.043 [-0.057, -0.031] |
| α 0.3 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |
| α 0.1 | 평균 범위 k 2~15 | 5 | 0 | - |
| α 0.1 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |

### Grad-CAM vs Integrated Gradients 쌍 (평균 범위, 점추정)

ROAD 정답률은 낮을수록 좋습니다. GC − IG가 음수면 GC가 더 좋다는 뜻입니다. 순서가 확실한 쌍이 아니면 뒤집힘으로 세지 않습니다.

| 조건 | counterfactual GC − IG | 기존 ROAD GC − IG | 순서가 확실한 쌍인가 | 두 채움의 순서가 반대인가 |
|---|---|---|---|---|
| α 0.5 (주 조건) | -0.204 | -0.002 | 예 | 아니오 |
| α 0.3 | +0.078 | -0.043 | 예 | 예 |
| α 0.1 | +0.532 | +0.172 | 예 | 아니오 |

### 판정표 (docs/experiment.md 4절)

| 조건 | 판정 행 | 이유 |
|---|---|---|
| α 0.5 (주 조건) | 4행 | at least one method's response is above zero with Holm, and no order-certain pair reversed |
| α 0.3 | 2행 | 1 order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); the controls do not behave as predicted, so the cause is not attributed |
| α 0.1 | 4행 | at least one method's response is above zero with Holm, and no order-certain pair reversed |

## 5. 정답이 있는 사다리 (T3): 지름길을 더 지운 ranking이 점수가 더 나쁘게 나오는가

사다리 5단(ladder_100 > 75 > 50 > 25 > chance)은 지운 watermark 칸이 위 단계가 아래 단계를 포함하도록 만든 ranking입니다. 위 단계가 더 나쁜 점수를 받으면 위반입니다. 쌍의 차이 = 위 단계 점수 − 아래 단계 점수(기존 ROAD). 음수여야 정상입니다.

| 조건 | 눈금 | 위반 쌍 | 둔감 쌍 | 보존 | 판정 |
|---|---|---|---|---|---|
| α 0.3 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| α 0.3 | 논문 눈금 | - | - | 예 | 보존 |
| α 0.1 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| α 0.1 | 논문 눈금 | - | - | 예 | 보존 |

### 사다리 쌍 차이 (기존 ROAD, main, 95% 구간, 음수가 정상)

| 조건 | 눈금 | 100–75 | 75–50 | 50–25 | 25–chance |
|---|---|---|---|---|---|
| α 0.3 | 평균 범위 | -0.259 [-0.265, -0.254] | -0.232 [-0.248, -0.217] | -0.012 [-0.017, -0.007] | -0.003 [-0.005, -0.001] |
| α 0.3 | 논문 눈금 | -0.006 [-0.010, -0.003] | -0.131 [-0.136, -0.125] | -0.300 [-0.330, -0.269] | -0.061 [-0.072, -0.051] |
| α 0.1 | 평균 범위 | -0.178 [-0.186, -0.169] | -0.060 [-0.073, -0.047] | -0.003 [-0.005, -0.001] | -0.017 [-0.023, -0.012] |
| α 0.1 | 논문 눈금 | -0.021 [-0.029, -0.014] | -0.081 [-0.092, -0.070] | -0.179 [-0.200, -0.158] | -0.029 [-0.036, -0.021] |
