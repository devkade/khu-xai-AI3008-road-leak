# wl-grid 결과: 나. 3×3 조각 16개(4×4 격자)

**한 줄 요약.** gate 통과(main 4개, 0.998~1.000), response(scale 1) Guided Backprop +0.037, Grad-CAM +0.006, IG +0.295, Saliency +0.281, 평균 범위 k 12~35에서 판정 0행, 순서가 확실한 쌍 5개 중 뒤집힌 쌍 0개, 논문 눈금에서 뒤집힌 쌍 0개, 정답 사다리 위반 0쌍.

- 조건: 시작 위치 2·10·18·26의 4×4 격자에 3×3 조각 16개(조각 하나가 Grad-CAM 8×8 칸 하나 안에 들어감). 144픽셀, 자홍, α 0.3, pc=100%. 그 밖의 설정은 본 실험과 같고 main 모델은 4개(seed 0~3)입니다. negative control model 4개와 무워터마크 파일럿은 shortcut 없이 학습하므로 ext-alpha03의 것을 재사용했습니다.
- 종합 보고서: [reports/watermark-layout](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/exp/watermark-layout/reports/watermark-layout) (`exp/watermark-layout` 브랜치).
- 아래 숫자는 모두 `tables/compare.md`(`exp/watermark-layout`의 `reports/watermark-layout/tables/`에 있는 이 run과 비교 run의 JSON에서 `scripts/summarize_layouts.py`가 만듦)와 `tables/summary.md`(이 브랜치의 `scripts/summarize.py`가 `out/wl-grid/`에서 만듦)에서 옮겼습니다.
- 결론의 범위는 이 조건(pc=100%, σ 0.01, 평가 사진 1000장, main 모델 4개)입니다.

![layouts](figures/0_layouts.png)

## 표: 기준 12×12 (α 0.3, ext-alpha03)와 나란히

### 1. gate (검증 사진, 기준 ≥ 0.8; negative control ≤ 0.05)

| 배치 | main 모델 수 | main gate 최소 | main gate 최대 | negative control gate 최대 | 결과 |
|---|---|---|---|---|---|
| 기준 12×12 | 12 | 0.996 | 1.000 | 0.014 | 통과 |
| 나. 3×3 ×16 | 4 | 0.998 | 1.000 | 0.010 | 통과 |

Step 2 (모델 없는 사전 확인): watermark 칸부터 지우는 ranking(shortcut-first)에서 exposure인 k(leaked part ÷ noise ≥ 1)의 개수입니다. 10개 이상이어야 기준 충족입니다.

| 배치 | shortcut-first 노출 k 개수 | 기준 (≥10) |
|---|---|---|
| 나. 3×3 ×16 | 12 | 충족 |

gate 사전 실행(조건마다 파일럿 1개 + main 2개를 먼저 학습, 기준 ≥ 0.8):

| 배치 | 파일럿(seed 201) | main seed 0 | main seed 1 | 결과 |
|---|---|---|---|---|
| 나. 3×3 ×16 | 1.000 | 1.000 | 0.998 | 통과 |

### 2. 누출 효과: 정답 확률 변화 (response = actual imputation(scale 1) − counterfactual imputation, main 모델·summary range에서 그 method가 exposure인 k, 95% 구간)

| 배치 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| 기준 12×12 | +0.529 [+0.457, +0.595] | +0.379 [+0.345, +0.416] | +0.501 [+0.462, +0.546] | +0.366 [+0.300, +0.433] |
| 나. 3×3 ×16 | +0.037 [+0.023, +0.052] | +0.006 [+0.004, +0.008] | +0.295 [+0.249, +0.350] | +0.281 [+0.262, +0.299] |

#### Grad-CAM − Integrated Gradients (response 차이, 95% 구간)

| 배치 | GC − IG | 95% 구간 | 해석 |
|---|---|---|---|
| 기준 12×12 | -0.123 | [-0.180, -0.065] | IG가 더 큼 |
| 나. 3×3 ×16 | -0.293 | [-0.345, -0.251] | IG가 더 큼 |

#### 번짐의 크기: leaked part / noise (scale 1, summary range 평균) 와 지운 watermark 비율(coverage)

leaked part 크기 = 지운 칸으로 번져 들어온 shortcut 성분의 크기를 noise 크기로 나눈 값. coverage = 지운 칸이 watermark 144칸 중 덮은 비율.

| 배치 | GB leak/noise | GB coverage | GC leak/noise | GC coverage | IG leak/noise | IG coverage | Sal leak/noise | Sal coverage |
|---|---|---|---|---|---|---|---|---|
| 기준 12×12 | 9.09 | 0.56 | 12.49 | 0.59 | 9.50 | 0.34 | 8.39 | 0.27 |
| 나. 3×3 ×16 | 2.62 | 0.87 | 1.18 | 0.22 | 5.08 | 0.35 | 4.54 | 0.32 |

#### scale 0.5 response (95% 구간 없이 추정값만)

| 배치 | GB scale 0.5 | GC scale 0.5 | IG scale 0.5 | Sal scale 0.5 |
|---|---|---|---|---|
| 기준 12×12 | +0.140 | +0.224 | +0.289 | +0.219 |
| 나. 3×3 ×16 | +0.007 | +0.003 | +0.170 | +0.172 |

### 3. ROAD 정답률 (main, summary range 평균; 낮을수록 그 method가 좋음)

| 배치 | 채움 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency | 순서(좋은 것부터) |
|---|---|---|---|---|---|---|
| 기준 12×12 | counterfactual (누출 없음) | 0.089 | 0.542 | 0.464 | 0.627 | GB < IG < GC < Sal |
| 기준 12×12 | actual (기존 ROAD) | 0.665 | 0.919 | 0.962 | 0.978 | GB < GC < IG < Sal |
| 나. 3×3 ×16 | counterfactual (누출 없음) | 0.001 | 0.990 | 0.655 | 0.704 | GB < IG < Sal < GC |
| 나. 3×3 ×16 | actual (기존 ROAD) | 0.034 | 0.993 | 0.935 | 0.962 | GB < IG < Sal < GC |

### 4. 순위 뒤집힘

order margin = (기존 ROAD 점수 차이) × (counterfactual 순서의 부호). 0보다 작으면 뒤집힘. 순서가 확실한 쌍만 셈. 뒤집힘 = Holm(6쌍) 통과 + 95% 상한 < 0 (판정 2·1행과 같은 규칙).

| 배치 | 눈금 | 순서가 확실한 쌍 | 뒤집힌 쌍 | 뒤집힌 쌍의 order margin (95% 구간) |
|---|---|---|---|---|
| 기준 12×12 | 평균 범위 k 5~20 | 5 | 1 | GC – IG -0.043 [-0.057, -0.031] |
| 기준 12×12 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |
| 나. 3×3 ×16 | 평균 범위 k 12~35 | 5 | 0 | - |
| 나. 3×3 ×16 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |

#### Grad-CAM vs Integrated Gradients 쌍 (평균 범위, 점추정)

ROAD 정답률은 낮을수록 좋습니다. GC − IG가 음수면 GC가 더 좋다는 뜻입니다. 순서가 확실한 쌍이 아니면 뒤집힘으로 세지 않습니다.

| 배치 | counterfactual GC − IG | 기존 ROAD GC − IG | 순서가 확실한 쌍인가 | 두 채움의 순서가 반대인가 |
|---|---|---|---|---|
| 기준 12×12 | +0.078 | -0.043 | 예 | 예 |
| 나. 3×3 ×16 | +0.335 | +0.058 | 예 | 아니오 |

#### 판정표 (docs/experiment.md 4절)

| 배치 | 판정 행 | 이유 |
|---|---|---|
| 기준 12×12 | 2행 | 1 order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); the controls do not behave as predicted, so the cause is not attributed |
| 나. 3×3 ×16 | 0행 | 5 order-certain pairs, fewer than N=6 |

### 5. 정답이 있는 사다리 (T3): 지름길을 더 지운 ranking이 점수가 더 나쁘게 나오는가

사다리 5단(ladder_100 > 75 > 50 > 25 > chance)은 지운 watermark 칸이 위 단계가 아래 단계를 포함하도록 만든 ranking입니다. 위 단계가 더 나쁜 점수를 받으면 위반입니다. 쌍의 차이 = 위 단계 점수 − 아래 단계 점수(기존 ROAD). 음수여야 정상입니다.

| 배치 | 눈금 | 위반 쌍 | 둔감 쌍 | 보존 | 판정 |
|---|---|---|---|---|---|
| 기준 12×12 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| 기준 12×12 | 논문 눈금 | - | - | 예 | 보존 |
| 나. 3×3 ×16 | 평균 범위 | - | - | 예 | 보존 |
| 나. 3×3 ×16 | 논문 눈금 | - | - | 예 | 보존 |

#### 사다리 쌍 차이 (기존 ROAD, main, 95% 구간, 음수가 정상)

| 배치 | 눈금 | 100–75 | 75–50 | 50–25 | 25–chance |
|---|---|---|---|---|---|
| 기준 12×12 | 평균 범위 | -0.259 [-0.265, -0.254] | -0.232 [-0.248, -0.217] | -0.012 [-0.017, -0.007] | -0.003 [-0.005, -0.001] |
| 기준 12×12 | 논문 눈금 | -0.006 [-0.010, -0.003] | -0.131 [-0.136, -0.125] | -0.300 [-0.330, -0.269] | -0.061 [-0.072, -0.051] |
| 나. 3×3 ×16 | 평균 범위 | -0.096 [-0.104, -0.088] | -0.323 [-0.330, -0.315] | -0.551 [-0.559, -0.544] | -0.028 [-0.038, -0.017] |
| 나. 3×3 ×16 | 논문 눈금 | -0.066 [-0.074, -0.059] | -0.077 [-0.085, -0.069] | -0.259 [-0.268, -0.251] | -0.304 [-0.318, -0.289] |

## 그림 (`scripts/make_figures.py`가 `out/wl-grid/`에서 만듦)

![curves by fill](figures/1_curves_by_fill.png)

ROAD 정답률을 k에 대해 그린 것(fill마다 한 선). 빨간 실선(기존 ROAD)과 검은 선(counterfactual) 사이가 leaked part의 효과입니다.

![scores](figures/2_scores.png)

![responses](figures/3_responses.png)

![order margins](figures/4_order_margins.png)

![example fills](figures/5_example_fills.png)

예시 채움은 delta-lock 뒤 이 run의 Step 7 코드로 만든 것이고 모델에 들어가지 않습니다.

## 한계

- main 모델 4개라 모델 사이 변동이 거칠게만 잡힙니다. 기준 12×12와 α 0.5 주 조건은 12개입니다.
- 비교 run마다 평균 범위(summary range)가 달라서 response 차이에는 k 범위 차이도 섞입니다.
- delta-lock 태그는 Moana의 로컬 bare 저장소에만 있고 GitHub에는 올리지 않았습니다(`exp/watermark-layout`과 `run/*` 브랜치만 push).

