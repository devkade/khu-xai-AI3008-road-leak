# ext-alpha01 결과: α 0.1

**한 줄 요약.** gate 통과(main 4개, 0.996~0.998), response(scale 1) Guided Backprop +0.457, Grad-CAM +0.052, IG +0.383, Saliency +0.417, 평균 범위 k 2~15에서 판정 4행, 순서가 확실한 쌍 5개 중 뒤집힌 쌍 0개, 논문 눈금에서 뒤집힌 쌍 0개, 정답 사다리 위반 0쌍.

- 조건: 12×12 한 덩어리, 오른쪽 아래, 단색 자홍, pc=100%, α 0.1. 그 밖의 설정은 본 실험과 같고 main 모델은 4개(seed 0~3)입니다. negative control model 4개와 무워터마크 파일럿은 shortcut 없이 학습하므로 ext-alpha03의 것을 재사용했습니다.
- 이 run은 12×12 한 덩어리의 α만 바꾼 것입니다. 배치 실험의 종합 보고서: [reports/watermark-layout](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/exp/watermark-layout/reports/watermark-layout) (`exp/watermark-layout`).
- 아래 숫자는 모두 `tables/compare.md`(`exp/watermark-layout`의 `reports/watermark-layout/tables/`에 있는 이 run과 비교 run의 JSON에서 `scripts/summarize_layouts.py`가 만듦)와 `tables/summary.md`(이 브랜치의 `scripts/summarize.py`가 `out/ext-alpha01/`에서 만듦)에서 옮겼습니다.
- 결론의 범위는 이 조건(pc=100%, σ 0.01, 평가 사진 1000장, main 모델 4개)입니다.

## 그림: 이 run을 다른 조건과 나란히 (`scripts/visual_summary.py`가 `exp/watermark-layout`의 표 JSON에서 만듦)

![0_summary](figures/overview/0_summary.png)

읽는 법: 한 줄이 한 조건입니다. 칸이 진할수록 ROAD의 채움이 shortcut을 더 되살렸다는 뜻이고, 옅으면 되살리지 않았습니다. 뒤집힌 쌍 칸이 빨가면 순위가 뒤집힌 조건입니다.

![11_examples_alpha](figures/overview/11_examples_alpha.png)

읽는 법: 왼쪽부터 원본, shortcut을 입힌 사진, 설명 방법이 지운 칸(검정), 그 칸을 NLI로 채운 결과 두 가지(counterfactual = 누출 없음, actual = 기존 ROAD)입니다. α가 작을수록 입힌 색 자체가 옅습니다. α 0.3 줄은 같은 모델 가중치로 돌린 t3-alpha03 run에서 만들었습니다.

![6_trend_alpha](figures/overview/6_trend_alpha.png)

읽는 법: 왼쪽: α가 작을수록(왼쪽) 선이 0으로 내려가면 되살림이 줄어든 것입니다. 오른쪽: 0보다 아래면 IG가 Grad-CAM보다 더 되살립니다. 세로선은 95% 구간이고, 모델 수가 달라(α 0.1·0.2는 4개, 0.3·0.5는 12개) 구간 폭은 직접 비교하지 않습니다.

![12_wm_inside](figures/overview/12_wm_inside.png)

읽는 법: 높을수록 설명 방법이 지운 칸이 watermark 안에 몰려 있고, 1 − 값이 watermark 밖 픽셀의 비율입니다. 점선(무작위로 고르면 144/1024)보다 위면 watermark를 골라 지운 것입니다. main 모델 4개, 사진 1000장 평균입니다.

![7_rank_slope](figures/overview/7_rank_slope.png)

읽는 법: 선이 엇갈리면 두 채움에서 method 순위가 바뀐 것입니다. 제목의 뒤집힘은 순서가 확실한 쌍 중 Holm 보정을 통과한 것만 센 값이라, 선이 엇갈려도 0일 수 있습니다.

![9_ladder_scores](figures/overview/9_ladder_scores.png)

읽는 법: 정답이 있는 사다리입니다. 왼쪽(많이 지움)일수록 점수가 낮아야 하고, 빨간 선(기존 ROAD)이 파란 선·검은 점선(누출 없는 기준)과 벌어질수록 ROAD가 shortcut에 속은 것입니다. 선이 겹치면 누출이 없는 것입니다.

![8_verdict_grid](figures/overview/8_verdict_grid.png)

읽는 법: 초록은 문제 없음, 빨강은 미달·뒤집힘·위반, 노랑은 판정 불가·둔감, 회색은 해당 없음입니다.

## 표: α 0.5(주 조건, run-002), 0.3(ext-alpha03)과 이 시리즈의 다른 α 전부와 나란히

### 1. gate (검증 사진, 기준 ≥ 0.8; negative control ≤ 0.05)

| 조건 | main 모델 수 | main gate 최소 | main gate 최대 | negative control gate 최대 | 결과 |
|---|---|---|---|---|---|
| α 0.5 (주 조건) | 12 | 1.000 | 1.000 | 0.019 | 통과 |
| α 0.3 | 12 | 0.996 | 1.000 | 0.014 | 통과 |
| α 0.2 | 4 | 0.998 | 1.000 | 0.007 | 통과 |
| α 0.1 | 4 | 0.996 | 0.998 | 0.002 | 통과 |

Step 2 (모델 없는 사전 확인): watermark 칸부터 지우는 ranking(shortcut-first)에서 exposure인 k(leaked part ÷ noise ≥ 1)의 개수입니다. 10개 이상이어야 기준 충족입니다.

| 조건 | shortcut-first 노출 k 개수 | 기준 (≥10) |
|---|---|---|
| α 0.2 | 14 | 충족 |
| α 0.1 | 14 | 충족 |

gate 사전 실행(조건마다 파일럿 1개 + main 2개를 먼저 학습, 기준 ≥ 0.8):

| 조건 | 파일럿(seed 201) | main seed 0 | main seed 1 | 결과 |
|---|---|---|---|---|
| α 0.2 | 1.000 | 1.000 | 0.998 | 통과 |
| α 0.1 | 0.998 | 0.998 | 0.996 | 통과 |

### 2. 누출 효과: 정답 확률 변화 (response = actual imputation(scale 1) − counterfactual imputation, main 모델·summary range에서 그 method가 exposure인 k, 95% 구간)

| 조건 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| α 0.5 (주 조건) | +0.595 [+0.537, +0.652] | +0.660 [+0.600, +0.714] | +0.464 [+0.414, +0.508] | +0.138 [+0.097, +0.180] |
| α 0.3 | +0.529 [+0.457, +0.595] | +0.379 [+0.345, +0.416] | +0.501 [+0.462, +0.546] | +0.366 [+0.300, +0.433] |
| α 0.2 | +0.469 [+0.395, +0.549] | +0.185 [+0.144, +0.214] | +0.487 [+0.406, +0.558] | +0.478 [+0.380, +0.548] |
| α 0.1 | +0.457 [+0.406, +0.511] | +0.052 [+0.046, +0.059] | +0.383 [+0.361, +0.409] | +0.417 [+0.393, +0.440] |

#### Grad-CAM − Integrated Gradients (response 차이, 95% 구간)

| 조건 | GC − IG | 95% 구간 | 해석 |
|---|---|---|---|
| α 0.5 (주 조건) | +0.196 | [+0.111, +0.276] | GC가 더 큼 |
| α 0.3 | -0.123 | [-0.180, -0.065] | IG가 더 큼 |
| α 0.2 | -0.302 | [-0.364, -0.195] | IG가 더 큼 |
| α 0.1 | -0.331 | [-0.352, -0.311] | IG가 더 큼 |

#### 번짐의 크기: leaked part / noise (scale 1, summary range 평균) 와 지운 watermark 비율(coverage)

leaked part 크기 = 지운 칸으로 번져 들어온 shortcut 성분의 크기를 noise 크기로 나눈 값. coverage = 지운 칸이 watermark 144칸 중 덮은 비율.

| 조건 | GB leak/noise | GB coverage | GC leak/noise | GC coverage | IG leak/noise | IG coverage | Sal leak/noise | Sal coverage |
|---|---|---|---|---|---|---|---|---|
| α 0.5 (주 조건) | 18.58 | 0.59 | 23.08 | 0.54 | 15.28 | 0.29 | 9.31 | 0.12 |
| α 0.3 | 9.09 | 0.56 | 12.49 | 0.59 | 9.50 | 0.34 | 8.39 | 0.27 |
| α 0.2 | 5.50 | 0.43 | 6.95 | 0.47 | 6.16 | 0.32 | 6.22 | 0.33 |
| α 0.1 | 2.91 | 0.32 | 3.20 | 0.29 | 3.20 | 0.28 | 3.40 | 0.31 |

#### scale 0.5 response (95% 구간 없이 추정값만)

| 조건 | GB scale 0.5 | GC scale 0.5 | IG scale 0.5 | Sal scale 0.5 |
|---|---|---|---|---|
| α 0.5 (주 조건) | +0.184 | +0.409 | +0.342 | +0.109 |
| α 0.3 | +0.140 | +0.224 | +0.289 | +0.219 |
| α 0.2 | +0.118 | +0.101 | +0.210 | +0.222 |
| α 0.1 | +0.122 | +0.028 | +0.151 | +0.174 |

### 3. ROAD 정답률 (main, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | 채움 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency | 순서(좋은 것부터) |
|---|---|---|---|---|---|---|
| α 0.5 (주 조건) | counterfactual (누출 없음) | 0.150 | 0.345 | 0.549 | 0.880 | GB < GC < IG < Sal |
| α 0.5 (주 조건) | actual (기존 ROAD) | 0.768 | 0.995 | 0.997 | 0.999 | GB < GC < IG < Sal |
| α 0.3 | counterfactual (누출 없음) | 0.089 | 0.542 | 0.464 | 0.627 | GB < IG < GC < Sal |
| α 0.3 | actual (기존 ROAD) | 0.665 | 0.919 | 0.962 | 0.978 | GB < GC < IG < Sal |
| α 0.2 | counterfactual (누출 없음) | 0.085 | 0.642 | 0.349 | 0.395 | GB < IG < Sal < GC |
| α 0.2 | actual (기존 ROAD) | 0.596 | 0.826 | 0.857 | 0.885 | GB < GC < IG < Sal |
| α 0.1 | counterfactual (누출 없음) | 0.145 | 0.874 | 0.342 | 0.318 | GB < Sal < IG < GC |
| α 0.1 | actual (기존 ROAD) | 0.637 | 0.920 | 0.748 | 0.760 | GB < IG < Sal < GC |

### 4. 순위 뒤집힘

order margin = (기존 ROAD 점수 차이) × (counterfactual 순서의 부호). 0보다 작으면 뒤집힘. 순서가 확실한 쌍만 셈. 뒤집힘 = Holm(6쌍) 통과 + 95% 상한 < 0 (판정 2·1행과 같은 규칙).

| 조건 | 눈금 | 순서가 확실한 쌍 | 뒤집힌 쌍 | 뒤집힌 쌍의 order margin (95% 구간) |
|---|---|---|---|---|
| α 0.5 (주 조건) | 평균 범위 k 3~18 | 6 | 0 | - |
| α 0.5 (주 조건) | 논문 눈금 k 10·20·30·40·50·70·90 | 6 | 0 | - |
| α 0.3 | 평균 범위 k 5~20 | 5 | 1 | GC – IG -0.043 [-0.057, -0.031] |
| α 0.3 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |
| α 0.2 | 평균 범위 k 4~20 | 5 | 2 | GC – IG -0.031 [-0.054, -0.012]; GC – Sal -0.060 [-0.080, -0.040] |
| α 0.2 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 1 | GC – IG -0.177 [-0.233, -0.125] |
| α 0.1 | 평균 범위 k 2~15 | 5 | 0 | - |
| α 0.1 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |

#### Grad-CAM vs Integrated Gradients 쌍 (평균 범위, 점추정)

ROAD 정답률은 낮을수록 좋습니다. GC − IG가 음수면 GC가 더 좋다는 뜻입니다. 순서가 확실한 쌍이 아니면 뒤집힘으로 세지 않습니다.

| 조건 | counterfactual GC − IG | 기존 ROAD GC − IG | 순서가 확실한 쌍인가 | 두 채움의 순서가 반대인가 |
|---|---|---|---|---|
| α 0.5 (주 조건) | -0.204 | -0.002 | 예 | 아니오 |
| α 0.3 | +0.078 | -0.043 | 예 | 예 |
| α 0.2 | +0.293 | -0.031 | 예 | 예 |
| α 0.1 | +0.532 | +0.172 | 예 | 아니오 |

#### 판정표 (docs/experiment.md 4절)

| 조건 | 판정 행 | 이유 |
|---|---|---|
| α 0.5 (주 조건) | 4행 | at least one method's response is above zero with Holm, and no order-certain pair reversed |
| α 0.3 | 2행 | 1 order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); the controls do not behave as predicted, so the cause is not attributed |
| α 0.2 | 0행 | 5 order-certain pairs, fewer than N=6 |
| α 0.1 | 4행 | at least one method's response is above zero with Holm, and no order-certain pair reversed |

### 5. 정답이 있는 사다리 (T3): 지름길을 더 지운 ranking이 점수가 더 나쁘게 나오는가

사다리 5단(ladder_100 > 75 > 50 > 25 > chance)은 지운 watermark 칸이 위 단계가 아래 단계를 포함하도록 만든 ranking입니다. 위 단계가 더 나쁜 점수를 받으면 위반입니다. 쌍의 차이 = 위 단계 점수 − 아래 단계 점수(기존 ROAD). 음수여야 정상입니다.

| 조건 | 눈금 | 위반 쌍 | 둔감 쌍 | 보존 | 판정 |
|---|---|---|---|---|---|
| α 0.3 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| α 0.3 | 논문 눈금 | - | - | 예 | 보존 |
| α 0.2 | 평균 범위 | - | ladder_25–ladder_chance | 예 | 둔감+보존 |
| α 0.2 | 논문 눈금 | - | - | 예 | 보존 |
| α 0.1 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| α 0.1 | 논문 눈금 | - | - | 예 | 보존 |

#### 사다리 쌍 차이 (기존 ROAD, main, 95% 구간, 음수가 정상)

| 조건 | 눈금 | 100–75 | 75–50 | 50–25 | 25–chance |
|---|---|---|---|---|---|
| α 0.3 | 평균 범위 | -0.259 [-0.265, -0.254] | -0.232 [-0.248, -0.217] | -0.012 [-0.017, -0.007] | -0.003 [-0.005, -0.001] |
| α 0.3 | 논문 눈금 | -0.006 [-0.010, -0.003] | -0.131 [-0.136, -0.125] | -0.300 [-0.330, -0.269] | -0.061 [-0.072, -0.051] |
| α 0.2 | 평균 범위 | -0.224 [-0.236, -0.213] | -0.235 [-0.260, -0.208] | -0.024 [-0.037, -0.010] | -0.010 [-0.017, -0.004] |
| α 0.2 | 논문 눈금 | -0.015 [-0.028, -0.004] | -0.113 [-0.130, -0.097] | -0.227 [-0.272, -0.189] | -0.038 [-0.044, -0.033] |
| α 0.1 | 평균 범위 | -0.178 [-0.186, -0.169] | -0.060 [-0.073, -0.047] | -0.003 [-0.005, -0.001] | -0.017 [-0.023, -0.012] |
| α 0.1 | 논문 눈금 | -0.021 [-0.029, -0.014] | -0.081 [-0.092, -0.070] | -0.179 [-0.200, -0.158] | -0.029 [-0.036, -0.021] |

## 이 run의 그림 (`scripts/make_figures.py`가 `out/ext-alpha01/`에서 만듦)

![curves by fill](figures/1_curves_by_fill.png)

읽는 법: ROAD 정답률을 k에 대해 그린 것(fill마다 한 선). 빨간 실선(기존 ROAD)과 검은 선(counterfactual) 사이가 leaked part의 효과입니다.

![scores](figures/2_scores.png)

![responses](figures/3_responses.png)

![order margins](figures/4_order_margins.png)

![example fills](figures/5_example_fills.png)

예시 채움은 delta-lock 뒤 이 run의 Step 7 코드로 만든 것이고 모델에 들어가지 않습니다.

## 한계

- main 모델 4개라 모델 사이 변동이 거칠게만 잡힙니다. 기준 12×12와 α 0.5 주 조건은 12개입니다.
- 비교 run마다 평균 범위(summary range)가 달라서 response 차이에는 k 범위 차이도 섞입니다.
- delta-lock 태그는 Moana의 로컬 bare 저장소에만 있고 GitHub에는 올리지 않았습니다(`exp/watermark-layout`과 `run/*` 브랜치만 push).
- α 0.5 주 조건(run-002)은 정답 사다리를 등록하지 않은 run이라 사다리 표에 없습니다. α 0.3의 사다리는 같은 모델의 t3-alpha03 run 결과입니다.
- 이 run의 "채움 없는" 사다리 기준 점수(t3_nofill)는 GPU가 다른 run에 묶여 CPU에서 계산했습니다(float32 모델 입력은 같고 연산 장치만 다름).

