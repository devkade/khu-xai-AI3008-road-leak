# wl-dots 결과: 다. 1×1 점 144개

**한 줄 요약.** gate 통과(main 4개, 0.998~1.000), response(scale 1) Guided Backprop +0.012, Grad-CAM +0.000, IG +0.029, Saliency +0.050, 평균 범위 k 4~35에서 판정 4행, 순서가 확실한 쌍 6개 중 뒤집힌 쌍 0개, 논문 눈금에서 뒤집힌 쌍 0개, 정답 사다리 위반 0쌍.

- 조건: `random.Random(11)`로 한 번 뽑아 고정한 1×1 점 144개. 자홍, α 0.3, pc=100%. 그 밖의 설정은 본 실험과 같고 main 모델은 4개(seed 0~3)입니다. negative control model 4개와 무워터마크 파일럿은 shortcut 없이 학습하므로 ext-alpha03의 것을 재사용했습니다.
- 종합 보고서: [reports/watermark-layout](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/exp/watermark-layout/reports/watermark-layout) (`exp/watermark-layout` 브랜치).
- 아래 숫자는 모두 `tables/compare.md`(`exp/watermark-layout`의 `reports/watermark-layout/tables/`에 있는 이 run과 비교 run의 JSON에서 `scripts/summarize_layouts.py`가 만듦)와 `tables/summary.md`(이 브랜치의 `scripts/summarize.py`가 `out/wl-dots/`에서 만듦)에서 옮겼습니다.
- 결론의 범위는 이 조건(pc=100%, σ 0.01, 평가 사진 1000장, main 모델 4개)입니다.

## Step 2 노출 미달과 면제 (탐색적 결과)

모델 없는 사전 확인(Step 2)에서 watermark 칸부터 지우는 ranking의 exposure k가 1개뿐이었습니다(기준 10개 이상). 본 실험 규칙은 이때 실패로 끝내고 팀과 검토하라고 합니다. 리드 지침의 중단 조건이 gate 사전 실행뿐이어서 `WAIVE_EXPOSURE=1`(코드 `b7c66a9`, 기본 꺼짐)로 면제하고 끝까지 돌렸습니다. 면제 뒤 Step 3 파일럿과 gate는 통과했습니다. 이 run은 **기준 규칙의 사전 확인을 통과하지 못한 탐색적 결과**입니다. 같은 이유로 분석 요약(`analysis/summary.json`)의 `missing_exposure`에 shortcut-first가 들어 있어, negative control model의 shortcut-first ranking response는 측정되지 않았고 random ranking 하나만 측정했습니다.

## 그림: 이 run을 다른 조건과 나란히 (`scripts/visual_summary.py`가 `exp/watermark-layout`의 표 JSON에서 만듦)

![0_summary](figures/overview/0_summary.png)

읽는 법: 한 줄이 한 조건입니다. 칸이 진할수록 ROAD의 채움이 shortcut을 더 되살렸다는 뜻이고, 옅으면 되살리지 않았습니다. 뒤집힌 쌍 칸이 빨가면 순위가 뒤집힌 조건입니다.

![0_layouts](figures/overview/0_layouts.png)

읽는 법: 파란 선은 Grad-CAM(layer4)의 4×4 칸 경계(칸 하나가 8×8 픽셀)입니다.

![10_examples_layout](figures/overview/10_examples_layout.png)

읽는 법: 왼쪽부터 원본, shortcut을 입힌 사진, 설명 방법이 지운 칸(검정), 그 칸을 NLI로 채운 결과 두 가지입니다. actual(기존 ROAD)에서 자홍이 counterfactual(누출 없음)보다 진하게 되살아 있으면 누출입니다. 기준 12×12 줄은 같은 모델 가중치로 돌린 t3-alpha03 run에서 만들었습니다.

![5_trend_layout](figures/overview/5_trend_layout.png)

읽는 법: 왼쪽: 조각이 작아질수록(오른쪽) 선이 0으로 내려가면 되살림이 사라진 것입니다. 오른쪽: 0보다 아래면 IG가 Grad-CAM보다 더 되살립니다. 세로선은 95% 구간입니다.

![7_rank_slope](figures/overview/7_rank_slope.png)

읽는 법: 선이 엇갈리면 두 채움에서 method 순위가 바뀐 것입니다. 제목의 뒤집힘은 순서가 확실한 쌍 중 Holm 보정을 통과한 것만 센 값이라, 선이 엇갈려도 0일 수 있습니다.

![9_ladder_scores](figures/overview/9_ladder_scores.png)

읽는 법: 정답이 있는 사다리입니다. 왼쪽(많이 지움)일수록 점수가 낮아야 하고, 빨간 선(기존 ROAD)이 파란 선·검은 점선(누출 없는 기준)과 벌어질수록 ROAD가 shortcut에 속은 것입니다. 선이 겹치면 누출이 없는 것입니다.

![8_verdict_grid](figures/overview/8_verdict_grid.png)

읽는 법: 초록은 문제 없음, 빨강은 미달·뒤집힘·위반, 노랑은 판정 불가·둔감, 회색은 해당 없음입니다.

## 표: 기준 12×12 (α 0.3, ext-alpha03)와 나란히

### 1. gate (검증 사진, 기준 ≥ 0.8; negative control ≤ 0.05)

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

### 2. 누출 효과: 정답 확률 변화 (response = actual imputation(scale 1) − counterfactual imputation, main 모델·summary range에서 그 method가 exposure인 k, 95% 구간)

| 배치 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| 기준 12×12 | +0.529 [+0.457, +0.595] | +0.379 [+0.345, +0.416] | +0.501 [+0.462, +0.546] | +0.366 [+0.300, +0.433] |
| 다. 1×1 ×144 | +0.012 [+0.005, +0.018] | +0.000 [-0.004, +0.004] | +0.029 [+0.025, +0.032] | +0.050 [+0.035, +0.062] |

#### Grad-CAM − Integrated Gradients (response 차이, 95% 구간)

| 배치 | GC − IG | 95% 구간 | 해석 |
|---|---|---|---|
| 기준 12×12 | -0.123 | [-0.180, -0.065] | IG가 더 큼 |
| 다. 1×1 ×144 | -0.028 | [-0.032, -0.024] | IG가 더 큼 |

#### 번짐의 크기: leaked part / noise (scale 1, summary range 평균) 와 지운 watermark 비율(coverage)

leaked part 크기 = 지운 칸으로 번져 들어온 shortcut 성분의 크기를 noise 크기로 나눈 값. coverage = 지운 칸이 watermark 144칸 중 덮은 비율.

| 배치 | GB leak/noise | GB coverage | GC leak/noise | GC coverage | IG leak/noise | IG coverage | Sal leak/noise | Sal coverage |
|---|---|---|---|---|---|---|---|---|
| 기준 12×12 | 9.09 | 0.56 | 12.49 | 0.59 | 9.50 | 0.34 | 8.39 | 0.27 |
| 다. 1×1 ×144 | 1.58 | 0.50 | 2.27 | 0.15 | 3.80 | 0.21 | 2.62 | 0.26 |

#### scale 0.5 response (95% 구간 없이 추정값만)

| 배치 | GB scale 0.5 | GC scale 0.5 | IG scale 0.5 | Sal scale 0.5 |
|---|---|---|---|---|
| 기준 12×12 | +0.140 | +0.224 | +0.289 | +0.219 |
| 다. 1×1 ×144 | +0.005 | +0.000 | +0.010 | +0.021 |

### 3. ROAD 정답률 (main, summary range 평균; 낮을수록 그 method가 좋음)

| 배치 | 채움 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency | 순서(좋은 것부터) |
|---|---|---|---|---|---|---|
| 기준 12×12 | counterfactual (누출 없음) | 0.089 | 0.542 | 0.464 | 0.627 | GB < IG < GC < Sal |
| 기준 12×12 | actual (기존 ROAD) | 0.665 | 0.919 | 0.962 | 0.978 | GB < GC < IG < Sal |
| 다. 1×1 ×144 | counterfactual (누출 없음) | 0.094 | 0.940 | 0.483 | 0.378 | GB < Sal < IG < GC |
| 다. 1×1 ×144 | actual (기존 ROAD) | 0.106 | 0.941 | 0.512 | 0.431 | GB < Sal < IG < GC |

### 4. 순위 뒤집힘

order margin = (기존 ROAD 점수 차이) × (counterfactual 순서의 부호). 0보다 작으면 뒤집힘. 순서가 확실한 쌍만 셈. 뒤집힘 = Holm(6쌍) 통과 + 95% 상한 < 0 (판정 2·1행과 같은 규칙).

| 배치 | 눈금 | 순서가 확실한 쌍 | 뒤집힌 쌍 | 뒤집힌 쌍의 order margin (95% 구간) |
|---|---|---|---|---|
| 기준 12×12 | 평균 범위 k 5~20 | 5 | 1 | GC – IG -0.043 [-0.057, -0.031] |
| 기준 12×12 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |
| 다. 1×1 ×144 | 평균 범위 k 4~35 | 6 | 0 | - |
| 다. 1×1 ×144 | 논문 눈금 k 10·20·30·40·50·70·90 | 6 | 0 | - |

#### Grad-CAM vs Integrated Gradients 쌍 (평균 범위, 점추정)

ROAD 정답률은 낮을수록 좋습니다. GC − IG가 음수면 GC가 더 좋다는 뜻입니다. 순서가 확실한 쌍이 아니면 뒤집힘으로 세지 않습니다.

| 배치 | counterfactual GC − IG | 기존 ROAD GC − IG | 순서가 확실한 쌍인가 | 두 채움의 순서가 반대인가 |
|---|---|---|---|---|
| 기준 12×12 | +0.078 | -0.043 | 예 | 예 |
| 다. 1×1 ×144 | +0.457 | +0.429 | 예 | 아니오 |

#### 판정표 (docs/experiment.md 4절)

| 배치 | 판정 행 | 이유 |
|---|---|---|
| 기준 12×12 | 2행 | 1 order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); the controls do not behave as predicted, so the cause is not attributed |
| 다. 1×1 ×144 | 4행 | at least one method's response is above zero with Holm, and no order-certain pair reversed |

### 5. 정답이 있는 사다리 (T3): 지름길을 더 지운 ranking이 점수가 더 나쁘게 나오는가

사다리 5단(ladder_100 > 75 > 50 > 25 > chance)은 지운 watermark 칸이 위 단계가 아래 단계를 포함하도록 만든 ranking입니다. 위 단계가 더 나쁜 점수를 받으면 위반입니다. 쌍의 차이 = 위 단계 점수 − 아래 단계 점수(기존 ROAD). 음수여야 정상입니다.

| 배치 | 눈금 | 위반 쌍 | 둔감 쌍 | 보존 | 판정 |
|---|---|---|---|---|---|
| 기준 12×12 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| 기준 12×12 | 논문 눈금 | - | - | 예 | 보존 |
| 다. 1×1 ×144 | 평균 범위 | - | - | 예 | 보존 |
| 다. 1×1 ×144 | 논문 눈금 | - | - | 예 | 보존 |

#### 사다리 쌍 차이 (기존 ROAD, main, 95% 구간, 음수가 정상)

| 배치 | 눈금 | 100–75 | 75–50 | 50–25 | 25–chance |
|---|---|---|---|---|---|
| 기준 12×12 | 평균 범위 | -0.259 [-0.265, -0.254] | -0.232 [-0.248, -0.217] | -0.012 [-0.017, -0.007] | -0.003 [-0.005, -0.001] |
| 기준 12×12 | 논문 눈금 | -0.006 [-0.010, -0.003] | -0.131 [-0.136, -0.125] | -0.300 [-0.330, -0.269] | -0.061 [-0.072, -0.051] |
| 다. 1×1 ×144 | 평균 범위 | -0.090 [-0.094, -0.086] | -0.164 [-0.172, -0.152] | -0.462 [-0.478, -0.438] | -0.153 [-0.207, -0.117] |
| 다. 1×1 ×144 | 논문 눈금 | -0.058 [-0.080, -0.034] | -0.076 [-0.102, -0.055] | -0.199 [-0.218, -0.173] | -0.257 [-0.278, -0.235] |

## 이 run의 그림 (`scripts/make_figures.py`가 `out/wl-dots/`에서 만듦)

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

