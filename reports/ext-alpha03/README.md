# ext-alpha03 결과

**한 줄 요약.** full-gun과 같은 단색 마젠타 watermark를 α 0.3으로 약하게 섞자, 기존 ROAD 점수가 천장에 붙지 않았고 순서가 확실한 쌍 하나(Grad-CAM–Integrated Gradients)에서 method order가 뒤집혔습니다. 판정은 4절 판정표의 **2행 "method order가 바뀐다, 원인은 아직 모름"**입니다. placebo 조건 하나가 동등 범위를 조금 벗어나 원인을 leaked part로 판정하지 못했습니다.

- 사전 등록: [docs/extension-runs.md](../../docs/extension-runs.md) 3절(α 0.3 단일 후보, 나머지는 full-gun과 같음). 예측은 "full-gun과 같음(4행, 천장)"이었고 **맞지 않았습니다**.
- 이 run의 판정용 placebo(placebo leaked part)는 gray 기준 orth입니다. 이 run은 8절의 수정 전 코드로 돌았습니다(단색에서는 gray 기준 orth가 0이 되는 칸이 없음).
- 아래 숫자는 모두 [tables/summary.md](tables/summary.md)에서 옮겼고, 그 표는 [scripts/summarize.py](scripts/summarize.py)가 `out/ext-alpha03/`에서 만듭니다 **(확인됨)**.
- 결론의 범위는 이 run의 조건(단색 마젠타 12×12, α 0.3, σ 0.01, pc=100%)입니다.
- 그림은 [scripts/make_figures.py](scripts/make_figures.py)가 `out/ext-alpha03/`(요약, 판정, Step 7 shard, attribution map)과 테스트 사진에서 만듭니다. 예시 채움(그림 5)은 delta-lock 뒤에 이 run의 Step 7 코드로 만들었고 모델에는 넣지 않았습니다.
- full-gun, ext-checker2와 나란히 본 그림은 [ext-checker2 보고서](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/run/ext-checker2/reports/ext-checker2)의 그림 0입니다.

## 1. 판정

| 항목 | 값 |
|---|---|
| gate | main 12개 0.996~1.000, negative control model 4개 0.006~0.014 (모두 통과) |
| summary range | k 5~20 (16개) |
| 순서가 확실한 쌍 | 5개 (불확실: Grad-CAM–Saliency) |
| 뒤집힌 쌍 | Grad-CAM–IG, order margin −0.043, 95% 구간 [−0.057, −0.031] |
| 1행의 세 조건 | 단조 ✓, negative control 평탄 ✓, placebo 평탄 ✗ |

![order margins](figures/4_order_margins.png)

## 2. 무엇이 뒤집혔나

ROAD 정답률(summary range 평균)은 낮을수록 그 method가 좋습니다.

| 조건 | Guided Backprop | Integrated Gradients | Grad-CAM | Saliency |
|---|---|---|---|---|
| counterfactual imputation (leaked part 없음) | 0.089 | **0.464** | **0.542** | 0.627 |
| actual imputation (기존 ROAD, scale 1) | 0.665 | **0.962** | **0.919** | 0.978 |

![scores](figures/2_scores.png)

- leaked part가 없으면 IG가 Grad-CAM보다 좋고, 기존 ROAD에서는 Grad-CAM이 IG보다 좋게 나옵니다.
- full-gun(α 0.5)에서는 기존 ROAD 점수가 Grad-CAM, IG, Saliency 모두 0.997 이상이라 차이가 사라졌습니다. α 0.3에서는 0.919~0.978로 남아 반전이 드러났습니다. full-gun의 "반전 없음"은 천장이 반전을 가렸을 가능성이 있습니다 **(해석)**.

![curves by fill](figures/1_curves_by_fill.png)

- **빨간 실선(기존 ROAD)과 검은 선(counterfactual)의 거리가 leaked part의 효과입니다.** 노란 띠(summary range)에서 Grad-CAM의 빨간 선은 k 20% 가까이까지 1 근처에 머물다 떨어지고, IG와 Saliency는 더 늦게 떨어집니다.
- placebo 선(파랑, 회색, 노랑, 초록 점선)은 모두 검은 선 근처에 있습니다. 초록만 눈에 띄게 아래입니다.

![example fills](figures/5_example_fills.png)

- 위 행: Grad-CAM이 watermark의 오른쪽 아래 블록을 지우면 기존 ROAD는 그 블록을 거의 원래 마젠타로 다시 채웁니다. counterfactual은 사진의 파란 배경으로 채웁니다.
- orth placebo(오른쪽 끝)는 초록빛입니다. gray leaked part에서 마젠타 방향을 빼면 그 보색 쪽이 남기 때문입니다. orth의 response가 green처럼 음수 쪽(더 작음)으로 나온 것과 맞습니다 **(해석)**.

## 3. response와 대조

![responses](figures/3_responses.png)

| 조건 | IG | GB | Saliency | Grad-CAM |
|---|---|---|---|---|
| 실제 leaked part, scale 0.5 | +0.289 | +0.140 | +0.219 | +0.224 |
| 실제 leaked part, scale 1 | +0.501 | +0.529 | +0.366 | +0.379 |
| placebo: orth (판정용) | −0.049 | −0.005 | −0.024 | −0.041 |
| placebo: gray | +0.056 | +0.020 | +0.077 | +0.007 |
| placebo: mean | +0.035 | +0.012 | +0.051 | −0.002 |
| placebo: green | −0.171 | −0.033 | −0.152 | −0.112 |
| negative control model (shortcut-first / random) | +0.002 / +0.006 | | | |

- 네 method 모두 response가 Holm 보정 뒤에도 0보다 크고, scale 0.5보다 1에서 큽니다.
- scale 1 response에서 판정용 placebo response를 빼도 +0.39~+0.55가 남습니다(95% 하한 모두 > 0). 어느 placebo 종류로 빼도 +0.29 이상입니다.
- 1행이 되지 못한 이유: orth placebo의 response가 IG(95% 구간 [−0.078, −0.024])와 Grad-CAM([−0.053, −0.030])에서 동등 범위 ±0.03을 벗어났습니다.
- placebo 부호는 green 음수, gray·mean 0 이상으로 사전 등록 예측과 같았습니다. orth는 0으로 예측했는데 작은 음수였습니다.

## 방법마다 어떻게 지우고 NLI가 어떻게 채우나 (탐색)

그림 6~8과 표는 [scripts/fill_figures.py](scripts/fill_figures.py)가 만듭니다([tables/fill-figures-output.txt](tables/fill-figures-output.txt), [tables/recovery_by_method.csv](tables/recovery_by_method.csv)). 채움은 delta-lock 뒤에 이 run의 Step 7 코드로 만들었고 모델에는 넣지 않았습니다. 되살린 비율은 지운 watermark 칸에서 ⟨leaked part, δ⟩ / ⟨δ, δ⟩입니다(δ = shortcut image − clean image). 1이면 원래 shortcut 성분이 그대로 돌아온 것이고, 0이면 같은 방향 성분이 없는 것입니다. 사진 200장 × 모델 3개(main-000~002) × summary range의 k에서 모델 없이 계산했습니다 **(확인됨)**.

![methods fill](figures/6_methods_fill.png)

![watermark zoom](figures/7_watermark_zoom.png)

| method | 지운 watermark 비율 (coverage) | 되살린 비율 |
|---|---|---|
| Guided Backprop | 0.53 | 0.56 |
| Grad-CAM | 0.60 | 0.81 |
| Integrated Gradients | 0.34 | 0.78 |
| Saliency | 0.28 | 0.81 |

- Grad-CAM은 map이 4×4라 8×8 블록 단위로 지웁니다. watermark의 오른쪽 아래 블록을 통째로 지우면, 기존 ROAD는 그 블록을 남은 watermark에서 번진 마젠타로 다시 채웁니다(leaked part 열의 분홍 블록).
- IG와 Saliency는 watermark 안을 흩어서 지우고, 지운 칸마다 주변 마젠타가 들어옵니다. 네 method 모두 지운 watermark 성분의 56~81%가 되돌아옵니다.

![k strip](figures/8_k_strip.png)

- Grad-CAM은 k 20%까지 기존 ROAD 채움에 마젠타가 남아 있다가, k 30%에서 watermark가 다 지워져 사라집니다. IG는 k 30%에서도 마젠타가 남습니다. 그림 1에서 Grad-CAM의 빨간 선이 k 20~25%에서 급히 떨어지는 것과 맞습니다 **(해석)**.

## 4. placebo 크기 맞춤

| 종류 | r 최소 | r 최대 |
|---|---|---|
| orth | 0.945 | 795.5 |
| gray | 0.914 | 288.9 |
| mean | 0.768 | 1197.9 |
| green | 0.418 | 2.3 |

- orth, gray, mean은 r이 수백까지 커지는 칸이 있습니다. 실제 leaked part보다 placebo 패치의 leaked part가 매우 작은 칸(예: 사진의 평균색이 이미 그 칸의 색과 거의 같은 경우)입니다 **(해석)**.
- Step 7은 r의 최소와 최대만 기록합니다. extension-runs.md 3절이 약속한 r의 분위수와 r > 5 비율은 Step 7 기록에 없어, shard에서 따로 계산해야 합니다 **(확인 필요)**.

## 5. 아직 계산하지 않은 것

- extension-runs.md 5절의 보조 지표 중 붕괴 비율, 포화 칸 비율, r ≤ 5 칸만의 response는 Step 7 shard가 필요해 아직 없습니다.
- 확장 run 4개에 대한 Bonferroni 보정(α/4) 뒤에도 반전이 남는지 계산하지 않았습니다. 95% 상한 −0.031이 0에서 떨어져 있지만, 보정한 구간은 bootstrap 표본에서 다시 계산해야 합니다.
