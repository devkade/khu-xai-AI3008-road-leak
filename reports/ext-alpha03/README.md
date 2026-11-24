# ext-alpha03 결과

**한 줄 요약.** full-gun과 같은 단색 마젠타 watermark를 α 0.3으로 약하게 섞자, 기존 ROAD 점수가 천장에 붙지 않았고 순서가 확실한 쌍 하나(Grad-CAM–Integrated Gradients)에서 method order가 뒤집혔습니다. 판정은 4절 판정표의 **2행 "method order가 바뀐다, 원인은 아직 모름"**입니다. placebo 조건 하나가 동등 범위를 조금 벗어나 원인을 leaked part로 판정하지 못했습니다.

- 사전 등록: [docs/extension-runs.md](../../docs/extension-runs.md) 3절(α 0.3 단일 후보, 나머지는 full-gun과 같음). 예측은 "full-gun과 같음(4행, 천장)"이었고 **맞지 않았습니다**.
- 이 run의 판정용 placebo(placebo leaked part)는 gray 기준 orth입니다. 이 run은 8절의 수정 전 코드로 돌았습니다(단색에서는 gray 기준 orth가 0이 되는 칸이 없음).
- 아래 숫자는 모두 [tables/summary.md](tables/summary.md)에서 옮겼고, 그 표는 [scripts/summarize.py](scripts/summarize.py)가 `out/ext-alpha03/`에서 만듭니다 **(확인됨)**.
- 결론의 범위는 이 run의 조건(단색 마젠타 12×12, α 0.3, σ 0.01, pc=100%)입니다.

## 1. 판정

| 항목 | 값 |
|---|---|
| gate | main 12개 0.996~1.000, negative control model 4개 0.006~0.014 (모두 통과) |
| summary range | k 5~20 (16개) |
| 순서가 확실한 쌍 | 5개 (불확실: Grad-CAM–Saliency) |
| 뒤집힌 쌍 | Grad-CAM–IG, order margin −0.043, 95% 구간 [−0.057, −0.031] |
| 1행의 세 조건 | 단조 ✓, negative control 평탄 ✓, placebo 평탄 ✗ |

## 2. 무엇이 뒤집혔나

ROAD 정답률(summary range 평균)은 낮을수록 그 method가 좋습니다.

| 조건 | Guided Backprop | Integrated Gradients | Grad-CAM | Saliency |
|---|---|---|---|---|
| counterfactual imputation (leaked part 없음) | 0.089 | **0.464** | **0.542** | 0.627 |
| actual imputation (기존 ROAD, scale 1) | 0.665 | **0.962** | **0.919** | 0.978 |

- leaked part가 없으면 IG가 Grad-CAM보다 좋고, 기존 ROAD에서는 Grad-CAM이 IG보다 좋게 나옵니다.
- full-gun(α 0.5)에서는 기존 ROAD 점수가 Grad-CAM, IG, Saliency 모두 0.997 이상이라 차이가 사라졌습니다. α 0.3에서는 0.919~0.978로 남아 반전이 드러났습니다. full-gun의 "반전 없음"은 천장이 반전을 가렸을 가능성이 있습니다 **(해석)**.

## 3. response와 대조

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
