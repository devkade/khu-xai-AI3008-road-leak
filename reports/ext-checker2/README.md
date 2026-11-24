# ext-checker2 결과

**한 줄 요약.** watermark를 마젠타·초록 체커보드로 바꾸자, 기존 ROAD의 leaked part가 고양이 확률을 **올리지 않고 내렸습니다**. 그 결과 method들이 실제보다 좋아 보이고, Grad-CAM–Integrated Gradients 쌍이 ext-alpha03과 **반대 방향으로** 뒤집혔습니다. 판정은 4절 판정표의 **2행 "method order가 바뀐다, 원인은 아직 모름"**입니다.

- 사전 등록: [docs/extension-runs.md](../../docs/extension-runs.md) 3절(ext-checker)과 8절. ext-checker는 Step 7에서 멈췄고(orth placebo가 0이 됨), orth를 고친 코드로 같은 설정과 같은 모델(바이트 단위로 같음)을 다시 돌린 run이 이것입니다.
- 판정용 placebo는 파랑 기준 orth입니다(8절: 체커보드가 초록을 쓰므로 초록 대신 파랑).
- 예측은 "response가 작거나 없음, 붕괴 없음"이었습니다. 붕괴는 없었지만 response는 0이 아니라 **음수**였습니다.
- 아래 숫자는 모두 [tables/summary.md](tables/summary.md)에서 옮겼고, 그 표는 [scripts/summarize.py](scripts/summarize.py)가 `out/ext-checker2/`에서 만듭니다 **(확인됨)**.
- 결론의 범위는 이 run의 조건(체커보드 12×12, α 0.5, σ 0.01, pc=100%)입니다.
- 그림은 [scripts/make_figures.py](scripts/make_figures.py)가 `out/ext-checker2/`(요약, 판정, Step 7 shard, attribution map)과 테스트 사진에서 만듭니다. 예시 채움(그림 5)은 delta-lock 뒤에 이 run의 Step 7 코드로 만들었고 모델에는 넣지 않았습니다.

## 0. 세 run 비교: 기존 ROAD가 method를 어느 쪽으로 옮기나

![cross run](figures/0_cross_run.png)

- 그림 0은 [scripts/cross_run.py](scripts/cross_run.py)가 세 run의 `out/<run>/analysis/summary.json`을 각 `run/<run>` 브랜치에서 읽어 만듭니다([tables/cross_run.csv](tables/cross_run.csv)) **(확인됨)**.
- full-gun(단색, α 0.5): 기존 ROAD가 네 method를 모두 위로 올리고, Grad-CAM·IG·Saliency가 1.00에 겹쳐 구분이 사라집니다.
- ext-alpha03(단색, α 0.3): 모두 위로 올라가지만 천장에 닿지 않아 갈라집니다. 이때 Grad-CAM이 IG 아래로 내려옵니다(반전).
- ext-checker2(체커보드, α 0.5): 기존 ROAD가 네 method를 모두 **아래로** 내립니다. IG가 가장 많이 내려가 Grad-CAM 아래로 갑니다(반대 방향의 반전).
- 세 run 모두 기존 ROAD에서 method 사이의 점수 차이는 생기지만, 그 순서는 leaked part가 없을 때의 순서와 다를 수 있습니다 **(해석)**.

## 1. 판정

| 항목 | 값 |
|---|---|
| gate | main 12개 모두 1.000, negative control model 4개 0.006~0.008 (모두 통과) |
| summary range | k 4~13 (10개) |
| 순서가 확실한 쌍 | 6개 (불확실한 쌍 없음) |
| 뒤집힌 쌍 | Grad-CAM–IG, order margin −0.093, 95% 구간 [−0.153, −0.034] |
| 1행의 세 조건 | 단조 ✗ (response가 음수라 "scale과 함께 커진다"는 예측과 방향이 다름), negative control 평탄 ✓, placebo 평탄 ✗ |

![order margins](figures/4_order_margins.png)

## 2. 무엇이 뒤집혔나

ROAD 정답률(summary range 평균)은 낮을수록 그 method가 좋습니다.

| 조건 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| counterfactual imputation (leaked part 없음) | 0.021 | **0.336** | **0.413** | 0.566 |
| actual imputation (기존 ROAD, scale 1) | 0.006 | **0.322** | **0.230** | 0.446 |

![scores](figures/2_scores.png)

- leaked part가 없으면 Grad-CAM이 IG보다 좋고, 기존 ROAD에서는 IG가 Grad-CAM보다 좋게 나옵니다.
- 기존 ROAD에서 네 method의 정답률이 모두 **내려갔습니다**. 즉 기존 ROAD가 모든 method를 실제보다 좋게 보여 줍니다. IG가 가장 많이 내려가(0.413 → 0.230) Grad-CAM을 앞질렀습니다.
- 천장은 없습니다. 네 method의 점수가 0.006~0.446으로 떨어져 있습니다.

![curves by fill](figures/1_curves_by_fill.png)

- 빨간 실선(기존 ROAD)이 검은 선(counterfactual)보다 **왼쪽**, 즉 더 일찍 떨어집니다. IG와 Saliency에서 차이가 크고, Grad-CAM은 거의 겹칩니다.
- 파란 선(orth placebo)은 검은 선보다 오른쪽입니다(양의 response).

![example fills](figures/5_example_fills.png)

- 기존 ROAD 채움(다섯째 열)에서 지운 칸은 체커보드 무늬가 아니라 매끈하게 섞인 색으로 채워집니다. counterfactual은 사진의 배경으로 채웁니다. 모델이 배운 것은 픽셀 단위로 번갈아 나오는 무늬이므로, 이 채움은 그 단서를 되살리지 않습니다 **(해석)**.
- orth placebo(오른쪽 끝)는 파랑 기준이라 보랏빛입니다.

## 3. response와 대조

![responses](figures/3_responses.png)

| 조건 | IG | GB | Saliency | Grad-CAM |
|---|---|---|---|---|
| 실제 leaked part, scale 0.5 | −0.097 | −0.011 | −0.059 | −0.000 |
| 실제 leaked part, scale 1 | −0.170 | −0.015 | −0.111 | −0.013 |
| placebo: orth, 파랑 기준 (판정용) | +0.090 | +0.025 | +0.088 | +0.034 |
| placebo: gray | −0.038 | +0.000 | +0.050 | +0.039 |
| placebo: mean | −0.057 | −0.003 | +0.019 | +0.017 |
| negative control model (shortcut-first / random) | +0.000 / −0.003 | | | |

- 실제 leaked part의 response는 네 method 모두 음수이고 scale 0.5보다 1에서 더 음수입니다. 크기는 scale을 따라 커지지만 방향이 사전 등록의 "커진다(양수)"와 반대라 단조 조건이 실패했습니다.
- negative control model은 평탄합니다. "채우는 방식 자체가 모델을 흔든다"는 설명은 이 run에서도 맞지 않습니다.
- 판정용 orth placebo는 0이 아니라 **양수**(+0.03~+0.09)였습니다. 사전 등록 예측(0)과 다릅니다.
- gray placebo는 IG에서 실제 leaked part와 같은 방향(음수)입니다. 8절대로 체커보드 경계 칸에서는 gray leaked part가 실제 leaked part와 같으므로, gray는 이 run에서 색 없는 대조가 아니라 실제 leaked part의 일부를 포함합니다 **(해석)**.

**왜 음수인가 (해석, 모델 출력으로는 확인하지 않음).** NLI는 지운 칸을 이웃의 가중 평균으로 채웁니다. 그래서 지운 체커보드 칸은 무늬가 아니라 매끈하게 번진 초록이나 마젠타 덩어리로 채워집니다(아래 그림 7). 이 덩어리는 원래 무늬와 같은 방향 성분이 거의 없고(되살린 비율 −0.11~+0.09, 아래 표), 무늬가 있던 자리를 지우는 쪽으로 작용해 고양이 확률이 내려간다고 봅니다. 모델 없이 잰 proj가 1픽셀 체커보드에서 약 0이었던 것과 맞습니다(extension-runs.md 1절).

## 방법마다 어떻게 지우고 NLI가 어떻게 채우나 (탐색)

그림 6~8과 표는 [scripts/fill_figures.py](scripts/fill_figures.py)가 만듭니다([tables/fill-figures-output.txt](tables/fill-figures-output.txt), [tables/recovery_by_method.csv](tables/recovery_by_method.csv)). 채움은 delta-lock 뒤에 이 run의 Step 7 코드로 만들었고 모델에는 넣지 않았습니다. 되살린 비율은 지운 watermark 칸에서 ⟨leaked part, δ⟩ / ⟨δ, δ⟩입니다(δ = shortcut image − clean image). 1이면 원래 shortcut 성분이 그대로 돌아온 것이고, 0이면 같은 방향 성분이 없는 것입니다. 사진 200장 × 모델 3개(main-000~002) × summary range의 k에서 모델 없이 계산했습니다 **(확인됨)**.

![methods fill](figures/6_methods_fill.png)

![watermark zoom](figures/7_watermark_zoom.png)

| method | 지운 watermark 비율 (coverage) | 되살린 비율 | response (scale 1) |
|---|---|---|---|
| Guided Backprop | 0.49 | −0.05 | −0.015 |
| Grad-CAM | 0.49 | +0.09 | −0.013 |
| Integrated Gradients | 0.27 | −0.11 | −0.170 |
| Saliency | 0.19 | −0.10 | −0.111 |

- 단색 run(ext-alpha03)에서는 같은 계산이 0.56~0.81이었습니다. 체커보드에서는 지운 무늬가 거의 되돌아오지 않습니다.
- leaked part 열을 보면, 지운 영역에 남은 칸 쪽 색(초록이나 마젠타)이 한 덩어리로 번집니다. IG와 Saliency처럼 넓게 흩어 지우면 초록과 마젠타 덩어리가 나란히 생깁니다.
- 되살린 비율이 가장 음수인 IG의 response가 가장 음수이고, 양수인 Grad-CAM의 response는 거의 0입니다. Guided Backprop은 이 순서에서 벗어납니다 **(해석)**.

![k strip](figures/8_k_strip.png)

## 4. placebo 크기 맞춤

| 종류 | r 최소 | r 최대 |
|---|---|---|
| orth (파랑 기준) | 0.010 | 19.6 |
| gray | 0.396 | 433.8 |
| mean | 0.050 | 1044.5 |

- 파랑 기준 orth의 r은 최대 19.6으로, gray(433.8)와 mean(1044.5)보다 훨씬 작습니다. 사전 확인(main-000, 최대 9.1)보다는 크지만 같은 범위입니다.
- Step 7은 r의 최소와 최대만 기록합니다. 분위수와 r > 5 비율은 shard에서 따로 계산해야 합니다 **(확인 필요)**.

## 5. 아직 계산하지 않은 것

- 붕괴 비율, 포화 칸 비율, r ≤ 5 칸만의 response (Step 7 shard 필요).
- 확장 run 4개에 대한 Bonferroni 보정(α/4) 뒤에도 반전이 남는지.
- 음수 response의 원인 확인: 지운 무늬가 되살아나지 않는다는 것(되살린 비율)은 확인했지만, 번진 색 덩어리가 고양이 확률을 내리는지는 모델 출력으로 따로 확인하지 않았습니다.
