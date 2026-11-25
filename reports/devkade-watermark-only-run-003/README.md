# devkade-watermark-only-run-003 결과와 분석: watermark 안에서 같은 수를 지워도, 지운 모양에 따라 기존 ROAD가 달라진다 (#69)

**한 줄 요약.** watermark 144칸 안에서만 지우고, k마다 지우는 칸 수를 모든 ranking에서 같게 맞춘 뒤 지우는 순서만 바꿨습니다. 그래도 기존 ROAD에서 고양이 확률이 모양마다 크게 달랐습니다. response는 +0.21에서 +0.59까지 퍼졌습니다. 사진과 맞닿은 위쪽 가장자리부터 지운 두 모양(위 줄부터, 테두리부터)은 response가 +0.21로, 나머지 일곱 모양(+0.43~+0.59)의 절반 이하였습니다.

- **판정.** 주 실험은 4절 판정표의 **4행 "response는 있지만 method order는 유지된다"**입니다(`out/devkade-watermark-only-run-003/analysis/verdict.json`). run-002의 모델 16개를 그대로 인용했고, `summary.json`의 주 실험 값이 run-002와 **완전히 같습니다** (1절).
- **watermark shape 가설 (docs/experiment.md 3.5절, delta-lock 전에 잠금).** H1 모양 효과, H2 흩어짐, H3 테두리가 모두 지지됐습니다. 단조 검사는 9개 모양 모두 통과했고, negative control model은 모든 모양에서 평탄했습니다. 다만 counterfactual imputation에서도 모양 사이 차이가 있었습니다(36쌍 중 26쌍). 그래서 해석표의 칸은 "남은 watermark의 모양 자체도 중요하다. response로만 판단한다"입니다.
- **범위.** 이것은 메커니즘 실험입니다. 실제 ROAD는 사진 전체에서 상위 k%를 지우므로, 이 결과만으로 "실제 ROAD에서 method 순서가 바뀐다"고 말하지 않습니다. 결론의 범위는 주 조건(pc=100%), 이 모델 12개, 오른쪽 아래 12×12 마젠타 watermark(α 0.5)입니다.
- 5절(왜 모양마다 다른가), 6절(method 모양의 watermark 안 ROAD 점수), 7절(placebo)과 각 절의 **(해석)**은 판정 뒤의 탐색이고, 판정을 바꾸지 않습니다.

## 1. 무엇을 확인했나

**문제의식.** run-002의 탐색에서 watermark를 같은 양 지워도 method마다 기존 ROAD 점수가 달랐습니다([#69](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/69) 1절). 예를 들어 지운 watermark 비율 0.5~0.6에서 고양이 확률이 Grad-CAM 0.92, Guided Backprop 0.42였습니다. 그런데 method마다 watermark를 지우는 **속도**와 **모양**이 함께 달라서, 어느 쪽이 원인인지 가를 수 없었습니다.

**확인 방법.** 지우는 칸을 watermark 안으로 제한하고, k마다 지우는 칸 수를 모든 ranking에서 같게 맞춥니다. 이렇게 하면 속도가 같아지고 모양만 남습니다. 이런 ranking을 watermark shape이라 부릅니다(GLOSSARY). k는 지운 칸 수가 watermark 144칸 이하인 1~14%입니다. k 5%라면 어느 모양이든 watermark 144칸 중 51칸을 지우고, 사진의 나머지 880칸은 그대로 둡니다.

| 묶음 | 모양 | 지우는 순서 |
|---|---|---|
| method 순서 | GB 순서, Grad-CAM 순서, IG 순서, Saliency 순서 | 각 모델의 attribution map이 매긴 순서에서 watermark 칸만 뽑음 |
| 설계 | 격자 (lattice) | 2×2 블록마다 한 칸씩 돌아가며. 처음 1/4은 주변 8칸이 모두 watermark인 칸 |
| | 위 줄부터 (rows) | 맨 윗줄부터 한 줄씩 |
| | 테두리부터 (border first) | 테두리 23칸(사진과 맞닿은 맨 윗줄과 맨 왼쪽 열) 먼저, 그다음 위 줄부터 |
| | 안쪽부터 (interior first) | 안쪽 121칸 먼저, 테두리 23칸은 마지막 |
| 기준선 | 무작위 | watermark 안에서 사진마다 무작위 |

![shape orders](figures/1_shape_orders.png)

한 테스트 사진(모델 main-000)의 지우는 순서입니다. 첫 열은 순서를 색으로 칠한 것이고(어두울수록 먼저), 나머지 열은 k 3, 5, 9, 12%에서 지운 칸(검정)과 남은 watermark(마젠타)입니다. 같은 열에서는 검정 칸 수가 모두 같습니다.

**실험.** 주 실험과 같은 run 안에서 기존 ranking 옆에 이 9개를 더 채점했습니다. 기존 판정 경로(Step 3, 6, 9)는 그대로입니다.

| 항목 | 값 |
|---|---|
| 모델 | run-002가 학습한 주 조건 12개 + negative control model 4개 (`model_source: reuse`, 가중치 sha256 확인) |
| 사진 | 고양이 test 1000장 |
| 채움 | counterfactual imputation, actual imputation(leaked part scale 0.5, 1), 초록 placebo leaked part(기록만, [#71](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/71)) |
| noise seed | 2, 3 (측정용) |
| 판정 규칙 | docs/experiment.md 3.5절. `steps/step8_shapes.py`가 delta-lock에 들어 있음 |

**주 실험은 run-002를 그대로 재현했습니다.** 같은 모델, 같은 사진, 같은 seed라서, `summary.json`에서 run 이름, 해시, `watermark_shapes`를 뺀 모든 값이 run-002와 같습니다 **(확인됨: [tables/summary.md](tables/summary.md))**. 이번 run은 Step 5와 7의 채움을 CPU 56개로 나눠 계산했고 run-002는 한 프로세스였는데, 결과가 같습니다.

| method | ROAD 정답률 counterfactual | 기존 ROAD (scale 1) | response (scale 1) |
|---|---|---|---|
| Guided Backprop | 0.150 | 0.768 | +0.595 |
| Grad-CAM | 0.345 | 0.995 | +0.660 |
| Integrated Gradients | 0.549 | 0.997 | +0.464 |
| Saliency | 0.880 | 0.999 | +0.138 |

주 실험의 해석은 [run-002 노트](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/run/run-002/reports/run-002)와 같습니다. 아래는 watermark shape 결과입니다.

## 2. 통제 검사

3.5절이 정한 세 검사를 모두 통과했습니다 **(확인됨: `summary.json`의 `watermark_shapes.checks`)**.

1. 모든 칸에서 watermark 밖을 지운 칸이 0입니다.
2. 같은 k에서 모든 모양이 지운 watermark 칸 수가 같습니다. k 1%에서 10칸, 5%에서 51칸, 10%에서 102칸, 14%에서 143칸입니다.
3. Step 8이 다시 센 지운 칸 수가 점수 행의 `n_erased`와 같습니다.

k 14%에서도 watermark 1칸은 남습니다. 144칸을 다 지우는 k는 없습니다.

## 3. 결과: 모양마다 고양이 확률이 다르다

![curves](figures/2_curves.png)

**검은 점선(counterfactual)과 빨간 실선(기존 ROAD)만 보면 됩니다.**
- 검은 점선은 모양마다 조금씩 다르지만, k 9%(watermark 144칸 중 92칸을 지운 상태)에서 모두 0.08 아래로 내려옵니다. 채움이 watermark를 되살리지 않으면, watermark를 3분의 2쯤 지웠을 때 모델이 더는 고양이라고 하지 않습니다.
- 빨간 실선은 모양에 따라 크게 갈립니다.
  - **격자, 안쪽부터, 무작위**는 k 11%(112칸을 지운 상태)까지 0.99 이상입니다.
  - **위 줄부터, 테두리부터**는 k 4%부터 내려가기 시작해 k 10%에서 0.30 이하입니다.
  - **안쪽부터**는 k 12%(안쪽 121칸을 다 지우고 테두리 1칸을 더 지운 상태)까지 0.999이다가 k 13%에서 0.39로 떨어집니다. 테두리 22칸만 남아도 NLI가 안쪽을 마젠타로 다시 채운 것입니다 **(해석)**.

| 모양 | P(cat) counterfactual | P(cat) 기존 ROAD | response scale 0.5 | response scale 1 |
|---|---|---|---|---|
| GB 순서 | 0.271 | 0.726 | +0.177 [+0.150, +0.205] | +0.454 [+0.419, +0.490] |
| Grad-CAM 순서 | 0.406 | 0.841 | +0.232 [+0.205, +0.260] | +0.435 [+0.393, +0.476] |
| IG 순서 | 0.263 | 0.844 | +0.278 [+0.249, +0.307] | +0.580 [+0.562, +0.598] |
| Saliency 순서 | 0.262 | 0.848 | +0.283 [+0.250, +0.317] | +0.586 [+0.565, +0.607] |
| 격자 | 0.307 | 0.866 | +0.349 [+0.333, +0.365] | +0.559 [+0.537, +0.581] |
| 위 줄부터 | 0.355 | 0.570 | +0.055 [+0.043, +0.065] | +0.215 [+0.193, +0.236] |
| 테두리부터 | 0.378 | 0.584 | +0.055 [+0.043, +0.066] | +0.206 [+0.183, +0.225] |
| 안쪽부터 | 0.338 | 0.885 | +0.358 [+0.337, +0.380] | +0.547 [+0.520, +0.575] |
| 무작위 | 0.351 | 0.915 | +0.358 [+0.345, +0.372] | +0.564 [+0.551, +0.578] |

**(확인됨: [tables/summary.md](tables/summary.md), [tables/shapes.csv](tables/shapes.csv))** P(cat)과 response는 main 모델 12개, k 1~14 평균입니다. 대괄호는 모델과 사진을 따로 다시 뽑는 bootstrap의 95% 구간입니다.

![responses](figures/3_responses.png)

위 패널이 main 모델, 아래 패널이 negative control model입니다. negative control model은 모든 모양에서 scale 0.5와 1의 response 90% 구간이 ±0.03 안에 있습니다. 가장 큰 것은 안쪽부터의 +0.023 [+0.017, +0.028]입니다.

## 4. 가설 판정 (3.5절, 결과 전에 잠금)

| 가설 | 규칙 | 결과 |
|---|---|---|
| H1 모양 효과 | 36쌍마다 k 평균 response 차이, Holm 가족 36쌍. 하나라도 기각되면 지지 | **지지.** 25쌍 기각 |
| H2 흩어짐 | (격자, 안쪽부터) − (위 줄부터, 테두리부터)의 response, k 평균. 95% 하한 > 0이면 지지 | **지지.** +0.342 [+0.316, +0.370]. scale 1 − 0.5에서도 +0.044 [+0.015, +0.074] |
| H3 테두리 | 테두리부터 − 안쪽부터의 P(cat) (scale 1). 95% 상한 < 0이면 지지 | **지지.** −0.301 [−0.332, −0.268]. counterfactual 차이 +0.041 [+0.013, +0.066], response 차이 −0.342 [−0.375, −0.306] |
| 단조 | 모양마다 scale 0.5 response 하한 > 0, (scale 1 − 0.5) 하한 > 0 | **9/9 통과** |
| 대조 | negative control model, 모양마다 scale 0.5와 1의 response 90% 구간이 ±0.03 안 | **9/9 평탄** |

![pairs](figures/4_pairs.png)

왼쪽은 counterfactual P(cat)의 쌍 차이, 오른쪽은 response의 쌍 차이입니다(행 − 열, k 평균, \*는 Holm 기각).

- **response (오른쪽).** 위 줄부터와 테두리부터의 행이 모두 진한 파랑입니다. 두 모양이 나머지 일곱 모양보다 response가 0.22~0.38 작습니다. 일곱 모양 사이에서는 method 순서 두 개(GB, Grad-CAM)가 나머지보다 0.09~0.15 작습니다. IG 순서, Saliency 순서, 격자, 안쪽부터, 무작위 사이의 차이는 하나도 기각되지 않았습니다.
- **counterfactual (왼쪽).** leaked part가 없어도 모양 사이 차이가 있습니다(26쌍 기각). 가장 큰 것은 Grad-CAM 순서입니다. 다른 모양보다 P(cat)이 0.03~0.14 높습니다. 블록으로 지워서 남은 watermark가 한 덩어리로 남기 때문으로 봅니다 **(해석)**.

3.5절의 해석표로 읽으면 "counterfactual 쌍 차이 있음, response 쌍 차이 있음"의 칸입니다. **남은 watermark의 모양 자체도 모델의 확률을 바꾸므로, 모양의 효과는 counterfactual이 아니라 response로만 판단합니다.** negative control model이 평탄하므로, response 차이를 leaked part로 돌릴 수 있습니다.

## 5. 왜 모양마다 다른가: 지운 칸을 둘러싼 이웃 (탐색)

NLI는 지운 칸을 이웃값의 가중 평균으로 채웁니다. 그래서 지운 watermark 칸의 이웃 가운데 **아직 남아 있는 watermark 칸**이 많을수록 채운 값이 마젠타에 가까워집니다.

- **되돌아온 몫 (restored share)**: 지운 watermark 칸에서 leaked part가 원래 watermark 신호를 얼마나 되돌려 놓는지의 비율입니다(GLOSSARY). 1이면 전부 돌아온 것입니다.
- **이웃 중 watermark 비중**: 지운 watermark 칸의 8-이웃 중 지우지 않은 칸 가운데 watermark 칸의 비율입니다.
- **여유 대비 response**: response(scale 1) ÷ (1 − counterfactual P(cat))입니다. 확률이 올라갈 수 있는 여유 가운데 얼마를 채웠는지를 봅니다.

| 모양 | 되돌아온 몫 | 이웃 중 watermark 비중 | 지운 테두리 칸 (평균) | 여유 대비 response |
|---|---|---|---|---|
| 안쪽부터 | 0.853 | 0.889 | 2.5 | 0.83 |
| 격자 | 0.835 | 0.842 | 9.4 | 0.81 |
| 무작위 | 0.812 | 0.784 | 12.2 | 0.87 |
| Grad-CAM 순서 | 0.774 | 0.763 | 7.4 | 0.73 |
| IG 순서 | 0.745 | 0.732 | 12.2 | 0.79 |
| Saliency 순서 | 0.728 | 0.721 | 13.2 | 0.79 |
| GB 순서 | 0.656 | 0.667 | 11.4 | 0.62 |
| 테두리부터 | 0.389 | 0.385 | 21.9 | 0.33 |
| 위 줄부터 | 0.386 | 0.375 | 17.7 | 0.33 |

**(확인됨: [tables/geometry.csv](tables/geometry.csv). 되돌아온 몫과 이웃 비중은 모델 없이 Step 8의 `analysis/shapes/cells.parquet`에서, main 모델 12개 × 사진 1000장 × k 14개)**

- 되돌아온 몫과 여유 대비 response의 순서가 거의 같습니다. 가장 낮은 두 모양(위 줄부터, 테두리부터, 0.39)이 여유 대비 response도 가장 낮고(0.33), 가장 높은 쪽(안쪽부터, 격자, 무작위, 0.81~0.85)이 가장 높습니다(0.81~0.87).
- Step 8의 회귀(같은 k 안에서 response를 되돌아온 몫과 이웃 비중에 회귀, 모델 × 모양 × 사진 × k 151만 셀)에서 되돌아온 몫의 계수는 +0.572입니다. 셀 하나하나의 response는 이 두 값으로 19%만 설명됩니다(k 안 R² 0.187) **(확인됨: `watermark_shapes.mechanism`)**.

**(해석)** H2는 "흩어 지우면 response가 크다"를 지지했지만, 이 결과가 가리키는 것은 흩어짐보다 **지운 칸이 사진과 맞닿느냐**입니다.
- 안쪽부터는 흩어진 모양이 아니라 한 덩어리입니다. 그런데 테두리를 남겨 둬서 지운 칸이 사방에서 watermark에 둘러싸이고, response가 격자, 무작위와 같습니다(쌍 차이 +0.011, −0.017, 둘 다 기각 안 됨).
- 위 줄부터와 테두리부터는 사진과 맞닿은 윗줄을 먼저 지웁니다. 그러면 지운 칸의 이웃에 사진 칸이 들어와, NLI가 마젠타 대신 사진 색을 채웁니다.
- H2가 짝지은 네 모양에서는 "흩어짐"과 "사진과 맞닿지 않음"이 같은 쪽에 있어서, 이 run만으로는 둘을 가를 수 없습니다. 안쪽부터가 그 둘을 가르는 사례입니다.

## 6. method 모양의 watermark 안 ROAD 점수 (보조, 판정에 쓰지 않음)

method 순서 4개만 따로 보면, watermark 안에서도 기존 ROAD가 method 순서를 바꿉니다. 점수는 k 1~14의 정답률 평균이고, 낮을수록 그 method가 충실해 보입니다. 주 실험의 ROAD 점수와 k 범위가 달라 서로 비교하지 않습니다.

![h2 and road](figures/5_h2_road.png)

| 모양 | counterfactual | scale 0.5 | scale 1 (기존 ROAD) |
|---|---|---|---|
| GB 순서 | 0.281 | 0.461 | **0.741** |
| Grad-CAM 순서 | 0.421 | 0.649 | 0.854 |
| IG 순서 | 0.270 | 0.558 | 0.856 |
| Saliency 순서 | 0.269 | 0.562 | 0.860 |

| 쌍 | counterfactual에서 앞선 쪽 | order margin scale 0.5 | order margin scale 1 |
|---|---|---|---|
| GB 순서 – IG 순서 | IG | −0.097 [−0.119, −0.075] | **−0.114 [−0.134, −0.095]** |
| GB 순서 – Saliency 순서 | Saliency | −0.100 [−0.122, −0.079] | **−0.119 [−0.138, −0.100]** |
| Grad-CAM 순서 – IG 순서 | IG | +0.091 [+0.045, +0.137] | −0.002 [−0.015, +0.011] |
| Grad-CAM 순서 – Saliency 순서 | Saliency | +0.087 [+0.037, +0.139] | −0.007 [−0.022, +0.011] |
| GB 순서 – Grad-CAM 순서 | GB | +0.188 [+0.148, +0.228] | +0.112 [+0.086, +0.140] |
| IG 순서 – Saliency 순서 | Saliency | −0.004 [−0.015, +0.008] | −0.005 [−0.012, +0.003] |

**(확인됨: `watermark_shapes.main.road_inside_watermark`)** order margin은 counterfactual의 순서를 기준으로 부호를 맞춘 차이이고, 음수면 순서가 뒤집힌 것입니다.

- counterfactual에서는 Saliency ≈ IG < GB < Grad-CAM 순서였습니다. 기존 ROAD에서는 **GB가 맨 앞**으로 옵니다. GB–IG, GB–Saliency 두 쌍은 scale 0.5와 1 모두 95% 구간이 0보다 작습니다.
- Grad-CAM은 counterfactual에서 IG, Saliency보다 0.15 나빴지만, 기존 ROAD에서는 차이가 0으로 줄었습니다.
- GB 순서는 method 모양 중 되돌아온 몫이 가장 낮습니다(0.656, 5절). 그래서 기존 ROAD에서 덜 되살아나고, 충실해 보입니다 **(해석)**. run-002에서 Guided Backprop만 천장에 닿지 않았던 것(기존 ROAD 0.768)과 같은 방향입니다.

## 7. placebo leaked part (기록만, #71)

초록 placebo leaked part의 response는 위 줄부터(+0.007)와 테두리부터(−0.002)를 빼면 추정값이 모두 음수였습니다. 격자(−0.180)와 무작위(−0.160)가 가장 컸고, 되돌아온 몫이 가장 큰 안쪽부터는 −0.029 [−0.061, +0.003]로 작았습니다 **(확인됨: [tables/summary.md](tables/summary.md))**. 3.5절대로 판정에는 쓰지 않습니다. 초록이 마젠타의 보색이라 모델이 반대 부호로 반응할 수 있다는 점은 [#71](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/71)에서 다룹니다.

## 정리

```text
확인된 것   같은 k에서 같은 수의 watermark 칸을 지워도, 기존 ROAD의 response가 모양에 따라 +0.21 ~ +0.59
            H1, H2, H3 지지, 단조 9/9, negative control 평탄
            counterfactual에서도 모양 사이 차이가 있음 (26/36쌍) → response로만 판단
            주 실험은 run-002와 summary.json이 같음 (판정 4행)
해석        차이를 만드는 것은 지운 칸이 남은 watermark에 둘러싸이는 정도 (되돌아온 몫 0.39 ~ 0.85)
            흩어짐보다 "사진과 맞닿느냐": 안쪽부터(한 덩어리)도 격자·무작위만큼 큼
            watermark 안에서는 기존 ROAD가 GB를 맨 앞으로 옮김 (GB–IG, GB–Saliency 뒤집힘, 보조)
한계        메커니즘 실험. 실제 ROAD(사진 전체에서 상위 k%)의 method 순서는 주 실험의 판정으로만 말함
            watermark가 오른쪽 아래 모서리에 고정되어, 사진과 맞닿는 테두리는 윗줄과 왼쪽 열뿐
            k 한 칸이 약 10칸이라 단계가 거침
```

**아직 남은 것**
- 흩어짐과 사진 접촉을 가르는 모양. 예를 들어 테두리를 남기고 안쪽을 위 줄부터 지우는 모양과, 테두리만 흩어 지우는 모양입니다.
- placebo 색 결정(#71) 뒤 placebo 대조를 판정에 넣는 것.

## 부록 A. 브랜치와 파일 위치

| 무엇 | 어디 |
|---|---|
| 이 run의 커밋, 결과, 보고서 | [`run/devkade-watermark-only-run-003`](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/run/devkade-watermark-only-run-003/reports/devkade-watermark-only-run-003) |
| 판정과 요약 | `out/devkade-watermark-only-run-003/analysis/verdict.json`, `summary.json` (`watermark_shapes` 항목) |
| Step 8 그림 | `out/devkade-watermark-only-run-003/analysis/leaked-part-scales.png`, `analysis/shapes/shapes.png` |
| 칸별 기하, 지우는 순서 (git에 없음) | moana 공유 저장소의 `out/devkade-watermark-only-run-003/analysis/shapes/cells.parquet`, `erase-order.npz` |
| 태그 | `runs/devkade-watermark-only-run-003/prereg-v1`, `prereg-v2`, `delta-lock` |
| 인용한 모델 | run-002 (`runs/run-002/delta-lock`의 `models/checkpoints.json`) |

run 브랜치는 main에 병합하지 않습니다(docs/runbook.md "run 브랜치 보관").

## 부록 B. 실행

| 항목 | 값 |
|---|---|
| 장치 | moana-y5, RTX 3090, CPU 56개, 메모리 160G, job 223588 하나 (12시간 8분) |
| 제출 | `scripts/slurm/watermark_shapes.sh` → `watermark_only_job.sh` → `e2e.sh` |
| 단계별 시간 | Step 3 학습 51분, Step 5 2시간 22분, Step 7 6시간 35분, Step 8 7분. 커밋마다 pre-commit 검사 약 15분 |
| run-002 대비 | Step 5 6.3시간 → 2.4시간, Step 7 약 24시간 → 6.6시간 (작업량은 shape 때문에 약 1.5배) |

이 run 전에 고친 것(주 실험 결과와 무관):
- job이 uv 캐시와 임시 파일을 노드의 로컬 디스크에 써서 디스크가 가득 찼습니다. 공유 저장소로 옮겼습니다(`watermark_only_job.sh`).
- pre-commit hook의 pytest가 노드 전체를 받은 job 안에서 CPU 수만큼 작업자를 띄웠습니다. 2개로 줄였습니다([#75](https://github.com/devkade/khu-xai-AI3008-road-leak/pull/75)).
- 몇몇 테스트가 run 브랜치에서 Step이 채운 prereg 값을 보고 실패해, e2e의 커밋이 막혔습니다. 고쳤습니다([#76](https://github.com/devkade/khu-xai-AI3008-road-leak/pull/76)).

## 부록 C. 다시 만들기

run 브랜치의 저장소 루트에서 계산 노드로 실행합니다. `summarize.py`의 기하 표는 git에 없는 `cells.parquet`이 필요합니다.

```bash
srun --ntasks=1 --cpus-per-task=1 --mem=16G --time=00:20:00 -p debug_ce_ugrad \
  ./.venv/bin/python reports/devkade-watermark-only-run-003/scripts/summarize.py devkade-watermark-only-run-003 run-002
srun --ntasks=1 --cpus-per-task=1 --mem=8G --time=00:20:00 -p debug_ce_ugrad \
  ./.venv/bin/python reports/devkade-watermark-only-run-003/scripts/make_figures.py devkade-watermark-only-run-003
```
