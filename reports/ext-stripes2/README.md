# ext-stripes2 결과 (E3)

**한 줄 요약.** 마젠타·초록 2픽셀 가로 줄무늬 watermark에서, 기존 ROAD의 leaked part는 고양이 확률을 **올리지 않고 조금 내렸습니다**. 사전 등록한 예측 1("되살리는 비율 0.49이니 네 method 모두 양수")은 **틀렸습니다**. 판정은 **0행**(순서가 확실한 쌍 5개 < 6)이라 반전 여부는 판정하지 않습니다.

- 사전 등록: [docs/followup-runs.md](../../docs/followup-runs.md) 5절, 커밋 fb79bdb (run 전에 push).
- 아래 숫자는 [tables/summary.md](tables/summary.md)에서 옮겼고, 그 표는 [scripts/summarize.py](scripts/summarize.py)가 `out/ext-stripes2/`에서 만듭니다 **(확인됨)**. 되살린 비율은 [scripts/fill_figures.py](scripts/fill_figures.py)가 만든 [tables/recovery_by_method.csv](tables/recovery_by_method.csv)에서 옮겼습니다.
- 결론의 범위는 이 run의 조건(가로 줄무늬 2픽셀, 12×12, α 0.5, σ 0.01, pc=100%)입니다.

## 1. 판정

| 항목 | 값 |
|---|---|
| gate | main 12개 모두 1.000, negative control model 4개 0.011~0.026 (모두 통과) |
| Step 3 | α 0.5 (단일 후보), summary range k 3~11 (9개) |
| 순서가 확실한 쌍 | 5개. Grad-CAM–IG는 counterfactual에서 순서가 불확실(차이 95% 구간 [−0.108, +0.056]) |
| 판정 | **0행** "순서가 확실한 쌍이 N=6보다 적어 판정하지 않음" |
| 참고: 확실한 5쌍의 뒤집힘 | 0개 |

## 2. 점수

ROAD 정답률(summary range 평균)은 낮을수록 그 method가 좋습니다.

| 조건 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| counterfactual imputation (leaked part 없음) | 0.119 | 0.563 | 0.595 | 0.823 |
| actual imputation (기존 ROAD, scale 1) | 0.079 | 0.502 | 0.582 | 0.812 |
| placebo: orth (판정용) | 0.151 | 0.627 | 0.616 | 0.843 |

![scores](figures/2_scores.png)

- 기존 ROAD는 네 method를 모두 조금 좋게(정답률을 낮게) 보여 주지만, 확실한 다섯 쌍의 순서는 그대로입니다.

![curves by fill](figures/1_curves_by_fill.png)

## 3. response와 사전 등록 예측

![responses](figures/3_responses.png)

| 조건 | IG | GB | Saliency | Grad-CAM |
|---|---|---|---|---|
| 실제 leaked part, scale 0.5 | −0.003 | −0.023 | −0.004 | −0.026 |
| 실제 leaked part, scale 1 (95% 구간) | −0.009 [−0.027, +0.009] | −0.035 [−0.050, −0.022] | −0.010 [−0.034, +0.011] | −0.046 [−0.077, −0.014] |
| placebo: orth, 파랑 기준 (90% 구간) | +0.019 [+0.001, +0.037] | +0.031 [+0.022, +0.040] | +0.020 [+0.008, +0.032] | +0.058 [+0.028, +0.088] |
| negative control model (shortcut-first / random, scale 1) | −0.018 / −0.003 | | | |

**예측 1 (네 method 모두 95% 하한 > 0): 틀렸습니다 (확인됨).** 사전 등록의 읽는 규칙대로 셉니다.
- Guided Backprop, Grad-CAM: 95% 상한 < 0, **방향이 틀림**.
- Integrated Gradients, Saliency: 95% 구간이 0을 포함, **맞히지도 틀리지도 않음**.
- 그래서 사전 등록 문장 그대로 "되살리는 비율로 방향을 예측하는 설명은 이 모양에서 틀렸다"고 씁니다.

**예측 2 (네 method의 되살린 비율이 체커보드보다 큼): 맞았습니다 (확인됨).** 지운 shortcut 칸에서 원래 무늬 방향으로 되살린 비율의 summary range 평균입니다(검증 사진 200장 × main 모델 3개, ext-checker2 보고서와 같은 스크립트).

| method | ext-stripes2 (k 3~11) | ext-checker2 (k 4~13) |
|---|---|---|
| Grad-CAM | +0.180 | +0.091 |
| Integrated Gradients | +0.165 | −0.111 |
| Saliency | +0.150 | −0.104 |
| Guided Backprop | −0.029 | −0.053 |

- 되살린 비율은 체커보드보다 커졌는데 response는 양수가 되지 않았습니다. 특히 Grad-CAM은 되살린 비율이 가장 크면서 response가 가장 음수입니다(−0.046).

**크기.** response는 −0.05~0으로 ext-alpha03(+0.37~+0.53)이나 ext-checker2(IG −0.170)보다 훨씬 작습니다. 판정용 orth placebo는 반대 방향(+0.02~+0.06)이고 ±0.03 밖인 method가 셋입니다. negative control model의 shortcut-first는 −0.018 [−0.024, −0.012](90%)로 ±0.03 안이지만 0은 아닙니다.

![watermark zoom](figures/7_watermark_zoom.png)

- 그림 7(테스트 사진 60000, main-000, k 10%): Guided Backprop과 Grad-CAM은 줄 몇 개를 통째로 지우고, NLI는 그 자리를 위아래 남은 줄의 색(주로 초록)으로 채웁니다. 지운 칸이 마젠타·초록이 번갈아 나오는 무늬가 아니라 초록 덩어리가 됩니다. leaked part(다섯째 열)도 대부분 초록 한 색입니다 **(확인됨: 그림)**.

**(해석)** 줄무늬의 지운 칸을 NLI가 채우면 2픽셀 줄의 일부 방향 성분은 되살아나지만(모델 없이 잰 비율 0.49), 모델이 쓰는 단서는 "마젠타와 초록이 2픽셀마다 번갈아 나오는 무늬"이고 매끈하게 번진 색은 그 단서를 거의 주지 않는 것으로 보입니다. 픽셀 공간에서 같은 방향으로 되살아난 양이 모델이 보는 shortcut의 양과 같지 않다는 뜻이고, 되살리는 비율 하나로 방향을 예측하는 설명은 이 run으로 약해졌습니다.

## 4. 이 run이 #81에 답하는 것

- B4("방향을 미리 맞힐 수 있나"): 미리 적은 방향이 틀렸습니다. 지금까지의 "되살리면 양수, 못 되살리면 음수" 설명은 단색과 Pixel Lens, 체커보드에 사후로 맞춘 것이고, 새 모양에서는 예측력이 없었습니다.
- 판정 0행이라 이 run은 "기존 ROAD가 method order를 바꾼다"는 주장에 증거를 더하지도 빼지도 않습니다.
