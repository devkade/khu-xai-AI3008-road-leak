# ext-pixellens2: 판정과 지표 (out/ext-pixellens2/에서 생성)

- 조건: α 1.0, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **0행**. 5 order-certain pairs, fewer than N=6
- 순서가 확실한 쌍 5개, 불확실한 쌍 1개 (grad_cam – guided_backprop), 뒤집힌 쌍: 없음
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 True
- summary range: k 1~12 (12개)
- placebo 규칙: {'kinds': ['orth', 'gray', 'mean'], 'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 7.77e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 12 | 0.980 | 0.994 |
| negative_control | 4 | 0.007 | 0.010 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.449 | 0.344 | 0.523 | 0.367 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| actual-s0.5 | 0.586 | 0.512 | 0.751 | 0.477 | Grad-CAM < Guided Backprop < Integrated Gradients < Saliency |
| actual-s1 | 0.759 | 0.735 | 0.952 | 0.613 | Grad-CAM < Guided Backprop < Integrated Gradients < Saliency |
| placebo | 0.379 | 0.236 | 0.480 | 0.335 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| placebo-gray | 0.733 | 0.734 | 0.922 | 0.587 | Grad-CAM < Integrated Gradients < Guided Backprop < Saliency |
| placebo-mean | 0.351 | 0.382 | 0.464 | 0.347 | Grad-CAM < Integrated Gradients < Guided Backprop < Saliency |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.133 [+0.124, +0.142] | +0.160 [+0.143, +0.180] | +0.222 [+0.212, +0.232] | +0.105 [+0.095, +0.114] |
| actual-s1 | +0.300 [+0.279, +0.320] | +0.380 [+0.354, +0.404] | +0.429 [+0.391, +0.468] | +0.241 [+0.227, +0.252] |
| placebo | -0.067 [-0.080, -0.054] | -0.103 [-0.123, -0.082] | -0.040 [-0.057, -0.024] | -0.032 [-0.040, -0.024] |
| placebo-gray | +0.275 [+0.255, +0.294] | +0.379 [+0.354, +0.405] | +0.397 [+0.363, +0.432] | +0.215 [+0.202, +0.225] |
| placebo-mean | -0.095 [-0.104, -0.087] | +0.035 [+0.018, +0.053] | -0.057 [-0.070, -0.045] | -0.020 [-0.027, -0.013] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.167 [+0.151, +0.182] | +0.220 [+0.200, +0.239] | +0.206 [+0.171, +0.243] | +0.136 [+0.128, +0.143] |
| placebo (판정용) | +0.367 [+0.341, +0.393] | +0.483 [+0.451, +0.516] | +0.469 [+0.431, +0.509] | +0.273 [+0.254, +0.288] |
| placebo-gray (보조, 평탄 False) | +0.025 [+0.020, +0.031] | +0.001 [-0.006, +0.008] | +0.032 [+0.025, +0.040] | +0.026 [+0.023, +0.030] |
| placebo-mean (보조, 평탄 False) | +0.395 [+0.374, +0.414] | +0.345 [+0.317, +0.373] | +0.486 [+0.452, +0.522] | +0.260 [+0.244, +0.274] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – integrated_gradients | +0.1458 | [+0.076, +0.219] |
| grad_cam – saliency | +0.3386 | [+0.278, +0.400] |
| guided_backprop – integrated_gradients | +0.0243 | [-0.025, +0.068] |
| guided_backprop – saliency | +0.2172 | [+0.174, +0.262] |
| integrated_gradients – saliency | +0.1929 | [+0.168, +0.217] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | -0.0005 | [-0.003, +0.003] |
| random | +0.0046 | [-0.000, +0.010] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| gray | 4935354 | 0.010 | 62.0 |
| mean | 4935406 | 0.000 | 103.7 |
| orth | 4935406 | 0.000 | 1.8 |
