# ext-alpha03-pl: 판정과 지표 (out/ext-alpha03-pl/에서 생성)

- 조건: α 0.3, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **2행**. 1 order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); the controls do not behave as predicted, so the cause is not attributed
- 순서가 확실한 쌍 5개, 불확실한 쌍 1개 (grad_cam – saliency), 뒤집힌 쌍: grad_cam – integrated_gradients
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 True
- summary range: k 5~20 (16개)
- placebo 규칙: {'kinds': ['black'], 'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 7.77e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 12 | 0.996 | 1.000 |
| negative_control | 4 | 0.006 | 0.014 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.464 | 0.089 | 0.627 | 0.542 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |
| actual-s0.5 | 0.767 | 0.240 | 0.847 | 0.768 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |
| actual-s1 | 0.962 | 0.665 | 0.978 | 0.919 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| placebo | 0.403 | 0.078 | 0.563 | 0.461 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.289 [+0.263, +0.315] | +0.140 [+0.103, +0.179] | +0.219 [+0.195, +0.241] | +0.224 [+0.201, +0.249] |
| actual-s1 | +0.501 [+0.462, +0.546] | +0.529 [+0.457, +0.595] | +0.366 [+0.300, +0.433] | +0.379 [+0.345, +0.416] |
| placebo | -0.059 [-0.095, -0.028] | -0.010 [-0.016, -0.005] | -0.062 [-0.083, -0.041] | -0.081 [-0.097, -0.065] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.212 [+0.161, +0.268] | +0.390 [+0.349, +0.424] | +0.147 [+0.101, +0.199] | +0.155 [+0.136, +0.175] |
| placebo (판정용) | +0.560 [+0.516, +0.602] | +0.539 [+0.463, +0.610] | +0.427 [+0.369, +0.486] | +0.459 [+0.423, +0.500] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.2543 | [+0.181, +0.336] |
| grad_cam – integrated_gradients | -0.0431 | [-0.057, -0.031] **뒤집힘** |
| guided_backprop – integrated_gradients | +0.2974 | [+0.224, +0.375] |
| guided_backprop – saliency | +0.3133 | [+0.234, +0.399] |
| integrated_gradients – saliency | +0.0159 | [+0.006, +0.027] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0015 | [-0.004, +0.006] |
| random | +0.0056 | [+0.001, +0.010] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4875232 | 0.442 | 1766.4 |
