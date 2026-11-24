# ext-checker2: 판정과 지표 (out/ext-checker2/에서 생성)

- 조건: α 0.5, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **2행**. 1 order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); the controls do not behave as predicted, so the cause is not attributed
- 순서가 확실한 쌍 6개, 불확실한 쌍 0개 (없음), 뒤집힌 쌍: grad_cam – integrated_gradients
- 1행 조건: 단조 False, placebo 평탄 False, negative control 평탄 True
- summary range: k 4~13 (10개)
- placebo 규칙: {'kinds': ['orth', 'gray', 'mean'], 'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 8.88e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 12 | 1.000 | 1.000 |
| negative_control | 4 | 0.006 | 0.008 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.413 | 0.021 | 0.566 | 0.336 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| actual-s0.5 | 0.309 | 0.009 | 0.503 | 0.335 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |
| actual-s1 | 0.230 | 0.006 | 0.446 | 0.322 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |
| placebo | 0.508 | 0.046 | 0.659 | 0.372 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| placebo-gray | 0.373 | 0.021 | 0.618 | 0.377 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |
| placebo-mean | 0.354 | 0.017 | 0.586 | 0.354 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | -0.097 [-0.119, -0.077] | -0.011 [-0.015, -0.007] | -0.059 [-0.071, -0.047] | -0.000 [-0.007, +0.008] |
| actual-s1 | -0.170 [-0.200, -0.142] | -0.015 [-0.020, -0.010] | -0.111 [-0.130, -0.092] | -0.013 [-0.024, -0.001] |
| placebo | +0.090 [+0.074, +0.104] | +0.025 [+0.012, +0.043] | +0.088 [+0.071, +0.103] | +0.034 [-0.009, +0.075] |
| placebo-gray | -0.038 [-0.060, -0.017] | +0.000 [-0.003, +0.002] | +0.050 [+0.040, +0.059] | +0.039 [+0.025, +0.055] |
| placebo-mean | -0.057 [-0.075, -0.038] | -0.003 [-0.005, -0.001] | +0.019 [+0.013, +0.026] | +0.017 [+0.011, +0.023] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | -0.072 [-0.083, -0.062] | -0.004 [-0.006, -0.002] | -0.052 [-0.060, -0.045] | -0.013 [-0.018, -0.008] |
| placebo (판정용) | -0.259 [-0.288, -0.231] | -0.040 [-0.059, -0.026] | -0.199 [-0.224, -0.171] | -0.047 [-0.084, -0.008] |
| placebo-gray (보조, 평탄 False) | -0.132 [-0.153, -0.112] | -0.015 [-0.021, -0.010] | -0.161 [-0.181, -0.142] | -0.052 [-0.059, -0.045] |
| placebo-mean (보조, 평탄 False) | -0.113 [-0.134, -0.096] | -0.012 [-0.016, -0.008] | -0.130 [-0.148, -0.114] | -0.030 [-0.041, -0.019] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.3167 | [+0.262, +0.368] |
| grad_cam – integrated_gradients | -0.0926 | [-0.153, -0.034] **뒤집힘** |
| grad_cam – saliency | +0.1241 | [+0.073, +0.177] |
| guided_backprop – integrated_gradients | +0.2240 | [+0.178, +0.273] |
| guided_backprop – saliency | +0.4407 | [+0.375, +0.511] |
| integrated_gradients – saliency | +0.2167 | [+0.172, +0.259] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0001 | [-0.003, +0.003] |
| random | -0.0034 | [-0.010, +0.003] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| gray | 4905176 | 0.396 | 433.8 |
| mean | 4905176 | 0.050 | 1044.5 |
| orth | 4905176 | 0.010 | 19.6 |
