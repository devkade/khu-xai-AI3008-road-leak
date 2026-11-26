# ext-sigma01c: 판정과 지표 (out/ext-sigma01c/에서 생성)

- 조건: α 0.5, σ 0.1, watermark 12×12, 사진 1000장
- 판정: **4행**. at least one method's response is above zero with Holm, and no order-certain pair reversed
- 순서가 확실한 쌍 6개, 불확실한 쌍 0개 (없음), 뒤집힌 쌍: 없음
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 True
- summary range: k 3~17 (15개)
- placebo 규칙: {'kinds': ['black'], 'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 1.11e-15

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 12 | 1.000 | 1.000 |
| negative_control | 4 | 0.011 | 0.024 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.633 | 0.166 | 0.920 | 0.362 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| actual-s0.5 | 0.905 | 0.329 | 0.981 | 0.793 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| actual-s1 | 0.997 | 0.752 | 0.999 | 0.996 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| placebo | 0.529 | 0.150 | 0.878 | 0.249 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.274 [+0.243, +0.306] | +0.160 [+0.143, +0.178] | +0.073 [+0.047, +0.103] | +0.415 [+0.368, +0.460] |
| actual-s1 | +0.388 [+0.334, +0.445] | +0.560 [+0.528, +0.593] | +0.098 [+0.062, +0.142] | +0.648 [+0.587, +0.705] |
| placebo | -0.102 [-0.127, -0.079] | -0.016 [-0.025, -0.007] | -0.048 [-0.066, -0.030] | -0.103 [-0.120, -0.087] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.114 [+0.084, +0.145] | +0.400 [+0.379, +0.421] | +0.025 [+0.014, +0.039] | +0.233 [+0.190, +0.276] |
| placebo (판정용) | +0.490 [+0.433, +0.554] | +0.576 [+0.542, +0.612] | +0.145 [+0.095, +0.203] | +0.751 [+0.685, +0.811] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.2444 | [+0.198, +0.289] |
| grad_cam – integrated_gradients | +0.0009 | [-0.000, +0.002] |
| grad_cam – saliency | +0.0025 | [+0.001, +0.004] |
| guided_backprop – integrated_gradients | +0.2452 | [+0.199, +0.291] |
| guided_backprop – saliency | +0.2469 | [+0.200, +0.293] |
| integrated_gradients – saliency | +0.0017 | [+0.001, +0.003] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0029 | [-0.002, +0.008] |
| random | +0.0086 | [+0.002, +0.014] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4859022 | 0.425 | 3333.9 |
