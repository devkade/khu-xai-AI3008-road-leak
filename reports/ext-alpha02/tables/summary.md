# ext-alpha02: 판정과 지표 (out/ext-alpha02/에서 생성)

- 조건: α 0.2, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **0행**. 5 order-certain pairs, fewer than N=6
- 순서가 확실한 쌍 5개, 불확실한 쌍 1개 (integrated_gradients – saliency), 뒤집힌 쌍: grad_cam – integrated_gradients, grad_cam – saliency
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 True
- summary range: k 4~20 (17개)
- placebo 규칙: {'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 6.66e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 4 | 0.998 | 1.000 |
| negative_control | 4 | 0.004 | 0.007 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.349 | 0.085 | 0.395 | 0.642 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |
| actual-s0.5 | 0.575 | 0.211 | 0.633 | 0.743 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |
| actual-s1 | 0.857 | 0.596 | 0.885 | 0.826 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| placebo | 0.217 | 0.043 | 0.242 | 0.573 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.210 [+0.165, +0.242] | +0.118 [+0.076, +0.177] | +0.222 [+0.179, +0.263] | +0.101 [+0.071, +0.124] |
| actual-s1 | +0.487 [+0.406, +0.558] | +0.469 [+0.395, +0.549] | +0.478 [+0.380, +0.548] | +0.185 [+0.144, +0.214] |
| placebo | -0.121 [-0.184, -0.057] | -0.039 [-0.078, -0.010] | -0.141 [-0.196, -0.079] | -0.067 [-0.096, -0.029] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.276 [+0.184, +0.329] | +0.351 [+0.318, +0.382] | +0.255 [+0.170, +0.333] | +0.084 [+0.073, +0.092] |
| placebo (판정용) | +0.608 [+0.533, +0.679] | +0.509 [+0.406, +0.627] | +0.618 [+0.538, +0.698] | +0.251 [+0.172, +0.309] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.2293 | [+0.163, +0.308] |
| grad_cam – integrated_gradients | -0.0312 | [-0.054, -0.012] **뒤집힘** |
| grad_cam – saliency | -0.0595 | [-0.080, -0.040] **뒤집힘** |
| guided_backprop – integrated_gradients | +0.2605 | [+0.204, +0.326] |
| guided_backprop – saliency | +0.2888 | [+0.215, +0.379] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0024 | [-0.002, +0.006] |
| random | +0.0030 | [-0.000, +0.006] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4057128 | 0.422 | 2.3 |
