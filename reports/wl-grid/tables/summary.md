# wl-grid: 판정과 지표 (out/wl-grid/에서 생성)

- 조건: α 0.3, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **0행**. 5 order-certain pairs, fewer than N=6
- 순서가 확실한 쌍 5개, 불확실한 쌍 1개 (integrated_gradients – saliency), 뒤집힌 쌍: 없음
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 False
- summary range: k 12~35 (20개)
- placebo 규칙: {'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 6.66e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 4 | 0.998 | 1.000 |
| negative_control | 4 | 0.004 | 0.010 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.655 | 0.001 | 0.704 | 0.990 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |
| actual-s0.5 | 0.822 | 0.006 | 0.868 | 0.991 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |
| actual-s1 | 0.935 | 0.034 | 0.962 | 0.993 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |
| placebo | 0.317 | 0.000 | 0.370 | 0.988 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.170 [+0.149, +0.194] | +0.007 [+0.004, +0.012] | +0.172 [+0.160, +0.187] | +0.003 [+0.002, +0.004] |
| actual-s1 | +0.295 [+0.249, +0.350] | +0.037 [+0.023, +0.052] | +0.281 [+0.262, +0.299] | +0.006 [+0.004, +0.008] |
| placebo | -0.320 [-0.342, -0.293] | -0.002 [-0.004, -0.001] | -0.309 [-0.337, -0.274] | -0.006 [-0.008, -0.004] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.125 [+0.099, +0.157] | +0.029 [+0.019, +0.041] | +0.108 [+0.096, +0.121] | +0.003 [+0.002, +0.004] |
| placebo (판정용) | +0.615 [+0.581, +0.650] | +0.039 [+0.024, +0.056] | +0.590 [+0.560, +0.623] | +0.012 [+0.008, +0.016] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.9585 | [+0.941, +0.975] |
| grad_cam – integrated_gradients | +0.0577 | [+0.040, +0.077] |
| grad_cam – saliency | +0.0305 | [+0.021, +0.041] |
| guided_backprop – integrated_gradients | +0.9008 | [+0.878, +0.931] |
| guided_backprop – saliency | +0.9280 | [+0.902, +0.952] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0006 | [-0.002, +0.003] |
| random | -0.0457 | [-0.061, -0.032] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4114856 | 0.434 | 2.3 |
