# wl-dots: 판정과 지표 (out/wl-dots/에서 생성)

- 조건: α 0.3, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **4행**. at least one method's response is above zero with Holm, and no order-certain pair reversed
- 순서가 확실한 쌍 6개, 불확실한 쌍 0개 (없음), 뒤집힌 쌍: 없음
- 1행 조건: 단조 False, placebo 평탄 False, negative control 평탄 False
- summary range: k 4~35 (28개)
- placebo 규칙: {'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 8.88e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 4 | 0.998 | 1.000 |
| negative_control | 4 | 0.016 | 0.027 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.483 | 0.094 | 0.378 | 0.940 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |
| actual-s0.5 | 0.493 | 0.099 | 0.401 | 0.940 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |
| actual-s1 | 0.512 | 0.106 | 0.431 | 0.941 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |
| placebo | 0.440 | 0.086 | 0.341 | 0.943 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.010 [+0.008, +0.012] | +0.005 [+0.002, +0.008] | +0.021 [+0.015, +0.027] | +0.000 [-0.003, +0.003] |
| actual-s1 | +0.029 [+0.025, +0.032] | +0.012 [+0.005, +0.018] | +0.050 [+0.035, +0.062] | +0.000 [-0.004, +0.004] |
| placebo | -0.040 [-0.050, -0.028] | -0.007 [-0.012, -0.003] | -0.034 [-0.045, -0.024] | +0.006 [-0.003, +0.013] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.019 [+0.016, +0.022] | +0.007 [+0.003, +0.011] | +0.028 [+0.020, +0.036] | +0.000 [-0.001, +0.002] |
| placebo (판정용) | +0.068 [+0.054, +0.080] | +0.019 [+0.008, +0.030] | +0.084 [+0.059, +0.107] | -0.005 [-0.017, +0.008] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.8342 | [+0.783, +0.885] |
| grad_cam – integrated_gradients | +0.4287 | [+0.231, +0.627] |
| grad_cam – saliency | +0.5096 | [+0.301, +0.719] |
| guided_backprop – integrated_gradients | +0.4055 | [+0.257, +0.552] |
| guided_backprop – saliency | +0.3246 | [+0.165, +0.484] |
| integrated_gradients – saliency | +0.0809 | [+0.062, +0.097] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | 측정 없음 (그 ranking에서 exposure인 k가 없음) | |
| random | -0.0221 | [-0.026, -0.018] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4037910 | 0.440 | 2.3 |
