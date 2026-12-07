# ext-alpha005: 판정과 지표 (out/ext-alpha005/에서 생성)

- 조건: α 0.05, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **4행**. at least one method's response is above zero with Holm, and no order-certain pair reversed
- 순서가 확실한 쌍 6개, 불확실한 쌍 0개 (없음), 뒤집힌 쌍: 없음
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 True
- summary range: k 2~10 (9개)
- placebo 규칙: {'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 5.55e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 4 | 0.974 | 0.984 |
| negative_control | 4 | 0.001 | 0.001 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.388 | 0.201 | 0.338 | 0.926 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |
| actual-s0.5 | 0.537 | 0.382 | 0.502 | 0.938 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |
| actual-s1 | 0.715 | 0.692 | 0.708 | 0.949 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |
| placebo | 0.259 | 0.103 | 0.199 | 0.906 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.140 [+0.129, +0.152] | +0.168 [+0.133, +0.205] | +0.154 [+0.142, +0.166] | +0.014 [+0.011, +0.017] |
| actual-s1 | +0.311 [+0.299, +0.325] | +0.463 [+0.416, +0.511] | +0.350 [+0.332, +0.367] | +0.027 [+0.021, +0.033] |
| placebo | -0.121 [-0.146, -0.103] | -0.092 [-0.133, -0.056] | -0.131 [-0.160, -0.110] | -0.023 [-0.027, -0.018] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.171 [+0.166, +0.176] | +0.296 [+0.274, +0.324] | +0.196 [+0.184, +0.207] | +0.013 [+0.010, +0.016] |
| placebo (판정용) | +0.433 [+0.404, +0.468] | +0.555 [+0.473, +0.639] | +0.481 [+0.449, +0.516] | +0.049 [+0.039, +0.060] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.2573 | [+0.174, +0.330] |
| grad_cam – integrated_gradients | +0.2343 | [+0.179, +0.285] |
| grad_cam – saliency | +0.2416 | [+0.190, +0.281] |
| guided_backprop – integrated_gradients | +0.0230 | [-0.008, +0.050] |
| guided_backprop – saliency | +0.0157 | [-0.026, +0.056] |
| integrated_gradients – saliency | +0.0073 | [-0.011, +0.028] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0009 | [-0.000, +0.002] |
| random | -0.0001 | [-0.001, +0.000] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4079446 | 0.447 | 2.3 |
