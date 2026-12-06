# wl-corners: 판정과 지표 (out/wl-corners/에서 생성)

- 조건: α 0.3, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **0행**. 5 order-certain pairs, fewer than N=6
- 순서가 확실한 쌍 5개, 불확실한 쌍 1개 (grad_cam – integrated_gradients), 뒤집힌 쌍: 없음
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 True
- summary range: k 4~21 (18개)
- placebo 규칙: {'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 7.77e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 4 | 0.998 | 1.000 |
| negative_control | 4 | 0.012 | 0.017 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.440 | 0.036 | 0.596 | 0.454 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |
| actual-s0.5 | 0.792 | 0.127 | 0.847 | 0.509 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| actual-s1 | 0.984 | 0.448 | 0.984 | 0.564 | Guided Backprop < Grad-CAM < Saliency < Integrated Gradients |
| placebo | 0.186 | 0.010 | 0.353 | 0.396 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.339 [+0.301, +0.395] | +0.089 [+0.066, +0.109] | +0.249 [+0.219, +0.280] | +0.057 [+0.051, +0.065] |
| actual-s1 | +0.557 [+0.505, +0.611] | +0.395 [+0.334, +0.471] | +0.411 [+0.356, +0.465] | +0.112 [+0.103, +0.122] |
| placebo | -0.231 [-0.262, -0.200] | -0.026 [-0.032, -0.017] | -0.224 [-0.265, -0.196] | -0.061 [-0.067, -0.055] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.218 [+0.180, +0.269] | +0.306 [+0.260, +0.369] | +0.162 [+0.130, +0.195] | +0.055 [+0.052, +0.058] |
| placebo (판정용) | +0.788 [+0.733, +0.848] | +0.421 [+0.351, +0.503] | +0.635 [+0.565, +0.705] | +0.173 [+0.160, +0.188] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.1154 | [+0.023, +0.217] |
| grad_cam – saliency | +0.4202 | [+0.345, +0.505] |
| guided_backprop – integrated_gradients | +0.5357 | [+0.447, +0.608] |
| guided_backprop – saliency | +0.5355 | [+0.446, +0.610] |
| integrated_gradients – saliency | -0.0001 | [-0.005, +0.006] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0052 | [+0.003, +0.007] |
| random | +0.0041 | [+0.001, +0.007] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4054924 | 0.452 | 2.3 |
