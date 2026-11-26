# ext-stripes2: 판정과 지표 (out/ext-stripes2/에서 생성)

- 조건: α 0.5, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **0행**. 5 order-certain pairs, fewer than N=6
- 순서가 확실한 쌍 5개, 불확실한 쌍 1개 (grad_cam – integrated_gradients), 뒤집힌 쌍: 없음
- 1행 조건: 단조 False, placebo 평탄 False, negative control 평탄 True
- summary range: k 3~11 (9개)
- placebo 규칙: {'kinds': ['orth'], 'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 8.88e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 12 | 1.000 | 1.000 |
| negative_control | 4 | 0.011 | 0.026 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.595 | 0.119 | 0.823 | 0.563 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| actual-s0.5 | 0.590 | 0.093 | 0.818 | 0.527 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| actual-s1 | 0.582 | 0.079 | 0.812 | 0.502 | Guided Backprop < Grad-CAM < Integrated Gradients < Saliency |
| placebo | 0.616 | 0.151 | 0.843 | 0.627 | Guided Backprop < Integrated Gradients < Grad-CAM < Saliency |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | -0.003 [-0.014, +0.008] | -0.023 [-0.034, -0.014] | -0.004 [-0.017, +0.008] | -0.026 [-0.047, -0.006] |
| actual-s1 | -0.009 [-0.027, +0.009] | -0.035 [-0.050, -0.022] | -0.010 [-0.034, +0.011] | -0.046 [-0.077, -0.014] |
| placebo | +0.019 [-0.003, +0.040] | +0.031 [+0.020, +0.042] | +0.020 [+0.005, +0.034] | +0.058 [+0.021, +0.093] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | -0.006 [-0.013, +0.001] | -0.012 [-0.017, -0.007] | -0.006 [-0.018, +0.004] | -0.020 [-0.032, -0.007] |
| placebo (판정용) | -0.028 [-0.062, +0.008] | -0.066 [-0.088, -0.044] | -0.031 [-0.064, +0.003] | -0.104 [-0.151, -0.054] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.4236 | [+0.361, +0.495] |
| grad_cam – saliency | +0.3097 | [+0.222, +0.396] |
| guided_backprop – integrated_gradients | +0.5037 | [+0.426, +0.574] |
| guided_backprop – saliency | +0.7334 | [+0.647, +0.800] |
| integrated_gradients – saliency | +0.2297 | [+0.176, +0.285] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | -0.0180 | [-0.025, -0.010] |
| random | -0.0027 | [-0.008, +0.002] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4907920 | 0.077 | 20.5 |
