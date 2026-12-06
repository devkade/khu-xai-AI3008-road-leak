# ext-alpha01: 판정과 지표 (out/ext-alpha01/에서 생성)

- 조건: α 0.1, σ 0.01, watermark 12×12, 사진 1000장
- 판정: **4행**. at least one method's response is above zero with Holm, and no order-certain pair reversed
- 순서가 확실한 쌍 5개, 불확실한 쌍 1개 (integrated_gradients – saliency), 뒤집힌 쌍: 없음
- 1행 조건: 단조 True, placebo 평탄 False, negative control 평탄 True
- summary range: k 2~15 (14개)
- placebo 규칙: {'measure': 'l2_total_on_erased'}
- Step 7 self check 최대 차이 6.66e-16

## gate

| 역할 | 모델 수 | gate 최소 | gate 최대 |
|---|---|---|---|
| main | 4 | 0.996 | 0.998 |
| negative_control | 4 | 0.001 | 0.002 |

## ROAD 정답률 (main 모델, summary range 평균; 낮을수록 그 method가 좋음)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM | 순서 (좋은 것부터) |
|---|---|---|---|---|---|
| counterfactual | 0.342 | 0.145 | 0.318 | 0.874 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |
| actual-s0.5 | 0.502 | 0.276 | 0.506 | 0.899 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |
| actual-s1 | 0.748 | 0.637 | 0.760 | 0.920 | Guided Backprop < Integrated Gradients < Saliency < Grad-CAM |
| placebo | 0.248 | 0.101 | 0.192 | 0.835 | Guided Backprop < Saliency < Integrated Gradients < Grad-CAM |

## response (고양이 확률 변화, main 모델, 95% 구간)

| 조건 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| actual-s0.5 | +0.151 [+0.136, +0.171] | +0.122 [+0.091, +0.154] | +0.174 [+0.160, +0.186] | +0.028 [+0.025, +0.032] |
| actual-s1 | +0.383 [+0.361, +0.409] | +0.457 [+0.406, +0.511] | +0.417 [+0.393, +0.440] | +0.052 [+0.046, +0.059] |
| placebo | -0.090 [-0.116, -0.072] | -0.043 [-0.067, -0.018] | -0.120 [-0.134, -0.103] | -0.041 [-0.051, -0.033] |

## 대조와의 차이 (scale 1 response − 대조 response, 95% 구간)

| 대조 | Integrated Gradients | Guided Backprop | Saliency | Grad-CAM |
|---|---|---|---|---|
| scale 0.5 (scale 1 − scale 0.5) | +0.233 [+0.223, +0.242] | +0.335 [+0.313, +0.359] | +0.243 [+0.231, +0.255] | +0.024 [+0.021, +0.028] |
| placebo (판정용) | +0.473 [+0.434, +0.523] | +0.500 [+0.430, +0.575] | +0.537 [+0.498, +0.573] | +0.093 [+0.084, +0.102] |

## order margin (순서가 확실한 쌍, 95% 구간; 음수면 뒤집힘)

| 쌍 | 추정 | 95% 구간 |
|---|---|---|
| grad_cam – guided_backprop | +0.2830 | [+0.232, +0.362] |
| grad_cam – integrated_gradients | +0.1723 | [+0.117, +0.227] |
| grad_cam – saliency | +0.1604 | [+0.126, +0.203] |
| guided_backprop – integrated_gradients | +0.1107 | [+0.072, +0.150] |
| guided_backprop – saliency | +0.1226 | [+0.091, +0.161] |

## negative control model response (scale 1, 95% 구간)

| ranking | 추정 | 95% 구간 |
|---|---|---|
| shortcut_first | +0.0019 | [-0.000, +0.004] |
| random | -0.0003 | [-0.001, +0.001] |

## placebo 크기 맞춤 배수 r (Step 7 기록; 최소와 최대만 저장됨)

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| placebo | 4070670 | 0.428 | 2.2 |
