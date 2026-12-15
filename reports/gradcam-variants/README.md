# Grad-CAM 심층 검증: 구현 민감도(nearest vs bilinear, ReLU)와 공간 산발성 사다리

> 상태: **탐색 (exploratory).** 완료된 단색 마젠타 watermark 조건(`α=0.2`, `12×12`, `bottom_right`, `pc=100%`)의 main 모델 **12개**와 negative control 모델 **4개**, 테스트 고양이 사진 1,000장, `σ=0.01`, `noise_seeds=[2, 3]`에서 Grad-CAM 변형 8종과 픽셀 기준선 3종을 동일한 `float64` NLI 채움과 짝지어 비교했습니다. 기존 `out/`과 사전 등록 판정은 변경하지 않습니다.

## 1. 왜 이 실험을 했는가

기존 메인 실험에서 확인된 순위 역전 4쌍(`GC–IG` 3쌍, `GC–Sal` 1쌍)은 모두 `Grad-CAM`이 포함된 쌍이었습니다. 이에 대해 두 가지 핵심 의문이 남습니다.

1. **구현 민감도 검증 (`nearest` vs `bilinear`, `ReLU=False` vs `True`)**: 기존 저장소(`src/roadleak/attribution/methods.py`)는 Captum 기본값인 `interpolate_mode='nearest'`와 `relu_attributions=False`를 사용합니다. `layer4 (4×4)`를 `nearest`로 `32×32`에 확대하면 `8×8` 칸 64픽셀 전체가 정확히 동점이 되어, `erased_region`의 동점 깨기 난수(`tie_seed`)가 블록 내부를 무작위로 파편화합니다. 원 논문(Selvaraju et al., 2017) 표준인 **`bilinear` + `ReLU=True`**로 바꿔 연속 덩어리로 지웠을 때도 누출과 순위 역전이 유지되는지 확인해야 합니다.
2. **원인 메커니즘 분리 (공간 산발성 사다리 + `Guided Grad-CAM`)**: `Grad-CAM`의 위치 정보(지역화)를 그대로 유지한 채 해상도만 높이거나(`layer4 → layer3 → layer2`), `Guided Grad-CAM`(= `Grad-CAM layer4(bilinear, ReLU) × Guided Backprop`)으로 픽셀만 점박이처럼 흩어 놓았을 때 누출과 순위가 `IG`/`Saliency` 쪽으로 이동하는지 직접 검증합니다.

## 2. 핵심 요약

- **자체 검증**: `gc_l4_nearest_norelu` vs 저장소 `methods.attribution_maps` 최대 오차 `0.00e+00`, 100셀 선형 분해 항등식(`z_act == z_cf + L_M(δ)`) 최대 오차 `6.66e-16` (< 1e-9), kept region 변형 `0.0`.
- **2×2 구현 민감도 (`k=4..20%`)**:
  - 기존 저장소 기본값(`gc_l4_nearest_norelu`): 경계 동점 깨기 발생률 **100.0%**, 이웃 남은 비율 **19.4%**, 누출 response ΔP **+21.77%p [+20.31, +23.07]**.
  - 원 논문 표준(`gc_l4_bilinear_relu`): 경계 동점 깨기 발생률 **21.6%**, 이웃 남은 비율 **10.0%**, 누출 response ΔP **+23.38%p [+20.95, +26.16]**.
- **공간 산발성 메커니즘 (`Guided Grad-CAM`)**: `gc_l4_bilinear_relu`와 동일한 위치 가중치에 `Guided Backprop`만 곱한 `guided_grad_cam`은 이웃 남은 비율이 **10.0% → 30.1%**로 뛰고, 누출 response ΔP도 **+23.38%p [+20.95, +26.16] → +41.24%p [+34.29, +48.32]**로 변화합니다 (참고: `IG` **+47.35%p [+43.92, +50.77]**, `Saliency` **+48.35%p [+43.88, +53.10]**).

## 3. 방법별 요약표 (Summary Range `k=4..20%`, Main 모델 평균)

| Ranking | CF Acc (%) | Actual Acc (%) | ΔP (95% CI, %p) | WM Cov (%) | Kept Nbr (%) | Bnd Tie (%) | Leak L2 | Neg Ctrl ΔP (90% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gc_l4_nearest_norelu` | 64.55 | 86.31 | +21.77 [+20.31, +23.07] | 49.8 | 19.4 | 100.0 | 1.366 | +0.21 [-0.08, +0.50] |
| `gc_l4_nearest_relu` | 64.55 | 86.31 | +21.77 [+20.31, +23.07] | 49.8 | 19.4 | 100.0 | 1.366 | +0.21 [-0.08, +0.50] |
| `gc_l4_bilinear_norelu` | 38.54 | 62.41 | +23.38 [+20.95, +26.16] | 66.0 | 10.0 | 21.6 | 1.118 | +0.18 [-0.17, +0.55] |
| `gc_l4_bilinear_relu` | 38.54 | 62.41 | +23.38 [+20.95, +26.16] | 66.0 | 10.0 | 21.6 | 1.118 | +0.18 [-0.18, +0.55] |
| `gc_l3_nearest_norelu` | 75.75 | 80.46 | +4.53 [+1.94, +7.28] | 40.6 | 20.8 | 94.1 | 1.058 | +0.23 [-0.11, +0.57] |
| `gc_l3_bilinear_relu` | 69.87 | 83.91 | +13.86 [+9.64, +17.87] | 46.0 | 17.2 | 12.6 | 1.175 | +0.23 [-0.07, +0.55] |
| `gc_l2_bilinear_relu` | 36.57 | 75.91 | +37.21 [+28.91, +44.22] | 34.4 | 28.6 | 0.8 | 0.894 | +0.18 [-0.01, +0.40] |
| `guided_grad_cam` | 6.59 | 50.87 | +41.24 [+34.29, +48.32] | 53.2 | 30.1 | 0.0 | 1.164 | -0.08 [-0.30, +0.13] |
| `integrated_gradients` | 36.58 | 85.79 | +47.35 [+43.92, +50.77] | 33.5 | 47.0 | 0.0 | 1.172 | +0.08 [-0.12, +0.28] |
| `saliency` | 40.37 | 89.95 | +48.35 [+43.88, +53.10] | 34.8 | 52.4 | 0.0 | 1.193 | +0.01 [-0.18, +0.17] |
| `guided_backprop` | 9.00 | 58.71 | +46.06 [+38.96, +53.04] | 45.0 | 37.4 | 0.0 | 1.052 | -0.06 [-0.25, +0.12] |

## 4. 순위 역전 비교표: Grad-CAM 변형 vs `IG` / `Saliency`

양수 order margin은 counterfactual 순서 유지, **음수(95% 상한 < 0 및 Holm 보정 통과)**는 실제 ROAD에서 순서 역전을 뜻합니다.

### Summary Range (`k=4..20%`)

| Grad-CAM 변형 | vs IG Order Margin (95% CI) | IG 역전 | vs Saliency Order Margin (95% CI) | Sal 역전 |
|---|---:|:---:|---:|:---:|
| `gc_l4_nearest_norelu` | +0.52%p [-5.11, +6.39] | 0포함(경계) | -3.64%p [-8.41, +0.82] | 0포함(경계) |
| `gc_l4_nearest_relu` | +0.52%p [-5.11, +6.39] | 0포함(경계) | -3.64%p [-8.41, +0.82] | 0포함(경계) |
| `gc_l4_bilinear_norelu` | -23.37%p [-29.09, -17.58] | 불확실 | +27.53%p [+22.82, +32.51] | 불확실 |
| `gc_l4_bilinear_relu` | -23.37%p [-29.09, -17.58] | 불확실 | +27.53%p [+22.82, +32.51] | 불확실 |
| `gc_l3_nearest_norelu` | -5.32%p [-13.96, +1.36] | 0포함(경계) | -9.48%p [-18.10, -3.21] | **역전** |
| `gc_l3_bilinear_relu` | -1.88%p [-8.48, +3.75] | 0포함(경계) | -6.04%p [-12.46, -1.03] | 역전(Holm미달) |
| `gc_l2_bilinear_relu` | +9.88%p [+4.42, +15.60] | 불확실 | +14.04%p [+7.19, +21.45] | 불확실 |
| `guided_grad_cam` | +34.91%p [+29.94, +39.12] | 유지 | +39.07%p [+32.88, +44.44] | 유지 |

### Paper Grid (`k={10,20,30,40,50,70,90}%`)

| Grad-CAM 변형 | vs IG Order Margin (95% CI) | IG 역전 | vs Saliency Order Margin (95% CI) | Sal 역전 |
|---|---:|:---:|---:|:---:|
| `gc_l4_nearest_norelu` | -17.60%p [-22.38, -12.76] | **역전** | -23.52%p [-28.53, -18.70] | **역전** |
| `gc_l4_nearest_relu` | -17.60%p [-22.38, -12.76] | **역전** | -23.52%p [-28.53, -18.70] | **역전** |
| `gc_l4_bilinear_norelu` | -24.96%p [-30.18, -19.69] | 불확실 | +30.88%p [+25.62, +36.34] | 불확실 |
| `gc_l4_bilinear_relu` | -24.96%p [-30.18, -19.69] | 불확실 | +30.88%p [+25.62, +36.34] | 불확실 |
| `gc_l3_nearest_norelu` | -2.87%p [-9.04, +2.90] | 0포함(경계) | -8.79%p [-14.84, -3.01] | **역전** |
| `gc_l3_bilinear_relu` | -2.59%p [-7.77, +2.52] | 0포함(경계) | -8.51%p [-13.64, -3.20] | **역전** |
| `gc_l2_bilinear_relu` | -1.12%p [-6.98, +5.95] | 불확실 | -7.04%p [-12.96, -0.07] | 불확실 |
| `guided_grad_cam` | +26.86%p [+23.51, +30.05] | 유지 | +32.78%p [+29.49, +36.24] | 유지 |

## 5. Grad-CAM 내부 직접 대조 (`k=4..20%`)

| 대조 쌍 (`A vs B`) | CF 차이 A−B (%p) | Actual 차이 A−B (%p) | Order Margin (95% CI) | 판정 |
|---|---:|---:|---:|:---:|
| `gc_l4_bilinear_relu` vs `gc_l4_nearest_norelu` | -26.01 | -23.90 | +23.90%p [+21.39, +26.12] | 유지 |
| `gc_l4_nearest_relu` vs `gc_l4_nearest_norelu` | +0.00 | +0.00 | +0.00%p [+0.00, +0.00] | 불확실 |
| `gc_l4_bilinear_norelu` vs `gc_l4_nearest_norelu` | -26.01 | -23.90 | +23.90%p [+21.39, +26.12] | 유지 |
| `gc_l4_bilinear_relu` vs `gc_l4_nearest_relu` | -26.01 | -23.90 | +23.90%p [+21.39, +26.12] | 유지 |
| `gc_l4_bilinear_relu` vs `gc_l3_bilinear_relu` | -31.33 | -21.50 | +21.50%p [+12.60, +28.64] | 유지 |
| `gc_l4_bilinear_relu` vs `gc_l2_bilinear_relu` | +1.96 | -13.49 | -13.49%p [-22.55, -3.81] | 불확실 |
| `gc_l4_bilinear_relu` vs `guided_grad_cam` | +31.95 | +11.54 | +11.54%p [+3.26, +19.23] | 유지 |
| `gc_l3_bilinear_relu` vs `gc_l3_nearest_norelu` | -5.88 | +3.45 | -3.45%p [-6.00, -1.37] | **역전** |

## 6. 그림 목록

1. `figures/1_gradcam_2x2_ablation.png` — `layer4` 2×2 구현 민감도(`nearest` vs `bilinear` × `ReLU=F/T`)
2. `figures/2_granularity_ladder.png` — 공간 산발성 사다리(`L4 → L3 → L2 → Guided Grad-CAM → IG/Sal/GB`)
3. `figures/3_reversal_forest.png` — 8개 Grad-CAM 변형 vs `IG` / `Saliency` 순서 마진 Forest Plot
4. `figures/4_visual_mask_fills.png` — 대표 고양이 사진 1장의 Map, Mask, Actual NLI Fill, `|L_M(δ)|` 비교

*(참고: Paper Grid 전체 방법별 요약표는 `tables/method_summary.csv`에 함께 저장되어 있습니다.)*
