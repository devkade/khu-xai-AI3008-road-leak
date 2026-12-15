# Grad-CAM 심층 검증: 구현 민감도(nearest vs bilinear, ReLU)와 공간 산발성 사다리

> 상태: **탐색 (exploratory).** 완료된 단색 마젠타 워터마크(watermark) 조건(`α=0.2`, `12×12`, `bottom_right`, `pc=100%`)의 주 조건 모델(main model) **12개**와 음성 대조군 모델(negative control model) **4개**, 테스트 고양이 사진 1,000장, `σ=0.01`, `noise_seeds=[2, 3]`에서 Grad-CAM 변형 8종과 픽셀 기준선 3종을 동일한 `float64` Noisy Linear Imputation(NLI) 채움과 짝지어 비교했습니다. 기존 `out/`과 사전 등록 판정은 변경하지 않습니다.

## 1. 문제의식과 확인 방법

기존 주 실험에서 확인된 설명 방법 순서(method order) 역전 4쌍(`GC–IG` 3쌍, `GC–Sal` 1쌍)은 모두 `Grad-CAM`이 포함된 쌍이었습니다. 이 결과에 대해 두 가지 방법론적 질문이 남습니다.

1. **구현 민감도 (업샘플링과 ReLU)**: 기존 저장소(`src/roadleak/attribution/methods.py`)는 Captum 기본값인 `interpolate_mode='nearest'`와 `relu_attributions=False`를 사용합니다. `layer4 (4×4)` 지도를 `nearest`로 `32×32`에 확대하면 `8×8` 칸(64픽셀) 전체가 같은 값이 되어, 지운 칸(erased region)을 뽑을 때 동점 깨기 난수(`tie_seed`)가 블록 내부를 무작위로 흩어 지웁니다. 원 논문(Selvaraju et al., 2017) 표준인 **`bilinear` 확대 + `ReLU=True`**로 바꿨을 때도 채움 누출(imputation leakage)과 순서 왜곡이 남는지 2×2 요인 설계로 분리 확인합니다.
2. **원인 메커니즘 (공간 산발성 사다리 + `Guided Grad-CAM`)**: `Grad-CAM`이 순위 역전에 반복 등장하는 이유가 기법 자체인지, 아니면 지운 칸의 공간적 뭉침(연속 블록 vs 흩어진 픽셀) 때문인지 가립니다. 같은 모델에서 층만 앞당겨 해상도를 높이고(`layer4 → layer3 → layer2`), **`Guided Grad-CAM`**(`Grad-CAM layer4(bilinear, ReLU)` 위치 가중치에 `Guided Backprop`을 곱해 픽셀만 흩어 놓은 변형)을 함께 채점합니다.

모든 채움은 `float64`에서 풀고 모델 입력에서만 `float32`로 변환하며, 실제 채움(actual imputation)과 반사실 채움(counterfactual imputation)은 같은 저장 noise를 공유합니다. 95% 신뢰구간은 모델과 사진을 독립적으로 재표집하는 crossed bootstrap(`B=5,000`, `roadleak.stats.bootstrap`)으로 계산했습니다.

## 2. 한눈에 보는 핵심 결론

- **자체 검증 통과 (확인됨)**: `gc_l4_nearest_norelu`는 저장소 `methods.attribution_maps`와 최대 오차 `0.00e+00`로 비트 단위 일치, 무작위 100셀 선형 분해 항등식 최대 오차 `6.66e-16` (< 1e-9), 남은 칸(kept region) 변형 `0.0`.
- **발견 1 — `ReLU`는 영향 없음(`0.00%p`), 반면 `nearest` → `bilinear`가 결과와 적중률을 크게 바꿈 (확인됨)**: `layer4`에서 `ReLU` 유무는 `Summary Range (k=4..20%)`에서 정확히 `0.00%p` 동일(`64.55%` vs `64.55%`). 반면 `nearest`에서 원 논문 표준 `bilinear`로 바꾸면 경계 동점 깨기 발생률이 **100.0% → 21.6%**, 이웃 남은 비율이 **19.4% → 10.0%**로 절반 가까이 줄고, 워터마크 적중률(WM Cov)이 **49.8% → 66.0%**로 상승하며 counterfactual ROAD 점수가 **64.55% → 38.54%**(`-26.01%p`)로 크게 개선됨.
- **발견 2 — 원 논문 표준(`bilinear + ReLU`)에서는 동급 기법 사이에 23~27%p의 가짜 격차가 발생 (확인됨·해석)**: counterfactual 기준으로는 `gc_l4_bilinear_relu`(**38.54%**), `IG`(**36.58%**), `Saliency`(**40.37%**)가 ±2%p 이내의 동급이지만, 실제 ROAD에서는 산발형 기법에 2배 넘는 번짐(`+23.4%p` vs `+47.3%p` / `+48.4%p`)이 쌓여 `gc_l4_bilinear_relu`가 `IG`를 **`-23.37%p`**, `Saliency`를 **`-27.53%p`** 차이로 앞서는 착시가 나타남.
- **발견 3 — 같은 `Grad-CAM layer3`끼리도 업샘플링 옵션 하나 때문에 순서 역전 (확인됨)**: counterfactual에서는 `gc_l3_bilinear_relu`(**69.87%**)가 `gc_l3_nearest_norelu`(**75.75%**)보다 충실하지만, 실제 ROAD에서는 **83.91%** vs **80.46%**로 뒤집힘(order margin **-3.45%p [-6.00, -1.37]**). 논문 눈금(`Paper Grid 10~90%`)에서도 `GC-L4 nearest` vs `IG`/`Saliency`(**-17.60%p** / **-23.52%p**) 및 `GC-L3 bilinear` vs `Saliency`(**-8.51%p**) 역전이 확인됨.
- **발견 4 — 공간 산발성 메커니즘 증명: `Guided Grad-CAM` 전환과 `Pearson r = 0.882` (확인됨·해석)**: `gc_l4_bilinear_relu`와 동일한 위치 지도에 `Guided Backprop`만 곱해 픽셀을 흩어 놓은 `guided_grad_cam`은 이웃 남은 비율이 **10.0% → 30.1%**(3배)로 증가하고, 누출 response ΔP도 **+23.38%p [+20.95, +26.16] → +41.24%p [+34.29, +48.32]**로 급증하며 `vs IG`/`Saliency` 순서가 그대로 유지됨(**+34.91%p**, **+39.07%p**). 음성 대조군 모델 4개에서는 `Summary Range` 11종 전부 90% 신뢰구간이 `[-0.30, +0.57]%p` 안(`±3.00%p` 등가 기준 통과, 11/11).

## 3. 방법별 요약표 (Summary Range `k=4..20%`, Main 모델 12개 평균)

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

양수 order margin은 counterfactual 순서 유지, **음수(95% 상한 < 0 및 Holm 보정 통과)**는 실제 ROAD에서 순서 역전을 뜻합니다. `불확실`은 두 방법의 counterfactual 점수 자체가 95% 신뢰구간에서 0을 포함해(사실상 동급) 기준 순서를 확정하지 못한 쌍입니다.

### Summary Range (`k=4..20%`)

| Grad-CAM 변형 | vs IG Order Margin (95% CI) | IG 판정 | vs Saliency Order Margin (95% CI) | Sal 판정 |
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

| Grad-CAM 변형 | vs IG Order Margin (95% CI) | IG 판정 | vs Saliency Order Margin (95% CI) | Sal 판정 |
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

## 6. 상세 해석과 그림

### 6.1 `nearest` 동점 파편화 vs `bilinear` 연속 덩어리 (`ReLU`는 영향 없음)

![Grad-CAM layer4 2x2 구현 민감도](figures/1_gradcam_2x2_ablation.png)

- **톱니파 파편화 현상 (확인됨·해석)**: 그림 1A에서 기존 Captum 기본값(`nearest`)은 `k`가 증가할 때 이웃 남은 비율이 단조 감소하지 않고 `k=4%`(45.6%) → `k=6%`(16.3%) → `k=9%`(26.3%)처럼 주기적으로 튀어 오르는 톱니파를 보입니다. `4×4` 특징 맵을 `nearest`로 확대하면 `8×8` 칸(64픽셀, 전체의 6.25%) 전체가 동일한 동점 값을 가지므로, 한 칸을 일부만 지우는 `k`마다 난수(`tie_seed`)가 그 내부를 무작위 점박이로 뚫기 때문입니다. 반면 원 논문 표준(`bilinear`)은 `k=4%`(17.3%)에서 `k=20%`(5.9%)까지 매끈하게 단조 감소합니다.
- **표준 구현에서도 왜곡은 사라지지 않고 가짜 격차로 커짐 (확인됨·해석)**: `bilinear`로 바꾸면 워터마크 적중률이 49.8%에서 66.0%로 크게 오르며 counterfactual 점수가 64.55%에서 38.54%로 개선되어 `IG`(36.58%)·`Saliency`(40.37%)와 동급이 됩니다. 그러나 실제 ROAD에서는 산발형인 `IG`(+47.3%p)·`Saliency`(+48.4%p)가 덩어리형인 `GC-L4 bilinear`(+23.4%p)보다 2배 넘는 번짐을 겪어, 동급이던 방법 사이에 **`23.4~27.5%p`의 가짜 충실도 격차**가 만들어집니다.
- **`ReLU` 무영향 (확인됨)**: `k=4..20%`에서 선택되는 상위 픽셀은 이미 모두 양수 워터마크 영역에 속하므로 `relu_attributions=True/False` 차이는 `0.00%p`입니다.

### 6.2 공간 산발성 사다리: `Guided Grad-CAM`으로 원인 분리

![공간 산발성 사다리](figures/2_granularity_ladder.png)

- **이웃 잔존율과 누출의 강한 선형 상관 (확인됨)**: `GC-L4 (8×8)` → `GC-L3 (4×4)` → `GC-L2 (2×2)` → `Guided Grad-CAM` → `Guided BP` / `IG` / `Saliency` 7개 방법에서 지운 칸의 이웃 남은 비율(`Kept 8-neighbor share`)과 누출 response ΔP의 상관계수는 **`Pearson r = 0.882`**입니다(그림 2A). (`GC-L3`의 ΔP가 `+13.9%p`로 낮은 것은 워터마크 적중률 자체가 `46.0%`로 낮고 counterfactual 정답률이 `69.9%`로 포화 구간에 가깝기 때문입니다.)
- **인과적 분기점 — `GC-L4 (bilinear)` vs `Guided Grad-CAM` (확인됨·해석)**: `Guided Grad-CAM`은 `gc_l4_bilinear_relu`와 정확히 같은 위치 지도를 쓰되 `Guided Backprop`을 곱해 픽셀만 흩어 놓은 방법입니다. 그 결과 이웃 남은 비율이 `10.0% → 30.1%`(3배)로 증가하면서 누출 ΔP가 `+23.4%p → +41.2%p`로 급증했고, counterfactual에서 가장 충실했던 점수(`6.59%`)가 실제 ROAD에서 `50.87%`로 크게 밀렸습니다. 그림 2B의 기울기 그래프에서 counterfactual 기준 `36.6~40.4%`에 모여 있던 4개 방법(`Saliency`, `GC-L4`, `IG`, `GC-L2`)이 실제 ROAD에서 정확히 산발성 순서대로 `62.4% → 75.9% → 85.8% → 89.9%`로 벌어지는 모습이 이 메커니즘을 직접 보여줍니다.

### 6.3 전체 변형 쌍별 순서 마진과 실제 이미지 예시

![쌍별 순서 마진 Forest Plot](figures/3_reversal_forest.png)

![대표 고양이 사진 시각 비교](figures/4_visual_mask_fills.png)

- 그림 3은 8개 Grad-CAM 변형과 `IG`·`Saliency`의 순서 마진(95% CI)을 한눈에 보여줍니다. `GC-L4 nearest`는 12모델 요약 구간에서 `IG`·`Saliency`와 0 걸침 경계까지 붕괴하고 논문 눈금(`Paper Grid`)에서는 `-17.6%p` / `-23.5%p`로 강하게 역전되며, `GC-L3`는 `bilinear`와 `nearest` 모두에서 `Saliency` 대비 역전(및 두 업샘플링 간 `-3.45%p` 내부 역전)을 보입니다. 반면 산발형으로 전환된 `Guided Grad-CAM`은 `IG`·`Saliency`와 비슷한 크기의 번짐을 공유해 순위가 안정적으로 유지됩니다.
- 그림 4(테스트 고양이 `#60000`, `k=10%`)는 `GC-L4 nearest`의 계단식 모자이크와 무작위 동점 파편화(첫 행), `GC-L4 bilinear`의 연속 원형 덩어리(둘째 행), `Guided Grad-CAM`(다섯째 행)과 `IG`(여섯째 행)의 점박이 마스크 및 실제 NLI 채움에서 마젠타 색상이 되살아나는 양상을 직접 보여줍니다.

## 7. 결론의 범위와 한계

- **적용 범위**: 이 결과는 단색 마젠타 `12×12` 워터마크(`α=0.2`, `pc=100%`), CIFAR-10 ResNet-18, `σ=0.01` 조건에 대한 사후 탐색 분석입니다. 체커보드나 다른 아키텍처로 그대로 일반화하지 않습니다.
- **음성 대조군 경계 기록 (확인됨)**: `Summary Range (k=4..20%)`에서는 11개 ranking 전부 음성 대조군 90% 신뢰구간이 `[-0.30, +0.57]%p`로 `±3.00%p` 등가 기준 안에 들어옵니다. 다만 `k=90%`까지 포함하는 `Paper Grid`에서는 `IG`의 음성 대조군 90% 신뢰구간 상한이 `+3.17%p`로 `±3.00%p`를 미세하게 넘었으므로(`tables/method_summary.csv` 참고), 인과 귀속은 `Summary Range`를 기준으로 읽습니다.
- **사전 등록과의 구분**: 본 실험은 `ext-alpha02`의 기존 결과를 확인한 뒤 설계한 탐색 실험이며, 사전 등록 판정표(`docs/experiment.md` 4절)를 대체하지 않습니다.

## 8. 재현 방법

```bash
# Moana GPU에서 채점(16모델) + 통계 분석 + 그림 4종 + README 자동 생성
sbatch --account=ugrad_advisor_x --partition=batch_ugrad_advisor_x scripts/slurm/gradcam_variants.sbatch
```

원시 결과는 `tables/method_summary.csv`, `tables/pairwise_orders.csv`, `tables/curves_by_k.csv`, `tables/summary.json`에 저장되어 있습니다.
