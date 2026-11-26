# ext-sigma01c 결과 (E1b, σ=0.1)

**한 줄 요약.** σ를 0.01에서 0.1(논문 값)로 바꿔도 기존 ROAD의 그림은 full-gun과 거의 같습니다. leaked part가 고양이 확률을 크게 올려 Grad-CAM, IG, Saliency가 천장(0.996~0.999)에 겹치고, 뒤집힌 쌍은 없습니다. 판정은 **4행** "적어도 한 method의 response가 0보다 크고(Holm), 순서가 확실한 쌍은 뒤집히지 않음"입니다.

- 사전 등록: [docs/followup-runs.md](../../docs/followup-runs.md) 3.2절(ext-sigma01b)과 3.3절(ext-sigma01c). ext-sigma01b가 Step 7에서 멈춰(black leaked part가 0인 칸) black의 밝기만 (1/13)/255로 바꿔 다시 낸 run입니다.
- 모델은 full-gun의 모델을 그대로 복사해 썼습니다(가중치 sha256 동일). 그래서 full-gun과의 차이는 σ뿐입니다. Step 3이 α 0.5(full-gun과 같음), summary range k 3~17(full-gun과 같음)을 골랐습니다.
- 아래 숫자는 [tables/summary.md](tables/summary.md)에서 옮겼고, 그 표는 [scripts/summarize.py](scripts/summarize.py)가 `out/ext-sigma01c/`에서 만듭니다 **(확인됨)**. full-gun 숫자는 `run/full-gun`의 `out/full-gun/analysis/summary.json`에서 옮겼습니다.
- 결론의 범위는 이 run의 조건(단색 마젠타 12×12, α 0.5, σ 0.1, pc=100%)입니다.

## 1. 판정

| 항목 | 값 |
|---|---|
| gate | main 12개 모두 1.000, negative control model 4개 0.011~0.024 (모두 통과) |
| exposure 기준 | 0.1 (3.2절, σ=0.01의 기준 1.0과 같은 절대 크기) |
| 순서가 확실한 쌍 | 6개 |
| 뒤집힌 쌍 | 없음 |
| 1행의 세 조건 | 단조 ✓, negative control 평탄 ✓, placebo 평탄 ✗ |
| 판정 | **4행** |

## 2. 점수: full-gun(σ 0.01)과 나란히

ROAD 정답률(summary range 평균)은 낮을수록 그 method가 좋습니다.

| 조건 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| counterfactual, σ 0.1 | 0.166 | 0.362 | 0.633 | 0.920 |
| counterfactual, σ 0.01 (full-gun) | 0.166 | 0.389 | 0.614 | 0.914 |
| 기존 ROAD (scale 1), σ 0.1 | 0.752 | **0.996** | **0.997** | **0.999** |
| 기존 ROAD (scale 1), σ 0.01 (full-gun) | 0.739 | **0.997** | **0.997** | **0.999** |

![scores](figures/2_scores.png)

- counterfactual 순서(GB < Grad-CAM < IG < Saliency)는 σ와 관계없이 같습니다.
- 기존 ROAD에서는 Grad-CAM, IG, Saliency가 0.996~0.999로 겹칩니다. 이 셋 사이의 order margin은 +0.001~+0.003으로, counterfactual의 +0.27~+0.56이 거의 사라졌습니다(예: Grad-CAM–IG +0.0009, 95% 구간 [−0.0004, +0.0023]). 뒤집히지는 않았지만 구분이 없어집니다.

![curves by fill](figures/1_curves_by_fill.png)

## 3. response와 대조

![responses](figures/3_responses.png)

| 조건 (95% 구간) | IG | GB | Saliency | Grad-CAM |
|---|---|---|---|---|
| 실제 leaked part, scale 0.5 | +0.274 | +0.160 | +0.073 | +0.415 |
| 실제 leaked part, scale 1, σ 0.1 | +0.388 [+0.334, +0.445] | +0.560 [+0.528, +0.593] | +0.098 [+0.062, +0.142] | +0.648 [+0.587, +0.705] |
| 실제 leaked part, scale 1, σ 0.01 (full-gun) | +0.405 [+0.350, +0.463] | +0.549 [+0.516, +0.581] | +0.102 [+0.064, +0.149] | +0.623 [+0.567, +0.676] |
| placebo: black (판정용, 90% 구간) | −0.102 [−0.123, −0.083] | −0.016 [−0.023, −0.008] | −0.048 [−0.063, −0.033] | −0.103 [−0.117, −0.089] |
| scale 1 − black | +0.490 [+0.433, +0.554] | +0.576 [+0.542, +0.612] | +0.145 [+0.095, +0.203] | +0.751 [+0.685, +0.811] |
| negative control model (shortcut-first / random, scale 1, 90%) | +0.003 [−0.001, +0.008] / +0.009 [+0.003, +0.014] | | | |

- σ 0.1의 response는 네 method 모두 full-gun의 95% 구간과 겹치고, 차이는 −0.017~+0.025입니다 **(확인됨)**.
- black placebo는 ext-alpha03-pl과 같은 방향(음수)으로 점수를 움직였습니다. 판정 1의 placebo 평탄 조건은 이번에도 실패했습니다.
- negative control model은 평탄합니다(±0.03 안).
- black placebo의 크기 맞춤 배수 r은 4,859,022칸에서 0.425~3333.9였습니다(새 밝기 (1/13)/255라 ext-alpha03-pl의 최댓값 1766보다 큼). 빈 칸은 없었습니다 **(확인됨: tables/summary.md)**.

**사전 등록 예측과 비교 (3.2절).**
- "response는 0보다 큼": 맞았습니다.
- "full-gun보다 작음": 맞지 않았습니다. IG와 Saliency는 조금 작고 GB와 Grad-CAM은 조금 크며, 모두 구간이 겹칩니다.
- "천장이 일부 풀려 Grad-CAM, IG, Saliency 중 일부 쌍의 점수 차이가 남음": 맞지 않았습니다. 세 method가 0.996~0.999에 겹칩니다. Grad-CAM–Saliency와 IG–Saliency 차이는 0이 아니지만 0.003 이하입니다.
- "black placebo 평탄": 틀렸습니다.

**(해석)** α 0.5에서는 지운 값마다 leaked part의 크기가 σ 0.1 noise의 1.28~1.44배입니다(모델 없는 계산, 3.1절). noise가 열 배 커져도 leaked part가 여전히 noise보다 크고, response도 σ 0.01과 같은 크기로 나왔습니다. #81 C10("σ가 논문과 달라서 생긴 결과 아닌가")에는 "논문 값 σ 0.1에서도 기존 ROAD가 leaked part 때문에 점수를 같은 크기로 옮기고, 천장 때문에 세 method의 구분이 사라진다"로 답할 수 있습니다. 반전 여부는 이 조건에서 천장 때문에 판정할 수 없습니다. leaked part가 noise보다 작은 α 0.3은 Step 2 기준(0.1)을 통과했지만 Step 3이 α 0.5를 골랐으므로 이 run의 결과가 아닙니다.
