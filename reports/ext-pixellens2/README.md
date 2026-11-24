# ext-pixellens2 결과

**한 줄 요약.** watermark 대신 Pixel Lens shortcut(사진 자신을 5×5 필터로 흐리게 밀어 만든 패치를 12×12 칸에 그대로 넣음)을 쓰자, 기존 ROAD의 leaked part가 단색 watermark처럼 고양이 확률을 올렸습니다(response +0.24~+0.43). 순서가 확실한 쌍 중 뒤집힌 쌍은 없었습니다. 판정은 4절 판정표의 **0행 "판정 불가(설계 미충족)"**입니다. 순서가 확실한 쌍이 5개로, 파일럿이 정한 최소 수 6에 못 미쳤기 때문입니다.

- 사전 등록: [docs/extension-runs.md](../../docs/extension-runs.md) 3절(ext-pixellens)과 8절. ext-pixellens는 Step 7에서 멈췄고(orth placebo가 0이 됨), orth를 고친 코드로 같은 설정과 같은 모델(바이트 단위로 같음)을 다시 돌린 run이 이것입니다. 판정용 placebo는 초록 기준 orth입니다.
- 예측은 "response와 붕괴가 단색과 체커보드의 중간"이었습니다. response는 양수이고 단색(ext-alpha03, +0.37~+0.53)보다 조금 작았습니다. 붕괴(천장)는 없었습니다.
- 아래 숫자는 모두 [tables/summary.md](tables/summary.md)에서 옮겼고, 그 표는 [scripts/summarize.py](scripts/summarize.py)가 `out/ext-pixellens2/`에서 만듭니다 **(확인됨)**. 그림은 [scripts/make_figures.py](scripts/make_figures.py)(그림 1~5)와 [scripts/fill_figures.py](scripts/fill_figures.py)(그림 6~8, 되살린 비율 표)가 만듭니다. 예시 채움은 delta-lock 뒤에 이 run의 Step 7 코드로 만들었고 모델에는 넣지 않았습니다. 그림 제목의 "pixel_lens watermark"는 코드의 이름표이고, Pixel Lens는 watermark가 아닙니다.
- 결론의 범위는 이 run의 조건(Pixel Lens 12×12, α 1.0, σ 0.01, pc=100%)입니다.

## 0. 네 run 비교

![cross run](figures/0_cross_run.png)

그림 0은 [scripts/cross_run.py](scripts/cross_run.py)가 네 run의 `out/<run>/analysis/summary.json`을 각 `run/<run>` 브랜치에서 읽어 만듭니다([tables/cross_run.csv](tables/cross_run.csv)) **(확인됨)**. Pixel Lens는 단색 watermark처럼 네 method를 모두 위로 올리지만, 천장에 닿지 않습니다(0.61~0.95).

## 1. 판정

| 항목 | 값 |
|---|---|
| gate | main 12개 0.980~0.994, negative control model 4개 0.007~0.010 (모두 통과) |
| summary range | k 1~12 (12개) |
| 순서가 확실한 쌍 | 5개. 파일럿에서는 6쌍이 모두 확실해 최소 수가 6으로 정해졌는데, 본 실험에서 Grad-CAM–Guided Backprop이 불확실해짐 (counterfactual 차이의 95% 구간 [−0.053, +0.101]) |
| 뒤집힌 쌍 | 없음 |
| 1행·4행 조건 (참고) | 단조 ✓, negative control 평탄 ✓, placebo 평탄 ✗ |

0행이므로 아래의 순서와 response는 판정이 아니라 기술입니다.

![order margins](figures/4_order_margins.png)

## 2. 점수

![scores](figures/2_scores.png)

| 조건 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| counterfactual imputation (leaked part 없음) | **0.344** | 0.367 | 0.449 | 0.523 |
| actual imputation (기존 ROAD, scale 1) | 0.735 | **0.613** | 0.759 | 0.952 |

- 기존 ROAD에서 네 method가 모두 위로 올라갑니다. 단색 watermark와 같은 방향입니다.
- Grad-CAM과 Guided Backprop의 순서가 바뀌어 보이지만, 이 쌍은 counterfactual에서 순서가 불확실해 반전 판정에서 빠집니다.
- 순서가 확실한 쌍 중 가장 0에 가까운 것은 Guided Backprop–IG입니다. 차이가 counterfactual 0.105에서 기존 ROAD 0.024로 줄었지만 뒤집히지 않았습니다(order margin +0.024, 95% 구간 [−0.025, +0.068]).

![curves by fill](figures/1_curves_by_fill.png)

- 빨간 실선(기존 ROAD)이 네 method 모두 검은 선(counterfactual)보다 오른쪽입니다.
- **회색 점선(gray placebo)이 빨간 선과 거의 겹칩니다.** 3절에서 다룹니다.

## 3. response와 대조

![responses](figures/3_responses.png)

| 조건 | IG | GB | Saliency | Grad-CAM |
|---|---|---|---|---|
| 실제 leaked part, scale 0.5 | +0.133 | +0.160 | +0.222 | +0.105 |
| 실제 leaked part, scale 1 | +0.300 | +0.380 | +0.429 | +0.241 |
| placebo: orth, 초록 기준 (판정용) | −0.067 | −0.103 | −0.040 | −0.032 |
| placebo: gray | +0.275 | +0.379 | +0.397 | +0.215 |
| placebo: mean | −0.095 | +0.035 | −0.057 | −0.020 |
| negative control model (shortcut-first / random) | −0.001 / +0.005 | | | |

- 실제 leaked part의 response는 네 method 모두 양수이고, scale 0.5보다 1에서 큽니다.
- **gray placebo의 response가 실제 leaked part와 거의 같습니다.** scale 1 − gray의 차이가 +0.001~+0.032입니다. gray placebo는 Pixel Lens 패치의 색을 빼고 밝기만 남긴 것입니다. 그런데 모델이 거의 같은 정도로 반응하므로, 모델이 배운 단서는 이 패치의 색보다 밝기 무늬(흐리게 밀린 사진의 명암)인 것으로 보입니다 **(해석)**. 이 run에서 gray는 "다른 패치"가 아니라 사실상 shortcut과 같은 대조입니다.
- 판정용 orth(초록 기준)는 음수(−0.03~−0.10)라서 동등 범위 ±0.03을 벗어납니다. 0행이 아니었더라도 placebo 조건 때문에 1행은 되지 못했습니다.

## 4. 방법마다 어떻게 지우고 NLI가 어떻게 채우나 (탐색)

되살린 비율은 지운 shortcut 칸에서 ⟨leaked part, δ⟩ / ⟨δ, δ⟩입니다(δ = shortcut image − clean image). 사진 200장 × 모델 3개(main-000~002) × summary range의 k에서 모델 없이 계산했습니다([tables/recovery_by_method.csv](tables/recovery_by_method.csv)) **(확인됨)**.

![methods fill](figures/6_methods_fill.png)

![watermark zoom](figures/7_watermark_zoom.png)

| method | 지운 shortcut 비율 | 되살린 비율 | response (scale 1) |
|---|---|---|---|
| Guided Backprop | 0.27 | 0.42 | +0.380 |
| Grad-CAM | 0.28 | 0.46 | +0.241 |
| Integrated Gradients | 0.32 | 0.46 | +0.300 |
| Saliency | 0.31 | 0.59 | +0.429 |

- 되살린 비율은 0.42~0.59로, 단색 watermark(0.56~0.81)와 체커보드(−0.11~+0.09) 사이입니다. 모델 없이 잰 proj(0.6~0.7)의 순서와 맞습니다.
- Pixel Lens 패치는 주변 사진과 비슷한 색이라, 기존 ROAD 채움과 counterfactual 채움의 차이가 눈으로는 작습니다. leaked part 열을 보면 지운 칸에 패치의 밝은 부분(하늘색)과 어두운 부분(갈색)이 번져 들어갑니다.
- 되살린 비율이 가장 높은 Saliency의 response가 가장 큽니다 **(해석)**.

![k strip](figures/8_k_strip.png)

## 5. placebo 크기 맞춤

| 종류 | r 최소 | r 최대 |
|---|---|---|
| orth (초록 기준) | 0.000 | 1.8 |
| gray | 0.010 | 62.0 |
| mean | 0.000 | 103.7 |

- 초록 기준 orth의 r 최대 1.8은 사전 확인(main-000, 최대 1.8)과 같습니다.
- Step 7은 r의 최소와 최대만 기록합니다. 분위수와 r > 5 비율은 shard에서 따로 계산해야 합니다 **(확인 필요)**.

## 6. 아직 계산하지 않은 것

- 붕괴 비율, 포화 칸 비율, r ≤ 5 칸만의 response (Step 7 shard 필요).
- 모델이 Pixel Lens 패치의 밝기 무늬를 단서로 쓴다는 해석은, 색만 바꾼 패치나 밝기만 바꾼 패치로 따로 확인하지 않았습니다.
