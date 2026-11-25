# #81 후속 분석: P1~P4, E1a

[#81](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/81)의 공격 중 새 학습 없이 답할 수 있는 것들입니다. 사전 등록과 run 설정은 [docs/followup-runs.md](../../docs/followup-runs.md)에 있습니다. 숫자는 모두 `tables/`와 `../p3-placebo/tables/`의 파일에서 옮겼고, 그 파일은 `scripts/`와 `../p3-placebo/scripts/`가 만듭니다.

| 분석 | 공격 | 스크립트 | 결과 파일 |
|---|---|---|---|
| P1 6쌍 order margin | B5 | `scripts/p1_order_margins.py` | `figures/p1_order_margins.png`, `tables/p1_order_margins.csv` |
| P2 quantus.ROAD와 우리 루프 | C11 | `scripts/p2_quantus_road.py` | `tables/p2_quantus_road.json` |
| P3 placebo 직접 삽입 | A1, A2 | `../p3-placebo/scripts/p3_direct.py`, `p3_analyze.py`, `scripts/p3_figures.py` | `../p3-placebo/tables/p3_*.md`, `figures/p3_*.png` |
| P4 NLI 없는 기준 | A3 | `scripts/p4_clean_fill.py` | `tables/p4_*.csv` (계산 중) |
| E1a σ=0.1이 멈춘 이유 | C10 | `../p3-placebo/scripts/e1a_ratios.py` | `../p3-placebo/tables/e1a_ratios.json` |

## P3. placebo가 대조 역할을 했나 (A2)

![p3 responses](figures/p3_responses.png)

- **깨끗한 사진에 넣는 시험은 내리는 반응을 보지 못합니다.** main 모델은 watermark 없이는 고양이 사진도 고양이로 보지 않아 확률이 거의 0입니다. 그래서 기존 placebo 네 종류(orth, gray, mean, green)는 이 시험에서 모두 0 근처(× 표시)였지만, Step 7에서는 점수를 움직였습니다 **(확인됨)**.
- **shortcut이 절반쯤 보이는 사진에 넣으면 거의 모든 성분이 확률을 움직입니다.** 실제 성분의 4분의 1 크기만 더해도 orth −0.225, green −0.524, gray +0.105, mean +0.098입니다(ext-alpha03, 검증 사진). 색과 관계없이 같은 크기의 성분이 남은 watermark의 인식을 돕거나 방해합니다 **(확인됨, 해석)**.
- **이 기준을 통과한 성분은 run마다 하나뿐입니다.** 단색 watermark(ext-alpha03, full-gun)는 검정, 체커보드는 gray, Pixel Lens는 없음 **(확인됨: 검증 사진 500장, main 모델 12개)**.

![pixellens gray](figures/p3_pixellens_gray.png)

- **ext-pixellens2에서 gray는 shortcut 그 자체였습니다.** Pixel Lens 패치는 사진을 흐리게 민 것이라 밝기 무늬가 대부분입니다. 밝기만 남긴 gray 성분은 실제 성분과 픽셀 cosine 0.98, 모델 마지막 층의 특징 변화 cosine 1.00이고, 깨끗한 사진에 넣으면 고양이 확률이 +0.988(실제 +0.992)입니다. 그래서 Step 7에서 gray placebo가 실제 leaked part와 거의 같게 반응했습니다 **(확인됨)**.

## P1. 6쌍 전부의 order margin (B5)

![p1](figures/p1_order_margins.png)

- **Grad-CAM–IG 쌍은 다섯 run 중 네 run에서 0 이하로 내려갑니다.** run-002 +0.002, full-gun −0.000(천장에서 동점), ext-alpha03 −0.043, ext-checker2 −0.093. ext-pixellens2만 +0.146으로 커졌습니다 **(확인됨: 각 run의 `summary.json`)**.
- **run-002와 full-gun에서는 Guided Backprop이 낀 쌍만 차이가 남습니다.** Grad-CAM, IG, Saliency 사이의 세 쌍은 counterfactual에서 +0.20~+0.54였는데 기존 ROAD에서 −0.000~+0.005로 줄었습니다. 뒤집힌 것이 아니라 세 method가 모두 천장(정답률 1)에 붙은 것입니다.
- **ext-pixellens2의 Guided Backprop–IG는 +0.105에서 +0.024로 줄었고(95% 구간 [−0.025, +0.068]) 반전 판정에는 들지 않았습니다.**
- 판정 2행의 근거는 여전히 Grad-CAM–IG 한 쌍이지만, 다른 쌍도 run에 따라 크게 줄거나(천장) 커집니다. 기존 ROAD에서 method 사이의 차이는 shortcut 모양과 세기에 따라 어느 쪽으로든 움직입니다 **(해석)**.

## P2. quantus.ROAD와 우리 루프 (C11)

quantus.ROAD가 도는 유일한 조건(1채널, 배치 하나에 사진 전부)에서 같은 모델, 사진, attribution map, k를 넣었습니다. 모델은 흑백 CIFAR-10으로 3 epoch 학습한 작은 CNN(평가 사진 256장 정확도 0.641), map은 Saliency와 random입니다. 우리 쪽은 Step 5·7이 쓰는 채점 함수(`scoring.cells._score_cell`) 그대로입니다.

| noise σ | map | k별 정답률 차이의 최댓값 | 평균 정답률 (우리 / quantus) |
|---|---|---|---|
| 0 | Saliency | 0.0000 | 0.4604 / 0.4604 |
| 0 | random | 0.0000 | 0.5528 / 0.5528 |
| 0.01 | Saliency | 0.0195 (사진 5장) | 0.4621 / 0.4635 |
| 0.01 | random | 0.0195 (사진 5장) | 0.5543 / 0.5538 |

- noise가 없으면 21개 k 모두에서 정답률이 완전히 같습니다. 지울 개수 규칙(내림)과 순서가 같고, 채움도 같은 Quantus 함수이기 때문입니다 **(확인됨)**.
- σ=0.01에서는 두 쪽이 noise를 다르게 뽑아(quantus는 numpy 전역 난수, 우리는 저장된 seed) k별로 사진 5장까지 다릅니다. 평균 차이는 0.002 이하입니다 **(확인됨)**.
- 그래서 "직접 짠 루프라 결과가 다르다"는 공격에는 "quantus.ROAD가 도는 조건에서 noise를 빼면 같은 숫자"라고 답할 수 있습니다. RGB와 여러 배치에서 quantus.ROAD를 쓸 수 없는 이유는 experiment.md 2절 그대로입니다.

## E1a. σ=0.1 run(ext-sigma01)이 멈춘 이유 (C10)

- ext-sigma01은 Step 2에서 멈췄습니다. Step 2는 등록한 α 후보 중 작은 0.3에서 재고, σ=0.1에서 watermark를 먼저 지우는 ranking의 leaked part 비율(지운 값마다 RMS leaked part / σ)은 k 1~13에서 0.77~0.86, k 14에서 0.35, k 15부터 0입니다. 기준 1.0을 넘는 k가 없었습니다 **(확인됨: 모델 없는 계산, Step 2와 같은 검증 사진 200장)**.
- α 0.5였다면 같은 k에서 1.28~1.44입니다. 비율은 α에 비례하고 σ에 반비례하므로, 주 조건 σ=0.01에서는 같은 칸이 7.7~14.4입니다.
- 즉 논문의 σ에서 번진 양은 noise와 같은 크기입니다. "현상이 사라진다"가 아니라 "이 설계의 노출 기준으로는 잴 수 없는 조건"입니다. 같은 절대 크기 기준(비율 0.1)으로 다시 잰 run이 ext-sigma01b입니다(docs/followup-runs.md 3.2절).
