# ext-alpha03-pl 결과 (E2: placebo를 black으로 바꿔 다시 냄)

**한 줄 요약.** ext-alpha03과 같은 모델, 사진, seed에서 판정용 placebo만 black(직접 삽입 시험에서 모델이 반응하지 않은 성분)으로 바꿨습니다. black placebo도 Step 7에서 점수를 움직여(response −0.01~−0.08) 판정은 다시 **2행 "method order가 바뀐다, 원인은 아직 모름"**입니다. 사전 등록한 예측 1(black 평탄)이 틀렸습니다.

- 사전 등록: [docs/followup-runs.md](../../docs/followup-runs.md) 2절, 커밋 d944741 (run 전에 push).
- 숫자는 [tables/summary.md](tables/summary.md)와 `out/ext-alpha03-pl/analysis/{summary,verdict}.json`에서 옮겼습니다. 표는 [scripts/summarize.py](scripts/summarize.py), 그림은 [scripts/make_figures.py](scripts/make_figures.py)가 만듭니다(ext-pixellens2 보고서의 스크립트에 placebo 이름만 black으로 바꿈) **(확인됨)**.
- 결론의 범위는 단색 마젠타 12×12, α 0.3, σ 0.01, pc=100%입니다.

## 1. ext-alpha03과 같은 입력인지

- gate(`models/gate.json`), 파일럿 결과(`pilot/alpha.json`), 순서가 확실한 쌍(`pairs.json`)이 ext-alpha03과 바이트 단위로 같고, counterfactual 점수 목록(manifest)도 run 이름 말고는 같습니다 **(확인됨: diff)**.
- 그래서 counterfactual, scale 0.5, scale 1의 점수와 response, order margin이 ext-alpha03과 소수 셋째 자리까지 같습니다(아래 표). 바뀐 것은 placebo뿐입니다.

## 2. 판정

| 항목 | 값 |
|---|---|
| 판정 | **2행** (ext-alpha03과 같음) |
| 뒤집힌 쌍 | Grad-CAM–IG, order margin −0.043, 95% 구간 [−0.057, −0.031] |
| 1행의 세 조건 | 단조 ✓, negative control 평탄 ✓, **placebo(black) 평탄 ✗** |
| Step 7 self check | 최대 차이 7.8×10⁻¹⁶ (100행, 기준 10⁻⁹) |

## 3. response와 black placebo

| 조건 | IG | GB | Saliency | Grad-CAM |
|---|---|---|---|---|
| 실제 leaked part, scale 0.5 | +0.289 | +0.140 | +0.219 | +0.224 |
| 실제 leaked part, scale 1 | +0.501 | +0.529 | +0.366 | +0.379 |
| **black placebo** (90% 구간) | −0.059 [−0.088, −0.032] | −0.010 [−0.015, −0.005] | −0.062 [−0.080, −0.044] | −0.081 [−0.094, −0.067] |
| scale 1 − black (95% 구간) | +0.560 [+0.516, +0.602] | +0.539 [+0.463, +0.610] | +0.427 [+0.369, +0.486] | +0.459 [+0.423, +0.500] |
| 참고: ext-alpha03의 orth placebo | −0.049 | −0.005 | −0.024 | −0.041 |
| 참고: ext-alpha03의 green placebo | −0.171 | −0.033 | −0.152 | −0.112 |

- black placebo는 Guided Backprop에서만 ±0.03 안이고, 나머지 세 method에서는 0.03보다 더 내려갔습니다 **(확인됨)**.
- 사전 등록의 읽는 규칙대로 씁니다. **직접 넣었을 때 모델이 반응하지 않은 성분도 NLI로 지운 칸에 번지면 점수를 움직입니다. 그래서 이 설계로는 순서 반전의 원인을 학습된 shortcut 정보로 좁힐 수 없습니다.**
- 다만 방향은 다릅니다. 실제 leaked part는 고양이 확률을 +0.37~+0.53 올리고, black은 −0.01~−0.08 내립니다. 둘의 차이는 네 method 모두 95% 하한이 +0.37 이상입니다. "같은 크기의 아무 성분이나 넣으면 같은 효과가 난다"는 이 숫자로는 성립하지 않습니다. 같은 크기의 성분이 남은 watermark 근처에 들어오면 확률이 조금 움직이고(이 run에서 최대 0.08), 실제 leaked part는 그보다 훨씬 크게 반대 방향으로 움직인다고 읽습니다 **(해석)**.
- 직접 삽입 시험(약한 watermark 위, 검증 사진)에서는 black이 +0.011이었는데 Step 7에서는 −0.06~−0.08입니다. 직접 삽입은 칸 전체에 성분을 넣고, Step 7은 지운 칸에만 NLI로 번진 성분을 크기 맞춤 배수 r(0.44~1766)로 키워 넣습니다. 두 조건의 차이 때문에 선택 기준이 Step 7 반응을 예측하지 못했습니다 **(해석)**.

## 4. placebo 크기 맞춤

| 종류 | 칸 수 | r 최소 | r 최대 |
|---|---|---|---|
| black | 4,875,232 | 0.442 | 1766.4 |

r 최대 1766은 모델 없는 사전 확인(사진 21장)의 최댓값과 같습니다. 칸에 거의 검정인 픽셀이 많은 사진에서 black leaked part가 매우 작아 크게 키워집니다 **(확인됨)**.

## 5. ext-checker2: 다시 돌리지 않고 기존 기록을 읽음

사전 등록 2절대로, 체커보드 모델에서 고른 성분(gray)은 ext-checker2의 Step 7에서 이미 채점됐으므로 다시 돌리지 않았습니다.

- **입력이 같은 이유.** ext-checker2의 `placebo-gray`는 같은 모델(가중치 sha256이 `models/checkpoints.json`과 같음, P3 job 224216에서 확인), 같은 사진, 같은 noise seed, 같은 잠긴 Step 7 코드로 채점됐습니다. gray를 판정용 첫째 종류로 다시 잠가도 바뀌는 것은 label("placebo-gray" → "placebo")뿐이고 채움과 점수는 같습니다(`steps/step7/imputations.py`의 `PlaceboImputation`은 kind만 받음). P3 선택은 검증 사진 직접 삽입이라 Step 7 결과와 독립입니다.
- **기록 (`out/ext-checker2/analysis/summary.json`, `by_role.main.placebo-gray.response`):** IG −0.038 [−0.057, −0.021], GB +0.000 [−0.002, +0.002], Saliency +0.050 [+0.042, +0.058], Grad-CAM +0.039 [+0.027, +0.052] (90% 구간). IG, Saliency, Grad-CAM이 ±0.03 밖이라 평탄하지 않습니다 **(확인됨)**.
- 체커보드에서도 직접 삽입 시험을 통과한 성분이 Step 7에서는 점수를 움직였습니다. 단색 run과 같은 결론입니다.

## 6. 그림

![curves](figures/1_curves_by_fill.png)
![responses](figures/3_responses.png)
![order margins](figures/4_order_margins.png)
![example fills](figures/5_example_fills.png)
