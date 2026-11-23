# run-002 결과와 분석

**한 줄 요약.** 기존 ROAD는 지운 watermark 신호의 상당 부분(이 run에서 30~98%)을 채운 값에 되돌려 놓습니다. 그래서 Grad-CAM, Integrated Gradients(IG), Saliency의 ROAD 점수가 모두 1 근처에 붙었습니다. method order(점수 순서)는 뒤집히지 않았지만, 세 method는 서로 구분되지 않았습니다.

- 판정은 4절 판정표의 **4행 "response는 있지만 method order는 유지된다"**입니다(`out/run-002/analysis/verdict.json`).
- 결론의 범위는 주 조건(pc=100%), 이 모델 12개, 마젠타 watermark입니다.
- 2절의 "되찾은 비율", 3절, 4절의 천장 해석, 5절, 6절의 placebo 해석, 7절의 넓힌 k 구간, 8절의 사진 예시는 판정 뒤에 한 탐색입니다. 판정을 바꾸지 않습니다.

## 1. 무엇을 비교했나

```mermaid
flowchart LR
  A["고양이 사진 + 마젠타 watermark"] --> B["method가 중요하다고 한 칸 k% 지우기"]
  B --> C1["counterfactual imputation<br/>watermark 없는 사진 기준으로 채움"]
  B --> C2["기존 ROAD = actual imputation (scale 1)<br/>watermark 있는 사진 기준으로 채움"]
  C1 --> D1["모델이 아직 고양이라고 하나?"]
  C2 --> D2["모델이 아직 고양이라고 하나?"]
  D1 --> E["두 결과의 차이 = leaked part의 효과"]
  D2 --> E
```

두 채움(imputation)은 한 성분만 다릅니다.

```text
counterfactual imputation = 이웃값 평균(watermark 없는 사진)               + noise
기존 ROAD 채움            = 이웃값 평균(watermark 없는 사진) + leaked part + noise
                                                           └ 남은 마젠타가 지운 칸으로 번진 성분
```

ROAD 점수는 지운 뒤에도 모델이 고양이를 맞히는 비율의 평균이고, 낮을수록 그 method가 "충실하다"고 봅니다. counterfactual imputation의 점수가 지운 정보가 정말 사라졌을 때의 기준선입니다.

## 2. 결과: 세 단계가 차례로 일어났다

```mermaid
flowchart LR
  L["① leaked part 크기<br/>noise의 9~23배"] --> P["② 고양이 확률 상승<br/>평균 +0.46"] --> S["③ ROAD 점수 상승<br/>세 method가 0.99 이상"]
```

| method | ① leaked part ÷ noise | ② 고양이 확률 변화 (response) | ③ ROAD 점수: counterfactual → 기존 ROAD |
|---|---|---|---|
| Grad-CAM | 23.1 | +0.66 | 0.345 → **0.995** |
| Guided Backprop | 18.6 | +0.59 | 0.150 → 0.768 |
| Integrated Gradients | 15.3 | +0.46 | 0.549 → **0.997** |
| Saliency | 9.3 | +0.14 | 0.880 → **0.999** |

**(확인됨: `out/run-002/analysis/summary.json`, `verdict.json`)** 네 method 모두 response가 equivalence bound(±0.03) 밖이고, Holm 보정 뒤에도 0보다 큽니다.

Saliency의 response(+0.14)가 작은 것은 counterfactual imputation에서 이미 고양이 확률이 0.86이라 올라갈 여유가 0.14뿐이었기 때문입니다. response와 같은 칸(summary range 안의 exposure인 k)에서 확률로 재면, 여유 중 되찾은 몫이 Grad-CAM 98%, IG 99%, Saliency 98%, Guided Backprop 70%입니다 **(확인됨: [tables/verify-output.txt](tables/verify-output.txt) A)**. 정답률로 summary range 전체를 재도 같은 모습입니다([tables/headroom.csv](tables/headroom.csv)).

| ranking | 정답률 counterfactual | 정답률 기존 ROAD | 되찾은 비율 |
|---|---|---|---|
| Guided Backprop | 0.150 | 0.768 | 0.73 |
| Grad-CAM | 0.345 | 0.995 | 0.99 |
| Integrated Gradients | 0.549 | 0.997 | 0.99 |
| Saliency | 0.880 | 0.999 | 0.99 |
| shortcut-first ranking (watermark 칸부터 지우는 기준) | 0.195 | 0.390 | 0.24 |

## 3. 왜 method마다 되살아나는 정도가 다른가: 지운 칸을 둘러싼 이웃

NLI는 지운 칸을 이웃값의 가중 평균으로 채웁니다. 그래서 지운 watermark 칸의 이웃 가운데 **아직 남아 있는 watermark 칸이 차지하는 비중**이 클수록, 채운 값이 마젠타에 가까워집니다. 이웃에 사진 밖은 들어가지 않습니다.

아래 표는 사진 200장 × 모델 12개 × summary range k에서 잰 값입니다 **(확인됨: [tables/verify_by_coverage.csv](tables/verify_by_coverage.csv))**.

- **이웃 중 watermark 비중:** 지운 watermark 칸의 지우지 않은 이웃(8방향) 중 watermark 칸의 비율
- **되살린 비율:** 지운 watermark 칸에서 원래 watermark 성분 중 채운 값에 돌아온 몫

| ranking | coverage 0.5~0.75: 이웃 중 watermark 비중 | 되살린 비율 | coverage 0.75~1: 이웃 중 watermark 비중 | 되살린 비율 | 기존 ROAD P(cat) (0.75~1) |
|---|---|---|---|---|---|
| Grad-CAM | 0.93 | 0.83 | 0.91 | 0.68 | 0.93 |
| Integrated Gradients | 0.85 | 0.82 | 0.74 | 0.74 | 0.93 |
| Saliency | 0.92 | 0.81 | – | – | – |
| Guided Backprop | 0.71 | 0.64 | 0.60 | 0.50 | 0.45 |
| shortcut-first ranking | 0.38 | 0.38 | 0.27 | 0.30 | 0.09 |

- 일부만 지운 모든 칸을 합쳐 보면, 이웃 중 watermark 비중과 되살린 비율의 상관이 0.94입니다 **(확인됨: [tables/verify-output.txt](tables/verify-output.txt) D)**. method 사이의 차이는 대부분 이 비중으로 설명됩니다.
- watermark를 모두 지우면 남은 마젠타가 없어서 효과가 0입니다. summary range에서 이렇게 되는 것은 shortcut-first ranking(k 15~18)뿐입니다(4절).
- shortcut-first ranking은 watermark를 위쪽 줄부터 지우므로, 지운 칸의 이웃 절반 이상이 원래 사진 쪽입니다. 그래서 가장 덜 되살아납니다.
- Grad-CAM은 map이 4×4라 사진의 8×8 블록 단위로 지웁니다. watermark(행·열 20~31)는 오른쪽 아래 블록 4개에 걸쳐 있고, Grad-CAM은 그중 watermark 안쪽 블록부터 지웁니다. 이 블록의 바깥 두 면은 사진 가장자리라서, 지운 자리의 이웃이 거의 남은 watermark뿐입니다(비중 0.91~1.0) **(해석: 블록 구조와 이웃 비중에서 추론)**.
- 앞선 판의 "흩어서 지우면 더 번진다"는 설명은 Grad-CAM에 맞지 않아 뺐습니다. 지운 watermark 칸 바로 옆에 남은 watermark가 있는 비율이 Grad-CAM 0.30, Guided Backprop 0.36으로 Grad-CAM이 더 낮기 때문입니다.

![response by coverage](figures/a2_response_by_coverage.png)

가로축은 watermark 중 지운 비율(coverage)입니다. 둘째 칸(기존 ROAD)에서 Grad-CAM, IG, Saliency의 선은 coverage가 클수록 0.9 이상까지 오르고, Guided Backprop과 shortcut-first ranking의 선은 coverage가 높아지면 다시 내려갑니다.

## 4. 왜 "순서 유지"로 판정됐나: 보는 구간이 천장에 걸림

![accuracy vs k per fill](figures/a1_curves_by_fill.png)

**빨간 선(기존 ROAD)과 노란 띠(summary range)만 보면 됩니다.**

```text
ROAD 점수 = 노란 띠(k 3~18%) 안의 평균 정답률

기존 ROAD에서 정답률이 1 아래로 떨어지기 시작하는 k
  Guided Backprop  ~5%    ← 띠 안에서 떨어짐 → 0.768
  Grad-CAM         ~18%   ┐
  IG               ~30%   ├ 띠 안에서는 모두 1 → 0.995, 0.997, 0.999
  Saliency         ~90%   ┘
```

- 띠 밖에서는 빨간 선이 Grad-CAM < IG < Saliency 순서로 떨어집니다. counterfactual imputation의 순서와 같습니다. 7절에서 구간을 넓혀 숫자로 확인했습니다.
- 띠 안에서는 세 method의 점수 차이가 0.002~0.005뿐입니다. order margin(counterfactual 순서 방향으로 부호를 맞춘 점수 차이)이 Grad-CAM–IG 0.002(95% 구간 [−0.00002, 0.005]), IG–Saliency 0.002, Grad-CAM–Saliency 0.005입니다. "뒤집힘"(95% 상한 < 0)에 해당하는 쌍이 없어 판정이 4행이 됐습니다 **(확인됨)**.
- 12개 모델 중 10개에서 세 method의 점수가 모두 0.99 이상입니다 **(확인됨: [tables/analyze-output.txt](tables/analyze-output.txt))**.
- 노란 띠는 결과를 보기 전에 counterfactual 곡선 기준(정답 class 확률 0.1~0.9)으로 정했습니다. 그래서 기존 ROAD 곡선이 갈리는 k 20~90은 처음부터 띠 밖이었습니다. 이 판정의 "순서 유지"는 "method를 가를 힘이 사라진 구간에서 반전이 없었다"로 읽습니다 **(해석)**.

**빨간 선이 0으로 떨어지는 곳은 마지막 watermark 칸이 지워지는 곳입니다.** "남아 있다"는 그 watermark 칸이 method의 순위에서 top-k 밖이라는 뜻입니다. method의 순위에서 마지막 watermark 칸이 몇 번째인지 셌습니다 **(확인됨: [tables/full-erase-output.txt](tables/full-erase-output.txt))**.

| ranking | watermark 144칸을 모두 지우는 데 필요한 칸 수 (중앙값) | k로 환산 | summary range(k 3~18)에서 watermark가 통째로 지워진 칸 |
|---|---|---|---|
| shortcut-first ranking | 144 | 15 | k 15~18 전부 |
| Grad-CAM | 255 | 25 | 없음 |
| Guided Backprop | 600 | ~59 | 없음 |
| Integrated Gradients | 900 | ~88 | 없음 |
| Saliency | 1004 | ~98 | 없음 |

- summary range 안에서는 네 method 모두 watermark가 항상 일부 남아 있습니다. counterfactual 확률이 중간(0.1~0.9)인 k로 띠를 골랐기 때문에 당연한 결과이고, leaked part가 생기는 조건이 이 구간 내내 성립합니다.
- 위 k는 그림의 빨간 선이 0이 되는 k(Grad-CAM ~25, Guided Backprop 40~60, IG 90~99)와 맞습니다. 칸이 조금이라도 남아 있으면 leaked part가 그것을 퍼뜨려 모델이 고양이라고 하고, 마지막 칸이 지워져야 leaked part가 0이 됩니다.
- 그래서 leaked part가 있는 기존 ROAD는 "watermark를 얼마나 많이 지웠나"보다 **"watermark의 가장 덜 중요한 칸을 언제 지우나"**에 가까운 것을 잽니다 **(해석)**. counterfactual imputation의 정답률(검은 선)은 지운 양에 따라 서서히 떨어집니다.

## 5. 모델은 watermark의 양에 반응하나 (탐색)

watermark 영역에 남은 양(지우지 않은 칸)과 되살아난 양을 합쳐 "watermark의 양"으로 보고, 두 채움의 고양이 확률을 같은 축에 놓았습니다. counterfactual imputation은 되살리는 것이 없으므로 남은 양만 셉니다 **(확인됨: [tables/verify_amount.csv](tables/verify_amount.csv), [tables/verify_amount_by_method.csv](tables/verify_amount_by_method.csv))**.

| watermark의 양 | counterfactual P(cat) | 기존 ROAD P(cat) |
|---|---|---|
| 0.4~0.5 | 0.18 | 0.15 |
| 0.5~0.6 | 0.32 | 0.37 |
| 0.6~0.7 | 0.43 | 0.58 |
| 0.7~0.8 | 0.72 | 0.86 |
| 0.8~0.9 | 0.89 | 0.96 |

- method를 합쳐 보면 두 곡선이 비슷합니다. 남아 있든 되살아났든 watermark가 많을수록 고양이라고 합니다.
- method별로 나누면 기존 ROAD에서 양이 같아도 확률이 크게 다릅니다. 양 0.5~0.6에서 Grad-CAM 0.92, Guided Backprop 0.42, shortcut-first ranking 0.30입니다.
- 따라서 남은 watermark의 양이 큰 축이지만, watermark 영역 안에서 어느 부분이 남거나 되살아났는지도 작용합니다 **(해석)**. 여기의 "양"은 watermark 영역 안만 세고, 영역 밖으로 번진 성분(지운 칸 에너지의 0~7%)은 넣지 않았습니다.

## 6. 대조군 두 개

| 대조군 | 기대 | 결과 | 의미 |
|---|---|---|---|
| negative control model (watermark를 본 적 없는 모델) | 반응 없음 | ±0.006, 반응 없음 ✓ | "채우는 방식 자체가 모델을 흔든다"는 반론을 막음 |
| placebo leaked part (마젠타 대신 초록을 같은 크기로 번지게 함) | 반응 없음 | 주 조건 모델 −0.03~−0.18, negative control model −0.03~−0.05. 확률이 **내려감** ✗ | 아래 두 설명 중 무엇인지는 아직 모름 |

placebo의 음의 반응에는 두 설명이 남아 있습니다. 둘 다 **(해석)**이고 이 run의 데이터로는 가르지 않았습니다.

- **초록 자체가 "고양이 아님" 쪽 단서.** watermark를 본 적 없는 negative control model도 −0.03~−0.05로 반응한 것을 설명합니다.
- **초록은 마젠타의 반대 색.** 마젠타 (255, 0, 255)와 초록 (0, 255, 0)은 RGB에서 정반대입니다. watermark에 의존하는 주 조건 모델에게는 지운 자리의 초록빛이 "마젠타가 없다"는 증거로 더 강하게 작용할 수 있습니다. 주 조건 모델의 반응(최대 −0.18)이 negative control model보다 큰 것을 설명합니다.

placebo가 기대와 달랐기 때문에, 순서가 뒤집혔더라도 판정 1("원인은 leaked part다")은 쓸 수 없었습니다. docs/experiment.md 6절이 열린 문제로 둔 placebo 색 문제가 실제로 나타났습니다. scale 0.5 → 1에서 response가 커지는 조건(단조)은 네 method 모두 성립했습니다.

## 7. k 구간을 넓히면 순서는 어떻게 되나 (탐색)

4절의 천장은 summary range(k 3~18) 안의 일입니다. Step 5와 Step 7은 k 눈금 39개(1~30, 35~50은 5 간격, 60~90은 10 간격, 99)를 모두 점수로 남겼으므로, 학습이나 새 채움 계산 없이 저장된 점수만으로 ROAD 점수를 내는 k 구간을 바꿔 볼 수 있습니다. 구간은 판정 뒤에 골랐으므로 이 절은 탐색입니다.

계산은 Step 8과 같습니다. ROAD 점수(정답률), order margin, `pairs.json`에 잠근 쌍의 방향, 모델과 사진을 함께 다시 뽑는 bootstrap(5000회, seed 0)을 `roadleak.stats`로 그대로 씁니다. summary range의 order margin과 95% 구간이 `verdict.json`과 같게 나오는 것을 스크립트가 먼저 확인합니다 **(확인됨: [tables/order-by-k-output.txt](tables/order-by-k-output.txt))**.

![accuracy by k](figures/a3_order_by_k.png)

구간 네 개에서 ROAD 점수(주 조건 모델 12개, noise seed 2·3)를 냈습니다. 논문 눈금은 ROAD 공개 코드의 CIFAR-10 비율(`noretrain_params.json`의 0.1~0.5, 0.7, 0.9)이고 60과 80은 들어 있지 않습니다 **(확인됨: [tables/order_by_k_scores.csv](tables/order_by_k_scores.csv))**.

| 구간 | 채움 | Guided Backprop | Grad-CAM | IG | Saliency |
|---|---|---|---|---|---|
| summary range (k 3~18) | counterfactual | 0.150 | 0.345 | 0.549 | 0.880 |
| | 기존 ROAD | 0.768 | 0.995 | 0.997 | 0.999 |
| k 20~90 | counterfactual | 0.000 | 0.000 | 0.027 | 0.305 |
| | 기존 ROAD | 0.088 | 0.187 | 0.758 | 0.934 |
| 논문 눈금 (10~50, 70, 90) | counterfactual | 0.001 | 0.040 | 0.097 | 0.292 |
| | 기존 ROAD | 0.175 | 0.262 | 0.660 | 0.883 |
| k 전체 (1~99) | counterfactual | 0.112 | 0.192 | 0.293 | 0.578 |
| | 기존 ROAD | 0.418 | 0.572 | 0.855 | 0.942 |

기존 ROAD의 order margin(counterfactual 순서 방향으로 부호를 맞춘 점수 차이, 0보다 작으면 뒤집힘)입니다. 괄호는 95% 구간입니다 **(확인됨: [tables/order_by_k_margins.csv](tables/order_by_k_margins.csv))**.

| 쌍 | summary range | k 20~90 | 논문 눈금 | k 전체 |
|---|---|---|---|---|
| Grad-CAM–IG | 0.002 [−0.000, 0.005] | 0.571 [0.544, 0.598] | 0.397 [0.365, 0.428] | 0.283 [0.269, 0.296] |
| IG–Saliency | 0.002 [0.001, 0.004] | 0.176 [0.156, 0.196] | 0.223 [0.204, 0.241] | 0.087 [0.077, 0.097] |
| Grad-CAM–Saliency | 0.005 [0.002, 0.008] | 0.747 [0.729, 0.766] | 0.620 [0.597, 0.643] | 0.370 [0.359, 0.381] |
| Grad-CAM–Guided Backprop | 0.227 [0.172, 0.282] | 0.099 [0.065, 0.129] | 0.087 [0.066, 0.107] | 0.155 [0.118, 0.188] |

- **네 구간에서는 뒤집힌 쌍이 없습니다.** 네 구간 모두에서 기존 ROAD의 순서는 Guided Backprop < Grad-CAM < IG < Saliency로 counterfactual imputation과 같고, Holm 보정과 95% 상한 기준으로 뒤집힌 쌍이 0개입니다. 표에 없는 두 쌍(Guided Backprop–IG, Guided Backprop–Saliency)도 같습니다 **(확인됨)**. 다만 평균을 시작하는 k를 더 뒤로 옮기면 한 쌍이 뒤집힙니다(7.1).
- **summary range 밖에서는 기존 ROAD도 method를 가릅니다.** summary range에서 0.002~0.005였던 Grad-CAM, IG, Saliency 사이의 차이가 k 20~90에서는 0.18~0.75입니다 **(확인됨)**.
- **두 채움이 method를 가르는 구간이 다릅니다.** k 20~90에서 counterfactual imputation은 Guided Backprop, Grad-CAM, IG가 0 근처라 이 구간에서는 가르지 못하고, 기존 ROAD는 k 3~18에서 가르지 못합니다. leaked part는 순서를 섞지 않고 곡선 전체를 큰 k 쪽으로 옮겼습니다. "순서가 같다"는 같은 k에서의 비교가 아니라, 각 채움이 method를 가르는 구간에서의 순서가 같다는 뜻입니다 **(해석)**.
- **Grad-CAM 곡선에는 절벽이 있습니다.** 기존 ROAD에서 Grad-CAM의 정답률은 k 24에서 0.442, k 25에서 0.002입니다. 4절의 표에서 Grad-CAM이 watermark를 통째로 지우는 k가 25이므로, 마지막 watermark 블록이 지워지는 순간 leaked part가 사라집니다 **(확인됨: [tables/order_by_k_curve.csv](tables/order_by_k_curve.csv)과 4절 표)**. counterfactual imputation의 Grad-CAM은 같은 구간에서 서서히 떨어집니다.
- 순서가 유지된 것은 이 네 method의 지우는 방식에서 나온 결과일 수 있습니다. watermark를 흩어 지우는 method와 덩어리로 지우는 method의 쌍이라면 넓힌 구간에서도 뒤집힐 수 있습니다. 이것은 다음 run의 양성 대조 ranking(watermark rows-first와 lattice-first)이 확인합니다 **(해석)**.

이 결과를 판정에 쓰려면 다음 run에서 "summary range 밖 구간의 order margin"을 결과를 보기 전에 등록해야 합니다 **(제안)**. 등록할 구간이 논문 눈금이면 값은 10, 20, 30, 40, 50, 70, 90입니다. 7.1처럼 구간의 시작점에 따라 순서가 바뀔 수 있으므로, 구간은 하나만 등록합니다.

### 7.1 평균을 시작하는 k를 옮기면 (탐색)

7절의 네 구간은 몇 개를 골라 본 것입니다. 여기서는 구간의 끝을 k 90에 두고, 시작점 L을 k 눈금의 3부터 50까지 하나씩 옮기며 [L, 90]에서 ROAD 점수와 order margin을 다시 냈습니다. 계산은 7절과 같습니다(`roadleak.stats`, 잠근 쌍 방향, bootstrap 5000회) **(확인됨: [tables/order_by_lower_k.csv](tables/order_by_lower_k.csv), [tables/order-by-lower-k-output.txt](tables/order-by-lower-k-output.txt))**.

![order by lower k](figures/a7_order_by_lower_k.png)

Grad-CAM–Guided Backprop 쌍입니다. order margin이 0보다 작으면 counterfactual 순서(Guided Backprop이 더 낮은 점수)와 반대입니다.

| 시작점 L | counterfactual GB | counterfactual GC | 기존 ROAD GB | 기존 ROAD GC | order margin (95% 구간) | 뒤집힘 (Holm) |
|---|---|---|---|---|---|---|
| 3 | 0.067 | 0.153 | 0.397 | 0.564 | +0.168 [+0.128, +0.204] | 아니오 |
| 10 | 0.000 | 0.032 | 0.257 | 0.459 | +0.202 [+0.155, +0.245] | 아니오 |
| 18 | 0.000 | 0.000 | 0.112 | 0.256 | +0.143 [+0.107, +0.177] | 아니오 |
| 20 | 0.000 | 0.000 | 0.088 | 0.187 | +0.099 [+0.065, +0.129] | 아니오 |
| 22 | 0.000 | 0.000 | 0.068 | 0.112 | +0.044 [+0.015, +0.070] | 아니오 |
| 23 | 0.000 | 0.000 | 0.059 | 0.071 | +0.012 [−0.015, +0.034] | 아니오 |
| 24 | 0.000 | 0.000 | 0.050 | 0.030 | −0.020 [−0.045, −0.001] | 예 |
| 25 | 0.000 | 0.000 | 0.043 | 0.001 | −0.042 [−0.065, −0.024] | 예 |
| 30 | 0.000 | 0.000 | 0.010 | 0.000 | −0.010 [−0.017, −0.005] | 예 |
| 50 | 0.000 | 0.000 | 0.000 | 0.000 | −0.000 [−0.001, −0.000] | 예 |

각 곡선이 떨어지는 k입니다(첫 k 눈금 기준) **(확인됨: [tables/order_by_lower_k_drop.csv](tables/order_by_lower_k_drop.csv))**.

| method | counterfactual 정답률 < 0.5 | 기존 ROAD 정답률 < 0.5 | (모델, 사진)의 절반에서 watermark가 통째로 지워진 k |
|---|---|---|---|
| Guided Backprop | 5 | 16 | 60 |
| Grad-CAM | 8 | 24 | 25 |
| IG | 11 | 60 | 90 |
| Saliency | 25 | 90 | 99 |

- **시작점이 k 24 이상이면 Grad-CAM–Guided Backprop 쌍이 뒤집힙니다.** L 24~50의 모든 구간에서 Holm 보정 뒤에도 95% 상한이 0보다 작습니다. 나머지 다섯 쌍은 어느 L에서도 뒤집히지 않습니다(가장 작은 95% 하한이 IG–Saliency의 0.083) **(확인됨)**.
- **뒤집히는 이유는 Guided Backprop의 꼬리입니다.** Grad-CAM은 k 25에서 watermark가 통째로 지워져 점수가 0이 되고, Guided Backprop은 덩어리로 지우면서 순위가 낮은 watermark 칸 몇 개를 k 60 근처까지 남겨 점수가 0.04~0.01로 천천히 줄어듭니다. 구간이 Grad-CAM의 절벽 뒤에서 시작하면 이 꼬리만 남습니다 **(해석: 위 두 표와 4절 표에서 추론)**.
- **"떨어지는 지점"의 순서는 기준에 따라 다릅니다.** 정답률이 0.5 아래로 내려가는 k는 두 채움 모두 Guided Backprop < Grad-CAM < IG < Saliency로 counterfactual 순서와 같습니다. watermark가 통째로 지워지는 k는 Grad-CAM(25) < Guided Backprop(60)으로 두 method의 순서가 반대입니다. 기존 ROAD의 점수는 이 두 가지가 섞인 것이라, 어느 k를 평균하느냐에 따라 Guided Backprop과 Grad-CAM의 순서가 갈립니다 **(해석)**.
- **뒤집힌 크기는 작고, 그 구간에서 counterfactual은 두 method를 가르지 못합니다.** order margin은 가장 클 때 −0.042(L 25)이고 L 40 이후는 0.002 이하입니다. L 18 이상에서 counterfactual 점수는 두 method 모두 0.000이므로, "뒤집힘"은 summary range에서 잠근 counterfactual 순서에 대한 말입니다. 시작점 L은 결과를 본 뒤 옮겨 본 것이라 판정에 쓰지 않습니다.
- 정리하면, 기존 ROAD의 method order는 평균하는 k 구간에 달려 있습니다. summary range에서는 세 method가 천장에 붙어 구분되지 않고, 넓힌 구간에서는 갈리지만, 구간의 시작점을 옮기면 Grad-CAM과 Guided Backprop의 순서가 뒤집힙니다 **(해석)**.

## 8. 사진 한 장에서 본 채움 (탐색)

그림 2는 counterfactual imputation만 보여 줍니다. 이 절은 같은 사진(main-000, test photo 60000, noise seed 2)에서 지운 칸이 세 채움으로 어떻게 채워지는지 보여 줍니다. 그림 아래 P(cat)은 Step 5와 Step 7이 그 이미지를 모델에 넣어 저장한 값이고, 새로 모델에 넣은 것은 없습니다 **(확인됨: [tables/fill-figures-output.txt](tables/fill-figures-output.txt))**.

- **counterfactual fill:** watermark 없는 사진의 이웃값으로 채움 (Step 5)
- **existing ROAD fill:** 기존 ROAD 채움. counterfactual fill에 leaked part를 더한 것 (Step 7, scale 1)
- **placebo fill:** counterfactual fill에 초록 watermark의 leaked part를 같은 크기로 더한 것 (Step 7)

Step 7의 채움 코드는 `run_step7`만 불러올 수 있게 막혀 있어서, 그림의 채움은 같은 정의(NLI 풀이, 저장된 noise, 잠근 placebo 크기 규칙)로 다시 만들었습니다(`scripts/fill_figures.py`).

### 8.1 같은 칸, 세 가지 채움 (k 10%)

![fill compare](figures/a4_fill_compare.png)

| method | counterfactual | 기존 ROAD | placebo |
|---|---|---|---|
| Guided Backprop | 0.01 | 0.84 | 0.00 |
| Grad-CAM | 0.17 | 1.00 | 0.04 |
| IG | 0.21 | 1.00 | 0.06 |
| Saliency | 0.99 | 1.00 | 0.93 |

- 지운 칸은 세 채움에서 같고, 다른 것은 채운 값뿐입니다. 기존 ROAD fill에서는 지운 watermark 자리에 마젠타가 돌아와 원본과 거의 구분되지 않고, P(cat)이 0.17~0.21에서 1.00으로 오릅니다(Grad-CAM, IG).
- 맨 오른쪽 칸(leaked part)은 두 채움의 차이를 확대한 것입니다. 마젠타 성분이 지운 watermark 자리에만 있습니다.
- placebo fill은 같은 자리에 초록을 채웁니다. 이 사진에서도 P(cat)이 counterfactual보다 내려갑니다(6절).

### 8.2 Grad-CAM을 k를 따라 보기

![gradcam k strip](figures/a5_gradcam_k_strip.png)

| k | 5 | 10 | 18 | 22 | 24 | 25 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|
| 남은 watermark 칸 | 93 | 61 | 33 | 17 | 8 | 0 | 0 | 0 |
| counterfactual P(cat) | 0.96 | 0.17 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 기존 ROAD P(cat) | 1.00 | 1.00 | 1.00 | 1.00 | 0.41 | 0.00 | 0.00 | 0.00 |

- counterfactual fill에서는 watermark가 줄어드는 만큼 P(cat)이 내려갑니다. 기존 ROAD fill에서는 watermark가 17칸만 남아도 지운 자리 전체가 마젠타로 채워져 P(cat)이 1.00이고, 마지막 8칸이 지워지는 k 25에서 한 번에 0이 됩니다. 7절의 평균 곡선(k 24 0.442 → k 25 0.002)과 같은 모습입니다 **(확인됨)**.
- Grad-CAM은 k 5에서 watermark 안을 흩어서 지웁니다. map이 4×4라 8×8 블록 안의 값이 모두 같고, 그 안의 순서는 동점 seed가 정하기 때문입니다 **(해석: 그림과 map 해상도에서 추론)**. 흩어 지운 칸은 이웃이 남은 watermark라서 거의 그대로 되살아납니다(3절).

### 8.3 watermark 확대 (k 10%)

![watermark zoom](figures/a6_watermark_zoom.png)

맨 오른쪽 칸은 지운 watermark 칸마다 원래 watermark 성분 중 기존 ROAD 채움에 돌아온 몫(0 = 깨끗한 사진 값, 1 = watermark 그대로)입니다. 회색은 지우지 않은 watermark 칸입니다.

| method | 지운 watermark 칸 (144칸 중) | 돌아온 몫 평균 | 기존 ROAD P(cat) |
|---|---|---|---|
| Guided Backprop | 91 | 0.50 | 0.84 |
| Grad-CAM | 83 | 0.99 | 1.00 |
| IG | 48 | 0.98 | 1.00 |
| Saliency | 17 | 0.97 | 1.00 |

- Guided Backprop은 watermark 왼쪽 위를 덩어리로 지웁니다. 덩어리 안쪽(사진 쪽 이웃이 많은 곳)은 0에 가깝고, 남은 watermark에 닿은 가장자리만 1에 가깝습니다. 그래서 평균 0.50이고 P(cat)도 1에 붙지 않습니다.
- Grad-CAM, IG, Saliency는 지운 칸이 남은 watermark에 둘러싸여 거의 모든 칸이 0.9 이상 돌아옵니다. 3절의 "이웃 중 watermark 비중"이 한 사진에서 보이는 모습입니다 **(해석: 한 사진의 예시이며, 3절 표가 평균)**.

## 정리

```text
보인 것     기존 ROAD는 지운 watermark 신호의 30~98%를 채운 값에 되돌린다 → 점수가 크게 편향된다
           되돌리는 정도는 지운 칸을 둘러싼 이웃 중 남은 watermark의 비중으로 대부분 설명된다(상관 0.94)
           leaked part가 있으면 ROAD는 "마지막 watermark 칸을 언제 지우나"에 가까운 것을 잰다
못 보인 것  순서가 뒤집히는지 → summary range(k 3~18)에서는 세 method가 모두 천장이라 판단 불가
           넓힌 구간(k 20~90, 논문 눈금, k 전체)에서는 method가 갈리고 뒤집힌 쌍이 없다(7절, 탐색)
           구간 시작점을 k 24 이상으로 옮기면 Grad-CAM–Guided Backprop이 뒤집힌다(7.1, 탐색)
다음 run    summary range 밖 구간 미리 등록 · 양성 대조 · placebo 색 교체 · 천장을 피할 α나 watermark 크기
```

다음 run에서 정할 것 **(제안)**:

- summary range 밖에서 갈리는 차이를 볼 지표를 결과를 보기 전에 등록합니다. 7절의 넓힌 구간(예: 논문 눈금 10, 20, 30, 40, 50, 70, 90)이 후보입니다.
- placebo 색을 바꿉니다. 같은 마젠타를 다른 위치에 두는 안(3.4절), 또는 negative control model이 반응하지 않는 색을 미리 확인하는 안.
- 천장을 피하려면 α를 낮추거나 watermark를 작게 합니다.

## 부록 A. 사전 등록한 단계별 결과

- **gate (Step 4).** 주 조건 모델 12개 모두 1.000. negative control model 4개는 0.010, 0.018, 0.019, 0.014로 모두 0.05 이하. [그림 1](figures/1_gate.png)
- **summary range와 N (Step 3).** α 0.5, summary range k 3~18(16개), 순서가 확실한 쌍의 최소 수 N=6.
- **counterfactual imputation의 순서 (Step 5).** Guided Backprop 0.150 < Grad-CAM 0.345 < IG 0.549 < Saliency 0.880. 6쌍 모두 95% 구간이 0을 포함하지 않음. [그림 3](figures/3_road_curves.png), [그림 4](figures/4_scores_per_model.png), [그림 5](figures/5_pairs_bootstrap.png), [그림 6](figures/6_coverage_vs_score.png)
- **핵심 결과 그림 (Step 8).**

![leaked part scale](../../out/run-002/analysis/leaked-part-scales.png)

- **seed별 Grad-CAM과 IG.** Grad-CAM 점수가 IG 이상인 모델은 counterfactual과 기존 ROAD에서 같은 2개(main-001, main-005)입니다.

## 부록 B. 실행

| 항목 | 값 |
|---|---|
| 코드 | `75e3640` (negative control gate를 run-001 뒤에 바꾼 커밋, PR #66) |
| 태그 | `runs/run-002/prereg-v1`, `prereg-v2`, `delta-lock` (`0e3e0ed`) |
| 장치 | moana-y5, RTX 3090, CPU 8개. `scripts/slurm/e2e.sh` |
| 시간 | Step 3 28분, Step 4 1시간 53분, Step 5 6시간 22분, Step 7 약 24시간(잡 교대 포함), Step 8 19분 |
| 이어 받기 | 잡 220702가 Step 7 도중 1일 제한에 걸렸고, 220703이 잠금 검사를 다시 통과한 뒤 남은 점수 파일 139개만 계산함 **(확인됨)** |

## 부록 C. 다시 만들기

계산 노드에서 저장소 루트로 실행합니다. 숫자와 그림은 모두 `out/run-002/`에서 다시 계산됩니다.

```bash
srun -p debug_ce_ugrad --gres=gpu:1 --cpus-per-task=8 --mem=24G --time=00:30:00 \
  bash -c './.venv/bin/python reports/run-002/scripts/make_figures.py "$DATA_DIR" && ./.venv/bin/python reports/run-002/scripts/analyze.py > reports/run-002/tables/analyze-output.txt'
srun -p debug_ce_ugrad --cpus-per-task=1 --mem=12G --time=00:44:00 \
  ./.venv/bin/python reports/run-002/scripts/verify_logic.py "$DATA_DIR" > reports/run-002/tables/verify-output.txt   # 약 30분
srun -p debug_ce_ugrad --cpus-per-task=1 --mem=6G --time=00:10:00 \
  ./.venv/bin/python reports/run-002/scripts/full_erase.py > reports/run-002/tables/full-erase-output.txt
srun -p debug_ce_ugrad --cpus-per-task=1 --mem=12G --time=00:30:00 \
  ./.venv/bin/python reports/run-002/scripts/order_by_k.py > reports/run-002/tables/order-by-k-output.txt   # 약 2분
srun -p debug_ce_ugrad --gres=gpu:1 --cpus-per-task=16 --mem=48G --time=00:20:00 \
  ./.venv/bin/python reports/run-002/scripts/order_by_lower_k.py > reports/run-002/tables/order-by-lower-k-output.txt   # 약 30초. GPU를 요청해야 CPU를 2개 이상 받음
./.venv/bin/python reports/run-002/scripts/fill_figures.py "$DATA_DIR" > reports/run-002/tables/fill-figures-output.txt   # 약 10초, 깨끗한 작업 트리 필요
```

`make_figures.py`는 그림 1~6(Step 0~6 결과만 사용), `analyze.py`는 그림 a1, a2와 `tables/`의 표, `verify_logic.py`는 2·3·5절의 검증 표(`tables/verify_*`), `full_erase.py`는 4절의 표(`tables/full_erase_by_k.csv`), `order_by_k.py`는 7절의 그림 a3와 표(`tables/order_by_k_*`), `order_by_lower_k.py`는 7.1절의 그림 a7과 표(`tables/order_by_lower_k*`), `fill_figures.py`는 8절의 그림 a4~a6를 만듭니다. `verify_logic.py`는 모델에 새 입력을 넣지 않고, 저장된 점수와 map에 watermark 성분만의 NLI 풀이(Quantus, noise 0)를 더해 계산합니다. `full_erase.py`는 map만 읽고, `order_by_k.py`와 `order_by_lower_k.py`는 저장된 점수만 읽습니다. `fill_figures.py`는 잠근 placebo 크기 규칙을 delta-lock 태그에서 읽으므로 작업 트리에 커밋되지 않은 파일이 없어야 합니다.
