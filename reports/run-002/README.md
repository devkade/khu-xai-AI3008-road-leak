# run-002 결과와 분석

**한 줄 요약.** 기존 ROAD는 지운 watermark를 채우는 과정에서 거의 그대로 되살립니다. 그래서 Grad-CAM, Integrated Gradients(IG), Saliency의 ROAD 점수가 모두 1 근처에 붙었습니다. method order(점수 순서)는 뒤집히지 않았지만, 세 method는 서로 구분되지 않았습니다.

- 판정은 4절 판정표의 **4행 "response는 있지만 method order는 유지된다"**입니다(`out/run-002/analysis/verdict.json`).
- 결론의 범위는 주 조건(pc=100%), 이 모델 12개, 마젠타 watermark입니다.
- 2절의 "되살린 비율", 3절, 4절의 천장 해석, 5절의 placebo 해석은 판정 뒤에 한 탐색입니다. 판정을 바꾸지 않습니다.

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

Saliency의 response(+0.14)가 작은 것은 이미 0.88을 맞혀 올라갈 여유가 0.12뿐이었기 때문입니다. 잃은 정답 중 되찾은 비율로 보면 Grad-CAM, IG, Saliency 모두 **99%**입니다([tables/headroom.csv](tables/headroom.csv)).

| ranking | 정답률 counterfactual | 정답률 기존 ROAD | 되찾은 비율 |
|---|---|---|---|
| Guided Backprop | 0.150 | 0.768 | 0.73 |
| Grad-CAM | 0.345 | 0.995 | 0.99 |
| Integrated Gradients | 0.549 | 0.997 | 0.99 |
| Saliency | 0.880 | 0.999 | 0.99 |
| shortcut-first ranking (watermark 칸부터 지우는 기준) | 0.195 | 0.390 | 0.24 |

## 3. 왜 Guided Backprop만 덜 되살아났나: 지우는 모양

![지우는 모양 개념도](figures/erase_shape.svg)

- 확률 숫자는 실제 데이터에서 watermark 144칸 중 75~99%를 지운 칸만 모은 값입니다. Grad-CAM 0.93, IG 0.92, Guided Backprop 0.41, shortcut-first ranking 0.08입니다 **(확인됨: [tables/response_by_coverage.csv](tables/response_by_coverage.csv))**.
- watermark를 모두 지우면 번질 마젠타가 없어서 효과가 0입니다. summary range에서 shortcut-first ranking 칸의 25%가 여기에 해당합니다.
- Grad-CAM, IG, Saliency는 watermark 안을 흩어서 지우고, Guided Backprop은 덩어리로 지웁니다([그림 2](figures/2_example_photo.png)). 흩어 지우면 지운 칸마다 옆에 마젠타가 남아 채운 값이 거의 마젠타로 돌아온다고 봅니다 **(해석)**. 위 그림은 이 설명을 6×6으로 줄인 개념도입니다.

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

- 띠 밖에서는 빨간 선이 Grad-CAM < IG < Saliency 순서로 떨어집니다. counterfactual imputation의 순서와 같습니다.
- 띠 안에서는 세 method의 점수 차이가 0.002~0.005뿐입니다. order margin(counterfactual 순서 방향으로 부호를 맞춘 점수 차이)이 Grad-CAM–IG 0.002(95% 구간 [−0.00002, 0.005]), IG–Saliency 0.002, Grad-CAM–Saliency 0.005입니다. "뒤집힘"(95% 상한 < 0)에 해당하는 쌍이 없어 판정이 4행이 됐습니다 **(확인됨)**.
- 12개 모델 중 10개에서 세 method의 점수가 모두 0.99 이상입니다 **(확인됨: [tables/analyze-output.txt](tables/analyze-output.txt))**.
- 노란 띠는 결과를 보기 전에 counterfactual 곡선 기준(정답 class 확률 0.1~0.9)으로 정했습니다. 그래서 기존 ROAD 곡선이 갈리는 k 20~90은 처음부터 띠 밖이었습니다. 이 판정의 "순서 유지"는 "method를 가를 힘이 사라진 구간에서 반전이 없었다"로 읽습니다 **(해석)**.

## 5. 대조군 두 개

| 대조군 | 기대 | 결과 | 의미 |
|---|---|---|---|
| negative control model (watermark를 본 적 없는 모델) | 반응 없음 | ±0.006, 반응 없음 ✓ | "채우는 방식 자체가 모델을 흔든다"는 반론을 막음 |
| placebo leaked part (마젠타 대신 초록을 같은 크기로 번지게 함) | 반응 없음 | −0.03~−0.18, 확률이 **내려감** ✗ | 초록 자체가 "고양이 아님" 쪽 단서로 보임. watermark를 본 적 없는 모델도 −0.03~−0.05로 반응함 **(해석)** |

placebo가 기대와 달랐기 때문에, 순서가 뒤집혔더라도 판정 1("원인은 leaked part다")은 쓸 수 없었습니다. docs/experiment.md 6절이 열린 문제로 둔 placebo 색 문제가 실제로 나타났습니다. scale 0.5 → 1에서 response가 커지는 조건(단조)은 네 method 모두 성립했습니다.

## 정리

```text
보인 것     기존 ROAD는 지운 watermark 정보를 99%까지 되살린다 → 점수가 크게 편향된다
           되살리는 정도는 method가 칸을 흩어 지우는지, 덩어리로 지우는지에 달려 있다
못 보인 것  순서가 뒤집히는지 → 보는 구간(k 3~18)에서 세 method가 모두 천장이라 판단 불가
다음 run    보조 구간 미리 등록 · placebo 색 교체 · 천장을 피할 α나 watermark 크기
```

다음 run에서 정할 것 **(제안)**:

- summary range 밖에서 갈리는 차이를 볼 보조 지표(예: 전체 k 평균)를 결과를 보기 전에 등록합니다.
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
```

`make_figures.py`는 그림 1~6(Step 0~6 결과만 사용), `analyze.py`는 그림 a1, a2와 `tables/`의 표를 만듭니다. `figures/erase_shape.svg`는 손으로 그린 개념도이고 데이터가 아닙니다.
