# run-002 결과와 분석

판정은 4절 판정표의 **4행 "response는 있지만 method order는 유지된다"**입니다(`out/run-002/analysis/verdict.json`). 기존 ROAD 채움(actual imputation)은 모든 attribution method에서 정답 class 확률을 크게 올렸고(response), 순서가 확실한 쌍 6개 중 뒤집힌 쌍은 없었습니다. 범위는 주 조건(pc=100%), 이 모델 12개, 마젠타 watermark입니다.

판정 뒤의 분석(2~5절)은 탐색입니다. 판정을 바꾸지 않습니다.

## 실행

| 항목 | 값 |
|---|---|
| 코드 | `75e3640` (negative control gate를 run-001 뒤에 바꾼 커밋, PR #66) |
| 태그 | `runs/run-002/prereg-v1`, `prereg-v2`, `delta-lock` (`0e3e0ed`, origin에 push) |
| 장치 | moana-y5, RTX 3090, CPU 8개. `scripts/slurm/e2e.sh` |
| 시간 | Step 3 28분, Step 4 1시간 53분, Step 5 6시간 22분, Step 7 약 24시간(잡 교대 포함), Step 8 19분 |
| 이어 받기 | 잡 220702가 Step 7 도중 1일 제한에 걸렸고, 220703이 잠금 검사를 다시 통과한 뒤 남은 점수 파일 139개만 계산함 **(확인됨)** |

## 1. 사전 등록한 결과

- **gate (Step 4).** 주 조건 모델 12개 모두 1.000. negative control model 4개는 0.010, 0.018, 0.019, 0.014로 모두 0.05 이하. [그림 1](figures/1_gate.png)
- **summary range와 N (Step 3).** α 0.5, summary range k 3~18(16개), 순서가 확실한 쌍의 최소 수 N=6.
- **counterfactual imputation의 순서 (Step 5).** Guided Backprop 0.150 < Grad-CAM 0.345 < Integrated Gradients 0.549 < Saliency 0.880. 6쌍 모두 95% 구간이 0을 포함하지 않음. [그림 3](figures/3_road_curves.png), [그림 4](figures/4_scores_per_model.png), [그림 5](figures/5_pairs_bootstrap.png)
- **핵심 결과 그림 (Step 8).** ![leaked part scale](../../out/run-002/analysis/leaked-part-scales.png)

| method | response scale 0.5 | response scale 1 (95% 구간) | ROAD 점수 counterfactual → scale 1 |
|---|---|---|---|
| Grad-CAM | 0.41 | 0.66 [0.60, 0.71] | 0.345 → 0.995 |
| Guided Backprop | 0.18 | 0.59 [0.54, 0.65] | 0.150 → 0.768 |
| Integrated Gradients | 0.34 | 0.46 [0.41, 0.51] | 0.549 → 0.997 |
| Saliency | 0.11 | 0.14 [0.10, 0.18] | 0.880 → 0.999 |

- **order margin.** scale 1에서 Guided Backprop과 나머지 세 method의 쌍은 0.23 근처입니다. Grad-CAM–IG 0.002(95% 구간 [−0.00002, 0.005]), IG–Saliency 0.002, Grad-CAM–Saliency 0.005로, 95% 상한이 0보다 작은 쌍은 없습니다.
- **판정 1의 세 조건(판정에는 쓰이지 않음).** scale에 따른 단조 증가는 4개 method 모두 성립했습니다. placebo leaked part의 response는 −0.18~−0.03으로 equivalence bound(±0.03) 밖입니다. negative control model은 scale 0.5와 1에서 ±0.006 안으로 평탄합니다.

## 2. leaked part는 잃은 정답을 거의 되돌린다 (탐색)

counterfactual imputation에서 잃은 정답률 중 scale 1에서 다시 맞힌 몫을 "되돌린 비율"이라고 부릅니다. summary range, 주 조건 모델 12개 기준입니다([tables/headroom.csv](tables/headroom.csv)).

| ranking | 정답률 counterfactual | 정답률 scale 1 | 되돌린 비율 | watermark coverage 평균 |
|---|---|---|---|---|
| Guided Backprop | 0.150 | 0.768 | 0.73 | 0.59 |
| Grad-CAM | 0.345 | 0.995 | 0.99 | 0.54 |
| Integrated Gradients | 0.549 | 0.997 | 0.99 | 0.29 |
| Saliency | 0.880 | 0.999 | 0.99 | 0.12 |
| shortcut-first ranking | 0.195 | 0.390 | 0.24 | 0.70 |

Saliency의 response가 작은 것은 이미 0.88을 맞혀 되돌릴 몫이 적었기 때문입니다. 비율로는 Grad-CAM, IG와 같습니다 **(확인됨: 위 표)**. response의 method 간 차이는 주로 남은 여유에서 옵니다 **(해석)**.

## 3. 번지는 양은 지운 칸의 모양에 달려 있다 (탐색)

![response by coverage](figures/a2_response_by_coverage.png)

coverage는 watermark 144칸 중 지운 칸의 비율입니다([tables/response_by_coverage.csv](tables/response_by_coverage.csv)).

- watermark를 모두 지운 칸(coverage 1)에서는 response가 0입니다. 남은 watermark가 없어 번질 것이 없습니다. summary range에서 shortcut-first ranking 칸의 25%가 여기에 해당합니다.
- coverage 0.75~1 구간에서 scale 1의 정답 class 확률은 Grad-CAM 0.93, IG 0.92인데, Guided Backprop은 0.41, shortcut-first ranking은 0.08입니다 **(확인됨)**.
- Grad-CAM, IG, Saliency는 watermark 안을 흩어서 지우고([그림 2](figures/2_example_photo.png)), Guided Backprop과 shortcut-first ranking은 덩어리로 지웁니다. 흩어 지우면 지운 칸마다 옆에 마젠타 칸이 남아 채운 값이 거의 마젠타로 돌아오고, 덩어리로 지우면 안쪽 칸이 덜 번진다고 봅니다 **(해석)**. README의 "번지는 양은 erased region의 모양에 달려 있다"가 실제 모델에서 보인 것입니다.

## 4. "순서 유지"는 천장에서의 결과다 (탐색)

![accuracy vs k per fill](figures/a1_curves_by_fill.png)

- scale 1(빨강)에서 정답률은 Grad-CAM이 k≈18, IG가 k≈30, Saliency가 k≈90까지 1에 붙어 있습니다. summary range(노란 띠) 안에서는 세 method가 모두 천장이라, 12개 모델 중 10개에서 세 점수가 모두 0.99 이상입니다 **(확인됨: [tables/analyze-output.txt](tables/analyze-output.txt))**.
- 정답률이 떨어지는 k는 Guided Backprop < Grad-CAM < IG < Saliency 순서로 counterfactual과 같습니다. 그 차이가 summary range 밖에 있어 ROAD 점수에 거의 남지 않았습니다 **(해석)**.
- summary range는 Step 3에서 counterfactual 확률이 0.1~0.9인 k로 정했습니다. actual 곡선이 갈리는 k(20~90)는 그래서 범위에 들어오지 않았습니다. 판정 4행의 "순서 유지"는 "method를 가를 힘이 사라진 범위에서 반전이 없었다"로 읽습니다 **(해석)**.
- 개별 모델로는 Grad-CAM 점수가 IG 이상인 모델이 counterfactual과 scale 1에서 같은 2개(main-001, main-005)입니다.

## 5. placebo는 중립 대조가 아니었다 (탐색)

- 초록 placebo leaked part는 주 조건 모델의 정답 class 확률을 모든 method에서 낮췄습니다(최대 −0.21, IG, coverage 0.25~0.5).
- negative control model은 마젠타 leaked part에는 평탄했지만 초록 placebo에는 shortcut-first ranking에서 −0.03~−0.05로 반응했습니다.
- watermark를 본 적 없는 모델도 초록에 반응하므로, 초록 자체가 "고양이가 아니다" 쪽의 단서로 보입니다 **(해석)**. docs/experiment.md 6절이 열린 문제로 둔 placebo 색 문제가 실제로 나타났습니다.

## 다음 run에서 정할 것 (제안)

- summary range 밖에서 갈리는 차이를 볼 보조 지표(예: 전체 k 평균)를 결과를 보기 전에 등록합니다.
- placebo 색을 바꿉니다. 같은 마젠타를 다른 위치에 두는 안(3.4절), 또는 negative control model이 반응하지 않는 색을 미리 확인하는 안.
- 천장을 피하려면 α를 낮추거나 watermark를 작게 합니다.

## 다시 만들기

계산 노드에서 저장소 루트로 실행합니다. 숫자와 그림은 모두 `out/run-002/`에서 다시 계산됩니다.

```bash
srun -p debug_ce_ugrad --gres=gpu:1 --cpus-per-task=8 --mem=24G --time=00:30:00 \
  bash -c './.venv/bin/python reports/run-002/scripts/make_figures.py "$DATA_DIR" && ./.venv/bin/python reports/run-002/scripts/analyze.py > reports/run-002/tables/analyze-output.txt'
```

`make_figures.py`는 그림 1~6(Step 0~6 결과만 사용), `analyze.py`는 그림 a1, a2와 `tables/`의 표를 만듭니다.
