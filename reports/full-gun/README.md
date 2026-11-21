# full-gun 결과와 분석

**한 줄 요약.** run-002와 같은 코드 설계를 다른 장치(Moana u3, RTX A2000)에서 사전 등록 시드 전체로 다시 돌린 결과, 판정과 주요 숫자가 재현되었습니다. 기존 ROAD는 지운 watermark 신호의 상당 부분(이 run의 method 4개에서 49~98%)을 채운 값에 되돌려 놓고, Grad-CAM, Integrated Gradients(IG), Saliency의 ROAD 점수가 모두 0.997 이상으로 천장에 붙었습니다. 순서가 확실한 쌍에서 method order(점수 순서)가 뒤집힌 쌍은 없었지만, 세 method는 서로 구분되지 않았습니다.

- 판정은 4절 판정표의 **4행 "response는 있지만 method order는 유지된다"**입니다(`out/full-gun/analysis/verdict.json`). run-002와 같습니다.
- 결론의 범위는 주 조건(pc=100%), 이 모델 12개, 마젠타 watermark입니다.
- 분석 스크립트는 [run-002](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/run/run-002/reports/run-002)의 `reports/run-002/scripts/`를 run 이름과 그림 제목의 summary range 표기만 바꿔 그대로 썼습니다. 2절의 "되찾은 비율", 3절, 4절의 천장 해석, 5절, 6절의 placebo 해석은 판정 뒤에 한 탐색이며 판정을 바꾸지 않습니다.
- 비교 대상과 무엇을 재는지(채움 두 종류, ROAD 점수의 뜻)는 run-002 노트 1절과 같아서 여기서는 반복하지 않습니다.

## 1. run-002와 비교: 재현되었나

| 항목 | run-002 (moana-y5, RTX 3090) | full-gun (moana-u3, RTX A2000) |
|---|---|---|
| 판정 | 4행 | 4행 |
| gate, 주 조건 12개 | 모두 1.000 | 모두 1.000 |
| gate, negative control model 4개 | 0.010, 0.018, 0.019, 0.014 | 0.011, 0.019, 0.024, 0.015 |
| summary range (Step 3) | k 3~18 (16개) | k 3~17 (15개) |
| counterfactual ROAD 점수 GB / GC / IG / Sal | 0.150 / 0.345 / 0.549 / 0.880 | 0.166 / 0.389 / 0.614 / 0.914 |
| 기존 ROAD 점수 (scale 1) GB / GC / IG / Sal | 0.768 / 0.995 / 0.997 / 0.999 | 0.739 / 0.997 / 0.997 / 0.999 |
| response GC / GB / IG / Sal | +0.66 / +0.59 / +0.46 / +0.14 | +0.62 / +0.55 / +0.41 / +0.10 |
| order margin Grad-CAM–IG | +0.0023 | −0.0004 (95% 구간 [−0.0025, 0.0013]) |
| placebo response, 주 조건 모델 | −0.03 ~ −0.18 | −0.02 ~ −0.18 |
| placebo response, negative control model | −0.04 | −0.05 |

**(확인됨: 두 run의 `out/<run>/analysis/summary.json`, `verdict.json`)**

- 판정에 들어가는 모든 조건이 같은 쪽으로 나왔습니다. 숫자 차이는 대부분 0.05 안입니다.
- summary range가 k 하나 다른 것은 Step 3 파일럿 모델이 장치마다 조금씩 다르게 학습되어 counterfactual 확률이 달라졌기 때문으로 봅니다 **(해석)**. 같은 장치(u3)에서는 main-008~011의 가중치 sha256이 앞선 시험 run과 비트 단위로 같았습니다 **(확인됨)**.
- 유일하게 부호가 다른 값은 Grad-CAM–IG order margin입니다. 두 run 모두 0에 매우 가깝고 구간이 0을 포함하거나 걸쳐 있어 판정에 영향이 없습니다. run-002 4절의 해석, 즉 "천장 구간에서는 세 method를 가를 힘이 없다"와 맞는 결과입니다 **(해석)**.

## 2. 결과: 세 단계가 차례로 일어났다

| method | ① leaked part ÷ noise | ② 고양이 확률 변화 (response) | ③ ROAD 점수: counterfactual → 기존 ROAD |
|---|---|---|---|
| Grad-CAM | 23.5 | +0.62 | 0.389 → **0.997** |
| Guided Backprop | 18.3 | +0.55 | 0.166 → 0.739 |
| Integrated Gradients | 15.1 | +0.41 | 0.614 → **0.997** |
| Saliency | 8.8 | +0.10 | 0.914 → **0.999** |

**(확인됨: `summary.json`, `verdict.json`)** 네 method 모두 response가 equivalence bound(±0.03) 밖이고, Holm 보정 뒤에도 0보다 큽니다(95% 구간 GC [0.567, 0.676], GB [0.516, 0.581], IG [0.350, 0.463], Sal [0.064, 0.149]).

response와 같은 칸(summary range 안의 exposure인 k)에서 확률로 재면, 올라갈 여유 중 되찾은 몫이 Grad-CAM 99%, IG 98%, Saliency 97%, Guided Backprop 65%입니다 **(확인됨: [tables/verify-output.txt](tables/verify-output.txt) A)**. 정답률로 summary range 전체를 재도 같은 모습입니다([tables/headroom.csv](tables/headroom.csv)).

| ranking | 정답률 counterfactual | 정답률 기존 ROAD | 되찾은 비율 |
|---|---|---|---|
| Guided Backprop | 0.166 | 0.739 | 0.69 |
| Grad-CAM | 0.389 | 0.997 | 0.99 |
| Integrated Gradients | 0.614 | 0.997 | 0.99 |
| Saliency | 0.914 | 0.999 | 0.98 |
| shortcut-first ranking | 0.208 | 0.402 | 0.24 |

## 3. 왜 method마다 되살아나는 정도가 다른가: 지운 칸을 둘러싼 이웃

정의는 run-002 3절과 같습니다(이웃 중 watermark 비중, 되살린 비율). 사진 200장 × 모델 12개 × summary range k에서 잰 값입니다 **(확인됨: [tables/verify_by_coverage.csv](tables/verify_by_coverage.csv))**.

| ranking | coverage 0.5~0.75: 이웃 중 watermark 비중 | 되살린 비율 | coverage 0.75~1: 이웃 중 watermark 비중 | 되살린 비율 | 기존 ROAD P(cat) (0.75~1) |
|---|---|---|---|---|---|
| Grad-CAM | 0.93 | 0.84 | 0.90 | 0.69 | 0.96 |
| Integrated Gradients | 0.83 | 0.79 | 0.72 | 0.70 | 0.91 |
| Saliency | 0.92 | 0.76 | – | – | – |
| Guided Backprop | 0.66 | 0.58 | 0.60 | 0.49 | 0.37 |
| shortcut-first ranking | 0.38 | 0.38 | 0.27 | 0.30 | 0.07 |

- 일부만 지운 모든 칸을 합쳐 보면 이웃 중 watermark 비중과 되살린 비율의 상관이 0.947입니다(run-002 0.94) **(확인됨: [tables/verify-output.txt](tables/verify-output.txt) D)**.
- Grad-CAM은 watermark를 모두 지우는 데 255칸(중앙값)이 필요하고, IG 906칸, Saliency 1009칸, Guided Backprop 599칸입니다(4절). run-002의 255, 900, 1004, 600과 거의 같습니다.

![response by coverage](figures/a2_response_by_coverage.png)

## 4. 왜 "순서 유지"로 판정됐나: 보는 구간이 천장에 걸림

![accuracy vs k per fill](figures/a1_curves_by_fill.png)

**빨간 선(기존 ROAD)과 노란 띠(summary range, k 3~17)만 보면 됩니다.**

- 기존 ROAD에서 정답률이 1 아래로 떨어지기 시작하는 k는 Guided Backprop ~5%, Grad-CAM ~18%, IG ~30%, Saliency ~60%입니다. Guided Backprop만 띠 안에서 떨어집니다.
- 띠 안에서 세 method의 점수 차이는 0.0004~0.002입니다. order margin이 Grad-CAM–IG −0.0004, Grad-CAM–Saliency 0.0015, IG–Saliency 0.0019이고, 95% 상한이 0보다 작은 쌍이 없어 판정이 4행이 됐습니다 **(확인됨)**.
- 12개 모델 중 11개에서 세 method의 점수가 모두 0.99 이상입니다(run-002는 10개) **(확인됨: [tables/analyze-output.txt](tables/analyze-output.txt))**.
- 모델별로 Grad-CAM 점수가 IG 이상인 모델은 counterfactual에서 2개, 기존 ROAD에서 6개입니다. 기존 ROAD에서는 12개가 반반으로 갈려, 두 method를 가를 신호가 사라졌음을 보여 줍니다 **(해석)**.

| ranking | watermark 144칸을 모두 지우는 데 필요한 칸 수 (중앙값) | k로 환산 | summary range에서 watermark가 통째로 지워진 칸 |
|---|---|---|---|
| shortcut-first ranking | 144 | 15 | k 15~17 전부 |
| Grad-CAM | 255 | 25 | 없음 |
| Guided Backprop | 599 | ~59 | 없음 |
| Integrated Gradients | 906 | ~89 | 없음 |
| Saliency | 1009 | ~99 | 없음 |

**(확인됨: [tables/full-erase-output.txt](tables/full-erase-output.txt))** 빨간 선이 0으로 떨어지는 k와 맞습니다. run-002와 같이, leaked part가 있는 기존 ROAD는 "watermark의 가장 덜 중요한 칸을 언제 지우나"에 가까운 것을 잽니다 **(해석)**.

## 5. 모델은 watermark의 양에 반응하나 (탐색)

**(확인됨: [tables/verify_amount.csv](tables/verify_amount.csv), [tables/verify_amount_by_method.csv](tables/verify_amount_by_method.csv))**

| watermark의 양 | counterfactual P(cat) | 기존 ROAD P(cat) |
|---|---|---|
| 0.4~0.5 | 0.21 | 0.13 |
| 0.5~0.6 | 0.34 | 0.33 |
| 0.6~0.7 | 0.47 | 0.53 |
| 0.7~0.8 | 0.73 | 0.83 |
| 0.8~0.9 | 0.90 | 0.96 |

- method를 합쳐 보면 두 곡선이 비슷합니다. method별로 나누면 기존 ROAD에서 양 0.5~0.6일 때 Grad-CAM 0.99, Guided Backprop 0.39, shortcut-first ranking 0.26으로 크게 다릅니다. run-002(0.92, 0.42, 0.30)와 같은 모습입니다 **(해석: 양뿐 아니라 어느 부분이 남았는지도 작용)**.

## 6. 대조군 두 개

| 대조군 | 기대 | 결과 | 의미 |
|---|---|---|---|
| negative control model | 반응 없음 | −0.003 ~ +0.005, 반응 없음 ✓ (`negative_control_flat=true`) | "채우는 방식 자체가 모델을 흔든다"는 반론을 막음 |
| placebo leaked part (초록) | 반응 없음 | 주 조건 모델 −0.02 ~ −0.18, negative control model −0.04 ~ −0.06. 확률이 **내려감** ✗ (`placebo_flat=false`) | run-002와 같음. 원인은 아직 모름 |

placebo의 음의 반응은 run-002의 두 설명(초록 자체가 "고양이 아님" 단서, 초록이 마젠타의 반대 색) 중 어느 것인지 이 run으로도 가르지 못했습니다 **(해석)**. 두 장치에서 크기까지 비슷하게 나왔으므로 우연이 아니라 설계의 성질입니다 **(해석)**. scale 0.5 → 1에서 response가 커지는 조건(단조)은 네 method 모두 성립했습니다(`monotone=true`).

## 정리

```text
재현된 것   판정 4행, 천장(GC·IG·Sal ≥ 0.997), placebo의 음의 반응, 이웃 비중과 되살린 비율의 상관(0.947)
달라진 것   summary range k 하나(3~18 → 3~17), Grad-CAM–IG margin의 부호(둘 다 0 근처, 판정 무관)
다음 run    run-002의 제안과 같음: 보조 구간 미리 등록 · placebo 색 교체 · 천장을 피할 α나 watermark 크기
```

## 부록 A. 사전 등록한 단계별 결과

- **gate (Step 4).** 주 조건 모델 12개 모두 1.000. negative control model 4개는 0.011, 0.019, 0.024, 0.015로 모두 0.05 이하. #66 이전 정의(target class의 any change)로는 0.120, 0.090, 0.082, 0.080. [그림 1](figures/1_gate.png)
- **summary range와 N (Step 3).** α 0.5, summary range k 3~17(15개), N=6. 파일럿 gate는 α 0.3 1.000, α 0.5 1.000, negative control 0.022.
- **counterfactual imputation의 순서 (Step 5).** Guided Backprop 0.166 < Grad-CAM 0.389 < IG 0.614 < Saliency 0.914. 순서가 확실한 쌍 6개, 불확실한 쌍 0개. [그림 3](figures/3_road_curves.png), [그림 4](figures/4_scores_per_model.png), [그림 5](figures/5_pairs_bootstrap.png), [그림 6](figures/6_coverage_vs_score.png)
- **Step 7 자체 검사.** 무작위 100행에서 Quantus NLI와의 최대 차이 1.4e-15(기준 1e-9).
- **핵심 결과 그림 (Step 8).**

![leaked part scale](../../out/full-gun/analysis/leaked-part-scales.png)

## 부록 B. 실행

| 항목 | 값 |
|---|---|
| 코드 | `af21348` (main, #65·#66·#67 병합 후) |
| 태그 | `runs/full-gun/prereg-v1` (`434d0d8`), `prereg-v2` (`12db731`), `delta-lock` (`1ab2df7`) |
| 장치 | moana-u3, RTX A2000 12GB, CPU 16개. `scripts/slurm/e2e.sh` (잡 222170) |
| 시간 | 전체 9시간 10분. Step 3 55분, Step 4 4시간 43분, Step 5 1시간 4분, Step 7 2시간 23분, Step 8~9 3분 |
| 이어 받기 | 없음. 예비 잡 222172가 끝난 run을 확인만 하고 5초 만에 종료(새 커밋 없음) **(확인됨)** |

Step 5와 7이 run-002(6시간 22분, 약 24시간)보다 크게 빨라진 것은 #67의 병렬 채움과 CPU 16개 때문입니다 **(해석)**.

## 부록 C. 다시 만들기

저장소 루트에서 실행합니다. 모델 가중치와 GPU는 필요 없고 `out/full-gun/`과 CIFAR-10만 읽습니다. 이 노트의 그림과 표는 Mac(CPU)에서 만들었습니다.

```bash
.venv/bin/python reports/full-gun/scripts/make_figures.py "$DATA_DIR"
.venv/bin/python reports/full-gun/scripts/analyze.py > reports/full-gun/tables/analyze-output.txt
.venv/bin/python reports/full-gun/scripts/verify_logic.py "$DATA_DIR" > reports/full-gun/tables/verify-output.txt   # 약 30분
.venv/bin/python reports/full-gun/scripts/full_erase.py > reports/full-gun/tables/full-erase-output.txt
```

Moana에서는 run-002 노트 부록 C처럼 계산 노드에서 `srun --ntasks=1`로 돌립니다.
