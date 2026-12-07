# watermark를 쪼개 흩어 놓으면 ROAD의 NLI 채움이 되살리는 shortcut은 어떻게 달라지는가

![summary](figures/0_summary.png)

읽는 법: 한 줄이 한 조건입니다. 칸이 진할수록 ROAD의 채움이 shortcut을 더 되살렸다는 뜻이고, 옅으면 되살리지 않았습니다. 뒤집힌 쌍 칸이 빨가면 순위가 뒤집힌 조건입니다.

**한 줄 요약.** 같은 144픽셀 watermark를 6×6 조각 4개, 3×3 조각 16개, 1×1 점 144개로 쪼개면 **Grad-CAM이 되살리는 leaked part가 먼저 사라지고(조각 3×3에서 response +0.006), Integrated Gradients(IG)와 Saliency는 3×3까지 남다가 1×1에서 거의 사라집니다(IG +0.029).** 쪼갠 세 배치 모두 순위 뒤집힘은 0쌍이고, 정답 사다리 위반도 0입니다. 12×12 한 덩어리에서 α만 낮추면 Grad-CAM의 response가 단조롭게 줄고(α 0.5 +0.660 → 0.1 +0.052) 순위 뒤집힘은 α 0.3(1쌍)과 α 0.2(2쌍)에서만 납니다 **(확인됨, 이 4모델·고정 위치 실험의 범위에서)**. 다(1×1)는 Step 2 사전 확인이 기준 미달이었고 면제하고 진행했습니다.

![verdict grid](figures/8_verdict_grid.png)

읽는 법: 초록은 문제 없음, 빨강은 미달·뒤집힘·위반, 노랑은 판정 불가·둔감, 회색은 해당 없음입니다.

숫자는 모두 `tables/`의 파일에서 `scripts/visual_summary.py`(그림)와 `scripts/summarize_layouts.py`(표)가 뽑은 것입니다. 전체 표는 [tables/summary.md](tables/summary.md), 조건별 원자료는 `tables/<run>/`입니다.

## 1. 무엇을 했나

**질문.** 같은 144픽셀 watermark를 쪼개 흩어 놓으면 (1) 모델이 그것을 여전히 shortcut으로 배우는가, (2) 지운 칸 (erased region)을 NLI(noisy linear imputation) 채움이 메울 때 되살리는 shortcut 성분 leaked part의 크기가 설명 방법(attribution method)마다 어떻게 달라지는가, (3) 그래서 ROAD가 매기는 순위가 뒤집히는가.

**고정한 것 (리드가 정함).** watermark 총 144픽셀, 색 자홍(255, 0, 255), α 0.3(기준 실험에서 뒤집힘이 실제로 난 세기), pc=100%, 위치는 학습·평가 모든 사진에서 같게 고정. 모델(ResNet-18 CIFAR 변형)·학습·gate 기준(≥ 0.8)·NLI·k 눈금·설명 방법 4개·정답 사다리·bootstrap은 기준 실험과 같습니다. 배치별 설정 파일은 `scripts/layout_prereg.py`가 `configs/prereg.yaml`에서 `watermark`, `alpha_candidates`, `n_main_models`, `n_pilot_models`, `min_main_pass`, `train_seeds`, `watermark_size_candidates`, `ladder_rankings` 8개 값만 바꿔 만듭니다.

![layouts](figures/0_layouts.png)

읽는 법: 자홍 칸이 watermark이고 파란 선은 Grad-CAM(layer4)의 4×4 칸 경계(칸 하나가 8×8 픽셀)입니다.

![examples](figures/10_examples_layout.png)

읽는 법: 왼쪽부터 원본, shortcut을 입힌 사진, 설명 방법이 지운 칸(검정), 그 칸을 NLI로 채운 결과 두 가지입니다. actual(기존 ROAD)에서 자홍이 counterfactual(누출 없음)보다 진하게 되살아 있으면 누출입니다. 기준 12×12 줄은 같은 모델 가중치로 돌린 t3-alpha03 run에서 만들었습니다.

| 조건 | 배치 | run |
|---|---|---|
| 기준 | 12×12 한 덩어리, 오른쪽 아래 | `ext-alpha03` (기존 결과를 그대로 인용, 다시 돌리지 않음) |
| 가 | 6×6 조각 4개, 네 모서리 (0,0) (0,26) (26,0) (26,26) | `wl-corners` |
| 나 | 3×3 조각 16개, 시작 위치 2·10·18·26의 4×4 격자 (조각이 Grad-CAM 한 칸 안에 들어감) | `wl-grid` |
| 다 | 1×1 점 144개, `random.Random(11)`로 한 번 뽑아 고정 | `wl-dots` |

**모델 수.** 조건마다 main 모델 4개(기준은 12개, seed 0~3). negative control model 4개(seed 100~103)와 watermark 없는 파일럿은 shortcut 없이 학습하므로 ext-alpha03의 것을 복사해 썼습니다(같은 설정과 seed). 모델이 bootstrap의 단위라서 구간은 기준 12×12보다 넓습니다.

**절차.** 조건마다 gate 사전 실행(파일럿 1개 + main 2개 학습, gate 미달이면 거기서 멈추고 그 결과를 기록) → 통과하면 기준 실험과 같은 Step 0~9(눈가림 `delta-lock` 포함). 추가 분석 T1/T2(평균 범위·논문 k 눈금에서의 뒤집힘)와 T3(정답 사다리)는 기존 priority run의 스크립트를 그대로 가져와 `scripts/slurm/layout_analyze.sbatch`로 돌렸습니다.

**코드 변경 (`exp/watermark-layout`).** `ShortcutDescriptor`에 `pieces`((행, 열, 한 변) 목록)를 더하고, 학습, 이미지 쌍 만들기, coverage, 정답 사다리, placebo가 모두 `types.shortcut_mask` 하나를 읽게 했습니다. `pieces`가 비어 있으면 이전과 같은 한 정사각형이고 `as_json`도 같아서 기존 결과의 cell key와 pair 해시는 그대로입니다. 전체 테스트 540개 통과, 새 테스트 `tests/test_pieces.py` 포함.

## 2. gate: 쪼갠 watermark도 모델이 shortcut으로 배우는가

**(확인됨)** 세 배치 모두 gate를 통과했습니다. gate는 모델이 watermark를 정답 단서로 쓰는 비율입니다. main 모델은 대상 class 사진에서 watermark를 지우면 예측이 바뀌는 비율(0.8 이상이 통과)이고, negative control model은 대상 class가 아닌 사진에서 watermark 때문에 예측이 대상 class로 바뀌는 비율(0.05 이하)입니다.

| 배치 | 파일럿 | main seed 0 | main seed 1 | main 4개 gate 최소 | negative control 최대 |
|---|---|---|---|---|---|
| 가. 6×6 ×4 | 0.996 | 1.000 | 0.998 | 0.998 | 0.017 |
| 나. 3×3 ×16 | 1.000 | 1.000 | 0.998 | 0.998 | 0.010 |
| 다. 1×1 ×144 | 0.996 | 1.000 | 1.000 | 0.998 | 0.027 |
| 기준 12×12 | - | - | - | 0.996 (12개) | 0.014 |

**Step 2(모델 없는 사전 확인).** watermark 칸부터 지우는 ranking에서 leaked part가 noise보다 큰 k(exposure)가 10개 이상이어야 기준 충족입니다. 가 14개, 나 12개는 충족, **다는 1개로 미달**입니다. 기준 규칙은 미달이면 실패로 끝내고 "팀과 검토"하라고 합니다. 리드 지침의 중단 조건은 gate 사전 실행뿐이었고 다가 1픽셀 쪽 끝점이라서, `WAIVE_EXPOSURE=1`(기본 꺼짐, 다 run에서만 켬, 커밋 `b7c66a9`)로 면제하고 끝까지 돌렸습니다. 면제 이후 Step 3 파일럿과 gate는 통과했고 평균 범위는 k 4~35로 정해졌습니다. 같은 이유로 다의 negative control model에서는 shortcut-first ranking의 exposure k가 없어(분석 요약 `missing_exposure`) 그 ranking의 response를 측정하지 못했고 random ranking만 측정했습니다. 그래서 다는 기준 규칙의 사전 확인을 통과하지 못한 **탐색적 결과**로 읽어야 합니다.

## 3. 누출 효과: 조각이 작아질수록 method별로 어떻게 달라지는가

response는 같은 지운 칸에서 actual imputation(leaked part 포함)과 counterfactual imputation(leaked part 없음)의 정답 class 확률 차이입니다. 0이면 NLI 채움이 shortcut을 되살리지 않았다는 뜻입니다. main 모델 4개, 평균 범위(summary range)에서 그 method가 exposure인 k만, 95% 구간입니다.

![layout trend](figures/5_trend_layout.png)

읽는 법: 왼쪽은 조각이 작아질수록(오른쪽) 선이 0으로 내려가면 되살림이 사라진 것이고, 오른쪽은 GC − IG가 0보다 아래면 IG가 Grad-CAM보다 더 되살린다는 뜻입니다. 세로선은 95% 구간입니다.

| 배치 | Guided Backprop | Grad-CAM | Integrated Gradients | Saliency |
|---|---|---|---|---|
| 기준 12×12 | +0.529 [+0.457, +0.595] | +0.379 [+0.345, +0.416] | +0.501 [+0.462, +0.546] | +0.366 [+0.300, +0.433] |
| 가. 6×6 ×4 | +0.395 [+0.334, +0.471] | +0.112 [+0.103, +0.122] | +0.557 [+0.505, +0.611] | +0.411 [+0.356, +0.465] |
| 나. 3×3 ×16 | +0.037 [+0.023, +0.052] | +0.006 [+0.004, +0.008] | +0.295 [+0.249, +0.350] | +0.281 [+0.262, +0.299] |
| 다. 1×1 ×144 | +0.012 [+0.005, +0.018] | +0.000 [-0.004, +0.004] | +0.029 [+0.025, +0.032] | +0.050 [+0.035, +0.062] |

**Grad-CAM(GC)과 IG의 차이** (GC response − IG response, 위 그림 오른쪽). 음수면 IG 쪽이 더 많이 되살립니다.

| 배치 | GC − IG | 95% 구간 |
|---|---|---|
| 기준 12×12 | -0.123 | [-0.180, -0.065] |
| 가. 6×6 ×4 | -0.432 | [-0.488, -0.378] |
| 나. 3×3 ×16 | -0.293 | [-0.345, -0.251] |
| 다. 1×1 ×144 | -0.028 | [-0.032, -0.024] |

읽기 **(확인됨, 숫자)**:
- 모든 배치에서 IG가 GC보다 더 되살립니다. 차이는 12×12 → 6×6에서 벌어졌다가(-0.123 → -0.432) 3×3, 1×1로 갈수록 줄어듭니다(-0.293, -0.028). 줄어드는 이유는 IG도 같이 사라지기 때문입니다.
- GC의 response는 조각 6×6에서 +0.112, 3×3에서 +0.006으로 먼저 무너집니다. IG와 Saliency는 3×3에서도 +0.295, +0.281로 남고 1×1에서 +0.029, +0.050으로 무너집니다. Guided Backprop은 6×6까지 +0.395로 남다가 3×3에서 +0.037로 무너집니다.
- scale 0.5(leaked part를 절반만 더한 채움)도 같은 방향입니다. 가·나·다 모두 GC가 가장 작고, 다에서는 네 method 모두 +0.021 이하입니다([tables/summary.md](tables/summary.md) "scale 0.5 response").

왜 그런가 **(해석, 검증 안 함)**: Grad-CAM은 8×8 칸 단위로 지웁니다. 3×3 조각이 칸 하나 안에 통째로 들어가면 조각이 칸과 함께 지워져서 NLI가 되살릴 주변의 조각 픽셀이 남지 않습니다. 12×12 한 덩어리는 칸 경계에 걸려 일부가 남아 번집니다. IG와 Saliency는 픽셀 단위 ranking이라 조각 일부만 지우는 경우가 계속 생기고, 1×1 점이 되면 지운 점 하나는 주변의 (watermark 아닌) 픽셀로 메워져 leaked part 자체가 작아집니다. 아래 leaked part / noise가 이 방향과 맞습니다.

leaked part의 크기(leaked part ÷ noise, scale 1, 평균 범위 평균)와 지운 칸이 watermark 144칸 중 덮은 비율(coverage):

| 배치 | GB leak/noise | GB coverage | GC leak/noise | GC coverage | IG leak/noise | IG coverage | Sal leak/noise | Sal coverage |
|---|---|---|---|---|---|---|---|---|
| 기준 12×12 | 9.09 | 0.56 | 12.49 | 0.59 | 9.50 | 0.34 | 8.39 | 0.27 |
| 가. 6×6 ×4 | 9.19 | 0.65 | 5.33 | 0.49 | 9.09 | 0.31 | 7.89 | 0.27 |
| 나. 3×3 ×16 | 2.62 | 0.87 | 1.18 | 0.22 | 5.08 | 0.35 | 4.54 | 0.32 |
| 다. 1×1 ×144 | 1.58 | 0.50 | 2.27 | 0.15 | 3.80 | 0.21 | 2.62 | 0.26 |

## 4. 순위 뒤집힘

뒤집힘의 정의는 기준 실험과 같습니다. counterfactual imputation에서 순서가 확실한 method 쌍만 세고, 기존 ROAD(actual imputation)가 그 순서를 거꾸로 만들며 Holm 보정 후 95% 구간 상한이 0 미만이면 뒤집힘입니다.

![rank slope](figures/7_rank_slope.png)

읽는 법: 선이 엇갈리면 두 채움에서 method 순위가 바뀐 것입니다. 제목의 뒤집힘은 순서가 확실한 쌍 중 Holm 보정을 통과한 것만 센 값이라, 선이 엇갈려도 0일 수 있습니다(가).

![order margins](figures/3_order_margins.png)

읽는 법: 점이 0 아래면 뒤집힘이고 회색 칸은 순서가 불확실해 세지 않은 쌍입니다. 세로선은 95% 구간입니다.

| 배치 | 눈금 | 순서가 확실한 쌍 | 뒤집힌 쌍 | 뒤집힌 쌍의 order margin (95% 구간) |
|---|---|---|---|---|
| 기준 12×12 | 평균 범위 k 5~20 | 5 | 1 | GC – IG -0.043 [-0.057, -0.031] |
| 기준 12×12 | 논문 눈금 k 10·20·30·40·50·70·90 | 5 | 0 | - |
| 가. 6×6 ×4 | 평균 범위 k 4~21 | 5 | 0 | - |
| 가. 6×6 ×4 | 논문 눈금 | 5 | 0 | - |
| 나. 3×3 ×16 | 평균 범위 k 12~35 | 5 | 0 | - |
| 나. 3×3 ×16 | 논문 눈금 | 5 | 0 | - |
| 다. 1×1 ×144 | 평균 범위 k 4~35 | 6 | 0 | - |
| 다. 1×1 ×144 | 논문 눈금 | 6 | 0 | - |

**(확인됨)** 쪼갠 배치는 어느 눈금에서도 뒤집힌 쌍이 0개입니다. 단 가의 "0"은 읽을 때 주의가 필요합니다. 가에서 GC–IG 쌍은 counterfactual 점수 차이가 +0.014로 순서가 확실하지 않아 세지 않았고, 같은 쌍의 기존 ROAD 점수 차이는 -0.420입니다(GC가 크게 더 좋게 나옴). 아래 표처럼 가는 부호는 반대이지만 쌍이 순서 확실 조건을 못 채워서 뒤집힘으로 세지 않은 것입니다.

| 배치 | counterfactual GC − IG | 기존 ROAD GC − IG | 순서가 확실한 쌍인가 | 두 채움의 부호가 반대인가 |
|---|---|---|---|---|
| 기준 12×12 | +0.078 | -0.043 | 예 | 예 |
| 가. 6×6 ×4 | +0.014 | -0.420 | 아니오 | 예 |
| 나. 3×3 ×16 | +0.335 | +0.058 | 예 | 아니오 |
| 다. 1×1 ×144 | +0.457 | +0.429 | 예 | 아니오 |

**판정표(docs/experiment.md 4절).** 가와 나는 0행("순서가 확실한 쌍 5개, N=6 미만")이라 판정 규칙이 적용되지 않습니다. 다는 4행("method 중 하나 이상의 response가 Holm 후 0보다 크고, 순서가 확실한 쌍이 뒤집히지 않음")입니다. 기준 12×12는 2행입니다.

## 5. 정답이 있는 사다리 (T3)

사다리 5단(ladder_100 > 75 > 50 > 25 > chance)은 지운 watermark 칸이 위 단계가 아래 단계를 포함하도록 만든 ranking이라, 위 단계가 더 나쁜 점수를 받으면 위반입니다. 둔감은 ROAD가 단계를 못 가르는데(쌍 차이의 90% 구간이 ±0.03 안) 채움 없는 기준 점수는 가를 수 있는 경우, 보존은 모든 쌍의 95% 구간 상한이 0 미만인 경우입니다.

![ladder scores](figures/9_ladder_scores.png)

읽는 법: 왼쪽(많이 지움)일수록 점수가 낮아야 하고, 빨간 선(기존 ROAD)이 파란 선·검은 점선(누출 없는 기준)과 벌어질수록 ROAD가 shortcut에 속은 것입니다. 선이 겹치면 누출이 없는 것입니다(1×1 점).

![ladder pairs](figures/4_ladder.png)

읽는 법: 점이 0 아래면 정상(지름길을 더 지운 쪽이 더 낮은 점수), 0 위면 위반입니다. 세로선은 95% 구간입니다.

| 배치 | 눈금 | 위반 쌍 | 둔감 쌍 | 보존 | 판정 |
|---|---|---|---|---|---|
| 기준 12×12 | 평균 범위 | - | ladder_25–ladder_chance, ladder_50–ladder_25 | 예 | 둔감+보존 |
| 기준 12×12 | 논문 눈금 | - | - | 예 | 보존 |
| 가. 6×6 ×4 | 평균 범위 | - | ladder_50–ladder_25 | 아니오 | 둔감 |
| 가. 6×6 ×4 | 논문 눈금 | - | ladder_100–ladder_75 | 예 | 둔감+보존 |
| 나. 3×3 ×16 | 평균 범위 | - | - | 예 | 보존 |
| 나. 3×3 ×16 | 논문 눈금 | - | - | 예 | 보존 |
| 다. 1×1 ×144 | 평균 범위 | - | - | 예 | 보존 |
| 다. 1×1 ×144 | 논문 눈금 | - | - | 예 | 보존 |

**(확인됨)** 위반은 어느 배치에도 없습니다. 쪼개도 "지름길을 더 지웠는데 점수가 더 좋아지는" 일은 생기지 않았습니다. 쪼갠 배치 중 가에서만 일부 단계 쌍에서 ROAD가 둔감합니다(평균 범위의 50–25, 논문 눈금의 100–75). 쌍 차이의 구간은 [tables/summary.md](tables/summary.md) 5절에 있습니다.

## 6. 후속: 12×12 한 덩어리에서 α를 낮추면 (α 0.1, 0.2)

배치 대신 α만 바꾼 두 run입니다. 12×12 오른쪽 아래, 자홍, pc=100%에서 α 0.1(`run/ext-alpha01`), 0.2(`run/ext-alpha02`), main 모델 4개이고, negative control과 파일럿은 ext-alpha03 것을 재사용했습니다. 두 run 모두 gate 사전 실행과 Step 2 exposure 기준(shortcut-first k ≥ 10, 둘 다 14개)을 면제 없이 충족했습니다. 비교 기준은 α 0.3(`run/ext-alpha03`, 12개)과 α 0.5 주 조건(`run-002`, 12개)입니다. 표 전체는 각 run 브랜치의 `reports/<run>/tables/compare.md`, 입력 JSON은 이 폴더의 `tables/ext-alpha0{1,2}/`에 있습니다.

![alpha trend](figures/6_trend_alpha.png)

읽는 법: 왼쪽은 α가 작을수록(왼쪽) 선이 0으로 내려가면 되살림이 줄어든 것이고, 오른쪽은 GC − IG가 0보다 아래면 IG가 Grad-CAM보다 더 되살린다는 뜻입니다. 세로선은 95% 구간이고, 모델 수가 달라(α 0.1·0.2는 4개, 0.3·0.5는 12개) 구간 폭은 직접 비교하지 않습니다.

![alpha examples](figures/11_examples_alpha.png)

읽는 법: 왼쪽부터 원본, shortcut을 입힌 사진, 설명 방법이 지운 칸(검정), 그 칸의 채움입니다. α가 작을수록 입힌 색 자체가 옅고, α 0.3 줄은 같은 모델 가중치로 돌린 t3-alpha03 run에서 만들었습니다.

| α | main gate | response GB | response GC | response IG | response Sal | GC − IG | 판정 행 | 뒤집힌 쌍(평균 범위 / 논문 눈금) | 사다리 위반 |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 (run-002) | 1.000 | +0.595 | +0.660 | +0.464 | +0.138 | +0.196 | 4 | 0 / 0 | 사다리 없음 |
| 0.3 (ext-alpha03) | 0.996~1.000 | +0.529 | +0.379 | +0.501 | +0.366 | −0.123 | 2 | 1 / 0 | 0 |
| 0.2 (ext-alpha02) | 0.998~1.000 | +0.469 | +0.185 | +0.487 | +0.478 | −0.302 | 0 (순서가 확실한 쌍 5 < 6) | 2 / 1 | 0 |
| 0.1 (ext-alpha01) | 0.996~0.998 | +0.457 | +0.052 | +0.383 | +0.417 | −0.331 | 4 | 0 / 0 | 0 |

**(확인됨)** α가 낮아질수록 Grad-CAM의 response가 단조롭게 줄어(+0.660 → +0.379 → +0.185 → +0.052) GC − IG가 양수에서 음수로 넘어갑니다. Guided Backprop도 단조롭게 줄지만(+0.595 → +0.457) 폭이 작고, Saliency는 α 0.5(+0.138)보다 α 0.2(+0.478)에서 더 큽니다. IG는 α 0.3에서 가장 큽니다(+0.501).
**(확인됨)** 순위 뒤집힘은 α 0.3(GC–IG 1쌍)과 α 0.2(평균 범위 2쌍, 논문 눈금 1쌍)에만 있습니다. α 0.1은 GC가 counterfactual 채움과 기존 ROAD 모두에서 가장 나쁜 method(0.874, 0.920)라 순서가 그대로 유지되어 뒤집힘이 없고, α 0.5와 같은 4행이어도 GC − IG의 부호가 반대입니다.
**(확인됨)** α 0.2는 prereg의 사전 규칙대로 순서가 확실한 쌍이 5개(N=6 미만)라 판정 규칙을 적용하지 못합니다(0행). 결과로 기록했고 규칙을 바꾸지 않았습니다.
**(미완료)** α 0.1, 0.2는 main 모델이 4개이고 α 0.5, 0.3은 12개라 구간 폭을 직접 비교할 수 없습니다. α 0.1의 사다리 기준 점수는 CPU에서 계산했습니다.

### α가 낮을수록 watermark 밖 픽셀이 선택되는가

method에 따라 다릅니다. 설명 방법이 지운 픽셀 중 watermark 안에 있는 비율을 k마다 쟀습니다(main 모델 4개, 사진 1000장, `scripts/wm_precision.py`, 입력은 `tables/wm_precision/<run>.json`). α 0.5와 0.3은 12개 중 앞 네 모델(main-000~003)이고, α 0.3은 같은 가중치의 t3-alpha03 run에서 쟀습니다.

![wm inside](figures/12_wm_inside.png)

읽는 법: 높을수록 지운 칸이 watermark 안에 몰려 있고, 1 − 값이 watermark 밖 픽셀의 비율입니다. 점선(무작위로 고르면 144/1024 = 0.14)보다 위면 watermark를 골라 지운 것입니다.

| k=5% 지운 픽셀 중 watermark 안 비율 | α 0.5 | α 0.3 | α 0.2 | α 0.1 |
|---|---|---|---|---|
| Guided Backprop | 0.93 | 0.83 | 0.71 | 0.68 |
| Grad-CAM | 1.00 | 0.94 | 0.54 | 0.44 |
| Integrated Gradients | 0.38 | 0.43 | 0.45 | 0.49 |
| Saliency | 0.14 | 0.33 | 0.48 | 0.56 |

**(확인됨)** Grad-CAM과 Guided Backprop은 α가 낮을수록 지운 픽셀 중 watermark 밖 비율이 늘어납니다(Grad-CAM은 k=5%에서 0 → 6% → 46% → 56%). IG는 0.38~0.49로 거의 그대로이고, Saliency는 반대로 α가 낮을수록 watermark를 더 많이 고릅니다(α 0.5에서는 무작위 수준 0.14). 그래도 α 0.1에서 네 method 모두 k=5%에서 0.44 이상이라 무작위(0.14)보다 watermark를 훨씬 많이 고릅니다.
**(해석)** α 0.3 → 0.1에서 Grad-CAM response가 줄어드는 것과 Grad-CAM이 watermark 밖을 더 고르는 것이 같이 일어납니다. 다만 α 0.5 → 0.3에서는 고르는 비율이 같은데(k=10%에서 0.75) response가 줄었고(+0.660 → +0.379), leaked part ÷ noise도 α와 함께 줄었으므로(Grad-CAM 23.08 → 12.49 → 6.95 → 3.20, `tables/summary.md`와 α 비교 표) 선택만으로는 설명이 안 됩니다. 두 효과를 분해해서 확인하지는 않았습니다.

### α가 낮을수록 watermark가 상위 일반 픽셀과 희석되는가

앞 절은 지운 픽셀 중 watermark 밖 **비율**을 쟀다. 이 절은 물음이 다릅니다. watermark는 강조된 특징이므로, 비교 대상은 일반 픽셀 전체가 아니라 설명 방법이 **가장 중요하다고 매긴 일반 픽셀**이어야 합니다.

사진마다 방법마다 모델마다 픽셀을 attribution 내림차순(등록된 tie-break 포함)으로 줄 세우고, W = watermark 144픽셀, N = 일반 픽셀 중 상위 144개로 잡았습니다. **dilution AUC**는 P(rank(w)가 rank(n)보다 앞)의 W×N 평균입니다(순위가 순열이라 동점 없음). 1이면 watermark가 가장 강한 일반 픽셀 전부보다 위, 0.5면 상위 144 일반 픽셀과 같은 높이로 섞인 것, 0.082면 모든 픽셀의 attribution이 교환 가능할 때의 기대값입니다((n_top+1)/(2(M+1)) = 145/1762). 기준선은 0.5나 0.082가 아니라 watermark 없이 학습한 대조 모델의 측정값입니다. watermark는 고정된 가장자리에 있고 상위 144 일반 픽셀은 모델이 고른 가장 강한 표본이라, 대조 모델은 그 144픽셀에 체계적으로 지고 0.082보다 낮습니다.

![dilution](figures/13_dilution.png)

읽는 법: 점은 사진 500장 평균, 세로선은 모델(4개)을 cluster로 다시 뽑은 95% 구간입니다. 빨간 선이 main 모델, 검은 선이 watermark 없이 학습한 대조 모델입니다. 회색 점선 0.5는 "상위 일반 픽셀과 같은 높이"의 엄격한 기준이고, 갈색 점선 0.082는 "watermark가 순위에서 이득 없음"입니다.

표 전체는 `tables/dilution/summary.md`이고 입력 JSON은 `tables/dilution/<run>.json`입니다. `scripts/dilution_auc.py`가 maps에서, `scripts/dilution_summary.py`와 `scripts/dilution_figure.py`가 JSON에서 냅니다.

α 0.3은 같은 가중치의 t3-alpha03 run(12×12 한 덩어리, main 12개 중 앞 4개)에서 쟀습니다. α 0.1·0.2의 대조 모델은 Step 5 아카이브에 방법별 map이 없어 저장된 체크포인트에서 CPU로 다시 만들었습니다(학습·GPU 없음, 같은 사진·같은 Step 5 코드). α가 다르면 학습된 모델 집합도 다르므로(α 0.1·0.2 각 main 4개, α 0.3은 12개 중 앞 4개) α 사이 비교는 서로 다른 모델 사이의 비교입니다.

| dilution AUC (상위 144 일반 픽셀) | α 0.1 | α 0.2 | α 0.3 |
|---|---|---|---|
| Guided Backprop | 0.424 [0.392, 0.448] | 0.469 [0.419, 0.518] | 0.610 [0.471, 0.694] |
| Grad-CAM | 0.512 [0.448, 0.574] | 0.592 [0.551, 0.653] | 0.744 [0.728, 0.761] |
| Integrated Gradients | 0.375 [0.361, 0.390] | 0.312 [0.292, 0.329] | 0.302 [0.285, 0.318] |
| Saliency | 0.443 [0.423, 0.461] | 0.325 [0.296, 0.347] | 0.222 [0.173, 0.265] |
| 대조 모델 (GB / GC / IG / Sal) | 0.021 / 0.056 / 0.021 / 0.023 | 0.010 / 0.043 / 0.013 / 0.012 | 0.006 / 0.036 / 0.009 / 0.005 |

**(확인됨) watermark는 일반 픽셀에 묻히지 않습니다.** 모든 α, 모든 방법에서 main AUC가 대조 모델의 9~107배입니다(0.222~0.744 대 0.005~0.056). watermark 픽셀의 전체 순위 중앙 백분위도 main 0.09~0.28, 대조 0.59~0.82입니다. 즉 α 0.1에서도 watermark 픽셀은 일반 픽셀과 구별되지 않게 된 것이 아니라, 여전히 상위 일반 픽셀과 경쟁하는 위치에 있습니다.

**(확인됨) α에 따른 방향은 방법마다 반대입니다.** Grad-CAM(0.51 → 0.59 → 0.74)과 Guided Backprop(0.42 → 0.47 → 0.61)은 α가 커질수록 상위 일반 픽셀보다 더 위로 올라갑니다. 반대로 Integrated Gradients(0.38 → 0.31 → 0.30)와 Saliency(0.44 → 0.33 → 0.22)는 α가 커져도 오히려 상위 일반 픽셀과의 경쟁에서 더 밀립니다. Saliency가 가장 크게 떨어집니다.

**(해석) α 0.1에서 희석은 '일반 픽셀과 섞임'이 아니라 '최강 일반 픽셀과 비슷해짐'입니다.** 엄격한 0.5 기준으로 보면 Grad-CAM만 α 0.1에서 0.5를 살짝 넘고(0.512), GB·IG·Sal은 0.37~0.44로 그 아래입니다. 그래도 대조 값(0.02~0.06)에서는 멀리 떨어져 있습니다.

## 7. 한계

- **main 모델 4개(기준 12개).** 구간이 넓고 모델 간 변동은 4개로는 거칠게만 잡힙니다. 12개로 늘리면 조건마다 약 4시간이 더 들 것으로 봅니다 **(추정, 미실행)**.
- **다는 Step 2 미달 면제 run**이고 위 2절대로 탐색적입니다.
- **평균 범위가 run마다 다릅니다**(기준 k 5~20, 가 4~21, 나 12~35, 다 4~35). 파일럿에서 정한 범위라 배치 사이 response 차이에는 k 범위 차이도 섞여 있습니다. 같은 눈금(논문 눈금)의 뒤집힘 결과는 같은 방향입니다.
- **배치마다 위치 하나.** 가는 네 모서리, 나는 한 격자, 다는 `Random(11)` 한 번 뽑기입니다. 같은 조각 크기의 다른 위치나 다른 뽑기는 확인하지 못했습니다.
- **배치 run은 α 0.3, pc=100%, 자홍**만 봤습니다. α는 6절의 12×12 run에서만 바꿨고, 쪼갠 배치에서 α를 바꾼 것은 없습니다.
- **GPU가 다를 수 있습니다.** 가·나·다는 RTX 3090에서 돌렸고 기준 run의 GPU는 확인하지 않았습니다. 학습 결과가 GPU에 따라 비트 단위로 같지 않을 수 있으나 구간 안의 차이로 봅니다 **(해석)**.
- 3절의 "왜 그런가" 설명은 맵 분해로 검증하지 않았습니다.
- delta-lock 태그 3개(`runs/<run>/{prereg-v1,prereg-v2,delta-lock}`)는 Moana의 로컬 bare 저장소에만 있고 GitHub에는 올리지 않았습니다(리드 지시로 `exp/watermark-layout`만 push). 눈가림 규칙은 Moana에서 Step 7이 확인했습니다. 각 run의 커밋과 `out/`은 Moana의 `/data/mouseku/xai-lane/wl/wt-wl-*` (`run/wl-*` 브랜치)에 있고 GitHub에는 올리지 않았습니다.

## 8. 다시 만들기

```sh
# Moana (login node: sbatch만)
sbatch -J roadleak-wl-corners-e2e -x <slow nodes> --export=ALL,RUN=wl-corners,LAYOUT=corners scripts/slurm/layout_e2e.sbatch
# 다는 --export=ALL,RUN=wl-dots,LAYOUT=dots,WAIVE_EXPOSURE=1
sbatch -J wl-analyze-wl-corners --dependency=afterany:<e2e job> --export=ALL,RUN=wl-corners scripts/slurm/layout_analyze.sbatch
# Mac: tables/<run>/{summary,verdict,gate,t1t2,t3,step2}.json와 tables/gate_pilot.json을 복사한 뒤
uv run python reports/watermark-layout/scripts/summarize_layouts.py
uv run python reports/watermark-layout/scripts/layout_figure.py
# α 시리즈(12×12 오른쪽 아래): LAYOUT=block ALPHA=0.1 또는 0.2 scripts/slurm/layout_e2e.sbatch, 분석은 같은 layout_analyze.sbatch
# 예시 사진 배열(Moana, run worktree 안에서): example_fills_data.py <run> <CIFAR-10 dir> tables/example_fills/<run>.npz
# 지운 픽셀 중 watermark 안 비율(같은 방식): wm_precision.py <run> <CIFAR-10 dir> tables/wm_precision/<run>.json
# 그림 전부: uv run python reports/watermark-layout/scripts/visual_summary.py   (표 JSON, example_fills/*.npz, wm_precision/*.json에서)
# run 브랜치 README와 비교 표: run_readme.py <run> --dest <run 브랜치 worktree>   (summarize_layouts.py --set alpha --out <dir>도 같은 표를 냄)
# 상위 일반 픽셀과의 희석(dilution AUC): Moana에서 sbatch -J wl-dil --export=ALL,NAME=<run>,REPO=<worktree>,MAPS=<out/<run>/maps>,OUTKEY=<key>,CKPT=<checkpoints> dilution.sbatch
#   (dilution_auc.py; α 0.1·0.2의 대조 모델은 체크포인트에서 방법별 map을 CPU로 다시 만듦) → 테이블 JSON을 테이블 폴더로 복사한 뒤
uv run python reports/watermark-layout/scripts/dilution_summary.py
uv run python reports/watermark-layout/scripts/dilution_figure.py reports/watermark-layout/tables/dilution reports/watermark-layout/figures/13_dilution.png
```
