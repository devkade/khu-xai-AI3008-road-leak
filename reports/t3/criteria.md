# T3 정답이 있는 사다리: 판정 기준과 예측 (Step 7 전에 잠금)

이 파일은 T3의 판정 기준과 예측을 run의 첫 커밋으로 넣은 것입니다. 이 커밋은 이 run의 `prereg-v1`, `prereg-v2`, `delta-lock` 태그 모두의 조상이므로, 기존 ROAD(actual imputation) 점수가 만들어지기 전에 정해졌다는 것을 태그가 보입니다. 기준은 결과를 본 뒤 바꾸지 않습니다. 적힌 대로 계산할 수 없는 기준이 나오면 계산을 멈추고 보고합니다.

- **성격: 확인 (confirmatory).** 사다리 ranking의 점수는 이 run에서 처음 만들어지고, 기준과 예측은 그 전에 잠겼습니다.
- **같은 기준을 쓰는 run 둘**: `t3-alpha03`(ext-alpha03의 모델 재사용, 단색 마젠타 α 0.3, 천장 없음)과 `t3-checker2`(ext-checker2의 모델 재사용, 체커보드 α 0.5, 번짐이 확률을 내림). 두 run의 이 파일은 같습니다.
- 기준의 원문은 연구 노트의 실험 계획 T3입니다. 아래는 그것을 계산할 수 있게 적은 것입니다.

## 1. 사다리 (ladder)

순위(ranking) 다섯 개를 만듭니다. 위에서부터 `ladder_100`, `ladder_75`, `ladder_50`, `ladder_25`, `ladder_chance`입니다. 구현은 `src/roadleak/attribution/model_free.py`의 `ladder_slots`, `ladder_maps`, `ladder_nesting`입니다.

- **포함 관계.** 지운 칸 수 n = 1 … 1024 모든 값에서, 위 단계가 지운 watermark 칸은 아래 단계가 지운 watermark 칸을 모두 포함합니다. 그래서 "위 단계가 지름길을 더 지웠다"는 정의상 참입니다. Step 5가 `ladder_nesting`으로 모든 n을 검사하고 하나라도 어긋나면 멈춥니다(결과는 Step 5 provenance의 `facts.ladder`).
- **속도.** n칸을 지웠을 때 watermark 칸이 적어도 `ladder_100`은 n개, `ladder_75`는 ⌊0.75n⌋개, `ladder_50`은 ⌊0.5n⌋개, `ladder_25`는 ⌊0.25n⌋개, `ladder_chance`는 ⌊n × 144/1024⌋개입니다(watermark 144칸을 넘지 않음). `ladder_chance`의 비율은 random 순서가 평균으로 watermark를 짚는 비율입니다.
- **번짐을 위 단계에 불리하게.** 모든 단계가 공유하는 칸(`ladder_chance`의 칸)은 사진과 맞닿은 줄부터 안쪽으로 한 줄씩(`watermark_line_order`) 지웁니다. 위 단계가 더 지우는 칸은 흩어진 순서(`wm_lattice`: 2×2 칸마다 한 칸씩, 둘레 8칸이 모두 watermark인 칸부터)로 지웁니다.
- **watermark 밖의 칸.** 사진마다 하나의 무작위 순서(`erased_region`이 그 사진에 쓰는 동점 추첨)로, 다섯 단계가 같은 순서를 씁니다. 아래 단계일수록 watermark 밖의 칸을 더 지웁니다.
- **계획과 다른 점.** 계획은 맨 위를 저장소의 `shortcut_first`, 맨 아래를 저장소의 `random`으로 두었습니다. 그 둘은 포함 관계를 모든 k에서 지킬 수 없습니다. `shortcut_first`는 watermark를 읽는 순서(맨 윗줄부터)로 지우고 `random`은 watermark 안의 아무 칸이나 지우므로, 예를 들어 k 1%(10칸)에서 `random`이 짚은 watermark 칸은 대개 `shortcut_first`가 지운 맨 윗줄 10칸 밖에 있습니다. 그래서 다섯 단계를 모두 새로 만들었습니다. 맨 위 `ladder_100`은 shortcut-first와 같은 뜻(watermark 칸을 다른 모든 칸보다 먼저)이고, 맨 아래 `ladder_chance`는 random과 같은 속도입니다. 저장소의 `shortcut_first`와 `random`은 Step 5·7이 원래대로 채점하므로 참고 값으로 함께 적되 판정에는 넣지 않습니다.

## 2. 채움과 모델

- **채움 넷.** 번짐 없는 채움(counterfactual imputation), 번짐 ½(actual imputation, leaked part scale 0.5), 기존 ROAD(actual imputation, leaked part scale 1), 채움 없는 기준(지운 칸에 watermark가 없는 원래 사진의 값을 그대로 넣음. NLI와 noise 없음. #81 P4의 정의).
- **판정에 쓰는 채움**은 기존 ROAD입니다. 채움 없는 기준은 "둔감"의 조건과 양성 대조에, 번짐 없는 채움은 양성 대조에 씁니다. 번짐 ½은 적기만 합니다.
- **모델.** 판정은 잠금(lock)에 든 주 모델(main)로 합니다. 대조 모델(negative control model) 4개는 같은 값을 적되 판정에 넣지 않습니다.
- **ROAD 점수**는 정답 여부 `correct`의 평균이고 낮을수록 충실합니다.

## 3. 판정

- **두 k 격자**: (A) 이 run이 잠근 평균 범위(summary range), (B) 논문 눈금 k = 10, 20, 30, 40, 50, 70, 90%. 따로 판정하고, **대표는 논문 눈금**입니다.
- **쌍**: 이웃한 단계 넷. (`ladder_100`, `ladder_75`), (`ladder_75`, `ladder_50`), (`ladder_50`, `ladder_25`), (`ladder_25`, `ladder_chance`).
- **쌍의 차이**: (위 단계 점수 − 아래 단계 점수)를 (모델, 사진)마다 그 격자의 k와 noise seed에 걸쳐 평균합니다. 채움 없는 기준은 noise가 없으므로 k에 걸쳐서만 평균합니다. 구간은 모델과 사진을 독립으로 다시 뽑는 bootstrap(`roadleak.stats.bootstrap`, 5000회, seed 0; 이 run의 `bootstrap_draws`, `bootstrap_seed`)의 백분위 구간입니다. p값은 `roadleak.stats.sign_p_value`입니다.
- **위반**: 어느 쌍에서 기존 ROAD 차이의 95% 하한이 0보다 크고, 그 쌍이 Holm 보정(가족 4쌍, α 0.05)을 통과한다. 더 많이 지운 쪽이 더 나쁜 점수를 받았다.
- **둔감**: 어느 쌍에서 기존 ROAD 차이의 90% 구간이 ±0.03 안인데, 같은 쌍의 채움 없는 기준 차이는 95% 상한이 −0.03보다 작다.
- **보존**: 네 쌍 모두 기존 ROAD 차이의 95% 상한이 0보다 작다.
- 해당하는 이름을 모두 적습니다. 셋 다 아니면 **판정 불가**입니다. 주장으로 옮길 때는 위반이 하나라도 있으면 위반, 위반 없이 둔감이 있으면 둔감, 그 밖에 보존이면 보존으로 읽습니다.
- **양성 대조**: 번짐 없는 채움과 채움 없는 기준에서 쌍마다 95% 상한이 0보다 작은지(사다리가 이 모델에게도 사다리인지) 적습니다. 판정을 막지는 않고, 판정과 함께 읽습니다.
- **대조 모델**: 같은 네 쌍의 차이와 90% 구간을 채움 넷에서 적습니다. 아래 단계가 더 지우는 watermark 밖의 칸이 모델에 무관하다는 확인에 씁니다.

주장을 바꾸는 결과(실험 계획 T3):
- 위반이면: "지름길을 더 지운 설명이 더 나쁜 점수를 받는다"가 정답 위에서 선다.
- 둔감만 나오면: C3(변별력)이 정답 위에서 서고 "순위가 틀렸다"는 쓰지 못한다. 주장은 "ROAD는 지름길을 더 지운 것을 알아보지 못한다"가 된다.
- 논문 눈금에서 보존이면: C0을 "좁은 k 구간에서 점수가 크게 옮겨진다"로 물린다.

## 4. 예측 (결과 전에 적음)

- **t3-alpha03**: 평균 범위에서 **위반**이 적어도 한 쌍(가장 유력한 쌍은 `ladder_100`–`ladder_75`). 논문 눈금에서 **보존**. 근거: 이 모델에서 단색 마젠타의 번짐은 고양이 확률을 올리고(+0.37~+0.53), 흩어 지운 칸은 남은 watermark에 둘러싸여 번짐이 크다. 논문 눈금은 대부분 k 20% 이상이라 위 두 단계가 watermark를 다 지워 번짐이 없다.
- **t3-checker2**: 두 격자 모두 **보존**. 근거: 이 모델에서는 번짐이 확률을 내리므로(최대 −0.17) 번짐이 많은 위 단계가 오히려 유리해진다.
- 양성 대조: 두 run 모두 번짐 없는 채움과 채움 없는 기준에서 네 쌍이 단조일 것으로 예측합니다. 다만 `ladder_25`–`ladder_chance`는 논문 눈금에서 차이가 작아 단조가 확인되지 않을 수 있습니다.

## 5. 이 run의 설정에서 인용 run과 다른 것

- `ladder_rankings`: 다섯 단계를 등록(바꿨다).
- `model_source: reuse`, `model_source_run`: 인용 run의 모델(주 12개, 대조 4개)을 그대로 씀(바꿨다).
- `placebo_size_rule`: 인용 run의 placebo 여러 종류 대신 저장소 기본값 하나만 씀(바꿨다). T3은 placebo를 쓰지 않고, Step 7의 계산량을 줄이기 위함입니다.
- 파일럿 가중치: 인용 run의 파일럿 가중치를 이 run의 체크포인트 폴더에 복사해 둡니다. Step 3 학습은 같은 job과 설정의 `weights.pt`가 있으면 다시 학습하지 않고 그 기록을 검사합니다.
