# 확장 run 사전 등록 (σ, α, placebo, shortcut 종류)

> 상태: **사전 등록.** 이 문서는 아래 네 run의 Step 0 전에 커밋하고, 각 run의 `prereg-v1` 태그에 함께 들어갑니다. 결과를 본 뒤 이 문서의 결정을 바꾸지 않습니다. 바꿔야 하면 새 run으로 내고 "바꿨다"고 적습니다.

주 결과는 run-002와 full-gun입니다(판정 4행: response는 있고, 순서가 확실한 쌍 중 뒤집힌 쌍은 없음). 그 결과에서 세 가지 의문이 나왔습니다. 이 문서는 그 의문을 확인할 확장 run(extension run)의 설정, 예측, 중단 규칙을 결과를 보기 전에 고정합니다. 용어는 [GLOSSARY.md](../GLOSSARY.md), 판정은 [experiment.md](experiment.md) 4절을 따릅니다.

## 1. 왜 하는가

- **천장(ceiling).** full-gun의 actual imputation에서 Grad-CAM, IG, Saliency의 ROAD 점수가 모두 0.997 이상이었습니다. 세 method의 점수 차이가 사라져 순서가 동점이 됐습니다. 판정 4행은 이 붕괴를 표현하지 못합니다 **(확인됨: full-gun `analysis/summary.json`)**.
- **placebo가 대조 역할을 못 함.** 초록 placebo leaked part는 실제 leaked part와 방향이 거의 반대입니다. 사진 100장에서 두 leaked part의 cosine 중앙값이 −0.75였습니다. 그래서 초록은 "아무것도 아닌 것"이 아니라 반대 방향의 자극이었고, response가 음수로 나왔습니다 **(확인됨: 모델 없는 계산, 사진 100장)**.
- **shortcut이 특수한 경우일 수 있음.** 단색이고 서로 붙어 있는 watermark는 NLI가 가장 잘 되살리는 모양입니다. 지운 watermark 칸에서 원래 신호가 같은 방향으로 되살아나는 비율(proj, 아래 정의)은 단색 0.9, Pixel Lens 0.6–0.7, 1픽셀 체커보드 약 0입니다 **(확인됨: 모델 없는 계산)**. 결론이 단색 watermark에만 해당하는지 확인해야 합니다.

## 2. 새로 쓰는 정의

- **proj.** 지운 shortcut 칸에서 leaked part가 원래 shortcut 성분(δ)과 같은 방향으로 얼마나 되살아났는지의 비율입니다. 1이면 원래 값이 그대로 돌아온 것이고 0이면 같은 방향 성분이 없는 것입니다. α에 따라 바뀌지 않습니다 **(확인됨: NLI가 선형)**.
- **placebo 종류(placebo kind).** 모두 shortcut과 같은 칸에 같은 α로 섞은 패치이고, 칸마다 leaked part의 L2 크기를 실제 leaked part에 맞춥니다(기존 규칙 `l2_total_on_erased`).
  - **orth (직교).** gray placebo의 leaked part에서 실제 leaked part 방향의 성분을 뺀 것. 픽셀 공간에서 실제 leaked part와 cosine이 정확히 0입니다. 모델의 내부 표현에서까지 직교한다는 보장은 없습니다 **(해석)**.
  - **gray (회색).** shortcut이 섞는 색을 BT.601 밝기(0.299R + 0.587G + 0.114B)의 회색으로 바꾼 것. 마젠타는 회색 105.3입니다. 무늬는 그대로 두고 색만 없앱니다.
  - **mean (평균색).** 그 사진의 평균 색. 패치의 질감은 없어지고 새 색은 들어가지 않습니다.
  - **green (초록).** 지금까지의 placebo. 단색 watermark run에서만 비교용으로 둡니다.
- **체커보드 watermark (checker).** 12×12 칸에서 마젠타와 초록을 한 픽셀씩 번갈아 섞은 watermark. 두 색의 평균이 회색(0.5, 0.5, 0.5)이라 "사진을 회색 쪽으로 씻는" 성분은 단색과 같고, 색 성분만 가장 높은 주파수로 바뀝니다.
- **Pixel Lens shortcut.** #15의 shortcut(`extensions.PixelLensShortcut`, 고양이 class, seed 0의 5×5 커널)을 사진 전체에 적용하고 전체 최댓값으로 나눈 뒤, 오른쪽 아래 12×12 칸에 넣은 것. 커널 값은 `configs/prereg.yaml`의 `watermark.kernel`에 그대로 적습니다. 새 색을 넣지 않고 사진 자신의 내용을 흐리고 밀어 만든 패치입니다.

## 3. run 설정

모든 run은 pc=100%이고, 아래에 적지 않은 값은 full-gun과 같습니다. 한 run에서 한 가지만 바꿉니다.

| run | shortcut | α | σ | placebo 종류 (첫째가 판정용) | 다시 쓰는 모델 |
|---|---|---|---|---|---|
| ext-sigma01 | 단색 마젠타 12×12 | 0.5 (Step 3 규칙, 후보 0.3·0.5) | **0.1** | orth, gray, mean, green | full-gun의 모델 19개 전부 |
| ext-checker | **체커보드** 12×12 | 0.5 (단일 후보) | 0.01 | orth, gray, mean | full-gun의 negative control model 4개와 파일럿 대조 1개 |
| ext-pixellens | **Pixel Lens** 12×12 | **1.0** (단일 후보, 칸을 그대로 교체) | 0.01 | orth, gray, mean | 같음 |
| ext-alpha03 | 단색 마젠타 12×12 | **0.3** (단일 후보) | 0.01 | orth, gray, mean, green | 같음 |

- **모델 재사용 (제안).** 학습 코드는 같은 이름의 `weights.pt`가 있고 학습 설정(shortcut, seed, 학습 값)이 같을 때만 학습을 건너뜁니다. 다르면 오류로 멈춥니다. σ는 학습에 쓰이지 않으므로 ext-sigma01은 full-gun의 모델을 그대로 씁니다. negative control model은 shortcut 없이 학습하므로 모든 run에서 다시 씁니다. 같은 모델을 쓰면 학습 seed의 흔들림 없이 σ만 비교할 수 있습니다. 팀은 이 모델들의 σ=0.01 결과를 이미 봤습니다. 그래서 이 문서의 모든 결정을 run 시작 전에 고정합니다.
- **단일 α 후보.** 파일럿은 그 α 하나와 파일럿 대조 하나(seed 201, 202)입니다. Step 3의 α 규칙(gate ≥ 0.8, clean 정확도 하락 ≤ 0.02)은 통과·실패 기준으로 그대로 적용하고, 실패하면 다른 α로 바꾸지 않습니다.
- **exposure 기준.** σ=0.1에서도 `exposure_min_ratio` 1.0을 그대로 씁니다. 모델 없이 잰 단색 watermark의 비율이 k 3~10에서 1.3~1.4라 Step 2나 Step 3이 실패할 수 있습니다. 실패하면 기준을 낮추지 않고 그대로 보고합니다.
- **placebo 크기 맞춤.** r(맞추는 배수)에 상한을 두지 않고 칸도 빼지 않습니다. 대신 r의 분위수, r > 5인 칸의 비율을 보고합니다(`size_matching.by_kind`).

## 4. 예측 (결과 전에 적음)

- **ext-sigma01.** response는 0보다 크지만 full-gun보다 작음. 천장이 일부 풀려 Grad-CAM, IG, Saliency 중 일부 쌍의 점수 차이가 남음. Step 2·3 실패(판정 0행)도 가능함.
- **ext-checker.** response가 작거나 없음. 세 method의 붕괴가 없음. response가 크게 나오면 모델이 색이 아니라 "회색으로 씻긴 칸"을 단서로 쓴다는 뜻으로 읽음.
- **ext-pixellens.** response와 붕괴가 단색과 체커보드의 중간.
- **ext-alpha03.** full-gun과 같음(판정 4행, 붕괴). proj가 α와 무관하기 때문.
- **방향.** response와 붕괴 정도가 체커보드 < Pixel Lens < 단색 순서로 proj를 따름.
- **placebo 부호.** orth는 0(동등 검사, 판정용). green은 음수, gray와 mean은 0보다 크거나 0. gray와 mean이 실제 leaked part와 공유하는 "씻는" 성분이 있기 때문(cosine +0.3).

## 5. 보조 지표 (판정에 쓰지 않음)

Step 9의 판정표는 바꾸지 않습니다. 아래는 보고서 스크립트가 `out/<run>/`에서 계산합니다.

- **붕괴 비율.** 순서가 확실한 쌍 중 actual imputation(scale 1)의 점수 차이 90% 구간이 ±0.03 안에 드는 쌍의 비율.
- **포화 칸 비율.** 사진×k 칸 중 네 method 모두 정답인 칸의 비율.
- **placebo 대비 response.** scale 1 response − 판정용 placebo response의 95% 구간(Step 8의 `scale_one_minus_placebo`). 판정 4행에서도 placebo의 역할을 보이기 위함.
- 각 placebo 종류의 response와 r ≤ 5 칸만의 response(민감도 분석).

## 6. 순서와 중단 규칙

- 순서는 ext-sigma01 → ext-checker → ext-pixellens → ext-alpha03입니다. 앞 run의 결과를 보고 뒤 run의 설정을 바꾸지 않습니다.
- Step 0·2·3 실패, Step 4 gate 부족, 판정 0행이면 실패한 내용을 보고하고 멈춥니다. 다시 학습하지 않고 값을 고치지 않습니다(experiment.md 3.1의 "전체 재학습 1회"는 확장 run에 적용하지 않음).
- 결과와 무관한 실패(시간 제한, 메모리 부족, 선점)는 같은 명령으로 이어서 실행합니다.

## 7. 결론의 범위

- 각 run의 판정은 그 run의 사전 등록 안에서만 확인적입니다. run 사이의 비교와 proj에 따른 경향은 탐색적이고 기술적입니다. 점이 3~4개라 경향 검정을 하지 않습니다.
- "어느 run에서든 뒤집힘이 있다"는 주장은 run 4개에 대한 Bonferroni 보정(α/4) 뒤에도 남는지 함께 적습니다.
- 결론은 각 run의 조건(shortcut, α, σ)과 pc=100%에 한정합니다. 주 결과(run-002, full-gun)의 해석은 바꾸지 않습니다.
