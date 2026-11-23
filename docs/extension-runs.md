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
  - **orth (직교).** 단색 패치(초록, shortcut이 초록을 쓰는 체커보드에서는 파랑)의 leaked part에서 실제 leaked part 방향의 성분을 뺀 것. 픽셀 공간에서 실제 leaked part와 cosine이 정확히 0입니다. 모델의 내부 표현에서까지 직교한다는 보장은 없습니다 **(해석)**. 처음에는 gray placebo에서 뺐으나 위의 단색으로 **바꿨다**(8절). 빼고 남은 크기가 원래 크기의 10⁻⁶보다 작은 칸이 나오면 Step 7이 멈춥니다.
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
| ext-checker → ext-checker2 | **체커보드** 12×12 | 0.5 (단일 후보) | 0.01 | orth, gray, mean | full-gun의 negative control model 4개와 파일럿 대조 1개 |
| ext-pixellens → ext-pixellens2 | **Pixel Lens** 12×12 | **1.0** (단일 후보, 칸을 그대로 교체) | 0.01 | orth, gray, mean | 같음 |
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

## 8. 바꿨다: orth의 기준을 gray에서 단색(초록, 체커보드는 파랑)으로 (2026-11-23)

> 상태: **바꿨다.** ext-checker와 ext-pixellens가 Step 7에서 멈춘 뒤, 두 run의 결과(점수)를 보기 전에 정했습니다.

- **무슨 일이 있었나.** 두 run 모두 Step 6(`delta-lock`)까지 통과했습니다. Step 7은 actual imputation 칸을 채점한 뒤 첫 placebo(orth)에서 `the placebo leaked part is empty`로 멈췄습니다. actual imputation의 점수는 git에 올라가지 않는 shard로만 남았고, 아무도 열어 보지 않았습니다 **(확인됨: job 222926, 222929 로그)**.
- **체커보드에서의 원인.** NLI는 지운 픽셀을 이웃의 가중 평균으로 채웁니다(옆 이웃 1/6, 대각선 이웃 1/12). shortcut 칸 왼쪽 바로 바깥의 지운 픽셀은 칸의 왼쪽 열에서 한 색을 옆으로, 다른 색 둘을 대각선으로 봅니다. 그래서 받는 값이 (마젠타 + 초록)/6 = (1, 1, 1)/6, 곧 회색입니다. gray placebo도 같은 자리에서 (0.413 + 0.587)/6 = 1/6을 받습니다. 사진 값에서 오는 항은 두 경우에 같으므로, 이런 칸에서는 실제 leaked part와 gray leaked part가 원소 단위로 같습니다. gray 기준의 orth는 빼고 나면 정확히 0이 됩니다 **(확인됨: ext-checker, main-000, Integrated Gradients, 사진 60680, k=1, 최대 차이 0.0)**.
- **Pixel Lens에서의 원인.** 흑백 사진(1000장 중 18장)에서는 Pixel Lens 패치의 세 채널 값이 같습니다. 밝기 가중치의 합이 1이므로 gray placebo 사진이 shortcut 사진과 같아집니다(최대 차이 1.1×10⁻¹⁶). gray 기준의 orth는 0이 되거나 반올림 오차만 남습니다. 반올림 오차만 남은 칸에서는 크기를 맞추는 배수 r이 10¹⁵ 정도까지 커집니다 **(확인됨: 모델 없는 계산)**.
- **고친 내용.** orth는 단색 패치의 leaked part에서 실제 leaked part 방향을 뺍니다. 색은 초록이고, shortcut이 초록을 섞는 경우(체커보드)에는 파랑입니다. 빼고 남은 크기가 원래의 10⁻⁶보다 작은 칸에서는 크기를 맞추지 않고 Step 7을 멈춥니다. gray, mean, green은 바꾸지 않습니다.
- **체커보드에서 초록을 쓰지 않는 이유.** 처음에는 모든 run에서 초록으로 고쳤습니다(9106d3c). GPU run 전에 멈춘 run의 Step 7 칸 전체에 모델 없이 돌려 보니, 체커보드에서 칸이 멈췄습니다(main-000, ranking마다 0~851칸). 체커보드의 절반이 초록 칸이므로, 지운 영역이 남은 초록 칸에서만 값을 받으면 실제 leaked part와 green leaked part가 같아집니다. shortcut이 쓰는 색이나 그 색들의 회색으로 만든 패치는 어떤 칸에서 실제 leaked part와 같아질 수 있습니다. 파랑은 마젠타와 초록을 어떻게 섞어도 나오지 않습니다 **(확인됨: 모델 없는 계산, 아래 사전 확인)**.
- **사전 확인.** GPU run을 내기 전에, 멈춘 run이 저장한 main-000의 지움 영역 전체(ranking 6개 × 사진 1000장 × k 39개)에 고친 orth를 모델 없이 돌려 멈추는 칸이 없는지 확인합니다. 모델이 같으므로 새 run의 지움 영역도 같습니다. Pixel Lens(초록 기준): 멈춘 칸 0, r의 최댓값 1.8 **(확인됨: job 223262)** 체커보드(파랑 기준): 멈춘 칸 0, r의 최댓값 9.1, r > 5인 칸 0.017% 이하 **(확인됨: job 223277)**.
- **새 run.** 코드가 바뀌어 Step 0의 코드 해시가 달라지므로 ext-checker2, ext-pixellens2로 다시 냅니다. 설정은 ext-checker, ext-pixellens와 같습니다. 두 run이 학습한 모델(main, pilot)을 복사해서 다시 씁니다. 학습 코드는 학습 설정이 같을 때만 그 모델을 받아들입니다. ext-checker와 ext-pixellens는 Step 7 실패로 보고합니다.
- **ext-alpha03.** 단색 watermark에서는 이 일이 생기지 않으므로(이웃 평균이 회색이 되지 않음, gray와 실제 leaked part의 cosine 약 +0.34) 바꾸기 전 코드로 그대로 돌립니다. 그 run의 orth는 gray 기준입니다.
- **결과 해석에 남는 것.** 체커보드에서 gray placebo는 경계 칸에서 실제 leaked part와 같습니다. 그래서 ext-checker2의 gray placebo response는 "색 없는 대조"가 아니라 실제 leaked part의 회색 성분을 일부 포함한 값으로 읽습니다 **(해석)**.
