# 2색 A1 실제 결과 · 고정 예측과 공식 판정

(확인됨) 이 문서의 위치는 `reports/cc-k2-block/README.md`입니다.
데이터는 CIFAR-10입니다.
대상 class는 3번 고양이입니다.
모델은 `resnet18_cifar`입니다.
[잠근 설정과 palette](../../configs/prereg.yaml), [checkpoint와 학습 seed](../../out/cc-k2-block/models/checkpoints.json), [일반화 사전 등록](../../docs/generalization-prereg.md)이 실험 식별 기준입니다.
재현 명령은 이 보고서를 포함한 `run/cc-k2-block` checkout을 기준으로 합니다.
Python 의존성 설치는 [저장소 설치 안내](../../README.md)를 따릅니다.
delta-lock은 actual 점수를 보기 전에 판정 기준을 잠근 시점입니다.
본문의 A1은 색 배열 조건 비교입니다.
A2는 배치 조건이며 B는 CAM 설명 방법 확장입니다.

**(확인됨)** 고정 예측·실측·공식 Step 9를 구분한 완료 A1 2색 보고서입니다.

## 무엇을 확인했는가

(확인됨) ROAD가 설명 방법(attribution method)을 올바르게 평가하는지 확인하기 위해, 모델이 정답의 단서로 쓰도록 사진에 넣은 체커보드 shortcut을 사용했습니다. ROAD는 중요도가 높은 칸부터 지우고, 채운 입력에서 모델이 정답을 맞히는 비율을 비교합니다. 낮은 ROAD 점수를 더 충실한 설명으로 해석하는 평가입니다.

지운 칸(erased region)은 설명 방법의 중요도 배열(attribution map)을 중요한 순서로 나열한 ranking과 지우는 비율 k가 정합니다. 남은 칸(kept region)은 지우지 않은 부분입니다. noisy linear imputation(NLI)은 이웃 칸의 가중 평균과 저장한 noise로 지운 칸을 채웁니다. 남은 shortcut 정보가 채움을 통해 지운 칸으로 돌아오는 현상(residual information via imputation)을 살펴봅니다.

counterfactual imputation은 shortcut 없는 원본 사진(clean image)의 남은 칸을 읽어 지운 칸만 채우고, actual imputation은 shortcut image의 남은 칸을 읽습니다. 두 입력의 지우지 않은 칸은 모두 shortcut image 그대로이며 저장한 noise도 같습니다. 두 채움의 차이가 leaked part입니다. 예를 들어 같은 고양이 사진의 같은 칸을 지운 뒤, 채움의 출처만 달리해 정답 class 확률이 얼마나 달라지는지 잽니다.

response는 actual과 counterfactual의 정답 class 확률 차이입니다. 절대 확률 P는 0~1 단위이며, 차이는 100을 곱해 퍼센트포인트(%p)로 표시합니다. 정답을 맞힌 비율인 ROAD 점수와 정답 class의 확률 P는 서로 다른 값입니다.

## 조건과 집계 단위

(확인됨) A1 오른쪽 아래 한 덩어리의 12×12 watermark에 두 색을 픽셀마다 교대로 배치했습니다. α 0.3은 사진에 섞는 세기, pc 100%는 학습 대상 class 사진에 shortcut을 넣는 비율, σ 0.01은 NLI noise의 크기입니다. main 모델 4개와 shortcut 없이 학습한 negative control model 4개를 사용했습니다.

대상 class의 공통 image pair 1,000장에 고정한 summary range k 5~29(25개)와 noise seed 2·3를 적용했습니다. image pair는 원본·shortcut 사진과 정답 class·id를 묶은 한 단위입니다. k는 사진에서 지우는 비율(%)이며, summary range는 ROAD 점수를 평균할 k의 고정 범위입니다.

구간은 모델과 공통 image pair를 독립으로 다시 뽑는 crossed bootstrap 5,000회(seed 0)로 구했습니다. k와 noise seed를 먼저 평균하므로 이들을 독립 표본으로 세지 않습니다. 95% 신뢰구간(confidence interval, CI)은 차이와 방향을, 90% CI는 등록된 동등성 조건을 확인하는 데 씁니다. 개별 95% CI가 0을 제외하는 사실과 공식 Holm 다중비교 판정은 구분합니다.

공식 gate 통과 여부는 충족입니다. gate는 주 조건 모델이 shortcut을 정답 단서로 쓰는지, 대조 모델은 shortcut으로 인해 대상 class를 예측하지 않는지 확인하는 검사입니다. 주 조건은 gate ≥0.8000 통과가 최소 3개여야 하며, 이번에는 4/4개가 통과했습니다(관측 gate 최솟값 1.0000). negative control model은 gate ≤0.0500 통과가 최소 3개여야 하며, 4/4개가 통과했습니다(관측 gate 최댓값 0.004000). 내려받기의 official-gates.json은 Step 4 원문이며 registered-settings.json은 prereg-v1의 기준과 출처 해시를 보관합니다.

## 1. 고정 예측과 공통 구간 실측

(확인됨) 아래 카드는 actual 점수를 보기 전에 잠근 예측과, 모든 설명 방법에 같은 k를 적용한 공통 구간 실측을 비교합니다. 주 비교는 scale 1의 actual imputation과 counterfactual imputation 사이의 response입니다. 네 방법의 response와 개별 95% CI는 모두 음수입니다. 예측은 모두 양수였습니다.

되돌아온 몫(restored share, R)은 지운 watermark 칸에서 leaked part가 원래 watermark 신호 방향으로 되돌려 놓은 몫입니다. 여기의 R은 학습 모델의 attribution map에서 부분적으로 지운 shortcut 칸을 조건으로 집계한 등록점입니다. 전혀 지우지 않았거나 전부 지운 경우, 분모 norm이 0인 경우를 제외합니다. 모델 없는 기하 ranking의 R과 다르고 CI는 없습니다. 확률 P와 response는 공통 summary range 전체에서 평균하므로 R의 조건부 평균과 대상 셀이 같지 않습니다.

여유(room)는 counterfactual P에서 확률 1까지 올라갈 수 있는 양입니다. 고정 관계는 R에 기울기 1.013를 곱한 값에 절편 0.019를 더해 ‘여유 대비 response(response over room)’를 예측합니다. 이 무차원 예측에 여유를 곱하면 0~1 단위의 예측 확률 차이가 되고, counterfactual P에 더하면 예측 actual P가 됩니다. 계수는 새 실측에 다시 맞추지 않았습니다.

보정 자료는 선행 단색 watermark의 지우는 모양 9개(α 0.5), 단색 α 0.3의 method 4개, Pixel Lens의 method 4개에서 얻은 총 17개 집계점입니다. Pixel Lens는 class별 고정 필터로 사진 칸을 변형하는 shortcut입니다. 앞선 체커보드 4개 집계점은 직선 보정에 넣지 않았습니다. 이는 일반화 실험 사전 등록 3~4절에 적은 자료 구성입니다. 이번 두 체커 조건의 actual을 보기 전, counterfactual 점수와 R로 예측 파일을 만들고 delta-lock에 커밋해 원격에 고정한 뒤 actual 점수를 산출했습니다.

실측 여유 대비 response는 두 절대 확률의 차이를 여유로 나눕니다. %p로 표시한 차이를 쓸 때는 먼저 100으로 나눠 0~1 단위로 되돌려야 합니다. 정규화 절대 오차는 예측·실측 여유 대비 response의 차이의 절댓값이며, 네 방법을 같은 가중치로 평균한 값이 아래 크기 검사입니다.

### IG · Integrated Gradients

잠금 전 등록 R 0.0712 · CI 없음

고정 예측 response
+6.03%p

실측 공통 response
−14.39%p

실측 95% CI [−18.29, −10.33]%p · 공통 k 5~29

counterfactual P 0.3374
예측 actual P 0.3977
실측 actual P 0.1934

여유 대비 response: 예측 0.0911 / 실측 −0.2172
정규화 절대 오차 0.3083 · 모두 무차원

### GB · Guided Backprop

잠금 전 등록 R 0.1121 · CI 없음

고정 예측 response
+12.80%p

실측 공통 response
−1.51%p

실측 95% CI [−2.49, −0.55]%p · 공통 k 5~29

counterfactual P 0.0348
예측 actual P 0.1628
실측 actual P 0.0197

여유 대비 response: 예측 0.1326 / 실측 −0.0156
정규화 절대 오차 0.1482 · 모두 무차원

### Sal · Saliency

잠금 전 등록 R 0.0661 · CI 없음

고정 예측 response
+5.68%p

실측 공통 response
−9.25%p

실측 95% CI [−14.59, −3.80]%p · 공통 k 5~29

counterfactual P 0.3383
예측 actual P 0.3951
실측 actual P 0.2458

여유 대비 response: 예측 0.0859 / 실측 −0.1399
정규화 절대 오차 0.2258 · 모두 무차원

### GC · Grad-CAM

잠금 전 등록 R 0.1511 · CI 없음

고정 예측 response
+14.11%p

실측 공통 response
−1.13%p

실측 95% CI [−1.97, −0.30]%p · 공통 k 5~29

counterfactual P 0.1799
예측 actual P 0.3210
실측 actual P 0.1686

여유 대비 response: 예측 0.1721 / 실측 −0.0137
정규화 절대 오차 0.1858 · 모두 무차원

## 고정 관계의 세 검사

(확인됨) 크기: 여유 대비 response 평균 절대 오차 0.217033, 기준 ≤0.1: 미충족.

순서: actual 절대 확률의 예측·실측 순서 일치도(Spearman) 0.8, 기준 ≥0.8: 충족. 정확히 경계에 있으므로 통과입니다. 이는 response 크기의 순서나 정답률 기반 ROAD method order가 아닙니다.

예측 actual P의 오름차순: GB · Guided Backprop < GC · Grad-CAM < Sal · Saliency < IG · Integrated Gradients.
실측 actual P의 오름차순: GB · Guided Backprop < GC · Grad-CAM < IG · Integrated Gradients < Sal · Saliency.

확률 기준 반전 예측은 1쌍, 실측은 0쌍입니다. 반전 쌍 일치: 미충족. 예측한 IG · Integrated Gradients / Sal · Saliency의 반전이 실측에서 나타나지 않았습니다. counterfactual P에서 IG가 Sal보다 작았지만 예측 actual P에서는 IG가 더 커질 것으로 봤고, 실측에서는 IG가 계속 작았습니다.

세 기준 전체: 미충족. random ranking은 무작위 중요도를 쓰는 기준선이며 고정 R 예측·오차 평균의 대상에서 제외합니다. 원문 metrics CSV에는 random의 확률·response·ROAD 점수가 포함되어 있습니다.

## GC의 두 response를 구분해야 하는 이유

(확인됨) exposure는 leaked part가 noise보다 큰 k를 뜻합니다. 공식 response는 설명 방법별 exposure인 k에서 평균하고, 위의 고정 예측 비교는 설명 방법 모두에 같은 summary range를 적용합니다. 따라서 두 값은 집계 대상이 다릅니다.

GC 공식 exposure 구간: k 5~24(20개), response −1.41%p, 95% CI [−2.46, −0.38]%p.

GC 공통 예측 비교 구간: k 5~29(25개), response −1.13%p, 95% CI [−1.97, −0.30]%p.

둘 다 유효한 집계입니다. GC 공식 response를 공통 구간의 예측 오차 계산에 넣지 않습니다. 나머지 세 방법은 공식 exposure 구간이 공통 구간과 같으므로 response와 CI도 같습니다. 공식 대조 조건의 구간은 아래에서 공식 JSON 그대로 사용합니다.

## 2. 공식 Step 9: 정답률 기반 반전

(확인됨) 설명 방법 사이의 점수 순서를 method order라 합니다. 공식 Step 9는 정답률 기반 ROAD 점수 차이의 counterfactual 95% CI가 0을 제외하는 order-certain pair만 반전 판정 대상으로 삼습니다. 설계한 6쌍 중 대상은 5쌍이며 공식 반전은 0쌍입니다.

IG · Integrated Gradients / Sal · Saliency: counterfactual ROAD 점수 차이 95% CI [−9.47, +9.40]%p. 0을 포함하므로 공식 반전 판정에서 제외했습니다.

확률 기준으로 IG–Sal 반전을 예측했지만 관측하지 못했다는 앞 절의 결과와, 이 쌍이 공식 정답률 반전 판정에서 제외된다는 사실은 별개입니다. order margin은 counterfactual의 순서 방향에 부호를 맞춘 actual 점수 차이입니다. 음수이면 반전 방향이며, CI가 0을 포함하면 actual 순서도 불확실합니다. GC–IG와 GC–Sal의 actual CI가 0을 포함하므로 ‘모든 순서가 확실하게 유지됐다’고 해석하지 않습니다.

### GC · Grad-CAM / GB · Guided Backprop

actual order margin +15.88 정답률 %p
95% CI [+12.94, +19.57]%p

### GC · Grad-CAM / IG · Integrated Gradients

actual order margin +2.24 정답률 %p
95% CI [−1.55, +7.57]%p

### GC · Grad-CAM / Sal · Saliency

actual order margin +7.60 정답률 %p
95% CI [−2.79, +18.48]%p

### GB · Guided Backprop / IG · Integrated Gradients

actual order margin +18.13 정답률 %p
95% CI [+12.52, +23.66]%p

### GB · Guided Backprop / Sal · Saliency

actual order margin +23.49 정답률 %p
95% CI [+10.56, +34.86]%p

## 공식 판정 5와 조건별 구간

(확인됨) 공식 판정(verdict)은 5번입니다. 판정 0~4의 어느 조건에도 일치하지 않아 기타 판정으로 남았습니다. gate는 통과했고 반전 대상 쌍 수는 등록 최소 5쌍을 충족했습니다.

등록된 판정 0~5와 이번 결과를 대조하기

판정 0 · 설계 미충족. summary range가 최소 8개보다 짧거나, gate 미달이거나, 순서가 확실한 쌍이 최소 5개보다 적은 경우입니다. 이번에는 k 25개·gate 충족·확실한 쌍 5개로 이 중단 조건에 해당하지 않습니다.

판정 1 · 반전과 원인 귀속. 등록된 Holm 보정 뒤 음의 order margin이 확정된 쌍이 있고 단조·placebo·negative control 조건을 모두 충족해야 합니다. 이번에는 확정 반전이 없고 단조·placebo 조건도 충족하지 못했습니다.

판정 2 · 반전. 원인 귀속 조건과 별개로 확정 반전이 한 쌍 이상이어야 합니다. 이번 확정 반전은 0쌍입니다.

판정 3 · 등록 경계 안의 response. 네 method 모두 response의 90% 구간 전체가 동등성 경계 ±3%p 안에 있어야 합니다. 이번에는 IG와 Sal이 벗어나 이 조건을 충족하지 못했습니다.

판정 4 · 양의 response, 대상 쌍 반전 없음. 앞선 반전 판정에 해당하지 않고 한 method 이상에서 Holm 보정 뒤 양의 response가 확정되어야 합니다. 이번 해당 method는 0개입니다.

판정 5 · 기타. 위 조건 어디에도 해당하지 않을 때 남는 판정입니다. 이번 결과가 여기에 해당하며, 원인이나 인과 효과가 없음을 입증한 판정은 아닙니다.

양의 response에 대한 Holm 보정은 4개 방법을 한 묶음으로 검사합니다. 보정 후 양의 response로 판정한 방법은 0개입니다. response가 없다고 보는 조건은 각 방법의 90% CI 전체가 동등성 경계(equivalence bound) ±0.03, 즉 ±3%p 안에 들어야 합니다. IG · Integrated Gradients, Sal · Saliency가 이 조건을 막습니다. GB·GC의 90% CI는 경계 안에 있지만 모든 방법에서 response가 없다고 판정할 수는 없습니다.

### 공식 exposure response와 동등성 구간

IG · Integrated Gradients: 공식 exposure response −14.39%p · 95% CI [−18.29, −10.33]%p · 동등성용 90% CI [−17.77, −10.92]%p

GB · Guided Backprop: 공식 exposure response −1.51%p · 95% CI [−2.49, −0.55]%p · 동등성용 90% CI [−2.36, −0.65]%p

Sal · Saliency: 공식 exposure response −9.25%p · 95% CI [−14.59, −3.80]%p · 동등성용 90% CI [−13.22, −5.41]%p

GC · Grad-CAM: 공식 exposure response −1.41%p · 95% CI [−2.46, −0.38]%p · 동등성용 90% CI [−2.33, −0.51]%p

단조 조건: 미충족. leaked part scale은 leaked part를 더하는 배수입니다. 0은 counterfactual, 1은 actual이며 0.5는 절반만 더합니다. 등록 방향은 scale이 커질수록 response가 커진다는 것입니다. scale 0.5 response와 scale 1−0.5 차이의 95% 하한이 모두 0보다 커야 하지만 아래 구간은 음수입니다.

IG · Integrated Gradients: scale 0.5 response 95% CI [−9.58, −6.08]%p
scale 1−0.5 response 차이 95% CI [−8.71, −4.25]%p

GB · Guided Backprop: scale 0.5 response 95% CI [−1.42, −0.37]%p
scale 1−0.5 response 차이 95% CI [−1.07, −0.18]%p

Sal · Saliency: scale 0.5 response 95% CI [−7.07, −2.13]%p
scale 1−0.5 response 차이 95% CI [−7.52, −1.70]%p

GC · Grad-CAM: scale 0.5 response 95% CI [−1.08, −0.06]%p
scale 1−0.5 response 차이 95% CI [−1.38, −0.23]%p

placebo 조건: 미충족. placebo leaked part는 다른 색에서 만들어 크기를 맞춘 성분으로, 학습한 shortcut 정보가 없도록 의도한 대조입니다. placebo response 90% CI가 ±3%p 안이고, scale 1−placebo 차이의 95% 하한이 0보다 커야 합니다. IG의 placebo 동등성 구간이 경계를 벗어나고, 네 차이 모두 양의 하한 조건을 만족하지 못합니다.

IG · Integrated Gradients: placebo response 90% CI [−6.01, −0.74]%p
scale 1−placebo response 차이 95% CI [−16.92, −6.17]%p

GB · Guided Backprop: placebo response 90% CI [−0.67, +0.17]%p
scale 1−placebo response 차이 95% CI [−2.19, −0.35]%p

Sal · Saliency: placebo response 90% CI [−1.97, +0.59]%p
scale 1−placebo response 차이 95% CI [−14.57, −3.48]%p

GC · Grad-CAM: placebo response 90% CI [−0.82, +2.35]%p
scale 1−placebo response 차이 95% CI [−4.82, +0.58]%p

negative control model 동등성: 충족. shortcut 없이 학습한 대조 모델에서 shortcut-first ranking(모델 없이 shortcut 칸부터 지움)과 random ranking의 scale 0.5·1 response 90% CI가 각각 ±3%p 안입니다. 이 조건을 충족한다는 것은 정확히 0이라는 뜻이 아닙니다.

actual-s0.5 · shortcut-first ranking: response 90% CI [−0.13, +0.02]%p

actual-s0.5 · random ranking: response 90% CI [+0.36, +0.82]%p

actual-s1 · shortcut-first ranking: response 90% CI [−0.17, +0.09]%p

actual-s1 · random ranking: response 90% CI [+0.64, +1.44]%p

## 3. 원본 결과 그림

![등록 R·공통 구간 response·정답률 기반 method order](figures/joint-report.png)

공통 summary range의 response입니다. GC 공식 exposure response와 구분합니다. R에는 CI가 없습니다.

## 해석의 범위

(해석) 양의 R만으로 이번 체커 조건에서 response의 부호와 크기를 예측하지 못했습니다. 절대 확률 순서의 Spearman 기준 통과가 크기·반전 예측의 실패를 상쇄하지는 않습니다. 어떤 다른 성분이 음의 response를 만드는지는 이 결과만으로 식별할 수 없습니다.

선행 17개 집계점에서 보정한 관계를 체커보드에 적용한 탐색 비교입니다. 확인적 일반화의 대상은 등록대로 단색 조건에 한정하며, 이번 결과를 확인적 성공으로 부르지 않습니다. 이번 2색과 9색은 팔레트 색 배열의 가로·세로 반복 주기(각각 2픽셀과 3픽셀)가 다르고 잠근 summary range도 다르므로, 두 조건의 차이를 색 개수만의 인과 효과로 해석하거나 조건을 합쳐 계수를 맞추지 않습니다. 두 조건은 같은 negative control checkpoint 네 개를 재사용하므로 독립적인 대조 모델 여덟 개로 세지 않습니다.

이 페이지는 완료된 A1 2색의 원래 설명 방법 세트만 다룹니다. CAM 계열 확장 B의 새 설명 방법, A2 배치 실험, 자연 특징에 관한 결론을 대신하지 않습니다.

## 원문 다운로드와 출처

- delta-lock: `9247c5b284630b1efd65dbaf2169f21a5d1ae179`
- Step 7 snapshot: `b968ee3fa7bd3527b41b61bae1202a63b66ce036`
- 완성 실행: `8262e00bebd02b117c40243d44840439f9f913b0`

- [official-gates.json](tables/official-gates.json) · SHA-256 `316d4323f68fa94484174e50d090aad9c16c576ac266c2cc261151e92284f432`
- [official-summary.json](tables/official-summary.json) · SHA-256 `f0fc7e79edabfd6a6702a8927134d2b3e9b9ce2d1241561efa0e9d7b51eea6c1`
- [official-verdict.json](tables/official-verdict.json) · SHA-256 `7338a828fa990e32eb4264887a0abbfcf62cab706053c8b84b7493f6b432c75e`
- [registered-settings.json](tables/registered-settings.json) · SHA-256 `d916f2e4dfa31cc28b2761f936f0e23c18dfc618bf5e3716799699b7f98c1d86`
- [report.json](tables/report.json) · SHA-256 `fec8107d7ace3fa8911b8918009833131f86a4299958444394be5ceacce723ed`
- [metrics.csv](tables/metrics.csv) · SHA-256 `25045b69302cce9dc63c021f221d812efb81babb18da002b8169f03d31c4ccd1`
- [order.csv](tables/order.csv) · SHA-256 `64a8554920119336b6b1c9520672aeb59bacf356cf7b6856ba319060f76b1662`
- [paired-means.csv](tables/paired-means.csv) · SHA-256 `5546fe372635bef84a1283d5180b98a8840d8c9b5b034c3a0e50ecc9abe2eebb`
- [predictions.csv](tables/predictions.csv) · SHA-256 `a132d8f7a6b5f018bf19ce0d15521f46a3bd5f17b14dfa7a8322f045f331c6bd`

[결과 그림 PNG](figures/joint-report.png) · [결과 그림 PDF](figures/joint-report.pdf)

공식 self-check: 100행, 최대 차이 6.66e-16, 허용 1e-09. 생성기가 실험을 재실행한 값이 아닙니다.

## 보관과 재현

(확인됨) 완성 실행 원문은 [source commit](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/8262e00bebd02b117c40243d44840439f9f913b0/out/cc-k2-block)에서 확인합니다.

[잠근 예측](tables/frozen-prediction.json)과 [잠금 기록](tables/lock.json)을 함께 보관합니다.
[보관 파일 SHA-256](tables/archive-provenance.json)은 그림과 표의 출처를 기록합니다.

저장소 루트에서 아래 명령을 실행합니다.
출력 경로는 보고서 폴더 밖으로 지정합니다.

```sh
PYTHONPATH=src .venv/bin/python reports/cc-k2-block/scripts/replot.py --output /tmp/cc-k2-block-replot
```

이 명령은 저장된 보조 집계 `tables/report.json`에서 그림을 다시 그립니다.
학습, 점수 산출, bootstrap, 공식 판정을 다시 실행하지 않습니다.
공식 값은 `out/cc-k2-block/analysis/summary.json`과 `verdict.json`을 읽어 보관 사본과 비교합니다.
원점수 재집계에는 git이 무시하는 parquet shard와 map 파일이 별도로 필요합니다.
그 경로는 `scripts/checker_cam_report.py`가 담당합니다.
해당 코드는 검증된 보고서 생성기 snapshot입니다.

## A1 조건 간 비교

![A1 2·4·9색 비교](figures/a1-comparison.png)

(확인됨) 이 그림은 A1 2색과 9색의 완료 결과 및 4색의 파일럿 중단을 함께 표시합니다.
4색에는 actual response와 CI가 없습니다.
[PDF](figures/a1-comparison.pdf), [method 표](tables/a1-methods.csv), [검사 표](tables/a1-checks.csv), [그림 입력](tables/a1-summary.json), [원래 출처](tables/a1-provenance.json)를 보관합니다.
위 재현 명령은 이 비교 그림도 저장된 입력에서 다시 그립니다.

(해석) 팔레트, 공간 반복 주기, summary range가 다른 조건 간 기술 비교입니다.
색 개수만의 인과 효과가 아닙니다.
독립적인 negative control 모델 여덟 개로 세지 않습니다.
원래 provenance의 4색 archive commit은 `fa035ca2602c0612381b6ed44ab9413bbdda8c87`입니다.
현재 4색 원문 보관 commit은 `309374db8d8dbdc31c4f26daba5243536a5278e2`입니다.
