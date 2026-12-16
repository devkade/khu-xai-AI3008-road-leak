# B3 layer3 조건의 ROAD 결과

(확인됨) 공식 판정은 **0행, 설계 미충족**입니다.
순서가 확실한 쌍 (order-certain pair)은 5쌍입니다.
등록된 최소 개수는 6쌍입니다.
Guided Grad-CAM L3–Integrated Gradients (IG)의 counterfactual ROAD 점수 차이 95% 구간이 [-0.09752380050505048, 0.17002304292929285]입니다.
이 구간이 0을 포함해서 한 쌍의 순서가 불확실합니다.
공식 이유는 `5 order-certain pairs, fewer than N=6`입니다.
이 판정은 효과가 없다는 뜻이 아닙니다.
공식적인 반전 성공을 확정한 판정도 아닙니다.

저장된 보조 분석에서 Grad-CAM L3–IG의 ROAD 순서 여유 (order margin)는 -0.19134848484848488입니다.
보조 95% 구간은 [-0.276158428030303, -0.11067736742424246]입니다.
이 쌍의 음의 margin과 공식 0행을 함께 보고합니다.
보조 기술 비교에서 고정 예측의 여유 대비 response 평균 절대 오차는 **0.30253367236803974**입니다.
크기 기준값 0.1을 넘었습니다.
예측·관측 actual 확률 순서의 Spearman은 1.0입니다.
확률 순서의 반전은 예측과 관측 모두 같은 2쌍입니다.
일반화 사전 등록 7절은 0행 실행의 공식 일반화 판정을 하지 않도록 정했습니다.
위 수치는 기술 비교이며 공식 일반화 성공·실패 판정이 아닙니다.

## 조건과 확인 방법

(확인됨) 주 질문은 ROAD가 설명 방법 (attribution method)을 올바르게 평가하는가입니다.
ROAD 점수는 지운 칸을 채운 뒤 정답을 맞힌 비율입니다.
낮을수록 해당 방법의 충실도가 높다고 평가합니다.
이 실행의 표시 이름은 **B3 L3**입니다.
실행 이름은 `cc-b3-layer3-alpha03`입니다.

데이터는 CIFAR-10입니다.
대상 class는 3번 고양이입니다.
모델은 `resnet18_cifar`입니다.
사진에 넣은 단서 (watermark)는 오른쪽 아래 12×12칸의 단색 자홍색입니다.
RGB는 [255, 0, 255]입니다.
주 조건은 alpha 0.3, pc=100%, noise 크기 sigma 0.01입니다.
pc는 대상 class의 학습 사진에 watermark를 넣은 비율입니다.
[등록 설정 사본](tables/prereg.yaml)에 전체 설정을 보관합니다.
[설정 원문](../../configs/prereg.yaml)과 같은 파일입니다.

watermark 의존 검사 (gate)를 주 조건 모델 12개와 watermark 없이 학습한 대조 모델 (negative control model) 4개가 모두 통과했습니다.
주 조건 gate의 기준은 0.8 이상입니다.
negative control model gate의 기준은 0.05 이하입니다.
주 조건 최소 모델 수 8개와 대조 모델 최소 수 3개를 충족했습니다.
통과 모델을 전부 사용했습니다.
[gate 원문](../../out/cc-b3-layer3-alpha03/models/gate.json)과 [checkpoint 원문](../../out/cc-b3-layer3-alpha03/models/checkpoints.json)에 모델별 값과 SHA-256이 있습니다.

판정용 네 ranking은 IG, Grad-CAM L3 (`grad_cam_layer3`), Guided Grad-CAM L3 (`guided_grad_cam`), block random L3 (`block_random_layer3`)입니다.
Grad-CAM의 대상 층은 `layer3`입니다.
block random L3와 무작위 칸 순서 (random ranking)는 대조용 ranking입니다.
random은 네 ranking의 고정 예측 오차나 Spearman 계산에 넣지 않습니다.
random의 R과 고정 예측은 등록되지 않았습니다.
random은 counterfactual과 actual 측정값이 모두 있는 대조용 ranking입니다.
조건별 비교 계획은 [checker/CAM 사전 등록](../../docs/checker-cam-prereg.md)에 있습니다.

## 같은 k 범위에서 본 response

(확인됨) 원사진 (clean image)과 watermark를 넣은 사진 (shortcut image)을 같은 사진 쌍 (image pair)으로 묶습니다.
지운 칸 (erased region)은 ranking 앞쪽 k%입니다.
NLI (noisy linear imputation)는 지우지 않은 이웃 값으로 지운 칸을 채우고 저장된 noise를 더하는 방식입니다.
clean image의 이웃 값으로 채운 경우는 counterfactual imputation입니다.
shortcut image의 이웃 값으로 채운 경우는 actual imputation입니다.
두 입력에서 지우지 않은 칸과 저장된 noise는 같습니다.
두 채움의 차이가 leaked part입니다.
scale 1은 actual imputation입니다.
response는 actual의 정답 class 확률에서 counterfactual의 확률을 뺀 값입니다.
정답률 차이와 구분합니다.

공통 범위 response (`common_window_response`)는 모든 ranking에 같은 33개 k를 적용합니다.
k는 5~30의 모든 정수와 35, 40, 45, 50, 60, 70, 80입니다.
주 조건 모델 12개, 공통 대상 class image pair 1,000개, noise seed 2·3을 사용합니다.
각 모델·image pair에서 k와 noise를 먼저 평균합니다.
그 뒤 모델과 image pair에 같은 가중치를 둡니다.

R은 지운 watermark 칸에서 leaked part가 원래 watermark 신호 방향으로 되돌려 놓은 몫 (restored share)의 등록 집계점입니다.
R에는 신뢰구간을 붙이지 않습니다.
R은 일부 watermark가 지워지고 지운 신호가 0이 아닌 경우만 집계합니다.
반면 counterfactual 확률은 공통 k·noise 전체에서 집계합니다.
두 평균의 대상이 다릅니다.
R 후보는 ranking마다 396,000개입니다.
실제 사용 수는 IG 393,493개, Grad-CAM L3 364,930개, Guided Grad-CAM L3 365,401개, block random L3 333,396개입니다.
[고정 예측 원문](tables/frozen-prediction.json)과 [공개 전 입력 검사 기록](tables/forecast-input-verification.json)에 남아 있습니다.
후자는 actual 결과를 열기 전의 기록입니다.
그 파일의 `actual_outcomes_for_this_run_opened=false`를 현재 실행의 미완료 표시로 읽지 않습니다.

아래 확률과 response는 0~1 단위입니다.
0.01의 차이는 1%p입니다.

| ranking | 등록 R | 공통 범위 response | 보조 95% 구간 |
|---|---:|---:|---:|
| block random L3 | 0.7578533030930659 | 0.0728109799673948 | [0.06034913605939639, 0.08591906535717755] |
| Grad-CAM L3 | 0.6447689440008721 | 0.06521126724631422 | [0.009883558917232495, 0.1224890331558149] |
| Guided Grad-CAM L3 | 0.5616648201964758 | 0.18931969767667833 | [0.1295878537216564, 0.2520568407583865] |
| IG | 0.785470214664123 | 0.5495875897296356 | [0.5185654325459482, 0.5773329766902796] |

네 ranking의 response는 모두 양수입니다.
random의 공통 범위 response는 0.14668375719696244입니다.
보조 95% 구간은 [0.13714227482639935, 0.15680395494990199]입니다.
이 값은 관측 보조 비교입니다.
[측정값 CSV](tables/metrics.csv), [짝지은 평균 CSV](tables/paired-means.csv), [보조 집계 JSON](tables/report.json)에 원래 소수를 보관합니다.

## 고정 예측과 관측의 기술 비교

(확인됨) 여유 (room)는 counterfactual에서 정답 class 확률이 1까지 올라갈 수 있는 양입니다.
여유 대비 response (response over room)는 response를 이 여유로 나눈 값입니다.
고정 관계는 R에 기울기 1.013을 적용하고 절편 0.019를 더합니다.
예측 response는 이 값에 여유를 곱한 값입니다.
예측 actual 확률은 counterfactual 확률에 예측 response를 더한 값입니다.
계수와 기준은 [일반화 사전 등록](../../docs/generalization-prereg.md)의 값을 유지했습니다.
[같은 등록의 7절](../../docs/generalization-prereg.md#7-순서와-중단-규칙)에 따라 0행인 이 실행의 공식 일반화 판정은 하지 않습니다.
아래 오차, 상관과 확률 반전은 저장값의 기술 비교입니다.
관측 결과에 다시 맞추지 않았습니다.
원래 prediction JSON의 `p_actual`은 **예측값**입니다.
관측 actual 확률은 저장된 actual 결과에서 따로 집계한 값입니다.

| ranking | 고정 counterfactual 확률 | 예측 actual 확률 | 관측 actual 확률 | 여유 대비 response 절대 오차 |
|---|---:|---:|---:|---:|
| block random L3 | 0.8620229933633033 | 0.9705702490129117 | 0.9348339733306982 | 0.25900167392607454 |
| Grad-CAM L3 | 0.5378135083914192 | 0.8484725933075519 | 0.6030247756377334 | 0.5310579649690083 |
| Guided Grad-CAM L3 | 0.266024793615397 | 0.6975775995395785 | 0.4553444912920753 | 0.3300290066209308 |
| IG | 0.24156661669002363 | 0.8594481321909974 | 0.7911542064196592 | 0.09004604395614535 |

네 오차를 같은 가중치로 평균하면 0.30253367236803974입니다.
이는 무차원 비율이며 확률 %p가 아닙니다.
네 ranking의 평균 오차는 기준값 0.1보다 큽니다.
IG의 개별 오차가 0.1보다 작다는 사실과 구분합니다.
[예측 비교 CSV](tables/predictions.csv)와 [고정 예측 원래 표시값 CSV](tables/frozen-values.csv)를 보관합니다.
표의 counterfactual 확률은 고정 예측 원문의 값입니다.
보조 집계 CSV의 IG 평균과 마지막 소수 자리에서 차이가 있습니다.
원래 파일의 값을 각각 유지했습니다.

Spearman 1.0은 예측 actual 확률과 관측 actual 확률의 ranking 간 순서를 비교한 값입니다.
response의 순서를 비교한 값이 아닙니다.
두 actual 확률의 오름차순은 Guided Grad-CAM L3, Grad-CAM L3, IG, block random L3입니다.
고정 counterfactual 확률의 오름차순은 IG, Guided Grad-CAM L3, Grad-CAM L3, block random L3입니다.
예측과 관측에서 확률 순서가 바뀐 쌍은 Grad-CAM L3–IG와 Guided Grad-CAM L3–IG입니다.
기술 비교에서 Spearman은 기준값 0.8 이상이고 두 확률 반전 쌍도 일치합니다.
평균 크기 오차는 기준값 0.1을 넘습니다.
이 값을 공식 일반화 통과·실패로 판정하지 않습니다.
이 확률 순서 비교는 ROAD 정답률에 대한 공식 반전 판정과도 다릅니다.

## ROAD 순서와 공식 0행

(확인됨) ranking은 픽셀을 지우는 순서입니다.
방법 사이의 점수 순서 (method order)와 구분합니다.
ROADcf와 ROADact는 각각 counterfactual과 actual에서 정답 여부를 공통 k 범위에 걸쳐 평균한 ROAD 점수입니다.
정답 class 확률이 아닙니다.

| ranking | ROADcf | ROADact |
|---|---:|---:|
| block random L3 | 0.8755934343434343 | 0.9447222222222221 |
| Grad-CAM L3 | 0.5546729797979798 | 0.6258535353535354 |
| Guided Grad-CAM L3 | 0.2722689393939394 | 0.476030303030303 |
| IG | 0.24760479797979795 | 0.8172020202020202 |

순서 여유 (order margin)는 counterfactual의 점수 순서 방향에 맞춰 부호를 정한 actual의 ROAD 점수 차이입니다.
Grad-CAM L3에서 IG를 뺀 counterfactual 점수 차이는 0.30706818181818185입니다.
보조 95% 구간은 [0.18732660984848487, 0.4219134469696968]입니다.
같은 쌍의 actual 차이와 margin은 -0.19134848484848488입니다.
보조 95% 구간은 [-0.276158428030303, -0.11067736742424246]입니다.
[공통 범위 order CSV](tables/order.csv)의 `judgment=reversal`은 이 쌍에 대한 보조 기술입니다.

![B3 L3의 등록 R, 공통 범위 response와 Grad-CAM L3–IG ROAD order margin](figures/joint-report.png)

왼쪽은 네 ranking의 등록 R과 공통 범위 response입니다.
오른쪽은 Grad-CAM L3–IG ROAD order margin입니다.
세로 구간은 정답 class 확률 차이입니다.
가로 구간은 정답률 차이입니다.
저장된 보조 구간은 5,000회 bootstrap, seed 0의 95% 백분위 구간입니다.
모델 축과 image pair 축을 독립으로 재표집했습니다.
같은 draw에서 ranking 간 짝지음을 공유했습니다.
k와 noise를 독립 표본으로 세지 않았습니다.
보조 구간에는 다중 비교 보정을 적용하지 않았습니다.
공식 Holm 보정 결과를 대신하지 않습니다.
[PDF 원본](figures/joint-report.pdf)도 보관합니다.

공식 [verdict JSON](tables/official-verdict.json)은 `status=judged`, `row=0`입니다.
[공식 쌍 목록](tables/order-pairs.json)에서 Guided Grad-CAM L3–IG만 불확실합니다.
이 쌍은 counterfactual ROAD 점수 차이의 95% 구간이 0을 포함합니다.
확률 순서에서 관측한 이 쌍의 반전을 공식 ROAD 반전 대상에 넣지 않습니다.
최소 쌍 수 6을 5로 낮추지 않았습니다.

공식 JSON의 `positive_responses_after_holm`에는 네 ranking이 모두 들어 있습니다.
`reversed_pairs`에는 `grad_cam_layer3|integrated_gradients`가 들어 있습니다.
해당 공식 margin의 95% 구간은 [-0.276158428030303, -0.11067736742424245]이고 p는 0.0001999600079984003입니다.
이 입력 기록이 있어도 판정표는 최소 쌍 수에서 0행을 냅니다.
따라서 이 실행을 성공한 공식 반전 실행으로 세지 않습니다.

공식 response는 exposure인 k만 사용합니다.
exposure는 leaked part의 크기를 noise 기준 크기로 나눈 비율을 평균해 1.0 이상인 k입니다.
이번에는 판정용 네 ranking 모두 공통 33개 k 전체가 exposure입니다.
따라서 두 response의 k 범위가 같습니다.
하지만 공통 범위 보조 구간과 공식 response는 서로 다른 산출물입니다.
원래 소수와 마지막 자리의 작은 차이도 그대로 보관했습니다.
negative control의 `shortcut_first` 공식 response는 k 5~14의 10개 값만 사용합니다.
대조군에도 무조건 공통 33개 k를 적용했다고 쓰지 않습니다.
[공식 summary JSON](tables/official-summary.json)의 `exposure_ks`가 기준입니다.

공식 양의 response 조건은 95% 하한이 0보다 크고 네 ranking에 대한 Holm 보정을 통과하는 것입니다.
반전 조건은 margin의 95% 상한이 0보다 작고 판정 대상 쌍의 Holm 보정을 통과하는 것입니다.
동등성 경계 (equivalence bound)는 ±0.03입니다.
평탄 조건은 response의 90% 구간 전체가 이 안에 들어오는 것입니다.
등록된 방향은 leaked part scale이 커질수록 response가 커지는 것입니다.

공식 원인 귀속 조건 세 개도 모두 미충족입니다.
[Step 8 기록](../../out/cc-b3-layer3-alpha03/provenance/step8.json)의 `condition_failures`를 따릅니다.

- 단조 조건은 Grad-CAM L3의 scale 0.5 response에서 막혔습니다. 95% 구간은 [-0.010903363247297503, 0.045503598120631025]입니다. scale 1에서 0.5를 뺀 차이의 양의 구간만으로 이 조건을 통과하지 않습니다.
- placebo 평탄 조건은 IG와 Grad-CAM L3에서 막혔습니다. IG placebo response의 90% 구간은 [-0.12029427617847302, -0.08021921961894887]입니다. Grad-CAM L3는 [0.018921906529635404, 0.06238620871425415]입니다. 둘 다 ±0.03 안에 들지 않습니다. Grad-CAM L3의 scale 1에서 placebo를 뺀 차이의 95% 구간도 [-0.05086095982542783, 0.10334881740353338]로 0을 포함합니다.
- negative control model 평탄 조건은 random의 scale 1 response에서 막혔습니다. 90% 구간은 [0.014867718094094984, 0.031165561335485342]입니다. 상한이 0.03을 넘습니다.

placebo는 다른 색의 leaked part로 shortcut 정보의 원인 귀속을 확인하는 대조입니다.
원래 response와 조건 구간은 [공식 response·조건 CSV](tables/official-response-intervals.csv)에 보관합니다.
이 조건 미충족을 공식 0행의 실제 이유와 바꾸지 않습니다.

크기 맞춤 기록도 보관합니다.
`size_matching`의 `ratio_min`은 0.41805899274176406, `ratio_max`는 2.2958705727538624, `max_residual`은 1.2958705727538624입니다.
[잠긴 구현](../../src/roadleak/steps/step7/imputations.py#L141)은 실제 leaked part의 norm을 원래 placebo 성분의 norm으로 나눠 ratio를 얻습니다.
이 ratio를 placebo 성분에 곱합니다.
`max_residual`은 ratio가 1에서 벗어난 정도의 최댓값입니다.
크기를 맞춘 뒤의 norm 오차가 아닙니다.

![공식 Step 8 leaked-part scale 그림 원본](figures/official-leaked-part-scales.png)

이 PNG는 raw artifact mirror의 공식 Step 8 그림을 그대로 보관한 것입니다.
공식 summary의 `figure_sha256`은 `5967a4b2bf6b600cd474c77b140b489b4c99d2cc28928dcace13f030a1706b90`입니다.
공통 범위 보조 그림과 구분합니다.
공식 그림을 다시 그리지 않았습니다.
원래 PNG의 아래쪽 긴 order 주석은 서로 겹칩니다.
그림의 바이트는 유지하고 공식 actual margin을 아래 표에 옮겼습니다.
구간은 공식 summary의 원래 95% 구간입니다.
이 표의 다섯 쌍은 counterfactual 순서가 확실한 쌍입니다.
Guided Grad-CAM L3–IG는 불확실해서 이 margin 판정 대상에서 제외합니다.

| 쌍 | 공식 actual margin | 공식 95% 구간 |
|---|---:|---:|
| block random L3–Grad-CAM L3 | 0.31886868686868686 | [0.22523759469696972, 0.4098537878787879] |
| block random L3–Guided Grad-CAM L3 | 0.46869191919191916 | [0.33202651515151516, 0.5863241792929293] |
| block random L3–IG | 0.127520202020202 | [0.09518708964646465, 0.16110435606060605] |
| Grad-CAM L3–Guided Grad-CAM L3 | 0.14982323232323233 | [0.085404577020202, 0.21200056818181812] |
| Grad-CAM L3–IG | -0.19134848484848488 | [-0.276158428030303, -0.11067736742424245] |

## 출처와 저장값 재현

(확인됨) 원래 실행 branch는 `run/cc-b3-layer3-alpha03`입니다.
완성 원문 커밋은 `2d9afaade846653e3fa1b88526efb10c48f3f23c`입니다.
Slurm job은 229119입니다.
Step 7은 2026-12-16T08:24:50+00:00부터 2026-12-16T12:02:19+00:00까지 실행됐습니다.
원래 raw actual shard는 480개이고 총 18,720,000행입니다.
Step 8의 `n_measurement_rows_in_summary_range=21120000`는 summary 범위의 분석용 측정행 수입니다.
이를 raw actual 행 수라고 부르지 않습니다.
Step 7 self-check는 **100개 직접 채움 비교**입니다.
최대 차이는 8.881784197001252e-16, 허용 오차는 1e-09입니다.
self-check가 raw actual 18,720,000행 전부를 직접 비교했다는 뜻은 아닙니다.

| 등록 지점 | 태그 | 커밋 |
|---|---|---|
| 첫 등록 | `runs/cc-b3-layer3-alpha03/prereg-v1` | `dca8a86bce1fb751d6c9423ae84b7bf0e002f835` |
| 파일럿 뒤 등록 | `runs/cc-b3-layer3-alpha03/prereg-v2` | `c5e3c9f04496eaa5bc11870ba2af77125516bed2` |
| actual 공개 전 잠금 | `runs/cc-b3-layer3-alpha03/delta-lock` | `b007261ff23d905e6e46f1e2b354573b65a1be19` |

잠긴 코드의 git 객체 해시는 다음과 같습니다.
[잠금 원문 사본](tables/lock.json)에 같은 값이 있습니다.

| 잠긴 경로 | git 객체 해시 |
|---|---|
| `run_step7.py` | `475deb3e1b9c9d336eb5b2d07e584881d223c869` |
| `src/roadleak/imputation` | `b0413d7560ec408e309434d31880c13e60e99edf` |
| `src/roadleak/scoring` | `18bbd52f516f644a0eddb5dad32abeb646f3cbc9` |
| `src/roadleak/stats.py` | `25146aa83f199066456fa626aa0d216fab72361b` |
| `src/roadleak/steps/step7` | `d9a9a085955f2f1b65b52121c73a4a56e0988ffe` |
| `src/roadleak/steps/step7_run.py` | `b6db1c5fd8d4842221976c164c731e8571dccd16` |
| `src/roadleak/steps/step8_shapes.py` | `d4067ec5f265ddb639cac8c79359a02a525ddd65` |
| `src/roadleak/steps/step9_verdict.py` | `0faa344d5f99cd250d0bb5fe7624aff82f3c2295` |
| `src/roadleak/types.py` | `db516709c4906d9218d2d8455b194e3d11c1f74a` |

counterfactual manifest SHA-256은 `6dd65b38ecdf480dd073400098d036545ea9613a1d73b3dc9014a011a9efac41`입니다.
actual manifest SHA-256은 `400be96bf62639b03581c9c36c1b63d471eccfcbef95ff31fb8d128475e6177c`입니다.
고정 prediction SHA-256은 `b4ccc2be5991aab8777958a12554c1533d2d9a15f6929393181da2a0f07c6b58`입니다.
[출처 기록](tables/source-provenance.json)에 원문 경로, 모델 출처, 실행 환경, Step 7~9 기록과 보조 생성기의 정확한 SHA-256을 보관합니다.
[보관 파일 SHA-256](tables/bundle-sha256.json)은 README와 replay script도 포함합니다.
체크섬 manifest 자체는 자기 해시 목록에서 제외합니다.

이 checkout의 루트에서 다음 명령을 실행합니다.
다른 기기에서는 [저장소 설치 안내](../../README.md)에 따라 Python 의존성을 설치합니다.
그 기기의 가상 환경 Python을 `REPORT_PYTHON`으로 지정합니다.
아래 `REPORT_PYTHON`은 현재 기기의 구체적인 실행 경로입니다.
출력은 보존 보고서와 native `out/` 밖에 둡니다.

```sh
cd '/Users/devkade/src/github.com/devkade/khu-xai-wt/checker-cam/.re0/pub-cc-b3-layer3-alpha03' && \
REPORT_PYTHON='/Users/devkade/src/github.com/devkade/khu-xai-wt/checker-cam/.venv/bin/python' && \
PYTHONPATH=src "$REPORT_PYTHON" 'reports/cc-b3-layer3-alpha03/scripts/replay.py' --output '/tmp/cc-b3-layer3-alpha03-replay'
```

이 명령은 저장된 `report.json`에서 보조 PNG·PDF와 CSV 네 개를 다시 만듭니다.
보관 파일의 SHA-256과 native 원문의 바이트 일치를 확인합니다.
다시 만든 CSV를 보관 CSV와 바이트 단위로 비교합니다.
공식 PNG는 summary의 SHA-256과 비교합니다.
원래 보조 PNG·PDF도 그대로 보관합니다.
새 그림의 렌더링은 matplotlib와 글꼴 버전에 따라 달라질 수 있습니다.
`scripts/checker_cam_report.py`는 common report checkout 생성기의 원본 사본입니다.
replay는 저장값 직렬화와 그리기 함수만 호출합니다.
모델 추론, NLI, 새 bootstrap, 관계 맞춤, 공식 판정 재계산을 하지 않습니다.
[HTML 결과](results.html)는 공식 0행과 보조 비교를 구분하고 저장된 그림을 포함합니다.
HTML에서 내려받는 JSON은 모델과 image pair별 표를 제외한 보조 집계와 공식 판정 원문입니다.
위 replay를 실행한 다음 같은 checkout 루트에서 HTML도 재생성합니다.

```sh
PYTHONPATH=src "$REPORT_PYTHON" reports/cc-b3-layer3-alpha03/scripts/render_cam.py \
  --report /tmp/cc-b3-layer3-alpha03-replay/report.json \
  --verdict reports/cc-b3-layer3-alpha03/tables/official-verdict.json \
  --output /tmp/cc-b3-layer3-alpha03-replay/results.html
```

원점수와 구간의 재추정에는 git이 무시하는 actual·counterfactual parquet shard와 manifest가 필요합니다.
원입력 검증에는 map 배열, 모델 checkpoint, CIFAR-10 image pair와 dataset manifest도 필요합니다.
서로 다른 제공자의 독립 검토는 완료되지 않았습니다.

(해석) 이 비교는 기존 IG 기준과 `ext-alpha03`의 모델을 재사용합니다.
모델 원문 출처 커밋은 `7d9472c5b4a2e4a0c7bc7d415d73fa69bd367ae6`입니다.
같은 IG·모델을 공유하는 비교를 독립 외부 검증으로 세지 않습니다.
Guided Grad-CAM과 Grad-CAM이 지우는 칸도 정확히 같다고 전제하지 않습니다.
이 layer3 비교만으로 해상도나 학습 성분 하나의 인과 효과를 식별하지 않습니다.
주장은 등록된 CIFAR-10, alpha 0.3, pc=100% 조건과 포함된 모델·image pair에 한정합니다.
다른 층, 자연 특징이나 다른 조건 전체로 일반화하지 않습니다.
