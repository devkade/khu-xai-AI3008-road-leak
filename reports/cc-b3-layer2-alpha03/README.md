# B3 layer2 조건의 ROAD 결과

(확인됨) 공식 판정은 **0행, 설계 미충족**입니다.
본 모델의 CF ROAD 순서가 확실한 쌍 5개가 등록 최소 N=6보다 적습니다.
Guided Grad-CAM L2–Integrated Gradients (IG)의 counterfactual ROAD 점수 차이 95% 구간은 [-0.07841489583333333, 0.06405493055555533]입니다.
이 구간이 0을 포함해서 한 쌍의 순서가 불확실합니다.
공식 이유는 `5 order-certain pairs, fewer than N=6`입니다.
이 판정은 효과가 없다는 뜻이 아닙니다.
공식적인 반전 성공을 확정한 판정도 아닙니다.

기록된 보조 분석에서 actual 확률의 고정 예측 비교는 크기 오차·확률 순서·확률 반전 쌍의 보조 세 기준을 모두 충족했습니다.
크기 오차는 **0.06369416164247718**로 기준 0.10 이하입니다.
확률 순서 Spearman은 **1.0**이고, 확률 반전은 예측과 관측 모두 0쌍입니다.
그러나 이 실행은 [일반화 사전 등록 7절](../../docs/generalization-prereg.md)에 따라 공식 일반화 판정에서 제외합니다.
따라서 이 보조 비교를 공식 일반화 성공으로 부르지 않습니다.
세 기준의 평균 오차 기준은 네 방법의 평균이며, Guided Grad-CAM L2 한 방법의 개별 오차는 0.144965로 기준 0.10을 넘습니다.

## 조건과 확인 방법

(확인됨) 주 질문은 ROAD가 설명 방법 (attribution method)을 올바르게 평가하는가입니다.
ROAD 점수는 지운 칸을 채운 뒤 정답을 맞힌 비율입니다.
낮을수록 해당 방법의 충실도가 높다고 평가합니다.
이 실행의 표시 이름은 **B3 L2**입니다.
실행 이름은 `cc-b3-layer2-alpha03`입니다.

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
[gate 원문](../../out/cc-b3-layer2-alpha03/models/gate.json)과 [checkpoint 원문](../../out/cc-b3-layer2-alpha03/models/checkpoints.json)에 모델별 값과 SHA-256이 있습니다.

판정용 네 ranking은 IG, Grad-CAM L2 (`grad_cam_layer2`), Guided Grad-CAM L2 (`guided_grad_cam`), block random L2 (`block_random_layer2`)입니다.
Grad-CAM의 대상 층은 `layer2`입니다.
block random L2와 무작위 칸 순서 (random ranking)는 대조용 ranking입니다.
random은 CF와 actual을 모두 측정한 대조용 ranking입니다.
random은 네 ranking의 고정 예측 오차나 Spearman 계산에 넣지 않습니다.
random의 R과 고정 예측은 등록되지 않았습니다.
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

공통 범위 response (`common_window_response`)는 모든 ranking에 같은 30개 k를 적용합니다.
k는 5~30의 모든 정수와 35, 40, 45, 50입니다.
주 조건 모델 12개, 공통 대상 class image pair 1,000개, noise seed 2·3을 사용합니다.
각 모델·image pair에서 k와 noise를 먼저 평균합니다.
그 뒤 모델과 image pair에 같은 가중치를 둡니다.

R은 지운 watermark 칸에서 leaked part가 원래 watermark 신호 방향으로 되돌려 놓은 몫 (restored share)의 등록 집계점입니다.
R에는 신뢰구간을 붙이지 않습니다.
R은 일부 watermark가 지워지고 지운 신호가 0이 아닌 경우만 집계합니다.
반면 counterfactual 확률은 공통 k·noise 전체에서 집계합니다.
두 평균의 대상이 다릅니다.
R 후보는 ranking마다 360,000개입니다.
실제 사용 수는 IG 359,966개, Grad-CAM L2 349,830개, Guided Grad-CAM L2 340,790개, block random L2 356,052개입니다.
[고정 예측 원문](tables/frozen-prediction.json)과 [공개 전 입력 검사 기록](tables/forecast-input-verification.json)에 남아 있습니다.
후자는 actual 결과를 열기 전의 기록입니다.
그 파일의 `actual_outcomes_for_this_run_opened=false`를 현재 실행의 미완료 표시로 읽지 않습니다.

아래 확률과 response는 0~1 단위입니다.
0.01의 차이는 1%p입니다.

| ranking | 등록 R | 공통 범위 response | 보조 95% 구간 |
|---|---:|---:|---:|
| block random L2 | 0.871794139721861 | 0.05201378701852919 | [0.04366294651272791, 0.06088668305471022] |
| Grad-CAM L2 | 0.6035905596930139 | 0.43082395623288705 | [0.3849443483137372, 0.4835002558806821] |
| Guided Grad-CAM L2 | 0.5712112451856906 | 0.4028207077783089 | [0.3337343270479522, 0.47282248839402335] |
| IG | 0.804360073807282 | 0.5865259781509508 | [0.5572287444358077, 0.612741348277106] |

네 ranking의 response는 모두 양수입니다.
random의 공통 범위 response는 0.07576744065773343입니다.
보조 95% 구간은 [0.06638601973765934, 0.08573088751794575]입니다.
이 값은 관측 보조 비교입니다.
[측정값 CSV](tables/metrics.csv), [짝지은 평균 CSV](tables/paired-means.csv), [보조 집계 JSON](tables/report.json)에 원래 소수를 보관합니다.

## 고정 예측의 크기와 확률 순서

(확인됨) 여유 (room)는 counterfactual에서 정답 class 확률이 1까지 올라갈 수 있는 양입니다.
여유 대비 response (response over room)는 response를 이 여유로 나눈 값입니다.
고정 관계는 R에 기울기 1.013을 적용하고 절편 0.019를 더합니다.
예측 response는 이 값에 여유를 곱한 값입니다.
예측 actual 확률은 counterfactual 확률에 예측 response를 더한 값입니다.
계수와 기준은 [일반화 사전 등록](../../docs/generalization-prereg.md)의 값을 유지했습니다.
관측 결과에 다시 맞추지 않았습니다.
원래 prediction JSON의 `p_actual`은 **예측값**입니다.
관측 actual 확률은 저장된 actual 결과에서 따로 집계한 값입니다.

| ranking | 고정 counterfactual 확률 | 예측 actual 확률 | 관측 actual 확률 | 여유 대비 response 절대 오차 |
|---|---:|---:|---:|---:|
| block random L2 | 0.9436611359871488 | 0.9944859724776883 | 0.9956749230056782 | 0.021103558774607012 |
| Grad-CAM L2 | 0.25325653867781056 | 0.7240314231584561 | 0.6840804949106974 | 0.05350020497939323 |
| Guided Grad-CAM L2 | 0.11012726319529285 | 0.6419481283242084 | 0.5129479709736018 | 0.14496472587059073 |
| IG | 0.26556515951500237 | 0.8779492347958584 | 0.8520911376659531 | 0.03520815694531776 |

네 오차를 같은 가중치로 평균하면 0.06369416164247718입니다.
이는 무차원 비율이며 확률 %p가 아닙니다.
평균 크기 기준 0.1 이하를 충족합니다.
개별 Guided Grad-CAM L2의 오차가 0.1보다 커도 등록된 평균 절대 오차 기준은 충족합니다.
[예측 비교 CSV](tables/predictions.csv)와 [고정 예측 원래 표시값 CSV](tables/frozen-values.csv)를 보관합니다.
표의 counterfactual 확률은 고정 예측 원문의 값입니다.

Spearman 1.0은 예측 actual 확률과 관측 actual 확률의 ranking 간 순서를 비교한 값입니다.
response의 순서를 비교한 값이 아닙니다.
두 actual 확률의 오름차순은 Guided Grad-CAM L2, Grad-CAM L2, IG, block random L2입니다.
고정 counterfactual 확률의 오름차순은 Guided Grad-CAM L2, Grad-CAM L2, IG, block random L2입니다.
예측과 관측 모두 확률 순서가 바뀐 쌍은 없습니다.
순서 기준 0.8 이상과 반전 일치 기준을 충족했습니다.
크기 기준을 포함한 세 기준 전체를 보조 비교에서는 충족했습니다.
하지만 이 보조 비교는 공식 일반화 성공·실패 판정이 아닙니다.

## ROAD 순서와 공식 0행

(확인됨) ranking은 픽셀을 지우는 순서입니다.
방법 사이의 점수 순서 (method order)와 구분합니다.
ROADcf와 ROADact는 각각 counterfactual과 actual에서 정답 여부를 공통 k 범위에 걸쳐 평균한 ROAD 점수입니다.
정답 class 확률이 아닙니다.

| ranking | ROADcf | ROADact |
|---|---:|---:|
| block random L2 | 0.9582541666666666 | 0.9982305555555555 |
| Grad-CAM L2 | 0.25799444444444447 | 0.7133597222222221 |
| Guided Grad-CAM L2 | 0.10651250000000001 | 0.5410611111111111 |
| IG | 0.2723333333333333 | 0.8802458333333334 |

보조 순서 비교에서 Grad-CAM L2에서 IG를 뺀 CF ROAD 점수 차이는 -0.01433888888888889입니다.
95% 구간은 [-0.07841489583333333, 0.06405493055555533]입니다.
이 구간이 0을 포함하므로 CF 순서가 불확실합니다.
같은 쌍의 actual 차이는 -0.1668861111111111이고 95% 구간은 [-0.2250853125, -0.1097803819444445]입니다.
그러나 CF 순서가 불확실하므로 [공통 범위 order CSV](tables/order.csv)는 보조 order margin이나 reversal 판정을 내지 않습니다.
이 actual 차이의 음의 구간을 공식 ROAD 반전 판정으로 바꾸지 않습니다.

![B3 L2의 등록 R, 공통 범위 response와 GC–IG ROAD 순서 비교](figures/joint-report.png)

왼쪽은 네 ranking의 등록 R과 공통 범위 response입니다.
오른쪽은 GC L2–IG의 CF 순서가 불확실해 순서 여유를 표시하지 않습니다.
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
[공식 쌍 목록](tables/order-pairs.json)에서 Grad-CAM L2–IG만 불확실합니다.
이 쌍의 CF ROAD 점수 차이 구간이 0을 포함합니다.
최소 쌍 수 6을 5로 낮추지 않았습니다.
공식 `positive_responses_after_holm`에는 네 ranking이 모두 들어 있습니다.
공식 `reversed_pairs`는 비어 있습니다.
판정표는 최소 쌍 수에서 0행을 냅니다.
따라서 이 실행을 성공한 공식 반전 실행으로 세지 않습니다.

공식 response는 exposure인 k만 사용합니다.
exposure는 leaked part의 크기를 noise 기준 크기로 나눈 비율을 평균해 1.0 이상인 k입니다.
이번에는 판정용 네 ranking 모두 공통 30개 k 전체가 exposure입니다.
음성 대조군 negative control의 `shortcut_first` 공식 response는 k 5–14의 10개 값만 사용합니다.
[공식 summary JSON](tables/official-summary.json)의 `exposure_ks`가 기준입니다.

공식 양의 response 조건은 95% 하한이 0보다 크고 네 ranking에 대한 Holm 보정을 통과하는 것입니다.
반전 조건은 margin의 95% 상한이 0보다 작고 판정 대상 쌍의 Holm 보정을 통과하는 것입니다.
동등성 경계 (equivalence bound)는 ±0.03입니다.
평탄 조건은 response의 90% 구간 전체가 이 안에 들어오는 것입니다.
등록된 방향은 leaked part scale이 커질수록 response가 커지는 것입니다.

Step 8 기록에서 원인 귀속 조건 세 개를 확인했습니다.
단조 조건과 negative control 평탄 조건은 통과했고, placebo 평탄 조건은 실패했습니다.
placebo 평탄 조건은 IG, Grad-CAM L2, Guided Grad-CAM L2, block random L2 모두에서 실패했습니다.
Placebo response의 90% 구간은 IG [-0.13218523390667986, -0.0881611648594947], Grad-CAM L2 [-0.07927139543157963, -0.04135718395597406], Guided Grad-CAM L2 [-0.05074949869600122, -0.018699249665447972], block random L2 [-0.06823131543213565, -0.04462458589385615]입니다.
모두 ±0.03 안에 들지 않습니다.
이 조건 미충족을 공식 0행의 실제 이유인 최소 쌍 수 부족과 바꾸지 않습니다.
원래 response와 조건 구간은 [공식 response·조건 CSV](tables/official-response-intervals.csv)에 보관합니다.

크기 맞춤 기록도 보관합니다.
`size_matching`의 `ratio_min`은 0.41805899274176417, `ratio_max`는 2.2918210953944453, `max_residual`은 1.2918210953944453입니다.
[잠긴 구현](../../src/roadleak/steps/step7/imputations.py#L141)은 실제 leaked part의 norm을 원래 placebo 성분의 norm으로 나눠 ratio를 얻습니다.
이 ratio를 placebo 성분에 곱합니다.
`max_residual`은 ratio가 1에서 벗어난 정도의 최댓값입니다.
크기를 맞춘 뒤의 norm 오차가 아닙니다.

![공식 Step 8 leaked-part scale 그림 원본](figures/official-leaked-part-scales.png)

이 PNG는 raw artifact mirror의 공식 Step 8 그림을 그대로 보관한 것입니다.
공식 summary의 `figure_sha256`은 `20b488fc055582c188bf97d6f1c63ec60071bab8dae0bde0984053881e038300`입니다.
원본 PNG의 아래쪽 긴 method order 주석은 서로 겹칩니다.
그림의 바이트는 유지하고 공식 actual 값은 이 문서의 표와 JSON에서 읽습니다.
공식 그림을 다시 그리지 않았습니다.

## 출처와 저장값 재현

(확인됨) 원래 실행 branch는 `run/cc-b3-layer2-alpha03`입니다.
완성 원문 커밋은 `869745cd027450e48e25f27e1429bf67dda5482e`입니다.
Slurm job은 229124입니다.
Step 7은 2026-12-16T13:26:42+00:00부터 2026-12-16T15:06:10+00:00까지 실행됐습니다.
Step 8은 같은 날 15:06:15+00:00부터 15:08:15+00:00까지, Step 9는 15:08:19+00:00에 실행됐습니다.
원래 raw actual shard는 480개이고 총 18,720,000행입니다.
Step 8의 `n_measurement_rows_in_summary_range=19200000`는 summary 범위의 분석용 측정행 수입니다.
이를 raw actual 행 수라고 부르지 않습니다.
Step 7 self-check는 **100개 직접 채움 비교**입니다.
최대 차이는 8.881784197001252e-16, 허용 오차는 1e-09입니다.
self-check가 raw actual 18,720,000행 전부를 직접 비교했다는 뜻은 아닙니다.

| 등록 지점 | 태그 | 커밋 |
|---|---|---|
| 첫 등록 | `runs/cc-b3-layer2-alpha03/prereg-v1` | `b1f838d188ba6293f2e9345c036b10f68a229001` |
| 파일럿 뒤 등록 | `runs/cc-b3-layer2-alpha03/prereg-v2` | `83cbd3ab982080002a7f0e7d619f4686fad2cd4c` |
| actual 공개 전 잠금 | `runs/cc-b3-layer2-alpha03/delta-lock` | `463c16d36f7be06f4218285776b7d9bf8d700047` |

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

counterfactual manifest SHA-256은 `ac9cc621ef651e0585439d9e29cce94b5a7bd8d742c96ea313d5c62a8645083c`입니다.
actual manifest SHA-256은 `2f4c663ed648a11d2d19bcc3c008f93c6d86099ac29e7807bc763806f885b887`입니다.
고정 prediction SHA-256은 `90c8c8de4c80258cc9723e4f169a3b9233a55c12210b4170b6660ea14f5055cd`입니다.
[출처 기록](tables/source-provenance.json)에 원문 경로, 모델 출처, 실행 환경, Step 7~9 기록과 보조 생성기의 정확한 SHA-256을 보관합니다.
[보관 파일 SHA-256](tables/bundle-sha256.json)은 README와 replay script도 포함합니다.
체크섬 manifest 자체는 자기 해시 목록에서 제외합니다.

[HTML 결과](results.html)는 공식 0행과 보조 비교를 구분하고 저장된 그림을 포함합니다.
HTML에서 내려받는 JSON은 모델과 image pair별 표를 제외한 보조 집계와 공식 판정 원문입니다.

이 checkout의 루트에서 다음 명령을 실행합니다.
다른 기기에서는 [저장소 설치 안내](../../README.md)에 따라 Python 의존성을 설치합니다.
그 기기의 가상 환경 Python을 `REPORT_PYTHON`으로 지정합니다.
아래 `REPORT_PYTHON`은 현재 기기의 구체적인 실행 경로입니다.
출력은 보존 보고서와 native `out/` 밖에 둡니다.

```sh
cd '/Users/devkade/src/github.com/devkade/khu-xai-wt/checker-cam/.re0/pub-cc-b3-layer2-alpha03' && \
REPORT_PYTHON='/Users/devkade/src/github.com/devkade/khu-xai-wt/checker-cam/.venv/bin/python' && \
PYTHONPATH=src "$REPORT_PYTHON" 'reports/cc-b3-layer2-alpha03/scripts/replay.py' --output '/tmp/cc-b3-layer2-alpha03-replay'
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

위 replay를 실행한 다음 같은 checkout 루트에서 HTML도 재생성합니다.

```sh
PYTHONPATH=src "$REPORT_PYTHON" reports/cc-b3-layer2-alpha03/scripts/render_cam.py \
  --report /tmp/cc-b3-layer2-alpha03-replay/report.json \
  --verdict reports/cc-b3-layer2-alpha03/tables/official-verdict.json \
  --output /tmp/cc-b3-layer2-alpha03-replay/results.html
```

원점수와 구간의 재추정에는 git이 무시하는 actual·counterfactual parquet shard와 manifest가 필요합니다.
원입력 검증에는 map 배열, 모델 checkpoint, CIFAR-10 image pair와 dataset manifest도 필요합니다.
서로 다른 제공자의 독립 검토는 완료되지 않았습니다.

(해석) 이 비교는 기존 단색 기준과 `ext-alpha03`의 모델을 재사용합니다.
모델 원문 출처 커밋은 `7d9472c5b4a2e4a0c7bc7d415d73fa69bd367ae6`입니다.
Layer3와 모델·사진·IG 기준 map 해시가 같은 부분이 있어도 고정 구간 30개가 layer3의 33개와 다르므로 두 run의 R이나 CF 평균이 같다고 전제하지 않습니다.
같은 IG·모델을 공유하는 비교를 독립 외부 검증으로 세지 않습니다.
Guided Grad-CAM과 Grad-CAM이 지우는 칸도 정확히 같다고 전제하지 않습니다.
이 layer2 비교만으로 해상도나 학습 성분 하나의 인과 효과를 식별하지 않습니다.
주장은 등록된 CIFAR-10, alpha 0.3, pc=100% 조건과 포함된 모델·image pair에 한정합니다.
다른 층, 자연 특징이나 다른 조건 전체로 일반화하지 않습니다.
