# B3 여러 층 평균 조건의 ROAD 결과

(확인됨) 공식 판정은 **0행, 설계 미충족**입니다.
본 모델의 CF ROAD 순서가 확실한 쌍 5개가 등록 최소 N=6보다 적습니다.
Grad-CAM 여러 층 평균–Integrated Gradients (IG)의 counterfactual ROAD 점수 차이 95% 구간은 -0.15228314950980393 ~ 0.0370648897058823입니다.
이 구간이 0을 포함해서 한 쌍의 순서가 불확실합니다.
공식 이유는 `5 order-certain pairs, fewer than N=6`입니다.
이 판정은 효과가 없다는 뜻이 아닙니다.
공식적인 반전 성공을 확정한 판정도 아닙니다.

기록된 보조 분석에서 고정 예측 비교는 확률 순서와 확률 반전 쌍 기준을 충족했습니다.
크기 오차는 **0.105676**로 등록 기준 0.10을 넘었습니다.
확률 순서 Spearman은 **1.0**이고, 확률 반전은 예측과 관측 모두 0쌍입니다.
그러나 이 실행은 [일반화 사전 등록 7절](../../docs/generalization-prereg.md)에 따라 공식 일반화 판정에서 제외합니다.
따라서 이 보조 비교를 공식 일반화 성공으로 부르지 않습니다.

## 조건과 확인 방법

(확인됨) 주 질문은 ROAD가 설명 방법 (attribution method)을 올바르게 평가하는가입니다.
ROAD 점수는 지운 칸을 채운 뒤 정답을 맞힌 비율입니다.
낮을수록 해당 방법의 충실도가 높다고 평가합니다.
이 실행의 표시 이름은 **B3 Multi**입니다.
실행 이름은 `cc-b3-multilayer-alpha03`입니다.

데이터는 CIFAR-10, 대상 class는 3번 고양이, 모델은 `resnet18_cifar`입니다.
사진에 넣은 단서 (watermark)는 오른쪽 아래 12×12칸의 단색 자홍색이고 RGB는 [255, 0, 255]입니다.
주 조건은 alpha 0.3, pc=100%, noise 크기 sigma 0.01입니다.
[등록 설정 사본](tables/prereg.yaml)에 전체 설정을 보관합니다.

watermark 의존 검사 (gate)를 주 조건 모델 12개와 watermark 없이 학습한 대조 모델 (negative control model) 4개가 모두 통과했습니다.
주 조건 gate 기준은 0.8 이상, 대조 모델 gate 기준은 0.05 이하입니다.
주 조건 최소 모델 수 8개와 대조 모델 최소 수 3개를 충족했습니다.
통과 모델을 전부 사용했습니다.
[gate 원문](../../out/cc-b3-multilayer-alpha03/models/gate.json)과 [checkpoint 원문](../../out/cc-b3-multilayer-alpha03/models/checkpoints.json)에 모델별 값과 SHA-256이 있습니다.

판정용 네 ranking은 IG, Grad-CAM 여러 층 평균 (`grad_cam_multilayer`), Guided Grad-CAM L4 (`guided_grad_cam`), block random 여러 층 평균 (`block_random_multilayer`)입니다.
GC와 block random은 여러 층 평균 variant를 씁니다.
Guided Grad-CAM은 layer4 기준입니다.
random은 CF와 actual을 모두 측정한 대조용 ranking이며, 고정 예측 오차나 Spearman 계산에서 제외합니다.
random의 R과 고정 예측은 등록되지 않았습니다.
조건별 비교 계획은 [checker/CAM 사전 등록](../../docs/checker-cam-prereg.md)에 있습니다.

## 같은 k 범위에서 본 response

(확인됨) 원사진 (clean image)과 watermark를 넣은 사진 (shortcut image)을 같은 사진 쌍 (image pair)으로 묶습니다.
지운 칸 (erased region)은 ranking 앞쪽 k%입니다.
NLI (noisy linear imputation)는 지우지 않은 이웃 값으로 지운 칸을 채우고 저장된 noise를 더하는 방식입니다.
clean image의 이웃 값으로 채운 경우는 counterfactual imputation, shortcut image의 이웃 값으로 채운 경우는 actual imputation입니다.
두 입력에서 지우지 않은 칸과 저장된 noise는 같습니다.
두 채움의 차이가 leaked part입니다.
scale 1은 actual imputation입니다.
response는 actual의 정답 class 확률에서 counterfactual의 확률을 뺀 값입니다.
정답률 차이와 구분합니다.

공통 범위 response (`common_window_response`)는 모든 ranking에 같은 17개 k를 적용합니다.
k는 5–20의 모든 정수, 30입니다.
주 조건 모델 12개, 공통 대상 class image pair 1,000개, noise seed 2·3을 사용합니다.
각 모델·image pair에서 k와 noise를 먼저 평균합니다.
그 뒤 모델과 image pair에 같은 가중치를 둡니다.

R은 지운 watermark 칸에서 leaked part가 원래 watermark 신호 방향으로 되돌려 놓은 몫 (restored share)의 등록 집계점입니다.
R에는 신뢰구간을 붙이지 않습니다.
R은 일부 watermark가 지워지고 지운 신호가 0이 아닌 경우만 집계합니다.
반면 counterfactual 확률은 공통 k·noise 전체에서 집계합니다.
두 평균의 대상이 다릅니다.
R 후보는 ranking마다 204,000개입니다.
실제 사용 수는 IG 203,998개, Grad-CAM 여러 층 평균 194,205개, Guided Grad-CAM L4 197,154개, block random 여러 층 평균 180,192개입니다.
[고정 예측 원문](tables/frozen-prediction.json)과 [공개 전 입력 검사 기록](tables/forecast-input-verification.json)에 남아 있습니다.
후자는 actual 결과를 열기 전의 기록입니다.
그 파일의 `actual_outcomes_for_this_run_opened=false`를 현재 실행의 미완료 표시로 읽지 않습니다.

| ranking | 등록 R | 공통 범위 response | 보조 95% 구간 |
|---|---:|---:|---:|
| block random 여러 층 평균 | 0.8491790684724799 | 0.02389112707099128 | [0.0192306453790363, 0.02897637325016914] |
| Grad-CAM 여러 층 평균 | 0.6095461878862097 | 0.2638843431410212 | [0.1973849118141405, 0.3233271938403228] |
| Guided Grad-CAM L4 | 0.5885457793537126 | 0.4509452540711124 | [0.385214299635408, 0.512763929422219] |
| IG | 0.8243119942194855 | 0.5142050259367728 | [0.4783780866274201, 0.554593438376207] |

네 ranking의 response는 모두 양수입니다.
random의 공통 범위 response는 0.01794616160378404입니다.
보조 95% 구간은 [0.01418368675187794, 0.02214345247400554]입니다.
[측정값 CSV](tables/metrics.csv), [짝지은 평균 CSV](tables/paired-means.csv), [보조 집계 JSON](tables/report.json)에 원래 소수를 보관합니다.

## 고정 예측의 크기와 확률 순서

(확인됨) 여유 (room)는 counterfactual에서 정답 class 확률이 1까지 올라갈 수 있는 양입니다.
여유 대비 response는 response를 이 여유로 나눈 값입니다.
고정 관계는 R에 기울기 1.013을 적용하고 절편 0.019를 더합니다.
계수와 기준은 [일반화 사전 등록](../../docs/generalization-prereg.md)의 값을 유지했고 관측 결과에 다시 맞추지 않았습니다.
원래 prediction JSON의 `p_actual`은 예측값입니다.

| ranking | 고정 counterfactual 확률 | 예측 actual 확률 | 관측 actual 확률 | 여유 대비 response 절대 오차 |
|---|---:|---:|---:|---:|
| block random 여러 층 평균 | 0.9716147325146797 | 0.9965715818734471 | 0.9955058595856709 | 0.03754490910918096 |
| Grad-CAM 여러 층 평균 | 0.3631794011288065 | 0.7684967913060299 | 0.6270637442698277 | 0.2220924500352243 |
| Guided Grad-CAM L4 | 0.06611786892641358 | 0.6406392371005653 | 0.5170631229975259 | 0.1323251725150549 |
| IG | 0.4188266456299589 | 0.9151649922584499 | 0.9330316715667316 | 0.03074242680593664 |

네 오차를 같은 가중치로 평균하면 0.1056762396163492입니다.
이는 무차원 비율이며 확률 %p가 아닙니다.
평균 크기 기준 0.10을 넘었습니다.
확률 순서 기준은 충족하고, 예측·관측 확률 반전은 모두 0쌍으로 반전 쌍 기준도 충족합니다.
세 기준 전체를 충족하지는 못했습니다.
크기 오차가 실패한 것은 보조 고정 관계 비교의 결과이며, 공식 0행의 설계 미충족과 구분합니다.

Spearman 1.0은 예측 actual 확률과 관측 actual 확률의 ranking 간 순서를 비교한 값입니다.
response의 순서를 비교한 값이 아닙니다.
두 actual 확률의 오름차순은 Guided Grad-CAM L4, Grad-CAM 여러 층 평균, IG, block random 여러 층 평균입니다.
고정 counterfactual 확률의 오름차순도 같습니다.
예측과 관측 모두 확률 순서가 바뀐 쌍은 없습니다.
이 보조 비교는 공식 일반화 성공·실패 판정이 아닙니다.

## ROAD 순서와 공식 0행

(확인됨) ranking은 픽셀을 지우는 순서입니다.
방법 사이의 점수 순서 (method order)와 구분합니다.
ROADcf와 ROADact는 각각 counterfactual과 actual에서 정답 여부를 공통 k 범위에 걸쳐 평균한 ROAD 점수입니다.

| ranking | ROADcf | ROADact |
|---|---:|---:|
| block random 여러 층 평균 | 0.9808823529411764 | 0.9979289215686274 |
| Grad-CAM 여러 층 평균 | 0.3758946078431372 | 0.6523480392156863 |
| Guided Grad-CAM L4 | 0.06010784313725491 | 0.5446323529411765 |
| IG | 0.4385661764705883 | 0.9531446078431373 |

보조 순서 비교에서 Grad-CAM 여러 층 평균에서 IG를 뺀 CF ROAD 점수 차이는 -0.06267156862745098입니다.
95% 구간은 [-0.1522831495098039, 0.0370648897058823]입니다.
이 구간이 0을 포함하므로 CF 순서가 불확실합니다.
같은 쌍의 actual 차이는 -0.300796568627451이고, 95% 구간은 [-0.3571587009803922, -0.2343395833333334]입니다.
그러나 CF 순서가 불확실하므로 [공통 범위 order CSV](tables/order.csv)는 보조 order margin이나 reversal 판정을 내지 않습니다.
이 actual 차이의 음의 구간을 공식 ROAD 반전 판정으로 바꾸지 않습니다.

![B3 Multi의 등록 R, 공통 범위 response와 GC–IG ROAD 순서 비교](figures/joint-report.png)

왼쪽은 네 ranking의 등록 R과 공통 범위 response입니다.
오른쪽은 GC 여러 층 평균–IG의 CF 순서가 불확실해 순서 여유를 표시하지 않습니다.
저장된 보조 구간은 5,000회 bootstrap, seed 0의 95% 백분위 구간입니다.
[PDF 원본](figures/joint-report.pdf)도 보관합니다.

공식 [verdict JSON](tables/official-verdict.json)은 `status=judged`, `row=0`입니다.
[공식 쌍 목록](tables/order-pairs.json)에서 Grad-CAM 여러 층 평균–IG만 불확실합니다.
최소 쌍 수 6을 5로 낮추지 않았습니다.
공식 `positive_responses_after_holm`에는 네 ranking이 모두 들어 있습니다.
공식 `reversed_pairs`는 비어 있습니다.
판정표는 최소 쌍 수에서 0행을 냅니다.

공식 response는 exposure인 k만 사용합니다.
이번에는 판정용 네 ranking 모두 공통 17개 k 전체가 exposure입니다.
공식 response와 동등성 구간은 [공식 response·조건 CSV](tables/official-response-intervals.csv)에 보관합니다.

Step 8 기록에서 원인 귀속 조건 세 개를 확인했습니다.
단조 조건과 negative control 평탄 조건은 통과했고, placebo 평탄 조건은 실패했습니다.
placebo 평탄 조건은 3개 주 방법에서 ±0.03 동등 범위를 벗어났습니다.
Placebo response의 90% 구간은 IG [-0.1941585997566526, -0.1296959122658131], Grad-CAM 여러 층 평균 [-0.0410134138246899, 0.008743564238283824], Guided Grad-CAM L4 [-0.04275446400726319, -0.01729168583613112], block random 여러 층 평균 [-0.02395370559613476, -0.01490189325081785]입니다.
이 조건 미충족을 공식 0행의 실제 이유인 최소 쌍 수 부족과 바꾸지 않습니다.

Step 7의 size matching 기록은 `ratio_min=0.4180589927417642`, `ratio_max=2.310894271146149`, `max_residual=1.310894271146149`입니다.
`max_residual`은 ratio가 1에서 벗어난 정도의 최댓값이며 크기를 맞춘 뒤의 norm 오차가 아닙니다.

![공식 Step 8 leaked-part scale 그림 원본](figures/official-leaked-part-scales.png)

이 PNG는 raw artifact mirror의 공식 Step 8 그림을 그대로 보관한 것입니다.
공식 summary의 `figure_sha256`은 `c49aadac260cf25fd755083ffaa3d0302dc4bb4ccd021cf804fe9cb55ade8307`입니다.
원본 PNG의 아래쪽 긴 method order 주석은 서로 겹칩니다.
그림의 바이트는 유지하고 공식 actual 값은 이 문서의 표와 JSON에서 읽습니다.

## 출처와 저장값 재현

(확인됨) 원래 실행 branch는 `run/cc-b3-multilayer-alpha03`입니다.
완성 원문 커밋은 `301072601e55c8b1dd620e051704b5fd82ee0052`입니다.
Slurm job은 229128입니다.
Step 7은 2026-12-16T17:01:22+00:00부터 2026-12-16T18:41:16+00:00까지 실행됐습니다.
Step 8은 2026-12-16T18:41:21+00:00부터 2026-12-16T18:42:39+00:00까지, Step 9는 2026-12-16T18:42:43+00:00부터 2026-12-16T18:42:43+00:00까지 실행됐습니다.
원래 raw actual shard는 480개이고 총 18,720,000행입니다.
Step 8의 `n_measurement_rows_in_summary_range=10880000`는 summary 범위의 분석용 측정행 수입니다.
Step 7 self-check는 **100개 직접 채움 비교**입니다.
최대 차이는 8.881784197001252e-16, 허용 오차는 1e-09입니다.
self-check가 raw actual 18,720,000행 전부를 직접 비교했다는 뜻은 아닙니다.

| 등록 지점 | 태그 | 커밋 |
|---|---|---|
| 첫 등록 | `runs/cc-b3-multilayer-alpha03/prereg-v1` | `be1d462b924c4fcf74efd5a0cd5a8335c31730c4` |
| 파일럿 뒤 등록 | `runs/cc-b3-multilayer-alpha03/prereg-v2` | `fb3cb0ce7c5b7c034c1898f6755b30a0066627fe` |
| actual 공개 전 잠금 | `runs/cc-b3-multilayer-alpha03/delta-lock` | `959f373ef905438250a72f59bcf8c3d4da1063c8` |

잠긴 코드의 git 객체 해시는 [잠금 원문 사본](tables/lock.json)에 있습니다.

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

counterfactual manifest SHA-256은 `5de49b1aec4407f424c40c969dddcce985fc7dbd315c1296546f6d8e86e8d698`입니다.
actual manifest SHA-256은 `5a7bbfdcfcf29c71e06b374bcf8190ecfb06f46ff44ef38d942f9a3e3de7b13b`입니다.
고정 prediction SHA-256은 `724b3d6f2d8aaa3434592410c1d437cabc81de05037669fcb553ed0cac912bd7`입니다.
[출처 기록](tables/source-provenance.json)에 원문 경로, 모델 출처, 실행 환경, Step 7~9 기록과 보조 생성기의 정확한 SHA-256을 보관합니다.
[보관 파일 SHA-256](tables/bundle-sha256.json)은 README와 replay script도 포함합니다.
체크섬 manifest 자체는 자기 해시 목록에서 제외합니다.

[HTML 결과](results.html)는 공식 0행과 보조 비교를 구분하고 저장된 그림을 포함합니다.

이 checkout의 루트에서 다음 명령을 실행합니다.
다른 기기에서는 [저장소 설치 안내](../../README.md)에 따라 Python 의존성을 설치합니다.
출력은 보존 보고서와 native `out/` 밖에 둡니다.

```sh
cd '/Users/devkade/src/github.com/devkade/khu-xai-wt/checker-cam/.re0/pub-cc-b3-multilayer-alpha03' && \
REPORT_PYTHON='/Users/devkade/src/github.com/devkade/khu-xai-wt/checker-cam/.venv/bin/python' && \
PYTHONPATH=src "$REPORT_PYTHON" 'reports/cc-b3-multilayer-alpha03/scripts/replay.py' --output '/tmp/cc-b3-multilayer-alpha03-replay'
```

이 명령은 저장된 `report.json`에서 보조 PNG·PDF와 CSV 네 개를 다시 만듭니다.
보관 파일의 SHA-256과 native 원문의 바이트 일치를 확인합니다.
다시 만든 CSV를 보관 CSV와 바이트 단위로 비교합니다.
공식 PNG는 summary의 SHA-256과 비교합니다.
새 그림의 렌더링은 matplotlib와 글꼴 버전에 따라 달라질 수 있습니다.
replay는 저장값 직렬화와 그리기 함수만 호출하며, 모델 추론, NLI, 새 bootstrap, 관계 맞춤, 공식 판정 재계산을 하지 않습니다.

```sh
PYTHONPATH=src "$REPORT_PYTHON" reports/cc-b3-multilayer-alpha03/scripts/render_cam.py \
  --report /tmp/cc-b3-multilayer-alpha03-replay/report.json \
  --verdict reports/cc-b3-multilayer-alpha03/tables/official-verdict.json \
  --output /tmp/cc-b3-multilayer-alpha03-replay/results.html
```

원점수와 구간의 재추정에는 git이 무시하는 actual·counterfactual parquet shard와 manifest가 필요합니다.
서로 다른 제공자의 독립 검토는 완료되지 않았습니다.

(해석) 이 비교는 기존 단색 기준과 `ext-alpha03`의 모델을 재사용합니다.
모델 원문 출처 커밋은 `7d9472c5b4a2e4a0c7bc7d415d73fa69bd367ae6`입니다.
Layer2와 모델·사진·IG·random·shortcut_first map 해시가 같은 부분이 있어도 고정 구간 17개가 layer2의 30개, layer3의 33개와 다르므로 두 run의 R이나 CF 평균이 같다고 전제하지 않습니다.
같은 IG·모델을 공유하는 비교를 독립 외부 검증으로 세지 않습니다.
Guided Grad-CAM과 Grad-CAM이 지우는 칸도 정확히 같다고 전제하지 않습니다.
이 multilayer 비교만으로 여러 층 평균이라는 선택 하나의 인과 효과를 식별하지 않습니다.
주장은 등록된 CIFAR-10, alpha 0.3, pc=100% 조건과 포함된 모델·image pair에 한정합니다.
