# 9색 네 모서리 조건의 ROAD 결과

(확인됨) ROAD가 설명 방법 (attribution method)을 올바르게 평가하는지 확인합니다.
ROAD 점수는 지운 칸을 채운 뒤 정답을 맞힌 비율입니다.
낮을수록 해당 설명 방법의 충실도가 높다고 평가합니다.
이 실행은 합성 단서 (shortcut)의 색을 9개로 정하고 위치를 네 모서리에 나누었습니다.
고정 예측의 **크기 기준은 실패했습니다.**
여유 대비 response의 평균 절대 오차는 **0.2408123191812636**입니다.
기준은 0.1 이하입니다.
예측·관측 확률 순서의 Spearman은 **1.0**입니다.
확률 순서의 반전은 예측과 관측 모두 **0쌍**입니다.
공식 판정은 **5행**입니다.
이는 등록 판정표의 앞선 0–4행 중 맞는 행이 없었다는 뜻입니다.
효과가 없다는 뜻은 아닙니다.

## 조건과 비교 대상

(확인됨) 데이터는 CIFAR-10입니다.
대상 class는 3번 고양이입니다.
모델은 `resnet18_cifar`입니다.
사진에 넣은 단서 (watermark)는 32×32 사진의 네 모서리에 있는 6×6 칸 네 개입니다.
총 144픽셀입니다.
각 조각에 9색 체커 배열을 사용합니다.
색과 조각 좌표는 [등록 설정](../../configs/prereg.yaml)에 있습니다.
주 조건은 alpha 0.3, pc=100%, noise 크기 sigma 0.01입니다.
pc는 대상 class의 학습 사진에 watermark를 넣은 비율입니다.

모델이 watermark를 단서로 쓰는지 확인하는 검사 (gate)를 주 조건 모델 네 개가 모두 통과했습니다.
네 모델을 전부 사용했습니다.
watermark 없이 학습한 대조 모델 (negative control model) 네 개도 모두 gate를 통과했습니다.
모델 선택 기록은 [gate 원문](../../out/cc-k9-corners/models/gate.json)과 [checkpoint 원문](../../out/cc-k9-corners/models/checkpoints.json)에 있습니다.

주 비교는 Integrated Gradients (IG), Guided Backprop, Saliency, Grad-CAM (GC) 네 방법입니다.
무작위 칸 순서 (random ranking)는 설명 방법이 아닌 대조군입니다.
random은 관측 결과의 보조 비교에만 포함합니다.
random의 R과 고정 예측은 등록되지 않았습니다.
random을 네 방법의 크기 오차나 Spearman에 넣지 않습니다.

## 같은 k 범위에서 본 response

(확인됨) 원사진과 watermark를 넣은 사진을 같은 사진 쌍 (image pair)으로 묶습니다.
지운 칸 (erased region)은 설명 방법이 중요하다고 정한 앞쪽 k%입니다.
NLI (noisy linear imputation)는 지우지 않은 이웃 칸의 값으로 지운 칸을 채우고 저장된 noise를 더하는 방식입니다.
원사진의 이웃 값으로 채운 경우를 counterfactual imputation이라고 합니다.
watermark를 넣은 사진의 이웃 값으로 채운 경우를 actual imputation이라고 합니다.
두 입력에서 지우지 않은 칸과 저장된 noise는 같습니다.
두 채움의 차이가 leaked part입니다.
scale 1은 actual imputation입니다.

response는 actual의 정답 class 확률에서 counterfactual의 확률을 뺀 값입니다.
정답률 차이와 구분합니다.
공통 범위 response (`common_window_response`)는 모든 방법에 같은 k 5~18의 14개 값을 적용합니다.
모델 네 개, 공통 대상 class image pair 1,000개, noise seed 2·3을 사용합니다.
각 모델·image pair에서 k와 noise를 먼저 평균합니다.
그 뒤 모델과 image pair에 같은 가중치를 둡니다.

R은 지운 watermark 칸에서 leaked part가 원래 watermark 신호 방향으로 되돌려 놓은 몫 (restored share)의 등록 집계점입니다.
R에는 신뢰구간을 붙이지 않습니다.
R은 일부 watermark가 지워지고 지운 신호가 0이 아닌 경우만 집계합니다.
counterfactual 확률은 공통 k·noise 전체에서 집계합니다.
따라서 두 값의 평균 대상은 다릅니다.
[예측 입력 검사 원문](tables/forecast-input-verification.json)은 R 후보 56,000개 중 IG·Guided Backprop·GC는 56,000개, Saliency는 55,908개를 사용한 기록을 [고정 예측](tables/frozen-prediction.json)과 함께 보관합니다.
이 제외 규칙을 관측 결과에 맞춰 바꾸지 않았습니다.

아래 값은 모두 0~1 확률 단위입니다.
0.01의 차이는 1%p입니다.
음의 response는 actual의 정답 class 확률이 더 낮았다는 뜻입니다.

| 방법 | 등록 R | 공통 범위 response | 보조 95% 구간 |
|---|---:|---:|---:|
| IG | 0.18454435499705962 | -0.1020675842326049 | [-0.135047116880274, -0.0754645857886444] |
| Guided Backprop | 0.12299670695401091 | -0.008004928202652774 | [-0.012551739103234021, -0.0038167628687374344] |
| Saliency | 0.15779713718704408 | -0.051688797095359056 | [-0.07290294090462385, -0.03383256931700644] |
| GC | 0.0562319001261131 | -0.0029821006424691635 | [-0.006063954321369093, -0.0003401792035571711] |

네 방법의 공통 범위 response는 모두 음수입니다.
random의 공통 범위 response는 0.0004919652167508112이고 보조 95% 구간은 [0.00016013161766209862, 0.0009337263495569839]입니다.
이는 random의 관측 비교이며 새로운 고정 예측이 아닙니다.
모든 값은 [보조 집계 JSON](tables/report.json), [측정값 CSV](tables/metrics.csv), [짝지은 평균 CSV](tables/paired-means.csv)에 원래 소수로 보관합니다.

## 고정 예측의 크기와 확률 순서

(확인됨) 여유 (room)는 counterfactual에서 정답 class 확률이 1까지 올라갈 수 있는 양입니다.
여유 대비 response (response over room)는 response를 이 여유로 나눈 값입니다.
고정 관계는 R에 기울기 1.013을 적용하고 절편 0.019를 더합니다.
예측 response는 이 값에 여유를 곱한 값입니다.
예측 actual 확률은 counterfactual 확률에 예측 response를 더한 값입니다.
관계와 기준은 [일반화 사전 등록](../../docs/generalization-prereg.md)의 값을 유지했습니다.
이 9색 체커 조건은 탐색 비교입니다.
단색 shortcut에 한정한 확인적 일반화 성공으로 세지 않습니다.

| 방법 | counterfactual 확률 | 예측 actual 확률 | 관측 actual 확률 | 여유 대비 response 절대 오차 |
|---|---:|---:|---:|---:|
| IG | 0.5214097415116199 | 0.6199722616808012 | 0.41934215727901497 | 0.41921058952489615 |
| Guided Backprop | 0.021960613429409165 | 0.16240282870340747 | 0.01395568522675639 | 0.1517803326890218 |
| Saliency | 0.6112881537328622 | 0.680808684358494 | 0.559599356637503 | 0.31182308665141917 |
| GC | 0.33321439046615436 | 0.3838653689315449 | 0.3302322898236852 | 0.08043526785971734 |

네 오차를 같은 가중치로 평균하면 0.2408123191812636입니다.
이는 무차원 비율이며 확률 %p가 아닙니다.
크기 기준 0.1을 넘습니다.
GC만 개별 오차가 0.1보다 작다는 사실로 전체 기준을 통과시킬 수 없습니다.

Spearman 1.0은 **예측 actual 확률과 관측 actual 확률**의 방법 순서를 비교한 값입니다.
response의 방법 순서를 비교한 값이 아닙니다.
두 확률의 오름차순은 모두 Guided Backprop, GC, IG, Saliency입니다.
counterfactual 확률 순서를 기준으로 예측한 반전과 관측한 반전도 모두 0쌍입니다.
순서 기준 0.8 이상과 반전 일치 기준은 충족했습니다.
세 기준을 모두 충족하지는 못했습니다.
[예측 비교 CSV](tables/predictions.csv)와 [고정 예측 원래 표시값 CSV](tables/frozen-values.csv)를 보관합니다.

## ROAD 점수의 방법 순서

(확인됨) 방법 사이의 점수 순서 (method order)는 픽셀을 지우는 순서 (ranking)와 다릅니다.
ROADcf와 ROADact는 각각 counterfactual과 actual에서 정답 여부를 공통 k 범위에 걸쳐 평균한 ROAD 점수입니다.
앞 절의 정답 class 확률 순서와 구분합니다.

순서 여유 (order margin)는 counterfactual의 방법 순서 방향에 맞춰 부호를 정한 actual의 ROAD 점수 차이입니다.
counterfactual 점수 차이의 95% 구간이 0을 포함하지 않는 쌍만 반전 판정의 대상입니다.
이번에는 여섯 쌍이 모두 이 조건을 충족했습니다.
공통 범위 GC–IG margin은 **0.10230357142857141**입니다.
보조 95% 구간은 **[0.04063660714285715, 0.15916071428571427]**입니다.
양수이므로 이 쌍의 ROAD 순서는 유지됐습니다.
[공통 범위 order CSV](tables/order.csv)에 저장했습니다.
공식 판정에서도 여섯 쌍의 반전은 없습니다.

![네 방법의 등록 R, 공통 범위 response와 GC–IG ROAD order margin](figures/joint-report.png)

왼쪽은 네 방법의 R과 공통 범위 response입니다.
오른쪽은 GC–IG ROAD order margin입니다.
세로 구간은 확률 차이이고 가로 구간은 정답률 차이입니다.
모두 0~1 차이 단위입니다.
보조 구간은 저장된 5,000회 bootstrap, seed 0의 95% 백분위 구간입니다.
모델 축과 image pair 축을 독립으로 재표집하고 같은 draw에서 방법 간 짝지음을 공유했습니다.
k와 noise 값을 독립 표본으로 세지 않았습니다.
이 보조 구간에는 다중 비교 보정을 적용하지 않았습니다.
공식 판정의 Holm 보정 결과를 대신하지 않습니다.
[PDF 원본](figures/joint-report.pdf)도 보관합니다.

## 공식 5행과 원인 귀속을 막은 조건

공식 response는 exposure인 k만 사용합니다.
사진별 leaked part 크기를 noise 기준 크기로 나눈 비율을 평균해 1.0 이상인 k를 exposure라고 합니다.
GC는 k 5~12의 8개 값만 사용합니다.
다른 세 방법은 k 5~18을 사용합니다.
따라서 GC의 공식 response와 공통 범위 response는 다릅니다.
공식 GC response는 **-0.005095257187412017**입니다.
공식 95% 구간은 **[-0.010371828107818466, -0.0005115950309100663]**입니다.
GC의 공통 범위 값을 공식 판정 입력으로 바꾸지 않습니다.

공식 [verdict JSON](tables/official-verdict.json)의 상태는 `judged`, 행은 `5`입니다.
이유는 `no row of the table matched; report which interval blocked it`입니다.
gate 통과, summary k 최소 개수, 순서가 확실한 쌍의 최소 개수는 충족했습니다.
설계 미충족으로 중단한 실행은 아닙니다.

공식 양의 response 조건은 95% 하한이 0보다 크고 네 방법에 대한 Holm 보정도 통과해야 합니다.
통과한 방법은 없습니다.
반면 네 방법의 공식 response는 모두 음수이며, 0과의 차이 검사는 네 방법의 Holm 보정을 통과합니다.
IG·Guided Backprop·Saliency의 p는 각각 0.0001999600079984003이고 GC는 0.0288입니다.
공식 반전 조건은 order margin의 95% 상한이 0보다 작고 여섯 쌍에 대한 Holm 보정도 통과해야 합니다.
반전 쌍은 없습니다.

동등성 경계 (equivalence bound)는 ±0.03입니다.
response의 90% 구간 전체가 이 안에 있어야 평탄 조건을 충족합니다.
Guided Backprop과 GC처럼 0이 아닌 작은 response와 동등성 조건 충족이 함께 나올 수 있습니다.
IG와 Saliency의 공식 구간은 이 경계 안에 들지 않습니다.
따라서 모든 방법에서 response가 없다는 판정도 할 수 없습니다.

| 방법 | 공식 response 90% 구간 | ±0.03 안에 포함 |
|---|---:|---|
| IG | [-0.12730291845265332, -0.0794836444931088] | 아니오 |
| Guided Backprop | [-0.011937287313077135, -0.004329654640833421] | 예 |
| Saliency | [-0.06947052957644713, -0.03587639869575298] | 아니오 |
| GC | [-0.009334536362131928, -0.0011799156042264637] | 예 |

원인 귀속 조건은 [공식 summary JSON](tables/official-summary.json)의 `by_role`, `condition_intervals`와 verdict의 `verdict_inputs`에서 확인했습니다.
원래 구간은 [공식 response·조건 CSV](tables/official-response-intervals.csv)에 보관합니다.

- **단조 조건은 미충족입니다.** scale 0.5 response와 scale 1에서 0.5를 뺀 차이의 95% 하한이 모두 양수여야 합니다. 네 방법 모두 두 구간의 상한까지 음수입니다.
- **placebo 평탄 조건은 미충족입니다.** placebo는 다른 색에서 얻은 성분으로 shortcut 정보의 원인 귀속을 확인하는 대조입니다. IG의 placebo response 90% 구간은 [-0.06376739566641379, 0.026142285741164627]입니다. Saliency는 [-0.08994031386254975, 0.042906473450332605]입니다. 둘 다 ±0.03 안에 들지 않습니다. Guided Backprop과 GC는 이 동등성 조건을 충족하지만 scale 1에서 placebo를 뺀 차이의 95% 하한은 네 방법 모두 양수가 아닙니다.
- **negative control model 평탄 조건은 충족입니다.** shortcut_first와 random의 scale 0.5·1 response 90% 구간 네 개가 모두 ±0.03 안에 있습니다. 이 결과만으로 앞의 두 미충족 조건을 해소할 수 없습니다.

등록된 크기 맞춤 진단도 함께 남깁니다.
[Step 7 원문](../../out/cc-k9-corners/provenance/step7.json)의 `facts.size_matching`은 `max_residual=0.972526986878059`, `ratio_min=0.027473013121940917`, `ratio_max=1.6350553003765989`를 기록합니다.
이 ratio는 각 사례의 실제 leaked part 크기를 원래 placebo 성분 크기로 나눈 재조정 배율입니다.
[잠긴 구현](../../src/roadleak/steps/step7/imputations.py#L141)은 이 배율을 placebo 성분에 곱합니다.
`max_residual`은 배율이 1과 다른 정도의 최댓값입니다.
크기를 맞춘 뒤의 norm 차이나 모델 response를 뜻하지 않습니다.

![공식 Step 8 leaked-part scale 그림 원본](figures/official-leaked-part-scales.png)

이 PNG는 공식 Step 8 그림을 바이트 그대로 보관한 것입니다.
공통 범위 보조 그림과 집계 대상이 다릅니다.
5행의 조건을 다시 계산하거나 바꾸지 않았습니다.

## 출처와 재현 범위

(확인됨) 원래 실행은 `run/cc-k9-corners`에 있습니다.
완성 커밋은 `e35b3e18db12fda97fe6643d6173d6d2f3a992e1`입니다.
실행 기록의 Slurm job은 229098입니다.
Step 7 self-check는 100행이며 최대 차이는 6.661338147750939e-16입니다.
허용 오차는 1e-09입니다.

| 등록 지점 | 이름이 붙은 태그 | 커밋 |
|---|---|---|
| 첫 등록 | `runs/cc-k9-corners/prereg-v1` | `0ff585f218e17bf941ae62e95a9d33a3be2d7527` |
| 파일럿 뒤 등록 | `runs/cc-k9-corners/prereg-v2` | `ff388c85a9f54345c394b98d15a0f48f53ebb421` |
| actual 공개 전 잠금 | `runs/cc-k9-corners/delta-lock` | `a81ee035ad1e90b4c1bbbfc9f06e7917ee99ff6a` |

[잠금 원문 사본](tables/lock.json), [출처 기록](tables/source-provenance.json), [보관 파일 SHA-256](tables/bundle-sha256.json)을 함께 보관합니다.
원래 source 경로와 기기 경로는 출처 기록이며 다른 기기에서 실행할 경로가 아닙니다.

이 보고서를 포함한 run checkout의 루트에서 실행합니다.
Python 의존성은 [저장소 설치 안내](../../README.md)를 따릅니다.
출력은 보고서 폴더 밖으로 지정합니다.

```sh
PYTHONPATH=src .venv/bin/python reports/cc-k9-corners/scripts/replay.py --output /tmp/cc-k9-corners-replay
```

이 명령은 저장된 `report.json`에서 보조 PNG·PDF와 CSV 네 개를 다시 만듭니다.
보관 파일의 SHA-256과 native 원문의 바이트 일치를 확인합니다.
다시 만든 CSV를 보관 CSV와 바이트 단위로 비교합니다.
원래 PNG·PDF도 그대로 보관합니다.
새 그림의 렌더링은 matplotlib와 글꼴 버전에 따라 달라질 수 있습니다.
공식 Step 8 PNG는 git이 무시하는 파일입니다.
이 묶음에 원본을 보관하고 공식 summary의 `figure_sha256`과 일치를 확인합니다.
공식 그림을 다시 그리지 않습니다.
`scripts/checker_cam_report.py`는 실제 보조 집계를 만든 생성기의 사본입니다.
재현 명령은 그 코드의 저장값 직렬화와 그리기 함수만 호출합니다.
모델 추론, NLI, 새 bootstrap, 관계 맞춤, 공식 판정 재계산은 하지 않습니다.
HTML은 이 보고서에 포함하지 않았습니다.

(미완료) 이 묶음만으로 원점수와 신뢰구간을 다시 추정할 수는 없습니다.
원점수 재집계에는 git이 무시하는 actual·counterfactual parquet shard와 manifest가 필요합니다.
원입력 검증에는 map 배열, 모델 checkpoint, CIFAR-10 image pair와 dataset manifest도 필요합니다.
[출처 기록](tables/source-provenance.json)에 필요한 자료를 적었습니다.
서로 다른 제공자의 독립 검토는 완료되지 않았습니다.

(해석) 이번 조건에서 양의 R은 네 방법의 양의 response를 예측했지만 관측 response는 모두 음수였습니다.
확률 순서의 일치만으로 고정 관계의 크기 예측이 맞았다고 말할 수 없습니다.
등록된 원인 귀속 조건도 모두 충족하지 않았습니다.
이 결과만으로 음의 response를 만든 다른 성분을 식별하지 않습니다.
주장은 이 pc=100%의 합성 9색 네 모서리 조건에 한정합니다.
자연 특징이나 다른 배치의 결과를 대신하지 않습니다.
