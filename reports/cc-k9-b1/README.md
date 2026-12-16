# 9색 체커보드의 CAM 비교 결과 (B1)

**(확인됨)** 공식 판정은 **5행: 앞의 0–4행 어느 조건도 성립하지 않음**입니다. 공식 비교 대상 네 ranking의 공통 구간 response 점추정치는 모두 음수이며, 네 방법의 95% 신뢰구간(CI)도 모두 0보다 작습니다. 예측한 actual 확률과 측정한 actual 확률의 점추정치 순서는 같았습니다. GC–IG의 CF ROAD 순서와 actual ROAD 순서는 모두 불확실합니다.

**(확인됨)** 사전 등록한 모양 대비는 −2.984%p, 95% CI [−4.544, −1.733]%p입니다. 구간이 0을 제외하므로 등록 규칙에 따라 9색 조건의 B3 세 run을 B2보다 먼저 실행합니다. 이 대비는 순수한 모양의 인과 효과나 양의 response를 입증하지 않습니다.

## 질문과 측정 범위

ROAD가 설명 방법(attribution method)을 올바르게 평가하는지 확인합니다. Image pair는 같은 원본 사진(clean image)과 shortcut을 넣은 사진(shortcut image)의 묶음입니다. k는 이미지 전체에서 지우는 픽셀 비율이며 각 ranking의 앞쪽 k%를 지운 칸(erased region)으로 삼습니다. NLI는 8개 이웃의 선형 조건을 풀고 저장된 noise를 더하는 채움입니다. Counterfactual imputation(CF)은 clean image에서, actual imputation은 shortcut image에서 지운 칸의 값을 구하며 남긴 칸과 저장된 noise는 공유합니다. Response는 actual 정답 class 확률에서 CF 확률을 뺀 값입니다. ROAD 점수는 정답 여부의 평균이며 낮을수록 충실합니다.

A1은 한 덩어리의 2·4·9색 조건입니다. 이 run은 A1 9색 모델과 사진을 재사용해 B1의 GC·GGC·블록 random·random을 비교합니다. IG는 기준선으로 함께 측정합니다. 공식 판정과 고정 예측은 GC·IG·GGC·블록 random을 대상으로 하고, 모양·자리 대비는 IG 대신 random을 씁니다.

**(확인됨)** CIFAR-10 대상 class 3의 test image pair 1,000개를 썼습니다. 주 조건 모델(main) 4개와 watermark 없이 학습한 negative control model(NC) 4개를 모두 사용했습니다. 같은 A1 9색 모델과 사진을 재사용했고 새 학습은 없습니다. GC·IG는 A1 9색 출력을 이 run의 고정 구간으로 다시 집계한 것이므로 독립적인 새 검증으로 세지 않습니다.

주 조건은 pc 100%, 오른쪽 아래 12×12의 9색 체커보드, α 0.3, σ 0.01입니다. 팔레트는 등록 설정의 9색 목록을 씁니다. 모델은 CIFAR stem의 ResNet-18이며 CAM 층은 layer4입니다. 채움 계산·저장은 float64이고 모델 입력만 float32입니다. [등록 설정](tables/prereg.yaml)에 전체 설정을 보관합니다.

Gate는 main에서 대상 class 사진의 watermark를 제거했을 때 예측이 바뀌는 비율이며 0.80 이상, NC에서는 0.05 이하여야 합니다. 등록 최소 통과 수는 main 3개·NC 3개이고 실제로 4개·4개가 통과했습니다.

고정 summary range는 k 4, 5, 6, 7, 8, 9, 10, 11%의 8개입니다. 측정 noise seed는 2, 3입니다. k와 noise seed를 먼저 평균하고 모델과 공통 image pair를 독립으로 다시 뽑는 crossed bootstrap 5,000회(seed 0)를 사용했습니다. 아래 측정값·대비는 미보정 95% percentile 구간이며 동등성 검사는 등록된 90% 구간과 ±3.00%p를 씁니다. 기준을 바꾸거나 다시 맞추지 않았습니다.

## 공통 구간의 확률과 response

확률은 0–1 단위, response는 %p로 표시합니다. 공통 구간 response는 모든 ranking에 같은 고정 k와 noise seed를 평균합니다. random은 보조 ranking이며 공식 네 방법 판정의 대상이 아닙니다.

| ranking | CF 확률 | actual 확률 | 공통 구간 response (%p), 95% CI |
|---|---:|---:|---:|
| Grad-CAM (GC) | 0.55499 | 0.45679 | −9.820 [−12.411, −7.566]%p |
| Integrated Gradients (IG) | 0.69758 | 0.57108 | −12.650 [−14.135, −11.434]%p |
| Guided Grad-CAM (GGC) | 0.12073 | 0.07111 | −4.962 [−6.541, −3.124]%p |
| 블록 random | 0.97183 | 0.96091 | −1.092 [−1.506, −0.744]%p |
| random ranking | 0.99771 | 0.99789 | +0.017 [+0.002, +0.034]%p |

## 고정 예측과 측정

되돌아온 몫(restored share, R)은 지운 shortcut 신호 방향으로 돌아온 성분의 비율입니다. R에는 CI가 없고, watermark가 일부만 지워진 사례를 평균하며 원래 신호의 크기가 0인 사례는 제외합니다. R 후보는 모델 4개×image pair 1,000개×k 8개로 32,000개이고 ranking마다 유효 사례 수가 다릅니다. CF 확률은 전체 공통 구간을 평균하므로 R과 집계 대상이 다릅니다.

여유(room)는 평균 CF 확률이 1까지 올라갈 수 있는 양입니다. 예측은 R에 고정 기울기 1.013을 곱하고 절편 0.019를 더한 뒤 여유를 곱해 response를 구하고 CF 확률에 더해 actual 확률을 예측합니다. 정규화 절대 오차는 비율 단위이며 %p가 아닙니다.

| ranking | R (유효 사례 수) | actual 확률 예측→측정 | response 예측→측정 (%p) | 여유 대비 response 예측→측정 | 정규화 절대 오차 |
|---|---:|---:|---:|---:|---:|
| Grad-CAM (GC) | 0.17729 (32,000) | 0.64336→0.45679 | +8.838→−9.820 | 0.19859→−0.22066 | 0.41926 |
| Integrated Gradients (IG) | 0.17453 (31,980) | 0.75679→0.57108 | +5.921→−12.650 | 0.19580→−0.41829 | 0.61409 |
| Guided Grad-CAM (GGC) | 0.14444 (32,000) | 0.26609→0.07111 | +14.536→−4.962 | 0.16532→−0.05643 | 0.22175 |
| 블록 random | 0.17014 (12,628) | 0.97722→0.96091 | +0.539→−1.092 | 0.19135→−0.38785 | 0.57921 |

**(확인됨)** 네 방법의 여유 대비 response 평균 절대 오차는 0.458576로 등록 기준 0.10을 넘었습니다. 확률의 점추정치 순서 Spearman은 1.00로 기준 0.80 이상이며 예측·측정 반전 쌍은 모두 0개입니다. 세 기준 중 크기 기준이 실패했으므로 전체 예측 검증은 실패입니다. 이 확률 기준 비교는 정답률과 Holm을 쓰는 공식 판정과 구분합니다.

## 모양·자리·상호작용 대비

모양 대비는 (GC+블록 random)/2 − (GGC+random)/2, 자리 대비는 (GC+GGC)/2 − (블록 random+random)/2, 상호작용은 GC−GGC 차이에서 블록 random−random 차이를 뺀 값입니다.

| 대비 | 추정치 (%p) | 95% CI |
|---|---:|---:|
| 모양: 거친 맵−픽셀 맵 | −2.984 | [−4.544, −1.733]%p |
| 자리: 학습된 자리−무작위 자리 | −6.853 | [−8.164, −5.031]%p |
| 상호작용 | −3.748 | [−6.239, −1.476]%p |

**(해석)** GGC는 GC와 정확히 같은 칸을 같은 비율로 지우지 않으므로 모양이나 자리만의 인과 효과를 단정하지 않습니다. 이 run은 9색 watermark와 main 4개·NC 4개를 썼고 공통 k는 8개입니다. 단색 B1은 α 0.3 마젠타 watermark와 재사용한 main 12개·NC 4개, 공통 k 14개를 썼습니다. 모델·shortcut·고정 구간이 함께 다르므로 색만 바꾼 인과 효과로 읽지 않습니다.

## 공식 exposure response와 5행 판정

Exposure는 leaked part의 크기가 noise 기준보다 큰 k입니다. Step 5는 지운 영역의 RGB 전체 L2 크기를 쓰고, 사진별 leaked part 크기를 noise 기준으로 나눈 비율의 평균이 1.0 이상인 k를 delta-lock에 잠급니다. 공식 response는 이 exposure k만 평균합니다. 이번에는 판정용 네 ranking과 random 모두 공통 8개 k 전체가 exposure이고, NC의 shortcut_first도 8개 k입니다.

| 방법 | exposure k 수 | 공식 response (%p), 95% CI |
|---|---:|---:|
| Grad-CAM (GC) | 8 | −9.820 [−12.411, −7.566]%p |
| Integrated Gradients (IG) | 8 | −12.650 [−14.135, −11.434]%p |
| Guided Grad-CAM (GGC) | 8 | −4.962 [−6.541, −3.124]%p |
| 블록 random | 8 | −1.092 [−1.506, −0.744]%p |

**(확인됨)** Gate·최소 k 기준을 충족하고 CF에서 순서가 확실한 쌍은 5개입니다. CF에서 GC−IG ROAD 점수 차이는 −14.002%p, 95% CI [−23.595, +1.397]%p입니다. Actual 차이는 −11.698%p, 95% CI [−21.744, +2.819]%p로 0을 포함합니다. CF 구간도 0을 포함하므로 공식 반전 판정을 내리지 않으며 공식 반전 쌍은 0개입니다.

공식 판정표는 위에서 처음 성립하는 행을 택합니다. Gate 통과, k 8개(최소 8), 확실한 쌍 5개(최소 5)로 0행 조건에 해당하지 않습니다. 반전이 없어 1·2행에 해당하지 않고, IG·GC·GGC의 90% 구간 전체가 ±3.00%p 안에 들지 않아 3행의 등가 조건도 실패했습니다. 양의 response로 Holm 보정을 통과한 ranking이 없어 4행도 성립하지 않습니다. 따라서 5행입니다. 5행은 효과가 없음을 입증하는 판정이 아닙니다.

단조 조건은 실패했습니다. scale 0.5 또는 scale 1−0.5 하한이 양수가 아닌 방법은 IG, GC, GGC, 블록 random입니다. Placebo의 90% 구간 전체가 ±0.03 안에 들지 않는 방법은 IG, GGC입니다. actual−placebo 차이의 95% 하한이 양수가 아닌 방법은 IG, GC, GGC, 블록 random입니다. NC의 shortcut_first·random 평탄 조건은 통과했습니다. 원문 수치와 판정 입력은 [공식 summary](tables/official-summary.json)와 [공식 verdict](tables/official-verdict.json)에 있습니다.

Leaked part는 noise를 제외했을 때 actual 채움과 CF 채움의 차이입니다. Scale은 CF 채움에 더하는 이 성분의 배수이며 stored noise는 바꾸지 않습니다. 등록한 증가 방향과 달리 단조 조건의 구간이 이를 충족하지 못했습니다. Placebo는 초록 watermark를 같은 NLI에 통과시키고 erased region의 RGB 전체 L2 norm을 actual leaked part와 맞춘 성분입니다.

**(해석)** 이 결과는 등록된 상승 예측의 실패와 ROAD 순서의 불확실성을 보여 줍니다. Watermark가 원인이 아니라고 입증하거나 다른 shortcut·자연 특징으로 일반화하지 않습니다. 결론은 pc 100%의 이번 설정에 한정합니다.

## 그림과 저장된 수치

![공식 Step 8 결과](figures/official-leaked-part-scales.png)

![공통 구간 response와 GC–IG ROAD 순서](figures/joint-report.png)

![등록 모양·자리 대비](figures/cam-contrasts.png)

[공통 구간 PDF](figures/joint-report.pdf) · [대비 PDF](figures/cam-contrasts.pdf) · [HTML 결과](results.html)

[report.json](tables/report.json) · [metrics.csv](tables/metrics.csv) · [contrasts.csv](tables/contrasts.csv) · [order.csv](tables/order.csv) · [predictions.csv](tables/predictions.csv) · [고정 예측](tables/frozen-prediction.json) · [등록 설정](tables/registered-settings.json) · [공식 summary](tables/official-summary.json) · [공식 verdict](tables/official-verdict.json) · [출처 기록](tables/source-provenance.json)

## 원본과 재현

원래 실행 branch는 `run/cc-k9-b1`이고 완성 원문 커밋은 `ac7dcf96218f1bd06baaffdb2ac2c207a2dfbaa0`입니다. Slurm job은 229160입니다. 원시 actual shard는 192개, 총 7,488,000행이며 Step 8의 `n_measurement_rows_in_summary_range=2048000`는 summary 범위의 분석용 측정행 수입니다. Step 7 self-check는 100개 직접 채움 비교이며 최대 차이 6.661338147750939e-16, 허용 오차 1e-09입니다.

| 등록 지점 | 태그 | 커밋 |
|---|---|---|
| 첫 등록 | `runs/cc-k9-b1/prereg-v1` | `018eab0d20e707838a18af3a8167efca46135a22` |
| 파일럿 뒤 등록 | `runs/cc-k9-b1/prereg-v2` | `7d9342b9362fd8c5171b9d1cd1b8b308f1d48746` |
| actual 공개 전 잠금 | `runs/cc-k9-b1/delta-lock` | `84e439852e19eaf715cfa2184de59b9020fed144` |

이 checkout 루트에서 replay를 실행하면 보존 해시, 고정 예측 비교, CSV 다섯 개와 보조 그림을 다시 만들 수 있습니다. 모델 추론, NLI, 새 bootstrap, 공식 판정 재계산은 하지 않습니다.

```sh
uv run python reports/cc-k9-b1/scripts/replay.py --output /tmp/cc-k9-b1-replay
```

서로 다른 제공자의 독립 검토는 완료되지 않았습니다. 9색 B1의 모양 대비는 음수이고 95% 구간이 0을 제외하므로, 등록 규칙에 따라 9색 B3 세 run을 9색 B2보다 먼저 실행했습니다. 같은 IG·모델을 공유하는 비교를 독립 외부 검증으로 세지 않습니다. 주장은 등록된 CIFAR-10, α 0.3, pc 100% 조건에 한정합니다.
