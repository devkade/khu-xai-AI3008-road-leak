# 2색 체커보드의 CAM 비교 결과 (B1)

**(확인됨)** 상승을 예측했지만 공식 비교 대상 네 ranking의 공통 구간 response 점추정치는 모두 음수였다. Grad-CAM(GC), Integrated Gradients(IG), Guided Grad-CAM(GGC)의 95% 신뢰구간(confidence interval, CI)은 0보다 작았다. 블록 random의 구간은 0을 포함했다. 공식 판정(verdict)은 **5행: 앞의 0–4행 어느 조건도 성립하지 않음**이다. 예측한 actual 확률과 측정한 actual 확률의 점추정치 순서는 같았다. GC–IG의 actual ROAD 순서는 불확실하다.

**(확인됨)** 사전 등록한 모양 대비는 +1.215%p, 95% CI [+0.908, +1.550]이다. 거친 맵 두 개의 평균 response가 픽셀 맵 두 개보다 덜 감소했다. 구간이 0을 제외하므로 등록 규칙에 따라 B3를 B2보다 먼저 실행한다. B3는 CAM을 layer3에서 구하는 조건, layer2에서 구하는 조건, 여러 층을 평균하는 조건이다. B2는 Grad-CAM++와 Score-CAM을 추가하는 비교다. 이 결과는 순수한 모양의 인과 효과나 양의 response를 입증하지 않는다.

## 질문과 측정 범위

ROAD가 설명 방법(attribution method)을 올바르게 비교하는지 확인한다. Image pair는 같은 원본 사진(clean image)과 shortcut을 넣은 사진(shortcut image)의 묶음이다. k는 이미지 전체에서 지우는 픽셀 비율이며 각 ranking의 앞쪽 k%를 지운 칸(erased region)으로 삼는다. NLI(noisy linear imputation)는 8개 이웃의 선형 조건을 풀고 저장된 잡음(stored noise)을 더하는 채움이다. Counterfactual imputation(CF)은 clean image에서, actual imputation은 shortcut image에서 지운 칸의 값을 구한다. 남긴 칸은 둘 다 shortcut image이며 stored noise를 공유한다. Response는 같은 image pair·ranking·k·noise에서 actual 정답 class 확률에서 CF 확률을 뺀 값이다. 예를 들어 고양이 image pair 한 장의 같은 칸을 두 채움으로 비교한다. ROAD 점수는 확률이 아니라 정답 여부의 평균이며 낮을수록 충실하다.

A는 체커보드 구성을 바꿔 모델을 학습하는 갈래다. A1은 한 덩어리의 2·4·9색 조건이다. B1은 GC·GGC·블록 random·random의 모양과 자리를 비교한다. IG는 기준선으로 함께 측정한다. 공식 판정과 고정 예측은 GC·IG·GGC·블록 random을 대상으로 한다. 아래 모양·자리 대비는 IG 대신 random을 쓴다.

**(확인됨)** CIFAR-10 대상 class 3의 test image pair 1,000개를 썼다. 주 조건 모델(main) 4개와 watermark 없이 학습한 negative control model(NC) 4개를 모두 사용했다. 같은 A1 2색 모델과 사진을 재사용했다. 새 학습은 없다. GC·IG는 같은 모델·사진의 A1 출력을 다른 고정 구간으로 다시 집계한다. 독립적인 새 검증으로 세지 않는다. GGC와 블록 random이 추가 비교다.

주 조건은 pc 100%, 오른쪽 아래 12×12의 2색 체커보드(checkerboard), α 0.3, σ 0.01이다. 두 색의 RGB는 (255, 96, 33)과 (1, 160, 223)이다. pc는 watermark와 대상 class의 상관 비율이다. α는 watermark를 섞는 세기다. σ는 stored noise의 크기다. 모델은 CIFAR stem의 ResNet-18이며 CAM 층은 layer4다. 채움 계산·저장은 float64이고 모델 입력만 float32다. 블록 random은 GC와 같은 해상도의 블록 격자에 난수 중요도를 준다. 학습된 설명 방법이 아닌 대조 ranking이다.

Gate는 main에서 대상 class 사진의 watermark를 제거했을 때 예측이 바뀌는 비율이며 0.80 이상이어야 한다. NC에서는 대상이 아닌 사진이 watermark 때문에 대상 class로 바뀌는 비율이 0.05 이하여야 한다. 등록 최소 통과 수는 main 3개·NC 3개이고 실제로는 4개·4개가 통과했다.

고정 summary range는 k = 5, 6, 7, 9, 10, 11, 12, 13, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30%의 22개다. 측정 noise seed는 2, 3이다. k와 noise seed를 먼저 평균하고 모델과 공통 image pair ID를 독립으로 다시 뽑는 crossed bootstrap 5,000회(seed 0)를 사용했다. 아래 측정값·대비는 미보정 95% percentile 구간이며 동등성 검사는 등록된 90% 구간과 ±3.00%p를 쓴다. 기준이나 고정 예측 관계를 바꾸거나 다시 맞추지 않았다.

## 공통 구간의 확률과 response

확률은 0–1 단위, 확률 차이인 response는 percentage points(%p)로 표시한다. 공통 구간 response(common-window response)는 모든 ranking에서 같은 고정 k 22개와 측정 noise seed를 평균한다. random은 보조 ranking이며 공식 네 방법 판정의 대상이 아니다.

| ranking | CF 확률 | actual 확률 | 공통 구간 response (%p), 95% CI |
|---|---:|---:|---:|
| Grad-CAM (GC) | 0.17019 | 0.16116 | -0.903 [-1.644, -0.185] |
| Integrated Gradients (IG) | 0.30798 | 0.18014 | -12.784 [-16.295, -9.203] |
| Guided Grad-CAM (GGC) | 0.02974 | 0.01715 | -1.259 [-2.122, -0.427] |
| 블록 random | 0.86967 | 0.86543 | -0.424 [-0.863, +0.004] |
| random ranking | 0.96886 | 0.94387 | -2.499 [-3.268, -1.781] |

## 고정 예측과 측정

되돌아온 몫(restored share, R)은 지운 shortcut 신호 방향으로 돌아온 성분의 비율이다. 지운 watermark 칸에서 shortcut image와 clean image의 RGB 차이를 원래 신호로 잡는다. Leaked part를 원래 신호에 투영한다. 부호 있는 투영 길이를 원래 신호 길이로 나눈다. Watermark가 일부만 지워진 사례를 평균한다. 원래 신호의 크기가 0인 사례는 제외한다. R에는 CI가 없다. 후보 88,000개는 모델 4개, image pair 1,000개, k 22개의 조합이다. Noise를 넣기 전의 성분을 쓰므로 noise seed 두 개를 후보 수에 곱하지 않는다. Ranking마다 유효 사례가 다르다. CF 확률은 전체 공통 구간을 평균하므로 R과 집계 대상이 다르다. 기호 정의는 [실험 문서](../../docs/experiment.md#1-질문과-측정-원리)에 있다.

여유(room)는 평균 CF 확률이 1까지 올라갈 수 있는 양이다. 공통 구간의 평균 actual 확률에서 평균 CF 확률을 뺀 뒤 이 여유로 나눈 값이 여유 대비 response(response over room)다. 사례별 비율을 먼저 평균하지 않는다. 예측은 R에 고정 기울기 1.013을 곱하고 절편 0.019를 더한다. 이 예측값에 여유를 곱해 response를 예측한다. 그 값을 CF 확률에 더해 actual 확률을 예측한다. 아래 정규화 절대 오차는 비율 단위이며 %p가 아니다.

| ranking | R (유효 사례 수) | actual 확률 예측→측정 | response 예측→측정 (%p) | 여유 대비 response 예측→측정 | 정규화 절대 오차 |
|---|---:|---:|---:|---:|---:|
| Grad-CAM (GC) | 0.14929 (64,046) | 0.31144→0.16116 | +14.126→-0.903 | 0.17023→-0.01088 | 0.18111 |
| Integrated Gradients (IG) | 0.07413 (87,996) | 0.37309→0.18014 | +6.511→-12.784 | 0.09409→-0.18473 | 0.27882 |
| Guided Grad-CAM (GGC) | 0.10062 (83,633) | 0.14707→0.01715 | +11.733→-1.259 | 0.12093→-0.01298 | 0.13391 |
| 블록 random | 0.14057 (55,688) | 0.89070→0.86543 | +2.104→-0.424 | 0.16140→-0.03256 | 0.19395 |

**(확인됨)** 네 방법의 여유 대비 response 평균 절대 오차는 0.19695로 등록 기준 0.10을 넘었다. 확률의 점추정치 순서 Spearman은 1.00으로 기준 0.80 이상이며 예측·측정 반전 쌍은 모두 0개다. 세 기준 중 크기 기준이 실패했으므로 전체 예측 검증은 실패다. 이 확률 기준 비교는 정답률과 Holm을 쓰는 공식 판정과 구분한다.

## 모양·자리·상호작용 대비

모양 대비는 GC·블록 random 평균에서 GGC·random 평균을 뺀다. 자리 대비는 GC·GGC 평균에서 블록 random·random 평균을 뺀다. 상호작용은 GC−GGC 차이에서 블록 random−random 차이를 뺀다. 세 대비 모두 같은 공통 구간 response로 계산했다.

| 대비 | 추정치 (%p) | 95% CI (%p) |
|---|---:|---:|
| 모양: 거친 맵−픽셀 맵 | +1.215 | [+0.908, +1.550] |
| 자리: 학습된 자리−무작위 자리 | +0.381 | [-0.255, +1.133] |
| 상호작용 | -1.719 | [-3.108, -0.756] |

**(해석)** 모양 대비는 GC·블록 random·GGC·random의 음의 response 사이의 차이다. 자리 대비 구간은 0을 포함한다. GGC는 GC와 정확히 같은 칸을 같은 비율로 지우지 않는다. 따라서 모양이나 자리만의 인과 효과를 단정하지 않는다. 단색 B1은 α 0.3 마젠타 watermark와 재사용한 main 12개·NC 4개를 썼다. 공통 k는 14개였다. 이번 run은 2색 watermark와 main 4개·NC 4개를 쓰며 공통 k는 22개다. 단색 B1의 모양 대비는 음수이고 이번 대비는 양수다. 모델·shortcut·고정 구간이 함께 달라졌으므로 색만 바꾼 인과 효과로 읽지 않는다.

## 공식 exposure response와 5행 판정

Exposure는 leaked part의 크기가 noise 기준보다 큰 k다. Step 5는 지운 영역의 RGB 전체 L2 크기를 쓴다. Noise 기준은 지운 RGB 성분 개수의 제곱근에 σ를 곱한 값이다. 사진별 leaked part 크기를 이 기준으로 나눈 비율을 평균한다. 등록 하한 1.0 이상인 ranking·k 목록을 delta-lock에 잠갔다. Actual 결과로 다시 고르지 않았다. 공식 response는 이 exposure k만 평균한다. GC는 공통 22개 중 16개만 exposure이다. 위 공통 구간 response와 다르다. IG·GGC·블록 random은 22개 전체가 exposure이며 점추정치와 95% CI가 일치한다. NC의 shortcut_first는 exposure k 8개에 한정한다.

| 방법 | exposure k 수 | 공식 response (%p), 95% CI |
|---|---:|---:|
| Grad-CAM (GC) | 16 | -1.242 [-2.260, -0.254] |
| Integrated Gradients (IG) | 22 | -12.784 [-16.295, -9.203] |
| Guided Grad-CAM (GGC) | 22 | -1.259 [-2.122, -0.427] |
| 블록 random | 22 | -0.424 [-0.863, +0.004] |

**(확인됨)** Gate와 summary range 기준을 충족했고 CF에서 순서가 확실한 쌍(order-certain pair)은 6개다. CF에서 GC−IG ROAD 점수 차이는 −13.909%p, 95% CI [−21.115, −7.510]이다. Actual 차이는 −1.547%p, 95% CI [−6.239, +1.803]로 0을 포함한다. 공식 반전 쌍은 0개다. Actual 순서가 확실하게 유지됐다는 뜻이 아니다.

공식 [판정표](../../docs/experiment.md#4-지표와-판정-규칙)는 위에서 처음 성립하는 행을 택한다. 아래는 등록 기준을 이번 결과에 적용한 요약이다. 기준 자체를 새로 정하지 않았다.

| 행 | 처음 성립해야 하는 조건 | 이번 결과 |
|---|---|---|
| 0 | Gate 미달, k 8개 미만, CF 순서 확실 쌍 6개 미만 중 하나 | Gate 통과 모델은 main 4개·NC 4개다. k 22개와 확실 쌍 6개도 최소 기준을 통과했다. 해당하지 않는다. |
| 1 | Holm 반전 한 쌍 이상이며 단조·placebo·NC 조건 모두 통과 | 반전이 없다. 단조·placebo 조건도 실패했다. |
| 2 | Holm 반전 한 쌍 이상 | 반전이 없어 해당하지 않는다. |
| 3 | 공식 네 ranking 각각의 response 90% CI가 모두 ±3.00%p 안 | IG의 90% CI가 [−15.810, −9.734]%p이므로 실패했다. |
| 4 | 한 ranking 이상의 양의 response를 Holm 후 확인하고 확실 쌍의 반전이 없음 | 양의 response가 확인된 ranking이 없다. |
| 5 | 0–4행 중 성립하는 행이 없음 | 해당한다. |

단조 조건은 네 ranking 모두에서 두 95% 하한이 양수여야 한다. 하나는 scale 0.5의 response다. 다른 하나는 scale 1에서 0.5를 뺀 response 차이다. Placebo 조건도 네 ranking 모두에서 성립해야 한다. Placebo response의 90% CI가 ±3.00%p 안에 들고 actual−placebo 차이의 95% 하한이 양수여야 한다. NC 조건은 shortcut_first와 random에서 두 scale의 response 90% CI가 모두 같은 범위 안에 들어야 한다. 원문 수치와 판정 입력은 [공식 summary](tables/official-summary.json)와 [공식 verdict](tables/official-verdict.json)에 있다.

Leaked part는 noise를 제외했을 때 actual 채움과 CF 채움의 차이다. Scale은 CF 채움에 더하는 이 성분의 배수이며 stored noise는 바꾸지 않는다. 등록한 증가 방향과 달리 네 방법 모두 scale 1에서 0.5를 뺀 response 차이의 95% 상한이 0보다 작다. 원문 구간은 [공식 summary](tables/official-summary.json)의 condition_intervals에 있다.

Placebo는 초록 watermark를 같은 NLI에 통과시키고 erased region의 RGB 전체 L2 norm을 actual leaked part와 맞춘 성분이다. IG의 placebo response 90% CI는 [−5.384, −0.714]%p로 ±3.00%p 안에 들지 않는다. 다른 세 방법의 placebo 동등성 구간은 범위 안에 들지만 actual−placebo 차이의 양의 95% 하한 조건은 네 방법 모두 통과하지 못했다. NC의 두 scale은 등록 평탄 조건을 통과했다.

**(해석)** 이 결과는 등록된 상승 예측의 실패와 ROAD 순서의 불확실성을 보여 준다. Watermark가 원인이 아니라고 입증하거나 다른 shortcut·자연 특징으로 일반화하지 않는다. 결론은 pc 100%의 이번 설정에 한정한다.

## 그림과 저장된 수치

![공식 Step 8 결과](figures/official-leaked-part-scales.png)

![공통 구간 response와 GC–IG ROAD 순서](figures/joint-report.png)

![등록 모양·자리 대비](figures/cam-contrasts.png)

보조 그림의 response·대비 축은 확률 단위다. 0.01은 1%p다.
R은 되돌아온 몫의 조건부 점추정치다. R에는 CI가 없다.
[report.json](tables/report.json)은 보존한 보조 측정값이다.
[metrics.csv](tables/metrics.csv), [contrasts.csv](tables/contrasts.csv), [order.csv](tables/order.csv), [predictions.csv](tables/predictions.csv), [paired-means.csv](tables/paired-means.csv)는 수치 표다.
[고정 예측](tables/frozen-prediction.json)과 [등록 설정](tables/registered-settings.json)을 함께 보존했다.
[공식 summary](tables/official-summary.json), [공식 verdict](tables/official-verdict.json), [출처 기록](tables/source-provenance.json)은 원본 바이트다.
[bundle-sha256.json](tables/bundle-sha256.json)은 보존 자료와 생산 코드의 SHA-256이다.

## 원본과 재현

최종 실험 원본은 [280f944dbdb42f7c2a36ec31432b0e872550e198](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/280f944dbdb42f7c2a36ec31432b0e872550e198)다. 보고서 커밋은 이 원본 뒤에 자료만 추가한다.

- [실험 산출물](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/280f944dbdb42f7c2a36ec31432b0e872550e198/out/cc-k2-b1)
- [공식 summary](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/280f944dbdb42f7c2a36ec31432b0e872550e198/out/cc-k2-b1/analysis/summary.json)
- [공식 verdict](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/280f944dbdb42f7c2a36ec31432b0e872550e198/out/cc-k2-b1/analysis/verdict.json)
- [고정 설정](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/280f944dbdb42f7c2a36ec31432b0e872550e198/configs/prereg.yaml)
- [runs/cc-k2-b1/delta-lock](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/3542a06ea6463e00de39ca5748e103c7d2556984) → `3542a06ea6463e00de39ca5748e103c7d2556984`
- [runs/cc-k2-b1/prereg-v1](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/e4157428e2522c7654c5ea6c8b85e1a5f4123e0c) → `e4157428e2522c7654c5ea6c8b85e1a5f4123e0c`
- [runs/cc-k2-b1/prereg-v2](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/7ea85fcdb744bdb7eb1a7e129706b3deec2e0828) → `7ea85fcdb744bdb7eb1a7e129706b3deec2e0828`

저장된 집계값 재현은 저장소 루트에서 실행한다. 저장소의 `uv.lock` 환경이 필요하다.
출력은 보존한 보고서 밖의 새 경로로 지정한다.

```sh
uv run python reports/cc-k2-b1/scripts/replay.py --output /tmp/cc-k2-b1-replay
```

이 명령은 보존 해시를 확인한다. 고정 예측의 크기·Spearman·반전 검사를 다시 계산한다.
저장된 집계값에서 CSV 다섯 개와 보조 PNG·PDF를 다시 만든다.
CSV는 보존본과 바이트로 비교한다. 원래 bootstrap CI를 다시 추출하지 않는다.
학습·NLI 채점·공식 Step 8·9 판정은 재실행하지 않는다.

[현재 보조 분석기](scripts/checker_cam_report.py)는 Spearman 경계가 수정된 생산 코드다.
원시 점수에서 보조 통계를 다시 계산하려면 최종 원본 저장소와 등록 태그 세 개가 필요하다.
전체 `maps/`, CF shard 84개, actual shard 192개, 두 manifest와 등록 metadata가 필요하다.
고정 예측도 원본 경로에 보관해야 한다. 큰 map·shard는 Git에 없다.
등록 저장소의 `origin`에서는 잠금 태그를 조회할 수 있어야 한다.
출력은 frozen `out/` 밖에 둔다. Moana에서는 계산 노드 할당 안에서만 Python을 실행한다.

```sh
uv run python reports/cc-k2-b1/scripts/checker_cam_report.py \
  --run 'A x B1 2-color' /absolute/registration-repository /absolute/artifacts/out/cc-k2-b1 \
  --output /tmp/cc-k2-b1-raw-report
```

원본 Step 7 self-check 기록은 100행, 최대 차이 6.66e−16, 허용 1e−9다.
이는 전체 road row를 직접 비교한 횟수가 아니다.
보조 분석기는 원래 생산 시 두 manifest와 등록된 main 측정 격자를 검사했다.
이번 집계값 재현은 원시 shard 검사를 대신하지 않는다.
