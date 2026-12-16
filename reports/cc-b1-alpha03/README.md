# B1 α 0.3 측정 결과

**(확인됨)** 공식 판정(verdict)은 **2행: 방법 간 순서(method order)가 바뀐다. 원인은 아직 모른다.** 정답률 기준으로 순서가 확실한 쌍(order-certain pair) 6개 중 1개인 GC–IG가 뒤집혔다. 사전 등록한 모양 대비는 -3.41 percentage points(%p), 95% 신뢰구간(confidence interval, CI) [-6.70, -0.28]로 **음의 방향에서 0을 제외**했다. 등록 규칙에 따라 B3를 먼저 실행할 근거이며, 거친 맵의 response가 더 크다는 근거가 아니다.

**(확인됨)** 고정 예측의 여유 대비 response 평균 절대 오차는 0.05232, 확률 순서의 Spearman은 0.80였으나 반전 쌍 예측은 실패했다. GGC와 block_random은 새 예측 대상이고, GC와 IG는 보정(calibration)에 이미 쓴 `ext-alpha03`의 재사용 기준선이다. 네 방법의 요약을 독립적인 새 검증 네 건으로 세지 않는다.

## 질문과 측정 범위

ROAD가 설명 방법(attribution method)을 올바르게 비교하는지 확인한다. Image pair는 같은 원본 사진(clean image)과 shortcut을 넣은 사진(shortcut image)의 묶음이다. k는 이미지 전체 픽셀에서 지우는 비율이며 각 ranking의 앞쪽 k%를 지운 칸(erased region)으로 삼는다. NLI(noisy linear imputation)는 8개 이웃의 선형 조건을 풀고 저장한 잡음(stored noise)을 더하는 채움이다. Counterfactual imputation은 clean image에서, actual imputation은 shortcut image에서 지운 칸의 값을 구하며 남긴 칸은 둘 다 shortcut image다. Response는 같은 erased region과 stored noise에서 actual 확률에서 counterfactual 확률을 뺀 값이다. 예를 들어 고양이 image pair 한 장의 같은 칸을 두 채움으로 비교한다. ROAD 점수는 확률이 아니라 정답 여부의 평균이며 낮을수록 충실하다.

**(확인됨)** CIFAR-10 대상 class 3의 test image pair 1,000개, 주 조건 모델(main) 12개와 negative control model(NC) 4개 전부를 사용했다. 모델은 `ext-alpha03`에서 재사용했다. 주 조건은 pc 100.00%, 오른쪽 아래 12×12 마젠타 watermark, α 0.3, σ 0.01이다. B1은 체커보드 새 학습 결과가 아니라 CAM 비교다.

pc는 watermark와 대상 class의 상관 비율, α는 watermark를 섞는 세기, σ는 NLI 풀이 뒤 더하는 stored noise의 크기다. 모델은 CIFAR stem의 ResNet-18이다. 채움 계산·저장은 float64, 모델 입력만 float32를 썼다. Block_random은 GC와 같은 해상도의 블록 격자에 난수 중요도를 준 대조 ranking이며, 등록 tie seed와 image pair ID로 고정한다.

고정 summary range는 k = 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20%의 14개이고, 측정 noise seed는 2, 3이다. k와 noise seed를 먼저 평균하고, 모델과 모든 모델에 공통인 image pair ID를 독립으로 다시 뽑는 crossed bootstrap 5,000회(seed 0)를 사용했다. 아래 대비와 측정 CI는 95% percentile 구간이며, 동등성 검사만 등록된 90% 구간과 ±3.00%p를 쓴다. 기준·평균 구간·예측 관계를 바꾸거나 다시 맞추지 않았다.

Gate는 main에서 대상 class 사진의 watermark를 제거했을 때 예측이 바뀌는 비율이며 기준은 0.80 이상이다. NC에서는 대상이 아닌 사진이 watermark 때문에 대상 class로 바뀌는 비율이 0.05 이하여야 한다. 최소 통과 수는 main 8개·NC 3개이며 실제로는 12개·4개가 통과했다. 순서가 확실한 쌍은 CF ROAD 점수 차이의 95% 구간이 0을 포함하지 않는 쌍이다.

## 공통 구간의 확률과 response

**(확인됨)** 공통 구간 response(common-window response)는 모든 ranking에서 같은 고정 k와 noise seed 전체를 평균한다. 공식 response는 summary range 안에서 해당 ranking의 leaked part가 noise보다 큰 exposure k만 평균한다. 이번 공식 판정 대상 네 방법은 exposure k가 공통 구간 전체와 같아 점추정치가 일치한다. 이것은 정의가 같다는 뜻이 아니다. NC의 shortcut_first는 exposure k가 일부라 공식 response를 공통 구간 평균과 섞지 않는다. random은 보조 ranking이며 공식 네 방법 판정의 대상이 아니다.

Leaked part는 noise를 제외했을 때 actual 채움과 CF 채움 사이의 차이이다. Scale은 이 성분을 CF 채움에 더할 때 곱하는 배수이므로 0.5는 절반, 1은 전체를 더한다. Stored noise는 scale과 함께 바꾸지 않는다. Exposure 목록은 Step 5의 ranking·k별 leaked part/noise 크기 비와 등록 기준 1.0으로 정해 delta-lock에 잠갔으며, actual 결과로 다시 고르지 않았다.

Placebo는 같은 erased region에서 초록 watermark를 같은 NLI에 통과시켜 얻은 성분이다. 각 비교 사례에서 erased region의 RGB 전체 L2 norm을 actual leaked part와 맞춘 뒤 CF 채움에 더했다. 따라서 여기서 같은 크기란 픽셀 수나 색 값의 크기가 아니라 이 L2 norm을 뜻한다.

확률은 0–1 단위로, 확률 차이인 response는 percentage points(%p)로 표시한다.

| ranking | CF 확률 | actual 확률 | 공통 구간 response (%p), 95% CI |
|---|---:|---:|---:|
| Guided Grad-CAM (GGC) | 0.07490 | 0.55956 | +48.47 [+41.48, +55.02] |
| block_random | 0.94764 | 0.98824 | +4.06 [+3.38, +4.81] |
| Grad-CAM (GC) | 0.53422 | 0.92168 | +38.75 [+35.31, +42.47] |
| Integrated Gradients (IG) | 0.45021 | 0.94542 | +49.52 [+45.48, +54.12] |
| random ranking | 0.98682 | 0.99838 | +1.16 [+0.85, +1.50] |

## 잠금 전 예측과 측정

되돌아온 몫(restored share, R)은 지운 shortcut 칸에서 원래 shortcut 방향으로 돌아온 성분의 비율이다. R은 등록된 조건부 집계점이며 CI가 없다. 여유(room)는 CF 확률이 1까지 올라갈 수 있는 양이고, 여유 대비 response(response over room)는 response를 그 여유로 나눈 값이다. 아래 정규화 값과 절대 오차는 비율 단위이며%p가 아니다.

**(확인됨)** 잠근 관계의 기울기 1.013, 절편 0.019를 그대로 썼다. R은 shortcut을 전혀/전부 지운 경우와 지운 신호 크기가 0인 경우를 제외한다. 따라서 R의 유효 사례와 전체 공통 구간 확률의 집계 대상은 다르다. R 후보는 방법당 168,000개(모델×image pair×k, noise 배수 없음)이며, random의 R은 등록되지 않아 없다.

| 역할 / ranking | R (유효 사례 수) | actual 확률 예측→측정 | response 예측→측정 (%p) | 여유 대비 response 예측→측정 | 정규화 절대 오차 |
|---|---:|---:|---:|---:|---:|
| 새 대상 / Guided Grad-CAM (GGC) | 0.60002 (167,052) | 0.65477→0.55956 | +57.99→+48.47 | 0.62682→0.52390 | 0.10291 |
| 새 대상 / block_random | 0.78125 (87,984) | 0.99007→0.98824 | +4.24→+4.06 | 0.81041→0.77537 | 0.03504 |
| 재사용 보정 기준선 / Grad-CAM (GC) | 0.82998 (167,998) | 0.93468→0.92168 | +40.05→+38.75 | 0.85976→0.83185 | 0.02792 |
| 재사용 보정 기준선 / Integrated Gradients (IG) | 0.82756 (167,998) | 0.92156→0.94542 | +47.13→+49.52 | 0.85732→0.90072 | 0.04340 |

네 방법 평균 절대 오차 0.05232는 기존 기준 0.10 이하, Spearman 0.80는 0.80 이상을 충족했다. 예측 반전 쌍은 0개였으나 측정 확률은 GC–IG에서 반전되어 세 기준을 모두 충족하지 못했다. 이는 확률 기준의 기술적 비교이며 정답률·Holm 기반 공식 판정과 별개다. 보정 기준선도 포함한 이 요약으로 새 대상의 독립 검증 성공을 주장하지 않는다.

## B1의 등록 대비 세 가지

모양 대비는 GC·block_random 평균에서 GGC·random 평균을 뺀다. 자리 대비는 GC·GGC 평균에서 block_random·random 평균을 뺀다. 상호작용은 GC−GGC 차이에서 block_random−random 차이를 뺀다. 모두 같은 공통 구간 response로 계산했다.

| 대비 | 추정치 (%p) | 95% CI (%p) | 부호 |
|---|---:|---:|---|
| 모양: 거친 맵−픽셀 맵 | -3.41 | [-6.70, -0.28] | 음수 |
| 자리: 학습된 자리−무작위 자리 | +41.00 | [+36.58, +45.42] | 양수 |
| 상호작용 | -12.62 | [-18.85, -6.54] | 음수 |

**(해석)** 모양 대비가 음수이므로 이 네 ranking 구성에서는 거친 맵 평균 response가 픽셀 맵 평균보다 작았다. 구간이 0을 제외하면 B3를 우선한다는 등록 규칙은 방향에 관계없이 적용된다. GGC는 GC와 정확히 같은 칸을 같은 비율로 지우지 않으므로 이 대비를 순수한 모양의 인과 효과로 부를 수 없다. 자리 대비와 상호작용도 해당 ranking 구성 사이의 비교다. B3의 layer3·layer2·여러 층 평균 조건 세 가지를 모두 B2보다 먼저 실행한다. B2는 Grad-CAM++·Score-CAM 비교다.

## 공식 판정과 인과 귀속이 막힌 이유

[공식 Step 8 원본 그림](figures/official-leaked-part-scales.png)은 leaked part scale에 따른 크기·response·ROAD 점수를 보여 준다. 원본 PNG의 SHA-256이 공식 summary의 `figure_sha256`과 일치함을 확인했다.

**(확인됨)** [공식 verdict](tables/official-verdict.json)의 `verdict_inputs`에서 gate 통과, 순서가 확실한 쌍 6개, 순서 불확실 쌍 0개가 기록됐다. 따라서 설계 미충족인 0행에 걸리지 않는다. 정답률 기준 GC−IG 차이는 CF에서 +8.04%p, 95% CI [+1.33, +15.11], actual에서 -2.62%p, 95% CI [-3.92, -1.43]다. 공식 trace는 Holm 적용 뒤 GC–IG 한 쌍의 반전을 기록한다. 표의 CI 자체는 개별 95% 구간이다.

[전체 판정표](../../docs/experiment.md#판정)는 위에서 처음 맞는 행을 택한다. 반전이 있어도 1행은 단조·placebo·NC 조건이 전부 성립해야 한다. 이번 trace는 `monotone=true`, `placebo_flat=false`, `negative_control_flat=true`라 2행에 해당한다. 3행의 response 동등 또는 4행의 양의 response·반전 없음으로 바꾸어 읽지 않는다.

**막힌 검사는 placebo response의 동등성(`control_inside_bound`)이다.** 등록한 초록 placebo leaked part를 같은 크기로 더했을 때 아래 세 방법의 90% CI가 ±3.00%p 안에 들지 않았다. actual response−placebo response의 양의 95% 하한 검사는 네 방법 모두 통과했다.

| 방법 | placebo response (%p), 90% CI | 동등성 |
|---|---:|---|
| Guided Grad-CAM (GGC) | -3.34 [-4.81, -1.95] | 실패 |
| block_random | -1.13 [-1.50, -0.79] | 통과 |
| Grad-CAM (GC) | -11.21 [-12.85, -9.64] | 실패 |
| Integrated Gradients (IG) | -17.15 [-20.49, -13.74] | 실패 |

단조 검사는 네 방법 모두 통과했다. scale 0.5 response의 95% 하한 최솟값은 +2.01%p, scale 1−0.5 차이의 하한 최솟값은 +1.27%p였다. actual−placebo 차이의 95% 하한 최솟값도 +4.34%p로 양수였다. NC의 shortcut_first와 random은 두 scale의 90% CI가 모두 등록 동등 범위 안에 들어 통과했다. 조건별 원문 구간과 실패 trace는 [공식 summary](tables/official-summary.json)와 [출처 기록](tables/source-provenance.json)에 있다.

**(해석)** 순서 반전 관찰은 유지되지만, 학습된 watermark 정보가 그 원인이라고 귀속할 조건은 충족하지 않았다. 이는 watermark가 원인이 아니라고 입증한 것도 아니다. 새 기준이나 사후 맞춤 없이 이번 판정을 그대로 보고한다. 자연 특징이나 다른 shortcut 조건으로 일반화하지 않는다.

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

최종 실험 원본은 [8c00f18bc2af7b59b94973d91009f846c3ed6265](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/8c00f18bc2af7b59b94973d91009f846c3ed6265)다. 보고서 커밋은 이 원본 뒤에 자료만 추가한다.

- [실험 산출물](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/8c00f18bc2af7b59b94973d91009f846c3ed6265/out/cc-b1-alpha03)
- [공식 summary](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/8c00f18bc2af7b59b94973d91009f846c3ed6265/out/cc-b1-alpha03/analysis/summary.json)
- [공식 verdict](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/8c00f18bc2af7b59b94973d91009f846c3ed6265/out/cc-b1-alpha03/analysis/verdict.json)
- [고정 설정](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/8c00f18bc2af7b59b94973d91009f846c3ed6265/configs/prereg.yaml)
- [runs/cc-b1-alpha03/delta-lock](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/89a08a62b56a8f5b89b9972c5efd8000a075f310) → `89a08a62b56a8f5b89b9972c5efd8000a075f310`
- [runs/cc-b1-alpha03/prereg-v1](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/0a15764856dd3e02cd8168931d6c3b0bd9bd5ac8) → `0a15764856dd3e02cd8168931d6c3b0bd9bd5ac8`
- [runs/cc-b1-alpha03/prereg-v2](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/3110682495479d5a8733d67c17567847c27b447a) → `3110682495479d5a8733d67c17567847c27b447a`

저장된 집계값 재생성은 저장소 루트에서 실행한다. 저장소의 `uv.lock` 환경과 Python 의존성이 필요하다.
출력 폴더는 보존한 보고서 밖의 새 경로로 지정한다.

```sh
uv run python reports/cc-b1-alpha03/scripts/replay.py --output /tmp/cc-b1-alpha03-replay
```

이 명령은 보존 해시를 확인한다. 고정 예측의 크기·Spearman·반전 검사를 다시 계산한다.
저장된 집계값에서 CSV 다섯 개와 보조 PNG·PDF를 다시 만든다.
CSV는 보존본과 바이트로 비교한다. 원래 bootstrap CI는 다시 추출하지 않는다.
학습·NLI 채점·공식 Step 8·9 판정은 재실행하지 않는다.

[보존한 현재 보조 분석기](scripts/checker_cam_report.py)는 Spearman 경계가 수정된 생산 코드다.
원시 점수에서 보조 통계를 다시 계산하려면 해당 원본 run 저장소와 등록 태그 세 개가 필요하다.
전체 `maps/`, CF·actual parquet shard, 두 shard manifest, 등록 metadata와 고정 예측도 필요하다.
큰 map·shard는 Git에 없으므로 원래 보관소에서 준비해야 한다.
등록 저장소의 `origin`에서는 잠금 태그를 조회할 수 있어야 한다.
출력은 frozen `out/` 밖에 둔다. Moana에서는 계산 노드 할당 안에서만 Python을 실행한다.

```sh
uv run python reports/cc-b1-alpha03/scripts/checker_cam_report.py \
  --run 'cc-b1-alpha03' /absolute/registration-repository /absolute/artifacts/out/cc-b1-alpha03 \
  --output /tmp/cc-b1-alpha03-raw-report
```

## A1·단색 B1 기술적 비교

![A1 2색·A1 9색·단색 B1 비교](figures/a1-b1-comparison.png)

[PDF](figures/a1-b1-comparison.pdf), [CSV](tables/joint_a1_b1.csv), [원래 JSON 출처](tables/joint_a1_b1.json)을 함께 보존했다.
이 그림은 A1 2색, A1 9색, 단색 B1만 포함한다. 새 K2-B1은 포함하지 않는다.
모델 집단과 summary range가 다르다. R의 유효 사례도 ranking마다 다르다.
따라서 이 그림은 기술적 비교다. 효과를 합치거나 색만의 인과 효과로 읽지 않는다.
GC·IG의 기존 모델·보정 재사용은 독립적인 새 모델 검증이 아니다.
원래 JSON의 절대 경로는 생성 당시 출처다. 아래 명령은 보존한 세 report.json을 사용한다.

```sh
uv run python reports/cc-b1-alpha03/scripts/joint_a1_b1.py \
  --report 'A1 · 2-color block' reports/cc-b1-alpha03/tables/cc-k2-block-report.json \
  --report 'A1 · 9-color block' reports/cc-b1-alpha03/tables/cc-k9-block-report.json \
  --report 'B1 · Solid CAM baseline' reports/cc-b1-alpha03/tables/report.json \
  --output /tmp/cc-b1-alpha03-comparison
```

생성 파일 이름은 `joint_a1_b1.png/pdf`다. 보존 그림은 `a1-b1-comparison.png/pdf`로 이름만 바꿨다.
비교 스크립트는 저장된 집계값만 읽는다. 원시 점수나 모델을 읽지 않는다.
PDF 생성 시각과 JSON 경로는 재생성 환경에 따라 다를 수 있다.
