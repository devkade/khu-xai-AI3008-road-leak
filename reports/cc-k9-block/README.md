# 9색 한 덩어리: 채점 결과와 고정 예측 비교

(확인됨) 이 문서의 위치는 `reports/cc-k9-block/README.md`입니다.
데이터는 CIFAR-10입니다.
대상 class는 3번 고양이입니다.
모델은 `resnet18_cifar`입니다.
[잠근 설정과 palette](../../configs/prereg.yaml), [checkpoint와 학습 seed](../../out/cc-k9-block/models/checkpoints.json), [일반화 사전 등록](../../docs/generalization-prereg.md)이 실험 식별 기준입니다.
재현 명령은 이 보고서를 포함한 `run/cc-k9-block` checkout을 기준으로 합니다.
Python 의존성 설치는 [저장소 설치 안내](../../README.md)를 따릅니다.
delta-lock은 actual 점수를 보기 전에 판정 기준을 잠근 시점입니다.
본문의 A1은 색 배열 조건 비교입니다.
B1은 CAM 설명 방법 확장의 첫 조건입니다.
네 방법의 공식 exposure response는 공통 예측 비교와 같은 k 4~17을 사용합니다.
따라서 이 조건에서는 두 집계의 response와 CI가 같습니다.

α 0.3의 9색 한 덩어리 조건에서 네 attribution method의 R은 모두 양수였지만, actual의 정답 class 확률은 counterfactual보다 모두 낮았습니다. 등록된 고정 관계는 네 method 모두 양의 response를 예측했습니다. 여유 대비 response의 평균 절대 오차는 **0.3011**로, 등록 기준 ≤0.10를 충족하지 못했습니다. **(확인됨: 잠긴 예측과 완성된 Step 7 점수)**

32×32 사진의 오른쪽 아래 12×12 칸에 3×3 타일을 반복한 9색 watermark를 α 0.3으로 섞은 조건입니다. 같은 원사진과 shortcut image를 image pair로 묶고, 지운 칸을 clean image의 NLI 풀이로 채운 counterfactual과 shortcut image의 NLI 풀이로 채운 actual(scale 1)을 비교합니다. 두 입력은 남긴 칸의 shortcut image와 stored noise를 공유합니다.

NLI(noisy linear imputation)는 남긴 칸의 이웃 관계로 지운 칸의 값을 푸는 선형 채움입니다. ROADcf와 ROADact는 각각 counterfactual과 actual에서 정답 여부를 summary range에 걸쳐 평균한 ROAD 점수입니다.

## R과 response

response는 actual(scale 1)에서 counterfactual의 정답 class 확률을 뺀 값입니다. 표의 response 단위는 확률의 %p이며 정답률 변화가 아닙니다. R은 지운 watermark 칸에서 leaked part를 원래 watermark 신호 방향으로 투영해 얻은 되돌아온 몫의 등록 집계점입니다. R에 신뢰구간을 붙이지 않습니다.

| method | 등록 R | 예측 response (%p) | 측정 response와 95% 구간 (%p) |
|---|---:|---:|---:|
| IG | 0.1676 | +9.28 | -11.82 [-13.09, -10.63] |
| Guided Backprop | 0.1207 | +13.35 | -2.29 [-3.04, -1.52] |
| Saliency | 0.1208 | +4.86 | -6.85 [-7.58, -6.02] |
| Grad-CAM | 0.1408 | +10.64 | -7.10 [-9.41, -5.11] |

random은 R 예측 대상에서 제외된 기준선입니다. 이 실행의 원래 method 세트를 보고한 것이며 B1의 Guided Grad-CAM·block random 비교 결과는 아닙니다.

### 절대 확률과 크기 오차

아래 확률은 0~1 단위입니다. Spearman은 예측 actual 확률과 실측 actual 확률의 순서에 적용하며 response 순위에 적용한 값이 아닙니다. 두 확률의 순서는 모두 Guided Backprop < Grad-CAM < IG < Saliency입니다.

| method | counterfactual P | 예측 actual P | 실측 actual P | 여유 대비 response 절대 오차 |
|---|---:|---:|---:|---:|
| IG | 0.5083 | 0.6011 | 0.3901 | 0.4291 |
| Guided Backprop | 0.0546 | 0.1881 | 0.0317 | 0.1655 |
| Saliency | 0.6559 | 0.7045 | 0.5874 | 0.3404 |
| Grad-CAM | 0.3417 | 0.4481 | 0.2706 | 0.2696 |

method별 counterfactual 확률을 p라고 하면 여유는 `1 − p`, 고정 예측의 여유 대비 response는 `1.013 × R + 0.019`, 예측 actual 확률은 `p + (1 − p) × (1.013 × R + 0.019)`입니다. 실측 여유 대비 response는 `(실측 actual P − p) / (1 − p)`이고, 크기 오차는 이 값과 고정 예측의 차이의 절댓값입니다. 네 method의 오차를 같은 가중치로 평균한 0.3011은 무차원 비율이며 확률의 %p가 아닙니다.

## 예측과 method order

- 여유 대비 response 평균 절대 오차: 0.3011, 크기 기준 ≤0.10 미달. 위 표의 네 오차를 평균한 무차원 값입니다.
- 예측·실측 **actual 정답 class 확률** 순서의 Spearman: 1.00, 기준 ≥0.8 충족. response 순위의 일치도를 뜻하지 않습니다.
- 확률 기준 반전은 counterfactual 정답 class 확률의 method 순서를 기준으로 판단합니다. 반전 예측 0쌍, 관측 0쌍으로 일치합니다.
- 세 조건을 모두 충족한 것은 아닙니다. 관계의 기울기·절편은 다시 맞추지 않았습니다. 체커 조건은 등록대로 탐색 비교로 남깁니다.
- 정답률 기반 판정에서도 순서가 확실한 여섯 쌍의 반전은 없습니다. 그림의 GC–IG order margin 0.1239는 정답률 차이의 **+12.39%p**에 해당하며 95% 구간은 [+1.56, +20.93]%p입니다. 그림은 이 대표 쌍을 표시합니다.

쌍 A/B의 order margin은 `sign(ROADcf(A) − ROADcf(B)) × (ROADact(A) − ROADact(B))`입니다. counterfactual 점수 차이의 95% 구간이 0을 포함하지 않는 쌍만 순서가 확실하다고 정합니다. 이번 여섯 쌍은 모두 그 counterfactual 구간이 0을 제외해 잠금에 포함됐습니다. 음의 margin은 그 기준 순서의 반전이며, 이번 여섯 쌍의 actual 기반 margin 구간은 모두 양수입니다.

| method 쌍 | order margin (정답률 %p) | 95% 구간 (정답률 %p) |
|---|---:|---:|
| grad_cam / guided_backprop | +25.30 | [+21.50, +28.59] |
| grad_cam / integrated_gradients | +12.39 | [+1.56, +20.93] |
| grad_cam / saliency | +33.08 | [+16.23, +49.62] |
| guided_backprop / integrated_gradients | +37.69 | [+28.84, +46.45] |
| guided_backprop / saliency | +58.38 | [+41.51, +75.53] |
| integrated_gradients / saliency | +20.69 | [+11.26, +32.08] |

![등록 R과 공통 summary range의 response, GC–IG order margin](figures/joint-report.png)

왼쪽은 정답 class 확률 차이와 그 95% 구간, 오른쪽은 정답률 기반 GC–IG order margin과 그 95% 구간입니다. 그림의 response와 order margin은 0~1 확률·정답률 차이 단위이며 0.01이 1%p입니다. 본문 표는 이를 100배한 %p로 표시했습니다. 각 모델·image pair에서 k 14개와 noise seed 두 개를 먼저 평균하고, 모델 네 개와 공통 image pair 1,000개에 같은 가중치를 둡니다. bootstrap은 모델과 사진 축을 독립으로 재표집하고 같은 draw의 사진 목록과 method 간 짝지음을 공유합니다.

## 등록 판정표 결과

공식 Step 9 결과는 **판정 5**입니다. 등록된 판정표에서 맞는 행이 없으므로 어떤 구간과 조건이 걸렸는지 보고합니다. 설계 미충족으로 멈춘 실행은 아닙니다.

- 반전 조건은 order margin의 95% 상한 <0과 여섯 쌍의 Holm 보정(α=0.05)을 적용합니다. 반전 쌍은 없습니다. 양의 response 조건은 95% 하한 >0과 네 method의 Holm 보정(α=0.05)을 적용하며 통과 method는 없습니다.
- equivalence bound ±0.03은 확률 단위이며 **±3%p**입니다. IG·Saliency·Grad-CAM의 response 90% 구간은 이 범위 안에 들지 않습니다. Guided Backprop은 [-2.93, -1.62]%p로 범위 안입니다. 따라서 모든 method에서 response가 없다는 판정도 할 수 없습니다.
- 단조 조건 미충족, placebo 평탄 조건 미충족, negative control model 평탄 조건 충족. 등록된 원인 귀속 조건을 모두 충족한 것은 아닙니다. 아래에 각 조건의 구간을 표시합니다.
- 이번 관측은 양의 R만으로 response의 방향과 크기를 설명하지 못한다는 사례입니다. 어느 다른 성분이 음의 response를 만드는지는 이 결과만으로 식별하지 않습니다. **(해석)**

### 원인 귀속 조건의 저장 구간

단조 조건은 scale 0.5 response의 95% 하한과 `(scale 1 − scale 0.5)` response 차이의 95% 하한이 모두 0보다 커야 합니다. placebo 조건은 그 response의 90% 구간이 ±3%p 안이고 `(scale 1 − placebo)` response 차이의 95% 하한이 0보다 커야 합니다. 아래 구간 단위는 모두 정답 class 확률의 %p입니다.

| method | scale 0.5 response 95% | scale 1 − 0.5 차이 95% | placebo response 90% | scale 1 − placebo 차이 95% |
|---|---:|---:|---:|---:|
| IG | [-6.76, -5.78] | [-6.42, -4.68] | [-9.39, -2.05] | [-11.98, -1.47] |
| Guided Backprop | [-1.85, -0.97] | [-1.27, -0.49] | [-1.23, +1.09] | [-4.03, -0.58] |
| Saliency | [-3.92, -2.93] | [-3.96, -2.82] | [-6.35, -1.05] | [-5.88, -0.82] |
| Grad-CAM | [-5.19, -2.95] | [-4.22, -2.08] | [-0.89, +1.00] | [-10.33, -4.30] |

negative control model의 평탄 조건은 shortcut_first와 random의 scale 0.5·1 response 90% 구간이 각각 ±3%p 안이어야 합니다. 평탄은 이 동등성 기준의 충족을 뜻하며 정확히 0이라는 주장이 아닙니다.

| 조건 | ranking | response 90% 구간 (확률 %p) |
|---|---|---:|
| actual-s0.5 | shortcut_first | [-0.10, +0.05] |
| actual-s0.5 | random | [-0.03, +0.25] |
| actual-s1 | shortcut_first | [-0.10, +0.16] |
| actual-s1 | random | [+0.04, +0.43] |

## 범위와 근거

- 주 조건 pc=100%, α=0.3, σ=0.01의 9색 한 덩어리에 한정합니다. main 모델 4개 전부, 공통 대상 class test 1,000장, k 4~17의 14개 눈금, noise seed 2·3을 사용했습니다.
- bootstrap 5,000회, seed 0. 사진·모델 축을 나누며 k·noise 눈금을 독립 표본으로 세지 않습니다.
- Step 7의 actual·placebo 전체 산출물은 main의 264조각·10,296,000행과 대조 모델의 168조각·6,552,000행을 합한 **432조각·16,848,000행**입니다. main은 모델 4개×ranking 11개×noise 2개×채움 3개, 대조는 모델 4개×ranking 7개×noise 2개×채움 3개이며, 각 조각은 사진 1,000장×전체 k 39개입니다. [전체 ranking·조건 구성](tables/inventory.json)을 보관했습니다.
- 본문의 네 method 비교는 main 모델의 summary k 14개에서 scale 1의 448,000행과 짝이 되는 counterfactual 448,000행을 사용합니다. 기준선 random까지 포함한 보조 집계는 합계 1,120,000행입니다. 전체 Step 7 행 수에는 counterfactual이 포함되지 않습니다.
- Step 7 self-check: 100행, 최대 차이 5.55e-16, 허용 오차 1e-09.
- 잠금 `c0fdc5dccbfb5cbd9f0fa4d48f1ea2417cd39edb`, 완성 실행 커밋 `869e8448ed32ebebe6990554edf5869b9b1fa822`. 원래 실행은 Moana origin의 `run/cc-k9-block`에 보관했습니다.
- [공식 판정 JSON](tables/official-verdict.json), [공식 조건 구간 JSON](tables/official-summary.json), [보조 집계 JSON](tables/report.json), [method별 값 CSV](tables/metrics.csv), [예측 비교 CSV](tables/predictions.csv), [paired means CSV](tables/paired-means.csv), [PDF 그림](figures/joint-report.pdf).
- [본 학습 gate 원문](../../out/cc-k9-block/models/gate.json), [등록된 방법](../../docs/experiment.md).


## 보관과 재현

(확인됨) 완성 실행 원문은 [source commit](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/869e8448ed32ebebe6990554edf5869b9b1fa822/out/cc-k9-block)에서 확인합니다.

[잠근 예측](tables/frozen-prediction.json)과 [잠금 기록](tables/lock.json)을 함께 보관합니다.
[보관 파일 SHA-256](tables/archive-provenance.json)은 그림과 표의 출처를 기록합니다.

저장소 루트에서 아래 명령을 실행합니다.
출력 경로는 보고서 폴더 밖으로 지정합니다.

```sh
PYTHONPATH=src .venv/bin/python reports/cc-k9-block/scripts/replot.py --output /tmp/cc-k9-block-replot
```

이 명령은 저장된 보조 집계 `tables/report.json`에서 그림을 다시 그립니다.
학습, 점수 산출, bootstrap, 공식 판정을 다시 실행하지 않습니다.
공식 값은 `out/cc-k9-block/analysis/summary.json`과 `verdict.json`을 읽어 보관 사본과 비교합니다.
원점수 재집계에는 git이 무시하는 parquet shard와 map 파일이 별도로 필요합니다.
그 경로는 `scripts/checker_cam_report.py`가 담당합니다.
해당 코드는 검증된 보고서 생성기 snapshot입니다.

