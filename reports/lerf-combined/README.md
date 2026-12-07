# LeRF·결합 ROAD 점수에서도 method order 역전이 남는가

상태: **탐색 (exploratory)**. 사전 등록한 판정(verdict)을 바꾸지 않습니다. 2026-12-08 발표의 결론 문장
("ROAD는 k와 method에 따라 순서가 뒤집히지만 측정 설계가 견고성을 더한다")을 확인하려고, 같은 모델·map·사진·
noise로 지우는 순서만 뒤집어 LeRF 점수와 결합 점수를 냈습니다. (탐색)

## 1. 질문

기존 분석은 MoRF(most relevant first, 중요한 칸부터 지움)만 채점했습니다. 이 보고서는 같은 실행에서
LeRF(least relevant first, 덜 중요한 칸부터 지움)를 채점하고, 두 방향을 합친 결합 점수에서도
counterfactual 채움(원본 채움)과 실제 채움(watermark 채움) 사이의 method order 역전이 남는지 봅니다.
특히 요약 범위(summary range)의 MoRF에서 보인 Grad-CAM과 Integrated Gradients의 역전이 결합 점수에서도
남는지를 따로 적습니다.

## 2. 결합 점수의 정의와 출처

- pytorch-grad-cam의 `pytorch_grad_cam/metrics/road.py`, `ROADCombined.__call__`가 정의입니다
  (확인됨: 원문, https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/metrics/road.py).
  그 함수의 마지막 줄은 `return (scores_lerf - scores_morf) / 2`이고, 두 평균은 percentile
  {10, 20, 30, 40, 50, 60, 70, 80, 90}%에서 구합니다(같은 파일 `ROADMostRelevantFirstAverage`,
  `ROADLeastRelevantFirstAverage`). 이 보고서의 paper grid는 #86 §3과 맞춘 7개
  {10, 20, 30, 40, 50, 70, 90}이고, grad-cam 기본값의 9개(60·80 포함)는 result.json의 `paper9`에 함께 냅니다.
- 같은 식과 같은 LeRF 구현을 팀의 #86 §3(`reports/natural-image-nli-combined/README.md`, branch
  `origin/exp/natural-image-nli`)에서 가져왔습니다. 그 스크립트는 LeRF를 `erased_region(-attr, ...)`로
  지우고(289–296행), Combined를 `0.5 * (LeRF - MoRF)`로 계산합니다(577–582행). #86 §3의 결과는
  "Combined partly cancels the GC–IG bias but not fully"입니다: Grad-CAM L4 − IG는 σ 0.01에서
  +0.0449 [+0.036, +0.054], σ 0.10에서 +0.0437 [+0.036, +0.051]로 거의 유지되지만, L2 − IG와
  L4 − L3는 그 구간에서 95% CI 역전이 남습니다.
- Rong et al., ICML 2022 (arXiv:2202.00449)는 MoRF와 LeRF를 **따로** 보고합니다(Fig. 8). 결합 점수를
  정의하지 않고, 두 순서의 일치는 Spearman rank correlation으로 잽니다(Table 2: Noisy Linear Imputation
  재학습 0.61, 재학습 없음 0.58, fixed imputation 0.01). 본문은 "some inconsistencies still remain"이라고
  적습니다. 따라서 결합 점수의 1차 출처는 논문이 아니라 pytorch-grad-cam 구현과 팀의 #86 §3입니다.
- 우리 눈금은 대상 class 사진에서 정답 class의 정확도(accuracy)입니다. MoRF는 낮을수록, LeRF는 높을수록
  충실하고(논문 Fig. 8과 같은 방향), 결합 점수는 (LeRF − MoRF)/2라서 **높을수록 충실**합니다.
  grad-cam의 점수는 채운 뒤 confidence 변화라 부호가 반대이므로, 같은 식을 우리 눈금에 옮기면
  순서 판정의 방향만 뒤집힙니다.

## 3. 무엇을 돌렸나

- **ext-alpha03**: alpha 0.3, watermark 12×12, sigma 0.01, tie seed 0,
  모델 12개(main), 사진 1000장, noise seed [2, 3],
  요약 범위 [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], paper grid [10, 20, 30, 40, 50, 70, 90].
- **ext-checker2**: alpha 0.5, watermark 12×12, sigma 0.01, tie seed 0,
  모델 12개(main), 사진 1000장, noise seed [2, 3],
  요약 범위 [4, 5, 6, 7, 8, 9, 10, 11, 12, 13], paper grid [10, 20, 30, 40, 50, 70, 90].
- 같은 실행의 체크포인트·attribution map·사진·NLI·저장된 noise를 그대로 씁니다. LeRF는 map의 부호를 뒤집어
  같은 지우기 루프(`erased_region`)가 오름차순으로 지우게 한 것이고, 동점 처리용 tie draw는 같습니다
  (`tests/test_lerf_direction.py`).
- 실제 채움은 `verify_delta_lock(require_push=True)`가 발급한 clearance 뒤에 Step 7 코드(`ActualImputation`)로만
  만들었습니다. Moana `batch_ce_ugrad` GPU 1대로 두 run을 한 job에서 순차 실행했고(1시간 33분),
  alpha03 8.83M행 · checker2 6.91M행을 채점했습니다. negative control model은 채점하지 않았습니다(탐색).
- map은 이 실행의 `maps/<model>.json`에 커밋된 해시와 12개 모델 × 4 method 전부 일치하는 것을 재사용했습니다
  (실행 clone에 map npz가 남아 있지 않아, 같은 체크포인트·사진·method로 만든 `t3-<run>`의 npz를 해시로
  검증해 썼습니다).

## 4. 결과

### ext-alpha03

#### paper grid {10,20,30,40,50,70,90} (#86 §3)

| method | MoRF 원본 | MoRF watermark | LeRF 원본 | LeRF watermark | 결합 원본 | 결합 watermark |
|---|---|---|---|---|---|---|
| GC (grad_cam) | 0.119 [0.112, 0.126] | 0.225 [0.210, 0.239] | 0.904 [0.887, 0.920] | 0.969 [0.952, 0.982] | 0.392 [0.383, 0.401] | 0.372 [0.364, 0.380] |
| GB (guided_backprop) | 0.011 [0.006, 0.016] | 0.186 [0.148, 0.224] | 0.992 [0.989, 0.996] | 0.989 [0.983, 0.994] | 0.491 [0.487, 0.494] | 0.401 [0.383, 0.419] |
| IG (integrated_gradients) | 0.109 [0.089, 0.128] | 0.575 [0.519, 0.629] | 0.953 [0.941, 0.965] | 0.999 [0.998, 0.999] | 0.422 [0.409, 0.437] | 0.212 [0.184, 0.240] |
| Sal (saliency) | 0.185 [0.149, 0.223] | 0.681 [0.628, 0.735] | 0.921 [0.895, 0.947] | 0.998 [0.997, 0.999] | 0.368 [0.339, 0.396] | 0.158 [0.132, 0.185] |

| 점수 | 원본 채움 순서 (왼쪽이 더 충실) | watermark 채움 순서 (왼쪽이 더 충실) |
|---|---|---|
| morf | GB → IG → GC → Sal | GB → GC → IG → Sal |
| lerf | GB → IG → Sal → GC | IG → Sal → GB → GC |
| combined | GB → IG → GC → Sal | GB → GC → IG → Sal |

원본 채움의 순서를 기준으로 watermark 채움에서 뒤집힌 쌍:

| 점수 | 쌍 | watermark 채움 order margin | 95% 구간 | 역전 |
|---|---|---|---|---|
| morf | integrated_gradients vs grad_cam | -0.350 | [-0.394, -0.304] | 있음 |
| lerf | guided_backprop vs integrated_gradients | -0.010 | [-0.016, -0.006] | 있음 |
| lerf | guided_backprop vs saliency | -0.009 | [-0.015, -0.005] | 있음 |
| combined | integrated_gradients vs grad_cam | -0.160 | [-0.188, -0.131] | 있음 |

#### 요약 범위

| method | MoRF 원본 | MoRF watermark | LeRF 원본 | LeRF watermark | 결합 원본 | 결합 watermark |
|---|---|---|---|---|---|---|
| GC (grad_cam) | 0.542 [0.500, 0.578] | 0.919 [0.897, 0.940] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | 0.229 [0.211, 0.249] | 0.040 [0.029, 0.052] |
| GB (guided_backprop) | 0.089 [0.063, 0.121] | 0.665 [0.569, 0.750] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | 0.455 [0.439, 0.468] | 0.167 [0.123, 0.211] |
| IG (integrated_gradients) | 0.464 [0.389, 0.531] | 0.962 [0.941, 0.981] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | 0.268 [0.237, 0.304] | 0.019 [0.009, 0.030] |
| Sal (saliency) | 0.627 [0.540, 0.710] | 0.978 [0.964, 0.991] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | 0.186 [0.144, 0.231] | 0.011 [0.005, 0.018] |

| 점수 | 원본 채움 순서 (왼쪽이 더 충실) | watermark 채움 순서 (왼쪽이 더 충실) |
|---|---|---|
| morf | GB → IG → GC → Sal | GB → GC → IG → Sal |
| lerf | IG → GB → Sal → GC | IG → GB → Sal → GC |
| combined | GB → IG → GC → Sal | GB → GC → IG → Sal |

이 범위에서는 LeRF가 모든 method에서 0.999 이상(사실상 천장)이라, 결합 점수는 MoRF 점수의 단조 변환입니다.
따라서 여기서의 순서 변화는 MoRF의 변화와 같고, LeRF가 실제로 달라지는 구간은 paper grid입니다.

원본 채움의 순서를 기준으로 watermark 채움에서 뒤집힌 쌍:

| 점수 | 쌍 | watermark 채움 order margin | 95% 구간 | 역전 |
|---|---|---|---|---|
| morf | integrated_gradients vs grad_cam | -0.043 | [-0.057, -0.031] | 있음 |
| lerf | — | — | — | 없음 |
| combined | integrated_gradients vs grad_cam | -0.022 | [-0.028, -0.016] | 있음 |

#### 핵심 질문: Grad-CAM vs Integrated Gradients (요약 범위)

- MoRF: 쌍 `integrated_gradients vs grad_cam`의 watermark 채움 order margin -0.043, 95% 구간 [-0.057, -0.031], 역전 있음.
- 결합: 쌍 `integrated_gradients vs grad_cam`의 watermark 채움 order margin -0.022, 95% 구간 [-0.028, -0.016], 역전 있음.

- paper: 결합에서도 역전이 남고, margin은 MoRF margin의 0.46배입니다 (-0.160 / -0.350).
- summary: 결합에서도 역전이 남고, margin은 MoRF margin의 0.50배입니다 (-0.022 / -0.043).

재현 검사: MoRF 요약 범위의 method 평균이 커밋된 `analysis/summary.json`과 최대 0.000 차이입니다 (12모델 전부 포함).
MoRF watermark 채움의 쌍별 order margin도 커밋된 값과 최대 0.000 차이입니다.

### ext-checker2

#### paper grid {10,20,30,40,50,70,90} (#86 §3)

| method | MoRF 원본 | MoRF watermark | LeRF 원본 | LeRF watermark | 결합 원본 | 결합 watermark |
|---|---|---|---|---|---|---|
| GC (grad_cam) | 0.017 [0.010, 0.022] | 0.015 [0.009, 0.021] | 0.878 [0.869, 0.888] | 0.870 [0.864, 0.878] | 0.430 [0.426, 0.435] | 0.428 [0.424, 0.431] |
| GB (guided_backprop) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.988 [0.979, 0.994] | 0.972 [0.952, 0.988] | 0.494 [0.489, 0.497] | 0.486 [0.475, 0.493] |
| IG (integrated_gradients) | 0.039 [0.028, 0.052] | 0.015 [0.009, 0.021] | 0.861 [0.849, 0.876] | 0.841 [0.830, 0.853] | 0.411 [0.402, 0.421] | 0.413 [0.407, 0.420] |
| Sal (saliency) | 0.072 [0.056, 0.090] | 0.047 [0.033, 0.064] | 0.838 [0.829, 0.847] | 0.810 [0.800, 0.820] | 0.383 [0.372, 0.393] | 0.381 [0.371, 0.391] |

| 점수 | 원본 채움 순서 (왼쪽이 더 충실) | watermark 채움 순서 (왼쪽이 더 충실) |
|---|---|---|
| morf | GB → GC → IG → Sal | GB → GC → IG → Sal |
| lerf | GB → GC → IG → Sal | GB → GC → IG → Sal |
| combined | GB → GC → IG → Sal | GB → GC → IG → Sal |

원본 채움의 순서를 기준으로 watermark 채움에서 뒤집힌 쌍:

| 점수 | 쌍 | watermark 채움 order margin | 95% 구간 | 역전 |
|---|---|---|---|---|
| morf | — | — | — | 없음 |
| lerf | — | — | — | 없음 |
| combined | — | — | — | 없음 |

#### 요약 범위

| method | MoRF 원본 | MoRF watermark | LeRF 원본 | LeRF watermark | 결합 원본 | 결합 watermark |
|---|---|---|---|---|---|---|
| GC (grad_cam) | 0.336 [0.280, 0.383] | 0.322 [0.268, 0.375] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.332 [0.307, 0.361] | 0.339 [0.313, 0.366] |
| GB (guided_backprop) | 0.021 [0.013, 0.028] | 0.006 [0.003, 0.009] | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 0.490 [0.486, 0.493] | 0.497 [0.495, 0.499] |
| IG (integrated_gradients) | 0.413 [0.353, 0.479] | 0.230 [0.180, 0.280] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.293 [0.262, 0.323] | 0.385 [0.361, 0.409] |
| Sal (saliency) | 0.566 [0.504, 0.634] | 0.446 [0.378, 0.522] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.217 [0.183, 0.250] | 0.277 [0.241, 0.311] |

| 점수 | 원본 채움 순서 (왼쪽이 더 충실) | watermark 채움 순서 (왼쪽이 더 충실) |
|---|---|---|
| morf | GB → GC → IG → Sal | GB → IG → GC → Sal |
| lerf | Sal → GC → IG → GB | Sal → GC → IG → GB |
| combined | GB → GC → IG → Sal | GB → IG → GC → Sal |

이 범위에서는 LeRF가 모든 method에서 0.999 이상(사실상 천장)이라, 결합 점수는 MoRF 점수의 단조 변환입니다.
따라서 여기서의 순서 변화는 MoRF의 변화와 같고, LeRF가 실제로 달라지는 구간은 paper grid입니다.

원본 채움의 순서를 기준으로 watermark 채움에서 뒤집힌 쌍:

| 점수 | 쌍 | watermark 채움 order margin | 95% 구간 | 역전 |
|---|---|---|---|---|
| morf | grad_cam vs integrated_gradients | -0.093 | [-0.152, -0.031] | 있음 |
| lerf | — | — | — | 없음 |
| combined | grad_cam vs integrated_gradients | -0.046 | [-0.076, -0.015] | 있음 |

#### 핵심 질문: Grad-CAM vs Integrated Gradients (요약 범위)

- MoRF: 쌍 `grad_cam vs integrated_gradients`의 watermark 채움 order margin -0.093, 95% 구간 [-0.152, -0.031], 역전 있음.
- 결합: 쌍 `grad_cam vs integrated_gradients`의 watermark 채움 order margin -0.046, 95% 구간 [-0.076, -0.015], 역전 있음.

- paper: MoRF에서 역전이 없어(구간이 0을 포함) 결합의 margin 비율은 뜻이 없습니다.
- summary: 결합에서도 역전이 남고, margin은 MoRF margin의 0.50배입니다 (-0.046 / -0.093).

재현 검사: MoRF 요약 범위의 method 평균이 커밋된 `analysis/summary.json`과 최대 0.000 차이입니다 (12모델 전부 포함).
MoRF watermark 채움의 쌍별 order margin도 커밋된 값과 최대 0.000 차이입니다.

## 5. 요약

| run | k set | MoRF 역전 쌍 | LeRF 역전 쌍 | 결합 역전 쌍 |
|---|---|---|---|---|
| ext-alpha03 | paper | integrated_gradients vs grad_cam | guided_backprop vs integrated_gradients, guided_backprop vs saliency | integrated_gradients vs grad_cam |
| ext-alpha03 | summary | integrated_gradients vs grad_cam | 없음 | integrated_gradients vs grad_cam |
| ext-checker2 | paper | 없음 | 없음 | 없음 |
| ext-checker2 | summary | grad_cam vs integrated_gradients | 없음 | grad_cam vs integrated_gradients |

Grad-CAM vs Integrated Gradients (원본 채움 순서 기준):

- ext-alpha03, summary: MoRF: 역전, LeRF: 유지, 결합: 역전.
- ext-alpha03, paper: MoRF: 역전, LeRF: 유지, 결합: 역전.
- ext-checker2, summary: MoRF: 역전, LeRF: 유지, 결합: 역전.
- ext-checker2, paper: MoRF: 유지, LeRF: 유지, 결합: 유지.

## 6. 읽는 법과 한계

- **탐색입니다.** 사전 등록 판정표(4절)를 적용하지 않았고, Holm 보정과 "순서가 확실한 쌍"의 잠금 목록은
  MoRF 원본 채움 기준으로만 있습니다. LeRF·결합의 쌍별 95% 구간은 사진과 모델을 독립으로 다시 뽑은
  bootstrap이지만 다중 비교 보정은 하지 않았습니다.
- 요약 범위는 MoRF의 확률 조건으로 파일럿에서 고정한 값입니다(5–20 등). LeRF에서는 같은 범위가 다른
  민감도를 갖습니다. 그래서 paper grid 결과를 함께 냅니다.
- 결합 점수는 두 방향 평균의 차이라서, 두 방향이 같은 방향으로 움직이면 차이가 남고 반대로 움직이면
  상쇄됩니다. 4절의 MoRF/LeRF 줄을 나란히 보면 어느 쪽인지 알 수 있습니다.
- watermark run에서는 LeRF 점수가 대부분 method에서 0.9 이상(천장 근처)이라 LeRF의 method 차이가
  MoRF보다 작습니다. 그래서 결합의 상쇄 폭은 구조적으로 작고, MoRF 차이가 큰 쌍에서는 역전이 남습니다
  **(해석)**. #86 §3의 "partly cancels but not fully"와 같은 방향의 결과입니다.
- 이 분석은 `out/`에 shard를 커밋하지 않았습니다. negative control model과 σ 확장은 채점하지 않았고,
  LeRF·결합의 "순서가 확실한 쌍" 목록은 사전 등록에 없습니다(탐색).

## 7. 산출물과 재현

- result.json: `/Users/devkade/research/xai-lerf/result.json` (repo: `reports/lerf-combined/result.json`)
- 그림: `/Users/devkade/research/xai-lerf/1-order-morf-vs-combined.png`,
  `/Users/devkade/research/xai-lerf/2-morf-lerf-curves.png`
- 원자료 parquet(24개 model 파일): `/Users/devkade/research/xai-lerf/raw/`,
  클러스터 `/data/mouseku/xai-lane/lerf/raw/`

```sh
# 각 run clone에서 (delta-lock tag가 push되어 있어야 함)
python scripts/lerf_combined.py --repo <run clone> --run <run> \
  --maps-from <t3-<run> maps dir> --checkpoints <checkpoints> \
  --data-root <cifar10> --out <raw dir> --device cuda
python scripts/lerf_combined_analysis.py --raw <raw dir> --out <out dir>
```
