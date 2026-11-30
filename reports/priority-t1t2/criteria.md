# T1·T2 판정 기준 (결과 전에 잠금)

이 파일은 T1(reference order 정식 판정)과 T2(논문 k 눈금으로 다시 판정)의 판정 기준을 **계산 전에** 커밋한 것입니다. 이 커밋에 태그 `analyses/priority-t1t2/criteria`를 붙이고, 그 뒤에 계산 스크립트와 결과를 같은 브랜치에 더합니다. 기준은 결과를 본 뒤 바꾸지 않습니다. 적힌 대로 계산할 수 없는 기준이 나오면 계산을 멈추고 그 사실을 보고합니다.

- **성격: 탐색 (exploratory).** 두 분석의 대상 run은 모두 이미 판정까지 끝났고, run-002 보고서 7절과 검토 계산 K1·K2로 점추정을 이미 보았습니다. 그래서 이 결과는 확인(confirmatory)이 아닙니다. 확인은 같은 규칙을 다음 run(gen-alpha04, gen-center)의 `delta-lock`에 먼저 등록해서 합니다.
- **대상 run 7개**: run-002, full-gun, ext-sigma01c, ext-alpha03, ext-checker2, ext-pixellens2, ext-stripes2. 각 run의 Step 5·7 점수 조각(Parquet)과 설명 맵(`maps/*.npz`), 그 run의 `prereg-v1`·`prereg-v2` 태그의 설정을 씁니다. 점수 조각이 없는 run은 계산하지 않고 "입력 없음"으로 적습니다.
- **모델**: 각 run의 주 모델(main)만 씁니다. 음성 대조 모델(negative control model)에는 reference order를 쓰지 않습니다(docs/logic.md 명제 T4).
- **두 채움**: 번짐 없는 채움(counterfactual imputation, 점수의 `imputation` = `counterfactual`)과 기존 ROAD(actual imputation, leaked part scale 1; Step 7 manifest의 `labels.by_scale["1.0"]`가 가리키는 이름).
- **ROAD 점수**: 정답 여부 `correct`의 평균입니다(docs/experiment.md 4절). 낮을수록 충실합니다.
- **구간**: 모델과 사진을 독립으로 다시 뽑는 crossed bootstrap(`roadleak.stats.bootstrap`), 5000회, seed 0. 각 run의 `bootstrap_draws`·`bootstrap_seed` 등록값과 같습니다. 구간은 백분위 구간입니다.
- **두 k 격자**: (A) 그 run이 잠근 평균 범위(summary range, `prereg-v2`의 `summary_range_ks`), (B) 논문 눈금 k = 10, 20, 30, 40, 50, 70, 90%(ROAD 공개 코드의 CIFAR-10 `percentages`). T1은 둘을 따로 판정하고, T2는 (B) 하나로 판정합니다.

## T1. reference order 정식 판정 (#13의 정의)

가설: 번짐은 ROAD의 순서를 reference order에서 멀어지게 한다.

1. **coverage.** (모델, 사진, 방법, k)마다 그 방법의 지운 칸(erased region)이 watermark를 덮은 비율입니다. Step 5와 같은 함수(`erased_region(map, k, tie_seed, pair_id)`와 `model_free.coverage`)로 냅니다. (모델, 사진)마다 격자의 k에 걸쳐 평균합니다.
2. **reference order.** 전체 표본의 coverage 평균이 큰 방법이 앞입니다.
3. **순서가 확실한 쌍.** 두 방법의 coverage 평균 차이의 90% bootstrap 구간이 0을 포함하지 않는 쌍입니다(양 끝이 모두 0보다 크거나 모두 0보다 작음). 주 분석은 네 방법(Grad-CAM, Guided Backprop, Integrated Gradients, Saliency)의 6쌍입니다. 대조로 random 순서를 더한 다섯 방법의 10쌍도 같은 규칙으로 따로 냅니다.
4. **맞는 쌍의 비율.** 확실한 쌍마다, coverage가 큰 방법의 ROAD 점수가 더 낮으면 1, 더 높으면 0, 같으면 0.5입니다. ROAD 점수는 그 격자의 k, 모든 noise seed, 모든 주 모델과 사진에 걸친 평균입니다. 확실한 쌍에 대해 평균한 값을 두 채움에서 각각 냅니다.
5. **피해(damage).** 번짐 없는 채움 쪽 비율 − 기존 ROAD 쪽 비율.
6. **피해의 구간.** 같은 bootstrap 표본(모델과 사진의 같은 재추출)으로 두 채움의 ROAD 점수를 함께 다시 평균해 매번 피해를 냅니다. 확실한 쌍의 집합과 reference order는 3번에서 정한 그대로 두고 다시 뽑지 않습니다. 95% 구간입니다.
7. **판정(run마다, 격자마다 따로).** 피해의 95% 하한이 0보다 크면 **지지**, 95% 상한이 0보다 작으면 **반대**, 그 밖은 **판정 불가**입니다. 확실한 쌍이 하나도 없으면 **판정 불가(쌍 없음)** 입니다.
8. **Holm.** T1은 run과 격자마다 구간 하나로 판정하므로 Holm 가족이 없습니다. run 7개를 묶은 보정은 하지 않고, 이 분석이 탐색이라는 점으로 대신합니다.

주장을 바꾸는 결과(experiments.md T1):
- ext-alpha03이 반대나 판정 불가: 검사 ②의 문장을 "채움 없는 기준과는 어긋나지만, 미리 정한 coverage 기준으로는 run에 따라 다르다"로 고치고, ①에서 "뒤집힘 = 틀림"으로 읽히는 표현을 뺀다.
- ext-alpha03과 ext-checker2 모두 지지: ②가 미리 정한 기준 위에 선다. X12가 닫힌다.
- 대표 격자: experiments.md는 T1의 대표 격자를 정하지 않았습니다. 그래서 두 격자를 모두 적고, 두 격자의 판정이 다르면 그 사실을 그대로 적습니다. 어느 한쪽을 골라 결론으로 삼지 않습니다.

## T2. 논문 k 눈금으로 다시 판정

가설: 뒤집힘과 천장은 ROAD 공개 코드의 k 눈금에서도 성립한다.

눈금은 하나만 잠급니다: k = 10, 20, 30, 40, 50, 70, 90%.

1. **(가) 순서가 확실한 쌍.** 그 눈금의 번짐 없는 채움 ROAD 점수로 Step 5의 규칙을 그대로 씁니다. (모델, 사진)마다 눈금과 noise seed에 걸쳐 평균한 점수의 차이로 95% bootstrap 구간을 내고, 0을 포함하지 않으면 확실한 쌍입니다(`step5_pairs.order_certain_pairs`). 네 방법의 6쌍입니다. 쌍의 방향은 그 눈금의 번짐 없는 채움 평균 차이의 부호입니다(`stats.counterfactual_direction`).
2. **(나) 뒤집힘.** 확실한 쌍마다 order margin(기존 ROAD 점수 차이 × 그 쌍의 방향)을 (모델, 사진)마다 평균해 bootstrap합니다. Holm 보정(가족 6쌍, α 0.05, `stats.sign_p_value`)을 통과하고 95% 상한이 0보다 작으면 뒤집힘입니다(`stats.reversed_pairs`, `n_tests=6`).
3. **(다) 가르지 못함.** Grad-CAM, Integrated Gradients, Saliency 사이 세 쌍의 기존 ROAD 점수 차이를 (모델, 사진)마다 평균해 bootstrap합니다. 세 쌍 모두 90% 구간이 ±0.03 안이면 "가르지 못함"으로 적습니다.
4. **대조(계산 확인).** 같은 코드로 그 run의 잠근 평균 범위를 넣어 계산한 확실한 쌍과 뒤집힌 쌍이 그 run의 `pairs.json`, `analysis/summary.json`(`certain_pairs`), `analysis/verdict.json`과 같은지 먼저 봅니다. 다르면 그 run의 T2 결과는 쓰지 않고 차이를 보고합니다.

주장을 바꾸는 결과(experiments.md T2):
- 어느 run에서도 뒤집힘과 "가르지 못함"이 없으면: C1과 C3을 "번짐이 큰 좁은 k 구간에서"로 한정하고 제목을 낮춘다.
- 논문 눈금에서도 뒤집힘이 하나 이상이면: C1이 ROAD가 실제로 쓰는 구간에서 선다. X6이 닫힌다.

## 이 기준을 정한 근거

- T1의 정의: 이슈 #13 "정의" 1~5번과 experiments.md T1의 판정 기준. 같은 값(맞는 쌍의 비율 0.5)을 주는 동점 처리, 확실한 쌍이 없을 때의 처리, bootstrap 표본을 두 채움에 함께 쓰는 것은 #13과 experiments.md가 정하지 않은 세부라서 여기서 계산 전에 정했습니다.
- T2의 정의: experiments.md T2의 판정 기준과 대조. (가)(나)는 Step 5와 Step 8이 쓰는 함수를 그대로 부릅니다.
