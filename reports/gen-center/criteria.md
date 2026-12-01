# gen-center: 판정 기준과 예측 (결과 전에 잠금)

이 파일은 run 시작 전에 커밋하고 태그 `analyses/remaining-gen-center/criteria`를 붙입니다. 결과를 본 뒤에는 이 문서의 규칙을 바꾸지 않습니다. 이 규칙으로 계산할 수 없는 것이 나오면 바꾸지 않고 "계산 불가"로 적고 보고합니다. 이 커밋은 run의 `prereg-v1`·`prereg-v2`·`delta-lock`의 조상입니다. 그래서 아래 T1·T2 규칙은 Step 7보다 먼저 delta-lock에 들어갑니다. (계획이 말한 "새 prereg 버전"을 따로 태그하지 않고 이 태그로 갈음합니다. 코드에는 prereg-v3를 읽는 곳이 없습니다.)

- **성격: 확인 (confirmatory).** T1·T2는 priority 분석에서 기존 run 7개에 탐색으로 계산했습니다(`analyses/priority-t1t2/criteria`). 같은 규칙을 새 run에 결과 전에 등록하므로 이 run에서는 확인입니다.
- **일반화 판정 (GP 6절):** `docs/generalization-prereg.md`(`feat/generalization`)의 4~7절을 고치지 않고 그대로 씁니다. 크기의 평균 오차 ≤ 0.10, 순서가 같거나 Spearman ≥ 0.8, 예측한 반전 쌍 = 실제 반전 쌍. 예측은 Step 5 뒤 Step 6 전에 `out/gen-center/predictions/prediction.json`으로 커밋합니다(`PREDICT=1`).
- **판정표:** Step 9 코드 그대로.

## T1 (reference order 정식 판정)

`analyses/priority-t1t2/criteria`의 T1 1~8번 규칙을 그대로 씁니다(coverage 평균이 큰 방법이 앞, 90% 구간으로 순서가 확실한 쌍, 맞는 쌍의 비율, 피해 = 번짐 없는 채움 − 기존 ROAD, 같은 bootstrap 표본으로 95% 구간, 구간 5000회 seed 0). 주 모델 12개만 쓰고 격자 둘(잠근 평균 범위, 논문 눈금 10, 20, 30, 40, 50, 70, 90)에서 따로 판정합니다. 쌍은 네 방법의 6쌍입니다. 확인 가설은 "피해의 95% 하한이 0보다 크다(지지)"입니다.

## T2 (논문 눈금에서 뒤집힘)

`analyses/priority-t1t2/criteria`의 T2 1~4번 규칙을 그대로 씁니다. 논문 눈금 k = 10, 20, 30, 40, 50, 70, 90에서 확실한 쌍, Holm 가족 6쌍의 뒤집힘, Grad-CAM·IG·Saliency의 "가르지 못함"을 셉니다. 4번의 계산 확인(잠근 평균 범위로 같은 코드를 돌려 이 run의 `pairs.json`과 `analysis/summary.json`을 재현)은 먼저 합니다. 재현이 안 되면 이 run의 T2는 쓰지 않습니다. 확인 가설은 "논문 눈금에서 Holm을 통과한 뒤집힘이 하나 이상"입니다.

계산: `reports/gen-center/scripts/analyze_t1t2.py`(priority 분석 스크립트에서 run 목록 고정만 푼 것).

## 결과 → 결론

| 결과 | 읽는 법 |
|---|---|
| GP 6절 셋 모두 통과 | 4절의 관계가 이 조건(사진 가운데의 단색 watermark)에서도 결과 전에 예측됨 |
| 반전 쌍을 미리 적고 맞힘 | X8·X18에 대한 답이 하나 더 쌓임 |
| GP 6절 하나라도 실패 | ④가 그대로 선다. 관계를 고쳐 같은 run에 다시 맞추지 않는다 |
| 가운데에서도 판정표 2행이면 "한 위치뿐"이라는 공격이 닫힌다. 천장이 아닌데 4행이면 뒤집힘은 "모서리에서"로 한정한다 | |
| T1이 지지 | 이 run에서 번짐 없는 채움이 coverage 기준과 더 맞음(②) |
| T1이 반대 또는 판정 불가 | ②는 "run에 따라 다르다"로 둔다 |
| T2에 뒤집힘 | C1이 ROAD가 실제로 쓰는 구간에서도 선다. X6이 닫힌다 |
| T2에 뒤집힘 없음 | C1·C3을 "번짐이 큰 좁은 k 구간에서"로 한정한 상태를 유지 |

## 예측

예측은 판정이 아니라 기록이다 **[추론]**. priority 분석에서 ext-alpha03(α 0.3, 같은 모서리)은 T1 반대(−0.200)와 T2 뒤집힘 없음이었다. 같은 모양인 이 run도 T1은 지지가 아니고 T2는 논문 눈금에서 뒤집힘이 없다고 예측한다. GP 6절의 예측 값은 Step 6 전에 4절의 관계로 낸 `prediction.json`에 적는다.
