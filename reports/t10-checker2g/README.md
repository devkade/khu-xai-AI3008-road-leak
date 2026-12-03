# T10 checker2g — 방법 7개로 쌍 늘리기, 체커보드 모델 (확인)

**확인 가설(새 쌍 15개 중 Holm을 통과한 뒤집힘이 하나 이상): 충족하지 않음. 뒤집힌 새 쌍 0개.** 순서가 확실한 새 쌍은 12개였고, 기준 문서의 결과→결론 표에 따르면 "새 쌍이 3개 이상 확실한데 뒤집힘이 없으면 뒤집힘은 GC–IG(Grad-CAM 4×4)에 한정"입니다. 그러나 Step 9 판정표는 0행(순서가 확실한 쌍 18개 < 최소 20)이고, 판정 스크립트(`scripts/t10_analyze.py`)는 **"판정 불가(판정표 0행)"**을 냅니다. 단색 모델 run `t10-alpha03g`와 같은 모호함이며(그쪽 README 참고), 두 읽기를 함께 적습니다.

- 구분: **확인**. 기준 `criteria.md`, 태그 `analyses/remaining-t10-checker2g/criteria`. 잠금 태그 `runs/t10-checker2g/prereg-v1`, `prereg-v2`, `delta-lock`. 이 run은 처음부터 placebo 종류를 green으로 두었습니다(첫 시도 `t10-alpha03`이 단색 모델에서 orth 규칙으로 실패한 뒤의 설계, `criteria.md` 첫 절).
- 숫자 출처: `tables/results.json`(`scripts/t10_analyze.py`), `out/t10-checker2g/analysis/{summary,verdict}.json`. 그림 `figures/t10-order-margins.png`(`scripts/make_figures.py`).

![order margins](figures/t10-order-margins.png)

## 센 것

- 방법 7개, 쌍 21개(새 쌍 15개). 순서가 확실한 쌍 18개: 새 12개, 기존 6개. 확실하지 않은 쌍 3개: GBP–Occ, GBP–RISE, Occ–RISE(번짐 없는 채움 점수 차이의 95% 구간이 0을 지남).
- **뒤집힌 새 쌍 0개.** 새 쌍 12개의 margin은 모두 양수입니다(예: GC–GC8 +0.169 [0.136, 0.204], GC8–IG +0.076 [0.019, 0.133]).
- **뒤집힌 기존 쌍 1개: GC–IG**, margin −0.094 [−0.151, −0.039]. 원래 뒤집힘이 이 모델에서도 확실한 쌍으로 다시 나왔습니다.
- Step 9의 반응 검정: 기존 ROAD 반응이 ±0.03 밖인 방법은 IG, GBP, Saliency 셋이고, Holm 뒤에 양수로 남는 방법은 없습니다(`verdict.json`).

## 계산 대조

- 기존 네 방법의 지도 파일 sha256이 원 run(ext-checker2)과 같습니다(48개 확인, 불일치 0, 원 run에 없는 새 방법 지도 16개).
- 원 run의 평균 범위로 본 기존 네 방법의 방법별 평균 ROAD 점수 차이가 최대 1.1e-16(부동소수점 오차)입니다(`control.mean_road_accuracy.max_abs_gap`).

## 한계

- 체커보드 모델 12개 한 run이고, 확실한 새 쌍이 단색 모델 run보다 하나 적습니다(13 → 12).
- 새 방법 셋이 모두 쌍 비교에서 기존 방법과 같은 방향이라는 것은 이 세 방법과 이 모델 계열에 한정된 관찰입니다.
