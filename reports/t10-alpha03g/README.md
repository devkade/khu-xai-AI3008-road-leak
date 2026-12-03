# T10 alpha03g — 방법 7개로 쌍 늘리기, 단색 모델 (확인)

**확인 가설(새 쌍 15개 중 Holm을 통과한 뒤집힘이 하나 이상): 충족. 뒤집힌 새 쌍 3개.** 그러나 Step 9 판정표는 0행이고(순서가 확실한 쌍 18개 < 최소 20), 미리 정한 판정 스크립트(`scripts/t10_analyze.py`)는 그 마지막 행을 먼저 읽어 **"판정 불가(판정표 0행)"**을 냅니다. 이 보고서는 둘을 같이 적습니다. 어느 쪽을 공식 판정으로 읽을지는 기준 문서의 결과→결론 표가 두 행을 모두 갖고 있어 정해져 있지 않았습니다.

- 구분: **확인**. 첫 시도 `t10-alpha03`은 Step 7에서 orth placebo 규칙으로 실패해 결과가 없고(기준 문서 첫 절), 이 run은 placebo 종류만 green으로 바꾼 두 번째 시도입니다. 그 변경은 첫 실패를 본 뒤에 들어갔습니다.
- 기준: `criteria.md`, 태그 `analyses/remaining-t10-alpha03g/criteria`. 잠금 태그 `runs/t10-alpha03g/prereg-v1`, `prereg-v2`, `delta-lock`.
- 숫자 출처: `tables/results.json`(`scripts/t10_analyze.py`), `out/t10-alpha03g/analysis/{summary,verdict}.json`. 그림: `scripts/make_figures.py` → `figures/t10-order-margins.png`.

![order margins](figures/t10-order-margins.png)

## 센 것

- 방법 7개, 쌍 21개(새 쌍 15개). 순서가 확실한 쌍 18개: 새 쌍 13개, 기존 쌍 5개. 확실하지 않은 쌍 3개: GC–IG, GBP–Occ, GBP–RISE.
- **뒤집힌 새 쌍 3개:** GC8–IG(margin −0.180, 95% 구간 [−0.256, −0.110]), GC8–Sal(−0.213 [−0.289, −0.140]), Occ–RISE(−0.181 [−0.235, −0.132]). p는 모두 0.0002(bootstrap 5000회의 하한), Step 8의 Holm은 전체 쌍 수 기준입니다. GC8은 `grad_cam_dense`(Grad-CAM을 layer3 8×8에서).
- 뒤집힌 기존 쌍 0개. 원래 run(ext-alpha03)에서 평균 범위(k 5~20)에서 뒤집혔던 GC–IG는 이 run의 평균 범위(k 3~30, 새 방법을 포함해 파일럿이 정함)에서는 **순서가 확실한 쌍이 아닙니다**(번짐 없는 채움 점수 차이 95% 구간 [−0.020, +0.072]).
- Step 9의 반응 검정: 방법 일곱 개 모두 기존 ROAD 반응이 ±0.03 밖이고 Holm 뒤 양수입니다(`verdict.json`).

## 계산 대조

- 기존 네 방법의 지도 파일 sha256이 원 run과 같습니다(`control.map_sha256`: 48개 확인, 불일치 0, 원 run에 없는 새 방법 지도 16개).
- 원래 run의 평균 범위(k 5~20)로 본 기존 네 방법의 방법별 평균 ROAD 점수 차이가 최대 0.0입니다(`control.mean_road_accuracy.max_abs_gap`).

## 한계

- 한 run(단색 모델 12개)이고, placebo 종류가 첫 실패 뒤에 바뀌었습니다. placebo는 이 가설에 쓰이지 않습니다.
- 뒤집힌 3쌍은 모두 새 방법을 포함하지만, 세 쌍 중 둘은 같은 새 방법(GC8)입니다.
