# t9-solid-on-checker-half: T9 절반 대조, 반대 방향 (판정 기준과 예측)

채점 결과를 보기 전에 적고 태그 `analyses/remaining-t9-solid-on-checker-half/criteria`로 잠급니다. 결과를 본 뒤에는 이 문서의 규칙을 바꾸지 않습니다. 이 규칙으로 계산할 수 없는 것이 나오면 바꾸지 않고 "계산 불가"로 적고 보고합니다.

## 왜 이 run이 있나

`t9-solid-on-checker`(결과 커밋 `8e87334`)도 바닥 규칙이 발동했다. 단색을 배운 모델이 체커보드 사진을 보면 번짐 없는 채움의 p_correct가 shortcut-first 0.0024, random 0.0072로 기준 0.10보다 한참 낮다(`out/t9-solid-on-checker/analysis`와 `reports/t9-solid-on-checker/tables/results.json`). 같은 바닥이 반대 방향에도 나왔으므로, `t9-checker-on-solid-half`(기준 태그 `analyses/remaining-t9-checker-on-solid-half/criteria`)와 대칭으로 자기 지름길 절반 조건을 더한다. 첫 run의 결과를 본 뒤에 만든 run이라 **확인이 아니라 탐색적 보강**이다. 설정은 계획서의 정의(자기 지름길을 절반)를 그대로 옮겼고 결과에 맞춰 고르지 않았다.

## 설정

- 모델: ext-alpha03의 모델 18개를 그대로 재사용한다(`t9-solid-on-checker`와 같다). 모델이 학습한 shortcut은 단색 마젠타(α 0.3)다.
- 평가 사진: 원본 사진에 **모델 자신의 단색을 α 0.15(학습 α 0.3의 절반)로 먼저 깔고**, 그 위에 체커보드(마젠타·초록) α 0.5를 같은 12×12 자리에 얹는다(`evaluation_watermark.underlay`, 코드 `afa69bf`).
- "clean" 이미지 = 원본 + 깔린 단색, "shortcut" 이미지 = clean 위에 체커보드다. 데이터셋 manifest 검사는 원본 사진에서 하고 `clean_record_sha256`은 원본의 해시다.
- 방법 네 개와 random, 두 채움, placebo(orth, 판정에 안 씀)는 `t9-solid-on-checker`와 같다. 학습·gate·파일럿은 학습 때의 watermark를 읽는다.
- (가) 비교 대상: `t3-alpha03`의 주 모델(단색 모델이 단색 사진을 보는 run). 점수 출처와 k 집합은 `t9-solid-on-checker`의 보충(`criteria-addendum`)과 같다. 가중치 sha256은 ext-alpha03의 `lock.json`과 맞춘다.
- (다) 대조 모델 4개에도 같은 response를 계산해 적는다. 판정에는 쓰지 않는다.

## 측정값과 판정 규칙

`t9-checker-on-solid-half`와 같다: 칸 4개 = {shortcut-first, random} × leaked part scale {½, 1}, response = 기존 ROAD의 p_correct − 번짐 없는 채움의 p_correct, bootstrap 5000회 seed 0, 스크립트도 같다.

1. **같은 자리의 아무 무늬에나 반응.** (나)의 어느 칸이든 response의 90% 구간이 [−0.03, +0.03] 밖이다.
2. **배운 정보.** (나)의 네 칸 모두 90% 구간이 [−0.03, +0.03] 안이고, shortcut-first 두 칸에서 `|(가)| − |(나)|`의 95% 하한이 0보다 크다(두 칸 Holm).
3. **판정 불가.** 그 밖.
4. **바닥 확인.** (나) shortcut-first 번짐 없는 채움의 p_correct가 평균 범위에서 0.10 아래면 "판정 불가(바닥)". 이 run에서도 바닥이면 그대로 적고 깔린 세기를 바꾸는 변형을 더 하지 않는다.

깔린 단색의 세기(α 0.15)는 바닥을 풀도록 고른 값이 아니라 "자기 지름길의 절반"이라는 정의에서 나온 값이다.

## 결과 → 결론

| 결과 | 읽는 법 |
|---|---|
| 규칙 2 (배운 정보) | 자기 지름길이 절반 있는 사진에서도 낯선 무늬의 번짐은 반응을 만들지 못한다. X16이 이 방향에서 막힌다 |
| 규칙 1 (아무 무늬에나 반응) | "지운 정보가 되돌아온 것"이라는 이름이 이 방향에서 지지되지 않는다 |
| 판정 불가 / 바닥 | X16은 이 방향에서 열린 채로 둔다 |

## 예측

예측은 판정이 아니라 기록이다 **[추론]**. 바닥은 풀릴 것으로 예측한다(깔린 단색 α 0.15는 학습 α 0.3의 절반이라 체커보드만 있을 때의 0.0024보다 모델의 target 확률이 높을 것). 풀린 뒤에 규칙 1과 규칙 2 중 어느 쪽인지는 가리는 예측이 없고 신뢰는 낮다.
