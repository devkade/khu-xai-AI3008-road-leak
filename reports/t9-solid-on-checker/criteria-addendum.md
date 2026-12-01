# t9-solid-on-checker: 판정 기준 보충 (결과 전에 잠금)

`criteria.md`(태그 `analyses/remaining-t9-solid-on-checker/criteria`) 뒤, 이 run의 어떤 점수도 만들어지기 전에 쓴 보충입니다. 규칙 1~4와 결론 표는 바꾸지 않고, `criteria.md`가 계산 방법을 정하지 않았거나 정한 입력을 구할 수 없는 두 곳만 정합니다.

1. **(가)의 점수 출처.** `criteria.md` 5번은 ext-checker2의 저장된 점수 조각을 읽는다고 썼지만, 그 run의 점수 조각(Parquet)은 클러스터에 남아 있지 않습니다. 같은 모델 12개, 같은 사진 1000장, 같은 두 채움(번짐 ½, 1)과 같은 지우는 순서(shortcut-first, random)를 다시 채점한 `t3-checker2`(priority T3, 재사용 run)의 점수 조각을 (가)로 씁니다. 그 run의 `lock.json`에 적힌 모델 12개의 weights sha256이 ext-checker2의 `lock.json`과 모두 같은지 계산 전에 확인하고, 다르면 (가)를 쓰지 않고 "계산 불가"로 보고합니다. 5번의 `analysis/summary.json` 일치 확인은 이 sha256 확인으로 갈음합니다.
2. **k 집합.** 각 지우는 순서의 칸은 이 run의 Step 8 `analysis/summary.json`의 `exposure_ks`와 잠근 평균 범위의 교집합입니다. (가)도 같은 k 집합에서 읽습니다. 평가 사진이 다르면 노출 k가 다를 수 있어 두 집합이 같은 k를 보게 하려는 것입니다.
3. **구간 계산.** 모든 구간은 모델을 집합마다 따로, 사진을 두 집합이 함께 다시 뽑는 crossed bootstrap(5000회, seed 0)입니다. 두 칸 Holm은 `stats.holm`(양쪽 p, `n_tests`=2, α 0.05)이고, 통과는 Holm 기각이면서 95% 하한이 0보다 큰 것입니다.
