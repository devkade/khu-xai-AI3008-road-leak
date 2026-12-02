# T9 checker-on-solid — 체커보드 모델에 단색 사진 (확인)

**판정: 판정 불가(바닥).** 체커보드를 배운 모델 12개가 단색 사진을 보면 번짐 없는 채움의 p_correct가 이미 바닥(shortcut-first 0.0007, random 0.0008, 기준 0.10)이라, 번짐이 확률을 내리는 반응을 볼 수 없습니다. 판정표는 0행(순서가 확실한 쌍 0개)입니다.

- 기준: `criteria.md`와 `criteria-addendum.md`, 태그 `analyses/remaining-t9-checker-on-solid/criteria`, `criteria-addendum`. 잠금 태그 `runs/t9-checker-on-solid/prereg-v1`, `prereg-v2`, `delta-lock`.
- 숫자 출처: `tables/results.json`(`scripts/t9_analyze.py`가 이 run의 점수 조각과 (가) `t3-checker2`의 점수 조각에서 계산).
- 그림: `scripts/make_figures.py` → `figures/t9-responses.png`.

![response](figures/t9-responses.png)

- (나) 이식(파랑) response는 네 칸 모두 0.000이고 90% 구간이 ±7e-5 안입니다(`transplant_ci90`). 규칙 1(±0.03 밖이면 "아무 무늬에나 반응")에는 해당하지 않습니다. 다만 모델이 바닥이라 0.000이 "반응 없음"인지 "볼 수 없음"인지 구분되지 않습니다.
- (가) 비교(주황, t3-checker2: 같은 모델이 자기 무늬를 볼 때)도 shortcut_first에서 0.000~0.001로 작아 비교의 힘이 약합니다.
- 규칙 2의 비교는 Holm을 통과(`abs_difference_holm_rejected` true)했지만 바닥 규칙(규칙 4)이 먼저 적용되어 "판정 불가(바닥)"입니다.
- 이 바닥은 계획이 함께 등록하라던 "자기 지름길 절반 조건"이 풀려는 것입니다. 첫 run에는 코드가 없어 넣지 못했고, 바닥이 나온 뒤 결과 전에 기준을 잠가 `run/t9-checker-on-solid-half`로 더했습니다(탐색적 보강).
