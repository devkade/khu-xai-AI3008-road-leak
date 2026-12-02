# T9 solid-on-checker — 단색 모델에 체커보드 사진 (확인)

**판정: 판정 불가(바닥).** 단색을 배운 모델 12개가 체커보드 사진을 보면 번짐 없는 채움의 p_correct가 이미 바닥(shortcut-first 0.0024, random 0.0072, 기준 0.10)입니다. 판정표는 0행(순서가 확실한 쌍 4개, 최소 5).

- 기준: `criteria.md`와 `criteria-addendum.md`, 태그 `analyses/remaining-t9-solid-on-checker/criteria`, `criteria-addendum`. 잠금 태그 `runs/t9-solid-on-checker/prereg-v1`, `prereg-v2`, `delta-lock`.
- 숫자 출처: `tables/results.json`(`scripts/t9_analyze.py`), 판정표는 `out/t9-solid-on-checker/analysis/verdict.json`.
- 그림: `scripts/make_figures.py` → `figures/t9-responses.png`.

![response](figures/t9-responses.png)

- (나) 이식(파랑): shortcut-first 두 칸은 0.000, 0.001(90% 구간이 ±0.002 안), random 두 칸은 0.006, 0.015로 모두 ±0.03 안입니다. 규칙 1(±0.03 밖이면 "아무 무늬에나 반응")에는 해당하지 않습니다.
- (가) 비교(주황, t3-alpha03: 같은 모델이 자기 무늬를 볼 때): shortcut-first에서 +0.074, +0.221로 큽니다. 규칙 2의 비교 `|(가)| − |(나)|`는 shortcut-first 두 칸 모두 Holm을 통과했습니다(95% 구간 [0.047, 0.099], [0.165, 0.270]).
- 그러나 바닥 규칙(규칙 4)이 먼저 적용되어 "판정 불가(바닥)"입니다. 모델이 이미 바닥이라 (나)의 0에 가까운 response가 "배운 정보에서만 반응"인지 "볼 수 없음"인지 가려지지 않습니다.
- 그래서 결과 전에 기준을 잠근 절반 대조 `run/t9-solid-on-checker-half`(모델 자신의 단색 α 0.15를 깐 사진)를 탐색적 보강으로 더했습니다.
