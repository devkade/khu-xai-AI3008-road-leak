# T9 solid-on-checker-half — 단색 모델에 (자기 무늬 절반 + 체커보드) 사진 (탐색적 보강)

**판정(미리 정한 규칙 1): 같은 자리의 아무 무늬에나 반응.** (나) 이식의 random 두 칸이 ±0.03 밖입니다(scale ½ +0.029 [+0.023, +0.035], scale 1 +0.051 [+0.042, +0.060]). 같은 모델이 자기 무늬를 볼 때 (가)의 random response는 +0.010, +0.012로 훨씬 작습니다.

**단서:** shortcut-first 칸은 여전히 바닥입니다(번짐 없는 채움 p_correct 0.0134 < 0.10). 이 칸의 (나) response는 −0.003, −0.002로 ±0.03 안이지만, 바닥이라 "반응 없음"과 "볼 수 없음"이 구분되지 않습니다. random 칸은 바닥이 아닙니다(p_correct 0.148). Step 9 판정표는 4행(확실한 쌍이 있고 뒤집힘 없음, 한 방법 이상에서 response가 Holm으로 0 위).

- 구분: **탐색적**. 반대 방향의 바닥 결과를 본 뒤 대칭으로 추가했습니다. 기준은 결과 전에 잠갔습니다(`criteria.md`, 태그 `analyses/remaining-t9-solid-on-checker-half/criteria`). 잠금 태그 `runs/t9-solid-on-checker-half/prereg-v1`, `prereg-v2`, `delta-lock`.
- 기준을 잠근 뒤 코드 버그(underlay 쌍이 `DatasetManifest.require`를 통과하지 못함)를 고쳐 Step 5를 다시 돌렸습니다. 판정 규칙과 설정 값은 그대로입니다(수정은 잠금 전).
- 숫자 출처: `tables/results.json`(`scripts/t9_analyze.py`), 판정표는 `out/t9-solid-on-checker-half/analysis/verdict.json`.
- 그림: `scripts/make_figures.py` → `figures/t9-responses.png`.

![response](figures/t9-responses.png)

- (나) 이식(파랑): shortcut-first −0.003, −0.002(±0.03 안), random +0.029, +0.051(±0.03 밖).
- (가) 비교(주황, t3-alpha03): shortcut-first +0.074, +0.221, random +0.010, +0.012. shortcut-first의 |가|−|나|는 Holm 통과(95% 구간 [0.045, 0.096], [0.164, 0.269]).
- (다) 대조 모델(회색)은 네 칸 모두 ±0.03 안(|response| ≤ 0.001).
- criteria.md는 규칙 1, 2, 3 뒤에 "바닥 확인"을 규칙 4로 따로 적었습니다. 계산 스크립트는 규칙 1을 먼저 평가해 "아무 무늬에나 반응"을 냈고, 이 보고서는 그 출력을 그대로 따르되 위 단서를 함께 적습니다.
