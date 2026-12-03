# T9 checker-on-solid-half — 체커보드 모델에 (자기 무늬 절반 + 단색) 사진 (탐색적 보강)

**판정: 판정 불가, 바닥이 풀리지 않았다.** 평가 사진에 모델 자신의 체커보드를 절반 세기(α 0.25)로 깔고 단색 마젠타(α 0.3)를 얹어도 번짐 없는 채움의 p_correct가 shortcut-first 0.0010, random 0.0028로 기준 0.10보다 한참 낮습니다. 판정표는 0행(순서가 확실한 쌍 0개, 최소 5).

- 구분: **탐색적**. 첫 run(`t9-checker-on-solid`)의 바닥 결과를 본 뒤 만들었습니다. 기준은 결과 전에 잠갔습니다(`criteria.md`, 태그 `analyses/remaining-t9-checker-on-solid-half/criteria`). 잠금 태그 `runs/t9-checker-on-solid-half/prereg-v1`, `prereg-v2`, `delta-lock`.
- 기준을 잠근 뒤 코드 버그(underlay 쌍이 `DatasetManifest.require`를 통과하지 못함)를 고쳐 Step 5를 다시 돌렸습니다. 판정 규칙과 설정 값은 그대로입니다(코드 수정 `90c2f72`, 잠금 전).
- 숫자 출처: `tables/results.json`(`scripts/t9_analyze.py`), 판정표는 `out/t9-checker-on-solid-half/analysis/verdict.json`.
- 그림: `scripts/make_figures.py` → `figures/t9-responses.png`.

![response](figures/t9-responses.png)

- (나) 이식(파랑): 네 칸 모두 response가 0.000이고 90% 구간이 ±0.0004 안입니다(±0.03 밖이면 규칙 1).
- (가) 비교(주황, t3-checker2): 자기 무늬를 볼 때도 shortcut-first에서 0.000, +0.001로 같은 바닥입니다. 규칙 2의 비교는 shortcut-first 두 칸 모두 Holm을 통과하지 못했습니다.
- 바닥이 절반 세기에서도 풀리지 않으므로 criteria.md 규칙 4에 따라 같은 방향의 세기 변형을 더 하지 않습니다.
