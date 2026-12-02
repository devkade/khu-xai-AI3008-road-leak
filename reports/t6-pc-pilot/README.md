# T6 1단계 — pc 60~90% 파일럿

**결과: gate가 0.8 이상인 pc가 없다.** 네 점 모두 임계 0.8 아래이고 pc가 오를수록 gate도 오릅니다(단조). 규칙대로 **2단계(본 실험)는 돌리지 않았습니다.**

| pc | gate | 판정에 사용 |
|---|---|---|
| 50% (파이프라인 확인) | 0.222 | 아니오 |
| 60% | 0.286 | 예 |
| 70% | 0.338 | 예 |
| 80% | 0.370 | 예 |
| 90% | 0.596 | 예 |

- 숫자 출처: `tables/gates.json`, `tables/verdict.json`. 기준: `criteria.md`(태그 `analyses/remaining-t6-pc-pilot/criteria`). 잠금 태그 `runs/t6-pc-pilot/prereg-v1`.
- pc 0.5의 gate 0.222는 기존 값 0.226과 0.05 이내라 파이프라인 확인을 통과했습니다.
- 모델이 pc마다 하나뿐이라 구간이 없습니다. 단조는 점 네 개에 대한 말입니다.
- 그림: `scripts/make_figures.py` → `figures/t6-gate-vs-pc.png`.

![gate와 pc](figures/t6-gate-vs-pc.png)

해석 범위: 이 결과는 "watermark를 학습 사진 일부에만 붙이는 방식으로는 gate 0.8에 닿지 않는다"까지입니다. "지름길 세기"를 다른 축(번짐 영역 크기 등)으로 조절하는 대안은 돌리지 않았습니다.
