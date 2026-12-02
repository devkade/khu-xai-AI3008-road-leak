# T8 — 대조 모델의 방법 순서 (확인)

**판정(평균 범위, 대표): 불변.** 지름길을 배우지 않은 대조 모델 4개에서, 순서가 확실한 쌍 3개의 점수 차이 Δ가 모두 ±0.03 안이고 뒤집힌 쌍이 없습니다. 미리 쓴 예측과 같습니다.

- 기준: `reports/t8-control/criteria.md`, 태그 `analyses/remaining-t8-control/criteria`.
- 잠금 태그: `runs/t8-control/prereg-v1`, `prereg-v2`, `delta-lock`.
- 숫자 출처: `tables/results.json`(분석 스크립트 `scripts/t8_analyze.py`), 주 모델의 판정표는 `out/t8-control/analysis/verdict.json`.
- 그림: `scripts/make_figures.py`가 `tables/results.json`에서 그립니다.

![평균 범위의 Δ](figures/t8-delta-summary-range.png)

Δ = (기존 ROAD 쌍 차이) − (번짐 없는 채움 쌍 차이). 왼쪽 대조 모델은 모든 쌍이 초록 띠(±0.03) 안에 있고, 오른쪽 주 모델은 −0.198~+0.225로 크게 움직입니다. 주 모델의 GC–IG는 기존 ROAD에서 순서가 뒤집힙니다(margin −0.043).

![논문 눈금의 Δ](figures/t8-delta-paper-grid.png)

논문 눈금(k 10~90)은 참고값입니다. 대조 모델의 일부 Δ(GC–IG −0.036 등)가 ±0.03을 넘어 같은 규칙에서 판정 불가입니다. 뒤집힘은 없습니다.

한계: 대조 모델에서 GC–IG는 확실한 쌍이 아니라서, 이 판정은 Saliency와의 세 쌍에 대한 것입니다. 대조 모델이 4개라 구간이 넓습니다.
