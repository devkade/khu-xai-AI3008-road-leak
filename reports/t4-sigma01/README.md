# T4 — σ 0.1에서의 GC–IG 순서 (확인)

**판정: 판정 불가 (판정표 0행).** 순서가 확실한 쌍이 5개로, 미리 잠근 최소 6개에 못 미칩니다. 확인 가설(GC–IG의 순서 margin 상한 < 0)은 GC–IG가 확실한 쌍이 아니라 **계산 불가**입니다. σ 0.1에서 뒤집힌 쌍은 없습니다(확실한 5쌍의 margin은 모두 양수).

- 기준: `criteria.md`, 태그 `analyses/remaining-t4-sigma01/criteria`. 잠금 태그 `runs/t4-sigma01/prereg-v1`, `prereg-v2`, `delta-lock`.
- 숫자 출처: `tables/results.json`(`scripts/make_tables.py`가 `out/t4-sigma01/analysis/{summary,verdict}.json`과 ext-alpha03의 `summary.json`에서 뽑음), `tables/ceiling.json`(`scripts/t4_ceiling.py`).
- 설정: ext-alpha03 모델 재사용, σ 0.1, 평균 범위 k 5~22(파일럿이 정함), placebo는 black.

![순서 margin](figures/t4-order-margins.png)

- GC–IG의 번짐 없는 채움 점수 차이는 95% 구간이 [−0.052, +0.054]로 0을 포함합니다. σ 0.1에서는 두 방법이 구분되지 않아 "뒤집힘"을 말할 수 없습니다. σ 0.01(ext-alpha03)에서는 확실한 쌍이었고 margin이 −0.043이었습니다.
- σ 0.01에서도 확실했던 4쌍(GC–GBP, GBP–IG, GBP–Sal, IG–Sal)의 margin은 σ 0.1에서 더 작지만 모두 0보다 큽니다. GC–Saliency는 σ 0.01에서 확실한 쌍이 아니었습니다.

![천장 확인](figures/t4-ceiling.png)

- 천장 아님: 번짐 없는 채움 점수의 방법별 평균이 0.12~0.64로 0.95 근처의 방법이 없습니다.
- 예측과 달랐던 것: black placebo가 평탄(±0.03)할 것으로 예측했으나 `placebo_flat`은 false입니다(`tables/results.json`의 `placebo_response`, 반응 0.46~0.64).
- 대조 모델은 평탄(`negative_control_flat` true).
