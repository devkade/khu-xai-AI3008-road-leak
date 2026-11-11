# Pilot (Step 3)

파일럿의 counterfactual 점수에서 `prereg-v2`가 고정할 세 값을 뽑습니다. summary range, α, N입니다. 실제 파일럿 학습은 `prereg-v1` 태그 뒤에 하므로, 이 drive는 합성 점수 표로 파이프라인만 확인합니다.

## Sub-features

- **PL1.** summary range: k가 exposure이고, random을 뺀 4 method 중 2개 이상에서 counterfactual 확률이 0.1~0.9 안인 k.
- **PL2.** k가 8개 미만이면 `PilotError`(Step 3 실패). 조용히 통과하지 않음.
- **PL3.** 쌍 구간: method 쌍마다 counterfactual 점수 차이의 bootstrap 구간. 0을 포함하지 않으면 certain. 입력 표는 `model_id`, `pair_id`, `ranking`, `score` 열이 다 있어야 하고, NaN 점수나 같은 `(model_id, pair_id, ranking)`의 중복 행은 `PilotError`.
- **PL4.** N은 certain 쌍의 수로 계산하고, 팀이 `prereg-v2`에 고정.
- **PL5.** `write_prereg_v2`는 허용된 키(`summary_range_ks`, `probability_window`, `order_certain_min_n`, `alpha`, `watermark_size`)만 씀. 다른 키를 넣으면 `PilotError`. `watermark_size`는 Step 2가 정하고 `prereg-v2` 태그가 소유하므로 이 허용 목록에 있고(drive의 인라인 prereg는 `step: 0`으로 적지만 `configs/prereg.yaml`은 `step: 2`), `min_methods`/`summary_min_ks`는 이제 prereg 키이지만 `steps/step3_pilot.py`는 아직 상수/기본값을 씁니다.

## How to get to it (user POV)

- `roadleak.steps.step3_pilot`의 `summary_range_ks`, `require_summary_range`, `pair_difference_intervals`, `count_certain_pairs`, `decisions_from_pilot`, `write_prereg_v2`.
- 사용 Step. Step 3(파일럿), 이후 모든 판정은 `prereg-v2`의 값으로 돕니다.

## Driving it with scripts/drive_pilot.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 점수 표(4 method + random, k 1~20, 쌍 4개).

- **PL1.** `PASS the summary range keeps the k where two methods sit inside the window 12 k`.
- **PL2.** `PASS eight k are required and twelve pass`, `PASS a short range fails Step 3 instead of passing quietly`.
- **PL3, PL4.** `PASS a clear difference is certain and a zero difference is not`, `PASS N is read off the pilot's certain pairs n_certain 1`.
- **PL5.** `PASS prereg-v2 holds the three decided values`, `PASS Step 3 cannot write a key it does not own`.

총 7줄입니다.
- 증거: `<run>/evidence/pilot/prereg_v2.yaml`, `pilot_summary.json`.

## Gotchas

- 이 drive는 합성 표입니다. 실제 파일럿은 검증 사진으로 점수를 내야 하고, `prereg-v1` 태그가 먼저입니다.
- bootstrap은 사진 쌍을 다시 뽑습니다. 모델이 두 개 이상이면 모델과 image pair ID를 각각 다시 뽑고 같은 ID 목록을 모델들이 공유합니다(`stats.bootstrap`, `pair_ids` 필수). 쌍이 2개 미만이면 `PilotError`입니다.
- summary range의 확률 창(0.1/0.9)은 Step 3이 `prereg-v2`에 확정합니다. 코드에 상수로 두지 않았습니다.
