# Gate

모델이 shortcut(주 조건에서는 watermark)에 의존하는지 재는 비율입니다. shortcut image와 clean image의 예측 class가 다른 사진의 비율이고, 주 조건 모델은 0.8 이상, negative control model은 0.1 이하여야 통과합니다. 두 값은 `configs/prereg.yaml`에서 읽습니다.

## Sub-features

- **GT1.** shortcut을 무시하는 모델의 gate는 0.
- **GT2.** shortcut만 읽는 모델의 gate는 1.
- **GT3.** 검증 사진 중 대상 class만 씀. `validation_ids`를 주면 그 밖의 id는 거부. train(모델이 본 사진)도 test(측정 사진)도 쓰지 않음.
- **GT4.** 임계값은 prereg의 `gate_main_min`(0.8)과 `gate_negative_control_max`(0.1). 코드에 상수로 두지 않음. 파일럿 역할은 기준이 없어 `GateError`.
- **GT6.** α 규칙: 후보(`alpha_candidates`) 중 gate와 `alpha_max_clean_drop`을 모두 만족하는 **가장 큰 값**. 하락은 negative control 정확도에서 뺀다. 하나도 없으면 `AlphaError`.
- **GT5.** `models/gate.json`은 한 번만 쓰고, 행 키는 `id`, `role`, `gate`, `checkpoint_sha256`(잠금이 읽는 그 키). 중복 id, 빈 목록, sha256 형식이 아니면 거부.

## How to get to it (user POV)

- `roadleak.models.gate`의 `gate_pairs`, `gate_value`, `passes`, `gate_row`, `write_gate`. α는 `roadleak.models.alpha`의 `choose_alpha`, `alpha_report`, `alpha_candidates`, `non_target_clean_accuracy`.
- `roadleak.provenance.lock.write.select_gate_passed`가 `gate.json`과 prereg 임계값으로 통과 모델을 도출합니다.
- 사용 Step. Step 4(통과 판정), Step 6(잠금이 목록을 읽음).

## Driving it with scripts/drive_gate.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 이미지 8장(대상 class 3)과 예측기 두 개(shortcut을 읽음/무시함).

- **GT1, GT2.** `PASS a model that reads the shortcut passes the main threshold gate 1.00`, `PASS a model that ignores the shortcut stays under the negative-control threshold gate 0.00`.
- **GT3.** `PASS the gate uses the target class only 8 pairs of class 3`.
- **GT4.** `PASS the main threshold is read from the prereg, not hard-coded 0.79 < gate_main_min 0.8`.
- **GT6.** α 규칙: 후보(`alpha_candidates`) 중 gate와 `alpha_max_clean_drop`을 모두 만족하는 **가장 큰 값**. 하락은 negative control 정확도에서 뺀다. 하나도 없으면 `AlphaError`.
- **GT5.** `PASS gate.json holds exactly the rows that were measured`, `PASS gate.json cannot be rewritten in the same run`.
- **GT6.** `PASS the alpha rule picks the largest passing strength chosen 0.5`, `PASS a larger alpha with too much clean-accuracy drop loses`, `PASS when nothing passes, Step 3 gets an error, not a silent fallback`.

## Gotchas

- gate는 **예측 class가 바뀐 비율**입니다. 확률 차이가 아닙니다. 확률이 조금 움직여도 class가 같으면 0으로 셉니다(5절 정의).
- 사진이 대상 class뿐이라 게이트 값은 그 class의 watermark 의존도만 잽니다. 다른 class로 일반화하지 않습니다.
- `alpha`는 아직 정해지지 않았습니다(#21). 이 drive는 alpha를 고르지 않고, 주어진 alpha로 학습된 모델의 gate만 잽니다.
- gate 사진 수(대상 class 검증 사진 약 500장)가 비율을 잴 만큼 충분한지는 Step 3 파일럿에서 흔들림을 보고 판단합니다(#21).
