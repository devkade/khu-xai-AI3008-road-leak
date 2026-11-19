# Gate

모델이 shortcut(주 조건에서는 watermark)을 정답의 단서로 쓰는지 재는 비율입니다. 주 조건 모델은 대상 class 사진에서 shortcut image와 clean image의 예측 class가 다른 비율이 0.8 이상, negative control model은 대상 class가 아닌 사진에서 shortcut image만 대상 class로 예측되는 비율이 0.05 이하여야 통과합니다. 두 값은 `configs/prereg.yaml`에서 읽습니다. negative control의 정의와 기준은 run-001 뒤에 바뀌었습니다(experiment.md 5절 gate).

## Sub-features

- **GT1.** shortcut을 무시하는 모델의 gate는 0(주 조건 정의와 negative control 정의 모두).
- **GT2.** shortcut만 읽는 모델의 gate는 1. negative control 정의로 재면 이 모델은 기준을 넘어 탈락합니다.
- **GT3.** 주 조건 gate는 검증 사진 중 대상 class만, negative control gate는 대상 class가 아닌 사진만 씀(`gate_pairs(pairs, role, target_class)`). 이 필터는 `label`만 봅니다. `validation_ids`를 **호출자가 넘기면** 그 밖의 id를 거부하는 추가 검사가 돕니다(`gate_pairs(..., validation_ids=...)`). train(모델이 본 사진)도 test(측정 사진)도 쓰지 않는 것은 호출자가 validation split만 건넨다는 약속에 기댑니다.
- **GT4.** 임계값은 prereg의 `gate_main_min`(0.8)과 `gate_negative_control_max`(0.05). 코드에 상수로 두지 않음. 파일럿 역할은 기준이 없어 `GateError`. `write_gate`는 `main`/`negative_control` 이외의 role을 가진 행도 거부합니다.
- **GT5.** `models/gate.json`은 한 번만 쓰고, 행 키는 `id`, `role`, `gate`, `checkpoint_sha256`(잠금이 읽는 그 키). 중복 id, 빈 목록, `[0,1]` 밖 gate 값, sha256 형식이 아니면 거부.
- **GT6.** α 규칙: 후보(`alpha_candidates`, prereg에서 읽음) 중 gate(`gate_main_min` 이상)와 `alpha_max_clean_drop`을 모두 만족하는 **가장 큰 값**. 하락은 non-target class에서 잰 negative control 정확도에서 pilot 정확도를 뺀 값입니다. 두 경계는 `FLOAT_SLACK`만큼 포함(inclusive)입니다. 측정된 pilot alpha 집합이 등록된 후보와 정확히 같아야 하고(`AlphaError`), gate나 accuracy가 NaN/∞이면 거부합니다. reference(negative control) 행은 정확히 하나여야 합니다. 하나도 통과하지 않으면 `choose_alpha`는 `AlphaError`를 내지만, `alpha_report`는 `chosen_alpha: None`인 표를 그대로 돌려줍니다.

## How to get to it (user POV)

- `roadleak.steps.step4_gate`의 `gate_pairs`, `gate_value`, `passes`, `gate_row`, `write_gate`. α는 `roadleak.steps.step3_alpha`의 `choose_alpha`, `alpha_report`, `alpha_candidates`, `non_target_clean_accuracy`.
- `roadleak.provenance.lock.write.select_gate_passed`가 `gate.json`과 prereg 임계값으로 통과 모델을 도출합니다. HEAD에 커밋된 `gate.json`이 있어야 하고, `n_main_models`/`n_negative_control_models`와 `min_main_pass`/`min_negative_control_pass` 개수 조건도 함께 봅니다.
- 사용 Step. Step 4(통과 판정), Step 6(잠금이 목록을 읽음).

## Driving it with scripts/drive_gate.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 이미지 8장(대상 class 3)과 예측기 두 개(shortcut을 읽음/무시함).

- **GT1, GT2.** `PASS a model that reads the shortcut passes the main threshold gate 1.00`, `PASS a model that ignores the shortcut stays under the negative-control threshold gate 0.00`, `PASS a model the shortcut turns into the target class fails the negative-control threshold gate 1.00`.
- **GT3.** `PASS the gate is a share, so it lies in [0,1]`, `PASS the main gate uses the target class only 8 pairs of class 3`, `PASS the negative-control gate uses the other classes only 8 pairs not of class 1`. 예측기가 class 0과 1만 내므로 negative control 검사는 대상 class를 1로 둡니다. drive는 `validation_ids`를 넘기지 않으므로, 이 drive가 증명하는 것은 label 필터뿐이고 id 거부는 증명하지 않습니다.
- **GT4.** `PASS the main threshold is read from the prereg, not hard-coded 0.79 < gate_main_min 0.8`.
- **GT5.** `PASS gate.json holds exactly the rows that were measured`, `PASS gate.json cannot be rewritten in the same run`, `PASS the rows carry the keys the lock reads`.
- **GT6.** `PASS the alpha rule picks the largest passing strength chosen 0.5 (gate >= 0.8, drop <= 0.02)`, `PASS a larger alpha with too much clean-accuracy drop loses`, `PASS when nothing passes, Step 3 gets an error, not a silent fallback`.

## Gotchas

- gate는 **예측 class가 바뀐 사진의 비율**입니다. 확률 차이가 아닙니다. 확률이 조금 움직여도 class가 같으면 0으로 셉니다(5절 정의).
- 주 조건 gate는 바뀐 방향을 따지지 않습니다. negative control gate는 대상 class로 바뀐 것만 셉니다. 12×12 칸은 watermark를 본 적 없는 모델에서도 애매한 사진의 예측을 양방향으로 흔들어, 주 조건 정의로 재면 약 0.1이 나옵니다(run-001).
- `alpha`는 아직 정해지지 않았습니다(#21). 이 drive는 alpha를 고르지 않고, 주어진 alpha로 학습된 모델의 gate만 잽니다.
- gate 사진 수(대상 class 검증 사진 약 500장)가 비율을 잴 만큼 충분한지는 Step 3 파일럿에서 흔들림을 보고 판단합니다(#21).
