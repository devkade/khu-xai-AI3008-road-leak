# End to end (Step 0 → 9)

Step 0부터 9까지를 임시 git 저장소에서 한 번에 돌립니다. 각 단계의 산출물이 다음 단계로 이어지는지, 마지막에 판정 행이 나오는지 봅니다. 실제 실험이 아니라 **배선** 확인입니다.

## Sub-features

- **E2E1.** Step 0~7: dataset manifest, prereg-v1·prereg-v2·delta-lock 태그, gate.json, counterfactual 점수, pairs.json, 잠금, actual 점수와 manifest.
- **E2E2.** Step 1: 항등식과 독립 구현 비교를 run에 기록.
- **E2E3.** Step 2: exposure 규칙으로 k를 판정.
- **E2E4.** Step 3: counterfactual 점수에서 summary range를 뽑음.
- **E2E5.** Step 8: actual shard를 디스크에서 읽어 method별 response 구간을 계산(step7 import 없이).
- **E2E6.** Step 9: 판정 행과 이유.
- **E2E7.** watermark shape(#69): prereg에 9개를 등록하면 Step 5·7이 k 1~14로 더 채점하고, Step 8이 `analysis/summary.json`의 `watermark_shapes`에 요약과 통제 검사(밖에서 지운 칸 0, 같은 k의 같은 개수, 다시 센 개수와 점수 행의 일치)를 냅니다.

## How to get to it (user POV)

- 각 단계 모듈을 그대로 부릅니다: `types`, `steps.step1_checks`, `steps.step2_exposure`, `steps.step3_pilot`, `steps.step4_gate`, `imputation.CounterfactualImputation`, `attribution.model_free.shortcut_first_map`, `scoring`(`collect`, `collect.actual_labels` 포함), `steps.step5_pairs`, `provenance.lock.*`, `steps.step7`(builder 안), `stats`, `steps.step9_verdict`. `data`는 이 drive가 임포트하지 않습니다(builder가 합성 데이터를 직접 만듭니다).
- 실제 실행도 같은 순서입니다.

## Driving it with scripts/drive_end_to_end.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. `tests/lockworld.py`의 builder로 Step 0~7을 만든 뒤 1·2·3·8·9를 이어 붙입니다.

- 25개 검사가 PASS해야 합니다(점수 결합, 반전 쌍, bootstrap과 모델 재표집, response 구간 등 Step 1~9 전체). 판정 행은 정확한 값으로 확인합니다(측정값은 행 5, 합성 입력은 행 0·1·2·3·4).
- 증거: `<run>/evidence/end_to_end/end-to-end.json`.

## Gotchas

- 모델은 고정 예측기입니다. 숫자는 배선 확인용이고 실험 결과가 아닙니다.
- 이 scaffold는 쌍 표에 확실한 쌍이 없어서 설계 게이트(`min_certain_pairs`)를 0으로 낮춥니다. 실제 실행에서는 N을 지키므로 판정 0이 먼저 걸릴 수 있습니다.
- 판정의 `min_summary_range_ks`는 1입니다(4절은 k 8개). 이 scaffold의 요약 범위가 k 2개라서 낮춘 값이고, 실제 실행에서는 8개 미만이면 판정 0이 먼저 걸립니다.
- negative control 조건(`is_negative_control_flat`)은 모델이 2개 이상이어야 구간이 납니다. scaffold는 1개라서 함수가 오류를 내는지만 확인하고, 판정에는 대역 값(`True`)을 넣습니다. 실제 실행은 4개입니다. `exposure_ks`는 어떤 ranking 이름에도 exposure 규칙을 계산할 수 있지만(`random`도 포함), 이 scaffold는 `shortcut_first`만 넘기므로 `random`은 한 번도 쓰이지 않습니다(`drive_end_to_end.py:82-86`). `response_by_method`는 호출자가 넘긴 `exposure` 맵에 그 method의 항목이 없으면 `StatsError`를 냅니다.
- 행 1·2의 뒤집힌 쌍은 scaffold에 순서가 확실한 쌍이 없어서 합성 draw(`synthetic|pair`)로 확인합니다. `reversed_pairs`가 Holm(6쌍 기준)과 95% 상한을 계산합니다.
- Step 8은 scale별 라벨과 leak control 라벨을 점수 파일이 아니라 actual manifest의 `labels`에서 읽습니다(`actual_labels`). 눈가림 불변식이 `step7/` 밖에서 그 이름을 쓰지 못하게 하기 때문입니다.
- Step 8은 actual shard를 파일에서 읽습니다. Step 7 패키지를 import하면 import 관문에 막히기 때문이고, 실제 분석도 파일을 읽습니다.
- Step 7은 builder 안에서 이미 돌았습니다. 여기서 다시 돌리면 `write_once`가 거부합니다.
