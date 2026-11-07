# End to end (Step 0 → 9)

Step 0부터 9까지를 임시 git 저장소에서 한 번에 돌립니다. 각 단계의 산출물이 다음 단계로 이어지는지, 마지막에 판정 행이 나오는지 봅니다. 실제 실험이 아니라 **배선** 확인입니다.

## Sub-features

- **E2E1.** Step 0~7: dataset manifest, prereg-v1·prereg-v2·delta-lock 태그, gate.json, counterfactual 점수, pairs.json, 잠금, actual 점수와 manifest.
- **E2E2.** Step 1: 항등식과 독립 구현 비교를 run에 기록.
- **E2E3.** Step 2: exposure 규칙으로 k를 판정.
- **E2E4.** Step 3: counterfactual 점수에서 summary range를 뽑음.
- **E2E5.** Step 8: actual shard를 디스크에서 읽어 method별 response 구간을 계산(step7 import 없이).
- **E2E6.** Step 9: 판정 행과 이유.

## How to get to it (user POV)

- 각 단계 모듈을 그대로 부릅니다: `types`, `data`, `checks.step1`, `exposure`, `pilot`, `models.gate`, `scoring`, `analysis.pairs`, `provenance.lock.*`, `step7`(builder 안), `analysis.stats`, `analysis.verdict`.
- 실제 실행도 같은 순서입니다.

## Driving it with scripts/drive_end_to_end.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. `tests/lockworld.py`의 builder로 Step 0~7을 만든 뒤 1·2·3·8·9를 이어 붙입니다.

- 9개 검사가 PASS해야 합니다. 마지막 줄이 `step 9 returns a verdict row with its reason row 3|4|5: ...`입니다.
- 증거: `<run>/evidence/end-to-end/end_to_end.json`.

## Gotchas

- 모델은 고정 예측기입니다. 숫자는 배선 확인용이고 실험 결과가 아닙니다.
- 이 scaffold는 쌍 표에 확실한 쌍이 없어서 설계 게이트(`min_certain_pairs`)를 0으로 낮춥니다. 실제 실행에서는 N을 지키므로 판정 0이 먼저 걸릴 수 있습니다.
- Step 8은 actual shard를 파일에서 읽습니다. Step 7 패키지를 import하면 import 관문에 막히기 때문이고, 실제 분석도 파일을 읽습니다.
- Step 7은 builder 안에서 이미 돌았습니다. 여기서 다시 돌리면 `write_once`가 거부합니다.
