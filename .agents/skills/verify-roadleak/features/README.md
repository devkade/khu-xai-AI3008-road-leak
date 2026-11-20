# roadleak verification map

이 디렉터리는 roadleak의 동작을 검증하는 유지 대상 목록입니다. 구동하기 전에 이 색인을 읽고 해당 기능 파일을 레시피로 씁니다.

## Baseline preconditions

- 저장소 루트에서 `uv sync --locked`를 마친 상태.
- `scripts/doctor.sh`가 `DOCTOR OK`를 낼 것. Quantus 0.6.0, `out/` 깨끗함이 조건입니다.
- 이 검증이 만들지 않은 상태에 의존하지 않습니다. 모든 데이터는 합성 이미지이고 모든 쓰기는 임시 디렉터리입니다.
- `VERIFY_ROADLEAK_OUT`을 지정하면 증거 위치를 바꿉니다(기본 `/tmp/verify-roadleak`).

## Driving conventions

- 항상 저장소 루트에서 `uv run python ...`으로 구동합니다. 스크립트는 `--out <dir>`만 받습니다.
- 공개 함수만 부릅니다. 내부 모듈(`imputation._nli` 제외 `_`로 시작하는 것)을 직접 건드리지 않습니다.
- 실제 저장소에 태그, 커밋, `out/` 쓰기를 하지 않습니다. 잠금 검사는 임시 git 저장소에서만 합니다.
- actual imputation과 placebo를 만들지 않습니다(`docs/experiment.md` 3.2절).

## Proof and skip reporting

- 증거는 명령 출력과 `<drive>.json`입니다. 두 개를 같이 남깁니다.
- 상태는 `PASS`, `FAIL`, `KNOWN`(알려진 결함이 아직 있음), `FIXED`(알려진 결함이 사라짐)입니다.
- 검사가 잡는다는 것은 코드를 일부러 약하게 만든 사본에서 `FAIL`이 나는지로 확인합니다.
- 도달하지 못한 경로는 시도한 명령과 맞지 않은 전제를 적습니다. 다른 경로로 대신 검증했다고 말하지 않습니다.
- 합성 데이터의 숫자는 실험 결과가 아닙니다. 보고서나 `out/`로 옮기지 않습니다.

## Feature entry contract

각 기능 파일은 H1과 한 문단으로 시작하고 H2 네 개를 순서대로 씁니다. `Sub-features`, `How to get to it (user POV)`, `Driving it with <harness>`, `Gotchas`입니다.

## Features

- [Counterfactual imputation](./counterfactual-imputation.md) 채움 계산, 분해 항등식, leaked part의 크기, 이웃만 지운 경우.
- [ROAD 점수와 재개](./road-scoring-resume.md) 샤드 쓰기, 행 수 검사, 이어 하기, 오래된 샤드 재사용 결함.
- [end-to-end](./end-to-end.md) Step 0~9를 한 번에 도는 배선 확인.
- [verdict](./verdict.md) Step 9: 통계와 판정표 0~7.
- [pairs](./pairs.md) Step 5: method 쌍 표, pairs.json, reference order.
- [pilot](./pilot.md) Step 3: summary range, 쌍 구간과 N, prereg-v2.
- [step 1 checks](./step1-checks.md) 항등식, 누출 0의 비트 일치, 참조 구현 비교.
- [gate](./gate.md) shortcut에 의존하는지 재는 비율과 gate.json.
- [data](./data.md) 분할(train/validation/test), dataset manifest, 레코드 → 발급된 쌍.
- [attribution](./attribution.md) Captum 4종, random 통제, IG completeness, map 해시.
- [exposure geometry](./exposure-geometry.md) 모델 없는 Step 2 기하: coverage, 두 ranking, 부분 덮임 k 수.
- [delta-lock](./delta-lock.md) 태그와 blob과 clean tree 검사, DeltaLockClearance 가드.
- [train](./train.md) 학습 도구, 재개 결정론, predictor, Step 3/4 학습 계획.
- [눈가림 불변식](./invariants.md) actual imputation, Quantus ROAD, step7 import를 어기는 코드를 검사가 잡는지.
