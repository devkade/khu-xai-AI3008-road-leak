# delta-lock

Step 7 전에 잠금을 확인합니다. 태그 `delta-lock`이 있고, 태그의 `lock.json`이 작업 트리의 파일과 같고, 작업 트리가 깨끗해야 `DeltaLockClearance`가 발급됩니다. `DeltaLockClearance`가 없으면 점수기는 counterfactual이 아닌 채움을 거부합니다.

## Sub-features

- **DL1.** 태그가 없으면 `LockError`.
- **DL2.** 태그가 있고 트리가 깨끗하면 `DeltaLockClearance`(태그와 커밋 sha 포함).
- **DL3.** 커밋되지 않은 변경이 있으면 `LockError`.
- **DL4.** 태그 뒤에 `lock.json` 또는 `pairs.json`을 고쳐 커밋하면 `LockError`.
- **DL5.** leaked part가 있는 imputation은 clearance 없이 만들 수 없고, `step7` 밖에서는 정의할 수 없음(`DeltaLockRequired`). 이 가드는 실제로 있고(`imputation/__init__.py`의 `LeakedImputation.__init__`) 코드에서 확인했지만, `scripts/drive_lock.py`에는 이 가드를 두드리는 검사가 없습니다. 이 가드는 `tests/test_scoring.py`만 닫습니다.
- **DL6.** 잠긴 경로(`paths.LOCKED_PATHS`: `types.py`, `imputation/`, `scoring/`, `steps/step7/`, `stats.py`, `steps/step9_verdict.py`, `steps/step8_shapes.py`, `run_step7.py`)를 태그 뒤에 커밋하면 `LockError`. 그 밖의 파일은 통과하고 `changed_since_lock`이 보고함.
- **DL7.** 값의 출처. summary range는 `prereg-v2`, equivalence bound와 통과 모델 목록은 `delta-lock`에서 읽음. `pairs.json`의 불확실한 쌍이 남아 있음.
- **DL8.** Step 7 수락 검사. scale 1 actual imputation이 Quantus와 1e-9 안에서 같음(100행 중 표본). 결과는 actual manifest(`scores/actual/manifest.json`)의 `selfcheck` 필드이고 `scoring.collect.actual_selfcheck`로 읽습니다.
- **DL9.** `roadleak.steps.step7`은 일반 모듈에서 import할 수 없음(`ImportError`).
- **DL10.** CI는 `delta-lock` 태그가 있으면 **태그 안 코드**로 검사를 다시 돌림(`scripts/verify_delta_lock_from_tag.py`). 작업 트리의 `verify.py`를 약하게 고쳐도 CI는 태그의 검사기를 쓰므로 통과하지 못함. 태그가 없으면 "잠긴 것이 없다"로 통과.

## How to get to it (user POV)

- `roadleak.provenance.lock.verify.verify_delta_lock(reg: Preregistered, *, require_push: bool)`. Step 7 시작 코드(`run_step7.py`)가 부르고, `DeltaLockValues`가 값마다 정해진 태그에서 읽습니다. `require_push`는 키워드 전용이고 기본값이 없어 생략이 눈에 보입니다.
- Step 6이 `provenance.lock.write.write_lock(reg: Preregistered)`로 `lock.json`을 만들고, 커밋·태그·push는 사람이 합니다.

## Driving it with scripts/drive_lock.py

Preconditions: `tests/lockworld.py`의 `build_lock_ready_repo`가 만드는 임시 저장소. Step 0부터 7까지 한 번에 만들고(prereg-v1, prereg-v2, delta-lock 태그, 잠금, Step 7 점수와 manifest), 실제 저장소는 쓰지 않습니다. 임시 저장소에는 bare 원격이 있고 태그도 push되지만, drive는 `require_push=False`로 불러 push 검사를 건너뜁니다. push 검사는 `tests/test_lock.py`가 `require_push=True`로 다룹니다. 이 인자는 기본값이 없어 눈에 보입니다.

- **DL2.** 저장소는 태그와 잠금이 이미 된 채로 만들어지므로 먼저 호출. 출력 `PASS a locked world passes and issues a DeltaLockClearance lock commit <10자>`.
- **DL1.** 태그를 지우고 다시 호출. 출력 `PASS no tag fails tag delta-lock is missing`.
- **DL3.** `uncommitted.txt`를 만들고 호출. 출력 `PASS a dirty tree fails working tree has uncommitted changes`.
- **DL6.** `src/roadleak/scoring/key.py`를 고쳐 커밋하면 `PASS a commit that touches a locked path fails`. 이어서 `docs/note.md`만 커밋하면 `PASS a commit outside the locked paths passes, and the change is reported`.
- **DL7.** `DeltaLockValues`로 summary range와 bound를 읽고, `pairs.json`의 불확실한 쌍 수를 확인.
- **DL8.** actual manifest의 `selfcheck.max_gap`이 1e-9보다 작음(관측값 3.3e-16).
- **DL9.** `uv run python -c "import roadleak.steps.step7.imputations"`가 `ImportError`(`Step 7 code`).
- **DL10.** `scripts/verify_delta_lock_from_tag.py`를 그 저장소에서 돌림. 출력 `PASS the CI verifier passes on a locked repository`. 이어서 잠긴 경로를 고치고 작업 트리 `verify.py`를 약하게 만든 뒤 다시 돌리면 `PASS a weakened working-tree verifier does not hide a locked-path change in CI`.
- **DL4.** `lock.json`을 고쳐 커밋하고 호출. 출력 `PASS a lock.json that differs from the tag fails`. 이어서 `pairs.json`을 고치면 `PASS pairs.json edited after the tag fails`.
- **DL5은 이 drive에 없습니다.** `Sneaky` 타입과 알 수 없는 imputation 거부는 `tests/test_scoring.py`가 다룹니다. 이 skill은 정적 검사로만 가드의 존재를 확인했습니다(위 DL5).
- 코드에는 있지만 이 drive가 두드리지 않는 거부: run이름 불일치, 태그에 actual-imputation manifest가 커밋된 경우, push 거부(모두 `verify_delta_lock` 안의 `LockError`).

한 줄 명령은 `run_all.sh lock`입니다.

## Gotchas

- CI는 태그의 검사기를 돌립니다. 태그가 없는 저장소에서는 아무것도 하지 않고 0으로 끝납니다. 태그가 있어도 체크아웃에 `out/<run>/`이 전혀 없는 run(그 run의 브랜치가 아닌 main, 기능 PR)은 건너뜁니다. 그 run의 파일이 커밋이나 디스크에 하나라도 있으면 검사합니다.
- 잠금이 덮는 코드는 `paths.LOCKED_PATHS`가 정합니다. 지금은 `types.py`, `imputation/`, `scoring/`, `steps/step7/`, `stats.py`, `steps/step9_verdict.py`, `steps/step8_shapes.py`, `run_step7.py`입니다. `provenance/`는 잠그지 않습니다. 검사기가 자기 자신을 잠글 수 없으므로, `verify.py`를 약하게 고치는 것은 구조가 아니라 절차(작성자 분리, CI, 리뷰)로 막습니다(#19).
- 실제 저장소에서 이 drive를 돌리지 않습니다. `delta-lock` 태그는 push하면 되돌리기 어렵습니다.
- `Sneaky`는 actual imputation이 아닙니다. 진짜 actual imputation을 만드는 코드는 Step 7 패키지 안에서만 쓸 수 있습니다. `Sneaky`는 `tests/test_scoring.py`에만 있고 이 skill의 drive에는 없습니다.
- 가드는 사고를 막고 의도는 막지 못합니다(`provenance/lock/verify.py`의 모듈과 `DeltaLockClearance` docstring). 이 drive가 통과해도 "구조로 막혔다"가 아니라 "실수로는 안 된다"입니다.
