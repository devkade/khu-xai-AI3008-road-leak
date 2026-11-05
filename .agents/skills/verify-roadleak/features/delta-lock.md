# delta-lock

Step 7 전에 잠금을 확인합니다. 태그 `delta-lock`이 있고, 태그의 `lock.json`이 작업 트리의 파일과 같고, 작업 트리가 깨끗해야 `DeltaLockClearance`가 발급됩니다. `DeltaLockClearance`가 없으면 점수기는 counterfactual이 아닌 채움을 거부합니다.

## Sub-features

- **DL1.** 태그가 없으면 `LockError`.
- **DL2.** 태그가 있고 트리가 깨끗하면 `DeltaLockClearance`(태그와 커밋 sha 포함).
- **DL3.** 커밋되지 않은 변경이 있으면 `LockError`.
- **DL4.** 태그 뒤에 `lock.json`을 고쳐 커밋하면 `LockError`.
- **DL5.** `DeltaLockClearance` 없이 counterfactual이 아닌 채움을 점수기에 넣으면 `DeltaLockRequired`, 샤드는 생기지 않음.
- **DL6.** 알려진 구멍. 태그 뒤에 다른 파일을 깨끗하게 커밋하면 `DeltaLockClearance`가 여전히 발급됨.

## How to get to it (user POV)

- `roadleak.step7.lock.verify_delta_lock("<lock 파일>", repo=<경로>)`.
- Step 7 시작 코드가 부르고, `lock-delta` 스킬이 같은 함수를 부릅니다.

## Driving it with scripts/drive_lock.py

Preconditions: 임시 디렉터리에 `git init`한 저장소와 커밋된 `lock.json`, 그리고 `load_image_pairs`로 발급한 이미지 쌍. 실제 저장소는 쓰지 않습니다.

- **DL1.** 태그 전에 호출. 출력 `PASS no tag fails fatal: Needed a single revision`.
- **DL2.** `git tag delta-lock` 후 호출. 출력 `PASS tagged clean matching tree issues a DeltaLockClearance sha <10자>`.
- **DL3.** `other.txt`를 만들고 호출. 출력 `PASS a dirty tree fails working tree has uncommitted changes`.
- **DL6.** `other.txt`를 커밋하고 호출. `KNOWN a clean commit after the tag ... still gets a DeltaLockClearance`가 나오면 구멍이 아직 있습니다.
- **DL4.** `lock.json`을 고쳐 커밋하고 호출. 출력 `PASS a lock.json that differs from the tag fails`.
- **DL5.** counterfactual도 leaked imputation도 아닌 `sneaky` 타입을 `score_cells`에 넣음. 출력 `PASS scoring an unknown imputation type is refused`와 `PASS the refusal wrote no shard`. 이어서 `LeakedImputation` 하위 클래스를 이 모듈에서 정의하면 `PASS an imputation with a leaked part cannot be defined outside step7`.

한 줄 명령은 `run_all.sh lock`입니다.

## Gotchas

- 이 검사는 **`lock.json`만** 덮습니다. 코드, 모델, 분석 코드, 판정표를 잠그지 않습니다(`docs/experiment.md` 6절이 필요하다고 적은 구멍). DL6이 그 증거입니다.
- 실제 저장소에서 이 drive를 돌리지 않습니다. `delta-lock` 태그는 push하면 되돌리기 어렵습니다.
- `Sneaky`는 actual imputation이 아닙니다. 가드만 시험합니다. 진짜 actual imputation을 만드는 코드는 Step 7 패키지 안에서만 쓸 수 있고, PR4가 그 패키지를 만듭니다.
- 가드는 사고를 막고 의도는 막지 못합니다(`clearance.py` docstring). 이 drive가 통과해도 "구조로 막혔다"가 아니라 "실수로는 안 된다"입니다.
