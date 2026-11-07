# 눈가림 불변식

`tests/test_invariants.py`는 actual imputation과 placebo 채움이 `step7/` 밖에 없고, `quantus.ROAD` 클래스를 쓰지 않고, step7이나 NLI 풀이를 밖에서 import하지 않음을 검사합니다. 이 drive는 일부러 어기는 코드를 넣어 검사가 실제로 잡는지 확인합니다.

## Sub-features

- **IV1.** 손대지 않은 사본은 검사를 통과함.
- **IV2.** `step7` 밖에 `actual_imp`라는 이름이 있으면 실패함.
- **IV3.** `step7` 밖에 `placebo`가 있으면 실패함.
- **IV4.** `quantus.ROAD`를 쓰면 실패함.
- **IV5.** `step7` 밖의 코드가 `roadleak.step7`을 import하면 실패함.
- **IV6.** `imputation`과 `step7` 밖이 `imputation._nli`를 import하면 실패함.

## How to get to it (user POV)

- `uv run pytest tests/test_invariants.py`. pre-commit(`.githooks/pre-commit`)과 CI가 같은 테스트를 돌립니다.

## Driving it with scripts/drive_invariants.py

Preconditions: 저장소의 `src/`와 `tests/test_invariants.py`를 임시 디렉터리에 복사합니다. 실제 `src/`는 건드리지 않습니다.

- **IV1.** 복사본에서 pytest. 출력 `PASS the untouched copy passes tests/test_invariants.py 4 passed`.
- **IV2~IV6.** 복사본마다 위반 파일 하나를 `src/roadleak/`에 넣고 pytest. 출력 `PASS violation is caught, <이름> 1 failed, 3 passed`.

한 줄 명령은 `run_all.sh invariants`입니다. 검사 출력은 `<run>/evidence/invariants/invariants-clean-output.txt`입니다.

## Gotchas

- 이 테스트는 **이름과 import를 정적으로 검사**합니다. `importlib`, 문자열 조립, `getattr`로 이름을 숨기면 잡지 못합니다. 이 drive가 모두 `PASS`여도 눈가림이 완벽하다는 뜻이 아닙니다(`docs/experiment.md` 3.2절 "남는 구멍").
- 위반 사본의 이름(`actual_imp` 등)은 `ACTUAL` 정규식이 잡는 단어입니다. 테스트가 정규식을 바꾸면 이 drive의 위반 목록도 따라 바꿉니다.
- 이 drive의 pytest는 사본 안에서 `--rootdir`를 사본으로 지정해서 실제 `tests/conftest.py`를 읽지 않습니다. `test_invariants.py`는 fixture를 쓰지 않으므로 괜찮지만, 앞으로 fixture를 쓰면 사본에 conftest도 복사해야 합니다.
