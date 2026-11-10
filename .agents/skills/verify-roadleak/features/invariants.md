# 눈가림 불변식

`tests/test_invariants.py`는 actual imputation과 placebo 채움이 `steps/step7/` 밖에 없고, `quantus.ROAD` 클래스를 쓰지 않고, step7이나 NLI 풀이를 밖에서 import하지 않고, 도구가 `steps/`를 import하지 않음을 검사합니다. 이 drive는 일부러 어기는 코드를 넣어 검사가 실제로 잡는지 확인합니다.

## Sub-features

- **IV1.** 손대지 않은 사본은 검사를 통과함.
- **IV2.** `step7` 밖에 `actual_imp`라는 이름이 있으면 실패함.
- **IV3.** `step7` 밖에 `placebo`가 있으면 실패함. `ACTUAL` 정규식은 `counterfactual_imputation`, `placebo_size_rule`, `placebo_flat`은 일부러 비류(carve-out)합니다. "`placebo`가 들어가면 무조건 실패"는 틀립니다.
- **IV4.** `quantus.ROAD`를 쓰거나 `from quantus import ROAD`로 가져오면 실패함. `noisy_linear_imputation` 함수는 허용됩니다.
- **IV5.** `step7` 밖의 코드가 `roadleak.steps.step7`을 import하면 실패함. `step7`은 `steps/step7/` 디렉터리나 `steps/step7.py` 단일 파일 둘 다를 가리킵니다. `steps/` 안의 다른 Step 모듈도 `step7` 밖입니다(IV8).
- **IV6.** `imputation`과 `step7` 밖이 `imputation._nli`를 import하면 실패함.
- **IV7.** `placebo` carve-out이 더 긴 이름을 가리지 않는지 확인하는 정적 테스트(`test_the_placebo_exclusion_does_not_hide_longer_names`, `fe943ea`에서 추가). `placebo_flat_x`, `placebo_size_rule2`는 잡히고 `is_placebo_flat`, `placebo_size_rule`은 잡히지 않아야 합니다. drive가 이 테스트를 따로 두드리지는 않고, pytest 집계(7 passed)에만 들어있습니다.
- **IV8.** `steps/` 안의 다른 Step 모듈(예: `steps/step5_extra.py`)이 actual imputation 이름을 쓰거나 `roadleak.steps.step7`을 import하면 실패함. `step7`을 `steps/` 아래로 옮긴 뒤 생긴 경계라서 따로 확인합니다.
- **IV10.** `extensions/` 밖의 코드가 `roadleak.extensions`(확장 shortcut, `docs/experiment.md` 3.4절)를 import하면 실패함(`test_only_the_extensions_import_the_extensions`).
- **IV9.** `steps/` 밖의 도구가 `roadleak.steps`의 모듈을 import하면 실패함(`test_the_toolkit_does_not_import_the_steps`, AGENTS.md "코드 구조").

## How to get to it (user POV)

- `uv run pytest tests/test_invariants.py`. pre-commit(`.githooks/pre-commit`)과 CI가 같은 테스트를 돌립니다.

## Driving it with scripts/drive_invariants.py

Preconditions: 저장소의 `src/`와 `tests/test_invariants.py`를 임시 디렉터리에 복사합니다. 실제 `src/`는 건드리지 않습니다.

- **IV1.** 복사본에서 pytest. 출력 `PASS the untouched copy passes tests/test_invariants.py 7 passed`.
- **IV2~IV6, IV8~IV10.** 복사본마다 위반 파일 하나를 `src/roadleak/`에 넣고 pytest. 출력 `PASS violation is caught, <이름> 1 failed, 6 passed`. 도구가 step7을 import하는 경우는 코드 구조 검사도 함께 걸려 `2 failed, 5 passed`입니다.

한 줄 명령은 `run_all.sh invariants`입니다. 검사 출력은 `<run>/evidence/invariants/invariants-clean-output.txt`입니다.

## Gotchas

- 이 테스트는 **이름과 import를 정적으로 검사**합니다. `importlib`, 문자열 조립, `getattr`로 이름을 숨기면 잡지 못합니다. 이 drive가 모두 `PASS`여도 눈가림이 완벽하다는 뜻이 아닙니다(`docs/experiment.md` 3.2절 "남는 구멍").
- 위반 사본의 이름(`actual_imp` 등)은 `ACTUAL` 정규식이 잡는 단어입니다. 테스트가 정규식을 바꾸면 이 drive의 위반 목록도 따라 바꿉니다.
- 이 drive의 pytest는 사본 안에서 `--rootdir`를 사본으로 지정해서 실제 `tests/conftest.py`를 읽지 않습니다. `test_invariants.py`는 fixture를 쓰지 않으므로 괜찮지만, 앞으로 fixture를 쓰면 사본에 conftest도 복사해야 합니다.
