# 설계 D3 기록

`docs/experiment.md`를 실행하는 코드베이스 구조를 고른 과정과 근거입니다. 결론은 이슈 #19에 있고, 이 디렉터리는 그 근거를 보관합니다. 결정 목록과 구현 순서는 #20, 아직 정하지 않은 값은 #21에 있습니다.

## 무엇이 있나

| 파일 | 내용 | 상태 |
|---|---|---|
| `DESIGN.md` | 구조, 핵심 타입, Step과 모듈의 대응, 불변식별로 막는 방법과 남는 우회, 정직한 약점 9개, 사람이 정할 것, 현재 코드와의 차이, 새 용어 10개 | **(확인됨)**. 스켈레톤으로 시험한 결과와 함께 씀 |
| `requirements.md` | `docs/experiment.md`의 규범 문장을 348개로 쪼갠 표. 종류(INVARIANT, COMPUTE, ARTIFACT, GATE, DECISION, PROCESS, STAT)와 "코드로 강제할 수 있는가" | **(확인됨)**. 모호한 27개와 Step을 건너는 산출물 23개를 따로 모음 |
| `trace.csv` | 요구 348개마다 주인 모듈과 방어 기제(type, import, runtime, test, human, none)와 `skeleton_backed` | **(확인됨)**. 스켈레톤이 실제로 있는 행은 90개(26%) |
| `attacks/RESULTS.md` | 불변식 8개를 어기는 시도 91건. 결과(차단 방법, 못 막음)와 실제 예외 메시지 | **(확인됨)**. 73건 차단, 18건 못 막음 |
| `attacks/rows.json` | 위 표의 기계 판독본. 나중에 다시 돌려 회귀를 볼 때 비교 대상 | **(확인됨)** |
| `replay.md` | 지난 문서 변경 8건(PR #16, #18, `main`의 출력 이름 변경)을 이 구조에 적용했을 때 바뀌는 파일 수 | **(해석)**. 실제 변경은 문서만 바꿨으므로 추정 |
| `TOY_OUTPUT.txt` | 합성 이미지 20장으로 Step 2에서 7까지 돈 출력. Step 7 중단과 재개, Quantus selfcheck 100행, manifest 검사, 바뀐 체크포인트 셀 거부 | **(확인됨)** |
| `brief.md` | 설계를 시킨 지시서. 같은 조건으로 다시 시험할 때 씀 | **(확인됨)** |

## 스켈레톤은 어디에 있나

스켈레톤(패키지 1,616줄, 테스트 337줄)과 공격 재현 스크립트는 **`design/d3-skeleton` 브랜치**에 있습니다. 이 저장소의 코드가 아니고 세 이음매만 만든 시험용이라 `main` 계열에 두지 않았습니다. 패키지 이름은 기존 `roadleak`과 함께 import하려고 `roadleak_d`입니다.

```sh
git fetch origin design/d3-skeleton
git show design/d3-skeleton:design/d3/skeleton/roadleak_d/types.py | head -20
```

다시 시험하려면 그 브랜치로 이동해 다음을 돌립니다.

```sh
cd <branch worktree>
PYTHONPATH=design/d3/skeleton uv run python design/d3/skeleton/toy_run.py
PYTHONPATH=design/d3/skeleton uv run pytest -q design/d3/skeleton/tests
uv run --with pyright pyright design/d3/skeleton/roadleak_d design/d3/skeleton/run_step7.py
PYTHONPATH=design/d3/skeleton uv run python design/d3/attacks/run_attacks.py
```

`attacks/run_attacks.py`는 임시 디렉터리에 git 저장소를 만들어 돌립니다. 이 저장소에는 태그를 만들지 않습니다.

## 이 구조가 코드에 반영된 정도

- 저장소 `src/roadleak/`는 아직 옛 구조이고 이름 정리(`ImagePair`, `shortcut`)까지만 들어갔습니다.
- 이 구조를 옮기는 일은 #20의 PR0부터 PR12가 맡습니다.
- 검증은 `verify-roadleak` skill이 현재 코드를 대상으로 하고, 이름이 바뀌는 PR마다 그 skill의 `features/`와 drive를 같이 고칩니다.

## 읽는 순서

1. `#19`로 결론과 고정한 결정을 봅니다.
2. 이 디렉터리의 `DESIGN.md` 1절(구조)과 2절(불변식별로 막는 방법)을 봅니다.
3. `attacks/RESULTS.md`의 "NOT blocked" 목록과 `DESIGN.md` 3절(약점)을 봅니다. 이 구조가 못 막는 것을 먼저 아는 편이 낫습니다.
4. `trace.csv`로 요구 하나가 어디에 있는지 찾습니다.
