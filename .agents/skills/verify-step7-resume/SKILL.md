---
name: verify-step7-resume
description: roadleak의 Step 7(actual imputation 점수, self check, actual manifest 쓰기)이 어느 지점에서 죽어도 다시 돌려 이어 갈 수 있는지를 TLA+ 모델로 모든 순서에 걸쳐 확인합니다. run_step7.py, scoring/cells.py의 score_cells, provenance/run.py의 write_once, scoring/collect.py의 write_manifest, provenance/lock/verify.py의 깨끗한 작업 트리 검사, .gitignore의 out/ 규칙을 바꾸거나 리뷰할 때 씁니다.
---

# Step 7 중단과 재개 검증

Step 7은 실험에서 actual imputation 점수를 만드는 유일한 단계이고, 몇 시간 걸립니다. 프로세스가 중간에 죽으면 같은 명령을 다시 돌려 이어 가야 합니다(`run_step7.py`의 주석과 `docs/experiment.md` 3.2절). 이 skill은 그 약속을 TLA+ 모델로 확인합니다. 모델 검사기(TLC)는 모델이 허용하는 **모든 중단 지점과 모든 순서**를 다 돌아봅니다. 시험은 그중 몇 개만 봅니다.

## 확인하는 성질

| 이름 | 한 문장 | 깨지면 생기는 일 |
|---|---|---|
| `ManifestMeansComplete` | actual manifest가 디스크에 있으면, 모든 셀의 shard가 제자리에 있고 self check도 기록되어 있다. | 덜 끝난 Step 7이 끝난 것으로 커밋되어, 빠진 셀이 있는 점수로 판정합니다. |
| `ResumeNeverRefused` | Step 7이 죽은 뒤 다시 돌리면, 사람이 git을 만지지 않아도 잠금 검사에 거부되지 않는다. | 중단된 Step 7을 이어 갈 수 없고, 사람이 문서에 없는 git 조작을 해야 합니다. |

## 지금의 결과 (커밋 `d3f26c5`)

- `ManifestMeansComplete`: **PASS**. 셀 2개 모델에서 23개 상태 전부.
- `ResumeNeverRefused`: **KNOWN (현재 코드가 어김)**. 반례는 아래와 같습니다. 실제 코드에서 `scripts/replay_resume_refused.py`로 그대로 재현됩니다.
  1. Step 7이 모든 셀을 점수 매기고 끝냅니다(`score_cells`).
  2. `run_step7.py:70-71`이 `checks/step7-selfcheck.json`을 씁니다.
  3. `run_step7.py:72-75`의 manifest를 쓰기 전에 프로세스가 죽습니다.
  4. self check json은 `.gitignore`가 무시하지 않으므로(`out/**` 다음 `!out/**/*.json`), `git status`에 `?? out/run-001/checks/`로 보입니다.
  5. Step 7을 다시 돌리면 `run_step7.py:44`의 `verify_delta_lock`이 작업 트리가 더럽다며 `LockError`를 냅니다. 이어 갈 수 없습니다.

  `run_step7.py:68-69`의 주석("if the process dies between the two, the next run must still be able to record it")이 약속하는 바로 그 경우입니다. 사람이 self check json을 커밋하면 다시 돌릴 수 있지만, 그 절차는 어디에도 적혀 있지 않습니다. 이 결함은 제품 코드의 문제이고 이 skill은 고치지 않습니다.

## 명령

```sh
.agents/skills/verify-step7-resume/scripts/check.sh            # 성질마다 TLC를 따로 돌림, 약 10초
.agents/skills/verify-step7-resume/scripts/check.sh --out DIR  # 증거 위치 지정
uv run python .agents/skills/verify-step7-resume/scripts/replay_resume_refused.py   # 반례를 실제 코드에서 재현
```

- 준비물은 Java 11 이상입니다(`java`가 PATH에 있거나 `JAVA` 환경 변수). 없으면 `brew install --cask temurin`이나 `mise use java@21`로 설치합니다. TLC는 처음 돌 때 `tla2tools.jar` v1.7.4를 `~/.cache/roadleak-tla/`로 받고 sha256을 확인합니다. 이미 받은 jar를 쓰려면 `TLA2TOOLS`를 지정합니다.
- 출력은 성질마다 한 줄입니다. `PASS`는 모든 상태에서 성립, `KNOWN`은 현재 코드가 어기는 알려진 결함, `FIXED`는 알려진 결함이 사라짐, `FAIL`은 새로 깨짐, `ERROR`는 TLC가 끝나지 못함입니다. `FAIL`, `FIXED`, `ERROR`면 종료 코드가 0이 아닙니다.
- 반례는 `tlc-<성질>.out`에 있습니다. 결과는 `/statechart` skill로 읽습니다. 깨진 성질은 가장 짧은 경로를 쉬운 말로 보여 주고, 통과하면 상태 차트를 그립니다.

## 모델이 기술하는 코드

모델은 `model/Step7Resume.tla` 하나입니다. 동작마다 주석에 대응하는 코드가 있습니다. `model/Step7Resume.cfg`는 두 성질을 함께 담은 설정이고 `/statechart`에 그대로 줍니다. `check.sh`는 성질마다 설정을 따로 만들어, 한 성질의 실패가 다른 성질의 검사를 가리지 않게 합니다.

| 모델 | 코드 |
|---|---|
| `StartOk`, `StartRefused` | `run_step7.py:44`의 `verify_delta_lock`과 `:56-57`에서 `LeakedImputation`을 만들 때의 `clearance.recheck`. 더러운 트리면 `provenance/lock/verify.py`가 `LockError` |
| `Dirty` | `provenance/gitio.py`의 `dirty`(`git status --porcelain`)와 `.gitignore`의 `out/` 규칙. parquet과 `*.tmp`는 무시되고 json은 보임 |
| `WriteTmp`, `Replace` | `scoring/cells.py`의 `score_cells`가 부르는 `provenance/run.py`의 `write_once`. 임시 파일 쓰기와 `os.replace`가 따로 한 단계씩 |
| `SelfcheckSkip`, `SelfcheckTmp`, `SelfcheckReplace` | `run_step7.py:70-71` |
| `ManifestSkip`, `ManifestTmp`, `ManifestReplace` | `run_step7.py:72-75`와 `scoring/collect.py`의 `write_manifest` |
| `Crash` | 실행 중 아무 지점에서 프로세스가 죽음. 디스크의 파일은 그대로 |
| `HumanCommits` | 끝난 뒤 사람이 json을 커밋하는 단계(`run_step7.py` docstring) |

**범위와 가정.**

- 셀은 2개(`CONSTANT N = 2`)입니다. 셀은 같은 방식으로 하나씩 처리되므로 반례가 셀 수에 기대지 않습니다. 셀 수를 늘려 확인하려면 `check.sh`의 `N`을 바꿉니다.
- 디스크 쓰기는 `os.replace`가 원자적이라고 가정합니다. 부분 shard(파일 시스템이 반쯤 쓴 파일)는 모델에 없습니다. `shard_state`의 `CorruptCell`과 `StaleCell` 경로도 모델에 없습니다.
- 셀 계산 자체(`_score_cell`), self check의 수치 검사, 다른 프로세스와의 동시 실행, `stop_after`(시험용 중단 인자), `require_push`는 모델에 없습니다.
- 사람이 Step 7 도중에 git을 만지는 경우는 모델에 없습니다. 사람의 커밋은 끝난 뒤 한 번입니다.

## 이 skill이 다루는 파일과 마지막 확인

| 파일 | 마지막 확인 커밋 |
|---|---|
| `run_step7.py` | `d3f26c5` |
| `src/roadleak/provenance/run.py` (`write_once`) | `d3f26c5` |
| `src/roadleak/provenance/gitio.py` (`dirty`) | `d3f26c5` |
| `src/roadleak/provenance/lock/verify.py` (깨끗한 트리 검사) | `d3f26c5` |
| `src/roadleak/scoring/cells.py` (`score_cells`, `shard_state`) | `d3f26c5` |
| `src/roadleak/scoring/collect.py` (`write_manifest`) | `d3f26c5` |
| `.gitignore` (`out/` 규칙) | `d3f26c5` |
| `src/roadleak/paths.py` (`SELFCHECK`, `ACTUAL_MANIFEST`) | `d3f26c5` |

변경이 이 파일들을 건드렸는지는 `git diff --stat d3f26c5..HEAD -- <위 파일들>`로 봅니다. 건드렸으면 아래 절차를 따릅니다. 모델이 새 코드를 다시 기술한다고 확인한 뒤에만 이 표의 커밋을 앞으로 옮깁니다.

## 코드를 바꿨을 때

1. **바뀐 것이 모델에 닿는지 봅니다.** 디스크에 쓰는 순서, 쓰기의 단위(임시 파일과 교체), 다시 돌릴 때의 건너뛰기 조건(`reg.exists`, `shard_state`), 잠금 검사가 보는 것(`dirty`, `.gitignore`)이 바뀌면 모델이 낡은 것입니다. 형식만 바뀌었거나 셀 계산의 수치만 바뀌었으면 모델은 그대로입니다.
2. **결과를 보기 전에 코드에서 모델을 고칩니다.** 코드의 한 단계는 모델의 한 동작입니다. 동작 주석에 새 줄 번호를 적습니다. 통과하게 만들려고 모델을 고치지 않습니다.
3. **`check.sh`를 돌립니다.**
   - `FAIL`이면 `tlc-<성질>.out`의 반례를 실제 코드에서 한 단계씩 따라가 봅니다. 코드에서 일어날 수 없는 단계가 있으면 모델이 틀린 것이고 모델을 고칩니다. 모두 일어날 수 있으면 제품 결함입니다. 반례를 코드의 말로 적어 보고하고, 가능하면 `replay_resume_refused.py` 같은 재현 스크립트를 만듭니다. 성질을 약하게 고치지 않습니다.
   - `PASS`면 그 성질이 아직 실패할 수 있는지 한 번 확인합니다. 바꾼 코드를 성질이 막는 방식으로 일부러 깨고(예: manifest를 self check보다 먼저 쓰기), 모델을 같이 고쳐 `FAIL`이 나오는지 보고, 둘 다 되돌립니다.
   - `FIXED`면 `ResumeNeverRefused`의 결함이 고쳐진 것입니다. `replay_resume_refused.py`가 `resume finished`를 내는지 확인하고, `check.sh`의 `:known`을 `:pass`로 바꾸고, 위 "지금의 결과"를 고칩니다.
4. **약속 자체를 바꾸는 변경이면** 성질을 고칩니다. 옛 문장, 새 문장, 근거(커밋 메시지, docstring, 문서)를 커밋 메시지에 적습니다.
5. 위 표의 마지막 확인 커밋을 확인한 커밋으로 옮깁니다.

## 이 skill이 하지 않는 것

- 제품 코드를 고치지 않습니다. `ResumeNeverRefused` 결함의 수정은 별도 변경입니다.
- 실제 Step 7 산출물이나 `out/`을 만들지 않습니다. 재현 스크립트는 임시 git 저장소만 씁니다.
- 셀 점수의 정확도, 눈가림(`delta-lock` 전에 actual 점수가 없는가)은 이 모델의 범위가 아닙니다. 눈가림은 `verify-roadleak`의 `lock`, `invariants` drive와 `tests/test_invariants.py`가 확인합니다.
- 오래 손대지 않은 뒤 모델을 코드에 다시 맞추는 일은 `/maintain-formal-verification-skill`로 합니다.
