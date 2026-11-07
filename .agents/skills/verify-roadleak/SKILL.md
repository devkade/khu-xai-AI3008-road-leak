---
name: verify-roadleak
description: roadleak 저장소(ROAD 채움 누출 실험)의 코드 동작을 합성 데이터와 임시 git 저장소로 직접 돌려 증거를 남깁니다. 채움, 점수 루프와 재개, delta-lock, 눈가림 불변식을 바꾸거나 고친 뒤 검증하거나 "정말 동작하는가"를 확인할 때 씁니다.
---

# roadleak 검증

이 저장소는 서버나 화면이 없는 Python 라이브러리와 실험 파이프라인입니다. 사용자가 만지는 표면은 `src/roadleak/`의 함수와 `uv run pytest`, 그리고 `docs/experiment.md`가 정한 Step입니다. 이 skill은 그 표면을 **실제 코드, 실제 git, 실제 Quantus와 Captum**으로 돌려 증거를 남깁니다. 단위 테스트는 이 증거를 대신하지 않습니다.

적용 범위는 현재 구조(`feat/baseline-codebase`의 `src/roadleak/`)입니다. 구조가 바뀌면 `features/`의 명령과 이름을 같이 고칩니다. 아래 "고칠 때" 절을 봅니다.

## 지켜야 할 것

- **실험 결과가 아닙니다.** 합성 이미지로 도는 확인이므로 어떤 숫자도 보고서나 `out/`에 옮기지 않습니다.
- **실제 저장소에는 쓰지 않습니다.** 태그(`delta-lock`, `prereg-*`), 커밋, `out/` 쓰기를 하지 않습니다. 잠금 검사는 임시 git 저장소에서만 돕니다(`AGENTS.md`의 "산출물" 불변식).
- **눈가림.** 이 skill은 actual imputation이나 placebo leaked part를 만들거나 모델에 넣지 않습니다. delta-lock 가드를 시험하려고 쓰는 `Sneaky` 타입은 counterfactual도 leaked imputation도 아닌 객체이고, `step7` 밖에서 `LeakedImputation` 하위 클래스를 만들 수 없다는 것만 확인합니다.
- **알려진 결함은 실패로 세지 않습니다.** 코드가 아직 고치지 않은 결함은 `KNOWN`으로 기록하고, 고쳐지면 `FIXED`로 바뀝니다. 알려진 결함을 숨겨서 통과시키지 않습니다.

## Launch

서버가 없습니다. 환경만 준비합니다.

```sh
cd <repo>
uv sync --locked                      # .venv와 고정 버전 설치
.agents/skills/verify-roadleak/scripts/doctor.sh
```

준비 완료는 `DOCTOR OK`입니다. Python 3.12, Quantus 0.6.0, `captum torch pyarrow roadleak` import, `out/`이 깨끗함을 확인한 뒤에만 구동합니다. 짧게 끝나는 프로세스라서 teardown할 서버는 없고, 각 drive가 자기 임시 디렉터리를 씁니다.

## Doctor

```sh
.agents/skills/verify-roadleak/scripts/doctor.sh
```

읽기 전용입니다. 실패하면 구동하지 않습니다.

- 저장소가 `roadleak`이고 `src/roadleak/`가 있는지.
- `uv run python`이 되고 Quantus가 **0.6.0**인지(`docs/experiment.md` 2절이 이 버전의 동작에 기대고 있습니다).
- `out/`에 커밋되지 않은 변경이 없는지.
- `core.hooksPath`가 `.githooks`가 아니면 경고합니다(커밋 때 pre-commit이 돌지 않습니다).
- 태그 목록을 보여 줍니다. `delta-lock`이 이미 있어도 drive는 임시 저장소만 씁니다.

## Drive

전부 한 번에 돌립니다.

```sh
.agents/skills/verify-roadleak/scripts/run_all.sh            # doctor, 4개 drive, 정리
.agents/skills/verify-roadleak/scripts/run_all.sh lock       # 하나만 (imputation scoring lock invariants)
```

각 drive는 한 기능을 맡고 `PASS`, `FAIL`, `KNOWN`, `FIXED`를 한 줄씩 냅니다. 하나라도 `FAIL`이면 종료 코드 1입니다.

| drive | 기능 | 파일 |
|---|---|---|
| `imputation` | counterfactual imputation, 항등식, leaked part의 크기 | `features/counterfactual-imputation.md` |
| `scoring` | ROAD 루프, 샤드, 재개, 오래된 샤드 재사용 결함 | `features/road-scoring-resume.md` |
| `lock` | delta-lock 검사와 DeltaLockClearance 가드 | `features/delta-lock.md` |
| `invariants` | 눈가림과 Quantus ROAD 금지를 어기는 코드를 일부러 넣어 검사가 잡는지 | `features/invariants.md` |

기능마다 사용자 입장의 진입점, 정확한 명령, 관찰할 상태가 `features/`에 있습니다. 하나만 고쳤어도 기능 파일을 읽고 해당 drive를 돌립니다. 기능 목록(`features/README.md`)에 없는 경로를 돌렸다면 검증했다고 말하지 않습니다.

## Evidence

위치는 `${VERIFY_ROADLEAK_OUT:-/tmp/verify-roadleak}/<날짜-시각-pid>/evidence/`입니다.

- `doctor.txt`와 `<drive>.log`. 명령 출력 그대로입니다.
- `<drive>/<drive>.json`. 검사 이름, 상태, 상세 값.
- `imputation/`, `scoring/`에는 점수 CSV 같은 부산물이 남습니다.

증명의 기준은 이렇습니다.

- **실제 경로.** `roadleak.scoring.cells.score_cells`, `roadleak.scoring.collect.collect`, `verify_delta_lock`처럼 공개 함수를 부릅니다. 내부 setter나 테스트 전용 훅을 쓰지 않습니다.
- **행동과 결과를 같이.** 예를 들어 잠금 실패는 예외 메시지와 함께 "샤드가 생기지 않았다"까지 확인합니다.
- **부작용.** 파일과 git 상태를 읽어서 확인합니다.
- **통과만 믿지 않습니다.** 검사가 정말 실패를 잡는지는 코드를 일부러 약하게 만들어 `FAIL`이 나는지로 확인합니다(예. `verify_delta_lock`의 clean tree 검사를 끈 사본으로 `drive_lock.py`를 돌리면 `FAIL a dirty tree fails`, 종료 코드 1).

## Cleanup

```sh
.agents/skills/verify-roadleak/scripts/cleanup.sh <run-dir>
```

`run_all.sh`가 끝에서 자동으로 부릅니다. 임시 git 저장소와 샤드 같은 `scratch/` 디렉터리만 지우고 `evidence/`는 남깁니다. 프로세스를 이름으로 죽이지 않습니다. 실행하는 프로세스가 없습니다.

## Helpers

| 스크립트 | 쓰임 |
|---|---|
| `scripts/doctor.sh` | 읽기 전용 점검 |
| `scripts/run_all.sh [drive...]` | doctor, drive, 정리 |
| `scripts/drive_<name>.py --out <dir>` | 한 기능을 구동하고 `<dir>/<name>.json`을 씀 |
| `scripts/cleanup.sh <run-dir>` | scratch만 삭제 |
| `scripts/common.py` | 합성 이미지 쌍, 예측기, `Report` |

## 격리

같은 저장소에서 두 번 동시에 돌려도 안전합니다. run 디렉터리 이름에 시각과 pid가 들어가고 모든 쓰기는 `--out` 아래 `scratch/`에서 합니다. 저장소의 `out/`, 태그, 커밋은 건드리지 않습니다.

## 이 skill이 기술하는 코드

각 drive가 기술하는 코드와, 그 코드가 마지막으로 확인된 커밋입니다. 형식 검증의 유지 규칙은 다음과 같습니다: 이 목록 밖의 파일이 바뀌어도 drive는 통과할 수 있으므로, 아래 파일이 바뀌면 이표의 커밋을 올리기 전에 drive가 그 변경을 여전히 기술하는지 확인합니다.

| drive | 기술하는 코드 | 마지막 확인 커밋 |
|---|---|---|
| `imputation` | `imputation/__init__.py`(`counterfactual_imputation`, `leaked_part_size`, `identity_gap`), `types.py`(`erased_region`, `draw_stored_noise`) | `3ae7e44` |
| `scoring` | `scoring/cells.py`, `scoring/collect.py`, `scoring/key.py`, `provenance/run.py`(`write_once`) | `3ae7e44` |
| `lock` | `provenance/lock/{schema,write,read,verify}.py`, `step7/{__init__,imputations,selfcheck}.py`, `run_step7.py`, `scripts/verify_delta_lock_from_tag.py` | `3ae7e44` |
| `exposure` | `attribution/model_free.py`(`coverage`, `partially_covered_k`, 두 ranking), `exposure.py`(`exposure_ks`, `exposure_summary`, `leaked_part_ratio`), `imputation.leaked_part_size` | `b4d8ce5` |
| `attribution` | `attribution/methods.py`(`attribution_maps`, `random_ranking`, `ig_completeness_gap`) | `3ae7e44` |
| `data` | `data.py`(`build_splits`, `dataset_manifest`, `write_dataset_manifest`), `types.py`(`load_image_pairs`, `DatasetManifest.require`) | `3ae7e44` |
| `verdict` | Step 9: bootstrap, Holm, response, order margin, 판정 0~5 | `features/verdict.md` |
| `pairs` | Step 5: method 쌍 표, pairs.json, reference order | `features/pairs.md` |
| `verdict` | Step 9: bootstrap, Holm, response, order margin, 판정 0~5 | `features/verdict.md` |
| `verdict` | `analysis/stats.py`(`bootstrap`, `holm`, `response_by_method`, `order_margin_by_pair`), `analysis/verdict.py`(판정표) | PR #38 |
| `pairs` | `analysis/pairs.py`(`order_certain_pairs`, `write_pairs`, `coverage_by_method`, `reference_order`) | PR #37 |
| `pilot` | `pilot.py`(`summary_range_ks`, `pair_difference_intervals`, `write_prereg_v2`) | PR #36 |
| `gate` | `models/gate.py`(`gate_pairs`, `gate_value`, `passes`, `write_gate`), `models/alpha.py`(`choose_alpha`, `alpha_report`, `non_target_clean_accuracy`) | PR #35 |
| `verdict` | Step 9: bootstrap, Holm, response, order margin, 판정 0~5 | `features/verdict.md` |
| `pairs` | Step 5: method 쌍 표, pairs.json, reference order | `features/pairs.md` |
| `pilot` | Step 3: summary range, 쌍 구간과 N, prereg-v2 텍스트 | `features/pilot.md` |
| `checks` | `checks/step1.py`(`run_checks`, `Reference`, `load_reference`, `official_compare_done`), `imputation`의 세 스칼라 함수 | `3ae7e44` |
| `invariants` | `tests/test_invariants.py` | `3ae7e44` |

**덮지 않는 것.** `analysis/verdict.py`는 아직 스텁입니다. Step 3·4·5·8·9의 파이프라인(학습, 파일럿, 쌍, 판정)은 코드가 생기면 drive를 추가해야 합니다. 실제 CIFAR-10 다운로드 경로, 실제 ResNet-18, GitHub Actions 러너 위에서의 실행은 이 skill이 확인하지 않습니다.

## 고칠 때

- 이 skill이 가리키는 이름(`roadleak.scoring.cells.score_cells`, `roadleak.step7.lock.verify_delta_lock`, `roadleak.clearance.DeltaLockClearance` 등)은 구조 이식 때 바뀝니다. 이름이 바뀌면 drive가 `ImportError`로 실패하고 `FAIL`이 아니라 환경 오류로 보입니다. 그때는 `features/`와 drive를 새 이름으로 고칩니다.
- 알려진 결함이 고쳐지면 해당 drive의 `known(...)`이 `FIXED`를 내므로 그 줄을 `check(...)`로 바꿉니다.
- 새 기능을 추가하면 `features/`에 파일을 더하고 drive를 만듭니다. 기능 목록의 유지는 `/maintain-verification-skill`로 맡길 수 있습니다.
