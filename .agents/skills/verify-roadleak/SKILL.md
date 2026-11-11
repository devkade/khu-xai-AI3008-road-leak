---
name: verify-roadleak
description: roadleak 저장소(ROAD 채움 누출 실험)의 코드 동작을 합성 데이터와 임시 git 저장소로 직접 돌려 증거를 남깁니다. 채움, 점수 루프와 재개, delta-lock, 눈가림 불변식을 바꾸거나 고친 뒤 검증하거나 "정말 동작하는가"를 확인할 때 씁니다.
---

# roadleak 검증

이 저장소는 서버나 화면이 없는 Python 라이브러리와 실험 파이프라인입니다. 사용자가 만지는 표면은 `src/roadleak/`의 함수와 `uv run pytest`, 그리고 `docs/experiment.md`가 정한 Step입니다. 이 skill은 그 표면을 **실제 코드, 실제 git, 실제 Quantus와 Captum**으로 돌려 증거를 남깁니다. 단위 테스트는 이 증거를 대신하지 않습니다.

적용 범위는 현재 구조, 즉 main의 `src/roadleak/`입니다(`feat/baseline-codebase`는 main에 머지되었습니다). 구조가 바뀌면 `features/`의 명령과 이름을 같이 고칩니다. 아래 "고칠 때" 절을 봅니다.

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
.agents/skills/verify-roadleak/scripts/run_all.sh            # doctor, 14개 drive, 정리
.agents/skills/verify-roadleak/scripts/run_all.sh lock       # 하나만 (imputation scoring lock exposure attribution data gate train checks pilot pairs verdict end_to_end invariants)
```

각 drive는 한 기능을 맡고 `PASS`, `FAIL`, `KNOWN`, `FIXED`, `SKIP`을 한 줄씩 냅니다. `SKIP`은 통과가 아닙니다. 하나라도 `FAIL`이면 종료 코드 1입니다.

| drive | 기능 | 파일 |
|---|---|---|
| `imputation` | counterfactual imputation, 항등식, leaked part의 비율 | `features/counterfactual-imputation.md` |
| `scoring` | ROAD 루프, 샤드, 재개, 셀 키 | `features/road-scoring-resume.md` |
| `lock` | delta-lock 검사, 태그의 검사기로 도는 CI, Step 7 봉인 | `features/delta-lock.md` |
| `exposure` | Step 2: coverage, ranking 둘, exposure 규칙 | `features/exposure-geometry.md` |
| `attribution` | Captum 4종, random 통제, IG completeness, map 해시 | `features/attribution.md` |
| `data` | 분할, dataset manifest, 레코드 → 발급된 쌍 | `features/data.md` |
| `gate` | gate 측정과 α 규칙, `gate.json` | `features/gate.md` |
| `train` | 학습 도구(`roadleak.training`), 재개 결정론, predictor, Step 3/4 `plan` | `features/train.md` |
| `checks` | Step 1: 항등식, 누출 0 비트 일치, 정의 기반 구현 비교 | `features/step1-checks.md` |
| `pilot` | Step 3: summary range, 쌍 구간과 N, `prereg-v2` | `features/pilot.md` |
| `pairs` | Step 5: method 쌍 표, `pairs.json`, reference order | `features/pairs.md` |
| `verdict` | Step 9: bootstrap, Holm, response, order margin, 판정 0~5 | `features/verdict.md` |
| `end_to_end` | Step 0~9를 임시 저장소에서 한 번에 | `features/end-to-end.md` |
| `invariants` | 눈가림과 Quantus ROAD 금지를 어기는 코드를 검사가 잡는지 | `features/invariants.md` |

## 이 skill이 기술하는 코드

| drive | 기술하는 코드 | 마지막 코드 변경 | 마지막 확인 |
|---|---|---|---|
| `imputation` | `imputation/__init__.py`, `types.py`(`erased_region`/`draw_stored_noise`/`ImagePair`) | `9e83fc1` | `9e83fc1` |
| `scoring` | `scoring/{cells,collect,key}.py`, `provenance/run.py`(`write_once`) | `9e83fc1` | `9e83fc1` |
| `lock` | `provenance/lock/*`, `steps/step7/*`, `run_step7.py`, `scripts/verify_delta_lock_from_tag.py` | `9e83fc1` | `9e83fc1` |
| `exposure` | `attribution/model_free.py`, `steps/step2_exposure.py`, `imputation.leaked_part_size` | `9e83fc1` | `9e83fc1` |
| `attribution` | `attribution/methods.py` | `9e83fc1` | `9e83fc1` |
| `data` | `data.py`, `types.load_image_pairs`/`DatasetManifest.require` | `9e83fc1` | `9e83fc1` |
| `gate` | `steps/step4_gate.py`, `steps/step3_alpha.py` | `5eac320` | `9e83fc1` |
| `train` | `training.py`, `steps/step4_models.py` | `9e83fc1` | `9e83fc1` |
| `checks` | `steps/step1_checks.py` | `5eac320` | `9e83fc1` |
| `pilot` | `steps/step3_pilot.py` | `9e83fc1` | `9e83fc1` |
| `pairs` | `steps/step5_pairs.py` | `5eac320` | `9e83fc1` |
| `verdict` | `stats.py`, `steps/step9_verdict.py` | `9e83fc1` | `9e83fc1` |
| `end_to_end` | 위 모듈 전체의 배선 | `9e83fc1` | `9e83fc1` |
| `invariants` | `tests/test_invariants.py` | `5bac141` | `9e83fc1` |

**덮지 않는 것.** 실제 CIFAR로 하는 학습(Step 4·PR8b, #22. `train` drive는 합성 이미지로 CPU 2 epoch만 돎), `step4_models`의 `train`/`finish` CLI, 실제 파일럿 실행, 실제 CIFAR 다운로드, GPU(CUDA) 결정론, GitHub Actions 러너 위 실행, `ROAD_REFERENCE`를 준 공식 구현 비교(기본 실행에서는 SKIP. `e6b9987` 체크아웃으로 한 번 확인, `features/step1-checks.md`). 표의 `9e83fc1`은 열네 drive와 변경 부분의 회귀 검사를 확인한 커밋입니다. CI는 `end_to_end` drive 하나만 돌립니다. 나머지 13개와 이 해시는 사람이 `run_all.sh`로 돌린 시점이고, 그 뒤 코드가 바뀌면 다시 돌려야 합니다.


## 고칠 때

- 이 skill이 가리키는 이름(`roadleak.scoring.cells.score_cells`, `roadleak.provenance.lock.verify.verify_delta_lock`, 같은 모듈의 `DeltaLockClearance` 등)은 구조 이식 때 바뀝니다. 이름이 바뀌면 drive가 `ImportError`로 실패하고 `FAIL`이 아니라 환경 오류로 보입니다. 그때는 `features/`와 drive를 새 이름으로 고칩니다.
- 알려진 결함이 고쳐지면 해당 drive의 `known(...)`이 `FIXED`를 내므로 그 줄을 `check(...)`로 바꿉니다.
- 새 기능을 추가하면 `features/`에 파일을 더하고 drive를 만듭니다. 기능 목록의 유지는 `/maintain-verification-skill`로 맡길 수 있습니다.
