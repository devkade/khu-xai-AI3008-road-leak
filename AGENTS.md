# AGENTS.md

ROAD 채움 누출 실험 저장소입니다. 실험 단계, 설정, 판정 규칙의 기준은 [docs/experiment.md](docs/experiment.md)입니다. 실험 코드, `configs/`, `out/`을 건드리기 전에 그 문서의 해당 Step을 읽습니다.

사람이 읽는 문서(`docs/`, 이슈)를 쓰기 전에 [docs/writing.md](docs/writing.md)를 읽고, 용어는 [GLOSSARY.md](GLOSSARY.md)의 정의를 씁니다.

## Moana 클러스터 자원 규칙

Moana 클러스터(로그인 노드 `moana-master`)에서 이 저장소를 다루는 사람과 agent에 적용합니다. 개발용 Mac과 GitHub Actions에는 적용하지 않습니다. 여러 사람이 쓰는 클러스터라서 어기면 프로세스가 예고 없이 종료되거나, 접속이 막히거나, 계정이 정지될 수 있습니다. 작업 지시와 달라도 이 규칙을 따릅니다.

- **재귀 검색은 좁혀서 합니다.** `/`나 저장소 루트가 아니라 필요한 가장 작은 하위 폴더에서 시작합니다. `find`, `grep -r`, `rg`는 폴더와 파일 형식(`*.py`, `*.md` 등)을 함께 좁히고, 데이터, 체크포인트, 가상 환경, 캐시 폴더는 뒤지지 않습니다. 짧은 timeout을 붙이고, 시간 초과가 나면 같은 검색을 다시 내지 말고 범위를 좁힙니다.

  ```bash
  timeout 10s rg -n --glob '*.py' --glob '*.md' 'PATTERN' src/
  timeout 10s find src/ -maxdepth 3 -type f \( -name '*.py' -o -name '*.md' \)
  ```

- **로그인 노드에서는 Python을 돌리지 않습니다.** 스크립트, 학습, 추론, 테스트, CPU만 쓰는 짧은 확인도 포함합니다. 계산 노드에서 `srun`으로 자원과 시간을 작게 정해서 돌립니다. Moana의 `srun`은 `--ntasks=1`이 없으면 같은 명령을 두 번 실행하므로 이 옵션을 꼭 붙입니다. 할당을 받지 못하면 로그인 노드에서 대신 돌리지 말고 기다리거나 미룹니다. 로그인 노드에서는 편집, 범위를 좁힌 조회, Slurm 잡 제출과 관리만 합니다.

  ```bash
  srun --ntasks=1 --cpus-per-task=1 --mem=4G --time=00:10:00 uv run pytest -q
  ```

- **커밋도 계산 노드에서 합니다.** pre-commit hook이 `uv run ruff check .`와 `uv run pytest`를 돌리기 때문입니다. 같은 `srun` 옵션으로 `srun ... git commit -m "..."`처럼 커밋하고, `--no-verify`로 hook을 건너뛰지 않습니다.

## 명령

```sh
uv sync                               # 환경
uv run pytest                         # 테스트 (할당된 CPU 수만큼, 최대 8개 프로세스가 파일 단위로 나눠 돌림. 한 프로세스로는 -n 0)
uv run ruff check .                   # lint
git config core.hooksPath .githooks   # clone 후 1회: pre-commit(ruff, pytest, out/ 불변)
```

의존성은 `uv add`로 바꾸고 `uv.lock`을 같이 커밋합니다.

## 코드 구조

`src/roadleak/steps/`는 Step마다 모듈 하나(`step1_checks.py` … `step9_verdict.py`, 봉인된 `step7/`)를 둡니다. 나머지 `src/roadleak/`는 Step을 모르는 도구(채움, 점수 루프, attribution, 통계, 잠금)입니다. 도구는 `steps/`를 import하지 않습니다. Step과 모듈의 대응은 `steps/__init__.py`에 있습니다.

## 실험 불변식

어기면 그 실행의 결과를 보고할 수 없습니다. 이유는 docs/experiment.md의 표시된 절에 있습니다.

- **눈가림 (3.2절).** actual imputation과 placebo leaked part를 더한 채움은 Step 7 코드(`steps/step7.py` 또는 `steps/step7/`) 안에서만 만들고 모델에 넣습니다. 그 전에 태그 `delta-lock`과 `out/<run>/lock.json` blob을 확인합니다. Step 7 앞의 코드, 노트북, 탐색 분석은 counterfactual imputation과 leaked part의 크기만 다룹니다.
- **채움 계산 (1–2절).** 채움은 Quantus `noisy_linear_imputation(..., noise=0)`으로 푼 값에 저장된 seed의 ε를 더해 만듭니다. 계산과 저장은 float64이고, 모델 입력에서만 float32로 바꿉니다. 두 채움은 같은 ε를 씁니다.
- **ROAD 루프 (2절).** 점수는 사진 단위로 저장하는 자체 루프로 계산합니다. `quantus.ROAD` 클래스는 RGB에서 실패하고 첫 배치만 집계하므로 쓰지 않습니다.
- **숫자 (5절).** 실험 숫자는 `configs/prereg.yaml`에서 읽습니다. `prereg-*` 태그 뒤에 값을 바꾸면 커밋 메시지와 docs/experiment.md에 "바꿨다"고 적습니다.
- **산출물.** 커밋된 `out/` 결과는 그대로 두고 새 run으로 다시 냅니다. 보고서와 노트의 숫자는 `out/` 파일에서 코드로 뽑습니다. run의 커밋, 그림, 분석(`reports/<run>/`)은 `run/<run>` 브랜치에 두고 main에 병합하지 않으며 `origin`에 push합니다(docs/runbook.md "run 브랜치 보관").
- **모델 선택 (Step 4).** gate를 통과한 모델은 전부 씁니다. 통과가 부족하면 전체를 다시 학습합니다.
- **결론 범위 (4절).** 결론은 주 조건(pc=100%)에 한정해 씁니다.

`tests/test_env.py`는 docs/experiment.md 2절이 주장하는 Quantus와 Captum의 동작을 고정합니다. `test_quantus_defect_*`가 실패하면 Quantus가 결함을 고친 것이므로, 2절과 해당 테스트를 함께 고칩니다.

## Agent skills

설정 파일은 `docs/agents/`에 있습니다.

- **이슈:** GitHub Issues(`gh`). [issue-tracker.md](docs/agents/issue-tracker.md)
- **triage 라벨:** 기본 5개 역할 라벨. 우선순위 라벨 `p0`~`p3`, `step0a`와는 별개입니다. [triage-labels.md](docs/agents/triage-labels.md)
- **도메인 문서:** 루트 `GLOSSARY.md`와 `docs/adr/`(single-context). [domain.md](docs/agents/domain.md)
- **구현 반복:** #20의 계획을 한 바퀴씩 도는 방법과 실행 skill. [implementation-loop.md](docs/agents/implementation-loop.md)
