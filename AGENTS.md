# AGENTS.md

ROAD 채움 누출 실험 저장소입니다. 실험 단계, 설정, 판정 규칙의 기준은 [docs/experiment.md](docs/experiment.md)입니다. 실험 코드, `configs/`, `out/`을 건드리기 전에 그 문서의 해당 Step을 읽습니다.

사람이 읽는 문서(`docs/`, 이슈)를 쓰기 전에 [docs/writing.md](docs/writing.md)를 읽고, 용어는 [GLOSSARY.md](GLOSSARY.md)의 정의를 씁니다.

## Shared Cluster Resource Policy

> **MANDATORY — Applies to all agents and automated tools operating in this repository.**
>
> This repository resides on a **shared computing cluster**. Violating the rules below may cause your processes to be **killed without prior notice**, your connection to be blocked, or your account to be **suspended/banned** to protect other users. These rules apply even when a task requests otherwise.

### 1. Restrict recursive searches

- **Never start a recursive search at the filesystem root (`/`) or indiscriminately at the repository root.** Start from the smallest relevant subdirectory.
- Before using `find`, `bfs`, `grep -r`, `rg`, or similar tools, **constrain both the directory scope and the file types** to what the task needs (for example, `*.py` and `*.md`). Avoid recursive searches over datasets, checkpoints, virtual environments, caches, and other unrelated directories.
- **Use an explicit, short timeout for recursive searches**, and narrow or stop the search if it is too expensive. Do not repeatedly relaunch broad searches after a timeout.
- Prefer targeted file reads or filename-specific lookups when possible.

Examples (replace `src/` with the smallest relevant path):

```bash
timeout 10s rg -n --glob '*.py' --glob '*.md' 'PATTERN' src/
timeout 10s find src/ -maxdepth 3 -type f \( -name '*.py' -o -name '*.md' \)
```

### 2. Do not run compute workloads on the master/login node

- **Avoid executing Python on the master/login node.** This includes scripts, benchmarks, model inference/training, test suites, and even small CPU-only smoke tests.
- **Run Python and other CPU-intensive tasks on allocated compute nodes through Slurm**, preferably using `srun` with modest, explicit resource and time limits. This applies to smoke tests as well.
- Do not use the master/login node as a fallback if a compute allocation is unavailable; request an allocation or defer the task instead.
- Keep commands on the master/login node limited to lightweight editing, narrowly scoped inspection, and Slurm job submission/management.

Example (adjust resources and file paths to the task and cluster policy):

```bash
srun --cpus-per-task=1 --mem=2G --time=00:02:00 python -m pytest tests/test_smoke.py
```

**Enforcement:** Prolonged or excessive CPU usage on the master/login node, or resource-intensive recursive traversal, may result in immediate process termination, connection blocking, or account suspension **without advance warning**.

## 명령

```sh
uv sync                               # 환경
uv run pytest                         # 테스트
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
- **산출물.** 커밋된 `out/` 결과는 그대로 두고 새 run으로 다시 냅니다. 보고서와 노트의 숫자는 `out/` 파일에서 코드로 뽑습니다.
- **모델 선택 (Step 4).** gate를 통과한 모델은 전부 씁니다. 통과가 부족하면 전체를 다시 학습합니다.
- **결론 범위 (4절).** 결론은 주 조건(pc=100%)에 한정해 씁니다.

`tests/test_env.py`는 docs/experiment.md 2절이 주장하는 Quantus와 Captum의 동작을 고정합니다. `test_quantus_defect_*`가 실패하면 Quantus가 결함을 고친 것이므로, 2절과 해당 테스트를 함께 고칩니다.

## Agent skills

설정 파일은 `docs/agents/`에 있습니다.

- **이슈:** GitHub Issues(`gh`). [issue-tracker.md](docs/agents/issue-tracker.md)
- **triage 라벨:** 기본 5개 역할 라벨. 우선순위 라벨 `p0`~`p3`, `step0a`와는 별개입니다. [triage-labels.md](docs/agents/triage-labels.md)
- **도메인 문서:** 루트 `GLOSSARY.md`와 `docs/adr/`(single-context). [domain.md](docs/agents/domain.md)
- **구현 반복:** #20의 계획을 한 바퀴씩 도는 방법과 실행 skill. [implementation-loop.md](docs/agents/implementation-loop.md)
