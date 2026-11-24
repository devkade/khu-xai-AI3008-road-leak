# ROAD 실험 실행 안내

[experiment.md](experiment.md)에 있는 실험을 Step 0부터 Step 9까지 실행하는 명령입니다. 설정값과 판정 기준은 실험 문서와 사전 등록 파일 `configs/prereg.yaml`에서 확인합니다. 용어는 [GLOSSARY.md](../GLOSSARY.md)를 참고합니다.

## 실행 준비

- 팀이 합의한 코드와 설정이 있는 실행용 브랜치의 저장소 루트에서 시작합니다. `RUN`은 한 실험 묶음의 이름입니다. 예시의 `run-001`을 이번에 사용할 이름으로 지정하고, 모든 단계에서 같은 값을 씁니다. 결과는 `out/$RUN/`에 생깁니다.
- [README의 설치 절차](../README.md#빠른-시작)로 환경을 준비합니다. Moana에서는 GPU 잡 안에서 PyTorch가 CUDA를 인식하는지 확인합니다. Step 5와 Step 7은 같은 PyTorch 버전과 실행 장치로 실행합니다.
- `DATA_DIR`은 압축을 푼 `cifar-10-batches-py/`의 상위 폴더입니다. `STORAGE`는 모델을 실행하는 노드에서 모두 읽을 수 있는 공유 경로입니다. 실행마다 별도 폴더를 지정합니다. 그 아래 체크포인트(`checkpoints/`), 학습 기록(`logs/`), 중간 가중치(`snapshots/`)를 서로 다른 폴더에 둡니다.
- Step 1은 공식 `tleemann/road_evaluation` 저장소의 복제본을 사용합니다. `ROAD_REFERENCE`에는 그 복제본의 루트 경로를 넣습니다. Step 7은 잡 실행 환경에서 Git의 `origin`에 접근해 원격에 올라간 잠금 태그를 확인합니다.

아래는 Bash 예시입니다. 경로를 환경에 맞춰 바꾸고, 새 잡이나 셸에서 실행할 때도 같은 값을 지정합니다.

```bash
RUN=run-001
DATA_DIR=/path/to/cifar10
STORAGE="/path/to/shared/$RUN"
CHECKPOINTS="$STORAGE/checkpoints"
ROAD_REFERENCE=/path/to/road_evaluation
PY=./.venv/bin/python
mkdir -p "$STORAGE"

GPU_ARGS=(--run "$RUN" --data-root "$DATA_DIR" --checkpoints "$CHECKPOINTS" --device cuda)
```

`GPU_ARGS`는 Step 3·4·5·7의 모델 실행 명령에 씁니다. Step 0~2와 8의 데이터 인자는 `--data-dir`이며 `--data-root`도 사용할 수 있습니다. Step 6과 9는 등록된 실행 이름을 받습니다. [#54](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/54)의 진행 상태 명령, `--storage`로 점수 조각 저장 위치를 분리하는 기능과 `--seeds`로 채점을 나누는 기능은 남은 범위입니다.

## Step 0~2. 데이터와 채움 구현 확인

Step 0에 앞서 팀이 정한 초기 값을 `configs/prereg.yaml`에 반영하고 코드와 초기 설정을 커밋합니다. 같은 run에서 방금 생성한 Step 0~2의 결과는 `prereg-v1`을 등록할 때 함께 커밋합니다. 다음 세 명령을 순서대로 실행합니다.

```bash
"$PY" -m roadleak.steps.step0_prepare --run "$RUN" --data-dir "$DATA_DIR"
"$PY" -m roadleak.steps.step1_run --run "$RUN" --data-dir "$DATA_DIR" --reference "$ROAD_REFERENCE"
"$PY" -m roadleak.steps.step2_run --run "$RUN" --data-dir "$DATA_DIR"
```

- **Step 0**이 만든 `registration.json`, `dataset-manifest.json`, `step0.json`에서 실행 이름과 데이터 분할을 확인합니다.
- **Step 1**의 `checks/identity.json`과 `checks/impl-compare.json`에서 채움 항등식과 공식 ROAD 비교가 통과했는지 확인합니다.
- **Step 2**의 `checks/exposure.json`에서 계획한 워터마크 크기의 `planned_size_meets_minimum`이 `true`인지 확인합니다. 기준 미달이면 결과를 남기고 실패 코드로 끝납니다. 가장 작은 등록 α 후보를 기본으로 씁니다. 다른 후보를 확인하려면 새 run에서 `--alpha`를 지정합니다.

세 단계가 끝나면 Step 0이 출력한 `dataset_manifest_sha256` 값을 `configs/prereg.yaml`에 기록합니다. 기록을 검토한 뒤 사전 등록 태그를 붙입니다. Step 3은 이 태그에서 초기 설정을 읽습니다.

```bash
git add -- configs/prereg.yaml "out/$RUN/registration.json" "out/$RUN/dataset-manifest.json" "out/$RUN/step0.json" "out/$RUN/checks" "out/$RUN/provenance"
git commit -m "$RUN 초기 설정과 사전 점검 기록"
git tag "runs/$RUN/prereg-v1"
```

## Step 3. 파일럿 학습과 평가

GPU 잡에서 파일럿을 학습합니다. 모든 파일럿이 끝나면 평가 명령을 실행합니다.

```bash
"$PY" -m roadleak.steps.step3_run train "${GPU_ARGS[@]}"
"$PY" -m roadleak.steps.step3_run evaluate "${GPU_ARGS[@]}"
```

학습을 나누려면 `train`에 `--seed`와 사전 등록한 파일럿 시드를 지정합니다. `Step 3 passed`가 나온 뒤 `out/$RUN/pilot/`에서 평가 결과와 `prereg-v2.yaml` 초안을 검토합니다. 합의한 초안을 사전 등록 파일에 반영하고 태그를 붙입니다. 파일럿의 `maps.json`에는 Step 5가 읽는 IG 설정이 들어 있습니다.

```bash
cp "out/$RUN/pilot/prereg-v2.yaml" configs/prereg.yaml
git add -- configs/prereg.yaml "out/$RUN/pilot/alpha.json" "out/$RUN/pilot/maps.json" "out/$RUN/pilot/exposure.json" "out/$RUN/pilot/order.json" "out/$RUN/pilot/scores/manifest.json" "out/$RUN/provenance"
git commit -m "$RUN 파일럿 결과와 본 실험 설정 기록"
git tag "runs/$RUN/prereg-v2"
```

## Step 4. 본 모델 학습과 게이트 확인

기존 `step4_models` 명령을 사용합니다. 주 모델(`main`)과 음성 대조 모델(`negative_control`)을 학습합니다. 여러 잡으로 나눌 때는 등록한 시드별로 `--seed`를 지정하고, 같은 역할과 시드를 중복 제출하지 않습니다. 모든 학습이 끝난 뒤 `finish`를 한 번 실행합니다.

```bash
"$PY" -m roadleak.steps.step4_models train --role main "${GPU_ARGS[@]}"
"$PY" -m roadleak.steps.step4_models train --role negative_control "${GPU_ARGS[@]}"
"$PY" -m roadleak.steps.step4_models finish "${GPU_ARGS[@]}"
```

**다른 run의 모델을 다시 쓰는 run이면 학습은 건너뜁니다.** 사전 등록(`prereg-v1` 태그)에 `model_source: {value: reuse, ...}`와 `model_source_run: {value: <인용할 run>, ...}`이 들어 있으면, Step 4에서 `train`은 거부되고 `finish`만 실행합니다. `finish`는 인용한 run의 `models/checkpoints.json`을 그 run의 `runs/<run>/delta-lock` 태그 commit에서 읽고, 인용한 run의 `prereg-v1`이 이 run과 같은 데이터 분할을 쓰는지, 행이 이 run이 계획한 job과 같은지, 가중치가 Step 5·7과 같은 job·config·텐서 검사를 통과하고 기록된 sha256과 같은지 검사한 뒤, 이 run의 `checkpoints.json`에 `source`(run, commit, sha256, torch 버전, device)를 붙여 씁니다. `--checkpoints`는 인용한 run의 체크포인트 폴더를 가리켜야 합니다(예: `/data/mouseku/roadleak-storage/run-002/checkpoints`). `scripts/slurm/e2e.sh`는 이 값을 작업 트리가 아니라 `prereg-v1` 태그에서 읽어 학습 두 단계를 건너뜁니다. 이때 `CITED_CHECKPOINTS`(인용한 run의 체크포인트 폴더)를 함께 `export`해야 합니다. e2e는 Step 4 `finish`, Step 5, Step 7에 이 폴더를 넘기고, 이 run의 파일럿(Step 3)은 그대로 `CHECKPOINTS`에 둡니다. 둘을 한 폴더로 두면 Step 3이 인용한 run의 파일럿을 학습된 것으로 보고 건너뛰어, prereg-v2가 출처 기록 없이 그 run의 파일럿에서 나옵니다. 단계별로 제출할 때는 `submit.sh step4` 대신 `submit.sh step4 finish`를 쓰고(인자 없는 `step4`는 `train`부터 제출해 거부됩니다), Step 3이 끝난 뒤 Step 4, 5, 7에서는 `CHECKPOINTS`를 인용한 run의 체크포인트 폴더로 바꿔 `export`합니다.

모델별로 체크포인트와 `weights.pt`는 `$STORAGE/checkpoints/`, `log.jsonl`(epoch별 loss·정확도·lr·시간)과 `eval.jsonl`(5 epoch마다 검증 정확도와 gate)은 `$STORAGE/logs/`, 5 epoch마다 남기는 가중치는 `$STORAGE/snapshots/`에 저장됩니다. 로그와 스냅샷 폴더는 `--checkpoints` 옆에 자동으로 생기므로 따로 지정하지 않습니다. 파일 이름과 `log.jsonl`·`eval.jsonl`의 `epoch` 값은 0부터 셉니다. 그래서 5 epoch째 스냅샷은 `epoch-004.pt`이고 마지막 epoch은 39입니다. 학습 명령에서 `--checkpoints`를 빼면 각자의 clone 안 `storage/`에 저장되어 `finish`가 다른 사람의 가중치를 찾지 못합니다. 위의 `GPU_ARGS`를 그대로 씁니다. `out/$RUN/models/gate.json`과 `checkpoints.json`이 생성되면 게이트 결과를 검토합니다. Step 5는 Git에 기록한 게이트 결과에서 통과 모델을 읽습니다.

```bash
git add -- "out/$RUN/models/gate.json" "out/$RUN/models/checkpoints.json" "out/$RUN/provenance"
git commit -m "$RUN 본 모델 체크포인트와 게이트 결과 기록"
```

## Step 5~7. 기준 점수, 잠금, 번짐을 반영한 점수

**Step 5**는 설명 맵과 번짐 없는 채움(counterfactual imputation)의 점수를 저장합니다. 점수 Parquet와 `maps/*.npz`는 이후 단계에서 다시 읽으므로 실행 폴더에 보관합니다. Step 7을 다른 노드에서 실행할 때도 같은 파일에 접근할 수 있어야 합니다.

```bash
"$PY" -m roadleak.steps.step5_run "${GPU_ARGS[@]}"
git add -- "out/$RUN/maps" "out/$RUN/pairs.json" "out/$RUN/scores/counterfactual/manifest.json" "out/$RUN/provenance"
git commit -m "$RUN Step 5 점수 목록과 확실한 순위 쌍 기록"
```

**Step 6**은 `lock.json`을 생성합니다. 검토하고 커밋한 뒤 `delta-lock` 태그를 `prereg-v1`, `prereg-v2` 태그와 함께 `origin`에 올립니다. Step 7과 CI는 `origin`의 `delta-lock`을 확인하고, 그 검사는 두 prereg 태그도 읽습니다. `--verify`를 실행하기 전에 `git status --short`로 미커밋 변경이 없는지 확인합니다.

현재 잠금에는 Step 7 명령의 진입점도 들어갑니다. 이 버전으로 새 실험을 시작하고 Step 6에서 잠급니다.

```bash
"$PY" -m roadleak.steps.step6_run --run "$RUN"
git add -- "out/$RUN/lock.json" "out/$RUN/provenance"
git commit -m "$RUN Step 6 비교 기준 잠금"
git tag "runs/$RUN/delta-lock"
git push origin "refs/tags/runs/$RUN/prereg-v1" "refs/tags/runs/$RUN/prereg-v2" "refs/tags/runs/$RUN/delta-lock"
"$PY" -m roadleak.steps.step6_run --run "$RUN" --verify
```

다른 복제본에서 이어서 실행할 경우 실행 브랜치의 커밋도 공유합니다. 태그는 Git에 기록되지 않은 Parquet, 맵, 모델 가중치를 옮겨 주지 않으므로 이 파일들의 공유 경로를 별도로 확인합니다.

**Step 7**은 잠금 확인을 통과한 뒤 번짐을 반영한 채움(actual imputation)의 점수를 계산합니다. Step 8이 읽을 점수 목록을 커밋합니다.

```bash
"$PY" -m roadleak.steps.step7_run "${GPU_ARGS[@]}"
git add -- "out/$RUN/scores/actual/manifest.json" "out/$RUN/provenance"
git commit -m "$RUN Step 7 실제 채움 점수 목록 기록"
```

## Step 8~9. 분석과 판정

두 단계 모두 CPU에서 실행합니다. Step 8은 저장된 점수와 설명 맵, CIFAR-10으로 분석하고 `analysis/summary.json`과 `analysis/leaked-part-scales.png`를 만듭니다. Step 9는 Git에 기록한 요약을 읽어 팀의 판정표에 적용하고 `analysis/verdict.json`에 판정과 근거를 남깁니다.

```bash
"$PY" -m roadleak.steps.step8_run --run "$RUN" --data-dir "$DATA_DIR"
git add -- "out/$RUN/analysis/summary.json" "out/$RUN/provenance"
git commit -m "$RUN Step 8 분석 요약 기록"
"$PY" -m roadleak.steps.step9_run --run "$RUN"
git add -- "out/$RUN/analysis/verdict.json" "out/$RUN/provenance"
git commit -m "$RUN Step 9 판정 기록"
```

계획에서 달라진 점을 기록하려면 Step 9 명령에 `--deviation "팀과 합의한 변경 내용"`을 추가합니다. `verdict row 5`는 판정표의 5번(판정 불가)입니다. 실행 완료 여부는 `Step 9 complete`와 `verdict.json`으로 확인합니다.

**watermark shape run (#69).** Step 0 전에 `configs/prereg.yaml`에서 `watermark_shapes`에 9개(`wm_guided_backprop`, `wm_grad_cam`, `wm_integrated_gradients`, `wm_saliency`, `wm_lattice`, `wm_rows`, `wm_border_first`, `wm_interior_first`, `wm_random`)를 넣습니다. 모델을 다시 학습하지 않으려면 `model_source: reuse`, `model_source_run: run-002`도 넣습니다(Step 4 참고). 명령은 그대로입니다. Step 5와 7이 모양을 k 1~14로 더 채점하고, Step 8이 모양 결과를 `analysis/summary.json`의 `watermark_shapes` 항목에 넣습니다. 그래서 커밋할 파일은 그대로 `analysis/summary.json` 하나입니다. 모양 분석이 실패하면(통제 검사 불일치 등) 그 항목에 `error`만 남고, 주 결과와 Step 9는 그대로 진행합니다. 그림(`shapes.png`), 사진별 지우는 순서(`erase-order.npz`), 칸별 표(`cells.parquet`)는 `analysis/shapes/`에 생기며 Git이 무시합니다. 그림은 `git add -f "out/$RUN/analysis/shapes/shapes.png"`로 함께 커밋하고, 나머지는 클러스터 저장소에 둡니다. 판정 규칙은 [experiment.md](experiment.md) 3.5절입니다.

## run 브랜치 보관

한 run의 커밋(`configs/prereg.yaml` 갱신, `out/$RUN/` 기록)은 `run/$RUN` 브랜치에 쌓고 **main에 병합하지 않습니다.** run의 그림과 분석은 같은 브랜치의 `reports/$RUN/`에 둡니다. 그 안에 `README.md`(분석 노트), `figures/`(그림), `tables/`(표), `scripts/`(그림과 표를 `out/$RUN/`에서 다시 만드는 코드)를 넣습니다. 표 폴더 이름을 `data/`로 하면 `.gitignore`의 `data/` 규칙에 걸립니다. Step 8이 만든 `out/$RUN/analysis/leaked-part-scales.png`는 `.gitignore`가 PNG를 무시하므로 `git add -f`로 함께 커밋합니다. 해시는 `summary.json`의 `figure_sha256`과 같아야 합니다. 정리가 끝나면 브랜치를 `origin`에 push합니다.

```bash
git add -f "out/$RUN/analysis/leaked-part-scales.png"
git add -- "reports/$RUN"
git commit -m "$RUN 그림과 분석 기록"
git push origin "run/$RUN"
```

## 잡 제출과 확인 범위

- Step 3과 4의 모델 학습, Step 5와 7의 점수 계산은 GPU 잡으로 제출할 수 있습니다. Step 3의 평가와 Step 4의 `finish`도 `--device cuda`로 실행할 때는 GPU 잡에서 돌립니다. Step 8은 전체 이미지의 번짐 크기를 다시 계산하므로 시간이 오래 걸리면 CPU 잡으로 제출합니다.
- Moana에서는 `scripts/slurm/submit.sh`로 단계를 제출합니다. 저장소 루트에서 실행 준비의 변수(`RUN`, `DATA_DIR`, `CHECKPOINTS`, `ROAD_REFERENCE`)를 `export`한 뒤 `submit.sh early`(Step 0→1→2), `step3`, `step4`, `step5`, `step7`, `step8`, `step9`를 실행합니다. 한 단계의 명령은 앞 잡이 성공해야 시작하고, Slurm 잡의 출력은 저장소의 `logs/slurm/`에 남습니다. 명령 하나만 낼 때는 `submit.sh step4 train --role main --seed 3`처럼 인자를 붙입니다. 할당받은 interactive 셸에서는 `bash scripts/slurm/step.sbatch step3 train`으로 같은 명령을 바로 실행합니다. Step 6과 단계 사이의 커밋·태그는 사람이 실행합니다.
- GPU 잡(Step 3·4·5·7, `e2e`)은 GPU 1개와 CPU `GPU_CPUS`개(기본 16), 메모리 `GPU_MEM`(기본 32G)을 요청하고, 나머지 잡은 CPU 1개를 요청합니다. `NODELIST=moana-y5`처럼 지정하면 모든 잡을 그 노드로 보냅니다. Step 5와 Step 7은 같은 실행 장치에서 돌아야 하므로 같은 노드로 고정합니다.
- CPU를 많이 쓰는 계산(Step 2 exposure, Step 3 평가·5·7의 채움, Step 5 진단과 Step 8의 번짐 크기)은 프로세스가 받은 CPU를 모두 써서 나눠 계산합니다(`src/roadleak/parallel.py`). 쓸 CPU 수는 코드에 적지 않고 Slurm 할당(`os.sched_getaffinity`)을 따르며, `ROADLEAK_CPUS`로 바꿀 수 있습니다. 결과는 CPU 수와 상관없이 한 프로세스로 계산한 것과 비트 단위로 같습니다. 그래서 같은 run 안에서 잡마다 `GPU_CPUS`를 바꿔도 이어서 실행할 수 있습니다. **(확인됨: `tests/test_parallel.py`, `tests/test_step6_step7_facts.py`)** 작업 프로세스가 죽으면(메모리 부족 등) 멈추지 않고 오류로 끝나며, 그 단위의 결과는 쓰지 않으므로 같은 명령으로 다시 이어 갑니다. Linux가 아닌 곳(개발용 macOS)에서는 한 프로세스로 계산합니다. run-002까지는 한 프로세스로 채웠습니다.
- **(확인됨)** Moana의 GPU 드라이버(535, CUDA 12.2)에서 GPU를 쓰려고 Linux의 torch를 2.14.1+cu126, torchvision을 0.29.1+cu126으로 고정했습니다. `ugrad` QOS는 사용자당 GPU 1개라서 GPU 잡은 하나씩 실행되고, interactive 할당이 GPU를 잡고 있으면 제출한 GPU 잡은 대기합니다. GPU 없는 잡은 CPU 1개만 요청할 수 있습니다.
- 진입점은 실행할 때마다 `out/$RUN/logs/`에 사건 기록(`.jsonl`)과 출력 사본(`.log`)을 남깁니다. 실패, 예외의 traceback, `SIGTERM`으로 끝난 중단(SLURM 시간 초과·선점, 종료 코드 143)도 여기에 남습니다. Git은 이 두 파일을 추적하지 않으므로 run 폴더와 함께 보관합니다. 성공한 실행은 `out/$RUN/provenance/<명령 이름>.json`을 한 번 쓰고, 위의 `git add` 줄이 결과와 함께 커밋합니다. 이 파일에는 시작과 끝 시각, 명령 인자, 커밋, 호스트, `SLURM_JOB_ID`, 라이브러리 버전, 두 기록 파일의 해시와, 같은 명령의 앞선 시도(`earlier_attempts`: 사건 기록 경로와 해시, 마지막 사건과 메시지, 읽지 못한 줄 수)가 들어갑니다. 그래서 성공 전의 실패와 중단은 커밋된 파일에서 보입니다. 한 번도 성공하지 않은 명령과 성공 뒤의 재실행은 `logs/`에만 남습니다. 같은 명령을 다시 실행하면 이 파일은 바뀌지 않고 사건 기록에 `rerun`이 남습니다. **(확인됨: `tests/test_run_record.py`)**
- `SIGKILL`로 죽은 실행은 사건 기록에 `start`만 남고, 다음 성공의 `earlier_attempts`에 마지막 사건 `start`로 나옵니다. 아직 도는 같은 명령도 같은 모양입니다. **(해석)** 강제 종료로 잘린 줄은 읽지 않고 개수만 셉니다. **(확인됨: 잘린 줄 시험)**
- **(확인됨)** [CI의 합성 실행](../.agents/skills/verify-roadleak/scripts/drive_end_to_end.py)은 한 임시 run에서 Step 0~9의 명령을 순서대로 호출합니다. 모델 학습과 설명 맵에는 고정된 시험 자료를 공급합니다. 잠금과 채점, 분석, 판정은 실제 코드로 실행합니다. Step 3·5의 점수와 Step 8의 그림을 쓰는 도중 멈췄다가 같은 명령으로 이어서 실행하는 과정도 확인합니다.
- **(미완료)** 이 버전으로 Moana에서 전체 본 모델과 전체 평가 사진을 사용한 실행은 남아 있습니다.
