#!/bin/bash
# Step 0–9 of docs/runbook.md for one run in one GPU job, with the runbook's commits and tags between the Steps.
# Run it in a worktree on a branch of its own: it commits configs/prereg.yaml and out/$RUN, tags
# runs/$RUN/{prereg-v1,prereg-v2,delta-lock}, and pushes those three tags to origin after Step 6: Step 7 and CI check
# delta-lock there, and the check reads prereg-v1 and prereg-v2 (docs/experiment.md 3.2절, docs/runbook.md Step 6).
# Nothing else is pushed.
#
#   scripts/slurm/submit.sh e2e   submit; E2E_JOBS jobs (default 3) chained with afternotok resume past the 1-day limit
#   bash scripts/slurm/e2e.sh     inside a GPU allocation
#
# A Step whose provenance file exists is skipped, and so is a commit or tag already made, so running it again
# resumes where it stopped; the Steps themselves resume training and scoring. A job that fails for any reason but
# the time limit (SIGTERM, exit 143) cancels the e2e jobs chained behind it, which would only repeat the failure.
# The pilot draft out/$RUN/pilot/prereg-v2.yaml goes into configs/prereg.yaml without the review the runbook asks
# for: review the prereg-v2 commit afterwards. Paths come from RUN, DATA_DIR, CHECKPOINTS, ROAD_REFERENCE, PY
# (docs/runbook.md 실행 준비). A run whose prereg-v1 says `model_source: reuse` also needs CITED_CHECKPOINTS, the cited
# run's checkpoint tree: Step 4 finish, 5 and 7 read the main and negative_control weights there, while this run's own
# pilots (Step 3) stay under CHECKPOINTS.
#
# The directives below are defaults for a direct `sbatch`; submit.sh replaces the CPUs and memory with GPU_CPUS and
# GPU_MEM. Every CPU the job gets is used (src/roadleak/parallel.py), and the results do not depend on how many.
#
#SBATCH --job-name=roadleak-e2e
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail

# submit.sh chains the jobs with afternotok, so every failure starts the next one. Only a job cut at the time limit
# should be resumed; another failure would repeat with the same input, so cancel the jobs still waiting behind this.
trap 'exit 143' TERM
cancel_chain() {
  local status=$?
  if ((status != 0 && status != 143)) && [[ ${SLURM_JOB_NAME:-} == roadleak-*e2e ]]; then
    echo "== e2e failed with exit $status: cancelling the pending $SLURM_JOB_NAME jobs" >&2
    scancel --name="$SLURM_JOB_NAME" --user="$(id -un)" --state=PENDING || true
  fi
}
trap cancel_chain EXIT

if [[ ! -d src/roadleak ]]; then
  echo "run from the repository root (now $PWD)" >&2
  exit 2
fi
for name in RUN DATA_DIR CHECKPOINTS ROAD_REFERENCE; do
  if [[ -z ${!name:-} ]]; then
    echo "e2e needs \$$name (export it before submitting)" >&2
    exit 2
  fi
done
PY=${PY:-./.venv/bin/python}
mkdir -p "$CHECKPOINTS"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONUNBUFFERED=1

echo "== e2e | run $RUN | job ${SLURM_JOB_ID:-none} on $(hostname) | cpus $(nproc) | $(git rev-parse --short HEAD) | $(date -Is)"
"$PY" - <<'EOF'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("the model Steps run with --device cuda but PyTorch sees no GPU: submit with a GPU, check the driver")
print(f"== torch {torch.__version__} (cuda {torch.version.cuda}) | {torch.cuda.get_device_name(0)}", flush=True)
EOF

out=out/$RUN
data=(--run "$RUN" --data-dir "$DATA_DIR")
gpu=(--run "$RUN" --data-root "$DATA_DIR" --checkpoints "$CHECKPOINTS" --device cuda)

tag_ref() { echo "runs/$RUN/$1"; }
tagged() { git show-ref --verify --quiet "refs/tags/$(tag_ref "$1")"; }
committed() { git cat-file -e "HEAD:$out/$1" 2>/dev/null; }

step() { # <provenance label> <module> [args...]
  local label=$1 module=$2
  shift 2
  if [[ -f $out/provenance/$label.json ]]; then
    echo "== $label: done before, skipped"
    return
  fi
  echo "== $label | $(date -Is)"
  "$PY" -m "roadleak.steps.$module" "$@"
}

record() { # <message> <paths...>; out/** is ignored except json, csv and md, so a folder adds only those
  local message=$1
  shift
  git add -- "$@"
  git diff --cached --quiet || git commit -q -m "$message"
  echo "== commit $(git rev-parse --short HEAD) $message"
}

tag() {
  git tag "$(tag_ref "$1")"
  echo "== tag $(tag_ref "$1")"
}

if ! tagged prereg-v1; then
  step step0 step0_prepare "${data[@]}"
  step step1 step1_run "${data[@]}" --reference "$ROAD_REFERENCE"
  # Step 2 records an unmet criterion in checks/exposure.json and exits 1. WAIVE_EXPOSURE=1 (layout runs only) goes on.
  step step2 step2_run "${data[@]}" || {
    [[ ${WAIVE_EXPOSURE:-} == 1 && -f $out/checks/exposure.json ]] || exit 1
    echo "== step2: exposure criterion not met, WAIVE_EXPOSURE=1: going on (docs/experiment.md asks the team to review)"
  }
  # The value Step 0 prints for prereg-v1; only that one line of the config changes.
  "$PY" - "$out/step0.json" configs/prereg.yaml <<'EOF'
import json, sys
from pathlib import Path
digest = json.loads(Path(sys.argv[1]).read_text())["dataset_manifest_sha256"]
config = Path(sys.argv[2])
lines = config.read_text(encoding="utf-8").splitlines(keepends=True)
key = "dataset_manifest_sha256:"
hits = [i for i, line in enumerate(lines) if line.startswith(key)]
if len(hits) != 1:
    sys.exit(f"expected one {key} line in {config}, found {len(hits)}")
lines[hits[0]] = f"{key} {{value: {digest}, status: decided, step: 0}}\n"
config.write_text("".join(lines), encoding="utf-8")
EOF
  record "$RUN 초기 설정과 사전 점검 기록" configs/prereg.yaml "$out"
  tag prereg-v1
fi

# Tags made before model_source existed have no entry; those runs trained their own models.
model_source=$(git show "refs/tags/$(tag_ref prereg-v1):configs/prereg.yaml" |
  "$PY" -c 'import sys, yaml; print(yaml.safe_load(sys.stdin).get("model_source", {}).get("value", "train"))')
models=("${gpu[@]}")
if [[ "$model_source" == "reuse" ]]; then
  if [[ -z ${CITED_CHECKPOINTS:-} ]]; then
    echo "prereg-v1 says model_source: reuse, so e2e needs \$CITED_CHECKPOINTS (the cited run's checkpoint tree)" >&2
    exit 2
  fi
  models=(--run "$RUN" --data-root "$DATA_DIR" --checkpoints "$CITED_CHECKPOINTS" --device cuda)
fi

if ! tagged prereg-v2; then
  step step3-train step3_run train "${gpu[@]}"
  pilot_log="$(dirname "$CHECKPOINTS")/logs/pilot-201/eval.jsonl"
  [[ -f $pilot_log ]] && echo "== pilot-201 (layout model, Step 3): $(tail -n 1 "$pilot_log")"
  step step3-evaluate step3_run evaluate "${gpu[@]}"
  cp "$out/pilot/prereg-v2.yaml" configs/prereg.yaml
  record "$RUN 파일럿 결과와 본 실험 설정 기록" configs/prereg.yaml "$out/pilot" "$out/provenance"
  tag prereg-v2
fi

# A gate pilot (layout experiment): GATE_PILOT_SEEDS="0 1" trains those main models first and prints their gate, the
# validation measure Step 4 finish applies. GATE_PILOT_ONLY=1 then stops, so a layout the models cannot learn costs two
# trainings. The next e2e job trains the other seeds and skips these (a finished weights.pt is not trained again).
if [[ -n ${GATE_PILOT_SEEDS:-} && "$model_source" != "reuse" ]] && ! committed models/gate.json; then
  for seed in $GATE_PILOT_SEEDS; do
    step "step4-train-main-seed$seed" step4_models train --role main --seed "$seed" "${gpu[@]}"
    log="$(dirname "$CHECKPOINTS")/logs/main-$(printf '%03d' "$seed")/eval.jsonl"
    echo "== gate pilot main-$(printf '%03d' "$seed"): $(tail -n 1 "$log")"
  done
  if [[ -n ${GATE_PILOT_ONLY:-} ]]; then
    echo "== gate pilot done | $(date -Is)"
    exit 0
  fi
fi

if ! committed models/gate.json; then
  if [[ "$model_source" == "reuse" ]]; then
    echo "== model_source: reuse, so Step 4 trains nothing and only gates the cited checkpoints"
  else
    step step4-train-main step4_models train --role main "${gpu[@]}"
    step step4-train-negative_control step4_models train --role negative_control "${gpu[@]}"
  fi
  step step4-finish step4_models finish "${models[@]}"
  record "$RUN 본 모델 체크포인트와 게이트 결과 기록" "$out/models" "$out/provenance"
fi

if ! committed scores/counterfactual/manifest.json; then
  step step5 step5_run "${models[@]}"
  record "$RUN Step 5 점수 목록과 확실한 순위 쌍 기록" "$out/maps" "$out/pairs.json" \
    "$out/scores/counterfactual/manifest.json" "$out/provenance"
fi

# Optional prediction before the lock (docs/generalization-prereg.md 5절): with PREDICT=1 the prediction from Step 5's
# files is committed here, so the delta-lock tag below holds it. It reads no actual imputation and calls no model.
if [[ ${PREDICT:-0} == 1 ]] && ! tagged delta-lock && ! committed predictions/prediction.json; then
  echo "== predict | $(date -Is)"
  "$PY" -m roadleak.steps.step5_predict --run "$RUN" --data-root "$DATA_DIR"
  record "$RUN 결과 전 예측 기록 (docs/generalization-prereg.md 5절)" "$out/predictions"
fi

if ! tagged delta-lock; then
  step step6 step6_run --run "$RUN"
  record "$RUN Step 6 비교 기준 잠금" "$out/lock.json" "$out/provenance"
  tag delta-lock
fi
refs=()
for name in prereg-v1 prereg-v2 delta-lock; do
  refs+=("refs/tags/$(tag_ref "$name")")
done
git push origin "${refs[@]}" # a tag origin already has at the same commit is left as it is
"$PY" -m roadleak.steps.step6_run --run "$RUN" --verify

if ! committed scores/actual/manifest.json; then
  step step7 step7_run "${models[@]}"
  record "$RUN Step 7 실제 채움 점수 목록 기록" "$out/scores/actual/manifest.json" "$out/provenance"
fi

if ! committed analysis/summary.json; then
  step step8 step8_run "${data[@]}"
  record "$RUN Step 8 분석 요약 기록" "$out/analysis/summary.json" "$out/provenance"
fi

if ! committed analysis/verdict.json; then
  step step9 step9_run --run "$RUN"
  record "$RUN Step 9 판정 기록" "$out/analysis/verdict.json" "$out/provenance"
fi

echo "== e2e complete | $(date -Is)"
git status --short
