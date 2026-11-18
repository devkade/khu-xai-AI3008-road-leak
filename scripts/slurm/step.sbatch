#!/bin/bash
# One Step command of docs/runbook.md as a Slurm job. Submit through scripts/slurm/submit.sh, which picks the
# resources (GPU or not) and the log path; the directives below are the Moana defaults it starts from.
#
#   bash scripts/slurm/step.sbatch <step> [args...]   also runs inside an interactive allocation (srun --pty)
#
# <step> is step0..step9 except step6 (git tag and push stay with a person). [args...] go first on the command line,
# so they carry the subcommand of step3/step4 (`train --seed 200`, `train --role main`, `finish`, `evaluate`).
# Paths come from the exported variables RUN, DATA_DIR, CHECKPOINTS, ROAD_REFERENCE, PY (docs/runbook.md 실행 준비).
#
#SBATCH --job-name=roadleak
#SBATCH --partition=batch_ce_ugrad
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail

# sbatch starts the job in the submitting folder. Not SLURM_SUBMIT_DIR: inside an interactive allocation it is the
# folder where the allocation was requested.
if [[ ! -d src/roadleak ]]; then
  echo "run from the repository root (now $PWD)" >&2
  exit 2
fi

step=${1:?usage: step.sbatch <step> [args...]}
shift

need() {
  local name
  for name in "$@"; do
    if [[ -z ${!name:-} ]]; then
      echo "$step needs \$$name (export it before submitting)" >&2
      exit 2
    fi
  done
}

need RUN
PY=${PY:-./.venv/bin/python}
gpu=false
case $step in
  step0) module=step0_prepare ;;
  step1) module=step1_run ;;
  step2) module=step2_run ;;
  step3) module=step3_run gpu=true ;;
  step4) module=step4_models gpu=true ;;
  step5) module=step5_run gpu=true ;;
  step7) module=step7_run gpu=true ;;
  step8) module=step8_run ;;
  step9) module=step9_run ;;
  *)
    echo "unknown step '$step' (step0..step9; step6 runs by hand, docs/runbook.md)" >&2
    exit 2
    ;;
esac

case $step in
  step0 | step2 | step8) need DATA_DIR; common=(--run "$RUN" --data-dir "$DATA_DIR") ;;
  step1) need DATA_DIR ROAD_REFERENCE; common=(--run "$RUN" --data-dir "$DATA_DIR" --reference "$ROAD_REFERENCE") ;;
  step9) common=(--run "$RUN") ;;
  *)
    need DATA_DIR CHECKPOINTS
    mkdir -p "$CHECKPOINTS"
    common=(--run "$RUN" --data-root "$DATA_DIR" --checkpoints "$CHECKPOINTS" --device cuda)
    ;;
esac

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONUNBUFFERED=1

# Step 5 and Step 7 must run on the same PyTorch and device (docs/runbook.md), so every log starts with them.
echo "== $step ${*} | run $RUN | job ${SLURM_JOB_ID:-none} on $(hostname) | cpus $(nproc) | $(git rev-parse --short HEAD) | $(date -Is)"
"$PY" - "$gpu" <<'EOF'
import sys, torch
gpu = sys.argv[1] == "true"
device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda"
print(f"== torch {torch.__version__} (cuda {torch.version.cuda}) | {device}", flush=True)
if gpu and not torch.cuda.is_available():
    sys.exit("this step runs with --device cuda but PyTorch sees no GPU: submit with a GPU, check the driver")
EOF

# exec: on a time limit Slurm's SIGTERM goes straight to the entry point, which records the interruption.
set -x
exec "$PY" -m "roadleak.steps.$module" "$@" "${common[@]}"
