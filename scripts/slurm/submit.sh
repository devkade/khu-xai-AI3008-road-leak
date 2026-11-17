#!/bin/bash
# Submit one stage of docs/runbook.md to Slurm. Run from the repository root with RUN, DATA_DIR, CHECKPOINTS
# (and ROAD_REFERENCE for Step 1) exported. A stage of several commands is chained with afterok, so a failed
# command cancels the rest. Prints the job ids; logs go to logs/slurm/<job name>-<job id>.out.
#
#   scripts/slurm/submit.sh early                     Step 0 -> 1 -> 2                      (CPU)
#   scripts/slurm/submit.sh step3                     pilot train -> evaluate               (GPU)
#   scripts/slurm/submit.sh step4                     train main -> negative_control -> finish (GPU)
#   scripts/slurm/submit.sh step5 | step7             (GPU)
#   scripts/slurm/submit.sh step8 | step9 [args...]   (CPU)
#   scripts/slurm/submit.sh <step0..step9> [args...]  one command, args as in step.sbatch (`step4 train --role main --seed 3`)
#
# Commit and tag between stages as docs/runbook.md says; no stage waits for a person. Override the partition or
# time with SBATCH_PARTITION / SBATCH_TIMELIMIT, e.g. SBATCH_PARTITION=debug_ce_ugrad for a short check. Pin every
# job to one node with NODELIST (e.g. NODELIST=moana-y5) so Step 5 and Step 7 run on the same GPU model.

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
for name in RUN DATA_DIR; do
  if [[ -z ${!name:-} ]]; then
    echo "export $name first (docs/runbook.md 실행 준비)" >&2
    exit 2
  fi
done
mkdir -p logs/slurm

previous=""
submit() {
  # Moana rejects a job without a GPU that asks for more than one CPU. A GPU job takes 8 CPUs through
  # --cpus-per-task: --cpus-per-gpu and --mem-per-gpu would clash with the --cpus-per-task and --mem in step.sbatch.
  local step=$1 resources=(--cpus-per-task=1)
  case $step in
    step3 | step4 | step5 | step7) resources=(--gres=gpu:1 --cpus-per-task=8) ;;
  esac
  [[ -n ${NODELIST:-} ]] && resources+=(--nodelist="$NODELIST")
  local after=()
  [[ -n $previous ]] && after=(--dependency="afterok:$previous" --kill-on-invalid-dep=yes)
  previous=$(sbatch --parsable --job-name="roadleak-$RUN-$step" --output="logs/slurm/%x-%j.out" \
    "${resources[@]}" "${after[@]}" scripts/slurm/step.sbatch "$@")
  echo "$previous $step ${*:2}"
}

stage=${1:?usage: submit.sh <early|step0..step9> [args...]}
shift
case $stage in
  early)
    submit step0
    submit step1
    submit step2
    ;;
  step3)
    if (($#)); then submit step3 "$@"; else
      submit step3 train
      submit step3 evaluate
    fi
    ;;
  step4)
    if (($#)); then submit step4 "$@"; else
      submit step4 train --role main
      submit step4 train --role negative_control
      submit step4 finish
    fi
    ;;
  step6)
    echo "step6 tags and pushes delta-lock; run it by hand (docs/runbook.md)" >&2
    exit 2
    ;;
  step[0-9]) submit "$stage" "$@" ;;
  *)
    echo "unknown stage '$stage'" >&2
    exit 2
    ;;
esac
