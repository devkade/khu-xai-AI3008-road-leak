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
#   scripts/slurm/submit.sh e2e                       Step 0 -> 9 with commits, tags, delta-lock push (GPU, e2e.sh)
#
# Commit and tag between stages as docs/runbook.md says (e2e does it itself); no stage waits for a person. Override
# the partition or time with SBATCH_PARTITION / SBATCH_TIMELIMIT, e.g. SBATCH_PARTITION=debug_ce_ugrad for a short
# check. Pin every job to one node with NODELIST (e.g. NODELIST=moana-y5) so Step 5 and Step 7 run on the same GPU
# model.
#
# A GPU job asks for GPU_CPUS CPUs (default 16) and GPU_MEM memory (default 32G). The Steps use every CPU the job gets
# (src/roadleak/parallel.py) and their results do not depend on the count, so raise GPU_CPUS when the node has spare
# CPUs and lower it when the job waits for them; a run can change it between jobs.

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
GPU_CPUS=${GPU_CPUS:-16}
GPU_MEM=${GPU_MEM:-32G}
if ! [[ $GPU_CPUS =~ ^[1-9][0-9]*$ ]]; then
  echo "GPU_CPUS must be a positive integer, got '$GPU_CPUS'" >&2
  exit 2
fi
gpu_resources=(--gres=gpu:1 --cpus-per-task="$GPU_CPUS" --mem="$GPU_MEM")
submit() {
  # Moana rejects a job without a GPU that asks for more than one CPU. --cpus-per-gpu and --mem-per-gpu would clash
  # with the --cpus-per-task and --mem in step.sbatch, so a GPU job states both.
  local step=$1 resources=(--cpus-per-task=1)
  case $step in
    step3 | step4 | step5 | step7) resources=("${gpu_resources[@]}") ;;
  esac
  [[ -n ${NODELIST:-} ]] && resources+=(--nodelist="$NODELIST")
  local after=()
  [[ -n $previous ]] && after=(--dependency="afterok:$previous" --kill-on-invalid-dep=yes)
  previous=$(sbatch --parsable --job-name="roadleak-$RUN-$step" --output="logs/slurm/%x-%j.out" \
    "${resources[@]}" "${after[@]}" scripts/slurm/step.sbatch "$@")
  echo "$previous $step ${*:2}"
}

stage=${1:?usage: submit.sh <early|e2e|step0..step9> [args...]}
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
  e2e)
    # One job runs every Step. E2E_JOBS jobs are chained with afternotok, so a job cut at the time limit is followed
    # by one that resumes. The rest are cancelled once a job succeeds, or by e2e.sh when it fails another way.
    resources=("${gpu_resources[@]}")
    [[ -n ${NODELIST:-} ]] && resources+=(--nodelist="$NODELIST")
    for ((i = 1; i <= ${E2E_JOBS:-3}; i++)); do
      after=()
      [[ -n $previous ]] && after=(--dependency="afternotok:$previous" --kill-on-invalid-dep=yes)
      previous=$(sbatch --parsable --job-name="roadleak-$RUN-e2e" --output="logs/slurm/%x-%j.out" \
        "${resources[@]}" "${after[@]}" scripts/slurm/e2e.sh)
      echo "$previous e2e $i"
    done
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
