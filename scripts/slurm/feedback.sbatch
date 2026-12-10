#!/bin/bash
# One feedback-run command (docs/feedback-runs.md) on the node that holds the source run's checkpoints.
#
#   RUN=ext-alpha03 sbatch -w moana-u3 scripts/slurm/feedback.sbatch fills
#   RUN=ext-alpha03 sbatch -w moana-u3 scripts/slurm/feedback.sbatch roar-maps
#   RUN=ext-alpha03 sbatch -w moana-u3 scripts/slurm/feedback.sbatch roar --seed 0
#
# Submit from this checkout (the code); --repo points at the source run's own clone (its out/ and tags), whose HEAD
# stays where Step 9 left it so the delta-lock check sees the locked code. Every command skips finished files, so a
# job cut off by the time limit continues when submitted again.
#
#SBATCH --job-name=roadleak-feedback
# this account's sbatch partition (MOANA_SERVER.md); the team's scripts use batch_ce_ugrad
#SBATCH --partition=batch_ugrad_advisor_x
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
: "${RUN:?export RUN (the source run)}"
cmd=${1:?usage: feedback.sbatch fills|roar-maps|roar [args...]}
shift
R=/data/sslmyo/road-leak
L=/local_datasets/$USER/road-leak
CODE=$PWD
export PYTHONPATH=$CODE/src
export XDG_CACHE_HOME=$L/cache TORCH_HOME=$L/cache/torch MPLCONFIGDIR=$L/cache/mpl
PY=${PY:-$R/repo/.venv/bin/python}
export PYTHONUNBUFFERED=1 ROADLEAK_TRACEBACK_EVERY=${ROADLEAK_TRACEBACK_EVERY:-0}  # periodic stack dumps segfaulted job 227967; use scancel --signal=USR1
echo "== feedback $cmd | run $RUN | job ${SLURM_JOB_ID:-none} on $(hostname) | cpus $(nproc) | $(git -C "$CODE" rev-parse --short HEAD) | $(date -Is)"
ls -R "$R/repo-$RUN/.git/objects" "$R/repo-$RUN/.git/refs" >/dev/null  # NFS: see the run clone's latest commits
"$PY" -c "import roadleak, sys; f = roadleak.__file__; print('== roadleak from', f); sys.exit(0 if f.startswith('$CODE/') else 'wrong roadleak import')"
exec "$PY" -m roadleak.steps.feedback_run "$cmd" --repo "$R/repo-$RUN" --code "$CODE" --run "$RUN" \
  --checkpoints "$L/storage/$RUN/checkpoints" --data-dir "$L/data" --out "$L/feedback" --device cuda "$@"
