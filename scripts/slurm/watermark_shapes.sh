#!/bin/bash
# Launch the watermark shape run (#69, docs/experiment.md 3.5): one worktree on branch run/$RUN and a chain of
# whole-node e2e jobs (scripts/slurm/watermark_only_job.sh) that cite the models of $SOURCE_RUN instead of training.
# Runs on the login node: it only calls git, jq, scontrol, squeue and sbatch.
#
#   scripts/slurm/watermark_shapes.sh            make the worktree and submit
#   DRY_RUN=1 scripts/slurm/watermark_shapes.sh  check everything, print the sbatch commands, change nothing
#
# Environment, default in brackets:
#   RUN [wm-shapes-001]  SOURCE_RUN [run-002]  BASE [HEAD]: the commit run/$RUN starts from when it does not exist yet
#   WORKTREE [<repo>/../road-leak-$RUN]  STORAGE_ROOT [/data/mouseku/roadleak-storage]
#   DATA_DIR [/data/mouseku/datasets/cifar10]  ROAD_REFERENCE [/data/mouseku/road_evaluation]
#   CITED_CHECKPOINTS [$STORAGE_ROOT/$SOURCE_RUN/checkpoints]  CHECKPOINTS [$STORAGE_ROOT/$RUN/checkpoints]
#   NODELIST [moana-y5]  SBATCH_PARTITION [batch_ce_ugrad]  SBATCH_TIMELIMIT [1-00:00:00]  E2E_JOBS [4]
#   WM_CPUS [every CPU of NODELIST]  WM_MEM [0, all memory of the node]
#   UV_CACHE_DIR [/data/mouseku/.uv-cache]  UV_PYTHON_INSTALL_DIR [/data/mouseku/.uv-python]
#   SCRATCH [$STORAGE_ROOT/$RUN/scratch]: the jobs' TMPDIR and caches, one folder per job
# The jobs inherit this environment (sbatch exports it), including PATH, which must find `uv`.
#
# Resources. The `ugrad` QOS allows one GPU per user and one day per job and puts no cap on CPUs or memory, so each
# job asks for one GPU and the whole node's CPUs and memory; the Steps use every CPU they get and their results do
# not depend on the count (src/roadleak/parallel.py). The jobs are pinned to one node because Step 5 and Step 7 must
# run on the same device (docs/runbook.md); moana-y5 (96 CPUs, RTX 3090) is where run-002 trained and scored. A
# whole node waits until nothing else runs there; lower WM_CPUS / WM_MEM to start sooner. E2E_JOBS jobs are chained
# with afternotok, so a job cut at the time limit is followed by one that resumes (run-002 needed two jobs).

set -euo pipefail

die() {
  echo "watermark_shapes: $*" >&2
  exit 2
}
show() {
  printf '%q ' "$@"
  echo
}

repo=$(git rev-parse --show-toplevel)
cd "$repo"

RUN=${RUN:-wm-shapes-001}
SOURCE_RUN=${SOURCE_RUN:-run-002}
BASE=${BASE:-HEAD}
WORKTREE=${WORKTREE:-$(dirname "$repo")/road-leak-$RUN}
STORAGE_ROOT=${STORAGE_ROOT:-/data/mouseku/roadleak-storage}
DATA_DIR=${DATA_DIR:-/data/mouseku/datasets/cifar10}
ROAD_REFERENCE=${ROAD_REFERENCE:-/data/mouseku/road_evaluation}
CITED_CHECKPOINTS=${CITED_CHECKPOINTS:-$STORAGE_ROOT/$SOURCE_RUN/checkpoints}
CHECKPOINTS=${CHECKPOINTS:-$STORAGE_ROOT/$RUN/checkpoints}
NODELIST=${NODELIST:-moana-y5}
SBATCH_PARTITION=${SBATCH_PARTITION:-batch_ce_ugrad}
SBATCH_TIMELIMIT=${SBATCH_TIMELIMIT:-1-00:00:00}
E2E_JOBS=${E2E_JOBS:-4}
UV_CACHE_DIR=${UV_CACHE_DIR:-/data/mouseku/.uv-cache}
UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-/data/mouseku/.uv-python}
SCRATCH=${SCRATCH:-$STORAGE_ROOT/$RUN/scratch}
branch=run/$RUN
job_name=roadleak-$RUN-e2e # e2e.sh cancels a failed chain by this name (roadleak-*e2e)

[[ $RUN != "$SOURCE_RUN" ]] || die "RUN and SOURCE_RUN are both '$RUN'"
[[ $E2E_JOBS =~ ^[1-9][0-9]*$ ]] || die "E2E_JOBS must be a positive integer, got '$E2E_JOBS'"
[[ -d $DATA_DIR/cifar-10-batches-py ]] || die "no cifar-10-batches-py under DATA_DIR=$DATA_DIR"
[[ -d $ROAD_REFERENCE ]] || die "no ROAD_REFERENCE checkout at $ROAD_REFERENCE"
command -v uv >/dev/null || die "no uv on PATH: the jobs inherit PATH and run uv sync and the pre-commit hook"

# The cited run: Step 4 finish reads its checkpoints.json at its delta-lock tag and the weights under
# CITED_CHECKPOINTS. Checked here so a missing file stops the launch, not Step 4 after the pilots have trained.
lock=refs/tags/runs/$SOURCE_RUN/delta-lock
git show-ref --verify --quiet "$lock" || die "no tag $lock: the cited run must have passed Step 6"
ids=$(git show "$lock:out/$SOURCE_RUN/models/checkpoints.json" | jq -r '.[].id') ||
  die "cannot read out/$SOURCE_RUN/models/checkpoints.json at $lock"
missing=()
for id in $ids; do
  [[ -f $CITED_CHECKPOINTS/$id/weights.pt ]] || missing+=("$id")
done
((${#missing[@]} == 0)) || die "no weights.pt under $CITED_CHECKPOINTS for: ${missing[*]}"
echo "== cited run $SOURCE_RUN: $(wc -w <<<"$ids") models at $(git rev-parse --short "$lock^{commit}"), weights in $CITED_CHECKPOINTS"

# This run: its tags go to origin after Step 6, so a name origin already uses must belong to this branch.
if ! git show-ref --verify --quiet "refs/heads/$branch"; then
  taken=$(git ls-remote --tags origin "refs/tags/runs/$RUN/*") || die "cannot list the tags on origin (network?)"
  [[ -z $taken ]] || die "origin already has tags of run '$RUN' but there is no branch $branch here: pick another RUN"
  git cat-file -e "$BASE:scripts/slurm/watermark_only_job.sh" 2>/dev/null ||
    die "$BASE has no scripts/slurm/watermark_only_job.sh: commit the scripts before the run branch starts from it"
fi
[[ -z $(squeue -h -u "$(id -un)" -n "$job_name" -o %i) ]] || die "jobs named $job_name are already queued"

# Every CPU of the node; --mem=0 is all of its memory.
cpus=${WM_CPUS:-$(scontrol show node "$NODELIST" | grep -o 'CPUTot=[0-9]*' | cut -d= -f2)}
[[ $cpus =~ ^[1-9][0-9]*$ ]] || die "cannot read the CPU count of $NODELIST (set WM_CPUS)"
mem=${WM_MEM:-0}
echo "== node $(sinfo -h -N -n "$NODELIST" -p "$SBATCH_PARTITION" -o '%N %T cpus(A/I/O/T)=%C mem=%m' | head -1)"

resources=(--partition="$SBATCH_PARTITION" --nodelist="$NODELIST" --gres=gpu:1 --cpus-per-task="$cpus" --mem="$mem"
  --time="$SBATCH_TIMELIMIT" --job-name="$job_name" --output="$WORKTREE/logs/slurm/%x-%j.out")
export RUN SOURCE_RUN DATA_DIR ROAD_REFERENCE CHECKPOINTS CITED_CHECKPOINTS UV_CACHE_DIR UV_PYTHON_INSTALL_DIR SCRATCH

if [[ -n ${DRY_RUN:-} ]]; then
  if [[ -d $WORKTREE ]]; then
    echo "== worktree $WORKTREE exists"
  elif git show-ref --verify --quiet "refs/heads/$branch"; then
    show git worktree add "$WORKTREE" "$branch"
  else
    show git worktree add -b "$branch" "$WORKTREE" "$BASE"
  fi
  echo "== env RUN=$RUN SOURCE_RUN=$SOURCE_RUN CHECKPOINTS=$CHECKPOINTS CITED_CHECKPOINTS=$CITED_CHECKPOINTS"
  echo "== env UV_CACHE_DIR=$UV_CACHE_DIR UV_PYTHON_INSTALL_DIR=$UV_PYTHON_INSTALL_DIR SCRATCH=$SCRATCH uv=$(command -v uv)"
  for ((i = 1; i <= E2E_JOBS; i++)); do
    after=()
    ((i > 1)) && after=(--dependency="afternotok:<job $((i - 1))>" --kill-on-invalid-dep=yes)
    show sbatch --parsable --chdir="$WORKTREE" "${resources[@]}" "${after[@]}" scripts/slurm/watermark_only_job.sh
  done
  exit 0
fi

if [[ -d $WORKTREE ]]; then
  [[ $(git -C "$WORKTREE" symbolic-ref --short HEAD) == "$branch" ]] || die "$WORKTREE is not on $branch"
elif git show-ref --verify --quiet "refs/heads/$branch"; then
  git worktree add "$WORKTREE" "$branch"
else
  git worktree add -b "$branch" "$WORKTREE" "$BASE"
fi
[[ -x $WORKTREE/scripts/slurm/watermark_only_job.sh ]] || die "$WORKTREE has no scripts/slurm/watermark_only_job.sh"
mkdir -p "$WORKTREE/logs/slurm" "$CHECKPOINTS"

cd "$WORKTREE"
previous=""
for ((i = 1; i <= E2E_JOBS; i++)); do
  after=()
  [[ -n $previous ]] && after=(--dependency="afternotok:$previous" --kill-on-invalid-dep=yes)
  previous=$(sbatch --parsable --chdir="$WORKTREE" "${resources[@]}" "${after[@]}" scripts/slurm/watermark_only_job.sh)
  echo "$previous e2e $i"
done
echo "== logs: $WORKTREE/logs/slurm/$job_name-<job id>.out"
