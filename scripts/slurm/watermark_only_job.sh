#!/bin/bash
# The watermark shape run (#69, docs/experiment.md 3.5) as e2e jobs that reuse another run's models. Submit it with
# scripts/slurm/watermark_shapes.sh, which makes the run worktree, checks the cited run and asks for a whole node.
#
# Before prereg-v1 exists, this job writes three lines of configs/prereg.yaml (the nine watermark shapes,
# `model_source: reuse`, `model_source_run: $SOURCE_RUN`) and commits them, so Step 0 starts from a clean tree. The
# commit runs here, on a compute node, because the pre-commit hook runs pytest. Once prereg-v1 is tagged the
# registration is fixed and this part does nothing, so a job chained behind a time-out resumes inside e2e.sh.
# Everything after that is scripts/slurm/e2e.sh: Step 0-9, commits, tags, the delta-lock push.
#
# Paths come from RUN, SOURCE_RUN, DATA_DIR, CHECKPOINTS (this run's pilots), CITED_CHECKPOINTS (the cited run's
# checkpoint tree) and ROAD_REFERENCE. The directives below are defaults; the launcher passes the resources.
#
# Nothing goes to the node's own disk. On moana-y5 / and so $HOME and /tmp sit on a nearly full local disk shared with
# other users: uv's default cache filled it (6.9G) and pytest then failed to write /tmp. So uv reads UV_CACHE_DIR and
# UV_PYTHON_INSTALL_DIR, and TMPDIR and the caches of the Steps go under SCRATCH/<job id>, all on shared storage.
#
#SBATCH --job-name=roadleak-e2e
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail

# Same chain rule as e2e.sh: only a job cut at the time limit is resumed by the next one; any other failure here would
# repeat with the same input, so cancel the jobs waiting behind it. e2e.sh installs its own copy after the exec.
trap 'exit 143' TERM
cancel_chain() {
  local status=$?
  if ((status != 0 && status != 143)) && [[ ${SLURM_JOB_NAME:-} == roadleak-*e2e ]]; then
    echo "== watermark shape job failed with exit $status: cancelling the pending $SLURM_JOB_NAME jobs" >&2
    scancel --name="$SLURM_JOB_NAME" --user="$(id -un)" --state=PENDING || true
  fi
}
trap cancel_chain EXIT

if [[ ! -d src/roadleak ]]; then
  echo "run from the repository root (now $PWD)" >&2
  exit 2
fi
for name in RUN SOURCE_RUN DATA_DIR CHECKPOINTS CITED_CHECKPOINTS ROAD_REFERENCE UV_CACHE_DIR UV_PYTHON_INSTALL_DIR \
  SCRATCH; do
  if [[ -z ${!name:-} ]]; then
    echo "the watermark shape job needs \$$name (export it before submitting)" >&2
    exit 2
  fi
done
job_scratch=$SCRATCH/${SLURM_JOB_ID:-$$}
mkdir -p "$job_scratch/tmp" "$job_scratch/cache" "$job_scratch/matplotlib"
export TMPDIR=$job_scratch/tmp XDG_CACHE_HOME=$job_scratch/cache MPLCONFIGDIR=$job_scratch/matplotlib

echo "== watermark shapes | run $RUN | models of $SOURCE_RUN | job ${SLURM_JOB_ID:-none} on $(hostname) | cpus $(nproc)"
uv sync --frozen
export PY=./.venv/bin/python

if ! git show-ref --verify --quiet "refs/tags/runs/$RUN/prereg-v1"; then
  "$PY" - configs/prereg.yaml "$SOURCE_RUN" <<'EOF'
import sys
from pathlib import Path

import yaml

config, source = Path(sys.argv[1]), sys.argv[2]
shapes = ["wm_guided_backprop", "wm_grad_cam", "wm_integrated_gradients", "wm_saliency", "wm_lattice", "wm_rows",
          "wm_border_first", "wm_interior_first", "wm_random"]
values = {"watermark_shapes": f"[{', '.join(shapes)}]", "model_source": "reuse", "model_source_run": source}
lines = config.read_text(encoding="utf-8").splitlines(keepends=True)
for key, value in values.items():
    hits = [i for i, line in enumerate(lines) if line.startswith(f"{key}:")]
    if len(hits) != 1:
        sys.exit(f"expected one {key}: line in {config}, found {len(hits)}")
    entry = yaml.safe_load(lines[hits[0]])[key]
    lines[hits[0]] = f"{key}: {{value: {value}, status: {entry['status']}, step: {entry['step']}}}\n"
config.write_text("".join(lines), encoding="utf-8")
written = yaml.safe_load(config.read_text(encoding="utf-8"))
expected = {"watermark_shapes": shapes, "model_source": "reuse", "model_source_run": source}
if {key: written[key]["value"] for key in expected} != expected:
    sys.exit(f"{config} does not read back as {expected}")
EOF
  git add -- configs/prereg.yaml
  git diff --cached --quiet || git commit -q -m "$RUN에 watermark shape 9개를 등록하고 $SOURCE_RUN의 모델을 인용한다"
  echo "== registration $(git rev-parse --short HEAD)"
fi

trap - EXIT
exec bash scripts/slurm/e2e.sh
