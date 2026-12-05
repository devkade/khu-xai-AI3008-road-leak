#!/usr/bin/bash
#SBATCH -p batch_ce_ugrad
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /data/mouseku/xai-lane/wl/logs/%x-%j.out
# The analyses of one finished layout run (reports/watermark-layout/README.md): the ladder without NLI fill (GPU, a few
# minutes), then the ladder verdict (T3), then the order flips on the summary range and the paper's k grid (T1/T2).
# Reads out/$RUN of the run's clone and the run's own checkpoints; writes $L/results/$RUN/{t1t2,t3}.json and copies of
# summary, verdict and gate next to them. Nothing is written into the run's out/.
#
#   sbatch -J wl-analyze-$RUN --dependency=afterany:<e2e job> --export=ALL,RUN=wl-corners scripts/slurm/layout_analyze.sbatch
set -euo pipefail
L=/data/mouseku/xai-lane/wl
: "${RUN:?}"
C=$L/wt-$RUN
A=$L/analysis # a clone of exp/watermark-layout: reports/watermark-layout/scripts/ lives there
export PY=/data/mouseku/repos/khu-xai-AI3008-road-leak/.venv/bin/python PYTHONPATH=$C/src OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MPLCONFIGDIR=$L/cache/mpl XDG_CACHE_HOME=$L/cache TMPDIR=$L/cache/tmp TORCH_HOME=$L/cache/torch
DATA_DIR=/data/mouseku/datasets/cifar10
cd "$C"
if [[ ! -f out/$RUN/analysis/verdict.json ]]; then
  echo "== $RUN has no verdict (the gate pilot stopped it or it did not finish): nothing to analyse"
  exit 0
fi
dest=$L/results/$RUN
mkdir -p "$dest" "$L/nofill"
cp out/"$RUN"/analysis/summary.json out/"$RUN"/analysis/verdict.json out/"$RUN"/models/gate.json "$dest"/
SCRIPTS=$A/reports/watermark-layout/scripts
echo "== nofill | $(date -Is)"
"$PY" "$SCRIPTS/t3_nofill.py" --repo "$C" --run "$RUN" --data-dir "$DATA_DIR" --checkpoints "$L/storage/$RUN/checkpoints" \
  --out "$L/nofill/$RUN-all.npz" --device cuda
echo "== t3 | $(date -Is)"
"$PY" "$SCRIPTS/t3_analyze.py" --repo "$C" --run "$RUN" --nofill "$L/nofill" --out "$dest/t3.json"
echo "== t1t2 | $(date -Is)"
"$PY" "$SCRIPTS/t1t2_analyze.py" --run "$RUN" "$C" "$C/out/$RUN" --output "$dest/t1t2-raw"
"$PY" - "$RUN" "$dest" <<'EOF'
import json, sys
from pathlib import Path

run, dest = sys.argv[1], Path(sys.argv[2])
raw = json.loads((dest / "t1t2-raw" / "results.json").read_text())
(dest / "t1t2.json").write_text(json.dumps(raw["runs"][run], ensure_ascii=False, indent=1) + "\n")
EOF
echo "== analysis done | $(date -Is)"
