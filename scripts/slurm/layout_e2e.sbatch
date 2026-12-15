#!/usr/bin/bash
#SBATCH -p batch_ce_ugrad
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH -t 1-00:00:00
#SBATCH -o /data/mouseku/xai-lane/wl/logs/%x-%j.out
# One watermark-layout run (reports/watermark-layout/README.md): the gate pilot first, then the rest of Step 0-9.
#
#   sbatch -J roadleak-wl-corners-e2e -w <node> --export=ALL,RUN=wl-corners,LAYOUT=corners scripts/slurm/layout_e2e.sbatch
#
# Phase 1 is scripts/slurm/e2e.sh with GATE_PILOT_SEEDS="0 1" and GATE_PILOT_ONLY=1: Step 0-3, then the first two main
# models. If either gate is below `gate_main_min`, the layout does not make a shortcut the model learns: the job writes
# out/$RUN/GATE_FAILED.json and ends successfully. Otherwise phase 2 is e2e.sh again, which trains the other seeds and
# runs Step 4-9 (the finished steps are skipped).
#
# Each run has its own clone of a local bare "origin", so the delta-lock tags e2e.sh pushes stay on the cluster. The
# negative control models and the pilot without watermark train without any watermark: they are copied from the
# alpha 0.3 12x12 run (ext-alpha03), same seeds and config, and the training skips them.
set -euo pipefail
L=${LANE_ROOT:-/data/mouseku/xai-lane/wl}
: "${RUN:?}" "${LAYOUT:?}"
C=$L/wt-$RUN
export DATA_DIR=/data/mouseku/datasets/cifar10 STORAGE=$L/storage/$RUN
export CHECKPOINTS=$STORAGE/checkpoints ROAD_REFERENCE=/data/mouseku/road_evaluation
export PY=/data/mouseku/repos/khu-xai-AI3008-road-leak/.venv/bin/python PYTHONPATH=$C/src PYTHONUNBUFFERED=1
export MPLCONFIGDIR=$L/cache/mpl XDG_CACHE_HOME=$L/cache TMPDIR=$L/cache/tmp TORCH_HOME=$L/cache/torch
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$TORCH_HOME" "$CHECKPOINTS" "$STORAGE/logs"
echo "== wrapper | host $(hostname) | job ${SLURM_JOB_ID:-none} | run $RUN | layout $LAYOUT | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} | $(date -Is)"

cited=/data/mouseku/xai-lane/models/ext-alpha03
if [[ -n ${REUSE_RUN:-} ]]; then
  : "${CITED_CHECKPOINTS:?a reused run needs its cited checkpoint directory}"
  cited=$(dirname "$CITED_CHECKPOINTS")
fi
for model in negative_control-100 negative_control-101 negative_control-102 negative_control-103 pilot-202; do
  [[ -d $CHECKPOINTS/$model ]] || cp -a "$cited/checkpoints/$model" "$CHECKPOINTS/$model"
  [[ -d $STORAGE/logs/$model || ! -d $cited/logs/$model ]] || cp -a "$cited/logs/$model" "$STORAGE/logs/$model"
done
if [[ -n ${REUSE_RUN:-} && ! -d $CHECKPOINTS/pilot-201 ]]; then
  cp -a "$cited/checkpoints/pilot-201" "$CHECKPOINTS/pilot-201"
fi

cd "$C"
echo "== branch $(git branch --show-current) at $(git rev-parse --short HEAD)"
"$PY" -c "import roadleak, sys; f = roadleak.__file__; print('== roadleak from', f); sys.exit(0 if f.startswith('$C/') else 'wrong roadleak import')"
if ! git cat-file -e "refs/tags/runs/$RUN/prereg-v1" 2>/dev/null; then
  extra=()
  [[ -z ${COLORS:-} ]] || extra+=(--colors "$COLORS")
  [[ -z ${CAM_SET:-} ]] || extra+=(--cam-set "$CAM_SET")
  [[ -z ${REUSE_RUN:-} ]] || extra+=(--reuse-run "$REUSE_RUN")
  [[ -z ${MAIN_MODELS:-} ]] || extra+=(--main-models "$MAIN_MODELS")
  "$PY" scripts/layout_prereg.py "$LAYOUT" --alpha "${ALPHA:-0.3}" --base configs/prereg.yaml "${extra[@]}" > "$TMPDIR/prereg-$RUN.yaml"
  cp "$TMPDIR/prereg-$RUN.yaml" configs/prereg.yaml
  git add configs/prereg.yaml
  git diff --cached --quiet || git commit -q -m "$RUN 설정: 배치 $LAYOUT, α ${ALPHA:-0.3}, 색 ${COLORS:-solid}, CAM ${CAM_SET:-base}, 모델 ${MAIN_MODELS:-4}개"
fi
if [[ -z ${REUSE_RUN:-} && ${SKIP_GATE_PILOT:-0} != 1 ]] && ! git cat-file -e "HEAD:out/$RUN/models/gate.json" 2>/dev/null; then
  GATE_PILOT_SEEDS="0 1" GATE_PILOT_ONLY=1 bash scripts/slurm/e2e.sh
  verdict=$("$PY" - "$RUN" "$(dirname "$CHECKPOINTS")/logs" <<'EOF'
import json, sys
from pathlib import Path

import yaml

run, logs = sys.argv[1], Path(sys.argv[2])
minimum = yaml.safe_load(Path("configs/prereg.yaml").read_text())["gate_main_min"]["value"]
gates = {}
for seed in (0, 1):
    rows = [json.loads(line) for line in (logs / f"main-{seed:03d}" / "eval.jsonl").read_text().splitlines() if line.strip()]
    gates[f"main-{seed:03d}"] = rows[-1]["gate"]
passed = all(value >= minimum for value in gates.values())
if not passed:
    Path(f"out/{run}/GATE_FAILED.json").write_text(json.dumps({"gate_main_min": minimum, "gates": gates}, indent=2) + "\n")
print("pass" if passed else "fail")
EOF
)
  echo "== gate pilot verdict: $verdict"
  if [[ $verdict != pass ]]; then
    echo "== $RUN: the layout does not produce a model that follows the shortcut; stopping before the main models"
    exit 0
  fi
fi
exec bash scripts/slurm/e2e.sh
