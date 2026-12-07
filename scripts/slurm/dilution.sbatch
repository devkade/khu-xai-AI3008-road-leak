#!/usr/bin/bash
#SBATCH -p batch_ce_ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH -t 06:00:00
#SBATCH -o /data/mouseku/xai-lane/wl/logs/%x-%j.out
# Dilution AUC of one run (reports/watermark-layout/scripts/dilution_auc.py): stored Step 5 maps for the main models,
# the four method maps of the negative-control models regenerated on CPU from the stored checkpoints (their archives hold
# only the control rankings). Nothing is trained and no GPU is used.
#
#   sbatch -J wl-dil-a01 --export=ALL,NAME=ext-alpha01,REPO=<wt-ext-alpha01>,MAPS=<out/ext-alpha01/maps>,OUTKEY=ext-alpha01,CKPT=<storage/ext-alpha01/checkpoints> scripts/slurm/dilution.sbatch
#   α 0.3 uses the t3-alpha03 run's worktree for REPO/MAPS and SRC=<worktree of exp/watermark-layout> when that worktree
#   predates `shortcut_mask`; CKPT=<models/ext-alpha03/checkpoints>.
set -uo pipefail
L=/data/mouseku/xai-lane/wl; PY=/data/mouseku/repos/khu-xai-AI3008-road-leak/.venv/bin/python
export MPLCONFIGDIR=$L/cache/mpl XDG_CACHE_HOME=$L/cache TMPDIR=$L/cache/tmp OMP_NUM_THREADS=1
: "${NAME:?}" "${REPO:?}" "${MAPS:?}" "${OUTKEY:?}" "${CKPT:?}"
mkdir -p $L/dilution
cd "$REPO" && PYTHONPATH=${SRC:-$REPO/src} $PY $L/repscripts/dilution_auc.py compute "$NAME" "$REPO" "$MAPS" $L/dilution/$OUTKEY.json --data-dir /data/mouseku/datasets/cifar10 --checkpoints "$CKPT"
echo "== dilution done $NAME"
