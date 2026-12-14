#!/bin/bash
# Grad-CAM 심층 검증(채점 + 통계 분석 + 그림 4종 + README 자동 생성) Moana Slurm 스크립트.
#
# 사용 예시 (Moana 로그인 노드에서):
#   sbatch --account=ugrad_advisor_x --partition=batch_ugrad_advisor_x \
#     scripts/slurm/gradcam_variants.sbatch
#
# 기본값은 /data/woghd813/roadleak-ext-alpha02/checkpoints (α=0.2, main 12모델 + neg 4모델)이며,
# 환경변수 ALPHA, CHECKPOINTS, RAW_OUT, REPORT_DIR, DATA_DIR, PY로 덮어쓸 수 있습니다.
#
#SBATCH --job-name=gc-variants
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/gc-variants-%j.out

set -euo pipefail

if [[ ! -d src/roadleak ]]; then
  echo "저장소 루트에서 실행하세요 (현재: $PWD)" >&2
  exit 2
fi

PY=${PY:-/data/woghd813/roadleak-cu126-test/.venv/bin/python}
ALPHA=${ALPHA:-0.2}
DATA_DIR=${DATA_DIR:-/data/woghd813/datasets/cifar10}
CHECKPOINTS=${CHECKPOINTS:-/data/woghd813/roadleak-ext-alpha02/checkpoints}
RAW_OUT=${RAW_OUT:-/data/woghd813/roadleak-gradcam-variants/alpha02}
REPORT_DIR=${REPORT_DIR:-reports/gradcam-variants}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}

mkdir -p logs/slurm "$RAW_OUT" "$REPORT_DIR"
export PYTHONUNBUFFERED=1

echo "== gradcam-variants | job ${SLURM_JOB_ID:-none} on $(hostname) | cpus $(nproc) | $(date -Is)"
"$PY" - <<'EOF'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("CUDA GPU를 찾을 수 없습니다.")
print(f"== torch {torch.__version__} (cuda {torch.version.cuda}) | {torch.cuda.get_device_name(0)}", flush=True)
EOF

echo "== 1) 채점 시작 (11 rankings × main 12 + neg 4 models, α=${ALPHA}) | $(date -Is)"
"$PY" -u scripts/gradcam_variants_score.py \
  --alpha "$ALPHA" \
  --data-dir "$DATA_DIR" \
  --checkpoints "$CHECKPOINTS" \
  --out-dir "$RAW_OUT" \
  --device cuda \
  --workers "$WORKERS" \
  --allow-weights-only

echo "== 2) 통계 분석·그림·README 생성 | $(date -Is)"
"$PY" -u scripts/gradcam_variants_analyze.py \
  --raw-dir "$RAW_OUT" \
  --report-dir "$REPORT_DIR" \
  --n-boot 5000

echo "== 완료 | $(date -Is)"
