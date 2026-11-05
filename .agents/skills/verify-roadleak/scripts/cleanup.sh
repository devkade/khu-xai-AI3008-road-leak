#!/usr/bin/env bash
# Removes the scratch state of one run and keeps the evidence. Usage: cleanup.sh <run-dir>
set -euo pipefail
run=${1:?usage: cleanup.sh <run-dir>}
[ -d "$run/evidence" ] || { echo "refusing, $run has no evidence directory (not a verify-roadleak run)"; exit 2; }
find "$run/evidence" -type d -name scratch -prune -exec rm -rf {} +
echo "scratch removed, evidence kept in $run/evidence"
