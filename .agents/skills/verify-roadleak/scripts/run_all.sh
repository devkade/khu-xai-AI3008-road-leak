#!/usr/bin/env bash
# Runs doctor and every drive, then removes scratch state and keeps the evidence.
# Usage: run_all.sh [drive ...]   drives: imputation scoring lock exposure attribution data gate train checks pilot pairs verdict invariants end_to_end (default all)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
cd "$root"
run="${VERIFY_ROADLEAK_OUT:-/tmp/verify-roadleak}/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$run/evidence"
"$here/doctor.sh" | tee "$run/evidence/doctor.txt" || { echo "doctor failed, nothing was driven"; exit 2; }
drives=("$@"); [ ${#drives[@]} -eq 0 ] && drives=(imputation scoring lock exposure attribution data gate train checks pilot pairs verdict invariants end_to_end)
rc=0
for d in "${drives[@]}"; do
  uv run python "$here/drive_$d.py" --out "$run/evidence/$d" 2>&1 | tee "$run/evidence/$d.log" || rc=1
done
"$here/cleanup.sh" "$run"
echo "RESULT $([ $rc -eq 0 ] && echo PASS || echo FAIL) evidence $run/evidence"
exit $rc
