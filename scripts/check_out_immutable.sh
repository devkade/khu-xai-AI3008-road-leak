#!/usr/bin/env bash
# 커밋된 out/ 결과는 고치지 않고 새 run으로 낸다 (AGENTS.md). 수정/삭제/이름변경을 막는다.
# 사용: check_out_immutable.sh --cached   (pre-commit)
#       check_out_immutable.sh <base-ref>  (CI: base...HEAD)
set -euo pipefail
if [ "${1:---cached}" = "--cached" ]; then
  git rev-parse --verify -q HEAD >/dev/null || exit 0
  changes=$(git diff --cached --name-status --diff-filter=MDRT HEAD -- out/ || true)
else
  changes=$(git diff --name-status --diff-filter=MDRT "$1"...HEAD -- out/ || true)
fi
if [ -n "$changes" ]; then
  echo "out/의 커밋된 파일은 고치지 않습니다. 새 run 디렉터리로 다시 내세요:" >&2
  echo "$changes" >&2
  exit 1
fi
