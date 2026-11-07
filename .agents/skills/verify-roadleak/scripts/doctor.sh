#!/usr/bin/env bash
# Read-only. Answers "is this checkout worth driving?" and never writes to the repository.
set -uo pipefail
root=$(git rev-parse --show-toplevel) || { echo "FAIL not inside a git checkout"; exit 2; }
cd "$root"
rc=0
fail() { echo "FAIL $*"; rc=1; }
echo "repo   $root"
echo "branch $(git branch --show-current)  head $(git rev-parse --short HEAD)"
[ -f pyproject.toml ] && grep -q 'name = "roadleak"' pyproject.toml || fail "not the roadleak repository"
[ -d src/roadleak ] || fail "src/roadleak is missing"
command -v uv >/dev/null || fail "uv is not installed"
py=$(uv run python -V 2>&1) && echo "python $py" || fail "uv run python failed: $py"
q=$(uv run python -c 'import importlib.metadata as m; print(m.version("quantus"))' 2>&1) && echo "quantus $q" || fail "quantus import failed"
[ "${q:-}" = "0.6.0" ] || fail "quantus must be 0.6.0 (docs/experiment.md 2), found '${q:-none}'"
uv run python -c 'import captum, torch, pyarrow, roadleak' >/dev/null 2>&1 && echo "imports ok (captum torch pyarrow roadleak)" || fail "an import failed, run: uv sync"
hp=$(git config core.hooksPath || true)
[ "$hp" = ".githooks" ] && echo "hooks  .githooks" || echo "WARN core.hooksPath is '$hp', expected .githooks (commits skip pre-commit)"
echo "tags   $(git tag | tr '\n' ' ')"
git tag | grep -qx "delta-lock" && echo "NOTE the delta-lock tag exists in this repository, drives still use a scratch repository only"
out_changes=$(git status --porcelain -- out/ 2>/dev/null)
[ -z "$out_changes" ] && echo "out/    clean" || fail "out/ has uncommitted changes, drives must not run against them: $out_changes"
echo "status $(git status --porcelain | wc -l | tr -d ' ') changed paths in the working tree (informational)"
[ $rc -eq 0 ] && echo "DOCTOR OK" || echo "DOCTOR FAILED"
exit $rc
