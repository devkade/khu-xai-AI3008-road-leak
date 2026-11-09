#!/usr/bin/env bash
# Model-checks Step 7's crash and resume protocol, one property at a time, so a failing property never hides another.
# Usage: check.sh [--out DIR]   Needs Java 11+ (`java` on PATH or $JAVA). Downloads a pinned TLC jar once.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model="$here/../model"
out="${TMPDIR:-/tmp}/verify-step7-resume/$(date +%Y%m%d-%H%M%S)"
[ "${1:-}" = "--out" ] && out="$2"
mkdir -p "$out"

TLA_VERSION=v1.7.4
TLA_SHA256=936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88
jar="${TLA2TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/roadleak-tla/tla2tools-$TLA_VERSION.jar}"
if [ ! -f "$jar" ]; then
  mkdir -p "$(dirname "$jar")"
  curl -fsSL -o "$jar.part" "https://github.com/tlaplus/tlaplus/releases/download/$TLA_VERSION/tla2tools.jar" || { echo "ERROR could not download TLC"; exit 2; }
  mv "$jar.part" "$jar"
fi
have=$(shasum -a 256 "$jar" | cut -d' ' -f1)
[ -n "${TLA2TOOLS:-}" ] || [ "$have" = "$TLA_SHA256" ] || { echo "ERROR $jar sha256 $have is not the pinned $TLA_SHA256"; exit 2; }

java="${JAVA:-java}"
"$java" -version >/dev/null 2>&1 || { echo "ERROR no Java 11+: install one (brew install --cask temurin, or mise use java@21) or set JAVA"; exit 2; }

# property -> expected result. KNOWN means the current code breaks it (a finding); FIXED is printed if it starts passing.
props=("ManifestMeansComplete:pass" "ResumeNeverRefused:known")
cp "$model/Step7Resume.tla" "$out/"
rc=0
for entry in "${props[@]}"; do
  prop="${entry%%:*}"; want="${entry##*:}"
  cfg="$out/$prop.cfg"
  printf 'SPECIFICATION Spec\nCONSTANT N = 2\nINVARIANT TypeOK %s\n' "$prop" > "$cfg"
  (cd "$out" && "$java" -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers 1 -metadir "states-$prop" \
    -config "$prop.cfg" Step7Resume.tla > "tlc-$prop.out" 2>&1)
  if grep -q "Model checking completed. No error has been found" "$out/tlc-$prop.out"; then got=pass
  elif grep -q "is violated" "$out/tlc-$prop.out"; then got=fail
  else got=error; fi
  states=$(grep -oE '[0-9,]+ distinct states found' "$out/tlc-$prop.out" | head -1)
  case "$want/$got" in
    pass/pass)  echo "PASS  $prop ($states)";;
    known/fail) echo "KNOWN $prop is broken by the current code; counterexample in $out/tlc-$prop.out";;
    known/pass) echo "FIXED $prop now holds ($states); change it to :pass in check.sh and update SKILL.md"; rc=1;;
    */fail)     echo "FAIL  $prop; counterexample in $out/tlc-$prop.out"; rc=1;;
    *)          echo "ERROR $prop: TLC did not finish, see $out/tlc-$prop.out"; rc=2;;
  esac
done
echo "RESULT $([ $rc -eq 0 ] && echo OK || echo NOT-OK) evidence $out"
exit $rc
