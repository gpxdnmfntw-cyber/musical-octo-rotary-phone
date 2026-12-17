#!/usr/bin/env bash
# Local CI: the CI of record for this repository (D37, ADR 0037; no GitHub Actions).
#
# Legs (the jobs of .github/workflows/ci.yml, including the sanitizer leg of ADR 0037 §2):
#   checks  chebyshev-only   python3 tools/ci/check_chebyshev_only.py
#           readme-sync      python3 tools/ci/check_readme_sync.py .
#   gcc     build-test g++-13      venv (tools/verification/requirements.txt), configure
#   clang   build-test clang++-18  (Ninja, RelWithDebInfo, -DSTDG_WERROR=ON,
#                                   -DPython3_EXECUTABLE=<venv>), build, full ctest
#   asan    sanitizer g++-13       Debug, -fsanitize=address,undefined
#                                  -fno-sanitize-recover=all, -DSTDG_WERROR=ON, full ctest
# Python tests registered with CTest run inside the build legs with the venv interpreter.
#
# Usage: tools/ci/local_ci.sh [options]
#   --legs LIST          comma-separated subset of checks,gcc,clang,asan (default: all)
#   --skip-reason TEXT   reason stated for every leg not run (default: "not requested")
#   --pr-head SHA        head of the pull request being verified (stated in the evidence)
#   --integration REF    integration branch tip contained in the verified commit
#                        (default: origin/claude/serene-cray-nyaihk)
#   --ran-by TEXT        who ran it: author, reviewer or lead (default: git user.name)
#   --keep-build         keep the build directories (default: removed after a passing leg)
# Environment:
#   STDG_CI_JOBS            parallel build jobs (default 2)
#   STDG_CI_TIMEOUT         ctest per-test timeout in s for gcc/clang (default 600)
#   STDG_CI_ASAN_TIMEOUT    ctest per-test timeout in s for asan (default 1800)
#   STDG_CI_CACHE           cache for the venv and the SUNDIALS source (~/.cache/stdg-local-ci)
#   STDG_CI_FRESH_DEPS      1 = let FetchContent clone SUNDIALS itself (no source cache)
#   STDG_CI_BUILD_ROOT      build directories and logs (default ${TMPDIR:-/tmp}/stdg-local-ci-<sha12>)
# Run it on a clean checkout of the exact merge result (ADR 0037 §3). The summary printed at
# the end is the evidence of ADR 0037 §4 and is posted unedited on the pull request. Exit
# status is non-zero if any leg fails, the working tree is dirty, or the integration tip is
# not contained in the verified commit.
set -u -o pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

ALL_LEGS="checks gcc clang asan"
LEGS="checks,gcc,clang,asan"
SKIP_REASON="not requested"
PR_HEAD=""
INT_REF=""
RAN_BY=""
KEEP_BUILD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --legs) LEGS="$2"; shift 2 ;;
    --legs=*) LEGS="${1#--legs=}"; shift ;;
    --skip-reason) SKIP_REASON="$2"; shift 2 ;;
    --pr-head) PR_HEAD="$2"; shift 2 ;;
    --integration) INT_REF="$2"; shift 2 ;;
    --ran-by) RAN_BY="$2"; shift 2 ;;
    --keep-build) KEEP_BUILD=1; shift ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
for l in ${LEGS//,/ }; do
  case " $ALL_LEGS " in *" $l "*) ;; *) echo "unknown leg: $l" >&2; exit 2 ;; esac
done

JOBS=${STDG_CI_JOBS:-2}
TIMEOUT=${STDG_CI_TIMEOUT:-600}
ASAN_TIMEOUT=${STDG_CI_ASAN_TIMEOUT:-1800}
CACHE=${STDG_CI_CACHE:-$HOME/.cache/stdg-local-ci}
export OMP_NUM_THREADS=1

SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)
# Outside the source tree, so the source checks never see build output.
BUILD_ROOT=${STDG_CI_BUILD_ROOT:-${TMPDIR:-/tmp}/stdg-local-ci-${SHA:0:12}}
LOGDIR=$BUILD_ROOT/logs
mkdir -p "$CACHE" "$LOGDIR"

FAIL=0
DIRTY=""
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then DIRTY=" (DIRTY working tree: not evidence)"; FAIL=1; fi

[ -n "$RAN_BY" ] || RAN_BY=$(git config user.name 2>/dev/null || echo unknown)
if [ -n "$PR_HEAD" ]; then PR_HEAD=$(git rev-parse -q --verify "$PR_HEAD^{commit}" 2>/dev/null || echo "$PR_HEAD (not found)"); fi
if [ -z "$INT_REF" ] && git rev-parse -q --verify origin/claude/serene-cray-nyaihk >/dev/null; then
  INT_REF=origin/claude/serene-cray-nyaihk
fi
INT_TIP="n/a"; INT_NOTE=""
if [ -n "$INT_REF" ]; then
  INT_TIP=$(git rev-parse -q --verify "$INT_REF^{commit}" 2>/dev/null || echo "")
  if [ -z "$INT_TIP" ]; then INT_TIP="$INT_REF (not found)"
  elif git merge-base --is-ancestor "$INT_TIP" HEAD; then INT_NOTE=" (contained in the verified commit)"
  else INT_NOTE=" (NOT contained in the verified commit: not the exact merge result)"; FAIL=1; fi
fi

declare -a R_NAME R_STATUS R_TIME R_NOTE
declare -a SPECIAL   # expected-failure / skipped / disabled tests, one line each
record() { R_NAME+=("$1"); R_STATUS+=("$2"); R_TIME+=("$3"); R_NOTE+=("$4"); [ "$2" = PASS ] || FAIL=1; }
want() { case ",$LEGS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
ver() { "$@" 2>/dev/null | head -n1 || echo "not found"; }

# step <log> <cmd...>: run a command (or shell function) with output appended to the log.
step() { local log=$1; shift; echo "+ $*" >>"$log"; "$@" >>"$log" 2>&1; }

if want checks; then
  for chk in "chebyshev-only:tools/ci/check_chebyshev_only.py" "readme-sync:tools/ci/check_readme_sync.py ."; do
    name=${chk%%:*}; cmd=${chk#*:}; log=$LOGDIR/$name.log; : >"$log"
    t0=$SECONDS
    # shellcheck disable=SC2086
    if step "$log" python3 $cmd; then record "$name" PASS $((SECONDS-t0)) ""
    else record "$name" FAIL $((SECONDS-t0)) "$(tail -n 3 "$log" | tr '\n' ' ' | cut -c1-120)"; fi
    echo "[local-ci] $name: ${R_STATUS[-1]}"
  done
fi

VENV=""
setup_venv() {
  local req=tools/verification/requirements.txt
  [ -f "$req" ] || { echo "missing $req"; return 1; }
  local key; key=$( (python3 --version; cat "$req") | sha256sum | cut -c1-16)
  VENV=$CACHE/venv-$key
  if [ ! -x "$VENV/bin/python" ]; then
    rm -rf "$VENV"
    python3 -m venv "$VENV" && "$VENV/bin/pip" install -q -r "$req" || { rm -rf "$VENV"; return 1; }
  fi
}

SUNDIALS_ARGS=()
setup_sundials() {
  [ "${STDG_CI_FRESH_DEPS:-0}" = 1 ] && return 0
  [ -f cmake/Sundials.cmake ] || return 0
  local tag url
  tag=$(sed -n 's/^set(STDG_SUNDIALS_TAG "\([^"]*\)".*/\1/p' cmake/Sundials.cmake | head -n1)
  url=$(sed -n 's/^ *GIT_REPOSITORY \(.*\)$/\1/p' cmake/Sundials.cmake | head -n1)
  [ -n "$tag" ] && [ -n "$url" ] || return 0
  local src=$CACHE/sundials-$tag
  if [ ! -d "$src/.git" ]; then
    rm -rf "$src"
    git clone -q --depth 1 --branch "$tag" "$url" "$src" || { rm -rf "$src"; return 1; }
  fi
  # The pinned-commit verification in cmake/Sundials.cmake still runs on this checkout.
  SUNDIALS_ARGS=("-DFETCHCONTENT_SOURCE_DIR_SUNDIALS=$src")
}

# Tests with WILL_FAIL (expected failure) or DISABLED set, from ctest's JSON model.
list_marked_tests() {
  local bdir=$1 leg=$2
  ctest --test-dir "$bdir" --show-only=json-v1 2>/dev/null | python3 -c '
import json, sys
leg = sys.argv[1]
try:
    model = json.load(sys.stdin)
except Exception:
    sys.exit(0)
on = (True, 1, "1", "ON", "TRUE", "on", "true")
for t in model.get("tests", []):
    props = {p["name"]: p["value"] for p in t.get("properties", [])}
    if props.get("WILL_FAIL") in on:
        print(f"{leg}: expected failure (WILL_FAIL): {t['name']}")
    if props.get("DISABLED") in on:
        print(f"{leg}: disabled: {t['name']}")
' "$leg"
}

run_build_leg() {
  local leg=$1 cxx=$2 cc=$3 btype=$4 tmo=$5; shift 5
  local name log=$LOGDIR/$leg.log bdir=$BUILD_ROOT/$leg
  case $leg in asan) name="sanitizer $cxx" ;; *) name="build-test $cxx" ;; esac
  : >"$log"; rm -rf "$bdir"
  local t0=$SECONDS note=""
  if ! command -v "$cxx" >/dev/null; then record "$name" FAIL 0 "$cxx not found"; return; fi
  if ! step "$log" setup_venv; then record "$name" FAIL $((SECONDS-t0)) "venv setup failed"; return; fi
  if ! step "$log" setup_sundials; then record "$name" FAIL $((SECONDS-t0)) "SUNDIALS clone failed"; return; fi
  if ! step "$log" cmake -S . -B "$bdir" -G Ninja -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_C_COMPILER="$cc" \
        -DCMAKE_BUILD_TYPE="$btype" -DSTDG_WERROR=ON -DPython3_EXECUTABLE="$VENV/bin/python" \
        "${SUNDIALS_ARGS[@]}" "$@"; then
    record "$name" FAIL $((SECONDS-t0)) "configure failed"; return
  fi
  if ! step "$log" cmake --build "$bdir" --parallel "$JOBS"; then
    record "$name" FAIL $((SECONDS-t0)) "build failed: $(grep -m1 -E 'error:' "$log" | cut -c1-100)"; return
  fi
  step "$log" ctest --test-dir "$bdir" --output-on-failure --timeout "$tmo"
  local rc=$?
  note=$(grep -E 'tests passed|tests failed' "$log" | tail -n1 | sed 's/^ *//')
  local l
  while IFS= read -r l; do [ -n "$l" ] && SPECIAL+=("$l"); done < <(list_marked_tests "$bdir" "$leg")
  while IFS= read -r l; do [ -n "$l" ] && SPECIAL+=("$leg: skipped or not run: $l"); done \
    < <(grep -E '\*\*\*Skipped|\*\*\*Not Run' "$log" | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //; s/ \.+.*$//' | sort -u)
  if [ $rc -eq 0 ]; then
    record "$name" PASS $((SECONDS-t0)) "$note"
    [ "$KEEP_BUILD" = 1 ] || rm -rf "$bdir"
  else
    local failed; failed=$(sed -n '/The following tests FAILED/,$p' "$log" | grep -E '^\s+[0-9]+ - ' | awk '{print $3}' | tr '\n' ' ')
    record "$name" FAIL $((SECONDS-t0)) "$note; failed: $failed"
  fi
}

if want gcc; then run_build_leg gcc g++-13 gcc-13 RelWithDebInfo "$TIMEOUT"; echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"; fi
if want clang; then run_build_leg clang clang++-18 clang-18 RelWithDebInfo "$TIMEOUT"; echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"; fi
SAN="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
if want asan; then
  export ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=1:abort_on_error=1}
  export UBSAN_OPTIONS=${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}
  run_build_leg asan g++-13 gcc-13 Debug "$ASAN_TIMEOUT" \
    "-DCMAKE_CXX_FLAGS=$SAN" "-DCMAKE_EXE_LINKER_FLAGS=$SAN"
  echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"
fi

NOT_RUN=""
for l in $ALL_LEGS; do want "$l" || NOT_RUN="$NOT_RUN $l"; done

{
  echo
  echo "### Local CI (tools/ci/local_ci.sh, D37)"
  echo
  echo "- Verified commit: \`$SHA\`$DIRTY"
  if [ -n "$PR_HEAD" ]; then echo "- PR head: \`$PR_HEAD\`"; else echo "- PR head: n/a (not given)"; fi
  echo "- Integration tip: \`$INT_TIP\`$INT_NOTE"
  echo "- Host: $(uname -srm), $( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || echo unknown OS), $(getconf _NPROCESSORS_ONLN) CPUs"
  echo "- Tools: $(ver g++-13 --version) | $(ver clang++-18 --version) | $(ver cmake --version) | ninja $(ver ninja --version) | $(ver python3 --version)"
  echo "- Options: jobs=$JOBS, OMP_NUM_THREADS=$OMP_NUM_THREADS, ctest timeout ${TIMEOUT}s (gcc, clang) and ${ASAN_TIMEOUT}s (asan: Debug, $SAN)"
  echo "- Ran by: $RAN_BY"
  if [ -n "$NOT_RUN" ]; then
    for l in $NOT_RUN; do echo "- Leg not run: $l ($SKIP_REASON)"; done
  else
    echo "- Legs not run: none"
  fi
  if [ ${#SPECIAL[@]} -gt 0 ]; then
    for s in "${SPECIAL[@]}"; do echo "- Expected-failure, skipped or disabled test: $s"; done
  elif want gcc || want clang || want asan; then
    echo "- Expected-failure, skipped or disabled tests: none"
  else
    echo "- Expected-failure, skipped or disabled tests: n/a (no build leg run)"
  fi
  echo
  echo "| Leg | Result | Time (s) | Notes |"
  echo "|---|---|---|---|"
  for i in "${!R_NAME[@]}"; do
    echo "| ${R_NAME[$i]} | ${R_STATUS[$i]} | ${R_TIME[$i]} | ${R_NOTE[$i]} |"
  done
  echo
  if [ $FAIL -eq 0 ]; then echo "**Overall: PASS**"; else echo "**Overall: FAIL** (logs: $LOGDIR)"; fi
} | tee "$LOGDIR/summary.md"

exit $FAIL
