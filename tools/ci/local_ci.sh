#!/usr/bin/env bash
# Local CI: the CI of record for this repository (no GitHub Actions; see CONTRIBUTING.md).
#
# Reproduces every job of .github/workflows/ci.yml on the local machine:
#   checks  chebyshev-only   python3 tools/ci/check_chebyshev_only.py
#           readme-sync      python3 tools/ci/check_readme_sync.py .
#   gcc     build-test g++-13      venv (tools/verification/requirements.txt), configure
#   clang   build-test clang++-18  (Ninja, RelWithDebInfo, -DSTDG_WERROR=ON,
#                                   -DPython3_EXECUTABLE=<venv>), build, ctest --timeout 600
# The workflow has no sanitizer job and no separate Python test job, so neither is run here.
#
# Usage: tools/ci/local_ci.sh [--legs checks,gcc,clang] [--keep-build]
#   --legs        comma-separated subset of legs (default: all)
#   --keep-build  keep the build directories (default: removed after a passing leg)
# Environment:
#   STDG_CI_JOBS        parallel build jobs (default 2)
#   STDG_CI_CACHE       cache directory for the venv and the SUNDIALS source
#                       (default ~/.cache/stdg-local-ci)
#   STDG_CI_FRESH_DEPS  1 = let FetchContent clone SUNDIALS itself (no source cache)
#   STDG_CI_BUILD_ROOT  where build directories and logs go
#                       (default ${TMPDIR:-/tmp}/stdg-local-ci-<sha12>)
# Run it from a clean checkout of the exact commit to be merged. Exit status is non-zero if
# any leg fails. The summary printed at the end is what gets posted on the pull request.
set -u -o pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

LEGS="checks,gcc,clang"
KEEP_BUILD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --legs) LEGS="$2"; shift 2 ;;
    --legs=*) LEGS="${1#--legs=}"; shift ;;
    --keep-build) KEEP_BUILD=1; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

JOBS=${STDG_CI_JOBS:-2}
CACHE=${STDG_CI_CACHE:-$HOME/.cache/stdg-local-ci}
SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)
# Outside the source tree, so the source checks never see build output.
BUILD_ROOT=${STDG_CI_BUILD_ROOT:-${TMPDIR:-/tmp}/stdg-local-ci-${SHA:0:12}}
LOGDIR=$BUILD_ROOT/logs
mkdir -p "$CACHE" "$LOGDIR"
export OMP_NUM_THREADS=1

DIRTY=""
if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then DIRTY=" (dirty working tree)"; fi

declare -a R_NAME R_STATUS R_TIME R_NOTE
FAIL=0
record() { R_NAME+=("$1"); R_STATUS+=("$2"); R_TIME+=("$3"); R_NOTE+=("$4"); [ "$2" = PASS ] || FAIL=1; }
want() { case ",$LEGS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
ver() { "$@" 2>/dev/null | head -n1 || echo "not found"; }

# step <leg> <log> <cmd...>: run a command, log to file, return its status.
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

run_build_leg() {
  local leg=$1 cxx=$2 cc=$3
  local name="build-test $cxx" log=$LOGDIR/$leg.log bdir=$BUILD_ROOT/$leg
  : >"$log"; rm -rf "$bdir"
  local t0=$SECONDS note=""
  if ! command -v "$cxx" >/dev/null; then record "$name" FAIL 0 "$cxx not found"; return; fi
  if ! step "$log" setup_venv; then record "$name" FAIL $((SECONDS-t0)) "venv setup failed"; return; fi
  if ! step "$log" setup_sundials; then record "$name" FAIL $((SECONDS-t0)) "SUNDIALS clone failed"; return; fi
  if ! step "$log" cmake -S . -B "$bdir" -G Ninja -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_C_COMPILER="$cc" \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSTDG_WERROR=ON -DPython3_EXECUTABLE="$VENV/bin/python" \
        "${SUNDIALS_ARGS[@]}"; then
    record "$name" FAIL $((SECONDS-t0)) "configure failed"; return
  fi
  if ! step "$log" cmake --build "$bdir" --parallel "$JOBS"; then
    record "$name" FAIL $((SECONDS-t0)) "build failed: $(grep -m1 -E 'error:' "$log" | cut -c1-100)"; return
  fi
  step "$log" ctest --test-dir "$bdir" --output-on-failure --timeout 600
  local rc=$?
  note=$(grep -E 'tests passed|tests failed' "$log" | tail -n1 | sed 's/^ *//')
  if [ $rc -eq 0 ]; then
    record "$name" PASS $((SECONDS-t0)) "$note"
    [ "$KEEP_BUILD" = 1 ] || rm -rf "$bdir"
  else
    local failed; failed=$(sed -n '/The following tests FAILED/,$p' "$log" | grep -E '^\s+[0-9]+ - ' | awk '{print $3}' | tr '\n' ' ')
    record "$name" FAIL $((SECONDS-t0)) "$note; failed: $failed"
  fi
}

if want gcc; then run_build_leg gcc g++-13 gcc-13; echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"; fi
if want clang; then run_build_leg clang clang++-18 clang-18; echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"; fi

ALL_LEGS="checks gcc clang"; SKIPPED=""
for l in $ALL_LEGS; do want "$l" || SKIPPED="$SKIPPED $l"; done

{
  echo
  echo "### Local CI (tools/ci/local_ci.sh)"
  echo
  echo "- Commit: \`$SHA\`$DIRTY"
  echo "- Host: $(uname -srm), $(getconf _NPROCESSORS_ONLN) CPUs, jobs=$JOBS, OMP_NUM_THREADS=$OMP_NUM_THREADS"
  echo "- Tools: $(ver g++-13 --version) | $(ver clang++-18 --version) | $(ver cmake --version) | ninja $(ver ninja --version) | $(ver python3 --version)"
  [ -n "$SKIPPED" ] && echo "- Legs not run:$SKIPPED"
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
