#!/usr/bin/env bash
# Local CI: the CI of record for this repository (no GitHub Actions; PLAN.md D37, ADR 0037).
# Tiers, legs and the merge train are defined by D42 (ADR 0042).
#
# Legs:
#   checks  chebyshev-only   python3 tools/ci/check_chebyshev_only.py
#           readme-sync      python3 tools/ci/check_readme_sync.py .
#           decision-index   python3 tools/ci/gen_decision_index.py --check
#                            (fast tier: record headers only; the steward regenerates the index)
#   gcc     g++-13,     RelWithDebInfo, -DSTDG_WERROR=ON, full build, ctest
#   clang   clang++-18, same configuration
#   san     clang++-18, Debug, -fsanitize=address,undefined -fno-sanitize-recover=all, ctest
# Tiers (--tier):
#   checks  the checks leg. Enough for a pull request that changes Markdown only.
#   fast    checks + gcc, ctest without the tests labelled `slow`. For iteration by authors and
#           reviewers. NOT evidence for a merge.
#   merge   checks + gcc + clang + san, all tests. Evidence for a merge when run on the train
#           commit (default tier).
#
# Usage: tools/ci/local_ci.sh [--tier T] [--legs a,b] [--labels x,y] [--base SHA] [--keep-build]
#   --legs    run only these legs of the tier (the legs of one train commit may be run by
#             different sessions, e.g. "--legs checks,gcc" and "--legs clang,san")
#   --labels  ctest labels to run (a test's labels are its tests/<dir> name plus any LABELS);
#             fast tier only
#   --base    merge tier: the verified integration tip the train was built on. Tests labelled
#             `slow` whose inputs did not change since SHA are skipped (tools/ci/slow_tests.py)
#             and named in the summary. Without --base every test runs.
#   --keep-build  keep the build directories (default: removed after a passing leg)
# Environment:
#   STDG_CI_JOBS        parallel build jobs (default 2)
#   STDG_CI_TEST_JOBS   parallel ctest jobs (default STDG_CI_JOBS)
#   STDG_CI_CCACHE      0 = do not use ccache even if it is installed
#   STDG_CI_CACHE       cache directory: venv, SUNDIALS source, ccache
#                       (default ~/.cache/stdg-local-ci)
#   STDG_CI_FRESH_DEPS  1 = let FetchContent clone SUNDIALS itself (no source cache)
#   STDG_CI_BUILD_ROOT  where build directories and logs go
#                       (default ${TMPDIR:-/tmp}/stdg-local-ci-<sha12>)
# Run it from a clean checkout of the exact commit to be verified. Exit status is non-zero if
# any leg fails. The summary printed at the end is posted, unedited, on the pull request.
set -u -o pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

TIER=merge
LEGS=""
LABELS=""
BASE=""
KEEP_BUILD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --tier=*) TIER="${1#--tier=}"; shift ;;
    --legs) LEGS="$2"; shift 2 ;;
    --legs=*) LEGS="${1#--legs=}"; shift ;;
    --labels) LABELS="$2"; shift 2 ;;
    --labels=*) LABELS="${1#--labels=}"; shift ;;
    --base) BASE="$2"; shift 2 ;;
    --base=*) BASE="${1#--base=}"; shift ;;
    --keep-build) KEEP_BUILD=1; shift ;;
    -h|--help) sed -n '2,41p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$TIER" in
  checks) TIER_LEGS="checks" ;;
  fast) TIER_LEGS="checks,gcc" ;;
  merge) TIER_LEGS="checks,gcc,clang,san" ;;
  *) echo "unknown tier: $TIER (checks, fast, merge)" >&2; exit 2 ;;
esac
[ -n "$LEGS" ] || LEGS=$TIER_LEGS
for l in ${LEGS//,/ }; do
  case ",$TIER_LEGS," in *",$l,"*) ;; *) echo "leg '$l' is not part of tier '$TIER' ($TIER_LEGS)" >&2; exit 2 ;; esac
done
if [ -n "$LABELS" ] && [ "$TIER" != fast ]; then echo "--labels is for the fast tier only" >&2; exit 2; fi
if [ -n "$BASE" ]; then
  [ "$TIER" = merge ] || { echo "--base is for the merge tier only" >&2; exit 2; }
  BASE=$(git rev-parse --verify -q "$BASE^{commit}") || { echo "--base: not a commit" >&2; exit 2; }
fi

JOBS=${STDG_CI_JOBS:-2}
TEST_JOBS=${STDG_CI_TEST_JOBS:-$JOBS}
CACHE=${STDG_CI_CACHE:-$HOME/.cache/stdg-local-ci}
SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)
# Outside the source tree, so the source checks never see build output.
BUILD_ROOT=${STDG_CI_BUILD_ROOT:-${TMPDIR:-/tmp}/stdg-local-ci-${SHA:0:12}}
LOGDIR=$BUILD_ROOT/logs
mkdir -p "$CACHE" "$LOGDIR"
export OMP_NUM_THREADS=1

DIRTY=""
if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then DIRTY=" (dirty working tree: not evidence)"; fi

# ccache: a hit returns the object of an identical preprocessed source, compiler and flags.
# It cannot change what passes; whether it was used is stated in the summary.
LAUNCHER=()
CCACHE_NOTE="not used"
if [ "${STDG_CI_CCACHE:-1}" != 0 ] && command -v ccache >/dev/null; then
  export CCACHE_DIR=${CCACHE_DIR:-$CACHE/ccache}
  export CCACHE_BASEDIR=$ROOT CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=${CCACHE_MAXSIZE:-5G}
  LAUNCHER=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
  CCACHE_NOTE="$(ccache --version | head -n1)"
fi

declare -a R_NAME R_STATUS R_TIME R_NOTE
FAIL=0
SPECIAL=""   # expected-failure, disabled, skipped tests (D37 §4 item 4)
record() { R_NAME+=("$1"); R_STATUS+=("$2"); R_TIME+=("$3"); R_NOTE+=("$4"); [ "$2" = PASS ] || FAIL=1; }
want() { case ",$LEGS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
ver() { "$@" 2>/dev/null | head -n1 || echo "not found"; }

# step <log> <cmd...>: run a command, log to file, return its status.
step() { local log=$1; shift; echo "+ $*" >>"$log"; "$@" >>"$log" 2>&1; }

if want checks; then
  IDX="tools/ci/gen_decision_index.py --check"
  [ "$TIER" = merge ] || IDX="$IDX --records-only"
  for chk in "chebyshev-only:tools/ci/check_chebyshev_only.py" "readme-sync:tools/ci/check_readme_sync.py ." "decision-index:$IDX"; do
    name=${chk%%:*}; cmd=${chk#*:}; log=$LOGDIR/$name.log; : >"$log"
    t0=$SECONDS
    # shellcheck disable=SC2086
    if step "$log" python3 $cmd; then record "$name" PASS $((SECONDS-t0)) ""
    else record "$name" FAIL $((SECONDS-t0)) "$(tail -n 3 "$log" | tr '\n' ' ' | cut -c1-160)"; fi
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

# run_build_leg <leg> <c++> <cc> <build type> <timeout> [extra cmake args...]
run_build_leg() {
  local leg=$1 cxx=$2 cc=$3 btype=$4 timeout=$5; shift 5
  local name="$leg: $cxx $btype" log=$LOGDIR/$leg.log bdir=$BUILD_ROOT/$leg
  : >"$log"; rm -rf "$bdir"
  local t0=$SECONDS note="" tb tt
  if ! command -v "$cxx" >/dev/null; then record "$name" FAIL 0 "$cxx not found"; return; fi
  if ! step "$log" setup_venv; then record "$name" FAIL $((SECONDS-t0)) "venv setup failed"; return; fi
  if ! step "$log" setup_sundials; then record "$name" FAIL $((SECONDS-t0)) "SUNDIALS clone failed"; return; fi
  if ! step "$log" cmake -S . -B "$bdir" -G Ninja -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_C_COMPILER="$cc" \
        -DCMAKE_BUILD_TYPE="$btype" -DSTDG_WERROR=ON -DPython3_EXECUTABLE="$VENV/bin/python" \
        "${LAUNCHER[@]}" "${SUNDIALS_ARGS[@]}" "$@"; then
    record "$name" FAIL $((SECONDS-t0)) "configure failed"; return
  fi
  if ! step "$log" cmake --build "$bdir" --parallel "$JOBS"; then
    record "$name" FAIL $((SECONDS-t0)) "build failed: $(grep -m1 -E 'error:' "$log" | cut -c1-100)"; return
  fi
  tb=$((SECONDS-t0))

  # Test selection.
  local sel=() skipped=""
  if [ "$TIER" = fast ]; then
    sel+=(-LE '^slow$')
    [ -z "$LABELS" ] || sel+=(-L "^(${LABELS//,/|})\$")
    skipped=$(python3 - "$bdir" <<'PY'
import json, subprocess, sys
ts = json.loads(subprocess.run(["ctest", "--test-dir", sys.argv[1], "--show-only=json-v1"], capture_output=True, text=True).stdout)["tests"]
print(" ".join(t["name"] for t in ts if "slow" in next((p["value"] for p in t.get("properties", []) if p["name"] == "LABELS"), [])))
PY
)
    [ -z "$skipped" ] || SPECIAL="$SPECIAL; $leg: slow tests not run in the fast tier: $skipped"
  elif [ -n "$BASE" ]; then
    python3 tools/ci/slow_tests.py "$bdir" "$BASE" . >"$LOGDIR/$leg.slow" 2>>"$log" || true
    cat "$LOGDIR/$leg.slow" >>"$log"
    skipped=$(awk '$1=="SKIP"{print $2}' "$LOGDIR/$leg.slow" | tr '\n' ' ')
    if [ -n "${skipped// /}" ]; then
      sel+=(-E "^($(echo $skipped | tr ' ' '|'))\$")
      SPECIAL="$SPECIAL; $leg: slow tests skipped, inputs unchanged since ${BASE:0:12}: $skipped"
    fi
  fi
  # Expected-failure and disabled tests are named in the summary (ADR 0037 §4, ADR 0040 §2).
  local marked
  marked=$(python3 - "$bdir" <<'PY'
import json, subprocess, sys
ts = json.loads(subprocess.run(["ctest", "--test-dir", sys.argv[1], "--show-only=json-v1"], capture_output=True, text=True).stdout)["tests"]
out = []
for t in ts:
    p = {q["name"]: q["value"] for q in t.get("properties", [])}
    if p.get("WILL_FAIL"): out.append(t["name"] + " (expected failure)")
    if p.get("DISABLED"): out.append(t["name"] + " (disabled)")
print(", ".join(out))
PY
)
  [ -z "$marked" ] || case "$SPECIAL" in *"$marked"*) ;; *) SPECIAL="$SPECIAL; $marked" ;; esac

  step "$log" ctest --test-dir "$bdir" --output-on-failure --timeout "$timeout" -j "$TEST_JOBS" "${sel[@]}"
  local rc=$?
  tt=$((SECONDS-t0-tb))
  note=$(grep -E 'tests passed|tests failed' "$log" | tail -n1 | sed 's/^ *//')
  local nr; nr=$(grep -cE '\*\*\*Not Run|\*\*\*Skipped' "$log" || true)
  [ "$nr" = 0 ] || SPECIAL="$SPECIAL; $leg: $nr tests not run or skipped by ctest (see log)"
  note="$note; build ${tb} s, ctest ${tt} s"
  if [ $rc -eq 0 ]; then
    record "$name" PASS $((SECONDS-t0)) "$note"
    [ "$KEEP_BUILD" = 1 ] || rm -rf "$bdir"
  else
    local failed; failed=$(sed -n '/The following tests FAILED/,$p' "$log" | grep -E '^\s+[0-9]+ - ' | awk '{print $3}' | tr '\n' ' ')
    record "$name" FAIL $((SECONDS-t0)) "$note; failed: $failed"
  fi
}

SAN_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
if want gcc; then run_build_leg gcc g++-13 gcc-13 RelWithDebInfo 600; echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"; fi
if want clang; then run_build_leg clang clang++-18 clang-18 RelWithDebInfo 600; echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"; fi
if want san; then
  export ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=1} UBSAN_OPTIONS=${UBSAN_OPTIONS:-print_stacktrace=1}
  run_build_leg san clang++-18 clang-18 Debug 3600 "-DCMAKE_CXX_FLAGS=$SAN_FLAGS" "-DCMAKE_C_FLAGS=$SAN_FLAGS" \
    "-DCMAKE_EXE_LINKER_FLAGS=$SAN_FLAGS"
  echo "[local-ci] ${R_NAME[-1]}: ${R_STATUS[-1]}"
fi

NOTRUN=""
for l in checks gcc clang san; do want "$l" || NOTRUN="$NOTRUN $l"; done
PARENTS=$(git rev-list --parents -n1 HEAD 2>/dev/null | cut -d' ' -f2- || true)

{
  echo
  echo "### Local CI (tools/ci/local_ci.sh), tier \`$TIER\`"
  echo
  echo "- Verified commit: \`$SHA\`$DIRTY"
  echo "- Parents: \`${PARENTS:-none}\`${BASE:+; train base (previous verified integration tip): \`$BASE\`}"
  echo "- Host: $(uname -srm), $(getconf _NPROCESSORS_ONLN) CPUs, build jobs=$JOBS, ctest jobs=$TEST_JOBS, OMP_NUM_THREADS=$OMP_NUM_THREADS, load $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)"
  echo "- Tools: $(ver g++-13 --version) | $(ver clang++-18 --version) | $(ver cmake --version) | ninja $(ver ninja --version) | $(ver python3 --version) | ccache: $CCACHE_NOTE"
  [ -n "$NOTRUN" ] && echo "- Legs not run here:$NOTRUN"
  [ "$TIER" = merge ] || echo "- Tier \`$TIER\` is not evidence for a merge (ADR 0042 §2)."
  [ -n "$LABELS" ] && echo "- ctest labels: $LABELS"
  SPECIAL=${SPECIAL#; }
  echo "- Expected-failure, disabled, skipped tests: ${SPECIAL:-none}"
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
