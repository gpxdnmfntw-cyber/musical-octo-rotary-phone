#!/usr/bin/env bash
# Merge train (PLAN.md D42, ADR 0042 §4). Run by the merge steward only.
#
# A train is ONE commit: the integration tip with every ready pull request merged into it.
# That commit is verified once (local_ci.sh --tier merge) and the integration branch is then
# fast-forwarded to exactly that commit, so the verified tree and the merged tree are the same
# object (ADR 0037 §3). GitHub marks the pull requests of the train as merged by itself.
#
# Usage:
#   tools/ci/train.sh build <pr>...     build the train from pull-request numbers, in the order given
#   tools/ci/train.sh land <train-sha>  fast-forward the integration branch to a verified train
# Environment:
#   STDG_REMOTE       git remote (default origin)
#   STDG_INTEGRATION  integration branch (default claude/serene-cray-nyaihk)
# build: starts from the remote integration tip in a detached HEAD of the current clean checkout,
#   merges refs/pull/<n>/head one by one, leaves out every pull request that conflicts (and says
#   so), regenerates the decision index, pushes the result as claude/train-<base12>-<n> and prints the
#   base and train hashes. Nothing is changed on the integration branch.
# land: refuses unless the remote integration tip is still the train's base (an ancestor reached
#   by first parents), then moves the branch with a plain (fast-forward only) push.
set -eu -o pipefail
REMOTE=${STDG_REMOTE:-origin}
INTEG=${STDG_INTEGRATION:-claude/serene-cray-nyaihk}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
cmd=${1:-}; shift || true

case "$cmd" in
  build)
    [ $# -gt 0 ] || { echo "usage: train.sh build <pr>..." >&2; exit 2; }
    [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "working tree is not clean" >&2; exit 2; }
    git fetch -q "$REMOTE" "$INTEG"
    BASE=$(git rev-parse FETCH_HEAD)
    git checkout -q --detach "$BASE"
    IN=""; OUT=""
    for n in "$@"; do
      git fetch -q "$REMOTE" "refs/pull/$n/head"
      H=$(git rev-parse FETCH_HEAD)
      if git merge-base --is-ancestor "$H" HEAD; then OUT="$OUT #$n(already contained)"; continue; fi
      if git merge -q --no-ff -m "Merge pull request #$n into the train" "$H" >/dev/null 2>&1; then
        IN="$IN #$n@${H:0:12}"
      else
        FILES=$(git diff --name-only --diff-filter=U | tr '\n' ' ')
        git merge --abort
        OUT="$OUT #$n(conflict: $FILES)"
      fi
    done
    [ -n "$IN" ] || { echo "no pull request could be merged:$OUT"; git checkout -q --detach "$BASE"; exit 1; }
    python3 tools/ci/gen_decision_index.py
    if [ -n "$(git status --porcelain docs/decisions/README.md)" ]; then
      git add docs/decisions/README.md
      git commit -q -m "Train: regenerate the decision index"
    fi
    T=$(git rev-parse HEAD)
    NAME="claude/train-${BASE:0:12}-$(echo $IN | wc -w)"
    git push -q "$REMOTE" "$T:refs/heads/$NAME"
    echo "base:  $BASE"
    echo "train: $T  (branch $NAME)"
    echo "in:   $IN"
    echo "left out:${OUT:- none}"
    echo "verify: tools/ci/local_ci.sh --tier merge --base $BASE   (legs may be split across sessions)"
    echo "land:   tools/ci/train.sh land $T"
    ;;
  land)
    T=$(git rev-parse --verify "${1:?train sha}^{commit}")
    git fetch -q "$REMOTE" "$INTEG"
    TIP=$(git rev-parse FETCH_HEAD)
    if ! git rev-list --first-parent "$T" | grep -qx "$TIP"; then
      echo "the integration tip $TIP is not the base of train $T: the evidence is stale, build a new train" >&2; exit 1
    fi
    # A plain push is refused by the server unless it is a fast-forward.
    git push "$REMOTE" "$T:refs/heads/$INTEG"
    echo "landed $T on $INTEG"
    ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
