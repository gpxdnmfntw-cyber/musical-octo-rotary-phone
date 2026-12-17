#!/usr/bin/env bash
# Merge every pull request that is ready (PLAN.md D42, ADR 0042 section 3). Run by the merge
# steward, in a loop. GitHub REST only.
#
# A pull request is merged at once when all of these hold:
#   1. it is open, not a draft, and carries the label state:ready-to-merge
#      (and not state:needs-ruling);
#   2. the check "CI ok" succeeded on its current head commit;
#   3. GitHub reports it mergeable (no conflict with the integration branch).
# A pull request with a conflict gets the label state:needs-rebase; its owner merges the
# integration branch into it. While the last finished CI run of the integration branch is red,
# only pull requests labelled state:fixes-integration are merged.
#
# Usage: tools/ci/merge_ready.sh [--dry-run]
# Environment: STDG_REPO (owner/name; default from the origin remote),
#              STDG_INTEGRATION (default claude/serene-cray-nyaihk)
set -u -o pipefail
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
INTEG=${STDG_INTEGRATION:-claude/serene-cray-nyaihk}
REPO=${STDG_REPO:-$(git remote get-url origin | sed -E 's#\.git$##; s#^.*[:/]([^/]+/[^/]+)$#\1#')}
api() { gh api "$@"; }

# Only the CI workflow (ci.yml, whose job "CI ok" is the merge evidence, D42) decides whether
# the integration branch is red; reporting workflows (perf.yml, decision-index.yml) never do.
RED=$(api "repos/$REPO/actions/workflows/ci.yml/runs?branch=$INTEG&event=push&status=completed&per_page=1" --jq '.workflow_runs[0].conclusion // "none"')
echo "integration branch $INTEG: last finished CI run: $RED"

for n in $(api "repos/$REPO/issues?state=open&labels=state:ready-to-merge&per_page=100" --jq '.[] | select(.pull_request) | .number' | sort -n); do
  for try in 1 2 3; do
    PR=$(api "repos/$REPO/pulls/$n")
    STATE=$(jq -r '.mergeable_state' <<<"$PR")
    [ "$STATE" != unknown ] && break
    sleep 4   # GitHub recomputes mergeability after every merge
  done
  HEAD=$(jq -r '.head.sha' <<<"$PR")
  LABELS=$(jq -r '[.labels[].name] | join(",")' <<<"$PR")
  if [ "$(jq -r '.draft' <<<"$PR")" = true ]; then echo "#$n: draft, skipped"; continue; fi
  if [ "$(jq -r '.base.ref' <<<"$PR")" != "$INTEG" ]; then echo "#$n: base is not $INTEG, skipped"; continue; fi
  case ",$LABELS," in *",state:needs-ruling,"*) echo "#$n: waits for a ruling, skipped"; continue ;; esac
  if [ "$RED" = failure ]; then
    case ",$LABELS," in *",state:fixes-integration,"*) ;; *) echo "#$n: integration branch is red, only its fix is merged"; continue ;; esac
  fi
  if [ "$STATE" = dirty ]; then
    echo "#$n: conflict with $INTEG -> state:needs-rebase"
    [ $DRY = 1 ] || api -X POST "repos/$REPO/issues/$n/labels" -f "labels[]=state:needs-rebase" >/dev/null
    continue
  fi
  OK=$(api "repos/$REPO/commits/$HEAD/check-runs?per_page=100" --jq '[.check_runs[] | select(.name == "CI ok")] | sort_by(.started_at) | last | (.conclusion // .status)')
  if [ "$OK" != success ]; then echo "#$n: CI ok on ${HEAD:0:12}: ${OK:-no run}"; continue; fi
  if [ "$(jq -r '.mergeable' <<<"$PR")" != true ]; then echo "#$n: not mergeable yet ($STATE)"; continue; fi
  if [ $DRY = 1 ]; then echo "#$n: would merge ${HEAD:0:12}"; continue; fi
  if api -X PUT "repos/$REPO/pulls/$n/merge" -f sha="$HEAD" -f merge_method=merge --jq '.message' ; then
    api -X DELETE "repos/$REPO/issues/$n/labels/state:ready-to-merge" >/dev/null 2>&1 || true
    echo "#$n: merged ${HEAD:0:12}"
  else
    echo "#$n: merge refused (head moved or not mergeable); next pass"
  fi
done
