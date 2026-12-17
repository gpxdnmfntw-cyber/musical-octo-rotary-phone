# 0041. Process: no limit on parallel work; rulings before code, author preflight, review depth by risk

Status: Accepted

Source: user direction of 2026-12-17 ("we don't limit ourselves, need a faster development process"); measurements below

Summary: **No cap on work in progress; the time from open to merged is cut instead.** A work package posts a design brief on its issue and gets its rulings before the affected code is written; the author runs `tools/ci/preflight.py` and pastes its table before asking for review; review depth follows a risk class (R0 records and reports: none; R1 new leaf modules, tests, tools, data, theory: one review, no second round; R2 changes to existing shared headers: review and one re-review of the fix), at most two rounds, non-blocking items go to one follow-up issue; a stack is declared with `Depends on #n` and stays a draft; model tier follows the task. ADR 0041.

## Context

Measured from the GitHub API on 2026-12-17 01:00 UTC, 9.5 hours after the first pull request:

- 54 pull requests: 37 merged, 17 open. Created per hour: up to 15. Merged per hour: up to 10 (hosted CI running), then 0 for five hours (billing outage; 21 pull requests were opened in that time).
- Merged pull requests: median 24 min from open to merge; 15 min without a review (21), 54 min with one (16). The 17 open ones had a median age of 324 min.
- First review: median 33 min after opening (27 reviewed). First ruling by the decision authority: median 78 min after opening (16 pull requests), that is, after the code was written. Examples: the INAC table (D31), padded time collocation (D32), `p ≤ 0` rejected although D19 was in force (#121).
- 21 of 27 reviewed pull requests had blocking items, 59 in all (2.2 per reviewed pull request). At least 16 cite a D-rule (D15, D16, D17, D19, D30, D34); 3 are a stale stack or a conflict with the base.
- Stacks: #121 contains #67, which contains #99; #118 contains #119. 6 of the 17 open pull requests conflicted with the integration branch.
- `tools/ci/preflight.py`, run on the heads of #118, #121 and #122, reports without a build: the new status enum and the two release tables without terms of #122 (review items B4 and B5), the conflict and the undeclared stack of #118, the undeclared stack of #121.

The user ruled out a limit on work in progress. The queue is therefore shortened at its exits: rulings, review rounds, verification (D42), conflicts (D44).

## Decision

1. **No limit.** The lead starts every work package whose inputs exist. Nothing in this record caps the number of open pull requests or agents.
2. **Rulings first.** Before code is written for a work package, its issue gets a comment headed `## Design brief`, at most 40 lines: interfaces added or changed; every choice the plan does not fix; every constant that is not derived (D16); scaling declarations (D17); status and admissibility handling (D19); data and sources (D30); treatment of time for non-polynomial terms (D32). The issue gets the label `state:needs-ruling`. The decision authority answers in a comment headed `## Ruling`, which is binding at once, and removes the label. Parts that need no ruling are implemented meanwhile. Rulings are recorded as ADRs in batches; a record is not a condition for merging the code.
3. **Preflight.** Before the label `state:needs-review` is set, the author runs `tools/ci/preflight.py --body <description>` and pastes the table into the description. `FAIL` rows are fixed; each `NOTE` row is answered in the description. A reviewer who finds an unanswered row returns the pull request without reviewing it.
4. **Review depth by risk class**, stated in the description (`Risk class: R0|R1|R2`) and as a label:
   - **R0**: decision records, gate reports, README and process documents, CI scripts. No independent review. The author sets `state:ready-to-merge` when the checks are green.
   - **R1**: a new module in its own directory that changes no existing header, tests, tools, data, theory chapters. One independent review. After the fixes the author answers item by item; the reviewer reads the diff of the blocking items only and sets `state:ready-to-merge`. No second full review.
   - **R2**: a change to an existing header under `include/stdg/` that other modules include, or an exception to a D-rule. Independent adversarial review, and one re-review of the fix diff.
   - At most two rounds. What is open after the second round goes to the decision authority, which rules within the same cycle.
   - Non-blocking items never hold a merge: the reviewer opens one follow-up issue for them.
   - Reviewers read the hosted check results; they build only to verify a specific claim.
5. **Size and stacks.** A change to a shared interface goes first, in its own pull request. A pull request that contains another unmerged branch says `Depends on #n`, has that branch as its base (so its diff is its own) and stays a draft until the parent is merged; the steward then sets its base to the integration branch. Preflight reports stacks and more than 2000 added lines of code; the author states why the pull request is not split.
6. **Model tiers.** Top tier: rulings, R2 reviews, kernels of the critical path (slab, BN, steady solver), theory. Middle tier: R1 work packages, fix rounds, R1 reviews. Small tier: the merge steward, merging the integration branch into a branch, preflight fixes, labels.

## Alternatives considered

- **A limit of six open pull requests** (the lead's proposal). Rejected by the user.
- **Review everything at full depth.** Rejected: 21 unreviewed pull requests merged in a median of 15 min and none was reverted; records and reports gain nothing from an adversarial rerun.
- **Rulings on the pull request, as now.** Rejected: median 78 min after opening, and each late ruling cost a fix round.

## Consequences

- CONTRIBUTING.md, the pull-request template and `docs/process/sessions.md` carry these rules.
- Expected, per pull request: R0 about 10 min from open to merge (one hosted run); R1 about 1 h (first review at 33 min, one fix round, two hosted runs); R2 about 1.5 h.
