# 0043. Process: five sessions, one writer per branch, GitHub labels as the protocol

Status: Accepted

Source: user offer of 2026-12-17 to open more Claude Code sessions; measurements in ADR 0042

Summary: **Five sessions: lead (with the decision authority), merge steward, and three chain sessions (M1, BN, EOS and kinetics); theory stays with the lead.** Each session has its own container, so development builds no longer share 4 CPUs. Sessions talk only through GitHub. One writer per branch: the steward alone merges into the integration branch, a pull-request branch is written only by the session of its `chain:*` label, decision branches by the lead. State is carried by labels (`state:needs-ruling`, `state:needs-review`, `state:changes-requested`, `state:ready-to-merge`, `state:needs-rebase`, `state:fixes-integration`, `risk:R0|R1|R2`, `chain:m1|bn|eos|lead`). The lead is the only dispatcher: it puts the chain label on an issue, and a session works only on issues and pull requests with its own label. Bootstrap prompts: `docs/process/sessions.md`. ADR 0043.

## Context

- All agents shared one container: 4 CPUs, builds at `-j2`. With about four builds at once the load average was 7 to 13, and one GCC build with tests took 370 s, one Clang build 666 s (ADR 0042). The hosted run of the same commit took 3.5 min.
- With D42 the container no longer verifies merges. What it still does is development builds and the agents themselves. A session of its own gives a chain 4 CPUs for that, and a context that holds only its chain.
- Sessions cannot read each other's conversation. GitHub is the only shared state. All sessions act as the same GitHub user, so an assignee cannot tell them apart; labels can.
- Critical path (D22): #67 → #121 → WP-L3 → WP-CLOS → WP-S2 for M2, and WP-JCT → WP-SS → WP-S1 for M1.

## Decision

1. **Sessions.**

   | Session | Label | Owns |
   |---|---|---|
   | Lead | `chain:lead` | work-package issues and their chain labels, design-brief rulings and ADRs (decision authority), theory chapters, gate reports, reviews it launches for any chain |
   | Merge steward | none | the integration branch: runs `tools/ci/merge_ready.sh`, watches its CI run, labels conflicts, retargets stacked pull requests, handles a red integration branch (ADR 0042 §4). Writes no code |
   | Chain M1 | `chain:m1` | WP-JCT, WP-SS, WP-S1 and what M1 needs: WP-FRIC (#119), WP-HS (#118), WP-PUMP (#114), WP-DATA (#98), WP-ACC (#111), L1-D (#75) |
   | Chain BN | `chain:bn` | #67, #121, WP-L3, WP-CLOS, WP-VOL2, WP-S2 |
   | Chain EOS | `chain:eos` | #72, #83, #122, WP-EOS1 (#125), kinetics (#115, WP-KSS), KINSOL follow-ups (#110, #102 to #109) |

   The number follows from the load: three chains of about six open pull requests each, one container per chain for development builds; the steward needs no CPU but must not wait behind anyone; a theory session would add no CPU need (Markdown only) and is not opened. More chain sessions are opened when a chain holds more than about eight active pull requests; this is not a limit on work.
2. **One writer per branch.** Only the steward merges into the integration branch. Only the session named by the `chain:*` label pushes to a pull-request branch; nobody else does, not even to resolve a conflict. No force push.
3. **Dispatch and claims.** The lead puts exactly one `chain:*` label on every work-package issue and open pull request. A session takes work only from issues and pull requests with its label. An unlabelled item belongs to nobody yet; a session that wants it asks the lead in a comment. Moving an item is done by the lead changing the label.
4. **Labels as state** (on the pull request, except where noted):
   - `state:needs-ruling` (issue or pull request): a `## Design brief` or `## Ruling requested` comment waits for the decision authority. Removed by the `## Ruling` comment.
   - `state:needs-review`: set by the author after preflight; the lead launches the review of the risk class.
   - `state:changes-requested`: set by the reviewer with the review; the owner fixes and sets `state:needs-review` again (R2) or asks the reviewer to confirm the blocking items (R1).
   - `state:ready-to-merge`: set by the reviewer (R1, R2) or the author (R0). The steward merges.
   - `state:needs-rebase`: set by the steward on a conflict; removed by the owner after merging the integration branch into the pull-request branch.
   - `state:fixes-integration`: a fix for a red integration branch; merged first.
   - A pull request has at most one of needs-review, changes-requested, ready-to-merge.
5. **Rulings** are requested and delivered as issue or pull-request comments (ADR 0041 §2) and recorded later as ADRs by the lead.
6. **Evidence** is the hosted check on the head (ADR 0042 §1). Nothing is posted by hand.
7. **Waking.** A session works its queue until it is empty, reports in its own conversation and stops. The user wakes it with "continue"; a session that can schedule its own wake-up uses 10 min while work is pending.

## Alternatives considered

- **One session, more subagents.** Rejected: the measured contention is CPU in one container.
- **Claims by assignee.** Not possible: one GitHub user for all sessions.
- **Several stewards.** Rejected: merging is one REST call per pull request; a second writer of the integration branch adds races and no speed.

## Consequences

- The labels exist in the repository (created with this record). The lead labels the open pull requests and issues once, by the table above.
- The lead no longer merges.
