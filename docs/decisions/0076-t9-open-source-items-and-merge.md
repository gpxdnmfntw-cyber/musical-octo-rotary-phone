# 0076. T9: the Thom law and the single-phase correlation as open source items, and when the chapter is merged

Status: Accepted

Source: PR #120 (fix round of 2026-12-17, head `a0f5258`), review 6383135407, ADR 0030 §2 and §3, ADR 0036, ADR 0041 §4 and §5

Summary: **A `not read` item closes a gate, not a pull request: T9 is merged once the reviewer has confirmed the three blocking items from the fix diff and the changes of ADRs 0073 to 0075 are in.** Thom is not on the path of M2: no verdict, calibration or admissibility decision uses it; it stays selectable, is printed in the gate report as a comparison labelled `not read`, and does not hold the gate. The single-phase correlation is on the path of M1 and M2 and is the open gate item that WP-HS owns. The pull request is a theory chapter of class R1 with no unmerged parent, so nothing in D41 keeps it a draft. ADR 0076.

## Context

- ADR 0030 §2: an item on the path of a gate is marked `not read` until it has been checked in a source that was read, "is listed in the gate report", and "a gate does not close while an item on its path is `not read`". It says nothing about merging the code or the text.
- ADR 0036: the M2 gate uses Gorenflo and "reports the fouling resistance with Gorenflo and with Thom"; Thom and the mixture correlations stay `not read`.
- T9 at `a0f5258` §7.5 lists, as `not read` on the M2 path, the single-phase Nusselt correlation with its bounds (ADR 0030 §3: WP-HS reads a source before M1) and Thom ("a reported comparison, not the law of the gate").
- Review 6383135407 required changes B1 to B3. The fix was pushed as `006d767` and answered item by item; no confirmation by the reviewer is recorded. The pull request is a draft with `state:changes-requested`, base the integration branch, no stack. Its author notes that the draft flag cannot be cleared through the REST interface.
- ADR 0041 §4: for R1, after the fixes the reviewer reads the diff of the blocking items only and sets `state:ready-to-merge`; no second full review. §5 keeps a pull request a draft only while it contains an unmerged parent.

## Decision

1. **Thom.** Not on the path of a gate. It may not be selected as the boiling law of M1 or M2 while it is `not read`. The M2 gate report prints its column next to Gorenflo, as ADR 0036 asks, with the label `not read` in the column head. Reading a source that prints it is a task on issue #142 and changes only the label.
2. **Single-phase correlation.** On the path of both gates, owned by WP-HS (ADR 0030 §3, ADR 0073 §6). It is listed in the M1 and M2 gate reports until read; neither gate closes before that.
3. **Merge.** PR #120 is merged when:
   - the reviewer has confirmed B1, B2 and B3 from the diff, including the two cited equations of ADR 0074 §1;
   - the figures are regenerated (ADR 0075) and §3.2 and §9 cite ADR 0073;
   - the hosted check is green.
   The open items of item 1 and item 2 stay in §7.5 and §10 of the chapter and do not hold the merge.
4. **Draft.** The pull request leaves draft status now. If the flag cannot be cleared by the session, the user clears it in the web interface, or the author opens a pull request from the same branch that is not a draft, closes #120 with a link, and moves the labels. Either is acceptable; no branch is rewritten.
5. **General rule.** The same holds for every pull request: a `not read` item is a gate condition and a line in the gate report. It is a merge condition only where a decision says so for that item.

## Alternatives considered

- **Hold T9 until every source is read.** Rejected: WP-CLOS (PR #161) and the M2 chain take their specification from the chapter, and ADR 0030 puts the condition on the gate.
- **Remove Thom from the chapter.** Rejected: ADR 0036 asks for the comparison, and the label says what it is worth.
- **Treat Thom as on the path because it is printed in a gate report.** Rejected: the path of a gate is what its verdict depends on.

## Consequences

- PR #120: one more fix commit (ADRs 0073, 0075), the reviewer's confirmation, then `state:ready-to-merge`.
- The M2 gate report template gets the `not read` label for comparison columns.
