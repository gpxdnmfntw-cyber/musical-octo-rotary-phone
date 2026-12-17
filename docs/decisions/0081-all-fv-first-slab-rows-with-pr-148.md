# 0081. The all-FV first-slab rows are added by PR #148 when it merges

Status: Accepted

Source: PR #171 (open item 2), ADR 0054 (table, column (C), and Consequences), ADR 0055, PR #148

Summary: **PR #148 adds the three all-FV rows of the ADR 0054 table to `test_dg_system_first_slab` in the same pull request that brings `SystemSlab::set_flags`; PR #171 merges without them.** The rows are the jump 0.5 | 1, Sod with Roe and Sod with Rusanov, all at CFL 0.9, which column (C) of ADR 0054 measured at 4, 11 and 7 Newton iterations. They need `set_flags`, which is not on the integration branch. Convergence is asserted, as for the DG rows; the counts are reported next to those of ADR 0054. If one of them does not converge, the question returns to the decision authority before #148 merges. ADR 0081.

## Context

- ADR 0054 asks the pull request that implements it for "the first-slab cases of the table as a test (asserted: accepted)". Three of the seven cases use all-FV rows.
- PR #171 has the DG rows and the two-pipe case in `tests/dg/test_dg_system_first_slab.cpp` and states that the all-FV rows were not run, because `SystemSlab::set_flags` exists only in PR #148.
- ADR 0054 already makes PR #148 merge the integration branch after #171, remove the ramp from its gates (ADR 0055) and measure again every figure that involves a Newton failure.
- No computation was run for this record.

## Decision

1. Confirmed: PR #171 is complete without the all-FV rows; they are not a condition of its merge.
2. PR #148 adds to `test_dg_system_first_slab`, with the set-up of the existing cases (periodic double shock tube, K = 20, N = 2, line preconditioner, KINSOL defaults) and all elements flagged:
   - jump 0.5 | 1 in ρ and p, CFL 0.9;
   - Sod, Roe, CFL 0.9;
   - Sod, Rusanov, CFL 0.9.
3. Asserted for each: the slab is accepted after at least one Newton iteration and not at the initial guess, as the DG rows that converged in column (C) are asserted. Newton and backtrack counts are printed and given in the description of #148 next to 4 / 11 with 4 backtracks / 7 of ADR 0054; they are not asserted, as in PR #171.
4. If a row ends at the iteration limit or with `inadmissible_state`, #148 reports it with the counts and the question returns to the decision authority before the merge.
5. This is a condition of the merge of PR #148, with those ADR 0054 already lists.

## Alternatives considered

- **Hold PR #171 until `set_flags` is merged.** Rejected: ADR 0054 puts #171 ahead of #148.
- **Move `set_flags` into PR #171.** Rejected: it is the subcell machinery of WP-L3 and under review there.
- **A follow-up pull request after both.** Rejected: the rows would then be owed by nobody; #148 touches the test's subject and re-measures its first-slab figures anyway.

## Consequences

- The checklist of PR #148 gains one item.
