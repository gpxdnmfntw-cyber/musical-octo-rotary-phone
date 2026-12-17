# 0086. Stagnant branches: the replaced energy rows are the Chebyshev coefficients of T − T_d

Status: Accepted

Source: issue #168 (design brief 7795973507 item 5; open item 6 of PR #173), review 6386094314 of PR #173 (N3), ADR 0070 §3, ADR 0015, ADR 0079 §2

Summary: **Accepted: in an element of a declared stagnant pipe, energy row a is Chebyshev coefficient a of the degree-N interpolant of T(q) − T_d at the CGL nodes, not the value at node a.** The two forms differ by the invertible values-to-coefficients matrix, so they have the same roots and the same rank; the form only pairs each row with the energy coefficient of the same index, which is what the pseudo-time term of Algorithm 4.8 needs. The measured stall of the per-node rows is to be stated with its figures. ADR 0086.

## Context

- ADR 0070 §3: the energy rows "are replaced by 'temperature equals the declared temperature'". It does not fix the form. The design brief on #168 proposed T(q(ξ_j)) − T_d at the N+1 CGL nodes, row j at node j.
- PR #173 at `28f69be` uses the coefficients c = W d, with d_j = T(q(ξ_j)) − T_d and W the values-to-coefficients matrix. `docs/steady.md` §10: "Collocation rows (row j = node j) make the diagonal of the block indefinite, and Algorithm 4.8 then stalls (measured)." No figure of that run is in the pull request.
- Review 6386094314, N3: the rows are W times the collocation rows with W invertible; same roots, same rank in exact arithmetic; the rank ratio is measured for the modal form only.
- Measured with the modal rows (rerun for this record): continuation certified in 40 pseudo-steps with none rejected; σ_min/σ_max 1.342e-4.

## Decision

1. **The modal form is the form of record** for ADR 0070 §3. At a dead-end node the row stays T(ρ_J, E_J) − T_d.
2. **Why it is admissible.** W is invertible, so W d = 0 exactly when d = 0: the root set and the rank of the Jacobian are those of the per-node rows. The unknowns are Chebyshev coefficients (ADR 0015), and for a uniform state the block of the replaced rows against the energy coefficients is ∂T/∂q₂ times the identity, with ∂T/∂(ρe) > 0 for a stable fluid, so the pseudo-mass of Algorithm 4.8 adds to a diagonal of one sign. The certificate does not depend on the form: test (a) of ADR 0082 is on the unmodified residual.
3. **What depends on the form** and is therefore measured for this form only: the D17 row magnitudes, the scaled residual s, σ_min and hence the bound of ADR 0082. These are the figures of record.
4. **PR #173 states the stall with figures** in `docs/steady.md` §10: for the per-node rows on test (b), the status, the pseudo-steps and rejected steps, and the last scaled residual. If the run is no longer available it is repeated once; the per-node variant is not kept in the code.
5. **Scaling.** The replaced rows are one field of their own (ADR 0079 §2).

## Alternatives considered

- **Per-node rows, as in the brief.** Rejected on the measured stall, subject to item 4.
- **Per-node rows with a row permutation or scaling chosen for the continuation.** Rejected: the coefficient transform does this with a fixed matrix that the basis already defines.
- **Both forms behind an option.** Rejected: one path (ADR 0068 §5.1).

## Consequences

- PR #173: item 4. ADR 0070 §3 is read with this record.
