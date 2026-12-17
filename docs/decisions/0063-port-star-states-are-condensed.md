# 0063. Network ports: the star states are solved locally and are not solver unknowns (amends D31 §4)

Status: Accepted

Source: issue #87 (ruling request 1 of PR #150), review 6384988516 (verified items 1, 4, 7), issue #159 items 1, 2 and 6, ADR 0031 §4, ADR 0052, ADR 0053

Summary: **The star state (u\*, p\*) of a port is eliminated at every padded time node by a local solve of rows (C) and (M); the solver sees only pipe and node unknowns.** The equations and the root are those of T6 Def. 4.1, the port flux is still evaluated once and used by the pipe end and by the node balance (T6 Prop. 4.2), and the Jacobian stays exact through the implicit-function derivative. This is the layout of every node of `jct::EulerNetwork`, the pump node included: ADR 0031 §4 keeps its statement about where the star values live (the M_t + 1 padded nodes) and loses the word "unknowns". The local solve is a loop in the frame path, so it has counted bounds that are listed path parameters, a defined result at the bound (`inadmissible`, a recoverable failure) and reported iteration counts. ADR 0063.

## Context

- T6 Def. 4.1(ii) and §7 list the star values as unknowns of the slab, and ADR 0031 §4 ruled for `pump::PumpNode` that they are "nodal values at the M_t + 1 padded CGL nodes in τ, as T6 Def. 4.1(ii) requires for the conservation identity of T6 Prop. 4.2".
- PR #150 first kept (u\*, p\*) as KINSOL unknowns. Reported there: a reservoir opened onto a pipe at rest did not converge in 200 iterations, because rows (C) and (M) have a zero predictor residual and sat at the D17 floor while the pipe rows carried the change; with the star state solved locally the same case takes 4 Newton iterations per slab.
- Review 6384988516 checked the condensed form independently: values against a reimplementation written from T6 to 2.6e-14 relative, total derivatives against a complex step through the solved star state to 5.6e-12 of the column maximum, conservation on the closed APR1400 network to 1.8e-16 relative per slab. The reviewer supports the condensation and notes the conflict with ADR 0031 §4.
- Issue #159 item 2: the star solve allows up to 200 Newton iterations with 64 halvings per port, time node and residual evaluation; item 6: these limits are not listed in `docs/solver.md`.
- ADR 0052 §4 and ADR 0053 §2: a loop in the frame path needs a counted bound and a defined result at the bound.
- No computation was run for this record. The figures are those of PR #150 and of its review.

## Decision

1. **Layout.** At each port and each padded time node, (u\*, p\*) is the solution of rows (C) and (M) (open end: (C) and (B)) for the pipe trace and the node state at that time node. It is computed inside the residual. Pipe and node rows receive f(q\*) with d q\*/d x = −J_s⁻¹ R_x. The star values are not entries of the solver vector, have no D17 magnitude and no residual field.
2. **What is unchanged.** T6 Def. 4.1 as a set of equations; the padded nodes M_t ≥ 2N_t + 1; one evaluation of the port flux shared by the pipe end and the node (T6 Prop. 4.2); the exact Jacobian (D2, T7).
3. **ADR 0031 §4 is amended.** It reads: the star values of a pump node are nodal values at the M_t + 1 padded CGL nodes, eliminated locally as for every other node. The head relation of the discharge port enters row (M) of that port (ADR 0068 §3 gives the owner and the interface). §5 to §9 of ADR 0031 are unchanged.
4. **The local solve is bounded and reported.**
   - Its limits (Newton iterations, step halvings) are path parameters in the sense of D24 §2: listed in `docs/solver.md` with their values, never asserted by a test, and unable to change what is accepted, because acceptance is the round-off test of the two rows (|C| and |M| at most γ_n times the sum of the magnitudes of their terms).
   - At the bound, or when no admissible star state exists, the port reports `inadmissible`: a recoverable failure of the residual (D19), never an exception that leaves a frame (ADR 0052 §5, issue #156 item 5).
   - The largest and the mean iteration count per slab are in the solver statistics. The production budget is set by WP-RT from measured counts (ADR 0052 §4.5); the verification profile keeps the current limits.
5. **The starting value of the local solve is part of the state.** It is the star state of the previous slab end. A restart snapshot (ADR 0053 §4.5) must reproduce a run bit for bit, so the star values are either written with a restart snapshot or the start is computed from the traces alone. PR #150 states which; the other is not required.
6. **Theory.** T6 Def. 4.1(ii) and §7 ("Unknowns per slab") are amended at the next revision of T6: the star values are eliminated variables (issue #141).

## Alternatives considered

- **Star states as unknowns with a D17 rule for algebraic rows.** Not adopted. ADR 0054 would let such rows share the factor of a law field, which may remove the stall, but nothing has been measured with it, the unknown count per port grows by 2(M_t + 1), and the reviewer found no defect in the condensed form.
- **Two layouts, condensed for junctions and unknowns for the pump.** Rejected: the two node frameworks cannot be combined as they stand (issue #159 item 1), and the pump would bring back the rows that stalled.
- **No bound on the local solve.** Excluded by ADR 0052 §4.

## Consequences

- PR #150: the limits of `solve_star` go to `docs/solver.md`; iteration counts in the statistics; item 5 stated in `docs/jct.md`.
- `pump::PumpNode` as a `net::NodeCondition` with star unknowns is not coupled to `EulerNetwork`. Its physics moves into a pump node of the network (ADR 0068 §3).
- WP-RT (#157) sets the production budget of the local solve; WP-PERF (#154) reports its cost per residual.
