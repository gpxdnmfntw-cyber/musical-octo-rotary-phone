# 0064. D17 in a pipe network: node magnitudes, the fields of node rows, the critical-flow row, and quiet pipes

Status: Accepted

Source: issue #87 (ruling requests 2, 3 and 4 of PR #150), review 6384988516 item B1, ADR 0017, ADR 0054

Summary: **The energy magnitude of a node is ρ_J c_J², never ρ_J e_J; under ADR 0054 the mass and energy rows of a node are rows of the mass and energy fields of the fluid law, not fields per node or per unknown.** ρ e depends on the reference energy of the EOS and can be zero. A quiet pipe or a node in balance next to an active one is the case ADR 0054 was written for: its rows share the factor of the active rows of the same field, so D17 is not amended again. The critical-flow row is divided by c_J as implemented and joins the momentum field. The grouping is confirmed by three named network cases in the pull request that implements ADR 0054, with a rule fixed here. ADR 0064.

## Context

- ADR 0017: U of the mass, momentum and energy of a phase is A α ρ (1, c, c²). `EulerNetwork::magnitude()` at `08818f1` uses |ρ_J e_J| for the node energy. Review 6384988516 B1: on `primary.net` this is 7.81e8 against ρ c² = 2.71e9 with the default water; with a reference energy q = −1.0475e6 J/kg it is 7.81e5, a factor 3500; at the q that makes ρ e zero `validate_scale` throws. ADR 0019: the IF97 liquid domain contains e < 0.
- PR #150 has two groupings of node rows: `residual_groups()` (per node and field) and `precond::network_residual_groups` (every node unknown its own group).
- PR #150, request 3: a pipe at rest has a zero predictor residual and sits at the D17 floor; when the change of the slab reaches it through a node the line search backtracks (blowdown of a vessel with a closed stub: 15 Newton iterations per slab at Δt = 0.2 s, 4 at 0.1 s). Request 1 reports the same mechanism for algebraic rows (200 iterations without convergence).
- ADR 0054 (PR #160) replaces the scale by S_i = T_i · max(B_f/T_f, 100 γ_n/u^(1/3)) with the field taken over every component of the solve, and says that node unknowns are "fields of their own". Its measurements are for one pipe. Its implementation is a separate R2 pull request that is not open yet.
- T6 Prop. 6.8(a): multiplying the three arguments of the critical-flow row by positive scales does not move the root.
- No computation was run for this record.

## Decision

1. **Magnitudes (B1).** For a node, U(ρ_J) = ρ_J and U(E_J) = ρ_J c_J², with c_J² from the EOS at the node state; U(g) = ρ_J c_J for a critical-flow flux. No magnitude contains e, h or any other quantity with an arbitrary zero. The same holds for every later node type. PR #150 fixes `magnitude()` and `docs/jct.md` §3 and adds a test that the magnitudes do not change when the reference energy of the EOS is shifted.
2. **Fields under ADR 0054.** The mass row and the energy row of a volume node are the balances of the fluid law in a control volume. They are rows of the law's mass field and energy field, together with the pipe rows of every pipe of the solve. This replaces, for fluid nodes, the sentence of ADR 0054 §1 that node unknowns are fields of their own. Reason: ADR 0054 §2 requirement 1. A node in balance at the predictor has B = 0; as a field of its own it would sit at the floor next to pipe rows that carry the change, which is the stall PR #150 measured for the star rows and for the quiet pipe.
3. **The critical-flow row** joins the momentum field: it is the mechanical relation between a pressure difference and a flux. The division of its middle argument by c_J is confirmed (request 4): c_J > 0, the root is that of Prop. 6.8(a), and the derivative of the factor is in the exact Jacobian.
4. **Rows that are not fluid balances** (a pump shaft, kinetics, structures) stay fields of their own, as ADR 0054 says.
5. **Quiet pipes (request 3).** D17 is not amended beyond ADR 0054. With the field taken over the whole solve a quiet pipe shares the factor of the active rows of its field. Until the implementation of ADR 0054 is merged the behaviour reported in request 3 is a known property and is stated in `docs/jct.md`.
6. **Confirmation, with the rule fixed here.** The pull request that implements ADR 0054 runs three network cases with the node rows (a) as in item 2 and (b) as fields of their own per row type: the reservoir opened onto a pipe at rest through a node; the blowdown of a vessel with a closed stub at Δt = 0.2 s; `primary.net` from hydrostatic rest with the pressurizer 1 bar high. Grouping (a) stands if its Newton count per slab is not larger than that of (b) in any of the three. Otherwise the table returns to the decision authority before the merge. The row normalisation of the node rows (per unit volume, as in PR #150) is reported with the table, because B_f/T_f is a ratio of maxima over rows of different kinds.
7. **Until then** the stepper of PR #150 uses `residual_groups()` (per node and field) under ADR 0017 as merged, and `docs/jct.md` says that this is provisional. `precond::network_residual_groups` is brought in line or removed by the pull request of item 6.

## Alternatives considered

- **A floor of B as a fraction of the largest B, or a special rule for rows at rest.** A hand-picked number (D16); rejected in ADR 0054.
- **Every node unknown its own group.** Rejected: it maximises the number of rows at the floor.
- **Node rows as fields of their own across all nodes** (ADR 0054 as written). Kept as the comparison of item 6; not the default, for the reason in item 2.
- **|ρ e| with a floor.** Rejected: a floor is a chosen number, and the scale would still depend on the EOS convention.

## Consequences

- PR #150: item 1 is blocking (review B1); items 5 and 7 are text.
- The pull request for ADR 0054 gains the three cases of item 6 and the network grouping; whichever of it and PR #150 merges second adapts the other's interface.
- ADR 0054 §1 is read with item 2.
