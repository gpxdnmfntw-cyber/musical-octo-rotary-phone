# 0054. Solver scaling (amends D17): the residual scale is the term size times one factor per field

Status: Accepted

Source: issue #91 (decision request 2 of PR #148), review 6384807451 item B3, ADR 0052 §6.3 and §6.4

Summary: **S_i = T_i · max(B_f / T_f, 100 γ_n / u^(1/3)), with B_f the largest predictor residual and T_f the largest term size of the field over every row of the solve.** D17's B, taken per element in `SystemSlab`, put rows of uniform data at the round-off floor, about 10⁶ times the weight of the rows at a jump; the line search then accepts only steps of about 10⁻³ and the first slab of jump data ends at the iteration limit, for single-phase Euler at every CFL tested. With one dimensionless factor per field no row is weighted by more than its own terms; the same slab converges in 4 to 5 Newton iterations. B stays, as D29 requires: it is what makes the test relative to the predictor residual at low Mach number. In the production profile (D52) T may come from the held linearization, stated and measured; gates, the certificate and the round-off level use the current T. The fix is its own pull request, ahead of WP-L3. ADR 0054.

## Context

- ADR 0017: `f_scale = 1/S`, `S = max(B, 100 γ_n T / u^(1/3))` "per component and field", B the largest absolute residual of the canonical predictor, T = |J| U. ADR 0029 §2 keeps B.
- `SystemSlab::residual_fields` (PR #67, merged) returns one field per **element** and law component, and `docs/dg-systems.md` §2 documents it. `ScalarSlab` uses one field per component.
- PR #148 finding 3: the first slab of jump data does not converge at CFL ≈ 1 for BN and for `EulerLaw`, with DG rows, all-FV rows and plain `dg::march`; the gates use a ramp Δt/8 → Δt.
- Review 6384807451 B3 reproduced it for Sod at CFL 0.9 to 0.02 and traced it to B: `f_scale` is 1.75 in the two elements at the jump and 7.3e5 to 7.3e6 elsewhere.

Measured for this record (`evidence/0054_first_slab_probe.cpp`, head of PR #148 `cecee5d`, GCC 13, one thread; periodic double shock tube, K = 20, N = 2, jumps on element faces, canonical predictor, KINSOL defaults, exact J v, line preconditioner; CFL on a speed of 2.2):

| First slab | (0) B per element (as merged) | (A) B per field, absolute | (C) this record |
|---|---|---|---|
| DG, jump 0.5 \| 1 in ρ and p, CFL 0.9 | not converged, 200 Newton, 4 backtracks each, 0 inadmissible, scaled residual 1 → 0.80 after 50 | 4 Newton, 0 backtracks | 5 Newton, 0 backtracks |
| all-FV, same jump, CFL 0.9 | not converged, 1 → 0.82 after 50 | 4 Newton | 4 Newton |
| DG, Sod, CFL 0.1125 | not converged, 1 → 0.97 after 50, 0 inadmissible | 4 Newton | 5 Newton |
| DG, Sod, CFL 0.9 | not converged, 200 Newton | fails after 2 Newton, 9 inadmissible residuals | fails after 2 Newton, 9 inadmissible |
| all-FV, Sod, Roe, CFL 0.9 | not converged | 8 Newton, 6 backtracks | 11 Newton, 4 backtracks |
| all-FV, Sod, Rusanov, CFL 0.9 | not converged, 8 backtracks each, 0 inadmissible | 4 Newton | 7 Newton |
| DG, smoothed jump (tanh over two elements), CFL 0.9 | 4 Newton | 4 Newton | 4 Newton |

- With (0) and full Newton steps (no line search) the DG slab with the jump 0.5 | 1 converges in 9 iterations; the scaled max norm goes 1 → 498 → 163 → 49 → … . The Newton direction is good; the merit function rejects it.
- An offset velocity (0.1), the Rusanov kind and the difference-quotient J v change nothing with (0): the kinks of the dissipation are not the cause.
- `test_dg_system_nonlinear`, `_euler`, `_acoustics`, `_boundary` pass with (A) and with (C); `_jacobian` passes with (A) (not run with (C)). Orders are unchanged to the digits printed, and the count of slabs accepted at the initial guess stays 0 in every case that reports it.
- Not measured: `tests/verify` (LM-1, LM-3), BN, more than one component.

## Decision

### 1. The scale

For a row i of field f:

$$S_i=T_i\,s_f,\qquad s_f=\max\Big(\frac{B_f}{T_f},\ \frac{100\,\gamma_n}{u^{1/3}}\Big),\qquad B_f=\max_{j\in f}\lvert F_j(u^0)\rvert,\quad T_f=\max_{j\in f}T_j .$$

- `f_scale_i = 1/S_i`. `u_scale`, U, T = |J| U, γ_n, the predictor u⁰ and the PTC mass diag(T/U) are those of ADR 0017.
- A **field** is one unknown field of a law (mass, momentum, energy of phase k, a volume fraction). Its rows are all rows of that field in every element of every component in the same nonlinear solve that carries that law. Other unknown types (kinetics, structures, node unknowns) are fields of their own with the same formula.
- A row with T_i = 0 has no terms; it keeps the scale 1 and enters neither maximum.

### 2. Derivation

Three requirements fix the form; none of them is a number.

1. *No row is weighted by more than its terms.* KINSOL's merit function is ½‖D_F F‖₂². A Newton step changes every row that the Jacobian couples, which in an implicit slab is every row. A row that carries no predictor residual gets a residual of second order in the step. If its weight is larger than that of the rows that carry the predictor residual by more than the ratio of their term sizes, that second-order part decides the line search (measured: 498). So S_i ∝ T_i inside a group, and the group is the coupled solve.
2. *The factor is the predictor residual relative to the terms, per field* (ADR 0017, ADR 0029 §2). With the factor 1 the test would be the acoustic scaling that issue #76 showed to accept pressure errors of 0.35 to 2400 ρu² at low Mach number. So s_f = B_f/T_f, separately for each field.
3. *A residual at round-off level passes the initial-guess test* (ADR 0017): s_f ≥ 100 γ_n/u^(1/3).

B_f/T_f is the ratio of the two maxima, not the maximum of the ratios |F_j|/T_j: rows with small terms (a trace phase, high modes) can have a relative residual of order one in every slab, and the maximum of ratios would then return the acoustic scaling for the bulk rows of that field.

### 3. What stays

- For rows with T_i = T_f the scale is max(B_f, 100 γ_n T_f/u^(1/3)), which is ADR 0017. A slab of a transient is still solved to u^(1/3) of its predictor residual (ADR 0029 §1).
- **Certificate (D24 §6, D29 §3).** At a state scaled at itself, `KIN_INITIAL_GUESS_OK` holds exactly when |F_i| ≤ γ_n T_i for every row. (The row m that attains B_f needs B_f ≤ T_m max(0.01 u^(1/3) B_f/T_f, γ_n); T_m ≤ T_f excludes the first branch, so B_f ≤ γ_n T_m, and then S_i 0.01 u^(1/3) = γ_n T_i for all i.)
- **T8 Prop. 5.2** holds with b_f = B_f/T_f in place of B/T: a converged solve gives |F_i| ≤ u^(1/3) T_i s_f for every row, hence b_f ≤ max(u^(1/3) b_f, 100 γ_n) after it (T_f taken as unchanged, as in T8), and after r solves b_f⁽ʳ⁾ ≤ max(u^(r/3) b_f⁽⁰⁾, 100 γ_n). The bound on the calls is ⌈3 ln(b_f⁽⁰⁾/(100 γ_n)) / ln(1/u)⌉ + 2, five for b_f⁽⁰⁾ ≤ 1. T8 is amended at its next revision (issue #141).
- κ⋆ of D27 §9 is unchanged (ADR 0059).

### 4. Accuracy consequence, stated

A quiet region shares the factor of the most active rows of its field anywhere in the solve. Its rows are accepted at u^(1/3) (B_f/T_f) T_i, not at their own smaller predictor residual. Where that matters the `roundoff` level of D29 is the tool; a result at the default level says so already.

### 5. T from a held linearization (ADR 0052 §6.4)

- **Verification profile, gates, the certificate, the `roundoff` level:** T is |J| U at the slab-start state of that solve. No exception.
- **Production profile:** T may be the |J| U stored with the linearization that the preconditioner holds, computed when that linearization was made. B and U are always those of the current frame (one residual and one magnitude evaluation). Every refresh recomputes T.
- Reason it is admissible: above the floor only the ratios T_i/T_f enter S, and they change with the state as slowly as the preconditioner does; at the floor a stale T shifts the round-off level of the test, which D24 §1 makes visible as `step_tolerance` if it is too small. It cannot turn a failed KINSOL test into a passed one: the test is KINSOL's, with the vector passed to that call.
- It changes the scale of the test, so it is stated: a frame reports the age of its T in frames. WP-PERF measures, outside the frame path, on the RT1 scenarios: the number of frames accepted with the held T whose iterate fails the test with the current T, and the largest ‖f_scale(current T) F‖∞ / `fnormtol` among them. The permission is confirmed or withdrawn with that number.

### 6. Requirement of ADR 0052 §6.3

See ADR 0055. The scale of this record removes the stall; no ramp is part of it.

## Alternatives considered

- **(A) B per field over the pipe, absolute: ADR 0017 as written.** Measured to work on one pipe. Not adopted: a uniform pipe next to an active one is then at the floor as the uniform elements were, and an absolute B is not comparable between pipes of different area and element size.
- **Maximum of |F_j|/T_j over the field.** Measured to work on one pipe (5, 4, 4, 12, 8 Newton). Rejected, see Decision 2.
- **Remove B** (floor only, or T only). Rejected by ADR 0029 §2 and issue #76.
- **Keep the scaling and drop the line search.** Rejected: full steps go inadmissible at larger CFL (Sod, CFL 0.9), and KINSOL's default strategy is the line search (D16).
- **A lower bound on B as a fraction of the largest B.** A hand-picked number (D16).
- **A higher-order predictor** (ADR 0029, alternatives). Does not address the cause: uniform rows keep B = 0 for any predictor that reproduces uniform data.

## Consequences

- **One pull request, risk R2, ahead of PR #148** (D41 §5), WP-ROB item 1 of ADR 0052: `solver/scaling.hpp` (the shared helper computes s_f), `SlabSystem::d17_scaling` (fields across components), `SystemSlab::residual_fields` (law component, not element), `precond::SlabScaling`, `docs/solver.md`, `docs/dg-systems.md` §2, `docs/dg.md`. The lead labels its chain.
- That pull request reports: LM-1 and LM-3 of `tests/verify`; the L1-B order tests; the first-slab cases of the table as a test (asserted: accepted); a two-pipe case, one pipe uniform and one with a jump; a BN case with a trace phase; a quiet low-Mach pipe coupled to an active one, with its pressure error at the default and the `roundoff` level. If a slab is accepted at the initial guess in LM-3, or the low-Mach error grows, the question returns to the decision authority before the merge.
- **PR #148** merges the integration branch after it, removes the ramp from its gates (ADR 0055) and measures again every figure that involves a Newton failure: findings 3, 4 and 5, the Newton counts, the FV element-slabs of the near-pure interface.
- ADR 0017 is read with this record. Issue #133 (kinetics floors) is unaffected.
