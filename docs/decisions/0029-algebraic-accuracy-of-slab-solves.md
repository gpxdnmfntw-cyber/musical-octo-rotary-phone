# 0029. Algebraic accuracy of a slab solve under D16 and D17, the round-off solve level, and what order tests assert

Status: Accepted

Source: PLAN.md D29, PR #67

## Context

PR #67 (L1-B, the space-time DG slab for systems) reports under "Deviations":

> Each slab stops at $u^{1/3}$ of its predictor residual. For $N=4$ this leaves an algebraic error of about $10^{-7}$ ($K=16\to32$: order 3.2; with `fnorm_tol` $10^{-9}$ as a diagnostic only: 4.95). The asserted $N=4$ pair ($K$ 4→8) is above the floor.

Three questions follow: whether this is acceptable under D16 and D17, what convergence-order tests may assert, and whether the way the predictor residual B enters `f_scale` should change.

Evidence used:

- PR #67 at `e75b7e1`: the figures above; orders 2.04, 2.99, 3.99 (isentropic simple wave, $N=1,2,3$) and 2.95, 3.99, 5.11 (variable area with gravity, $N=2,3,4$) with KINSOL defaults and D17 scaling, 2 to 4 Newton iterations per slab, no slab accepted at the initial guess.
- ADR 0017, Consequences: "With the default tolerances the residual of a transient slab is reduced to $u^{1/3}$ of the predictor residual." The finding is this sentence, observed.
- ADR 0017, Context, and the comment on PR #67 with the PR #99 runs: with an acoustic `f_scale` 51 of 100 slabs of a ramp at $M=10^{-4}$ are accepted at the initial guess and the pressure error is $5\,\rho u^2$; with D17 none is, and the error is $1.2\times10^{-7}\rho u^2$. B is what gives this.
- ADR 0024 §6 (certificate: a solve scaled at the state itself returns `KIN_INITIAL_GUESS_OK`) and §8 (two-sided order verdict). T8 Prop. 5.2 (PR #123, open): the number of repeated default solves needed to reach the certificate is at most $\lceil3\ln(B^{(0)}/(100\gamma_nT))/\ln(1/u)\rceil+2$, five for $B^{(0)}\le T$.
- No measurement exists of the cost of solving every slab to round-off.

## Decision

### 1. The floor is accepted

- **The behaviour is D16 with D17 as decided, and it stays.** A slab is accepted when every row satisfies $\lvert F_i\rvert\le u^{1/3}\max(B,\,100\gamma_nT_i/u^{1/3})$.
- What it means, as an estimate and not a proved bound: the algebraic error of one slab is of the order of $u^{1/3}\approx6\times10^{-6}$ times the change of the solution over that slab, and the accumulated algebraic error of a stable march is of the order of $u^{1/3}$ times the variation of the solution in time. It does not grow with the number of slabs at fixed final time.
- This is three orders of magnitude below the 1 % of D21 and below every model uncertainty of D23. The steady state itself is not affected: it is certified at round-off level (D24 §6).
- The floor is visible only where the discretization error is smaller than about $u^{1/3}$ of the slab increment, which is the case for $N\ge4$ on fine grids.
- Conservation at the accepted state is bounded by the same tolerance (ADR 0017): the mass defect of a slab equals the residual mass. `MarchStats` reports it accumulated over the march.

### 2. B stays in `f_scale`

No change to D17. The alternatives are in "Alternatives considered"; none has evidence for it, and B is the term that makes the default tolerance meaningful at low Mach number.

### 3. A second solve level without a tolerance: the round-off solve

- **`march()` gets a solve level with two values.**
  - `kinsol_default` (the default): one KINSOL solve from the canonical predictor, accepted as D24 §1 defines.
  - `roundoff`: after that solve, the solve is repeated from the returned iterate with the D17 scaling recomputed at that iterate (the iterate is its own predictor), until a solve returns `KIN_INITIAL_GUESS_OK`. This is the certificate of D24 §6 applied to the slab residual: every entry satisfies $\lvert F_i\rvert\le\max(\gamma_nT_i,\,0.01\,u^{1/3}B)$, and the largest entry of each component and field satisfies $B\le\gamma_nT_i$.
- The level contains no number beyond KINSOL's defaults and those of D17. It is not a path parameter, because it changes what is accepted; it is a choice between two acceptance tests that are both fixed by D16, D17 and D24. Every result states its level.
- If the repeats exceed the bound of T8 Prop. 5.2, or a repeat is not converged, the slab is not converged at this level. The status and $\max_i\lvert F_i\rvert/(\gamma_nT_i)$ are reported. The recovery of D24 §3 applies as for any slab.
- `MarchStats` counts the repeated solves.
- **The library default stays `kinsol_default`** until the cost is measured. The first pull request that implements the level reports, on the order tests of L1-B, Newton iterations, Krylov iterations and residual evaluations per slab at both levels. The default is revisited with these figures.

### 4. What order tests assert

- **A test never changes a tolerance to recover an order** (D16). The run with `fnorm_tol` $=10^{-9}$ remains a diagnostic outside the test suite.
- **Gate evidence for a design order of the discretization** ($N+1$ in the element, $2N+1$ at slab ends, in `docs/verification/` and `docs/gates/`) **is computed at the `roundoff` level**, with the two-sided verdict of D24 §8. At this level the refinement sequence is usable down to the round-off of the error norm, and the pair $N=4$, $K=16\to32$ becomes a gate item with expected order 5.
- **At the `kinsol_default` level a test reports** the observed orders and, for each refinement level, the algebraic error: the difference between the default and the round-off solution in the norm of the test. This makes the floor a measured quantity.
- Order assertions at the default level are regression tests, not gate evidence. One that fails because the algebraic error has reached the discretization error is removed; it is not repaired by a tolerance, a coarser pair chosen by trial, or a one-sided bound.
- Until the `roundoff` level exists, the order assertions of PR #67 stand as they are, and the gate report of L1 states the floor with the figures of PR #67.
- Unchanged: round-off identities, conservation identities and the count of slabs accepted at the initial guess are asserted at the default level.

## Alternatives considered

- **Remove B: $S=100\gamma_nT/u^{1/3}$ for every slab.** Every slab would then be solved to a hundred times round-off. Rejected as the default: the cost is not measured, and $\gamma_n$ is an a priori bound whose declared operation count decides whether the test can be met at all (D24 §1 expects `step_tolerance` stops when it is too small). The `roundoff` level offers the same accuracy where it is wanted, with a defined failure status.
- **B multiplied by a factor below one, or a tighter `fnormtol`.** A hand-picked tolerance; excluded by D16.
- **$S$ from an estimate of the discretization error** (for example the highest Chebyshev modes), so that the algebraic error follows the truncation error. Not adopted: it needs an estimator and a safety factor, which is a chosen number, and no evidence shows a need in production runs.
- **B from a higher-order predictor** (extrapolation from the previous slab). It would tighten the stop without a new number. Not adopted: D17 defines B from the canonical predictor, the low-Mach evidence of issue #76 and gate LM-3 were obtained with it, and no run with another predictor exists. It may be examined together with the cost measurement of Decision 3.
- **A fixed number of repeated solves.** Rejected: the count would be a tolerance in disguise. Repeating until the initial-guess return has no parameter.
- **`roundoff` as the library default now.** Not adopted without the cost measurement.
- **Order tests at the default level restricted to coarse pairs, with no round-off level.** Rejected: high orders on fine grids, where implementation errors of high-order terms show, could then never be gate evidence.
- **One-sided order assertions (order at least $p$).** Rejected in D24 §8, and they would not hold here either: the floor lowers the observed order.

## Consequences

- **PR #67** needs no code change for this record. `docs/dg-systems.md` §3 cites this record for the floor, states that the `fnorm_tol` run is a diagnostic outside the test suite, and lists the pair $N=4$, $K=16\to32$ as an open gate item for the `roundoff` level. Its other open points (merge state, D19) are not the subject of this record.
- **Solver (`stdg::solver`, `march()`):** the solve level, its status and its counters, in a follow-up to PR #99 that the lead opens as an issue. `docs/solver.md` documents it next to the path parameters and says why it is not one.
- **`docs/verification/L1.md` and the L1 gate report:** design-order evidence at the `roundoff` level once it exists; the algebraic error reported at the default level.
- **T8 Prop. 5.2** is used here before PR #123 is merged. If it changes, the bound of Decision 3 follows it.
- ADR 0016 and ADR 0017 are unchanged and are read with this record.
