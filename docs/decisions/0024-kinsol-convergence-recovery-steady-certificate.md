# 0024. KINSOL: what converged means, recovery, pseudo-transient continuation and the steady-state certificate

Status: Accepted

Source: PLAN.md D24, PRs #99 and #110, issue #101

## Context

ADR 0016 fixes the KINSOL tolerances at their defaults and ADR 0017 fixes the scaling. Three sources left questions open on how the wrapper reads KINSOL's outcome and what happens around a solve:

- PR #110 (`docs/kinsol-best-practices.md`, an audit of KINSOL v7.9.0 against the wrapper) asks for six decisions: the classification of `KIN_STEP_LT_STPTOL`, the recovery default of `march()`, the form of the pseudo-transient continuation (PTC) and the status of its parameters under D16, the Eisenstat–Walker choice, the steady-state criterion for the APR1400 steady state, and a CMake option for the SUNDIALS logging level.
- Issue #101 (P0): with constraints and `Strategy::newton`, the wrapper reports `converged` for an iterate that KINSOL never evaluated.
- PR #99 (D17 implementation) adds `SolveStatus::converged_step`: `KIN_STEP_LT_STPTOL` after a full Newton step counts as converged, as issue #76 §4 recommended. It also asks whether gate LM-1 may be judged one-sided on its first-order finite-volume slab.

Evidence used, all against the pinned tag v7.9.0 (commit `312fc0f`, the pin in `cmake/Sundials.cmake`):

1. **Source, `src/kinsol/kinsol.c`.** `KINStop` returns `KIN_STEP_LT_STPTOL` on two paths.
   - *Step test* (`kinsol.c:1849-1875`): the residual test `‖f_scale·F(u_new)‖∞ ≤ fnormtol` is evaluated first, at the iterate that is returned (`:1849`, `:1855`). The step test (`:1864`) is reached only if it failed. On this path the returned iterate has therefore failed KINSOL's residual test, by construction.
   - *Constraint path* (`kinsol.c:1338-1342`, `:1829-1841`): with `KIN_NONE` and constraints, a constraint-cut step of scaled length ≤ `scsteptol` returns before any residual evaluation. The returned `u` is `u + stepmul·p` (`:1340`, `:705`), and `KINGetFuncNorm` is the local `fnormp` (`:692`), which is −1 in the first iteration (`:459`) and otherwise the norm at the previous iterate.
   - The line search has the same two properties under the flag `KIN_LINESEARCH_NONCONV`: a constraint-cut step returns an unevaluated iterate (`:1504-1508`), and when λ falls below λ_min the previous iterate is restored while `fval` and `fnormp` belong to the rejected trial point (`:1634-1640`, `:692`).
   - `KIN_SUCCESS` (`:1855`) and `KIN_INITIAL_GUESS_OK` (`:1185-1189`, factor 0.01) are the only returns for which KINSOL evaluated its residual test at the returned iterate and it passed.
2. **Reproduction on the PR #99 wrapper** (`f1ee605`, built against the pinned SUNDIALS). F(u) = c·(u + 1), constraint u ≥ 0, u0 = 1e-12, `Strategy::newton`, unit scales:
   - c = 1: `status = converged`, flag 2, `KINGetFuncNorm` = −1, |F(u)| = 1. The defect of #101 is still present in PR #99.
   - c = 3e-6: the same return, and |F(u)| = 3e-6 ≤ fnormtol = 6.06e-6. An iterate returned on the constraint path can satisfy KINSOL's residual test.
3. **PR #99 gate runs** (rerun for this decision): LM-3 with the D17 scaling converges in 100 of 100 slabs with 0 `converged_step` results; LM-1 has none either. No gate result depends on `converged_step`. Issue #76 §4 met the step-tolerance stop only with a Mach-scaled `f_scale` without the D17 floor, and states that the D17 scaling did not trigger it.
4. **Source, `src/kinsol/kinsol_ls.c`.** KINSOL accepts a Krylov solve that only reduced the residual (`SUNLS_RES_REDUCED`, `:1269`). The true J·p is formed only for Eisenstat–Walker choice 1 (`:1315-1317`); for the other choices the line-search slope is computed from the right-hand side (`:1333`).
5. **LM-1 refinement study** on the PR #99 test (scratch copy, levels extended to 1024 cells, second reference added). Observed L1 orders of (p − p_out)/(ρu_in²) for 16 → 1024 cells:

   | M | incompressible reference (the PR's) | exact compressible reference |
   |---|---|---|
   | 1e-2 | 0.9825, 1.0058, 1.0054, 1.0039, 1.0038, 1.0047 | 0.9824, 1.0054, 1.0047, 1.0026, 1.0015, 1.0008 |
   | 1e-3 | 0.9886, 1.0050, 1.0050, 1.0027, 1.0016, 1.0008 | 0.9886, 1.0050, 1.0050, 1.0027, 1.0015, 1.0008 |
   | 1e-4 | 1.0048, 1.0075, 1.0065, 1.0029, 1.0013, 0.9992 | the same to the digits shown |

   The exact compressible reference is the isentropic quasi-1D steady state (constant mass flow, total enthalpy and entropy) for the stiffened gas, at the cell area the scheme uses. With it, the two-sided `order_verdict` passes for all three Mach numbers on 16 … 256 cells and on every longer sequence, and fails on 16 … 128. With the incompressible reference it never passes at M = 1e-2.

T8 (steady-state theory, issue #86) was not written when this was decided; only its check-script module existed. Its tasks under this record are listed in Consequences. D21 and D22 are quoted from PR #97, which is open.

## Decision

### 1. Converged means KINSOL's residual test at the returned iterate

A solve is `converged` if and only if `‖f_scale·F(u)‖∞ ≤ fnormtol` holds at the returned iterate u, with F the unshifted residual, `f_scale` the vector passed to that `KINSol` call and `fnormtol` the value KINSOL used, and the return is one of KINSOL's non-negative flags.

| Return | Classification |
|---|---|
| `KIN_SUCCESS`, `KIN_INITIAL_GUESS_OK` | `converged`. KINSOL evaluated the test at the returned iterate. |
| `KIN_STEP_LT_STPTOL` | The wrapper evaluates F once at the returned iterate and applies the test in the max norm. Pass: `converged`. Fail: not converged, with status `step_tolerance` if the last step was a full Newton step and `stalled` if it was shortened (cap, constraint, halving, backtrack). A failed evaluation gives the status of that failure. |
| any negative flag | not converged |
| PTC | the driver's exit test is the same test on the unshifted residual (it already is) |

- `SolveStatus::converged_step` is not adopted. `step_tolerance` replaces it and `converged()` is false for it. This keeps the distinct status that ADR 0017 asks for and settles that it is not a converged state.
- The step test never certifies convergence. `scsteptol` stays at its default and only ends the iteration.
- For every return other than `KIN_SUCCESS` and `KIN_INITIAL_GUESS_OK`, the reported residual norms are recomputed at the returned iterate (max norm and L2 norm). If that evaluation fails, the norms are reported as not available.
- An initial-guess return is counted only for KINSOL's own test, `‖f_scale·F(u0)‖∞ ≤ 0.01·fnormtol`. A PTC phase that starts with the residual between 0.01·fnormtol and fnormtol is `converged` with zero steps, and is not an initial-guess return.

No tolerance is added (D16): the test, its norm, `f_scale` and `fnormtol` are those of `kinsol.c:1849-1855`. The cost is one residual evaluation on a return that is otherwise a failure.

### 2. Tolerances and path parameters

A *tolerance* is a number that decides whether an iterate is accepted. D16 allows only KINSOL's defaults. A *path parameter* changes whether and how fast an accepted iterate is reached, and cannot change which iterates are accepted: Krylov dimension and restarts, `msbset`, the iteration limit, the PTC parameters, the number of recovery attempts. Path parameters are allowed in library defaults under three conditions: each is listed with its value in `docs/solver.md`; every result that used a non-default path (PTC, a retry, a subdivided slab) says so in its statistics; no test asserts a tuned value of one.

### 3. Recovery in `march()`

- **Default `ptc_retry`.** A slab that is not converged is solved again from its canonical predictor with the PTC fallback. The equations and the acceptance test are unchanged, so the discrete problem is the one the caller posed. If the retry fails, the march stops and reports both messages.
- **`halve_dt` is opt-in** (alone or after the PTC retry). The failed slab is subdivided into 2^k equal sub-slabs, k ≤ 5 (KINSOL's own `MAX_RECVR`, `kinsol.c:136`); the next slab of the caller's grid is attempted at its original length. It is not a library default because the slab length is part of the discretization: verification gates prescribe Δt ∝ h.
- `stop` remains available.
- `MarchStats` counts PTC retries and subdivided slabs. A gate that measures an order or an identity reports both counts.

### 4. PTC form

- The current form stays the default: per pseudo-time step one `KINSol` call with line search and at most `inner_iterations` Newton iterations, then the acceptance of §1 on the unshifted residual. The form affects cost and robustness only.
- The PTC parameters (`initial_dt` rule, `max_dt`, `max_dt_growth`, `min_dt_ratio`, `reject_shrink`, `max_steps`, `max_rejections`, `inner_iterations`, `polish_iterations`, `polish_reduction`) are path parameters under §2.
- No document may state that a published convergence analysis covers the implemented form until T8 has checked it against a source that was read. Kelley and Keyes (1998) has not been read by anyone in this project.
- One Newton iteration per pseudo step is the existing option `inner_iterations = 1`. WP-SS (#88) runs its closed-loop acceptance case with 1 and with 5 and reports residual evaluations, Krylov iterations and rejected steps. The default is revisited with that data and the T8 result.

### 5. Forcing term

Eisenstat–Walker choice 1 stays. It is KINSOL's default (`kinsol.c:305`, D16), and with the line search it is the only choice for which the slope F^T D_f² J p uses the true J·p (`kinsol_ls.c:1315-1333`); with the other choices the slope is the model value, exact only for an exact linear solve. The cost is one J·v per Newton iteration, visible in `KINGetNumJtimesEvals`, which the statistics report. No option for choice 2 is added now.

### 6. Steady-state certificate

- **Certificate.** A state is a certified steady state when a KINSOL solve of the *steady residual*, with the D17 scaling computed at that state (the state is its own predictor), returns `KIN_INITIAL_GUESS_OK`. In terms of the D17 quantities: every steady-residual entry satisfies |F_i| ≤ max(γ_n·T_i, 0.01·u^(1/3)·B), and the largest entry of each component and field satisfies B ≤ γ_n·T_i. Every balance closes to the round-off bound of its own terms. The only constants are KINSOL's 0.01 and `fnormtol` and those of D17.
- **Why not "converged".** D17 defines B from the canonical predictor of a slab. A steady solve has no canonical predictor: `KIN_SUCCESS` means a reduction to u^(1/3) of the residual at whatever initial guess was used. The certificate removes that dependence.
- **Why not a slab accepted at the initial guess** (proposed in #105 and PR #110 §8). For the backward-Euler member, F = (q − qⁿ) + Δt·R(q), the predictor residual is Δt·R(qⁿ) and T ≤ U + Δt·|R′|·U. A slab accepted at the initial guess therefore shows only |R_i| ≤ γ_n·(U_i/Δt + T_ss,i) at its largest entry, with T_ss = |R′|·U. Every state passes for small enough Δt. The steady-residual certificate is the limit Δt → ∞. Initial-guess returns per slab remain a reported indicator and the gate of LM-3.
- **Method.** The method is that of D22: PTC on the steady residual. The solve is repeated from the returned state, with the scaling recomputed, until it returns at the initial guess. Each repeat is reported. If a repeat is not converged, or the repeats exceed the bound that T8 derives from `fnormtol` and γ_n, the state is reported as not certified, with max |F_i|/(γ_n·T_i).
- **Relation to D21.** This is the meaning of "a root of the steady residual, converged with the KINSOL default tolerances and the D17 scaling" in `steady-state.md` §4.4 item 1 (PR #97). The null transient of item 2 is unchanged; it also reports its initial-guess returns.

### 7. SUNDIALS logging level

`STDG_SUNDIALS_LOGGING_LEVEL` is added in `cmake/Sundials.cmake` as a cache string with values 0 to 5 and default 2, SUNDIALS' own default (`cmake/SundialsBuildOptionsPre.cmake:116-121`), and is forwarded to `SUNDIALS_LOGGING_LEVEL`. Level 3 compiles in KINSOL's per-iteration trace. CI builds with the default; no test depends on trace output. The README lists the option.

### 8. LM-1 on the first-order slab

The gate verdict stays two-sided. PR #99 may not gate LM-1 on order ≥ 1 alone. The two-sided failure on 16 … 128 cells has two causes, both removable without a threshold (evidence 5):

- the observed-order sequence has a turning point at 64 → 128 cells (1.0050, 1.0050 at M = 1e-3), where |p_last − p_prev| understates the uncertainty; the verdict's own rule for this case is to refine further;
- the reference is the incompressible limit, whose O(M²) error is not below the discretization error at M = 1e-2.

The test uses the exact compressible steady state as reference, adds the 256-cell level and gates on the two-sided verdict.

## Alternatives considered

- **`converged_step` as converged** (PR #99, issue #76 §4). Rejected. On the step-test path the returned iterate has just failed KINSOL's residual test (evidence 1), so this would accept what the D16/D17 definition of converged rejects. The argument that the step is the error estimate needs an exact Newton step; KINSOL accepts `SUNLS_RES_REDUCED` steps and forcing terms up to 0.9 (evidence 4), and "current" refers to the preconditioner setup. With the D17 floor the residual test is attainable down to a hundred times round-off, so a step-tolerance stop under D17 indicates a declared operation count that is too small or a real stall, and both should be visible. No gate needs it (evidence 3).
- **Never converged for `KIN_STEP_LT_STPTOL`** (PR #110, recommendation (a)). Rejected in favour of the test at the returned iterate: on the constraint path the iterate can satisfy KINSOL's own test (evidence 2), and one rule for all returns is simpler than a rule per path that the wrapper cannot tell apart from the flag.
- **Trust `KINGetFuncNorm`** (current code). Rejected: it is −1 or belongs to another iterate on the constraint and line-search failure paths, and it is the L2 norm, not the norm of the test.
- **`stop` as the `march()` default.** Rejected: a failure inside the line search is fatal in KINSOL (`KIN_SYSFUNC_FAIL`, `kinsol.c:1627`, `:1666`, `:1698`, `:1731`), and a retry that keeps the discrete problem unchanged has no cost in rigour.
- **`halve_dt` as a default.** Rejected, see §3.
- **PTC with one linearized step per pseudo step as the default now.** Not adopted without data; it is a configuration of the existing driver and is measured in WP-SS (§4).
- **Eisenstat–Walker choice 2.** Saves one J·v per Newton iteration, but departs from the KINSOL default and makes the line-search slope a model value. No measurement shows the extra J·v to be a bottleneck.
- **Steady state defined by a hand-picked bound on d/dt or on a residual norm.** Excluded by D16.
- **One-sided LM-1** (PR #99). Rejected: it weakens a gate to pass, and the two-sided verdict passes once the reference and the refinement range are right.

## Consequences

- **PR #99** changes: `converged_step` → `step_tolerance`, not converged; the residual recomputed at the returned iterate and the max-norm test for `KIN_STEP_LT_STPTOL`; recomputed norms for the other non-success returns; the PTC entry no longer reports an initial-guess return above 0.01·fnormtol; regression test with the reproducer of evidence 2 (both values of c); LM-1 as in §8; `docs/solver.md`, `docs/dg.md` and `docs/verification/L1.md` follow.
- **PR #110** changes: the document records these decisions in place of "Decisions requested"; §3 and §7 state the rule of §1 and add the line-search path of evidence 1; §8 replaces the slab criterion by the certificate of §6; audit items A1, A5, A6 and A7 are amended accordingly.
- **Issues.** #101 is fixed in PR #99 by §1. #105 keeps the counters and drops the claim that a slab accepted at the initial guess certifies a steady state. #106 implements §3. #107 implements §7. `docs/solver.md` gets the table of path parameters (§2).
- **ADR 0017.** Its statement on `KIN_STEP_LT_STPTOL` is read with §1: a distinct status, not converged.
- **T8 (#86)** states: the relation between the slab residual of a time-constant state and the steady residual, and whether the certificate implies an initial-guess return of the null-transient slab for every slab length; the bound on the number of repeated solves in §6; the PTC form it analyses and the source it was checked against. Its check scripts use the same unit round-off in γ_n as `stdg/solver/scaling.hpp`.
- **WP-SS (#88)** implements the certificate and reports the comparison of §4.
- A solve that used to be reported as converged on the step test is now reported as `step_tolerance`, and `march()` retries it with PTC.
