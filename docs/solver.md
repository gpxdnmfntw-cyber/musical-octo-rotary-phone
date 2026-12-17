# Nonlinear solver backend: SUNDIALS/KINSOL (WP L0-C)

Every implicit space-time slab is one nonlinear system $F(u)=0$ that is solved
monolithically by KINSOL (`PLAN.md` D2): inexact Newton with a matrix-free
Krylov solver (GMRES), Jacobian-vector products by finite differences of the
residual (JFNK, Knoll & Keyes 2004) or supplied by the client, right
preconditioning by element-block-Jacobi, and Anderson-accelerated fixed-point
iteration (Walker & Ni 2011) as a fallback.

## Build

`cmake/Sundials.cmake` fetches SUNDIALS **v7.9.0** from GitHub (`FetchContent`,
pinned tag; after the fetch the checked-out commit is verified against
`312fc0f3684f27209ca9dc9249d194436eb41a7a`, `STDG_SUNDIALS_COMMIT`, and
configuration fails on a mismatch) and builds only KINSOL with the serial `N_Vector` and the native
Krylov solvers: static, double precision, 64-bit `sunindextype`, no
MPI/OpenMP/GPU/LAPACK/KLU, no examples, no SUNDIALS tests. With CMake ≥ 3.28
the SUNDIALS subproject is `EXCLUDE_FROM_ALL`, so only the targets we link are
compiled. SUNDIALS is compiled with its own flags; the project's warning set
(`-Werror` included) lives on `stdg_options` and never reaches SUNDIALS sources,
and SUNDIALS headers are SYSTEM includes. The pin can be overridden with
`-DSTDG_SUNDIALS_TAG=...` (not recommended); `-DSTDG_WITH_SUNDIALS=OFF` skips
SUNDIALS and the KINSOL wrapper.

Targets:

| Target | Content | Dependencies |
|---|---|---|
| `stdg::sundials` | SUNDIALS KINSOL (bundles serial N_Vector, SPGMR, SPFGMR) | — |
| `stdg::solver_dense` | `lu_factor`/`lu_solve`, `BlockJacobi` | standard library only |
| `stdg::solver` | `Context`, `Vector`, `KinsolSolver` | `stdg::solver_dense`, `stdg::sundials` |

## Headers (`include/stdg/solver/`)

- `context.hpp` — `Context`: owns a `SUNContext`; replaces SUNDIALS' stderr
  error printer by a handler that records the last message (`last_error()`).
  Must outlive every SUNDIALS object created with it. Pinned (non-movable).
- `vector.hpp` — `Vector`: move-only serial `N_Vector`, owning
  (`Vector(ctx, n)`, zero-initialised) or zero-copy wrapper of caller storage
  (`Vector::wrap(ctx, span)`); `span()` view. `as_span(N_Vector)` views any
  serial vector.
- `dense_lu.hpp` — `lu_factor(a, n, piv)` / `lu_solve(lu, n, piv, b)`: in-place
  row-major LU with partial pivoting; returns LAPACK-style `info` (k+1 for a
  zero/non-finite pivot at step k). Conditioning diagnostics:
  `lu_factor_checked` (`LuReport`: pivot extrema/ratio, $\|A\|_1$, finiteness of
  all factors), `lu_solve_transpose`, `lu_rcond_estimate` (Hager/Higham
  1-norm condition estimate).
- `block_jacobi.hpp` — `BlockJacobi`: block-diagonal matrix with possibly
  different block sizes, one contiguous array of row-major dense blocks;
  `block(e)`, `offset(e)`, `factorize(BlockLuOptions)`, `solve_in_place(v)`,
  `solve_checked(v)`, per-block `reports()` (`BlockHealth`, pivot ratio, rcond).
- `kinsol_solver.hpp` — `NonlinearProblem`, `KinsolOptions` (`PtcOptions`,
  `BlockLuOptions`), `KinsolSolver`, `SolveResult`/`SolveStats`, `SolverError`,
  `CallbackStatus`, `constraint::`.
- `scaling.hpp` — header-only solver scaling of PLAN.md D17 (ADR 0017), shared by every
  slab (`stdg::dg::SlabSystem`, `stdg::precond::SlabScaling`, the L1-B system slab):
  `unit_roundoff`, `rounding_bound(n)` ($\gamma_n$), `kinsol_default_fnormtol()`,
  `kinsol_initial_guess_factor` (0.01), `d17_floor(T, n)` $=100\gamma_nT/u^{1/3}$,
  `residual_group_max(r, group, B)` (ADR 0017's absolute group maximum; used by tests as a
  round-off bound helper),
  `field_predictor_scale(r, T, field, B)` ($B_i=T_iB_f/T_f$, ADR 0054; the slabs), and
  `d17_scales(U, T, B, n_ops, u_scale, f_scale, ptc_mass)`:
  $u_{scale}=1/U$, $f_{scale}=1/\max(B,100\gamma_nT/u^{1/3})$, PTC mass $T/U$.
  See "Solver scaling (D17)" below.

## Usage

```cpp
#include "stdg/solver/kinsol_solver.hpp"
namespace sv = stdg::solver;

sv::Context ctx;                       // one per thread of work; outlives solvers

sv::NonlinearProblem p;
p.size = n;                            // unknowns, element-block contiguous
p.residual = [&](std::span<const real> u, std::span<real> f) {
  assemble_residual(u, f);             // F(u); spans view KINSOL's vectors (no copy)
  return sv::CallbackStatus::ok;       // or ::inadmissible (state outside the model domain)
};

// Element-block-Jacobi: one block per element (size (N+1)^2 * nvar), or any
// partition of the unknowns into contiguous blocks of varying size.
p.block_sizes = std::vector<index_t>(n_elements, (N + 1) * (N + 1) * nvar);
p.block_jacobian = [&](std::span<const real> u, std::span<const real> f, sv::BlockJacobi& P) {
  for (index_t e = 0; e < P.num_blocks(); ++e)
    element_jacobian(e, u, P.block(e));  // row-major dF_e/du_e; blocks are pre-zeroed
  return sv::CallbackStatus::ok;
};
// Optional: exact J*v instead of finite differences.
// p.jac_times_vec = [&](auto u, auto v, auto jv, bool new_u) { ...; return sv::CallbackStatus::ok; };

sv::KinsolOptions opt;
opt.strategy = sv::Strategy::line_search;       // or ::newton, ::fixed_point
opt.krylov = sv::KrylovMethod::spgmr;           // or ::spfgmr
// KINSOL default tolerances (D16); the scaling defines what they mean (D17):
p.scaling = [&](auto u0, auto u_scale, auto f_scale) { /* d17_scales(U, T, B, n, ...) */ };
opt.ptc.mode = sv::PtcMode::fallback;           // pseudo-transient fallback, see below
opt.constraints.assign(n, sv::constraint::none);
// e.g. opt.constraints[i_alpha] = sv::constraint::positive;

sv::KinsolSolver solver(ctx, std::move(p), opt);
sv::SolveResult r = solver.solve(u);   // u: initial guess in, solution out (zero copy)
if (!r.converged()) { /* reduce slab size, ... */ }
// or: r.throw_if_failed();
```

### Semantics and pitfalls

- **Error model.** Every solve returns a `SolveResult` with a `status`:

  | `SolveStatus` | Meaning |
  |---|---|
  | `converged` | KINSOL's residual test $\|D_fF(u)\|_\infty\le$ `fnorm_tol` holds at the returned iterate (D24, ADR 0024 §1): `KIN_SUCCESS`/`KIN_INITIAL_GUESS_OK` with finite residual norm, or `KIN_STEP_LT_STPTOL` whose iterate passes the test when the wrapper evaluates $F$ there |
  | `step_tolerance` | `KIN_STEP_LT_STPTOL`, the returned iterate fails the residual test, after a full Newton step (no backtrack, no rejected evaluation, no constraints, not capped by `max_newton_step`). Not converged |
  | `stalled` | `KIN_STEP_LT_STPTOL`, the returned iterate fails the residual test, after a shortened step (backtrack, rejected evaluation, constraints, step cap) |
  | `nonfinite_residual` | NaN/Inf in the residual that KINSOL could not step around; `nonfinite_index` = first bad component |
  | `preconditioner_failed` | preconditioner setup failed (`KIN_LSETUP_FAIL`; `failed_block`/`failed_block_health` = first rejected element block) or $P^{-1}v$ was non-finite and a rebuild did not help |
  | `inadmissible_state` | the residual returned `inadmissible`/`recoverable` and KINSOL could not step around it |
  | `failed` | any other KINSOL failure (`KIN_MAXITER_REACHED`, `KIN_LINESEARCH_NONCONV`, …) |

  `converged()` is true for `converged` only; `flag` keeps the raw KINSOL flag,
  `message` the status, flag name and diagnostics, `fnorm_tol` the effective
  tolerance (KINSOL's default $u_{round}^{1/3}$ if not set). Non-convergence is
  not an exception because the time-slab driver must react to it
  (`throw_if_failed()` converts it). Invalid problem/options throw
  `stdg::contract_violation`; a SUNDIALS setup failure throws `SolverError`.
  `std::expected` was not used: Clang 18 with libstdc++ 13 (our CI pair) does
  not provide it.
  With SUNDIALS 7.9.0, `KINStop` returns `KIN_STEP_LT_STPTOL` on two paths
  (ADR 0024, evidence 1):
  - *step test* (`kinsol.c:1849-1875`): the residual test is evaluated first, at the
    returned iterate, and the step test is reached only if it failed. This return
    therefore always fails the residual test; it is `step_tolerance` or `stalled`
    depending on whether the last step was a full Newton step;
  - *constraint path* (`Strategy::newton` with constraints, `kinsol.c:1338-1342`,
    `:1829-1841`): a constraint-cut step of scaled length $\le$ `scsteptol` returns before
    any residual evaluation. The returned iterate $u+\mathrm{stepmul}\,p$ was never
    evaluated and `KINGetFuncNorm` is $-1$ (first iteration) or the norm of the previous
    iterate. The wrapper evaluates $F$ once at the returned iterate and applies KINSOL's
    test in the max norm: it can pass (`converged`) or fail (`stalled`, the step was
    shortened by the constraint). Issue #101.

  The step test never certifies convergence. The wrapper cannot tell the two paths apart from
  the flag, so it tests the iterate in both.
- **Reported norms.** `stats.fnorm` ($\|D_fF\|_2$) and `stats.fnorm_inf`
  ($\|D_fF\|_\infty$, the norm of KINSOL's test) are the norms at the returned iterate.
  For `KIN_SUCCESS` and `KIN_INITIAL_GUESS_OK` of a plain solve, `fnorm` is
  `KINGetFuncNorm` and `fnorm_inf` is $-1$ (KINSOL tested it and does not export it). For
  every other return of a Newton strategy both are recomputed from one evaluation of $F$ at
  the returned iterate, because KINSOL's value can be stale: besides the constraint path
  above, `KIN_LINESEARCH_NONCONV` restores the previous iterate after $\lambda<\lambda_{min}$
  while `fval` and `fnormp` belong to the rejected trial point (`kinsol.c:1634-1640`), and a
  constraint cut inside the line search returns an unevaluated iterate (`:1504-1508`). These
  returns stay not converged; only their norms change. If the evaluation fails, the norms are
  NaN and the status is that of the failure (`nonfinite_residual`, `inadmissible_state`,
  `failed`). No evaluation (norms NaN) after a failed first evaluation, a user
  `unrecoverable`, or a setup/memory error. `Strategy::fixed_point` keeps KINSOL's norm: its
  callback is the map $G$, not a residual. After a PTC phase both norms come from the PTC
  driver's own evaluation of the unshifted residual.
- **Non-finite residuals.** KINSOL's norms drop NaN (a NaN residual at the
  initial guess would otherwise be reported as `KIN_INITIAL_GUESS_OK`, and an
  all-Inf residual did not terminate). The wrapper scans every residual after
  an `ok` return; a NaN/Inf entry makes the evaluation fail: *unrecoverable*
  on the first evaluation of a solve and in the fixed-point strategy,
  *recoverable* otherwise (KINSOL halves the Newton step up to 5 times or
  backtracks in the line search; inside a finite-difference $Jv$ the Krylov
  solve fails cleanly). Counted in `stats.nonfinite_residuals`.
- **Exceptions in callbacks** are caught in the C trampolines (no exception
  ever crosses KINSOL's C frames). The trampoline returns an unrecoverable flag,
  KINSOL unwinds normally, and `solve()` rethrows the original exception. The
  solver object stays usable.
- **`CallbackStatus::recoverable`** from the residual makes KINSOL halve the
  step and retry (up to 5 times, at the full Newton step only; see
  "Inadmissible states"). In the fixed-point strategy KINSOL 7.9.0
  ignores positive returns, so the wrapper promotes `recoverable` to
  unrecoverable there. KINSOL (v7.9.0) does not retry a failed
  preconditioner setup: any non-`ok` status from `block_jacobian`/`prec_setup`,
  and a singular element block (zero pivot), end the solve with
  `KIN_LSETUP_FAIL` (−11) in `SolveResult`.
- **Preconditioner refresh.** Blocks are recomputed and refactorized every
  `max_setup_calls` Newton iterations (KINSOL default 10; 1 = every
  iteration), and after Krylov failures.
- **Constraints** (`constraint::positive` etc.) work only with the Newton
  strategies; the initial guess must satisfy them (else `KIN_ILL_INPUT`). A step
  that would violate a constraint is shortened to 90 % of the distance to the
  boundary (fraction-to-boundary rule).
- **Maximum Newton step.** KINSOL's default $\max(1000\,\|D_u u_0\|_2, 1)$
  caps every step at length 1 for $u_0=0$ (`KIN_MXNEWT_5X_EXCEEDED`). The
  wrapper default (`max_newton_step <= 0`), set before every solve, is
  $1000\max(\|D_u u_0\|_2,\sqrt n)$, i.e. as if every scaled component of
  $u_0$ were at least 1. A positive `max_newton_step` is used as given.
- **Fixed point.** With `Strategy::fixed_point` the residual callback must
  return $G(u)$ (the map), not $F(u)$; the stopping test is on
  $\|f_{scale}(G(u)-u)\|_\infty$. `anderson_depth = m` enables Anderson(m);
  `anderson_damping`, `anderson_delay` and `fixed_point_damping` map to
  `KINSetDampingAA`, `KINSetDelayAA`, `KINSetDamping`.
- **Statistics** are per `solve()` call. `residual_evaluations` excludes the
  residual evaluations used by finite-difference $Jv$
  (`linear_residual_evaluations`); `jac_times_vec_evaluations` counts all $Jv$
  products (finite-difference or user-supplied).

### Inadmissible states (residual callback)

A residual evaluated outside the model domain (negative $\alpha$ or $\rho$, an
IF97/EOS surrogate asked for an argument outside its range) must not return
garbage. The callback returns `CallbackStatus::inadmissible` (alias of
`recoverable`; any non-finite entry is treated the same way) and leaves `f`
unspecified. What KINSOL does with it, read from the pinned v7.9.0 sources
(`src/kinsol/kinsol.c`) and pinned down by `test_kinsol_globalization`:

| Where the evaluation fails | KINSOL 7.9.0 behaviour |
|---|---|
| initial guess (first evaluation of a solve) | `KIN_FIRST_SYSFUNC_ERR`; the wrapper makes it unrecoverable (`KIN_SYSFUNC_FAIL`) and reports `inadmissible_state`. The PTC fallback is not attempted (nothing to continue from). |
| full Newton step $u+p$ (`KINFullNewton`, and the first trial of `KINLineSearch`) | the step is **halved** and the residual re-evaluated, at most `MAX_RECVR = 5` times ($p, p/2,\dots,p/32$); after 5 failures `KIN_REPTD_SYSFUNC_ERR` (`inadmissible_state`). `stats.inadmissible_residuals` counts every flagged evaluation. |
| later line-search trial point ($\lambda<1$ after a feasible full step, or the $\lambda>1$ expansion loop) | **not recoverable**: any non-zero return gives `KIN_SYSFUNC_FAIL` (`kinsol.c`, `KINLineSearch`: "we attempt to correct recoverable system function failures only before the alpha-condition loop"). |
| inside a finite-difference $Jv$ | the Krylov solve fails recoverably; KINSOL rebuilds the preconditioner once if it is not current, then stops with `KIN_LINSOLV_NO_RECOVERY`. |
| fixed-point iteration | KINFP ignores positive returns; the wrapper promotes `recoverable` to unrecoverable. |

Consequence for the slab residual: the inadmissible set may be reached by the
*full* Newton step (it is then handled by step halving), but a set that cuts
into the segment $[u,u+p]$ behind a feasible endpoint ends the solve. Protect
against that with (i) `KinsolOptions::constraints` (KINSOL cuts the step to 90 %
of the distance to the boundary *before* any evaluation), (ii) a residual that
is defined (possibly extrapolated) on the whole segment, or (iii) the
pseudo-transient fallback, whose shortened steps and step rejection restart from
the last accepted state. An `inadmissible_state` status is the cue for the time
loop to reduce the slab size.

### Pseudo-transient continuation fallback

`KinsolOptions::ptc` (`PtcOptions`) implements the second stage of the PLAN
globalization (line search first, PTC as fallback). Modes: `off` (default),
`fallback` (plain line-search/Newton solve first; if it does not converge, PTC
restarts from the initial guess), `only`. Newton strategies only.

PTC follows the flow $\mathrm{d}u/\mathrm{d}\tau=-D_u^{-1}D_fF(u)$ with
backward-Euler steps solved by a few KINSOL line-search Newton iterations:

$$F(u)+\frac{1}{\Delta\tau_k}M\,(u-u_k)=0,\qquad M=\mathrm{diag}(u_{scale,i}/f_{scale,i}),$$

and switched evolution relaxation (Kelley & Keyes 1998),
$\Delta\tau_{k+1}=\Delta\tau_k\,\|F(u_k)\|_2/\|F(u_{k+1})\|_2$, clamped to
$[\texttt{min\_dt\_ratio},\texttt{max\_dt\_growth}]\Delta\tau_k$. $M$ is the mass
matrix that makes the pseudo-time derivative consistent with the scaled variables
and residual. A step is rejected (restart from $u_k$, $\Delta\tau\leftarrow
\texttt{reject\_shrink}\,\Delta\tau$) if the inner solve fails or the true residual at the
result is non-finite or inadmissible. Whenever the residual has dropped by
`polish_reduction` since the last attempt, plain Newton (the configured
strategy) is tried from the PTC iterate ("polish"); a failed polish restores the
iterate. Convergence is the usual test $\|f_{scale}F\|_\infty\le$ `fnorm_tol`.
The shift is added by the wrapper to the residual (so the finite-difference
$Jv$ sees it), to a user `jac_times_vec`, and to the diagonal of the
block-Jacobi blocks; a user preconditioner learns it through
`prec_setup_shifted(u, f, shift)` (`shift` is empty outside PTC steps; a plain
`prec_setup` simply ignores it). `SolveResult::used_ptc` and `stats.ptc_*`
report what happened; all other counters are summed over every KINSOL call of
the solve. PTC is skipped when the first residual evaluation failed or a
callback returned `unrecoverable`. The test problem is $F=u^3-2u+2$ from
$u_0=0$: plain Newton cycles $0\leftrightarrow1$ (`KIN_MAXITER_REACHED`), the line
search stalls at the local minimum of $|F|$ (`KIN_LINSOLV_NO_RECOVERY`), PTC
reaches the root $-1.7693$ in 9 accepted steps.

### Path parameters of components

Iteration limits inside residual evaluations are path parameters in the sense of D24 §2:
they cannot change which iterate is accepted, every use is reported, and no test asserts a
tuned value.

| Component | Parameter | Value | At the limit |
|---|---|---|---|
| `jct::EulerNetwork` local star solve (`solve_star`, D63) | `NetworkOptions::star_max_iterations` | 200 Newton iterations | the port is inadmissible (D19): `CallbackStatus::inadmissible` in the residual, `recoverable` in J and J v; counted in `StarStatistics::at_limit` |
| | `NetworkOptions::star_max_halvings` | 64 step halvings per iteration | the iteration stops; the round-off test of the star rows decides (the iteration also stops at the first iterate that passes it, D88 §2.1) |

### Preconditioner and scaling hooks

- **User preconditioner**: `prec_setup`/`prec_setup_shifted` + `prec_solve`
  (e.g. the block-tridiagonal line solve of L1), exclusive with the block hooks.
  A NaN/Inf in $P^{-1}v$ is converted into a recoverable failure (see below).
- **Per-block Jacobian fill**: `block_jacobian_element(e, u, f, B)` is called
  for e = 0..m-1 on the zeroed row-major block; exclusive with
  `block_jacobian`. (Serial; element-local assembly and coloring-based
  finite-difference blocks can be built on it, threading is left to the client.)
- **Scaling**: `NonlinearProblem::scaling(u0, u_scale, f_scale)` is called at
  the start of every solve to recompute the scale vectors from the initial
  guess; or use the setters below.
- **Per-slab settings without re-creating the solver**: `set_fnorm_tol`,
  `set_scaled_step_tol`, `set_max_newton_step`, `set_max_iterations`,
  `set_u_scale`, `set_f_scale`, `set_ptc`, `set_block_lu`, `set_reuse`; they take effect at
  the next `solve()`. (KINSOL floors the maximum Newton step at 1: smaller
  positive values behave like 1.)

### Preconditioner reuse (WP-PERF, D52)

`KinsolOptions::reuse` (`PreconditionerReuse`; issues #108, #139, #154; ADR 0052 §4 and §5) lags
the preconditioner and never J v. A converged solve therefore passes the same KINSOL test (D16,
D24 §1). The iterate is not bitwise the one of a solve without reuse: both lie within the
stopping test. Every member is a **path parameter** (D24 §2). It is off in the verification
profile and in every gate. Results report it through the counters, and no test asserts a tuned
value. Each refresh rule is a count, never a tolerance:

| Member | Default | Production profile (harness) | Rule |
|---|---|---|---|
| `hold` | `false` | `true` | the next solve starts on the factors of the last setup (`KINSetNoInitSetup`), if that setup succeeded without a pseudo-transient shift and `invalidate_preconditioner()` was not called since |
| `krylov_budget` | 0 (off) | 10 (ADR 0052 §4.5, initial value) | a linear solve on a stale preconditioner may apply it at most `krylov_budget + 1` times (GMRES iterations plus the final application). The next application is a recoverable failure, and KINSOL sets up at the current iterate and repeats the linear solve |
| `refresh_on_failure` | `true` | `true` | a solve that started on held factors and is not `converged` is repeated once from its initial guess with a fresh setup, before any PTC fallback |

KINSOL's own refresh rules apply in every mode. It sets up every `max_setup_calls` iterations
(10), after a scaled step longer than 1.5 (`kin_sthrsh`), after a too-small step on a stale
preconditioner, and after a failed linear solve (`kinsol.c` `KINLinSolDrv`, `KINStop`).

`SolveStats` reports `held_starts`, `budget_refreshes` and `failure_refreshes`, and
`dg::MarchStats` sums them. `KinsolSolver::invalidate_preconditioner()` forgets the held
factors; call it when the system changes in a way the caller knows of (time step, topology,
troubled flags). `SlabSystem::invalidate_linearization()` drops the held linearizations of the
system (the shared scaling assembly and the Jacobian a held T is taken from); call both.
`dg::march_subcell` does so whenever it changes the flags, the start encoding or the slab size
(`halve_dt`).

**Shared linearization** (`dg::SlabSystem`, always on): the D17 scaling assembles J(u₀) for
T. A preconditioner setup at bitwise the same u factorizes that assembly instead of assembling
again. KINSOL's first setup of a solve is at u₀, so every slab saves one assembly, and results
are bitwise unchanged. `SlabSystem::linearization_stats()` counts assemblies, shared setups
and the source of T.

**Source of T** (`SlabSystem::ProblemOptions::scaling_source`, `MarchOptions::scaling_source`):
`recompute` (default) assembles J(u₀) at every solve, as D17 states. With `held`, T = |J_s| U(u₀),
where J_s is the unfactorized linearization of the last preconditioner setup; the factor of
ADR 0054 then takes T_i and T_f from that T, with B_f and U current. The ruling on #91
(ADR 0052 §6.4) decides whether that is allowed. A held T changes `f_scale`, the scaling of
KINSOL's stopping test, so it changes what is accepted: it is not a path parameter (D24 §2).
Until the ruling the harness measures both and the default stays `recompute`.

Benchmarks: `benchmarks/perf/` (`bench_perf`), run by the workflow `perf.yml`, which reports
and never gates (D42).

### Solver scaling (D17)

PLAN.md D17 (ADR 0017, assessment in issue #76): SI unknowns; two diagonal vectors at the
solver boundary, recomputed every slab from the slab-start state $u_0$ (the canonical
predictor) through the `scaling` hook:

$$u_{scale}=1/U,\qquad f_{scale,i}=1/S_i,\quad S_i=T_i\max\Bigl(\frac{B_f}{T_f},\;\frac{100\,\gamma_n}{u^{1/3}}\Bigr),\qquad T=|J(u_0)|\,U,$$

(ADR 0054, amending ADR 0017) with $U$ the magnitude of each unknown
($A\alpha_k\rho_k(1,c_k,c_k^2)$ for a fluid phase, `stdg::euler::magnitude`), $f$ the residual
field of row $i$ (one unknown field of a law over every element of every component of the solve
that carries the law; other unknown types are fields of their own), $B_f$ the largest predictor
residual $|F(u_0)|$ and $T_f$ the largest $T$ over the field (the ratio of the maxima, not the
maximum of the ratios; rows with $T_i=0$ enter neither and keep the scale 1),
$\gamma_n$ the rounding bound of one residual entry with the kernel's declared operation count
$n$, and 100 the inverse of KINSOL's initial-guess factor 0.01. With the default tolerances a
transient slab is solved to $u^{1/3}$ of its predictor residual, and a slab whose predictor
residual is at round-off ($|F_i|\le\gamma_nT_i$ for every row) is accepted at iteration 0 — and no
other slab is. No row is weighted by more than its own terms, so rows of uniform data next to a
jump no longer decide the line search (ADR 0054 §2). A quiet region shares the factor of the most
active rows of its field (ADR 0054 §4). The steady driver (`src/steady/driver.cpp`) uses the
same scale (ADR 0079): one field per unknown field of the law over the whole steady solve, node
mass and energy rows in the law's fields (D87), the replaced temperature rows of stagnant
branches one field, each level and calibration row a field of its own.
Wrapper support:

- `NonlinearProblem::ptc_mass` (hook, called after `scaling`) and `PtcOptions::mass`: the PTC
  mass matrix; D17 uses $\mathrm{diag}(T/U)$ instead of the default $u_{scale}/f_{scale}$, which
  would inherit $B$.
- `SolveStats::initial_guess_returns`: number of `KIN_INITIAL_GUESS_OK` returns (a slab that
  did not move); gate LM-3 asserts it is 0 in a slow ramp. It counts only KINSOL's own test
  $\|D_fF(u_0)\|_\infty\le0.01\,$`fnorm_tol` (`kinsol.c:1186`). A PTC phase that starts
  with the residual between $0.01\,$`fnorm_tol` and `fnorm_tol` is `converged` with
  `KIN_SUCCESS` and zero steps, and is not counted (D24, ADR 0024 §1).
- `SolveStatus::step_tolerance` (`converged()` is false): `KIN_STEP_LT_STPTOL` whose iterate
  fails KINSOL's residual test after a *full* Newton step (no backtrack in the last line
  search, no rejected residual evaluation, no constraints, step not capped by
  `max_newton_step`). It replaces the `converged_step` status proposed with D17, which D24 did
  not adopt (ADR 0024 §1). With the D17 floor the residual test is attainable down to a hundred
  times round-off, so this status points to a declared operation count that is too small or to
  a real stall. Any shortened step is `stalled`.

Tests: `test_solver_scaling` (formulas), `test_kinsol_d17` (counter, PTC entry between
$0.01\,$`fnorm_tol` and `fnorm_tol`, mass hook and option), `test_kinsol_robustness` (full step
→ `step_tolerance`, capped step → `stalled`), `test_kinsol_step_tolerance` (issue #101), and the
gates in `tests/verify/test_verify_lowmach.cpp` (docs/verification/L1.md LM-1, LM-3).

### Conditioning safeguards of the block LU

`BlockJacobi::factorize(BlockLuOptions)` (used by the wrapper with
`KinsolOptions::block_lu`) rejects a block, with the first rejected index in
`failed_block()`/`SolveResult::failed_block` and the reason in `BlockHealth`:

| `BlockHealth` | Test |
|---|---|
| `singular` | exactly zero or non-finite pivot (`lu_factor` `info != 0`) |
| `nonfinite` | NaN/Inf anywhere in the factors, e.g. in the strictly upper triangle, which no pivot test sees |
| `ill_conditioned` | pivot ratio $\max|U_{ii}|/\min|U_{ii}|>$ `max_pivot_ratio` (opt-in; default $0$ = report only, PLAN.md D16), or, with `estimate_condition`, reciprocal 1-norm condition estimate $<$ `min_rcond` |

With the default (report only), a pivot of $10^{-300}$ is accepted in setup and caught by the non-finite check on $P^{-1}v$ if the solve overflows. `reports()` gives
pivot ratio and (optional) rcond per block; `stats.max_block_pivot_ratio` and
`stats.min_block_rcond` the worst values over the setups of a solve. The rcond
estimate (Hager 1984, Higham 1988; the LAPACK `xGECON` algorithm) costs a few
$O(b^2)$ solves per block and is meant for diagnostics. The thresholds are
placeholders chosen without real data: issue #28 asks to revisit them when the
L1 element Jacobians exist.
Additionally, every preconditioner solve is scanned for NaN/Inf (`solve_checked`
for the block-Jacobi, the same check for a user `prec_solve`): a non-finite
$P^{-1}v$ is returned to KINSOL as recoverable, which makes the Krylov solver
fail with `SUNLS_PSOLVE_FAIL_REC`; `KINLinSolDrv` then rebuilds the
preconditioner once if it was not built in this iteration (the user's
`max_setup_calls > 1` case) and repeats the linear solve, otherwise the solve
ends with `KIN_LINSOLV_NO_RECOVERY`, reported as `preconditioner_failed`
(`stats.nonfinite_prec_solves`). The size checks in `lu_solve` are
debug-only (`NDEBUG` removes them); `BlockJacobi::solve_in_place` keeps its
single size check per call.

### Path parameters of the generic port thermodynamics (#166, D68 §4)

`jct::GenericThermo` inverts an EOS without closed forms by counted Newton loops
(`jct::InverseLimits`, docs/jct.md §6.4): at most `newton = 50` steps per map, each with at
most `halvings = 30` step halvings. They are path parameters: an accepted result satisfies the
round-off acceptance test independent of them, and each loop ends at the first iterate that passes it (D88 §2.1); hitting a limit makes the port invalid
(recoverable inadmissible state). Iteration counts are reported in `GenericThermo::stats()`.
The Colebrook loop of `euler::wall_friction` (WP-FRIC) is bounded at 200 steps in the same sense.

## Verification (tests/solver)

| Test | What it shows |
|---|---|
| `test_dense_lu` | LU vs manufactured solutions, $n$ up to 250; pivoting required/bounded multipliers; singular detection; variable-size block-Jacobi $P^{-1}(Px)=x$; NaN in the upper triangle caught by `lu_factor_checked`; pivot ratio of a $10^{-300}$ pivot; transposed solve; rcond estimate vs exact inverse ($n\le60$, never below the exact value, within 10x) and $\kappa_1(H_8)=3.387\cdot10^{10}$; per-block health reports and rcond-based rejection |
| `test_kinsol_basic` | 2×2 system with closed-form root; Broyden tridiagonal ($n=60$) with manufactured root: JFNK, block-Jacobi, exact $Jv$, SPFGMR; reuse/move; exceptions from residual, preconditioner setup, preconditioner solve and $Jv$ rethrown; singular block reported with its index; non-uniform `u_scale`/`f_scale` (variables 1.5e5 and 2e-3); unrecoverable status; input validation (incl. fixed point + constraints) |
| `test_kinsol_bratu` | 1D Bratu, closed-form solution: Krylov iterations with/without block-Jacobi; observed FD order 2.000; near the fold ($\lambda=3.4$) with SPFGMR |
| `test_kinsol_constraints` | $\ln|u|=\ln c$: unconstrained Newton converges to the spurious root $-c$, with `positive`/`nonnegative` constraints to $+c$, residual never evaluated at $u\le0$; infeasible guess rejected |
| `test_kinsol_robustness` | NaN in one component at the root, all-NaN, all-±Inf: `nonfinite_residual` after one evaluation (time-bounded); Inf after a Newton overshoot: rejected and recovered by step halving; NaN in a fixed-point map; `KIN_STEP_LT_STPTOL` after a full Newton step → `step_tolerance` (not converged), after a capped step → `stalled`, both with $\|D_fF\|_\infty$ recomputed at the returned iterate; $u_0=0$ with the default max step converges, with KINSOL's step cap (1) fails |
| `test_kinsol_globalization` | inadmissible full step halved (2 flagged evaluations, root 1/2); 6 halvings needed: `KIN_REPTD_SYSFUNC_ERR` after exactly 5; inadmissible initial guess; hole inside the line search: `KIN_SYSFUNC_FAIL`; cubic $u^3-2u+2$: Newton and line search fail, PTC fallback/only converge to $-1.76929$; PTC with JFNK, exact $Jv$, block-Jacobi (whole and per-block hook, identical iteration counts), shift-aware user preconditioner; scaled PTC; PTC failure reported; no PTC after a failed first evaluation; exceptions; scaling hook and setters; conditioning statistics; $10^{-300}$ pivot rejected with block index and reason; overflowing $P^{-1}v$ reported; NaN in $P^{-1}v$ cured by a rebuild |
| `test_kinsol_anderson` | Contractive fixed-point map: plain FP 2525 iterations, Anderson(3/5/10) 466/253/56; solution agrees with Newton within the a-posteriori contraction bound |
| `test_kinsol_step_tolerance` | Issue #101: $F=c(u+1)$, $u\ge0$, $u_0=10^{-12}$, `Strategy::newton`: the constraint path returns `KIN_STEP_LT_STPTOL` at an unevaluated iterate; $c=1$: not converged (`stalled`), `fnorm_inf` $=1$ recomputed; $c=3\cdot10^{-6}$: the iterate passes KINSOL's test, `converged`, `fnorm_inf` $=3\cdot10^{-6}$ |
| `test_kinsol_d17` | `initial_guess_returns` counts `KIN_INITIAL_GUESS_OK`; PTC entry: residual between $0.01\,$`fnorm_tol` and `fnorm_tol` → `converged`/`KIN_SUCCESS`, 0 steps, not counted; below $0.01\,$`fnorm_tol` → counted; PTC mass hook called once per solve with `PtcOptions::mass` preset, mass changes the PTC flow, invalid masses rejected |
| `test_kinsol_reuse` | `PreconditionerReuse`: no held start by default; `hold` starts later solves on held factors (no setup) and still converges by KINSOL's test; `invalidate_preconditioner()`; `krylov_budget` stops linear solves on stale factors and refreshes (setups counted by the callback); a held start that fails is repeated once with a fresh setup and converges, and without `refresh_on_failure` it is reported as failed; pseudo-transient (shifted) factors are not held |
| `test_solver_scaling` | D17 helper (`scaling.hpp`): $\gamma_n$, floor, group maxima, the field factor of ADR 0054, scale vectors entry by entry |

Bratu, $n=200$, $\lambda=1$, GMRES without restart, line search, preconditioner
rebuilt every Newton step, $\|F\|_{scaled}\le10^{-10}$:

| Preconditioner | Newton | Krylov |
|---|---|---|
| none | 6 | 734 |
| block-Jacobi, 20 blocks of 10 | 5 | 117 |
| block-Jacobi, 8 blocks of 25 | 5 | 52 |
| block-Jacobi, 4 blocks of 50 | 5 | 28 |
| one block (exact Jacobian) | 4 | 4 |

## References

- D.A. Knoll, D.E. Keyes, Jacobian-free Newton–Krylov methods: a survey of
  approaches and applications, J. Comput. Phys. 193 (2004) 357–397.
- H.F. Walker, P. Ni, Anderson acceleration for fixed-point iterations, SIAM J.
  Numer. Anal. 49 (2011) 1715–1735.
- A.C. Hindmarsh, P.N. Brown, K.E. Grant, S.L. Lee, R. Serban, D.E. Shumaker,
  C.S. Woodward, SUNDIALS: Suite of nonlinear and differential/algebraic
  equation solvers, ACM Trans. Math. Softw. 31 (2005) 363–396.
- C.T. Kelley, D.E. Keyes, Convergence analysis of pseudo-transient
  continuation, SIAM J. Numer. Anal. 35 (1998) 508–523.
- W.W. Hager, Condition estimates, SIAM J. Sci. Stat. Comput. 5 (1984)
  311–316.
- N.J. Higham, FORTRAN codes for estimating the one-norm of a real or complex
  matrix, with applications to condition estimation, ACM Trans. Math. Softw. 14
  (1988) 381–396.
- G.H. Golub, C.F. Van Loan, Matrix Computations, 4th ed., Johns Hopkins
  University Press, 2013 (Sec. 3.4, partial pivoting).
