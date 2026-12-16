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
  zero/non-finite pivot at step k).
- `block_jacobi.hpp` — `BlockJacobi`: block-diagonal matrix with possibly
  different block sizes, one contiguous array of row-major dense blocks;
  `block(e)`, `offset(e)`, `factorize()`, `solve_in_place(v)`.
- `kinsol_solver.hpp` — `NonlinearProblem`, `KinsolOptions`, `KinsolSolver`,
  `SolveResult`/`SolveStats`, `SolverError`, `CallbackStatus`, `constraint::`.

## Usage

```cpp
#include "stdg/solver/kinsol_solver.hpp"
namespace sv = stdg::solver;

sv::Context ctx;                       // one per thread of work; outlives solvers

sv::NonlinearProblem p;
p.size = n;                            // unknowns, element-block contiguous
p.residual = [&](std::span<const real> u, std::span<real> f) {
  assemble_residual(u, f);             // F(u); spans view KINSOL's vectors (no copy)
  return sv::CallbackStatus::ok;       // or ::recoverable (e.g. state not admissible)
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
opt.fnorm_tol = 1e-10;                          // on ||f_scale * F||_inf
opt.f_scale = ...; opt.u_scale = ...;           // make scaled F and u O(1)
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
  | `converged` | `KIN_SUCCESS`/`KIN_INITIAL_GUESS_OK` with finite residual norm, or `KIN_STEP_LT_STPTOL` with $\|D_fF\|_2\le$ `fnorm_tol` |
  | `stalled` | `KIN_STEP_LT_STPTOL` with the residual above the tolerance (step test fired first) |
  | `nonfinite_residual` | NaN/Inf in the residual that KINSOL could not step around; `nonfinite_index` = first bad component |
  | `preconditioner_failed` | preconditioner setup failed (`KIN_LSETUP_FAIL`); `failed_block` = first singular element block |
  | `failed` | any other KINSOL failure (`KIN_MAXITER_REACHED`, `KIN_LINESEARCH_NONCONV`, …) |

  `converged()` is `status == converged`; `flag` keeps the raw KINSOL flag,
  `message` the status, flag name and diagnostics, `fnorm_tol` the effective
  tolerance (KINSOL's default $u_{round}^{1/3}$ if not set). Non-convergence is
  not an exception because the time-slab driver must react to it
  (`throw_if_failed()` converts it). Invalid problem/options throw
  `stdg::contract_violation`; a SUNDIALS setup failure throws `SolverError`.
  `std::expected` was not used: Clang 18 with libstdc++ 13 (our CI pair) does
  not provide it.
  With SUNDIALS 7.9.0, `KINStop` tests the residual before the step, so a
  `KIN_STEP_LT_STPTOL` return always has $\|D_fF\|_\infty>$ `fnorm_tol`; in
  practice it is therefore always `stalled`.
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
  step and retry (up to 5 times). In the fixed-point strategy KINSOL 7.9.0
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

## Verification (tests/solver)

| Test | What it shows |
|---|---|
| `test_dense_lu` | LU vs manufactured solutions, $n$ up to 250; pivoting required/bounded multipliers; singular detection; variable-size block-Jacobi $P^{-1}(Px)=x$ |
| `test_kinsol_basic` | 2×2 system with closed-form root; Broyden tridiagonal ($n=60$) with manufactured root: JFNK, block-Jacobi, exact $Jv$, SPFGMR; reuse/move; exceptions from residual, preconditioner setup, preconditioner solve and $Jv$ rethrown; singular block reported with its index; non-uniform `u_scale`/`f_scale` (variables 1.5e5 and 2e-3); unrecoverable status; input validation (incl. fixed point + constraints) |
| `test_kinsol_bratu` | 1D Bratu, closed-form solution: Krylov iterations with/without block-Jacobi; observed FD order 2.000; near the fold ($\lambda=3.4$) with SPFGMR |
| `test_kinsol_constraints` | $\ln|u|=\ln c$: unconstrained Newton converges to the spurious root $-c$, with `positive`/`nonnegative` constraints to $+c$, residual never evaluated at $u\le0$; infeasible guess rejected |
| `test_kinsol_robustness` | NaN in one component at the root, all-NaN, all-±Inf: `nonfinite_residual` after one evaluation (time-bounded); Inf after a Newton overshoot: rejected and recovered by step halving; NaN in a fixed-point map; `KIN_STEP_LT_STPTOL` → `stalled`; $u_0=0$ with the default max step converges, with KINSOL's step cap (1) fails |
| `test_kinsol_anderson` | Contractive fixed-point map: plain FP 2525 iterations, Anderson(3/5/10) 466/253/56; solution agrees with Newton within the a-posteriori contraction bound |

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
- G.H. Golub, C.F. Van Loan, Matrix Computations, 4th ed., Johns Hopkins
  University Press, 2013 (Sec. 3.4, partial pivoting).
