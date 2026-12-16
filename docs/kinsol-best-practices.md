# KINSOL best practices and stdg audit

Scope: SUNDIALS KINSOL **v7.9.0** (the version pinned in `cmake/Sundials.cmake`), used by
stdg for implicit space-time Chebyshev DG slabs with Newton–Krylov (SPGMR/SPFGMR),
matrix-free exact $Jv$ and user block preconditioners. Binding rules: PLAN.md D16
(KINSOL default tolerances only) and D17 (SI unknowns, per-slab `u_scale`/`f_scale`,
ADR 0017).

## Sources and how they were used

| Source | Status |
|---|---|
| SUNDIALS v7.9.0 source, tag `v7.9.0` from github.com/LLNL/sundials (commit `312fc0f`, matches the pin): `src/kinsol/kinsol.c`, `kinsol_ls.c`, `kinsol_io.c`, `kinsol_impl.h`, `src/sunlinsol/spgmr/sunlinsol_spgmr.c`, `src/sunlinsol/spfgmr/sunlinsol_spfgmr.c`, `src/sundials/sundials_logger.c`, `CHANGELOG.md` | **Read.** Every behavioural statement below cites file:line in this tag. |
| KINSOL user guide, same tag (`doc/kinsol/guide/source/Usage/index.rst`, `Mathematics.rst`) | Read for return-code semantics and documented defaults. |
| SUNDIALS examples, same tag: `examples/kinsol/serial/kinFoodWeb_kry.c` (SPGMR, right block preconditioner, constraints) | Read. `examples/kinsol/parallel/kinFoodWeb_kry_p.c`, `kinFoodWeb_kry_bbd_p.c`: listed, **not read**. |
| Brown & Saad 1990, *Hybrid Krylov methods for nonlinear systems of equations*, SIAM J. Sci. Stat. Comput. 11:450–481, doi:10.1137/0911026 | Metadata and abstract checked on Crossref. **Full text not read**; the DQ increment attributed to it is quoted from the KINSOL source comment (`kinsol_ls.c:981`). |
| Eisenstat & Walker 1996, *Choosing the forcing terms in an inexact Newton method*, SIAM J. Sci. Comput. 17:16–32, doi:10.1137/0917003 | Crossref metadata and abstract. **Full text not read**; forcing-term formulas are from the KINSOL source (`KINForcingTerm`) and user guide. |
| Kelley 2003, *Solving Nonlinear Equations with Newton's Method*, SIAM, doi:10.1137/1.9780898718898 | Crossref metadata. **Not read** in this study; cited only as general reference. |
| Knoll & Keyes 2004, *Jacobian-free Newton–Krylov methods: a survey*, J. Comput. Phys. 193:357–397, doi:10.1016/j.jcp.2003.08.010 | Crossref metadata. **Full text not read.** |
| Hindmarsh et al. 2005, *SUNDIALS*, ACM TOMS 31:363–396, doi:10.1145/1089014.1089020 | Crossref metadata. **Full text not read.** |
| Kelley & Keyes 1998, *Convergence analysis of pseudo-transient continuation*, SIAM J. Numer. Anal. 35:508–523, doi:10.1137/S0036142996304796 | Crossref metadata and abstract. **Full text not read**; statements about the analysed iteration are marked as such. |

Where a statement relies on literature that was not read, it says so. Everything else is
from the pinned source and was checked line by line. One claim was also checked by
running code: the `KIN_STEP_LT_STPTOL` finding in the audit (A1).

---

## 1. Globalization

**Strategies** (`KINSol`, `kinsol.c:448-778`).

| Strategy | What the code does |
|---|---|
| `KIN_NONE` | `KINLinSolDrv` then `KINFullNewton` (`kinsol.c:1301-1419`): full step, capped to `mxnewtstep`, cut by constraints, halved on recoverable residual failure. |
| `KIN_LINESEARCH` | `KINLinSolDrv` then `KINLineSearch` (`kinsol.c:1448-1764`). |
| `KIN_FP` | `KINFP` (`kinsol.c:2453`), optional Anderson; no linear solver; constraints rejected (`kinsol.c:531-537`). |
| `KIN_PICARD` | `KINPicardAA` (`kinsol.c:2222`): needs a user Jacobian or user $Jv$ for the linear part (`kinsol_ls.c:1071-1078` rejects DQ for both). Not exposed by stdg. |

**Line search** (`KINLineSearch`):
- Sufficient decrease ("alpha") with $\alpha=10^{-4}$, curvature ("beta") with $\beta=0.9$ (`kinsol.c:1461-1462`). The merit function is $f_1=\tfrac12\|D_fF\|_2^2$. The slope is `sFdotJp` = $F^TD_f^2Jp$, computed in `kinLsSolve` (`kinsol_ls.c:1310-1330`).
- **Caveat:** the true $Jp$ (one extra $Jv$, `kinsol_ls.c:1317`) is formed only with Eisenstat–Walker choice 1. With `KIN_ETACONSTANT` or choice 2, `bb` still holds the right-hand side $-F$. The slope is then the model value $-\|D_fF\|^2$, which is exact only for an exact linear solve.
- Backtracking: a quadratic fit first, cubic fits afterwards. $\lambda$ is cut by at most a factor 10 per backtrack and by at least a factor 2 (`kinsol.c:1583-1617`). The loop stops with `STEP_TOO_SMALL` when $\lambda<\lambda_{\min}$, $\lambda_{\min}=$ `scsteptol`$/\|p/(1/u_{scale}+|u|)\|_\infty$ (`kinsol.c:1556-1641`).
- There is no fixed maximum number of backtracks; the bound is $\lambda_{\min}$. Beta-condition failures are counted, and the solve ends with `KIN_LINESEARCH_BCFAIL` after `mxnbcf` = 10 of them (`kinsol_impl.h:48`, `kinsol.c:679`).
- Expansion ($\lambda>1$) is tried only when the full step met alpha but not beta, $\lambda=1$, and the step is below `mxnewtstep` (`kinsol.c:1652-1680`).

**Maximum Newton step.**
- Default: `mxnewtstep` = $1000\,\|D_uu_0\|_2$, raised to at least 1 (`kinsol.c:1127-1134`). It is recomputed in every `KINSolInit` when the user value is 0 (`kinsol_io.c:681-705`). It is measured in the $D_u$-weighted L2 norm, so it scales with `u_scale`.
- `KIN_MXNEWT_5X_EXCEEDED` is returned after 5 consecutive steps longer than 0.99·`mxnewtstep` (`kinsol.c:1885-1889`).
- For $u_0=0$ the cap is 1 in scaled units. The stdg wrapper replaces this default with $1000\max(\|D_uu_0\|_2,\sqrt n)$ (`src/solver/kinsol_solver.cpp:409-420`).

**Restricted domain (residual undefined outside an admissible set).**
- Constraints (`KINConstraint`, `kinsol.c:1777-1802`) allow only the codes $\{0,\pm1,\pm2\}$, applied componentwise. If $u+p$ violates them, the step is scaled by `stepmul` = $0.9\min_i |u_i|/|p_i|$ over the violated components. The test is applied once, to the full step, before any residual evaluation (`kinsol.c:1325-1344`, `1488-1510`). The initial guess must satisfy them (`kinsol.c:1108-1116`).
- Recoverable residual failures (return > 0):
  - **At the initial guess:** `KIN_FIRST_SYSFUNC_ERR` (`kinsol.c:1179-1184`).
  - **At the full step** (both strategies): the step is halved and retried, at most `MAX_RECVR` = 5 times (`kinsol.c:136`, `1350-1376`, `1514-1542`), then `KIN_REPTD_SYSFUNC_ERR`.
  - **Inside the line search, after a feasible full step:** any non-zero return is `KIN_SYSFUNC_FAIL` (`kinsol.c:1627`, `1666`, `1698`, `1731`). The source comment (`kinsol.c:1435-1446`) gives the assumption: "Once we find a feasible pp, we assume that any update up to pp is feasible."
  - **Inside a DQ $Jv$:** the Krylov solve fails recoverably, and KINSOL re-runs the setup once (`kinsol.c:1277-1288`).
- Practice that follows from the code: the residual must be defined on the whole segment $[u,u+p]$ once $u+p$ has been accepted. Ways to ensure that:
  - make the residual **total**: extend it continuously outside the physical domain (D4 already extends the IF97 surrogates into metastable states);
  - protect it with constraints on unknowns whose sign *is* the admissibility condition;
  - or wrap the solve in a fallback that does not depend on the line search (PTC, §8).
- **stdg-specific:** stdg unknowns are Chebyshev coefficients. A sign constraint on a coefficient does not imply positivity of the function: $c_0>0$ is the cell mean only for the $T_0$ coefficient, and the higher coefficients have no sign condition. `KINSetConstraints` is therefore usable only for unknowns that are point values or means (0D volumes, kinetics, means). Positivity of $\alpha_k$ and $\rho_k$ in a DG element must come from the residual design (D6) or from PTC, not from KINSOL constraints.

## 2. Scaling

KINSOL receives `u_scale` ($D_u$) and `f_scale` ($D_f$) on every `KINSol` call (`kinsol.c:486-488`); both must be strictly positive (`kinsol.c:1051-1076`).

| Where | Scale used | Source |
|---|---|---|
| Stopping test $\|D_fF\|_\infty\le$ `fnormtol` | $D_f$, max norm | `kinsol.c:1851-1855`, `KINScFNorm` `kinsol.c:2046` |
| Initial-guess test $\|D_fF(u_0)\|_\infty\le 0.01\,$`fnormtol` | $D_f$ | `kinsol.c:1185-1190` |
| Step test, $\lambda_{\min}$: $\|\Delta u/(1/u_{scale}+|u|)\|_\infty$ | $D_u$ (relative to $\max(1/u_{scale},|u|)$) | `KINScSNorm` `kinsol.c:2059-2072`, `1864`, `1557` |
| `mxnewtstep`, step norm | $D_u$, L2 | `kinsol.c:1129`, `1311`, `1471` |
| Merit function, forcing term, linear tolerance | $D_f$, L2 | `kinsol.c:1547`, `630`, `KINForcingTerm` |
| Krylov: `SUNLinSolSetScalingVectors(LS, fscale, fscale)` | $D_f$ **as both $S_1$ and $S_2$** | `kinsol_ls.c:1104-1112` |
| DQ $Jv$ increment $\sigma$ | $D_u$ | `kinsol_ls.c:968-986` |
| `psetup`/`psolve` arguments | both, passed through | `kinsol_ls.c:664-666`, `699-701` |

Notes:
- **SPGMR with $S_1=S_2=D_f$.** SPGMR solves $\tilde A=S_1P_1^{-1}AP_2^{-1}S_2^{-1}$ (`sunlinsol_spgmr.c:641-713`). With right preconditioning only, $S_2^{-1}$ acts on $P_2x$, which has residual units. So $D_f$ is the dimensionally right choice there, and $D_u$ never enters the Krylov space. Because SPGMR supports scaling, `tol_fac` = 1 (`kinsol_ls.c:1133-1139`).
- The Krylov residual is measured in $\|D_f(\cdot)\|_2$, consistent with $\varepsilon=\eta\|D_fF\|_2$.
- **The roots and the exact Newton iterates do not depend on the scales.** The scales decide what "converged" means, what $\eta$ means, the line-search metric, $\sigma$, and `mxnewtstep`.
- **Interaction with D17** (ADR 0017):
  - `u_scale = 1/U`, with U the acoustic magnitude, sets the step test, `mxnewtstep` and $\sigma$.
  - `f_scale = 1/max(B, 100 γ_n T / u^{1/3})` sets every residual metric above.
  - At the canonical predictor $\|D_fF(u_0)\|_\infty\approx1$ when $B$ dominates. This is the regime KINSOL's constants assume: $\eta_0=0.5$, `mxnewtstep` = 1000, line search on $f_1$.
  - The factor 100 is the inverse of the 0.01 initial-guess factor (`kinsol.c:1186`). A predictor at the rounding level is therefore accepted without iterating, which is the stated intent.
  - **The PTC mass matrix is not a KINSOL concept.** It must not be built from `u_scale/f_scale`, because that would inherit $B$ (ADR 0017); see A4.
- KINSOL reads the scale vectors **by pointer**. `kinLsInitialize` (called from every `KINSolInit`, `kinsol.c:1198-1207`) re-attaches `kin_fscale` to SPGMR (`kinsol_ls.c:1104-1112`). Updating the contents of the same vectors before each `KINSol` is therefore safe, which is how the wrapper does it (`kinsol_solver.cpp:708-712`).

## 3. Stopping tests

- **Defaults** (`KINCreate`, `kinsol.c:303-304`; setters `kinsol_io.c:781-851`): `fnormtol` = $u_{round}^{1/3}\approx6.06\times10^{-6}$ and `scsteptol` = $u_{round}^{2/3}\approx3.67\times10^{-11}$, with $u_{round}$ = `SUN_UNIT_ROUNDOFF` = DBL_EPSILON. Passing 0 to either setter restores the default.
- **Order of tests** in `KINStop` (`kinsol.c:1821-1977`):
  1. `STEP_TOO_SMALL` from the step routine.
     - If the Jacobian/preconditioner data are not current, KINSOL forces a setup and retries the iteration (`RETRY_ITERATION`).
     - Otherwise it returns `KIN_STEP_LT_STPTOL` (KIN_NONE) or `KIN_LINESEARCH_NONCONV` (line search) (`kinsol.c:1829-1844`).
     - **This return happens before any residual test.**
  2. $\|D_fF(u_{new})\|_\infty\le$ `fnormtol`: `KIN_SUCCESS` (`kinsol.c:1855`).
  3. Scaled step $\le$ `scsteptol`: if the data are not current, KINSOL forces a setup and continues; otherwise it returns `KIN_STEP_LT_STPTOL` (`kinsol.c:1863-1877`).
  4. `mxiter` (default 200, `kinsol_impl.h:47`): `KIN_MAXITER_REACHED`.
  5. Five consecutive maximal steps: `KIN_MXNEWT_5X_EXCEEDED`.
- **Initial guess:** `KIN_INITIAL_GUESS_OK` if $\|D_fF(u_0)\|_\infty\le0.01$ `fnormtol` (`kinsol.c:1185-1190`). It is returned without a linear-solver initialization or setup, and with `nni` = 0.
- **What `KIN_STEP_LT_STPTOL` means.**
  - Through path 3: the residual test failed at that iterate, and the step was tiny with current preconditioner data.
  - Through path 1 (KIN_NONE with constraints, a constraint-cut step $\le$ `scsteptol`): **no residual was evaluated at the returned iterate.**
    - The returned `u` is $u+$`stepmul`$\cdot p$, never evaluated (`kinsol.c:1340-1342`, then `kinsol.c:705`).
    - `kin_fnorm` is set from the local `fnormp`, which is $-1$ if this happens in the first iteration (`kinsol.c:459`, `692`). Otherwise it is the norm at the previous iterate.
    - Reproduced with the pinned build, $F(u)=u+1$, $u\ge0$, $u_0=10^{-12}$: `KIN_STEP_LT_STPTOL`, `KINGetFuncNorm` = $-1$, $|F(u)|=1$.
  - The user guide (`Usage/index.rst:413`) says the iterate "may be an approximate solution", or the algorithm may be stalled.
- **Telling convergence from stagnation without gates (D16).**
  - Only `KIN_SUCCESS` and `KIN_INITIAL_GUESS_OK` certify $\|D_fF\|_\infty\le$ `fnormtol`. Everything else is "not certified".
  - Report rather than reject: (a) the residual **recomputed at the returned iterate**; (b) `KINGetStepLength` (`kinsol_io.c:1079`); (c) whether the last setup was current (implied by the return path); (d) `KINGetLastLinFlag` (`kinsol_ls.c:574`), which separates a converged linear solve from `SUNLS_RES_REDUCED` or `SUNLS_CONV_FAIL`.
  - ADR 0017 asks for exactly this: a distinct status for a step-tolerance stop after a full Newton step with current data, not "stalled" and not "converged".

## 4. Forcing terms

- **Default:** Eisenstat–Walker choice 1 (`KIN_ETACHOICE1`, `kinsol.c:305`).
- **Initial value:** $\eta_0=0.5$, set in **every** `KINSolInit` (`kinsol.c:1154`). Each new `KINSol` call (each slab, each PTC pseudo-step) therefore starts with a loose first linear solve.
- **Linear tolerance:** $\varepsilon_k=(\eta_k+u_{round})\|D_fF_k\|_2$, floored at $0.01\,$`fnormtol` unless `KINSetNoMinEps` (`kinsol.c:583-586`, `627-636`).
- **Choice 1** (`kinsol.c:1993-2004`): $\eta_{k}=\big|\|F_{k}\|-\|F_{k-1}+J_{k-1}p_{k-1}\|\big|/\|F_{k-1}\|$, all in the $D_f$-scaled L2 norm. The safeguard is $\eta_{k-1}^{(1+\sqrt5)/2}$, dropped when it is below 0.1 (`kinsol.c:1148`, `2022`).
  - The linear-model norm needs $Jp$. KINSOL computes it with **one extra $Jv$ per Newton iteration** (`kinsol_ls.c:1314-1326`), which counts in `KINGetNumJtimesEvals`.
- **Choice 2** (`kinsol.c:2008-2016`): $\eta_k=\gamma(\|F_k\|/\|F_{k-1}\|)^{\alpha}$ with $\gamma=0.9$, $\alpha=2$ (`kinsol.c:307-308`, `kinsol_io.c:516-557`). The safeguard is $\gamma\eta_{k-1}^\alpha$. No extra $Jv$.
- **Bounds for both:** $\eta\in[10^{-4},0.9]$ (`kinsol.c:1988-1990`, `2023-2025`).
- **Constant:** `KIN_ETACONSTANT` with default 0.1 (`kinsol.c:306`). The line search then uses the model slope (§1).
- **Effect on Newton counts.** Choices 1 and 2 give local superlinear convergence (Eisenstat–Walker, per the paper's abstract; full text not read). In practice a few more Newton iterations buy far fewer Krylov iterations far from the root.
  - With an exact $Jv$, choice 1's extra $Jv$ costs as much as one Krylov iteration. Choice 2 saves it, at the price of a model that ignores the actual linear residual.
  - A constant $\eta$ caps the rate at linear with factor ~$\eta$. Under D16 the 0.01·`fnormtol` floor keeps the final iterations from over-solving.

## 5. Jacobian-vector product and preconditioner

- **`KINSetJacTimesVecFn`** (`kinsol_ls.c:316-353`). The user `jtv(v, Jv, u, new_u, user_data)` replaces the DQ product. `user_data` is captured **at the time of the call**, so `KINSetUserData` must come first. The wrapper does that (`kinsol_solver.cpp:338` before `387-393`).
  - `new_u` is set true at the start of every linear solve (`kinsol_ls.c:1236`). The user routine sets it false once it has cached data for $u$.
  - Return values: > 0 is a recoverable ATimes failure, which gives one setup-and-retry; < 0 is unrecoverable (`kinsol_ls.c:1269-1300`).
- **DQ $Jv$** (`kinLsDQJtimes`, `kinsol_ls.c:947-1001`): forward difference with $\sigma=\mathrm{sign}(s)\sqrt{\text{relfunc}}\max(|s|,\|D_uv\|_1)/\|D_uv\|_2^2$, where $s=(D_uu)\cdot(D_uv)$ and relfunc = $u_{round}$ by default (`kinsol.c:302`, `KINSetRelErrFunc`). The comment attributes the formula to Brown & Saad 1990, p. 469.
  - The increment depends on $D_u$ only. A residual whose rounding level is far above $u_{round}|F|$ (EOS surrogates, padded quadrature) needs `KINSetRelErrFunc`. stdg uses the exact $Jv$ by default (`march.hpp:24`), so this matters only for studies.
  - DQ residual calls count in `KINGetNumLinFuncEvals`, not in `KINGetNumFuncEvals`.
- **When the preconditioner setup runs** (`KINLinSolDrv`, `kinsol.c:1239-1290`). Setup runs when `sthrsh` > 1.5. `sthrsh` is set to 2:
  - at the start of every `KINSol`, unless `KINSetNoInitSetup(SUNTRUE)` (`kinsol.c:578-579`);
  - when `nni - nnilset >= msbset` (default 10, `kinsol_impl.h:49`; `kinsol.c:1244-1248`);
  - after a recoverable linear-solve failure with stale data (`kinsol.c:1279-1288`);
  - on `STEP_TOO_SMALL` or a small step with stale data (`kinsol.c:1829-1834`, `1868-1872`).
  
  With an inexact (Krylov) solver, KINStop also sets `sthrsh` to the scaled step length (`kinsol.c:1898`). A scaled step longer than 1.5 therefore forces a setup on the next iteration. **This is KINSOL's "no fresh setup" logic:** data are reused until the step is large, `msbset` is reached, or a failure needs fresh data.
  - A failing setup (any non-zero return, recoverable or not) ends the solve with `KIN_LSETUP_FAIL` (`kinsol.c:1260`); KINSOL never retries a setup.
- **`KINSetMaxSubSetupCalls` (msbsetsub, default 5), `KINSetNoResMon`, `KINSetResMonParams`** apply to residual monitoring of *modified* Newton with a direct solver only. With any iterative linear solver `KINSolInit` forces `noResMon` = true (`kinsol.c:1156-1158`), so they have **no effect** for stdg.
- **Lagged reuse across solves.** KINSOL itself reuses data *within* one `KINSol` call. Across calls (slabs) it rebuilds unless `KINSetNoInitSetup`.
  - The user `psetup` may also decide internally to keep factors. stdg's `precond::JacobianReuse::across_solves` does this (`include/stdg/precond/reuse.hpp`).
  - The block-Jacobi path of the wrapper refactorizes on every setup.
- **`psolve`.** > 0 is recoverable: one setup-and-retry if the data were stale, otherwise `KIN_LINSOLV_NO_RECOVERY`. < 0 gives `KIN_LSOLVE_FAIL` (`kinsol_ls.c:1269-1300`, `kinsol.c:1277-1282`). KINSOL supports **right preconditioning only**; `tol` and `lr` are not passed to the user `psolve` (`kinsol_ls.c:696-701`).

## 6. Krylov

- **SPGMR defaults** (`sunlinsol_spgmr.h:44-46`): `maxl` = 5, 0 restarts, modified Gram–Schmidt. SPFGMR has the same defaults (`sunlinsol_spfgmr.h:43-45`). KINSOL always starts from $x_0=0$ with the zero-guess flag set (`kinsol_ls.c:1228-1233`).
- **Non-convergence:**
  - If the residual was reduced, SPGMR returns `SUNLS_RES_REDUCED` (801, `sunlinsol_spgmr.c:919`). **KINSOL accepts that step** (`kinsol_ls.c:1269`) and counts it in `KINGetNumLinConvFails`.
  - If the residual was not reduced, `SUNLS_CONV_FAIL` (802) is treated as recoverable: one setup-and-retry, then `KIN_LINSOLV_NO_RECOVERY`.
  - `SUNLS_GS_FAIL` is negative, which gives `KIN_LSOLVE_FAIL`.
- **SPGMR vs SPFGMR.** SPFGMR stores the preconditioned vectors $Z_j=P^{-1}V_j$. It is required when $P^{-1}$ changes between Krylov iterations: an inner iterative solve, an inexact Schur complement, or a preconditioner with adaptive internal tolerances. A fixed factorization (block-Jacobi LU, block-tridiagonal line solve, the network Schur solve with direct inner factors) is a fixed linear operator, and SPGMR is correct and cheaper (half the vector storage).
- **Gram–Schmidt.** Modified GS is the default. Classical GS (`SUNLinSol_SPGMRSetGSType`) has fewer synchronization points, which is irrelevant for serial v1 (D11). Keep MGS.
- **maxl and restarts.** Not tolerances. They trade memory for robustness and are outside D16. With $\eta\ge10^{-4}$ and a good block preconditioner, small `maxl` with restarts is usually enough. Report `KINGetNumLinIters` per Newton iteration and `KINGetNumLinConvFails` to see when it is not.

## 7. Return codes and diagnostics

Return codes of `KINSol` in 7.9.0 (`include/kinsol/kinsol.h`; user guide `Usage/index.rst:405-430`):

| Code | Meaning | Recoverable by the caller? |
|---|---|---|
| `KIN_SUCCESS` (0) | $\|D_fF\|_\infty\le$ fnormtol | converged |
| `KIN_INITIAL_GUESS_OK` (1) | $\|D_fF(u_0)\|_\infty\le0.01$ fnormtol | converged (count separately) |
| `KIN_STEP_LT_STPTOL` (2) | step test; residual **not** certified; may be an unevaluated iterate (§3) | not converged; report |
| `KIN_LINESEARCH_NONCONV` | $\lambda<\lambda_{\min}$, or a constraint-cut step too small | retry: PTC, smaller dt |
| `KIN_MAXITER_REACHED` | `mxiter` | retry |
| `KIN_MXNEWT_5X_EXCEEDED` | 5 maximal steps | retry; inspect `mxnewtstep` |
| `KIN_LINESEARCH_BCFAIL` | > `mxnbcf` beta failures | retry |
| `KIN_LINSOLV_NO_RECOVERY` | recoverable psolve/ATimes/Krylov failure with current data | retry (PTC shifts the matrix) |
| `KIN_LSETUP_FAIL`, `KIN_LSOLVE_FAIL` | setup failed / unrecoverable solve failure | usually fatal for this slab |
| `KIN_SYSFUNC_FAIL` | unrecoverable residual failure, **or any failure inside the line search** | retry from the last iterate with PTC or a smaller dt |
| `KIN_FIRST_SYSFUNC_ERR` | recoverable failure at $u_0$ | fix the guess |
| `KIN_REPTD_SYSFUNC_ERR` | 5 halvings of the full step failed | retry |
| `KIN_MEM_NULL`, `KIN_ILL_INPUT`, `KIN_NO_MALLOC`, `KIN_MEM_FAIL`, `KIN_LINIT_FAIL` | setup errors | fatal |

After every `KINSol`, the iterate in `u` is the last *accepted* one (`kinsol.c:705`), except in the constraint path of §3.

**Statistics worth reporting per solve:**
- nonlinear: `KINGetNumNonlinSolvIters`, `KINGetNumFuncEvals`, `KINGetNumBacktrackOps`, `KINGetNumBetaCondFails`, `KINGetFuncNorm`, `KINGetStepLength`;
- linear: `KINGetNumLinIters`, `KINGetNumLinConvFails`, `KINGetNumLinFuncEvals`, `KINGetNumJtimesEvals`, `KINGetNumPrecEvals`, `KINGetNumPrecSolves`, `KINGetLastLinFlag`.

`KINPrintAllStats(kmem, FILE*, SUN_OUTPUTFORMAT_CSV)` (`kinsol_io.c:1124-1180`) prints all of them in one call and is the cheapest log line per slab.

All counters are reset in every `KINSolInit` (`kinsol.c:1162-1164`) and in `kinLsInitialize` (`kinsol_ls.c:1083`). Per-solve values therefore need no differencing, which the wrapper relies on.

## 8. Pseudo-transient continuation and steady states

- **What KINSOL offers.** No PTC. Its globalizations are the line search and the step cap; Anderson acceleration is for fixed-point maps. KINSOL also provides the pieces PTC needs: per-call scales, `KINSetNoInitSetup`, the `psetup` hook with $(u, D_u, F, D_f)$, and per-call counters. Everything else must be built around it, which `stdg::solver` does (`PtcOptions`, `kinsol_solver.cpp:568-684`).
- **Literature** (Kelley & Keyes 1998; abstract read, full text not read).
  - PTC is proposed for steady states of time-dependent PDEs because line search and trust region "often stagnate at local minima".
  - The paper proves convergence for "a generic form of Ψtc". To my understanding, without having checked the text, that form is one linearized step per pseudo-time step with switched evolution relaxation (SER) for $\delta_k$.
  - stdg takes up to `inner_iterations` (5) line-search Newton iterations per pseudo step, with a fresh setup and $\eta_0=0.5$ each time (§4, §5). This is a deviation from the analysed form and should be a recorded decision (Decision requested P2 in the PR).
- **Mass matrix.** ADR 0017 fixes it as diag(T/U) (dimensionless, of the order of the CFL number). The wrapper uses diag(`u_scale/f_scale`) (`kinsol_solver.cpp:575`), which under D17 inherits $B$; see A4.
- **Steady state of the APR1400 plant (D10, L8).** Two routes are compatible with D16/D17:
  1. *Physical time marching to steady state.* The space-time slab is itself an implicit time step with a physical mass matrix. Grow $\Delta t$ with SER on the slab-start residual.
     - D17 already provides the indicator: **$B$, the residual of the canonical predictor, is the steady residual of the slab.**
     - Under D17 scaling, a slab is accepted at the initial guess (`KIN_INITIAL_GUESS_OK`) exactly when $B\le\gamma_nT$, i.e. when the state is steady to the rounding level of the residual (ADR 0017, Consequences).
     - "Steady state reached" can therefore be defined without a hand-picked threshold: a slab returns `KIN_INITIAL_GUESS_OK`.
     - Recommended reporting per slab: $\|B\|$ per component and field, the initial-guess flag, and $\Delta t$.
  2. *Direct steady solve with PTC on the steady residual* $F_{ss}(u)=0$, using the existing PTC driver with the T/U mass.
     - It reaches the steady state in fewer residual evaluations when the transient is long and stiff.
     - It needs a steady-state residual (no time slab) as a separate `NonlinearProblem`.
  
  Matching DCD steady values to < 1 % is a physics and closure question. The solver contribution is only to certify that the computed state is a steady state of the discrete model to rounding (route 1), so that the remaining difference is attributable to the model.

## 9. SUNDIALS 6.x → 7.x points the wrapper must respect

From `CHANGELOG.md` (release v7.0.0, lines 1039ff.) and the source:
- `SUNContext` is mandatory for every constructor (`KINCreate(ctx)`, `N_VNew_*`, `SUNLinSol_*`). `SUNContext_Create` takes a `SUNComm`; pass `SUN_COMM_NULL` without MPI (CHANGELOG 1121-1143). The wrapper does this (`src/solver/context.cpp:13`).
- `realtype` and `booleantype` were removed; use `sunrealtype` and `sunbooleantype` (CHANGELOG 1062-1066). The wrapper does this.
- `KINSetErrHandlerFn` and `KINSetErrFile` were removed in favour of the `SUNErrCode` handler stack (`SUNContext_PushErrHandler`) (CHANGELOG 1071-1074). The wrapper clears the default stderr handler and records the last message (`context.cpp:17-19`).
- `KINSetInfoFile` and the print levels were deprecated in favour of `SUNLogger` (CHANGELOG 1640-1648).
  - KINSOL's per-iteration trace (`KINPrintInfo`: nni, nfe, fnorm, $\lambda$, eps, Krylov iterations) is compiled in only when `SUNDIALS_LOGGING_LEVEL >= 3` (e.g. `kinsol.c:712`, `1215`; `kinsol_ls.c:1251`).
  - The project build has level 2 (WARNING; `_deps/sundials-build/include/sundials/sundials_config.h:111`).
  - The trace can be routed to a file with `SUNLOGGER_INFO_FILENAME` (`sundials_logger.c:319`) or `SUNLogger_SetInfoFilename`.
- `KINGetReturnFlagName` returns `malloc`'d memory (`kinsol_io.c:1191`); the caller must `free` it. The wrapper does (`kinsol_solver.cpp:229-234`).
- 7.4.0 allows `KINSetMAA` and `KINSetNumMaxIters` after `KINInit` (CHANGELOG 472-475). The wrapper relies on this for `KINSetNumMaxIters` per call.

---

## stdg audit

Audited at `claude/serene-cray-nyaihk` @ `bcc0f1b`:
- `include/stdg/solver/kinsol_solver.hpp`, `src/solver/kinsol_solver.cpp`, `src/solver/context.cpp`, `docs/solver.md`;
- `include/stdg/dg/march.hpp`, `include/stdg/dg/slab_system.hpp`, `src/dg/slab_system.cpp`, `include/stdg/dg/scalar_slab.hpp`, `include/stdg/precond/reuse.hpp`;
- open PR #67 (`include/stdg/dg/system_slab.hpp` at `claude/l1-euler-slab`).

Priorities:
- **P0**: wrong result reported as success, or a binding-rule violation on a production path.
- **P1**: required by an accepted ADR or needed for the L1 gate or the APR1400 steady state.
- **P2**: missed feature or diagnostics.
- **P3**: documentation.

### A1 (P0) `KIN_STEP_LT_STPTOL` can be reported as `converged` with an unevaluated iterate (#101)

`classify` (`src/solver/kinsol_solver.cpp:486-489`) maps `KIN_STEP_LT_STPTOL` to `converged` when `KINGetFuncNorm` ≤ `fnorm_tol`.
- **Normal path:** KINStop tests the max norm first (`kinsol.c:1855`), and the L2 norm is at least the max norm, so the branch is unreachable.
- **Constraint path:** with `Strategy::newton` and constraints, a constraint-cut step ≤ `scsteptol` in the first iteration returns `KIN_STEP_LT_STPTOL` with `kin_fnorm` = −1 and an **unevaluated** `u` (§3).
- **Verified** by compiling the current wrapper against the pinned build: $F(u)=u+1$, $u\ge0$, $u_0=10^{-12}$ gives `status=converged`, `fnorm=-1`, $|F(u)|=1$.
- `docs/solver.md:103` and `:119-120` ("in practice it is therefore always stalled") are wrong for this path.

Fix (`src/solver/kinsol_solver.cpp`, `classify` and `run_kinsol`):
- never classify `KIN_STEP_LT_STPTOL` as converged;
- re-evaluate $F$ at the returned `u` (one residual call), and store both the recomputed $\|D_fF\|_\infty$ and $\|D_fF\|_2$ in `SolveStats`;
- add the status ADR 0017 asks for:

```cpp
// kinsol_solver.cpp, classify(): replace the KIN_STEP_LT_STPTOL branch
} else if (r.flag == KIN_STEP_LT_STPTOL) {
  r.status = !finite ? SolveStatus::nonfinite_residual : SolveStatus::step_tolerance;  // new
}
// run_kinsol(): after KINSol, for any flag other than KIN_SUCCESS/KIN_INITIAL_GUESS_OK,
// re-evaluate F(u) via eval_true() and set acc.fnorm / acc.fnorm_inf from it.
```

### A2 (P0 for L1) D17 scaling is not applied to systems: `SystemSlab` (PR #67) runs with unit scales (#102)

`SlabComponent::scaling` has a no-op default (`include/stdg/dg/slab_system.hpp:86-87`). `SystemSlab` (PR #67) does not override it, so the wrapper keeps the scales it was constructed with: all ones (`kinsol_solver.cpp:332-333`). The Euler slab is therefore stopped at $\|F\|_\infty\le6\times10^{-6}$ in raw SI residual units, which:
- violates D16 ("scaling defined by the discretization") and D17;
- makes `scsteptol` an absolute step of $3.7\times10^{-11}$ in Pa·m² and similar units.

Fix:
1. Make the scaling an explicit part of the component contract: a pure virtual, or `SlabSystem::problem` calls `expects` that every component provides it. The silent no-op is the defect.
2. Implement ADR 0017 in the L1-E scaling layer:
   - `u_scale` from `magnitude(state)`;
   - `f_scale = 1/max(B, 100 γ_n T/u^{1/3})`, with $B$ = residual of the predictor, $T=|J|U$, and $n$ declared by the kernel.
   
   Sketch for `SystemSlab<Law,...>::scaling(u0, self, us, fs)`: compute $U$ per element and field from `Law::magnitude`. Evaluate `residual(u0)` to get $B$ (u0 is the canonical predictor). Form the row sums of `element_jacobian` times $U$ to get $T$.
3. Until then, PR #67 should state that its KINSOL results are unscaled and not D16-conformant.

### A3 (P1) A component cannot report an inadmissible state (#103)

`SlabComponent::residual` returns `void` (`slab_system.hpp:66`), and `SlabSystem::problem` always returns `CallbackStatus::ok` (`src/dg/slab_system.cpp:46-49`). Consequences:
- A negative density or an out-of-range surrogate argument cannot reach KINSOL as a recoverable failure. Only a NaN does, through the wrapper's scan, or a thrown exception, which ends the solve.
- The wrapper's carefully documented recoverable path (step halving at the full step, `KIN_REPTD_SYSFUNC_ERR`, PTC fallback) is unreachable from the DG layer.

Fix (`include/stdg/dg/slab_system.hpp`, `src/dg/slab_system.cpp`):

```cpp
// slab_system.hpp
virtual solver::CallbackStatus residual(const SlabState& u, index_t self, std::span<real> r) const = 0;
// slab_system.cpp
p.residual = [this](auto u, auto f) {
  for (...) if (auto st = comp_[c]->residual(s, ci, slice(f, ci)); st != CallbackStatus::ok) return st;
  return CallbackStatus::ok;
};
```

Admissibility is "exactly invalid" in the D16 sense: negative $\rho$, $\alpha\notin[0,1]$, a surrogate argument outside its box. It is not a threshold.
- Positivity of Chebyshev-coefficient unknowns cannot be delegated to `KINSetConstraints` (§1).
- Because KINSOL treats line-search trial failures as fatal, the residual should stay total (extended) wherever possible. Report `inadmissible` only where no extension exists.

### A4 (P1) PTC mass matrix is diag(u_scale/f_scale), ADR 0017 requires diag(T/U) (#104)

`run_ptc` (`kinsol_solver.cpp:575`) builds `mass[i] = us[i]/fsc[i]`. Under D17 $1/f_{scale}=\max(B,\dots)$, so the pseudo-time step would depend on how far the predictor is from the solution, which ADR 0017 rejects.

Fix (`include/stdg/solver/kinsol_solver.hpp`, `src/solver/kinsol_solver.cpp`):
- add an optional `std::vector<real> ptc_mass` (or a hook `PtcMassHook(u0, mass)`) to `NonlinearProblem`, filled by the scaling layer with $T_i/U_i$;
- fall back to the current formula only when it is absent, and report which one was used;
- this also closes the #74 item "PTC uses the unit-weighted mass".

### A5 (P1) Initial-guess returns are not counted; the steady-state indicator is not exposed (#105)

ADR 0017 requires counting `KIN_INITIAL_GUESS_OK` returns, and gate LM-3 depends on it. `SolveStats` has no such field. `march()` (`include/stdg/dg/march.hpp:70-96`) records Newton and Krylov counts but not the initial-guess return or $B$.

Fix:
- `SolveStats::initial_guess_ok` (0/1, summed over PTC sub-calls);
- `MarchStats::initial_guess_slabs`;
- an `on_slab` diagnostic that receives the `SolveResult` (flag, `fnorm`, step length) as well as `U`.

For the APR1400 steady state (§8), "a slab accepted at the initial guess" is the D16-conformant steady-state certificate.

### A6 (P2) `march()` stops at the first failed slab; no recovery path (#106)

`march` breaks on the first non-converged slab (`march.hpp:80-84`). `MarchOptions::kinsol.ptc` defaults to `off`.
- With `KIN_SYSFUNC_FAIL` from an inadmissible line-search trial point (§1) or `KIN_LINESEARCH_NONCONV`, the run ends.
- A driver for long transients and for marching to steady state needs a recovery: restore $u^n$, then retry with PTC fallback or with a smaller $\Delta t$. That is a policy, not a tolerance.

Fix: add `MarchOptions::on_failure = {stop, ptc_retry, halve_dt}`. `halve_dt` is a structural factor 1/2, like KINSOL's own `MAX_RECVR` halving, with the number of retries reported. See Decision requested P1.

### A7 (P2) Diagnostics: step length, last linear flag, per-iteration trace (#107)

- `run_kinsol` (`kinsol_solver.cpp:439-458`) does not collect `KINGetStepLength` or `KINGetLastLinFlag`. Without them, `RES_REDUCED`-accepted steps and stalls cannot be told apart in a log.
- The project builds SUNDIALS with logging level 2, so KINSOL's own per-iteration trace (`KINPrintInfo`) is compiled out.

Fix:
- add both fields to `SolveStats`;
- add a CMake option `STDG_SUNDIALS_LOGGING_LEVEL` (default 2; 3 for diagnosis) in `cmake/Sundials.cmake` that sets `SUNDIALS_LOGGING_LEVEL`, and document `SUNLOGGER_INFO_FILENAME`;
- optionally, a `KinsolSolver::print_stats(FILE*)` that calls `KINPrintAllStats` in CSV form.

### A8 (P2) Lagged preconditioner reuse across slabs for the block-Jacobi path (#108)

KINSOL forces a setup at the start of every `KINSol` (`kinsol.c:578-579`). The wrapper's block-Jacobi path reassembles and refactorizes on every setup (`kinsol_solver.cpp:141-175`), including the first iteration of each slab. `precond::JacobianReuse::across_solves` solves this for the network preconditioner only.

Fix: either expose `KinsolOptions::no_init_setup` (`KINSetNoInitSetup`), valid only when $\Delta t$ and the PTC shift are unchanged, or give the block-Jacobi path the same `JacobianReuse` policy. Either way, report reuse counts. Not a tolerance, so D16 is unaffected.

### A9 (P3) Constant forcing term with line search uses the model slope (#109)

With `eta_constant > 0` and `Strategy::line_search`, `sFdotJp` = $-\|D_fF\|^2$ rather than $F^TD_f^2Jp$ (`kinsol_ls.c:1314-1330`), so the Armijo test uses the exact-Newton slope with an inexact step. Document this in `docs/solver.md` (KinsolOptions::eta_constant) and in the header comment. No behaviour change.

### A10 (P3) Settings that have no effect with Krylov (#109)

`KINSetMaxSubSetupCalls`, `KINSetNoResMon` and `KINSetResMonParams` have no effect with Krylov (`kinsol.c:1156-1158`). The wrapper correctly does not expose them. `docs/solver.md` should say so, so that nobody adds them as "tuning".

### Conformance summary

| Rule | Status |
|---|---|
| D16 default tolerances | Library defaults are used: `fnorm_tol` and `scaled_step_tol` ≤ 0 map to KINSOL's 0 (`kinsol_solver.cpp:714-717`). PtcOptions numbers (growth 100, shrink 0.1/0.25, 5 inner iterations) are algorithm parameters, not stopping tolerances, but they are hand-picked and undocumented under D16. See Decision requested P2. A1 is a D16 violation (a non-certified result reported as converged). |
| D17 per-slab scaling | Hook exists and is called per solve (`kinsol_solver.cpp:708-712`). Scalar slab: provisional formula (L0 gate caveat). Systems (PR #67): **not applied** (A2). PTC mass: **not ADR 0017** (A4). Initial-guess count: **missing** (A5). |
| 7.x API | Conformant (§9). |

### Correction to an earlier statement

The task brief cites the recoverable-error behaviour as "issue #43". In the repository that behaviour is tracked in #74 (L0 gate follow-ups, item "KINSOL cannot back off from an inadmissible line-search trial point"); #43 is the L1 tracking issue.
