# Steady-state driver (`stdg::steady`, WP-SS)

Work package WP-SS (issue #88). The driver finds a steady state as a root of the steady residual. It certifies the root, calibrates the class C parameters as equations, runs the null transient, and writes the evidence file that the acceptance checker reads.

- Theory: T8 (`docs/theory/T8-steady-state.md`, PR #123; requirements R1–R13).
- Decisions: D16, D17, D21, D22, D24, D26, D28, D29, D45–D49 (PLAN.md).
- Acceptance checker: WP-ACC (`app/apr1400/validation/acceptance.md`, PR #111).

| Header | Content |
|---|---|
| `include/stdg/steady/system.hpp` | `SteadySystem`: the interface of a steady residual G(w; θ) with exact Jacobians and D17 magnitudes |
| `include/stdg/steady/slab_steady.hpp` | `SlabSteady`: a `SystemSlab` pipe as a `SteadySystem`; `slab_parameter_column`; `face_flux` (numerical face flux with derivatives) |
| `include/stdg/steady/driver.hpp` | `SteadyDriver`: continuation, certificate, sensitivity, staged calibration, rank check; `jacobi_svd` |
| `include/stdg/steady/null_transient.hpp` | Δt_c, z*_N, and the null transient of a slab |
| `include/stdg/steady/evidence.hpp` | The results file in the WP-ACC format |
| `src/steady/` | Compiled part (driver, results-file writer) |

## 1. Steady residual

R1 is met with no second physics code path. For the constant predictor U = e₀ ⊗ w with u^prev = w, the slab residual is (Δt/2) G(w) in the T₀ rows and zero in every other row (T8 Prop. 2.1(a)). `SlabSteady` uses Δt = 2, so the T₀ rows are G(w) itself.

- **Time part.** In those rows the time part is L_τ(0,0) w − l⁻₀ w. It cancels exactly, because the two coefficients are the same double. The constructor checks this.
- **Jacobian.** The Jacobian is dR/dU restricted to the T₀ rows and the T₀ columns, minus l⁻₀ I (T8 Prop. 2.2 at a τ-constant state). It is assembled exactly from the slab's element and coupling blocks into the `BlockLine` of a `precond::NetworkMatrix`.
- **Parameter columns.** G_θk = ∂G/∂θ_k is the T₀ rows of a slab whose law is the derivative of the source with respect to θ_k (`slab_parameter_column`).
- **Magnitudes.** The D17 magnitudes are those of the slab at w. This is the "scaling at the state itself" of T8 Def. 5.1.

Unknown layout: w is the slab trace, Chebyshev coefficients in ξ ordered [element][component][degree].

## 2. Bordered system and D17 scaling

The driver solves for x = [w | λ | θ]:

- **λ.** One multiplier per `Border`. A closed system has the mass invariant c^T G ≡ 0 (T8 Prop. 3.1), so its Jacobian is singular at every state. The border adds a source column b with multiplier λ and a level row c′w = level (T8 Prop. 3.2). The bordered matrix is regular iff l^T b ≠ 0 and c′n ≠ 0, and λ = 0 at the root.
  - The pair (b, c′) is constant for the life of a driver (D46). A state-dependent column is evaluated at the declaration state and frozen, because Prop. 3.2 is proved for a constant b.
  - A border declares its invariant l (`Border::invariant`; for the total-mass row, l = c′). At every certificate the driver reports λ and its bound Σ_i |l_i|(|H_i| + γ_n T_i)/|l^T b|. A state above the bound is not a root of G and is `not_certified` (D46).
  - Regularity is checked by the rank check (§6), not assumed.
- **θ.** The class C parameters (D21). They are unknowns in stage 2 of the calibration only, with the rows c_j(w, θ) − ȳ_j (T8 (8.1)).

The D17 scaling is computed at the initial guess of every KINSOL solve:

- **U.** For w, `SteadySystem::magnitude`. For θ_k, the declared magnitude (D28 registry field `magnitude`, T8 Rem. 8.10 item 3). For λ_k, min_i T^w_i/|b_ki| over the rows with b_ki ≠ 0, with T^w = |J|U_w the field row magnitudes (D46). Then T^w_i ≤ T_i ≤ 2T^w_i on every field row. λ has no physical size, so no magnitude is declared for it.
- **T.** T = |J| U over the whole bordered Jacobian (`NetworkMatrix::abs_apply`).
- **Fields.** One residual field per unknown field of the law over the whole system (`SteadySystem::residual_fields`; for `SlabSteady` one per law component, the same in every element). Each level row and each calibration row is a field of its own (ADR 0079).
- **B.** B_f = max |H_i| and T_f = max T_i over each field at x0.
- **n.** The system's operation count, or the number of terms of a level row if that is larger.

Then `u_scale` = 1/U, `f_scale`_i = 1/S_i with S_i = T_i max(B_f/T_f, 100 γ_n/u^{1/3}) (ADR 0054, D79), and the PTC mass is diag(T/U). For a field of one row this is max(|H_i|, 100 γ_n T_i/u^{1/3}), ADR 0017. The certificate holds exactly when |H_i| ≤ γ_n T_i on every row (ADR 0054 §3). The shifted problem of the continuation has row sizes T(1 + 1/Δτ) and the same B_i = T_i B_f/T_f. KINSOL tolerances are never set (D16).

**Linear algebra (D26, T8 R10).** The bordered Jacobian is assembled exactly as a `NetworkMatrix`: the system's pipes and nodes, with λ and θ as its globals. `NetworkSolver` factorizes it: one `BlockLine` per pipe and a dense Schur complement on the border. For a one-dimensional network this is the exact line solve with borders of T7 Props. 3.2 and 3.3. It serves as KINSOL's preconditioner, so GMRES needs one iteration while the factors are current. The same matrix gives the exact J v. This is T8 Prop. 8.11 with P_J = J. D47 accepts it for D26 §4: the block-triangular form of Prop. 8.12 with a frozen Σ̃ is not needed for a network that `NetworkSolver` factorizes directly.

**Factorization report (D26 §4, T8 R10, D47).** Every factorization is recorded as a `PivotReport`:

- the relative smallest pivot of each pipe's line LU, min|U_kk|/max|U_kk| over the worst element block of the line (the inverse of `FactorStats::max_pivot_ratio`);
- the relative smallest pivot of the Schur complement LU on the border, on the same definition (the inverse of `NetworkStats::schur_pivot_ratio`), and its size;
- the failed pipe and a failed Schur complement (zero or non-finite pivot);
- whether the factorization was shifted, and its Δτ.

The figures are reported, not judged, except a zero or non-finite pivot. `ContinuationReport::pivots` holds the last factorization of the continuation (the last pseudo steps), `Certificate::pivots` the last factorization of the certificate solves (none if the first solve returns at the initial guess), and `CalibrationReport::stage2_pivots` the last factorization of stage 2. Krylov iterations per Newton iteration are `SolveCounts::krylov_per_newton()`.

## 3. Continuation (stage 1)

`SteadyDriver::continuation(w, opt)` freezes the parameters (stage 1). It runs one of the candidates of D26, then the certificate, and the certificate decides acceptance (D24 §6). Both candidates use, in every pseudo step k, the mass M = diag(T/U) and the D17 scaling of the shifted problem G(u) + M(u − u_k)/Δτ, both computed at u_k: row magnitudes T(1 + 1/Δτ), B from G(u_k) (D26 §1, T8 R2).

- **`Continuation::algorithm_4_8`** (the default, D45). T8 Alg. 4.8:
  - Δτ₀ = ½.
  - One default KINSOL solve of the shifted problem per pseudo step.
  - The shift is dropped when u_k already passes the initial-guess test of the shifted problem.
  - After a failed solve Δτ is halved. After an accepted step Δτ is multiplied by max(1, 1/(2√Θ)), with Θ the linearization defect of T8 Prop. 4.4 (one J·δ).
  - Status `stalled` if Δτ ρ < u^{2/3}.
  - No cap on Δτ or its growth, and no polish phase. An optional cap on the pseudo steps, `max_pseudo_steps`, is a listed path parameter and is off by default.
- **`Continuation::wrapper`.** The step law of the KINSOL wrapper's PTC (`solver::PtcOptions`), run by the driver so that the scaling and the mass are those of u_k in every step (option (a) of the review of PR #145; `stdg/solver` is not changed):
  - Δτ₀ = max(1, ‖u_scale u₀‖_∞)/‖f_scale G(u₀)‖_∞ unless `initial_dt` is set, capped by `max_dt`.
  - Each pseudo step is one KINSOL line-search solve of the shifted problem with at most `inner_iterations` Newton iterations. It is accepted if KINSOL returns `KIN_SUCCESS`, `KIN_INITIAL_GUESS_OK`, `KIN_MAXITER_REACHED` or `KIN_STEP_LT_STPTOL` and G is evaluable at the result. After a rejected step Δτ is multiplied by `reject_shrink`; after more than `max_rejections` consecutive rejections the run fails.
  - SER: Δτ is multiplied by ‖f_scale G(u_k)‖₂/‖f_scale G(u_{k+1})‖₂, clamped to [`min_dt_ratio`, `max_dt_growth`], with both norms in the unshifted D17 scaling of u_k.
  - Converged when ‖f_scale G‖_∞ ≤ fnorm_tol in the unshifted D17 scaling at the iterate. A Newton polish (at most `polish_iterations`, unshifted, D17 scaling at the iterate) is tried each time ‖f_scale G‖₂ has fallen by `polish_reduction`.
  - Status `failed` at `max_steps`.

`ContinuationReport::counts.residuals` counts every evaluation of the residual, KINSOL's and the driver's (scaling, step tests), so that the candidates are compared on equal terms.

### Measured comparison (T8 R4, D26 Q1, D45)

Closed loop of `tests/steady` started from rest (§8), N = 3, K = 10 and 20 elements, `PtcOptions` defaults for the wrapper. The table is printed by `test_steady_loop`, case `loop_from_rest_candidates`. A wrapper run that ends at `max_steps` is repeated once with the cap lifted (D45); those rows ran with `STDG_STEADY_LIFTED_CAP=20000`, 100 times the default cap.

| Candidate | K | Status | Pseudo steps | Rejected | Newton | Residuals | Krylov | Final Δτ | ‖f_scale(u₀) G‖_∞ at the end |
|---|---|---|---|---|---|---|---|---|---|
| wrapper, `inner_iterations` 1 | 10 | failed (`max_steps`) | 200 | 0 | 200 | 1205 | 200 | 5.9 × 10⁻² | 2.6 × 10² |
| same, cap lifted | 10 | failed (cap 20000) | 20000 | 19 | 739 | 101194 | 20019 | 2.8 × 10⁻¹⁴ | 4.4 × 10⁵ |
| wrapper, `inner_iterations` 5 | 10 | failed (`max_steps`) | 200 | 0 | 201 | 1205 | 201 | 5.9 × 10⁻² | 2.6 × 10² |
| same, cap lifted | 10 | failed (cap 20000) | 20000 | 19 | 969 | 101182 | 20258 | 2.7 × 10⁻¹⁴ | 4.4 × 10⁵ |
| T8 Alg. 4.8 | 10 | certified | 40 | 0 | 145 | 307 | 202 | 5.8 × 10¹⁰ | |
| wrapper, `inner_iterations` 1 | 20 | failed (`max_steps`) | 200 | 0 | 200 | 1205 | 200 | 3.0 × 10⁻² | 7.5 × 10¹ |
| same, cap lifted | 20 | failed (cap 20000) | 20000 | 19 | 1864 | 102594 | 20019 | 1.7 × 10⁻¹⁴ | 6.3 × 10⁷ |
| wrapper, `inner_iterations` 5 | 20 | failed (`max_steps`) | 200 | 0 | 201 | 1205 | 201 | 3.0 × 10⁻² | 7.5 × 10¹ |
| same, cap lifted | 20 | failed (cap 20000) | 20000 | 19 | 2383 | 102624 | 20536 | 1.7 × 10⁻¹⁴ | 6.3 × 10⁷ |
| T8 Alg. 4.8 | 20 | certified | 47 | 0 | 173 | 363 | 246 | 4.1 × 10¹⁰ | |

The last column is the residual at the end of the continuation in the D17 scaling of the start state (1 at u₀). Every certificate after a failed wrapper run is `not_certified`: its first solve fails with an inadmissible state.

- **What the conforming runs show.** Along the wrapper's path the residual grows: by a factor 2.6 × 10² (K = 10) and 75 (K = 20) in the first 200 steps, and by 4.4 × 10⁵ and 6.3 × 10⁷ in 20000. SER answers the growth by shrinking Δτ, to below 10⁻¹³ after 20000 steps, where a step no longer moves the state (Newton iterations < pseudo steps: most steps return at the initial guess). The runs do not separate the step law from the path that the mass diag(T/U) gives at small Δτ. Algorithm 4.8 starts at Δτ = ½ and grows Δτ by the linearization defect, and certifies the loop from rest at both resolutions with one certificate solve. On the open pipe it needs 10 to 11 pseudo steps.
- **Criterion of D45.** Algorithm 4.8 is `certified` at both resolutions, and no wrapper candidate is: criterion (a) holds, so `algorithm_4_8` is the default.
- **Earlier rows.** The table at `1cd1d7f` ran the wrapper as the solver's PTC with the unshifted scaling and the mass of the state at rest for all pseudo steps (frozen scaling, not a D26 candidate). Its 20000-step statement (Δτ 2.5 × 10⁻⁴, scaled residual 7 × 10⁴) was made in that form; the conforming measurement above replaces it.

## 4. Certificate

`certify(w)` makes repeated default KINSOL solves of the stage 1 system. Each solve starts from the result of the previous one, with the scaling recomputed there, and the loop ends when a solve returns `KIN_INITIAL_GUESS_OK` (T8 Def. 5.1; D24 §6).

- **Bound.** At most r + 2 calls, where r = max over fields of ⌈3 ln(B_f/(100 γ_n T_f))/ln(1/u)⌉ at the start (T8 Prop. 5.2).
- **Statuses.** `certified`. `not_certified`: the bound was reached, a solve did not converge, or a multiplier λ is above its bound (D46, §2).
- **Reported.** `calls` (WP-ACC `repeated_solves`), `max_scaled_residual` = max_i |H_i|/(γ_n T_i), λ with its bound, and the factorization report (§2).

`probe(w)` makes one such call on a copy of w and changes nothing.

## 5. Staged calibration (T8 Alg. 8.7)

`calibrate(w)` starts from a stage 1 state w with the parameters at θ₀.

1. **Sensitivity.** `sensitivity()` computes Σ = c_θ − c_w J⁻¹ G_θ (T8 Prop. 8.1) from p solves with the factorized bordered field Jacobian. It also gives the scaled form Σ_jk U_θk/s_j, with s_j the D21 scale of target j, its singular values, and the sign check against `expected_sign` (T8 Rem. 8.10 item 4).
2. **Rank rule.** The rule of D26 is applied to the scaled Σ: a zero or non-finite pivot, or σ_min ≤ γ_n σ_max. If it holds, the calibration is `unsolvable` and nothing is iterated (issue #88, acceptance 3). If `jacobi_svd` reaches its sweep cap (`jacobi_max_sweeps`, a resource limit listed as a path parameter, D49), the singular values are not available (`Sensitivity::evaluated` false): only the pivot test applies, stage 2 proceeds, and the report message says so.
3. **Stage 2.** The bordered system with θ as unknowns is solved by the certificate loop of §4, without pseudo-time.
4. **Fallback.** If a solve does not converge, the driver follows the target path ȳ(s) = y₀ + s(ȳ − y₀). From the last certified point it attempts the whole remaining interval and halves the increment after each failure. Status `stalled` once the increment is below u^{2/3}.
5. **Report.** θ, admissibility per parameter (D28: finite and inside the declared interval, compared exactly), y₀ (the uncalibrated prediction), Σ, the path, the failed solves, the certificate and the counters. Parameters are not constrained in the solve (T8 Rem. 8.10 item 1).
6. **Stage 2 linear solves (D26 §4, D47).** `stage2_pivots` (the last factorization of stage 2, §2) and `counts.krylov_per_newton()`. Measured on the loop (`loop_calibration_recovers_K`):

   | K | Relative smallest pivot, pipe | Relative smallest pivot, Schur complement (14 × 14) | Newton | Krylov | Krylov per Newton |
   |---|---|---|---|---|---|
   | 10 | 3.3 × 10⁻⁹ | 3.1 × 10⁻¹² | 17 | 36 | 2.1 |
   | 20 | 4.6 × 10⁻⁹ | 1.4 × 10⁻¹² | 11 | 44 | 4.0 |

   More than one Krylov iteration per Newton iteration means that GMRES ran with factors from an earlier Newton iterate (KINSOL rebuilds the preconditioner every `max_setup_calls` = 10 iterations, its default).

Flows in targets are numerical face fluxes (T8 Rem. 7.3, R8), computed with `steady::face_flux`. The simultaneous variant (T8 Rem. 8.8) is not implemented. It is an option, not the default (D26 Q3).

## 6. Rank check and null transient

`rank_check(w)` implements T8 R9 / D26 Q5 with the method of record of D89 (ADR 0089, SS-RANK, issue #189). "D17-scaled" in D26 §5 means T⁻¹JU (D49): `f_scale` is not used, because its floor B belongs to a residual, not to the matrix.

**Method (`rank_svd.hpp`, `rank_svd.cpp`).**

1. Ĵ = T⁻¹JU is reduced to upper bidiagonal form B by Householder reflections from both sides (Golub–Kahan), dense, column-major, transformations not accumulated; about (8/3)n³ flops, memory 8n² bytes.
2. σ_min and σ_max of B by bisection with Sturm counts on the Golub–Kahan tridiagonal (zero diagonal, off-diagonals d₁, e₁, d₂, …; eigenvalues ±σᵢ). The start interval is [0, M(1+8u)] with M the largest absolute row or column sum of B; bisection stops when the ends are neighbouring floating-point numbers. No sweep cap, no tolerance: the method cannot end without values.
3. The result is an enclosure σ̃ ± δ, one δ for both values.
4. The singular vector of σ_min is obtained by inverse iteration on ĴᵀĴ with the LU factors of the pivot test (two triangular solve pairs per step, at most `inverse_iteration_max_steps` = 50 steps, stop when ρ changes by less than 1e-8 relative); ρ = ‖Ĵv‖/‖v‖ is reported. Fixed start vector: the run is reproducible. If the pivot test failed there are no factors: the vector comes from `jacobi_svd` if it converges (and `RankOptions::refine` is on), else it is not available.

**Table (ADR 0089 §4).** γ_n is that of the operation count of the system.

| Outcome | Condition |
|---|---|
| deficient | a pivot is zero or not finite, or σ̃_min ≤ γ_n σ̃_max (ADR 0026 §5, on the computed values) |
| regular | no pivot failure and σ̃_min − δ > γ_n (σ̃_max + δ) |
| not evaluated | neither |

- `RankReport::outcome` is the table, `evaluated` is false exactly for "not evaluated", `deficient` then reports the pivot test alone. σ̃_min, σ̃_max, δ and `sigma_min_lower` = σ̃_min − δ are reported in every case.
- **B of ADR 0082 §3 uses σ̃_min − δ** and exists only for a `regular` outcome (`StagnationReport::sigma_min` holds σ̃_min − δ, NaN otherwise). "Not evaluated" fails tests (c) and (d) of ADR 0082 and no gate passes on it.
- **Refinement in the band.** If the outcome is "not evaluated" and `RankOptions::refine` (`NetworkSteadyOptions::rank_refine`) is on, `jacobi_svd` runs on Ĵ with its cap `jacobi_max_sweeps`; if it converges its values are used with the same table and with δ_J below (`method` = "jacobi"); if it reaches its cap the outcome stays "not evaluated". Its pair threshold is the formula of ADR 0090: it rotates a column pair while |a_i . a_j| > eps sqrt(rows) |a_i| |a_j| (the rounding of an inner product of `rows` terms, ADR 0090; a formula, not an option, and not raised further to obtain a verdict). The switch is a resource choice: it can turn a verdict into "not evaluated" and nothing else. `jacobi_svd` is also the test oracle.
- **Guard (ADR 0089 §3.3).** ρ ≥ σ̃_min − δ − 2γ_{n+3}‖Ĵ‖_F must hold (ρ is an upper bound of σ_min up to the rounding of one product). If not, the enclosure is contradicted: the outcome is "not evaluated", `guard_violated` is set, and it is a defect of the routine.
- **Reported:** method, σ̃_min, σ̃_max, δ, ratio, γ_n, outcome, ρ, inverse-iteration steps, whether the refinement ran and how it ended (sweeps), the wall time of the reduction and of the whole check, the largest components of the vector.
- `Sensitivity` (stage 2, ADR 0049 §3) uses the same routine and table.
- **Scope.** Dense, offline only (ADR 0053), for the M1 model and smaller; larger models need the structured enclosure of ADR 0089 §6. `rank_check(w, true)` checks the stage 2 Jacobian (T8 (8.1)).

**Derivation of δ (D16).** The full derivation with every constant is the header comment of `src/steady/rank_svd.cpp`; this is its summary. u = ε/2, γ_k = ku/(1−ku).

- *Reduction.* One Householder reflector of order p (computed v, τ from the computed norm; no cancellation in α − β) satisfies: applied to a vector y, the computed result differs from the exact reflector P = I − 2vvᵀ/vᵀv of the computed v by at most (2γ_{p+2} + 14u + 2.01γ_p + 6u)‖y‖ ≤ 4γ_{p+8}‖y‖ (three terms: τ‖v‖² − 2 from the rounded norm, the dot product vᵀy, three roundings of the update); the column that is set to (β, 0, …) instead of being applied differs from Px by at most 5γ_{p+2} + 25u ≤ 6γ_{p+8} of ‖x‖. Take ε_p = 6γ_{p+8} for each of the 2n − 1 reflectors (order 1: exact). The error of step k is at most ε_k‖A_k‖_F with ‖A_{k+1}‖_F ≤ (1+ε_k)‖A_k‖_F, so with S = Σε_k (checked ≤ ½, otherwise no enclosure) B = Qᵀ(Ĵ+E)P with ‖E‖_F ≤ (e^S − 1)‖Ĵ‖_F ≤ S e^S‖Ĵ‖_F. Weyl: |σᵢ(Ĵ+E) − σᵢ(Ĵ)| ≤ ‖E‖₂ ≤ ‖E‖_F. δ_red = S e^S F(1+16u) + 10⁻¹⁵⁰, F the computed upper bound of ‖Ĵ‖_F.
- *Sturm counts.* The computed count at x is the exact count of a Golub–Kahan tridiagonal with off-diagonals perturbed by at most 2u relative (rounding of b², the division and the subtraction), so within ξ = 4u(1+4u)max|bᵢ| + 4√(denorm_min) + pivmin of the exact one (Weyl); pivmin = safmin·max(1, max b²) is the replacement of an exact zero pivot. With lo, hi the final neighbouring numbers, σ ∈ [lo − ξ, hi + ξ], so the midpoint has error ≤ (hi − lo)/2 + ξ ≈ 4uσ_max.
- *Total* δ = δ_red + max over the two values of the bisection error, plus 3u‖Ĵ‖_F for the rounding of the D17 scaling that formed the stored matrix (added by `rank_check`). Tiny non-zero Sturm pivots need no replacement: the perturbation argument holds for every non-zero q.
- *Jacobi.* δ_J = 32u·s(n−1)√(n/2)·F + 2σ̃_max((n−1)(ε√m + 2γ_{m+2}) + γ_{m+2}) with s the number of sweeps run: the rotation errors (16u‖pair‖ each, s·n(n−1)/2 rotations, Cauchy–Schwarz), plus the termination criterion on the computed dot products, pair threshold ε√m (D90, ADR 0090; Ostrowski) and the column norms; +∞ outside its validity limit. **Known limitation:** δ_J is a norm-wise bound (absolute, ∝ ‖Ĵ‖_F), not the high relative accuracy of one-sided Jacobi; in the band the refinement therefore resolves toward `deficient` only (σ̃_min ≤ γ_nσ̃_max), rarely toward `regular`. No redesign in SS-RANK.

**ADR 0089 §3.2 estimate.** The ADR gave "1e-8 to 1e-7 at n = 2351 from memory". With the constants above S = 3.7·10⁻⁹ at n = 2351, so δ_red = 3.7·10⁻⁹ F: at the worst-case F = √n (unit absolute row sums, T8 Prop. 4.1(a)) 1.8·10⁻⁷, slightly above the ADR's range (a factor 1.8 above its top; the factor 6 of ε_p is honest, not tight; the sharp first-order constant 3pu would give 9·10⁻⁸); at the measured F = 1.25 of a dense random D17-like matrix 4.6·10⁻⁹. The growth with n² and the order of magnitude are confirmed; the range is slightly low for the worst-case F and high for typical F. Either way δ is far below 6·10⁻⁵ and above γ_nσ_max (1.3·10⁻¹¹ × σ_max).

**Measured (SS-RANK, one dense random matrix with unit absolute row sums, n = 2351; reported, never asserted).** See the pull request of issue #189 for host, build and times.

`null_transient(ctx, slab, w, speed, quantities, opt)` implements T8 R11 / Rem. 6.4 / D26. It marches the slab from the certified state with frozen parameters.

- **Slab size.** Δt_c = min_e Δs_e / max_k |u_k|_e over the elements with flow.
- **Time degree.** The slab's.
- **Duration.** Supplied by the caller (D21: ten times the longest reference time).
- **Reported:** Δt_c, N_t, z*_{N_t}, the largest visible growth rate z*_{N_t}/Δt_c, the duration, the slabs, the initial-guess returns and the largest absolute drift of every named quantity.

`visible_growth_limit<N>()` computes z*_N, the end of the interval where |R_{N,N+1}(z)| > 1 (T8 Rem. 6.3). It reproduces T8's 6, 11.84, 19.16 for N = 1, 2, 3. Growth rates above z*/Δt_c are not tested by the null transient.

## 7. Results file

`steady::to_json` and `steady::write_json` write the format of `app/apr1400/validation/acceptance.md` (PR #111). The file holds:

- `quantities`;
- `calibrated`, with `value` and `admissible`;
- `steady_state.certificate`, with `status`, `repeated_solves` and `max_scaled_residual`;
- `steady_state.null_transient`, with `duration`, `reference_times`, `slab_size`, `time_degree`, `max_visible_growth_rate`, `slabs`, `initial_guess_returns` and `drift`;
- `solver_report` (top level, not read by the checker): the driver outcome, the certificate's factorization report with λ and its bound, and the stage 2 factorization report with Krylov iterations per Newton iteration (D47).

Certificate statuses (D48, D28 §5): the writer writes only `certified`, `not_certified` and `stalled`. A run that ended `failed` or `unsolvable` writes the certificate of the state it describes, or `not_certified` if it has none (`calls` = 0; then `max_scaled_residual` is `null`). `null` means "not available". A null transient that was not run is written as `"null_transient": null`. The outcome itself (any `Status`) is `solver_report.outcome`.

The file written by `test_steady_loop`, with its IDs renamed to DCD IDs, was read by `acceptance.py` from PR #111. The checker printed the section 4.4 line with every figure, and judged the duration against 10 × `loop_transit`.

## 8. Tests (`tests/steady/`)

The test network (`loop_case.hpp`, `cases.hpp`) is ideal-gas quasi-1D Euler (`dg::EulerLaw`, the L1-A kernels) on one `SystemSlab` pipe. Its sources are given as stationary fields: wall friction, a calibrated form loss, a pump force with its work, a heater, and a cooler to a sink temperature.

| Test | What it shows |
|---|---|
| `pipe_friction_heat_source` | An open pipe (mass-flow inlet, pressure outlet, friction and a heat source), certified from a uniform start. Its mass and energy balances close to the round-off bound Σ ω_i (\|G_i\| + γ_n T_i) of the certified rows. The pressure converges to the steady Fanno–Rayleigh ODE solution (RK4, shooting) with observed order 4.0 at N = 3 (K = 10, 20, 40). Probe certified; rank check regular. |
| `loop_from_rest_candidates` | The comparison table of §3 (the cap-lifted rows with `STDG_STEADY_LIFTED_CAP` set); Algorithm 4.8 certifies from rest at K = 10 and 20. |
| `loop_balances_close` | Closed loop: the integrals of the mass, momentum and energy sources over the loop vanish to their round-off bound; the face mass flow is uniform; \|λ\| is below its round-off bound (T8 Prop. 3.2); the flow direction is reported (R13). |
| `loop_certificate_behaviour` | A certified state is certified by `probe`. A perturbed state is not, and `certify` recovers it within the bound of Prop. 5.2. |
| `loop_calibration_recovers_K` | The flow of the K* = 1 state is the target. From K₀ = 0.5, stage 2 recovers K* within the round-off bound √n γ_n (msr_c + msr_*)/σ_min of the scaled stage 2 Jacobian (measured 1.7 × 10⁻¹² against a bound of 4.9 × 10⁻¹⁰ at K = 10). The sign check passes and the result is admissible. The stage 2 factorization report of §5 is printed; a zero or non-finite pivot fails the test. |
| `loop_calibration_two_resolutions` | R12: one target, calibrated at K = 10 and 20; θ is reported. |
| `loop_unsolvable_calibration` | A parameter that acts nowhere gives Σ = 0, so the result is `unsolvable` with zero solves and w is unchanged. |
| `test_rank_svd` | SS-RANK (ADR 0089 §8): the enclosure σ̃ ± δ against the Jacobi oracle (|σ̃ − σ_J| ≤ δ + δ_J) on Gaussian, graded, banded, tall and wide matrices with n ≤ 200; against matrices UΣVᵀ with known σ, condition 1e2 to 1e14; rank-deficient matrices (σ̃_min ≤ δ); the three outcomes of the table where it says; direct and Jacobi verdicts never contradict. No time, count or step number is asserted. |
| `loop_rank_check` | The loop without its border is rank deficient (Prop. 3.1); with the border it is not. |
| `visible_growth_limits` | z*₁, z*₂, z*₃ against T8 Rem. 6.3. |
| `loop_null_transient_and_evidence` | Null transient over ten loop transit times. Every slab returns at the initial guess (T8 Prop. 5.3) and every drift is exactly zero. The results file is written. |
| `evidence_every_outcome` | D48: a results file for every driver outcome (`certified`, `not_certified`, `failed`, `unsolvable`, `stalled`). Only the three certificate statuses are written; `failed` and `unsolvable` write `not_certified`, with `max_scaled_residual` `null` when there is no certificate. |

No test sets or asserts a solver tolerance. Bounds are round-off bounds derived from D17 quantities (D16).

## 9. Follow-ups

- **WP-JCT integration.** Done in WP-NSS (section 10).
- **Simultaneous calibration variant** (T8 Rem. 8.8), as an option.
- **Null transient: retry of a failed slab.** The null transient does not yet retry a failed slab with the PTC fallback of `march()` (D24). From a certified state no slab iterates (Prop. 5.3).
- **Rank check at plant size.** It is dense. For the plant (WP-S2) an iterative σ_min estimate on the `NetworkSolver` factors is the candidate.

## 10. Network steady residual (`network_steady.hpp`, WP-NSS, issue #168)

`steady::NetworkSteady<Net>` is the `SteadySystem` of a `jct::EulerNetwork` (P3 of ADR 0068 §5). It is offline (ADR 0053) and generic over the network type, so the law-generic network of P1 plugs in.

**Residual.** It is built as in `SlabSteady` (T8 Prop. 2.1(a)): at the constant predictor e₀ ⊗ w, with slab start w and dt = 2, the T₀ rows of `Net::residual` are G(w). For a pipe, w is the slab trace [e][c][a]. For a volume or pump node, w is (ρ_J, E_J) and the row is −(1/V) times the net inflow. An open end has no unknowns. There is no second physics path.
- The slab start is written exactly by `Net::set_slab_start(e₀ ⊗ w)` (D83, ADR 0083 §4). Direct junctions and critical-flow junctions are rejected.
- **No clock or statistics side effects** (review N2, resolved by #179). `set_slab_start` writes what `accept` writes and nothing else: the network clock, the star statistics (`sign_changes` included) and the counters of the port thermodynamics are unchanged by any evaluation. Two effects remain:
  - dt is set to 2, and the slab start is left at the *last evaluated* state, not the caller's w. A caller that runs a transient from w (the null transient) calls `load(w)` first;
  - boundary data that depend on time are still rejected by the constructor: a steady state needs steady data (ADR 0083 §4).

**Jacobian.** The exact network Jacobian at e₀ ⊗ w, restricted to the T₀ rows and columns, with −l⁻₀ on the diagonal of the pipe and node unknowns. It is recomputed on every call, so every certificate solve uses a fresh linearization (D24, D45).

**Parameters.** A setter is paired with one column per parameter (`NetworkParameterColumn`, the derivative of the slab residual); the T₀ rows are taken.
- A D33 port loss coefficient: `network_loss_setter` writes it with `EulerNetwork::set_port_loss` (D83) on the one network, and `network_loss_column` gives its column (`loss_derivative`; with one argument less, k_in and k_out together). The loss-column test sets K on one network and checks that the clock and the star statistics do not change.
- A class C parameter of the pipe law (P1, `dg::EulerSourceLaw::Parameters`): the law reads θ from its storage, which the setter writes; `network_source_column` gives the column (`EulerNetwork::parameter_derivative`).

**Stagnant branches (ADR 0070, ADR 0082, ADR 0086).** A declared branch has pipes, dead-end volume nodes and a declared temperature T_d (class I), and the caller supplies T(ρ, ρe) with its two derivatives.
- In a pipe element, the N+1 energy rows become the Chebyshev coefficients of the interpolant at the CGL nodes of T(q) − T_d. Coefficient a takes the row of energy coefficient a (ADR 0086, the form of record). The rows are W times the per-node rows, W the invertible values-to-coefficients matrix: same roots, same rank. Row magnitudes, s, σ_min and the bound depend on the form and are measured for this one.
- At a dead-end node, the energy row becomes T(ρ_J, E_J) − T_d.
- **Per-node rows stall** (ADR 0086 §4, measured once on test (b) with row j = T(q(ξ_j)) − T_d and nothing else changed; the variant is not kept in the code):

  | Rows | Stage | Status | Pseudo steps | Rejected | Last scaled residual (solved system) |
  |---|---|---|---|---|---|
  | per-node | 1 (5 pipes) | stalled (Δτ = 5.5e-11) | 15 | 165 | 3.2e13 |
  | per-node | 2 (6 pipes, p_R of stage 1) | stalled (Δτ = 4.3e-11) | 19 | 256 | 3.2e13 |
  | per-node | 2 (p_R of the modal stage 1) | stalled (Δτ = 4.3e-11) | 20 | 289 | 3.2e13 |
  | modal | 1 | certified | 27 | 0 | 1.1e-2 |
  | modal | 2 | certified | 40 | 0 | 1.8e-2 |

  The stalled runs end with KIN_STEP_LT_STPTOL at ‖f_scale F‖_∞ ≈ 8e-5 > 6.1e-6, the UHP temperature at 210 K against the declared 315 K.
- **`certify()` (ADR 0082 §1).** With a declared branch, w is certified only if four tests pass at w:
  - (a) the D24 §6 certificate test on the **unmodified** residual (ADR 0070 §4), by rows (ADR 0091, below);
  - (b) the same test on the **solved** (replaced) system;
  - (c) the D26 §5 rank check of the solved system, evaluated (D49) and regular (ADR 0070 §5);
  - (d) the stagnation bound below.
  (b) is the driver's `probe`: one default solve on a copy, certified iff it returns at the initial guess. (a) is one residual evaluation of the unmodified system and the rows of its Jacobian that are replaced; no solve of the unmodified system is made (its Jacobian is singular in the branch temperature), and w is not changed. The message names every test that failed; `NetworkCertificate` keeps each test's report. The solved system may take its own borders and multipliers: a declared branch fixes its enthalpy, so the energy total is not an invariant of it. Without a declared branch `certify()` is the driver's `certify` and nothing else.
- **Test (a) on replaced rows (ADR 0091 §2, SS-CERT).** s_u,i = |G_u,i|/(γ_n,u T_u,i) of the unmodified system.
  - A row that is not replaced: s_u,i ≤ 1, as before.
  - A row i replaced under ADR 0070 §3 (pipe energy rows of a declared branch, the temperature row of a declared node): s_u,i ≤ b_i, b_i = 1 + (γ_n/γ_n,u) Σ_j |y_ij| (1 + s_j). Ĵ is the D17-scaled Jacobian of the solved system, ĵ_i the row i of T_u⁻¹ J_u U with the column magnitudes U of the solved system, y_i the solution of Ĵᵀ y_i = ĵ_iᵀ, s_j the scaled residuals of the solved system. y_i comes from the LU factors that the rank check (c) makes (`RankOptions::unmodified` and `replaced_rows`, results in `RankReport::replaced`): no new factorization, no chosen constant. The border columns of ĵ_i are used when both systems have the same borders, else only the field columns.
  - Not available, and then (a) fails: (c) is not regular, b_i is not finite, or b_i γ_n,u ≥ 1 (ADR 0091 §2.5).
  - Still fails: a heat or work source in a declared branch, a flow the solved residual does not explain.
  - Reported per replaced row in `NetworkCertificate::replaced`: the row, its branch, s_u,i, b_i and s_u,i/b_i; `unreplaced_max` is the largest s_u,i of the other rows. `NetworkCertificate::unmodified` is now the verdict of (a) with no solve (`calls` = 0), so `certificate.calls` counts the probe of (b) only.
- **The stagnation bound (ADR 0082 §3).** B = √(N+1) · √n · γ_n · (1 + s) / σ_min, with s = max_i |G_i|/(γ_n T_i) of the solved system at w, σ_min the smallest singular value of its D17-scaled Jacobian (from (c)), n its dimension and γ_n of its operation count. The computed residual (s γ_n T_i) and its evaluation error (γ_n T_i) are both present, hence 1 + s; over σ_min this is the first-order scaled distance from the exact root of the solved system, and √(N+1) takes it from coefficients to a point value.
  - Pipe: |q₁(ξ_j)| ≤ B · U_q1 at every CGL node of every element, U_q1 the largest momentum magnitude of the element.
  - Dead-end node: ρ̂|u*| ≤ B · ρ_J c_J at each port.
  - Not available (test (d) fails): σ_min not evaluated, B not finite, or B ≥ 1.
  - `StagnationReport` gives per branch max |u| and the bound, both in m/s (B U_q1/(Aρ), B ρ_J c_J/ρ̂), and their ratio, with s, σ_min and γ_n.
- An inadmissible state has no certificate: `not_certified`, with `max_scaled_residual` written as `null` (D48).

**Test shape: not M1 as such (ADR 0084).** The network of test (b) is a ring with a pump (Δp = 500 Pa), port losses, a feed and a bleed, a vertical dead-end stub UHP–UH and a surge line to a reservoir (N = 2, ideal gas, gravity). The feed and bleed set the ring temperature, and the reservoir pressure is p_J of the network without the surge line. σ_min/σ_max of the D17-scaled steady Jacobian at the certified state (γ_n = 1.6e-14):

| System | σ_min/σ_max | |
|---|---|---|
| as drawn (no replacement) | 5.4e-21 | deficient; v_min on the UHP density coefficients (T8 Prop. 3.4: at fixed pressure, density ⇔ temperature) |
| only UHP/UH replaced | 6.5e-16 | deficient |
| only SURGE replaced | 1.1e-20 | deficient |
| both replaced (ADR 0070 §3) | 1.3e-4 | regular |

The four tests at the certified state (n = 168, γ_n = 1.599e-14, σ_min = 1.157e-4, s = 1.8e-2, B = 3.16e-9):

| Branch | max \|u\| (m/s) | bound (m/s) | ratio |
|---|---|---|---|
| UHP/UH | 3.65e-13 | 1.12e-6 | 3.2e-7 |
| SURGE | 7.25e-12 | 1.10e-6 | 6.6e-6 |

The smallest of the largest |u| of the flowing pipes is 18.4 m/s, so the bound separates them (ADR 0082 §7). The null transient (10 slabs) returns at the initial guess in every slab. Cost (N = 2, 6 pipes, 168 unknowns): about 0.2 ms per residual and 2 ms per Jacobian, dominated by the full slab Jacobian of the network that is restricted.

**Test (a) at this shape (SS-CERT).** Both branches replaced (19 rows). At the certified state (SURGE at 300 K): rows not replaced at most 1.22e-2; replaced rows s_u,i at most 1.22e-2 (SURGE, row 141), b_i from 2.00 to 2.18, ratio s_u,i/b_i at most 6.1e-3. With SURGE declared at 330 K (a 30 K jump at the reservoir and 10 K at J): rows not replaced at most 7.8e-3, s_u,i at most 3.2e-3, b_i from 2.0 to 1.0e2, ratio at most 1.6e-3. A heat source of 5 W/m in the declared pipe SURGE of the closed shape (`test_network_loop`) leaves (b), (c) and (d) unchanged and fails (a) alone (s_u/b_i = 9e6); scaled to 0.9 and 1.1 of b_i (the same b_i, the source is constant) it is certified (s_u up to 1.85, above the bound 1 of the old test) and not certified.

**What pins b_i.** `bound_solves_the_transpose_system`: with the unmodified system equal to the solved one, ĵ_i = Ĵᵀe_i for every row, so y_i = e_i, Σ_j|y_ij|(1+s_j) = 1 + s_i and b_i = 2 + s_i; the test checks y_max = 1 at j = i, the backward error of the solve (`ReplacedRowBound::y_residual`, about 1e-16) and the sum. A solve with Ĵ instead of Ĵᵀ fails it (checked by mutation). `bound_decides_between_one_and_above` pins the use of b_i.

**ADR 0091 §3 report (`NetworkCertificate::branches`).** Per declared branch: the largest s_u,i of its replaced rows with the row, b_i and ratio; the largest ratio and its row; the estimate of §2.7, 1 + √n(1+s)/(σ̃_min − δ), next to b_i and judged by nothing (NaN if (c) is not regular); the mass flow in kg/s (the momentum coefficient q₁ of the largest magnitude in the branch pipes); and per port (end of a branch pipe) the temperature on both sides, the mass flow from the node into the pipe and the product of that flow and the enthalpy difference h_node − h_pipe in W. A node without unknowns (reservoir) gives T from its `T` parameter and NaN for the enthalpy and the product. The core power is not known to the library; the comparison is made by PR #153. `ReplacedRowReport` also keeps the largest |y_ij| with its j and the backward error of the solve, for the escalation path of ADR 0091 §4.

**Not certified.** The reviewer's probe (ρ_UH × 1.05 at fixed E_UH: 300 K against the declared 315 K) fails (b) (s = 2.0e12) and therefore also (d) (B = 6.2e3 ≥ 1); (a) and (c) pass, which is why (b) is required. ρ_UH × (1 + 1e-9) (3e-7 K) fails (b) alone (s = 4.0e4, B = 1.2e-4). A flowing ring pipe declared stagnant at its own temperature fails (d) alone (ratio 2.3e8).

**Closed shape (ADR 0084 §1).** The ring without the feed and bleed, the surge line the only pressure boundary, both branches replaced, at the root of the test shape with the feed and bleed lines removed (a root to rounding: s = 3.8e-2). Measured: σ_min/σ_max = 5.2e-18 ≤ γ_n, **deficient**. The mode: the density of the ring at fixed energy per volume (P1, P2 density coefficients a0, PU and J ρ: 99.87 % of |v_min|², ring momentum 0.13 %, ring energy 0, branches 4e-31), i.e. the temperature of the ring at fixed pressure with ρu² fixed. That is the kernel the heat terms of P1 must remove (ADR 0084 §2: a prescribed heat rate and a temperature-dependent sink, in the follow-up of WP-NSS).

**T-junction (ADR 0085 §1).** The T-junction of `test_jct_split` with J a volume node (V = 0.01 m³), solved by the continuation (19 pseudo steps) and certified. Against the closed form of the junction relations (`tests/common/tee_closed_form.hpp`, shared with `test_jct_split`): every D17-scaled unknown within 1.2e-2 of the bound √n γ_n (1 + s)/σ_min = 9.4e-11 (n = 56, s = 0.70, σ_min = 2.2e-3); mass fluxes to 8e-12 relative, p_J to 2e-13. Rank regular (σ_min/σ_max = 2.5e-3); the null transient returns at the initial guess in 10 of 10 slabs. The volume-node root and the direct-junction closed form agree within the bound.

**Loop as a network: comparison with `SlabSteady` (ADR 0085 §4, `test_network_loop`).** The loop of `test_steady_loop` (N = 3) as two pipes of `dg::EulerSourceLaw` and two volume nodes (V = 1e-4 m³): J at s = 8, the pump node PU at s = 9, P2 = [8, 9), P1 = [9, 18). The P1 sources:
- the friction kf as a distributed loss density;
- the calibrated form loss on [8, 9), with the friction there, as the loss of P2 times θ (at θ = 1 this is kf + K of the one-pipe loop);
- the heater as q′;
- the cooler hc (Ts − T) in the wall slot.

The pump is the pump node with a flat curve: a rise dp = F·1 m/A = 174 Pa with its hydraulic power dp·ṁ/ρ_J, the lumped form of the pump force and its work. The level is set by the total-mass border, at the mass of the one-pipe root.

Results:
- Certified at 1 and 2 elements per metre. The bordered rank is regular (σ_min/σ_max 5.4e-5 and 3.0e-5, γ_n 2.1e-14), and the null transient returns at the initial guess in 10 of 10 slabs.
- The two discrete problems are not the same: the pump is lumped, and the faces at s = 8 and 9 are node ports. So the rounding bound of ADR 0082 §4 does not apply. The stated bound per quantity is |x_net − x_slab|/|x| ≤ dp/p₀ + |x_slab(K=10) − x_slab(K=20)|/|x| = 1.74e-3.
- Measured relative differences: ṁ 2.4e-4, p after the heater 1.9e-4, T after the heater 8.9e-6, T after the cooler 4.9e-6. The one-pipe loop changes by about 1e-9 between K = 10 and 20, so the difference is the lumping and not the resolution.
- Calibration (Alg. 8.7, column `parameter_derivative`): from K₀ = 0.5 to the flow of the K* = 1 root, K = 0.999999999997 (|K − K*| = 2.8e-12, bound 6.0e-10).

**Reduced M1 shape with heat terms (ADR 0084 §2, `test_network_loop`).** This is the closed shape above (pump 500 Pa, port losses, UHP–UH stub, the surge line to the reservoir at 1 bar as the only pressure boundary, no feed or bleed), with P1 sources: 500 W/m in P1 and a sink 20 (290 − T) W/(m K) in P2. Certified by the continuation (20 pseudo steps). The ring is at 307.7 K, with ṁ 0.671 kg/s. Rank (D49), γ_n = 1.97e-14:

| System | σ_min/σ_max | |
|---|---|---|
| as drawn | 2.7e-22 | deficient (UHP density coefficients) |
| only UHP/UH replaced | 4.3e-14 | regular, at 2.2 γ_n (v_min on the SURGE density coefficients) |
| only SURGE replaced | 4.0e-22 | deficient (UHP) |
| both replaced | 6.0e-5 | **regular** |

The heat terms remove the ring-temperature kernel of the closed shape without them (5.2e-18). v_min of the regular system is still the ring density, now at a distance from zero. The four tests of ADR 0082 pass at the state (n = 114, s = 0.19, σ_min = 4.6e-5, B = 9.3e-9; UHP/UH ratio 1.2e-7, SURGE 1.5e-4), and the null transient returns at the initial guess in 10 of 10 slabs.
