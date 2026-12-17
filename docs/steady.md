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
- **B.** B per residual field of the system, per level row and per calibration row.
- **n.** The system's operation count, or the number of terms of a level row if that is larger.

Then `u_scale` = 1/U, `f_scale` = 1/max(B, 100 γ_n T/u^{1/3}), and the PTC mass is diag(T/U). KINSOL tolerances are never set (D16).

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

`rank_check(w)` implements T8 R9 / D26 Q5. It computes the singular values of the D17-scaled bordered Jacobian T⁻¹JU at w by one-sided Jacobi. "D17-scaled" in D26 §5 means T⁻¹JU (D49): `f_scale` is not used, because its floor B belongs to a residual, not to the matrix.

- **Deficient** iff a pivot of its LU is zero or not finite, or σ_min ≤ γ_n σ_max.
- **Not evaluated** (`RankReport::evaluated` false, D49) if `jacobi_svd` reaches its sweep cap: neither regular nor deficient; `deficient` then reports the pivot test alone.
- **Reported:** σ_min/σ_max and the largest components of the singular vector of σ_min.
- **Scope.** Dense, for checks and small systems. WP-S2 runs it on the M2 model.
- `rank_check(w, true)` checks the stage 2 Jacobian (T8 (8.1)).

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
| `loop_rank_check` | The loop without its border is rank deficient (Prop. 3.1); with the border it is not. |
| `visible_growth_limits` | z*₁, z*₂, z*₃ against T8 Rem. 6.3. |
| `loop_null_transient_and_evidence` | Null transient over ten loop transit times. Every slab returns at the initial guess (T8 Prop. 5.3) and every drift is exactly zero. The results file is written. |
| `evidence_every_outcome` | D48: a results file for every driver outcome (`certified`, `not_certified`, `failed`, `unsolvable`, `stalled`). Only the three certificate statuses are written; `failed` and `unsolvable` write `not_certified`, with `max_scaled_residual` `null` when there is no certificate. |

No test sets or asserts a solver tolerance. Bounds are round-off bounds derived from D17 quantities (D16).

## 9. Follow-ups

- **WP-JCT integration.** WP-JCT had not been pushed when this was written. A network `SteadySystem` (junction and volume nodes as `NetworkMatrix` nodes with attachments) is the next step. The driver needs no change for it, because it fills only the globals.
- **Simultaneous calibration variant** (T8 Rem. 8.8), as an option.
- **Null transient: retry of a failed slab.** The null transient does not yet retry a failed slab with the PTC fallback of `march()` (D24). From a certified state no slab iterates (Prop. 5.3).
- **Rank check at plant size.** It is dense. For the plant (WP-S2) an iterative σ_min estimate on the `NetworkSolver` factors is the candidate.
