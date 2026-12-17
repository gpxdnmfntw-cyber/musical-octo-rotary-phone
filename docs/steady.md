# Steady-state driver (`stdg::steady`, WP-SS)

Work package WP-SS (issue #88). The driver finds a steady state as a root of the steady residual. It certifies the root, calibrates the class C parameters as equations, runs the null transient, and writes the evidence file that the acceptance checker reads.

- Theory: T8 (`docs/theory/T8-steady-state.md`, PR #123; requirements R1–R13).
- Decisions: D16, D17, D21, D22, D24, D26, D28, D29 (PLAN.md).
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
- **θ.** The class C parameters (D21). They are unknowns in stage 2 of the calibration only, with the rows c_j(w, θ) − ȳ_j (T8 (8.1)).

The D17 scaling is computed at the initial guess of every KINSOL solve:

- **U.** For w, `SteadySystem::magnitude`. For θ_k, the declared magnitude (D28 registry field `magnitude`, T8 Rem. 8.10 item 3). For λ_k, max_i T^w_i/|b_ki| over the rows with b_ki ≠ 0, the multiplier whose source term is as large as the terms of those rows. This last rule is a decision requested on issue #88.
- **T.** T = |J| U over the whole bordered Jacobian (`NetworkMatrix::abs_apply`).
- **B.** B per residual field of the system, per level row and per calibration row.
- **n.** The system's operation count, or the number of terms of a level row if that is larger.

Then `u_scale` = 1/U, `f_scale` = 1/max(B, 100 γ_n T/u^{1/3}), and the PTC mass is diag(T/U). KINSOL tolerances are never set (D16).

**Linear algebra (D26, T8 R10).** The bordered Jacobian is assembled exactly as a `NetworkMatrix`: the system's pipes and nodes, with λ and θ as its globals. `NetworkSolver` factorizes it: one `BlockLine` per pipe and a dense Schur complement on the border. For a one-dimensional network this is the exact line solve with borders of T7 Props. 3.2 and 3.3. It serves as KINSOL's preconditioner, so GMRES needs one iteration while the factors are current. The same matrix gives the exact J v. This is T8 Prop. 8.11 with P_J = J. The block-triangular form of Prop. 8.12 with a frozen Σ̃ is not needed, because the whole bordered matrix is factorized.

## 3. Continuation (stage 1)

`SteadyDriver::continuation(w, opt)` freezes the parameters (stage 1). It runs one of the candidates of D26, then the certificate, and the certificate decides acceptance (D24 §6).

- **`Continuation::wrapper`.** The KINSOL wrapper's PTC (`PtcMode::only`) with the mass diag(T/U) at the start state and the shift passed to the preconditioner. This is the current form, which D24 keeps as the default until the measurement below has been ruled on. Its path parameters are `PtcOptions`, with `inner_iterations` 1 or 5.
- **`Continuation::algorithm_4_8`.** T8 Alg. 4.8:
  - Δτ₀ = ½.
  - One default KINSOL solve of G(u) + M(u − u_k)/Δτ per pseudo step, with M = diag(T/U) at u_k.
  - D17 scaling of the shifted problem: row magnitudes T(1 + 1/Δτ), B from G(u_k).
  - The shift is dropped when u_k already passes the initial-guess test of the shifted problem.
  - After a failed solve Δτ is halved. After an accepted step Δτ is multiplied by max(1, 1/(2√Θ)), with Θ the linearization defect of T8 Prop. 4.4 (one J·δ).
  - Status `stalled` if Δτ ρ < u^{2/3}.
  - No cap on Δτ or its growth, and no polish phase. An optional cap on the pseudo steps, `max_pseudo_steps`, is a listed path parameter and is off by default.

### Measured comparison (T8 R4, D26 Q1)

Closed loop of `tests/steady` started from rest (§7), N = 3, K = 10 and 20 elements. The table is printed by `test_steady_loop`, case `loop_from_rest_candidates`.

| Candidate | K | Status | Pseudo steps | Rejected | Newton | Residuals | Krylov |
|---|---|---|---|---|---|---|---|
| wrapper, `inner_iterations` 1 | 10 | failed (200 steps) | 200 | 0 | 200 | 601 | 200 |
| wrapper, `inner_iterations` 5 | 10 | failed (200 steps) | 200 | 0 | 210 | 611 | 210 |
| T8 Alg. 4.8 | 10 | certified | 40 | 0 | 145 | 185 | 202 |
| wrapper, `inner_iterations` 1 | 20 | failed (200 steps) | 200 | 0 | 200 | 601 | 200 |
| wrapper, `inner_iterations` 5 | 20 | failed (200 steps) | 200 | 0 | 201 | 602 | 201 |
| T8 Alg. 4.8 | 20 | certified | 47 | 0 | 173 | 220 | 246 |

The wrapper's switched evolution relaxation (SER) shrinks the pseudo step while the flow develops and the residual grows, as T8 Rem. 4.6 describes. With `max_steps` = 20000 (K = 10, one run, not part of the tests) it does not converge either: Δτ falls to 2.5 × 10⁻⁴ and the scaled residual grows to 7 × 10⁴. Algorithm 4.8 certifies the loop from rest at both resolutions, and its certificate needs one solve. On the open pipe it needs 10 to 11 pseudo steps. With this data the decision authority can rule on the default (D26 Q1). The default stays `wrapper` until it does.

## 4. Certificate

`certify(w)` makes repeated default KINSOL solves of the stage 1 system. Each solve starts from the result of the previous one, with the scaling recomputed there, and the loop ends when a solve returns `KIN_INITIAL_GUESS_OK` (T8 Def. 5.1; D24 §6).

- **Bound.** At most r + 2 calls, where r = max over fields of ⌈3 ln(B_f/(100 γ_n T_f))/ln(1/u)⌉ at the start (T8 Prop. 5.2).
- **Statuses.** `certified`. `not_certified`: the bound was reached, or a solve did not converge.
- **Reported.** `calls` (WP-ACC `repeated_solves`) and `max_scaled_residual` = max_i |H_i|/(γ_n T_i).

`probe(w)` makes one such call on a copy of w and changes nothing.

## 5. Staged calibration (T8 Alg. 8.7)

`calibrate(w)` starts from a stage 1 state w with the parameters at θ₀.

1. **Sensitivity.** `sensitivity()` computes Σ = c_θ − c_w J⁻¹ G_θ (T8 Prop. 8.1) from p solves with the factorized bordered field Jacobian. It also gives the scaled form Σ_jk U_θk/s_j, with s_j the D21 scale of target j, its singular values, and the sign check against `expected_sign` (T8 Rem. 8.10 item 4).
2. **Rank rule.** The rule of D26 is applied to the scaled Σ: a zero or non-finite pivot, or σ_min ≤ γ_n σ_max. If it holds, the calibration is `unsolvable` and nothing is iterated (issue #88, acceptance 3).
3. **Stage 2.** The bordered system with θ as unknowns is solved by the certificate loop of §4, without pseudo-time.
4. **Fallback.** If a solve does not converge, the driver follows the target path ȳ(s) = y₀ + s(ȳ − y₀). From the last certified point it attempts the whole remaining interval and halves the increment after each failure. Status `stalled` once the increment is below u^{2/3}.
5. **Report.** θ, admissibility per parameter (D28: finite and inside the declared interval, compared exactly), y₀ (the uncalibrated prediction), Σ, the path, the failed solves, the certificate and the counters. Parameters are not constrained in the solve (T8 Rem. 8.10 item 1).

Flows in targets are numerical face fluxes (T8 Rem. 7.3, R8), computed with `steady::face_flux`. The simultaneous variant (T8 Rem. 8.8) is not implemented. It is an option, not the default (D26 Q3).

## 6. Rank check and null transient

`rank_check(w)` implements T8 R9 / D26 Q5. It computes the singular values of the D17-scaled bordered Jacobian T⁻¹JU at w by one-sided Jacobi.

- **Deficient** iff a pivot of its LU is zero or not finite, or σ_min ≤ γ_n σ_max.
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
- `steady_state.null_transient`, with `duration`, `reference_times`, `slab_size`, `time_degree`, `max_visible_growth_rate`, `slabs`, `initial_guess_returns` and `drift`.

The file written by `test_steady_loop`, with its IDs renamed to DCD IDs, was read by `acceptance.py` from PR #111. The checker printed the section 4.4 line with every figure, and judged the duration against 10 × `loop_transit`.

## 8. Tests (`tests/steady/`)

The test network (`loop_case.hpp`, `cases.hpp`) is ideal-gas quasi-1D Euler (`dg::EulerLaw`, the L1-A kernels) on one `SystemSlab` pipe. Its sources are given as stationary fields: wall friction, a calibrated form loss, a pump force with its work, a heater, and a cooler to a sink temperature.

| Test | What it shows |
|---|---|
| `pipe_friction_heat_source` | An open pipe (mass-flow inlet, pressure outlet, friction and a heat source), certified from a uniform start. Its mass and energy balances close to the round-off bound Σ ω_i (\|G_i\| + γ_n T_i) of the certified rows. The pressure converges to the steady Fanno–Rayleigh ODE solution (RK4, shooting) with observed order 4.0 at N = 3 (K = 10, 20, 40). Probe certified; rank check regular. |
| `loop_from_rest_candidates` | The comparison table of §3; Algorithm 4.8 certifies from rest at K = 10 and 20. |
| `loop_balances_close` | Closed loop: the integrals of the mass, momentum and energy sources over the loop vanish to their round-off bound; the face mass flow is uniform; \|λ\| is below its round-off bound (T8 Prop. 3.2); the flow direction is reported (R13). |
| `loop_certificate_behaviour` | A certified state is certified by `probe`. A perturbed state is not, and `certify` recovers it within the bound of Prop. 5.2. |
| `loop_calibration_recovers_K` | The flow of the K* = 1 state is the target. From K₀ = 0.5, stage 2 recovers K* within the round-off bound √n γ_n (msr_c + msr_*)/σ_min of the scaled stage 2 Jacobian (measured 4.5 × 10⁻¹² against a bound of 2.5 × 10⁻¹⁰). The sign check passes and the result is admissible. |
| `loop_calibration_two_resolutions` | R12: one target, calibrated at K = 10 and 20; θ is reported. |
| `loop_unsolvable_calibration` | A parameter that acts nowhere gives Σ = 0, so the result is `unsolvable` with zero solves and w is unchanged. |
| `loop_rank_check` | The loop without its border is rank deficient (Prop. 3.1); with the border it is not. |
| `visible_growth_limits` | z*₁, z*₂, z*₃ against T8 Rem. 6.3. |
| `loop_null_transient_and_evidence` | Null transient over ten loop transit times. Every slab returns at the initial guess (T8 Prop. 5.3) and every drift is exactly zero. The results file is written. |

No test sets or asserts a solver tolerance. Bounds are round-off bounds derived from D17 quantities (D16).

## 9. Follow-ups

- **WP-JCT integration.** WP-JCT had not been pushed when this was written. A network `SteadySystem` (junction and volume nodes as `NetworkMatrix` nodes with attachments) is the next step. The driver needs no change for it, because it fills only the globals.
- **Simultaneous calibration variant** (T8 Rem. 8.8), as an option.
- **Null transient: retry of a failed slab.** The null transient does not yet retry a failed slab with the PTC fallback of `march()` (D24). From a certified state no slab iterates (Prop. 5.3).
- **Rank check at plant size.** It is dense. For the plant (WP-S2) an iterative σ_min estimate on the `NetworkSolver` factors is the candidate.
- **Default continuation.** The default stays `Continuation::wrapper` until the decision authority rules on the data of §3.
