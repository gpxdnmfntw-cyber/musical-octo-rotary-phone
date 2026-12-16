# Point kinetics, decay heat and poisoning (WP L2b-PK)

This page covers `include/stdg/kinetics/` and `src/kinetics/` (issue #57, tracking issue #51).
The theory is in `docs/theory/T4-point-kinetics.md` (T4), and the design decision is D9
(`docs/decisions/0009-chebyshev-native-point-kinetics.md`).

The block solves the point-kinetics equations with G delayed groups. It also solves the
I-135/Xe-135 and Pm-149/Sm-149 chains, the U-239/Np-239 actinide chain, and the fitted
decay-heat groups. Each unknown is a Chebyshev series of degree N in time on an upwind
time-DG(N) slab (T4 §0.2 and §6.2E: the exact Galerkin residual). Everything sits inside one
nonlinear slab solve. The external reactivity is prescribed, and feedback enters through
observables.

## Targets

| Target | Content |
|---|---|
| `stdg::kinetics` | data loader, model, step guard, eigenvalues (headers + `stdg_kinetics`) |
| `stdg_pke` | standalone driver (built when SUNDIALS is enabled) |

## Headers

- `decay_heat_data.hpp`: the T4 §3.2 decay-heat format.
  - `parse_decay_heat` and `load_decay_heat` apply the same rules as `tools/decay_heat/t4format.py`.
    The canonical record text is the fields joined by one space plus LF. The checksum is the
    SHA-256 of that text, implemented in-tree (FIPS 180-4).
  - Load-time rules: λ > 0, α ≥ 0, the per-nuclide energy check, G > 0, and placeholder data
    are refused unless explicitly allowed.
  - Duplicate actinide and capture-correction records are refused.
  - Every violation throws `DecayHeatFormatError`.
- `poison_data.hpp`: public ENDF/B-VIII.0 constants (Brown et al., Nucl. Data Sheets 148
  (2018) 1).
  - Half-lives of I-135, Xe-135 and Pm-149.
  - U-235 thermal cumulative yields.
  - ν̄.
  - 2200 m/s capture cross sections of Xe-135 and Sm-149.
  - `tools/poisons/extract_poisons.py` re-derives every value from the ENDF files.
- `model.hpp`:
  - `DelayedNeutronData`: Λ, β_i and λ_i. These are user input; no group set is bundled.
  - `PoisonData`, with `endfb80_u235(phi0, σ_X, σ_S)`.
  - `DecayHeatModel` and `make_decay_heat_model`:
    - fission fractions, with a declared precision `fission_fraction_resolution` (the rounding
      unit of the data, e.g. 1e-4 for four decimals). The sum of K fractions may miss 1 by K/2
      units plus the round-off γ_{K−1} of the sum (u = DBL_EPSILON); a larger defect is
      rejected. The model uses φ_k/Σφ and reports Σφ − 1 as `fission_fraction_defect`. Exact
      data (resolution 0) allow the round-off only;
    - actinide chain;
    - capture correction G(t) with r_c;
    - `irradiated_state(t_irr)` (T4 §3.5).
  - `Layout`: the variable order is n, d_i = Λ c_i, ι, χ, π, σ, h_U, h_Np, then h_j.
  - `KineticsModel`: `validate`, `steady_state`, `critical_rho_ext`, `magnitudes` and `relative_power`.
- `galerkin.hpp`: the exact DG(N) operators. Each is built from closed-form Chebyshev integrals.
  - K = A + L Lᵀ;
  - mass M;
  - triple products T3;
  - the padded interpolant on 2N+1 CGL nodes. It uses the typed API `nodal<2N>`/`coeffs<2N>`
    from #39 and is exact for degree 2N.
- `slab.hpp`: `KineticsSlab<N>`.
  - `residual` and `residual_complex` (the complex form is used for complex-step checks).
  - `jacobian`, plus `jacobian_observables` (J_Kz).
  - `power` and `power_jacobian`: the linear heat source P(t) as a Chebyshev series, for
    J_PK in the bordered system.
  - `Factorization`: the structured exact solve. J_KK is block lower triangular:
    core (n, d, poisons) | actinide chain | each decay-heat group. The decay-heat groups are
    fed by n only.
  - `Feedback` holds R_r(z) and R_r'(z). The reactivity ρ_ext + Σ_r R_r(z_r) is interpolated at
    the padded nodes, so feedback that is not polynomial keeps order 2N+1 (T4 §5.4).
  - `set_prescribed_amplitude` gives the n(t) = given variant (T4 Prop. 4.1(3)).
- `step_guard.hpp`:
  - Padé numerator and denominator.
  - p_N, the real pole of the (N, N+1) Padé approximant.
  - `step_guard_limit<N>()`, computed from the DG scalar solution: p_N/2 for even N, and the
    interior sign limit z*_N for odd N.
  - Real eigenvalues via Hessenberg reduction and the Francis QR algorithm (EISPACK hqr).
  - `growth_rate` of the core linearisation.
- `stdg/cheb/bernstein.hpp` (in `stdg::cheb`, D15): the direct Chebyshev → Bernstein operator
  `cheb::chebyshev_to_bernstein` (closed-form matrix, no intermediate basis) and the enclosure
  `cheb::bernstein_bounds`. The kinetics march calls it for its positivity report; it is
  tested in `tests/cheb/test_cheb_bernstein.cpp`.
- `march.hpp`:
  - `PointKineticsMarch<N>` marches slab by slab with KINSOL.
  - `Coupling<N>` is the border interface for a monolithic coupled system [X | Y]. It provides
    observables, residual and Jacobian blocks.
  - `SlabRecord` holds per-slab output: the slab-end values and power, Newton and Krylov counts,
    ω, the number of sign-test halvings, and the Bernstein positivity report.
- `lumped_fuel.hpp`: `LumpedFuel<N>`, with θ' = a(P/P0 − 1) − bθ. It is a toy coupling for
  verification only, not a plant model.

## Solver (D16, D17)

KINSOL uses its default tolerances; no tolerance is set anywhere in this block (D16). The block
supplies:

- **Jv:** the exact Jacobian-vector product.
- **Preconditioner:** an exact right preconditioner, refreshed whenever the iterate changes,
  so every Krylov solve gives the exact Newton step.
  - Standalone, it is the structured block solve.
  - Coupled, it is a dense LU of the bordered Jacobian.
  - Both LUs equilibrate internally with (T, U) (D17), i.e. they factor diag(1/T) J diag(U).
- **Scaling (D17, ADR 0017)**, recomputed for every slab at the canonical predictor u0 (the
  slab-start state held constant in time, which is also the initial guess):
  - `u_scale = 1/U`. U is per variable the largest of
    - |y⁻|, the variable's own slab-start magnitude;
    - its equilibrium at the slab's amplitude scale (|n⁻|, or max |n| over the padded nodes
      when n is prescribed);
    - ε times its equilibrium at n = 1.

    For the coupled side, U comes from `Coupling::magnitudes`.

    **D17 extension (interpretation for ODE blocks).** ADR 0017 sets U from the variable's own
    magnitude in the slab-start state. The second and third floors above go beyond that: they
    are needed because precursors, poisons and decay-heat groups can start at zero (a fresh
    core, a cold start, a decay-heat group before irradiation), where the own magnitude is 0 and
    gives no scale. The equilibrium at the slab's amplitude scale is the magnitude the variable
    moves towards within the slab; ε times its equilibrium at n = 1 is a floor at round-off of
    the full-power value, so a variable that is zero and stays zero is scaled as round-off of
    its own physical size. This is recorded here as this block's interpretation of D17; the
    lead may move it into ADR 0017.
  - `f_scale = 1/S` per field (one variable's N+1 Galerkin rows):
    S = max(B, 100 γ_n T / u^(1/3)).
    - B = max |R(u0)| over the field's rows.
    - T = max over the rows of |J(u0)|·U.
    - γ_n = n u/(1 − n u). n is the declared operation count of a residual row
      (`KineticsSlab::residual_operation_count`, `Coupling::operation_count`), and u is
      SUNDIALS' unit round-off (DBL_EPSILON, the u of fnormtol = u^(1/3)).
    - 100 = 1/0.01 is KINSOL's initial-guess factor.

**Consequences:**

- A transient slab is solved to u^(1/3) of its predictor residual. In the Doppler test the
  KINSOL solution equals the discrete DG solution to plotting accuracy at every level;
  before D17 a solver floor of about 1e-5 showed after 64 slabs.
- A slab at an exact steady state (full model, critical ρ_ext) is accepted at iteration 0
  (`d17_steady_slab_accepted_at_initial_guess`).
- Decay-heat tails 9 decades below full power and n after a scram (around 1e-108) stay
  resolved.
- The equilibration is needed when n is prescribed as zero. Without it, the core LU's round-off
  in n exceeded the tight n-row scale and the line search stalled.

**Not implemented:**

- The slab-end recovery of T4 §5.3 is left out. Its selection criterion (z_min = 10) is not
  derived, so the output is the slab-end value u(t_{n+1}^-) (T4 §5.4 default).
- The interior positivity test of T4 §5.6 (reject a slab whose interior minimum is below −τ
  times its maximum) is not implemented: see "Open D16 conflict" below. Bernstein bounds of
  the interior are reported per slab only.

**Positivity: slab-end sign test (T4 §5.6, §10 item 3).** After a slab converges, the slab-end
values of n, of every precursor d_i and of every poison (ι, χ, π, σ) are tested for a negative
sign. This is an exact test on computed values, with no tolerance, which D16 and D19 allow. If
one is negative, the slab is not accepted: it is halved, and the two halves are solved in turn,
recursively, at most 5 times (h/32). Beyond that the march returns a failure with the variable,
the time and the slab size. With a prescribed amplitude (T4 Prop. 4.1(3)) n is an input and
the precursors are read by no other row (the n row is replaced; poisons and decay heat are fed
by n), so only the poisons are tested. Without this, every long cooling slab at odd N would be
refused: R_N has a real zero on the negative axis (R_1(z) < 0 for z < −3), so a precursor group
with λh beyond it ends the slab negative, and λ_6 = 3/s would need h < 1 s. (Precursors that end
a prescribed phase negative are carried into a following solved phase; that case is not
tested.) The bound of 5 is KINSOL's own for the analogous case: after a
recoverable residual failure KINSOL halves the Newton step and retries at most MAX_RECVR = 5
times. `MarchOptions::sign_halving` (default on) turns the test off only to show the raw DG
slab in tests. Regression: a −15β scram at N = 1 and h = 1.5 ms gave n = −2.93e-2 at the slab
end; with the test, n stays positive (`default_march_scram_minus_15_beta_stays_positive`).

**Open D16 conflict (for the lead / an ADR).** T4 §5.6 specifies, besides the sign of the slab
end, a test of the slab interior relative to a tolerance τ: a slab is rejected if the interior
minimum of n (or of a precursor) is below −τ times its maximum. That τ has no derivation, and
D16 forbids a chosen tolerance. The interior can go far negative while the slab end is
positive: at a −15β scram with h = 1.5 ms the Bernstein ratio of n is −0.357 (N = 2) and
−0.470 (N = 3), so the heat source ∫n·v over the slab goes negative by 36–47 % of its maximum.
Until the lead rules (a derived τ, an exact interior criterion such as min_j b_j ≥ 0, or no
interior test), the interior is reported per slab (`SlabRecord::bernstein_ratio`) and not
enforced.

**Step guard.** Before each slab, ω is computed at the upwind state for the largest ρ_ext over
the padded nodes, with the feedback frozen at the upwind observables. The slab is split if
hω > limit. The coupled system's own modes are not included; they need the coupled
linearisation (L3).

**Why the odd-N guard has no margin.** For odd N the limit is z*_N itself, the value of hω at
which the interior minimum of the scalar growing mode u' = ωu is exactly zero (for even N T4
binds p_N/2). The computed z*_N is the lower end of the final bisection bracket, so it lies on
the non-negative side. No margin factor is applied, because:
- the guard is a statement about the scalar mode only; it bounds neither the interior of the
  full system nor the coupled thermal-hydraulic modes, so a margin would not make it rigorous;
- a factor (z*_N/2, say) would be a number without derivation (D16);
- the slab-end sign is now enforced exactly by the sign test above, and the interior is the
  open D16 conflict above.
A margin can follow from a T4 amendment.

## Driver

```
stdg_pke beta=... lambda=... Lambda=... [N=2] [t_end=] [h=] [rho=] [rho_rate=] [rho_t0=] [q=]
         [poisons=phi0] [decay_heat=file nuclide= P0= r_c=] [guard=0|1]
```

The driver starts from the steady state at n = 1 and prints the slab-end values as CSV.

## Verification (`tests/kinetics`, all with g++-13 and clang++-18, -Werror)

| Test | Result |
|---|---|
| SHA-256 vectors; the four ENDF/B-VIII.0 data sets load with checksum (47/53/55/56 groups); canonical-text checksum; load-time rules | pass |
| Pulse fit against the ENDF summation table, per-decade fit error | within the stated errors |
| Galerkin operators (exact), DG(N) = (N,N+1) Padé for N = 1,2,3,4,6, padded interpolation exact to degree 2N | 1e-13 |
| p_N = 1, 3.6378, 6.2867, 8.9368; z*_1 = 1.5, z*_3 = 3.241533, z*_5 = 5.023405 | see erratum |
| Eigenvalues against inhour roots and general matrices | pass |
| Jacobian against complex step: full model (poisons, U-235 decay heat with actinides and capture correction, two feedbacks) at N = 1 and 3, Λ = 0, prescribed n, PKE only; J_Kz; structured solve; power linearity | ≤ 3e-16 relative |
| Step ρ, Λ = 1e-3, against the matrix exponential: slab-end order | 2.96 / 4.97 / 6.96 for N = 1/2/3 |
| Step ρ = β/2, Λ = 2e-5, against expm | 4e-14 |
| Ramp 0.004 /s against Gauss IRK and the T4 table | matches to 2 digits |
| Scram −5β and −15β: positivity, Bernstein report, guard sub-slabs; −15β at N = 1, h = 1.5 ms with the default march: n > 0 after sign-test halvings | pass |
| Fission fractions to four decimals with declared resolution 1e-4: accepted and normalised; undeclared or too large a defect rejected | pass |
| `cheb::chebyshev_to_bernstein` against the series (N ≤ 16), end rows, constants, matrix vs runtime; `cheb::bernstein_bounds` enclosure | pass |
| Supercritical guard (hω = 8.5): unguarded n < 0; guarded 5 sub-slabs, 1.2464e4 against exact 1.2157e4 | pass |
| Prompt-jump limit: error O(Λ) | 4.65e-4, 4.67e-5, 4.68e-6 |
| Xe-135 after shutdown (n = 0) against the closed form: slab-end order | 2.95 (N=1), 4.9 (N=2) |
| Xe peak: t* = 9.30 h for φ = 5e13 with ENDF constants (high-flux limit 11.13 h); DG N = 2 peak at 9.27 h. DOE-HDBK-1019/2-93 gives about 10 h after shutdown from full power. | pass |
| Scram −10β with poisons, 40 h, against Gauss IRK | χ 1.2e-10, σ 1.9e-12 |
| Decay heat after a 1 ms burst against the ENDF/B-VIII.0 summation table, 100 s to 8.6e8 s (24 points) | worst error 0.90 × the fit allowance |
| Decay heat after 1e5 s irradiation (Pu-239) against the closed form | order 2.9 (N=1), 4.9 (N=2) |
| Doppler √(1+θ) feedback through the border, against Gauss IRK: bordered Jacobian against central differences 1e-10; discrete-solution order (KINSOL solution identical) | 2.89, 2.96 (N=1); 4.88, 4.89 (N=2) |
| D17: steady slab accepted at iteration 0; slab with δρ = 1e-6 iterated | 0 / 5 Newton iterations over 5 slabs |

**Erratum for T4 §5.3.** z*_5 = 5.0234, not 5.03 (z*_3 = 3.2415 rounds to 3.24; z*_7 = 6.8124).
Two independent NumPy DG checks in other bases (PR #115 and its review) confirm 3.241533,
5.023405 and 6.812402. The tests assert the computed values, not T4's 5.03.
