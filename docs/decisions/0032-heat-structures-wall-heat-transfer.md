# 0032. Heat structures and single-phase wall heat transfer

Status: Accepted

Source: PLAN.md D32, PRs #118, #119, #120

Decision authority ruling under D20 on the thirteen "Decisions requested" of PR #118 (WP-HS, issue #96), reconciled with T9 (PR #120), T8 (PR #123) and the proposed D24 (PR #116).

## Context

PR #118 adds `stdg::heat`: radial conduction in space-time Chebyshev DG (T5), material series, water transport properties, a single-phase liquid wall closure and the fluid coupling interface. T9 states requirements on that closure without having seen the branch: the Nusselt function is C¹ on Re ≥ 0 with a positive laminar limit, the fluxes are evaluated once per node and used in both residuals (T5 Prop. 9.1), and the derivatives with respect to the wall temperature are part of the interface.

### Evidence

**E1. Size of the correlation choice.** PR #118: at a PWR channel state Dittus–Boelter gives h = 36,409 and Gnielinski 34,537 W/(m² K), 5.1 % lower.

**E2. The cold leg temperature is calibrated at both gates.** ADR 0021 and ADR 0023 §7: A4 is class C, met at M1 by the uniform secondary coefficient and at M2 by the fouling resistance. T9 §7.2 gives the budget of the evaporator in 10⁻⁶ m² K/W: total 132.6, primary film 33.0, tube wall 65.4, and dT_cold/d ln U = 11.0 K. A primary film 5.1 % lower adds 1.8 to the primary resistance, which is 1.3 % of U or 0.15 K if it were not calibrated, below the 0.33 K tolerance.

**E3. Effect on the admissibility of the fouling resistance.** With the T9 budget the residual for fouling is +10.7 (Gorenflo), +10.8 (Thom), +1.6 (Jens–Lottes). With the primary film 5.1 % lower: +8.9, +9.0, −0.2. ADR 0036 uses this.

**E4. The time-order loss is the degree of exactness of the time collocation.** PR #118 measures slab-end orders 1.8, 4.0, 4.2 for N_t = 1, 2, 3 with time-dependent data and 2.9, 4.9, 7.0 for an autonomous linear problem. Testing the upwind time-DG equation with the constant shows that the slab-end value contains the time integral of the interpolated data. The interpolant at N_t + 1 Chebyshev–Lobatto nodes is integrated exactly for polynomial data of degree N_t when N_t is odd and N_t + 1 when N_t is even (the node polynomial (1 − τ²)T′_{N_t} is odd for even N_t and integrates to zero). The global order is therefore N_t + 1 for odd and N_t + 2 for even N_t: 2, 4, 4. This is what was measured. It is not stiff order reduction. With M_t + 1 nodes, M_t = 2N_t + 1, the same argument gives at least 2N_t + 2.

**E5. Conservation does not need unpadded collocation.** T5 Prop. 9.1 requires that wall and fluid use the same nodal function of τ. T6 Prop. 4.2 proves the same identity for port fluxes at M_t + 1 padded nodes followed by the projection Π_N, because ∫Π_N g = ∫g. D15 prescribes padded nodes and Π_N for nonlinear terms, and the pump of PR #114 does this in time.

**E6. Steady solves.** PR #118: with D17 scaling a steady solve ends at u^{1/3} of the predictor residual; the coupled heat-up needed three calls (4, 4 and 0 Newton iterations). The proposed D24 item 6 and T8 Def. 5.1 define the certificate as a solve that returns at the initial guess, and T8 Prop. 5.2 bounds the calls by r + 2 (five from a start with B ≤ T).

**E7. Two copies of the transport properties.** PR #119 has `stdg::eos::transport` (IAPWS R12-08 and R15-11, read; Chebyshev surrogates of ln μ and ln(λ₀λ₁); λ₂ real-valued only). PR #118 has `stdg::heat::water` (same releases, read; all functions templated on real, complex and dual, including λ₂). PR #118 states that λ₂ is 0.8 to 1.4 % of λ for primary liquid at 15.5 MPa and 560 to 590 K.

**E8. Gap conductance.** Fuel temperatures are reported, not predicted (ADR 0021). In a steady state all rod power reaches the coolant whatever the gap conductance is.

## Decision

### 1. Turbulent correlation (item 1)

- The correlation is a named input of each surface; `LiquidConvection::Options` has no silent default.
- The APR1400 model uses Dittus–Boelter at M1 and M2, with the exponent fixed per surface: 0.4 on the fuel rods, 0.3 on the primary side of the steam generator tubes.
- Gnielinski is the sensitivity case. The correlation is assumption U31 of `steady-state.md` §5. The gate report gives the calibrated parameter (secondary coefficient at M1, fouling resistance at M2) for both.
- Reasons: no class P quantity depends on the choice to first order (E2); the T9 budget was computed with a Dittus–Boelter form; Gnielinski needs a friction factor and a choice of its roughness, which adds an input; neither paper has been read, so a claim that one is more accurate has no basis in the project yet.
- The ruling is revisited when the sources are read (ADR 0030 §2) or if the DCD is found to state the correlation of its own analysis. A search excerpt of DCD Tier 2 §4.4 (ADAMS ML14209A496) names Dittus–Boelter and Jens–Lottes for the fuel cladding; the document could not be opened and the excerpt is not used as evidence. WP-DATA reads the passage in Rev. 3.

### 2. Laminar–turbulent transition (item 2)

- The C³ septic smoothstep in γ = (Re − 2300)/(10⁴ − 2300) between Nu_lam and the turbulent correlation is adopted. It meets T9's requirement: Nu is C³ on Re ≥ 0 and Nu(0) = Nu_lam > 0.
- Nu_lam (default 48/11, circular tube with uniform flux) and the two bounds are declared inputs of the surface and are printed in the run report.
- The blended Nu must not decrease with Re. This holds if the turbulent value at the lower bound exceeds Nu_lam; the closure checks it at construction for the Prandtl range of its fluid and reports the result. A test asserts dNu/dRe ≥ 0 across the blend.
- The Nusselt function is exported as a free function `nusselt(Re, Pr, options)` templated on the scalar type, so that the T9 closures (WP-CLOS) evaluate the same function at the phase velocities (T9-D2).

### 3. Unread correlation sources (item 3)

ADR 0030 §2 applies. Both correlations and the bounds stay marked `not read`; WP-HS reads a source that prints them before gate M1.

### 4. Alloy 690 (item 4)

The datasheet stays the source. The tabulated values are removed from `materials.hpp`; the four coefficients of the two linear fits, the residuals and the provenance stay (ADR 0030 §1.4). The tube wall is 49 % of the evaporator resistance (T9 §7.2), so its conductivity is assumption U30 with a range of ± 5 %. The model value is the series of `stdg::heat`; the 17.5 W/(m K) of ADR 0023 and the 17.3 W/(m K) of T9 are estimates and are not inputs.

### 5. Omitted materials (item 5)

Carbon steel and alloy 600 are added when a source with both k and c_p has been read. No steady-state quantity needs them.

### 6. Constant densities (item 6)

Adopted, with T5 Remark 1.2. The density of each material is the value at the temperature at which the geometry is specified, so that the mass per unit length is that of the drawing. The documentation states that fuel temperatures therefore carry no gap-closure effect.

### 7. Transport properties (item 7)

- One implementation: `stdg::eos::transport` of PR #119. `include/stdg/heat/water_transport.hpp` is deleted and `stdg::heat` uses the shared headers.
- PR #119 merges first. Before that it takes over from PR #118 the templated critical enhancement λ₂ (real, complex, dual), so that λ and its exact derivatives come from one place. The viscosity and the background conductivity are the Chebyshev surrogates (D15); λ₂ is evaluated pointwise from EOS outputs.
- λ₂ is kept (E7).
- The industrial evaluation of ζ(T_R) in R15-11 Eq. (25) is piecewise in density. PR #119 measures and documents the jump of λ and of its derivatives at the range boundaries for liquid states between 273 and 650 K. If a jump exceeds the round-off bound of λ, the result is put to the decision authority with the measured sizes; no smoothing is added before that.

### 8. Time collocation (item 8)

- Data and nonlinear terms of the heat structure (source, boundary data, Θ(H), k, gap conductance, surface closures) are evaluated at the M_t + 1 padded Chebyshev–Lobatto time nodes of the slab, M_t ≥ 2N_t + 1 as for the fluid faces (#29, T6 Def. 4.1), and projected with Π_N. This is D15 as written.
- Wall and fluid use the same nodal flux values at those nodes and the same projection (E5).
- Acceptance: the manufactured solution with time-dependent data shows slab-end orders 2N_t + 1 for N_t = 1, 2, 3 with a two-sided verdict, and the enthalpy identity of T5 Prop. 7.2 still holds to rounding.
- T5 §7 and Prop. 9.1 are amended by the theory track: the time collocation paragraph, the proof with padded nodes, and a check script for E4.
- If the identity cannot be kept with padded nodes, the item returns to the decision authority with the measured defect.

### 9. D17 magnitude of the wall (item 9)

U = max over nodes of ρc_p(T)|T| is adopted: H is defined up to a constant, and the magnitude must not depend on it. B from the canonical predictor with the fluid inputs of the initial guess is adopted. In the coupled assembly the row magnitude T = |J|·U includes the fluid columns, with the fluid magnitudes of D17; the own-block value is allowed only for the stand-alone structure. Without the fluid columns the round-off floor γ_n·T of the coupling term is underestimated and the certificate of §10 may not be reachable.

### 10. Steady solves (item 10)

The repeated solve is the certificate of the proposed D24 item 6 and T8 Def. 5.1, and is adopted in that form: the solve is repeated from the returned state with the scaling recomputed until KINSOL returns `KIN_INITIAL_GUESS_OK`; at most r + 2 calls (T8 Prop. 5.2); otherwise the state is reported as not certified with max |F_i|/(γ_n T_i). `stdg::heat` does not implement its own loop; the steady-state driver of WP-SS (#88) does. This item takes effect with D24; if D24 changes, this item follows it.

### 11. Coupling to the production fluid (item 11)

- PR #67 (system slab) and WP-BN (#80, PR #121) provide a per-node external source hook at the padded space-time nodes: values of the wall source per phase equation, the block ∂/∂U of the fluid state and the block ∂/∂T_w. For the single-phase fluid the source is P_s q″ in the energy equation.
- The closure interface returns the three channels of T9-D1 with their derivatives with respect to the wall temperature and the closure inputs: liquid sensible, vapour sensible, wall evaporation. `WallFlux::to_interface` is renamed `to_evaporation`. The conversion of the evaporation flux into mass and energy sources belongs to T9 Def. 2.2 and 2.3 (vapour created at the saturation enthalpy with the two-pressure saturation temperature) and to WP-CLOS; the comment in `closure.hpp` that defines Γ_w with h_lv is removed.
- The station preconditioner of T5 Prop. 9.2 goes to `stdg::precond`.
- Both are done in a new work package, WP-HSI (heat structure integration), which depends on #67, #118 and #119.

### 12. Test fluid (item 12)

`tests/heat/test_fluid.hpp` stays in the tests until WP-HSI replaces it by the system slab. It is not installed and not used outside `tests/heat/`.

### 13. Gap gas (item 13)

No gap gas correlation is built in. The gap conductance of the APR1400 fuel rod is a constant input, assumption U32: the DCD value if Chapter 4 publishes one (WP-DATA reads it), otherwise an assumed value with a range. It affects reported fuel temperatures only (E8). A correlation is added when a source has been read.

## Alternatives considered

- **Gnielinski for the plant model.** Not rejected on accuracy, which the project cannot judge yet (ADR 0030 §2). Kept as the sensitivity case.
- **Gnielinski's linear interpolation in the transition.** Rejected: C⁰, and Newton needs a continuous Jacobian (T9 R-S).
- **Keep unpadded time collocation** (PR recommendation). Rejected: it limits the scheme to order N_t + 1 or N_t + 2 for any time-dependent or nonlinear term (E4), below the 2N_t + 1 that the fluid and the kinetics have, and it departs from D15.
- **Project only prescribed data through a higher-degree interpolant.** Rejected: the same loss applies to the nonlinear terms.
- **Transport properties in `stdg::heat`, moved later.** Rejected: PR #119 already has the shared place; two copies of the IAPWS coefficients would be merged in the same week.
- **Drop λ₂.** Rejected: it is up to 1.4 % of λ at primary conditions and the release includes it.
- **A gap conductance model from memory.** Rejected (ADR 0030 §2).

## Consequences

- Merge order: #119, then #118 rebased on it.
- PR #118 changes before merge: items 1, 2, 4, 6 (documentation), 7, 8, 9 (documentation and interface), 11 (rename and comment) and 13 (documentation). Items 3, 5, 10, 12 need no code change in this PR.
- New assumptions U30 (tube wall conductivity), U31 (single-phase convection correlation) and U32 (gap conductance) in `steady-state.md` §5. Numbering starts at U30 to avoid collision with a parallel batch.
- T5 gets an amendment (item 8). T9 §9 "Requirements for WP-HS" becomes a reconciliation with this record.
- WP-HSI is a new work package for the lead to open.
