# Heat structures (`stdg::heat`, WP-HS)

Radial heat conduction in walls, fuel rods and tubes, discretised with space-time Chebyshev DG, and the wall heat transfer to the fluid. The heat structures are components of the same KINSOL slab system as the fluid (PLAN.md D8). Issue #96 tracks the work. The mathematical reference is theory chapter [T5](theory/T5-radial-conduction.md); this page documents the code and what was measured.

Headers (all in `include/stdg/heat/`; `heat.hpp` includes everything):

| Header | Contents |
|---|---|
| `scalar.hpp` | Scalar types for the templated kernels: `real`, `std::complex<real>` (complex-step checks), forward-mode `dual<n>` (exact Jacobians; the single dual type `stdg::euler::dual`) |
| `material.hpp` | `Material`: k(T) and ρc_p(T) as Chebyshev series, e(T) = ∫ρc_p as their exact antiderivative, the inverse T = Θ(H), extension outside the fitted range |
| `materials.hpp` | UO₂, Zircaloy, SS304, SS316, alloy 690, constant; sources below |
| `closure.hpp` | Surface closures: the `SurfaceClosure` interface, `Adiabatic`, `Robin`, `WaterTransport` (adaptor to `stdg::eos::transport`), the free function `nusselt(Re, Pr, options)` with its monotonicity check, and `LiquidConvection` (single-phase liquid, correlation named per surface) |
| `structure.hpp` | `Geometry` (layers, gaps), `RadialModel` (elements, exact operators, the templated spatial residual) |
| `axial.hpp` | `AxialMesh`: the structure's curve (`geom::Centerline`), arc-length interval, axial elements, degree, station positions and measures (D51, ADR 0051) |
| `coupling.hpp` | `FluidPort`: what a fluid component provides to the walls it wets |
| `slab.hpp` | `TimeOps` (time operators and the padded time collocation), `HeatStructure`, a `dg::SlabComponent`: slab residual, exact Jacobian blocks, J v, D17 scaling, outputs for the fluid |

The water transport properties are not part of `stdg::heat`: the closures use `stdg::eos::transport` (PR #119) through `WaterTransport` (ADR 0032 §7).

## Discretisation

This section summarises T5 and says where the code deviates or adds to it.

- **Unknown.** At each station, the unknown is the Chebyshev coefficient vector of the volumetric enthalpy H = e(T) (J/m³) on every radial element (T5 §7, H-form). Temperatures exist only at nodes: T_j = Θ(H(ξ_j)) at the CGL nodes, and T_h, k_h are their CGL interpolants.
- **Elements.** Each element uses the unweighted kernel of T5 Defn. 2.1, so the geometry enters only through (C, a, f):
  - the r-form (x = r, C = r, a = r k, f = r q''') off the axis;
  - the s-form (x = r², C = ½, a = 2 s k, f = ½ q''') for the element that touches r = 0.

  The axis element is T5's recommendation (E). It has no face at r = 0. Each layer is split into elements of equal radial width, with a degree N ≥ 1 per layer.
- **Exact integrals.** Mass, stiffness ∫ a T_h' T_i', the Gram matrix of the trace constant and the source load are all integrals of polynomials. They are evaluated exactly from the closed form ∫ T_a T_b T_c dξ (product formula plus ∫ T_k = 2/(1 − k²)), so no quadrature rule is involved.
- **Faces.** SIP between elements in contact (also across layers in perfect contact), with σ = μ_L + μ_R and μ = a_f² eᵀG⁻¹e / h. G is the Gram matrix of T_0..T_{N−1} in the weight a_h (T5 Prop. 5.1). The penalty therefore depends on the state, and it is differentiated exactly, including the Gram solve (LDLᵀ in the scalar type).
- **Gap faces** carry the physical flux Q = H_g (T₋ − T₊) per radian (T5 Defn. 5.1). The gap conductance per radian is

  H_g = r₋ h_contact + k_gas(T̄)/ln(r₊/r₋) + r₋ σ_SB ε_eff (T₋² + T₊²)(T₋ + T₊),

  where k_gas is an optional `Material` and ε_eff is the grey concentric-cylinder emissivity.
- **Surfaces.** Each surface adds + r_s q''_s T_i(ξ_s), where q'' is the outward flux density from the closure, evaluated once per (station, surface, padded time node).
- **Safeguard** (T5 §5.2). If the interpolant k_h falls below half the smallest nodal conductivity, then kc_j, j ≥ 1, are scaled by the largest admissible s, found by bisection. The minimum of a Chebyshev series is decided exactly by subdivision: re-expand on the sub-interval from its CGL values, refute on a sampled value, prove with c₀ − Σ|c_j|. s is frozen in the Jacobian, and the complex step takes the same branch. `HeatStructure::damped_elements` counts the evaluations where s < 1 (an under-resolution diagnostic).
- **Time** (ADR 0032 §8, review B1). Upwind time DG in strong form, with the padded time collocation of D15 as in `dg::ScalarSlab` (T1 §6.4) and the fluid faces:

  R[a] = Σ_m L_τ[a,m] M W_m − ℓ⁻[a] M Hⁿ + (Δt/2) Σ_q P[a,q] S(H(τ_q), y_q, t_q),  P = Π_N V_M⁻¹.

  S is the spatial residual evaluated at the M_t + 1 CGL time nodes τ_q of degree M_t ≥ 2N_t + 1 (`Options::time_padding`, default 2N_t + 1): the enthalpy series is evaluated there (E[q,m] = T_m(τ_q)), every data and nonlinear term (source, boundary data, Θ(H), k, gap conductance, surface closures) is evaluated at those nodes, and the result is projected onto P_{N_t} with Π_N, the unweighted L² projection. Because ∫Π_N g = ∫g, row 0 keeps the enthalpy identity of T5 Prop. 7.2 exactly, with the time integral now taken with the weights qw_q = Σ_a w_a P[a,q] of the (M_t + 1)-node CGL quadrature. Without padding (the first version of this PR) the time integral of the data is exact only to degree N_t or N_t + 1 and the slab-end order with time-dependent data is N_t + 1 (odd N_t) or N_t + 2 (even N_t) (ADR 0032 E4); with padding it is 2N_t + 1 (Verification). Π_N is computed once per degree in long double (Gram solve on the Chebyshev coefficients). Time degrees 1..8 are available. **Steady mode** (`Options::steady`) has one level and R = S(H, y, t).
- **Source.** `set_volumetric_source(q'''(station, layer, r, t))` takes the source, which is CGL-interpolated in r and t. `set_power(layers, P'(station, t))` deposits fractions of a linear power with radial shapes. Each shape is renormalised on the discrete space, 2π Σ_e (M_e V⁻¹ g)[0] = 1 (T5 §8), so the deposited power is exactly Σ fraction · P' (tested to 8 ε).
- **Initial data.** `set_temperature` sets the CGL interpolant of e(T(r)). `set_temperature_projected` sets the mass-weighted projection (through a degree-64 interpolant), which is the consistent start for a transient with a non-polynomial profile. The difference matters: the Bessel-series cylinder at N = 7 has an error of 4·10⁻⁸ with interpolated initial data and 9.3·10⁻¹¹ with projected initial data, the second matching T5's table.

## Coupling to the fluid (T5 §9)

**Stations.** The stations belong to the structure (D51, ADR 0051 §1). A structure is defined on a `geom::Centerline` and an interval [a, b] of its arc length, and owns its axial elements, its axial degree N_w ≥ 1 and its stations; `heat::AxialMesh` (`include/stdg/heat/axial.hpp`) holds the curve, the interval, the element boundaries, the degree, and the station positions and measures, and `HeatStructure` is constructed with it. The stations are the CGL nodes of every axial element, duplicated at element boundaries (station k(N_w + 1) + j at ξ_j = cos(πj/N_w), descending in each element), and one radial wall sits at each. The measure of a station is the integral of its CGL cardinal function, ℓ_{k,j} = (h_k/2)∫ℓ_j dξ; the total wall energy 2π Σ_s ℓ_s E_s, and the total heat flow Σ_s ℓ_s P_s q''_s use these measures. Stand-alone structures in the tests use a straight curve (`AxialMesh::straight`). Every attachment in this PR is coincident (ADR 0051 §2): the structure has the channel's element boundaries and degree, so station s is the fluid's node s and the structure's measures equal the fluid's integral weights (`test_heat_coupled` asserts this to rounding). `FluidPort` reports its number of stations only as a contract check. Attachments with other boundaries or degrees (transfer operators of `stdg::cheb`) come with issue #130.

**Time nodes.** Wall and fluid exchange values at the padded time nodes of the heat structure: `HeatStructure::time_nodes()` = M_t + 1 nodes at `time_node_tau()` (τ_0 = 1, descending). `FluidPort::trace` and `trace_tangent` receive these τ and return the closure inputs there; every `surface_flux*` output has one value per padded node. The fluid integrates the same nodal fluxes with the same projection P (`time_ops().P`), so wall + fluid enthalpy is conserved exactly (T5 Prop. 9.1 with padded nodes, T6 Prop. 4.2; ADR 0032 E5).

**Wall ← fluid.** A closure reads its inputs at every padded time node through `FluidPort::trace` (liquid convection: ρ, ρu, ρE of the liquid). The directional derivative comes from `FluidPort::trace_tangent`, which makes J v exact in the fluid direction. `FluidPort::input_magnitudes` supplies the D17 magnitudes of the fluid columns (Solver scaling).

**Wall → fluid.** The heat structure provides these per station and padded time node:
- `surface_flux` gives q'' (W/m²), split by destination (`WallFlux`: to_liquid, to_vapour, to_evaporation, the three channels of T9-D1);
- `surface_flux_tangent` gives its directional derivative in wall and fluid directions;
- `surface_flux_partials` gives ∂q''/∂y, for the fluid's own diagonal block;
- `wetted_perimeter` gives P_s = 2π r_s.

The fluid source per unit length is P_s q''. The same closure value enters both residuals, so wall + fluid enthalpy is conserved exactly (T5 Prop. 9.1, tested below).

**Boiling closures (L5b)** implement the same `SurfaceClosure` interface:
- `num_inputs()` declares the fluid variables they read (layout defined by the closure);
- `eval` returns the flux split by destination; `to_evaporation` is the wall evaporation channel. Its conversion into mass and energy sources belongs to T9 Def. 2.2 and 2.3 and to WP-CLOS, not to the heat structure (ADR 0032 §11);
- one template `flux<S>` gives all four scalar types (`ClosureT`).

**Remaining for the production fluid (WP-HSI, ADR 0032 §11).** The SystemSlab of the Baer–Nunziato fluid (#67) must:
1. implement `FluidPort` (trace at the padded nodes of the structure, and `input_magnitudes`);
2. add the per-node source P_s q''_s to its phase energy rows, projected with the same P;
3. add ∂(P_s q'')/∂y · ∂y/∂U to its element blocks.

T5 Prop. 9.2 recommends a station block [fluid; wall] factored with the wall Schur complement as the preconditioner. That needs the network preconditioner and is not done here: the heat structure contributes its own station blocks (block Jacobi). The coupled test converges in 3–4 Newton iterations per slab with this.

## Solver scaling (D17, ADR 0017)

- `u_scale = 1/U`, with U = max over the slab-start nodes of ρc_p(T)|T|. This is the magnitude of the enthalpy content; H itself is zero at the lower end of the property range.
- `f_scale = 1/S`, with S = max(B, 100 γ_n T / uround^{1/3}), where:
  - B is the largest residual of the predictor (Hⁿ held constant in time; fluid inputs from the initial guess);
  - T = max_i Σ_j |J_ij| U_j, the row magnitude of the wall rows. In the coupled assembly it includes the fluid columns (ADR 0032 §9): the port supplies, per closure input y_k at each padded node, the magnitude m_k = Σ_j |∂y_k/∂U_j| U_j of the fluid columns y_k depends on (`FluidPort::input_magnitudes`, with the fluid's own D17 magnitudes), and `compute_scaling` adds Σ_k |∂R_r/∂y_k| m_k (exact, dual numbers) to every wall row r. The own-block value T_own is used only for a stand-alone structure (no closure inputs). If a port with closure inputs does not provide the magnitudes, `fluid_columns` is false in the report;
  - n is the station block size.

  `compute_scaling` exposes the numbers (U, B, T, T_own, S, γ_n, fluid_columns). In the coupled heat-up test T = 2.984·10⁷ with the fluid columns and T_own = 2.965·10⁷.
- KINSOL keeps its default tolerances.
- For a steady problem, the result is accepted as the new slab-start state and the solve is repeated until it returns at its initial guess. B is then the residual of the last iterate, and the solve ends at the round-off floor. In the coupled heat-up test this takes 3 calls (4, 4 and 0 Newton iterations), and the analytic energy balance then holds to 1.2·10⁻¹⁴. This loop is in the test only: the certificate of D24 item 6 / T8 Def. 5.1 is implemented by the steady-state driver of WP-SS (#88), not by `stdg::heat` (ADR 0032 §10).

## Materials

Each correlation is interpolated at the CGL nodes of degree 128 on its range. The series is cut after the last coefficient above the noise plateau, (M + 1) u max|c_k| (M = 128, u the unit round-off; review N3): a polynomial correlation therefore keeps exactly its degree (Zircaloy k quadratic and ρc_p linear, the stainless steels linear, tested), and a non-polynomial one is cut where its coefficients reach rounding. No tolerance is chosen. The fit error against the correlation is measured at construction and stored.

Outside the range (T5 §7):
- k is extended as a constant;
- e is extended linearly with the end value of ρc_p, so Θ is defined globally.

Θ is computed by bracketed Newton to rounding, plus one Newton correction in the scalar type, so dT/dH = 1/ρc_p exactly. A non-finite H gives T = NaN (no exception): the residual is then non-finite, which the KINSOL wrapper treats as an inadmissible state (D19, review N6).

| Material | Range (K) | k | ρc_p | Source (read) | Fit error k / ρc_p |
|---|---|---|---|---|---|
| UO₂ (95 % TD default) | 298.15–3120 | Fink (2000) k₉₅, porosity correction | Fink (2000) c_p, ρ = td · 10963 kg/m³ | IAEA-TECDOC-1496 §6.1.1 (reproduces Fink 2000 / ANL/RE-97/2); density and molar mass from ANL/RE-97/2 (OSTI 464186) | 2.1e-15 / 1.4e-15 |
| Zircaloy | 300–1100 (α phase) | 12.767 − 5.4348e-4 T + 8.9818e-6 T² | 6501 (255.66 + 0.1024 T) | IAEA-TECDOC-1496 §6.2.1 | 7.8e-16 / 6.8e-16 |
| SS304 | 300–1700 | 8.116 + 0.01618 T | 7894 · 4184 (0.1122 + 3.222e-5 T) | C.S. Kim, ANL-75-55 (1975), OSTI 4152287 | 1.3e-15 / 6.8e-16 |
| SS316 | 300–1700 | 9.248 + 0.01571 T | 7954 · 4184 (0.1097 + 3.174e-5 T) | same | 8.0e-16 / 1.2e-15 |
| Alloy 690 | 298.15–1373.15 | linear Chebyshev series, two coefficients | linear Chebyshev series, two coefficients, ρ = 8190 | Special Metals SMC-079 datasheet, Table 3 (manufacturer data, read) | exact (the series is the model); fit residuals to the datasheet max 0.18 W/(m K) (rms 0.075), 0.85 J/(kg K) (rms 0.41) |

Alloy 690: only the four fit coefficients (k₀, k₁, c₀, c₁ on [298.15, 1373.15] K), the residuals and the provenance are committed; the datasheet values are not (D30, ADR 0030 §1.4, ADR 0032 §4). The tube wall is 49 % of the evaporator resistance (T9 §7.2), so its conductivity is assumption U30 with a range of ±5 %; the model value is this series (the 17.5 and 17.3 W/(m K) of ADR 0023 and T9 are estimates, not inputs). Below 100 °C the conductivity fit extrapolates the table.

The provenance strings in `materials.hpp` say what was read where. Bibliographic data of Fink (2000), J. Nucl. Mater. 279:1–18, were checked against Crossref. The check values printed in the sources are reproduced in `test_heat_materials`: Zircaloy k(600 K) = 15.67, SS304 and SS316 k(300 K).

Not provided:
- **Carbon steel.** IAEA-TECDOC-1496 gives k only for one Russian grade and no c_p.
- **Alloy 600.** TECDOC gives k only.
- **A gap gas correlation.** None was read; the gas conductivity is a user `Material`. The gap conductance of the APR1400 fuel rod is a constant input, assumption U32: the DCD value if Chapter 4 publishes one, otherwise an assumed value with a range. It affects reported fuel temperatures only: in a steady state all rod power reaches the coolant (ADR 0032 §13, E8).

Carbon steel and alloy 600 are added when a source with both k and c_p has been read (ADR 0032 §5).

**Densities are constant** (T5 Remark 1.2, ADR 0032 §6): thermal expansion is not modelled. The density of each material is its value at the temperature at which the geometry is specified, so that the mass per unit length is that of the drawing. Fuel temperatures therefore carry no gap-closure effect.

## Wall heat transfer

**Transport properties** (ADR 0032 §7). One implementation, `stdg::eos::transport` (PR #119, documented in [friction.md](friction.md) §7): IAPWS R12-08 viscosity (industrial, μ₂ = 1) and R15-11 conductivity with the critical enhancement λ₂ and the industrial ζ_R of Eq. (25). The closures call it through `heat::WaterTransport`, a small adaptor for real, complex and dual arguments: μ and λ₀λ₁ are the Chebyshev surrogates of ln μ and ln(λ₀λ₁) (D15), lifted to the scalar type with their exact partial derivatives; λ₂ is the templated `iapws::critical_enhancement`, evaluated pointwise from the EOS outputs (c_p, c_v, (∂ρ/∂p)_T, μ). `test_heat_closures` checks the adaptor against the IAPWS formulas (μ 1.2e-14, λ 2.5e-14, ∂μ 2.5e-13 relative); the release check tables are tested in `tests/eos/test_transport.cpp`. λ₂ is 0.8–1.4 % of λ for PWR primary liquid and is kept. The jumps of the Eq. (25) density ranges are kept (D38, ADR 0038; friction.md §7.1): the closures use `critical_enhancement` as it is, and the range index j that was used is returned in `enhancement_parts::range` (and by `iapws::conductivity_with_range`) for failure and gate reports. Order tests with heat transfer state whether their states cross a range boundary (ADR 0038 §3).

**`LiquidConvection`.**
- q'' = F · Nu λ / D_h · (T_s − T_f), with Re = ρ|u|D_h/μ and Pr = μc_p/λ at the bulk liquid state.
- The bulk state comes from the EOS surrogate A runtime:

  T, c_v = 1/T_e, (∂p/∂ρ)_T = p_ρ − p_e T_ρ/T_e, c_p = c_v c²/(∂p/∂ρ)_T.

- Nu is the free function `nusselt(Re, Pr, options)` (templated on the scalar type, exported for the T9 closures, T9-D2):

  Nu = (1 − s) Nu_lam + s Nu_turb(Re, Pr),  s = S₇(γ),  γ = clamp((Re − Re_lam)/(Re_turb − Re_lam), 0, 1),

  with S₇ the septic smoothstep, so Nu is C³ on Re ≥ 0 and Nu(0) = Nu_lam > 0 (ADR 0032 §2).
- `NusseltOptions` are the declared inputs, printed by `LiquidConvection::report()`: the correlation (`dittus_boelter`: 0.023 Re^0.8 Pr^n with n required; `gnielinski`), Nu_lam (default 48/11, circular tube with uniform flux) and the transition bounds Re_lam = 2300, Re_turb = 10⁴. **There is no default correlation**: an unnamed correlation, or Dittus–Boelter without its exponent, is rejected (ADR 0032 §1). The APR1400 model uses Dittus–Boelter with n = 0.4 on the fuel rods and 0.3 on the primary side of the SG tubes; Gnielinski is the sensitivity case (assumption U31).
- **Monotonicity** (ADR 0032 §2). The blended Nu does not decrease with Re if Nu_turb(Re_lam, Pr) ≥ Nu_lam and Nu_turb is non-decreasing on the band. `check_nusselt(options, Pr_min, Pr_max)` checks both on 33 Prandtl × 257 Reynolds samples (exact slopes, dual numbers); `LiquidConvection` runs it at construction for the Prandtl range of its fluid (default 0.7–14; liquid water at 275–620 K has Pr 0.81–12.6) and throws if it fails. Margins Nu_turb(2300) − Nu_lam: 5.39 (DB, n = 0.4), 5.74 (DB, n = 0.3), 2.85 (Gnielinski); `test_heat_closures` also asserts dNu/dRe ≥ 0 on a finer independent grid, and that Nu_lam = 30 is reported non-monotone and rejected.
- At a PWR channel state (15.5 MPa, 580 K, 5 m/s, D_h = 11.8 mm):
  - Re = 4.89e5, Pr = 0.876;
  - Dittus–Boelter h = 36409 W/(m² K);
  - Gnielinski h = 34537 W/(m² K), 5.1 % lower.

**Sources.** The correlation formulas are the standard forms. The bibliographic data of Winterton (1998) and Gnielinski (2013) were checked against Crossref, but **the papers themselves were not read** (paywalled): both correlations and the 2300/10⁴ bounds are marked `not read` (ADR 0030 §2, ADR 0032 §3); WP-HS reads a source that prints them before gate M1.

## Verification

Tests are in `tests/heat/`, label `heat`; run them with `ctest -L heat`. All numbers below are from the test output (g++ 13.3, Release).

| Test | Case | Result |
|---|---|---|
| `test_heat_steady` | Rod with uniform source, Robin surface (exact: quadratic in s and in r), 1 or 3 elements | max error ≤ 6.8e-13 K at T ≈ 1020 K |
| | Annulus, Robin on both sides, vs log profile / series resistance | 1.5e-1, 2.5e-3, 6.2e-5, 1.6e-6, 1.2e-9, 1.3e-12 K for N = 1, 2, 3, 4, 6, 8; inflow = outflow to rounding |
| | Fuel (k = 1/(A+BT)) / gap / clad (k = c₀ + c₁T), Kirchhoff exact solution | 2.3e-2, 2.8e-3, 4.6e-6, 5.2e-9, 5.0e-12 K for N = 3, 4, 6, 8, 10 |
| `test_heat_transient` (label `slow`) | Bessel-series cylinder, N_t = 8, 4 slabs, Bi = 1 | 1.1e-4, 1.3e-7, 9.3e-11, 8.5e-13, 2.8e-13 for N = 3, 5, 7, 9, 11 (as T5 §6) |
| | Same, Bi = 100 | 1.6e-4, 1.2e-6, 1.5e-9, 6.3e-13 for N = 3, 5, 7, 9 |
| | Slab-end order in time (Bessel, autonomous linear) | 3.1/2.9, 5.4/4.9, 8.1/7.0 for N_t = 1, 2, 3 (expected 2N_t + 1) |
| | Eigenfunction manufactured solution (review B2): T = 600 + A(t) J₀(βr), βJ₁(β) = (h/k)J₀(β), k = 2, ρc_p = 1, h = 10, A = 100(1 + sin(3t)/2), time-dependent source; N = 14, 2 elements, 4/8/16/32 slabs to t = 1; two-sided gate \|p − (2N_t+1)\| ≤ 0.5 on pairs above 1e-10 K | orders 2.91/2.90/2.93, 4.78/4.91/4.96, 6.99/6.96/6.91 for N_t = 1, 2, 3 (last N_t = 3 error 1.9e-11 K) |
| | Nonlinear autonomous case: k(T), ρc_p(T), constant Robin, initial data satisfying the Robin condition; vs the same mesh at N_t = 7, 64 slabs; two-sided gate on pairs above 1e-9 K | orders 2.78/2.88/2.93, 4.90/4.94/4.97, 6.83/6.61/(5.26 at 1.2e-10 K, not gated) for N_t = 1, 2, 3 |
| | Stiff-reduction case (the first manufactured solution, kept and documented): k(T), ρc_p(T), time-dependent source and Robin data; space | 1.6e-1, 1.7e-4, 8.6e-8, 2.6e-11, 8.0e-13 K for N = 2, 4, 6, 8, 10 |
| | Stiff-reduction case; time orders (gate: stage order N_t + 1) | 2.92/2.95, 4.78/3.15, 4.54/4.53 for N_t = 1, 2, 3 (unpadded: 1.8, 4.0, 4.2) |
| | Enthalpy balance identity (T5 Prop. 7.2) with padded nodes: UO₂ k(T) and non-polynomial ρc_p, SIP, gap with gas and radiation, nonlinear closure, time-dependent power | ≤ 7.0e-16 relative at perturbed and converged states, N_t = 1, 2, 3 |
| | Power normalisation | exact to 8 ε |
| | Non-finite enthalpy (D19) | NaN or ∞ in H: no exception, non-finite residual |
| | `element_at` at element ends computed differently from the mesh (review N6) | found within 4u; gap and outside give nullptr |
| `test_heat_jacobian` | Station blocks vs complex step (same structure; steady, N_t = 1, 2, 3) | ≤ 5.2e-16 relative |
| | J v of wall rows incl. the fluid direction (liquid convection on the EOS, fluid data at the padded nodes) vs complex step | 6.1e-15 |
| | `surface_flux_partials` vs complex step | 1.9e-12 |
| | Safeguard probes of T5 `t5_kbound.py` | s = 0.874, 0.801, 0.771 (T5: 0.87, 0.80, 0.77), s = 1 when resolved; block with active safeguard vs complex step 8.5e-16 |
| | SIP operator, 3 layers + gap + Robin, N = 2..12 | symmetric to 3.5e-16, Cholesky succeeds (T5 Prop. 5.1) |
| `test_heat_closures` | `WaterTransport` vs the IAPWS formulas of `stdg::eos::transport` | μ 1.2e-14, λ 2.5e-14, ∂μ 2.5e-13 relative |
| | Closure derivatives (duals vs complex step), laminar, blend and turbulent | ≤ 2.9e-12 relative |
| | Blend smoothness at Re = 2300 and 10⁴, both correlations | value and slope continuous |
| | `nusselt` free function: declared Nu_lam and bounds used; dual vs complex step | ∂/∂Re, ∂/∂Pr to 1e-12 |
| | No default correlation | unnamed correlation, DB without exponent, inverted bounds rejected |
| | Monotonicity: dNu/dRe ≥ 0 and non-negative steps on 65 Pr × 4000 Re (DB 0.4, DB 0.3, Gnielinski); `check_nusselt` agrees; Nu_lam = 30 rejected | min slope 0 (laminar plateau), margins 5.39, 5.74, 2.85 |
| `test_heat_materials` | Fits, e' = ρc_p, Θ(e(T)) = T, extension | fit errors ≤ 1.3e-14; inverse ≤ 3.5e-16 |
| | Plateau cut keeps polynomial degrees; alloy 690 is its four coefficients | Zircaloy 3/2, SS 2/2 terms |
| `test_heat_coupled` | Single-pipe steady heat-up: UO₂/gap/Zircaloy rod in a 1 m pipe (2 elements, N = 4, 10 stations), 18 kW/m, 0.3 kg/s at 15.5 MPa, liquid convection (Dittus–Boelter, n = 0.4) on the EOS surrogate, KINSOL with D17 scaling (T with the fluid columns) and default tolerances | ṁ(h_out − h_in) = P'L to 1.2e-14 relative |
| | Station measures of the rod (pipe's boundaries and degree, straight curve) vs the fluid's integral weights (D51) | equal to rounding (measured 0); Σ ℓ_s = L to rounding |
| | Coupled J v (fluid + wall) vs central differences | ≤ 1.3e-9 (difference-quotient truncation) |
| | Transient after a 10 % power step, N_t = 2, 5 slabs: wall + fluid balance identity (fluxes at the padded nodes) | identity to ≤ 8e-11 J on 90 J per slab; converged imbalance ≤ 1.1e-6 J |

The test fluid in `tests/heat/test_fluid.hpp` is an enthalpy-transport pipe at fixed pressure with a constant heat capacity density, so the analytic balance is exact. It exists only to exercise the interface; the production coupling is to the Baer–Nunziato slab.

## Open items

1. **Stiff order reduction.** With padded nodes the forced, non-eigenfunction manufactured solution still shows orders below 2N_t + 1 (3.15 for N_t = 2, 4.5 for N_t = 3), while the eigenfunction case and the autonomous cases reach 2N_t + 1. This is kept as the documented stiff-reduction case (review B2); T5 §7 is amended by the theory track (ADR 0032 §8).
2. **Gnielinski and Dittus–Boelter.** The formula text needs verification against a read source before gate M1 (ADR 0032 §3).
3. **Fluid coupling (WP-HSI).** The Baer–Nunziato SystemSlab (#67) needs the per-node source hook at the padded nodes and `FluidPort` (with `input_magnitudes`). The station-block preconditioner with the wall Schur complement (T5 Prop. 9.2) goes to `stdg::precond` (ADR 0032 §11).
4. **Doppler feedback functional and kinetics power coupling.** The power coefficients would become unknowns (T5 §8). Today the power is a given function P'(station, t).
5. **Further capabilities.** Two-sided walls with two different fluids (G4) and an annulus fed by two structures (G5) work through two `set_surface` calls. They are not yet tested with a real fluid on both sides.
