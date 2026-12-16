# Heat structures (`stdg::heat`, WP-HS)

Radial heat conduction in walls, fuel rods and tubes, discretised with space-time Chebyshev DG, and the wall heat transfer to the fluid. The heat structures are components of the same KINSOL slab system as the fluid (PLAN.md D8). Issue #96 tracks the work. The mathematical reference is theory chapter [T5](theory/T5-radial-conduction.md); this page documents the code and what was measured.

Headers (all in `include/stdg/heat/`; `heat.hpp` includes everything):

| Header | Contents |
|---|---|
| `scalar.hpp` | Scalar types for the templated kernels: `real`, `std::complex<real>` (complex-step checks), forward-mode `dual<n>` (exact Jacobians) |
| `material.hpp` | `Material`: k(T) and ρc_p(T) as Chebyshev series, e(T) = ∫ρc_p as their exact antiderivative, the inverse T = Θ(H), extension outside the fitted range |
| `materials.hpp` | UO₂, Zircaloy, SS304, SS316, alloy 690, constant; sources below |
| `water_transport.hpp` | IAPWS R12-08 viscosity and IAPWS R15-11 thermal conductivity of water, templated on the scalar type |
| `closure.hpp` | Surface closures: the `SurfaceClosure` interface, `Adiabatic`, `Robin`, `LiquidConvection` (single-phase liquid with Dittus–Boelter or Gnielinski) |
| `structure.hpp` | `Geometry` (layers, gaps), `RadialModel` (elements, exact operators, the templated spatial residual) |
| `coupling.hpp` | `FluidPort`: what a fluid component provides to the walls it wets |
| `slab.hpp` | `HeatStructure`, a `dg::SlabComponent`: slab residual, exact Jacobian blocks, J v, D17 scaling, outputs for the fluid |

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
- **Surfaces.** Each surface adds + r_s q''_s T_i(ξ_s), where q'' is the outward flux density from the closure, evaluated once per (station, surface, time node).
- **Safeguard** (T5 §5.2). If the interpolant k_h falls below half the smallest nodal conductivity, then kc_j, j ≥ 1, are scaled by the largest admissible s, found by bisection. The minimum of a Chebyshev series is decided exactly by subdivision: re-expand on the sub-interval from its CGL values, refute on a sampled value, prove with c₀ − Σ|c_j|. s is frozen in the Jacobian, and the complex step takes the same branch. `HeatStructure::damped_elements` counts the evaluations where s < 1 (an under-resolution diagnostic).
- **Time.** Upwind time DG in strong form, exactly as `dg::ScalarSlab`:

  R[a] = Σ_m L_τ[a,m] M W_m − ℓ⁻[a] M Hⁿ + (Δt/2) Σ_q V_τ⁻¹[a,q] S(H_q, y_q, t_q).

  S is the spatial residual at the N_t+1 CGL time nodes. Multiplied by the time Gram matrix this is T5 §7 (M_τ⁻¹ P_τ = V_τ⁻¹). Time degrees 1..8 are available. **Steady mode** (`Options::steady`) has one level and R = S(H, y, t).
- **Source.** `set_volumetric_source(q'''(station, layer, r, t))` takes the source, which is CGL-interpolated in r and t. `set_power(layers, P'(station, t))` deposits fractions of a linear power with radial shapes. Each shape is renormalised on the discrete space, 2π Σ_e (M_e V⁻¹ g)[0] = 1 (T5 §8), so the deposited power is exactly Σ fraction · P' (tested to 8 ε).
- **Initial data.** `set_temperature` sets the CGL interpolant of e(T(r)). `set_temperature_projected` sets the mass-weighted projection (through a degree-64 interpolant), which is the consistent start for a transient with a non-polynomial profile. The difference matters: the Bessel-series cylinder at N = 7 has an error of 4·10⁻⁸ with interpolated initial data and 9.3·10⁻¹¹ with projected initial data, the second matching T5's table.

## Coupling to the fluid (T5 §9)

**Stations.** A structure has one radial wall per station. The stations are the fluid's collocation nodes, every CGL node of every axial element, including the duplicated face nodes. Their axial measures are the fluid's integral weights (`FluidPort::station_length`), so the total wall energy 2π Σ_s ℓ_s E_s and the total heat flow Σ_s ℓ_s P_s q''_s are integrals in the fluid's own quadrature. The fluid owns the numbering.

**Wall ← fluid.** A closure reads its inputs at every time node through `FluidPort::trace` (liquid convection: ρ, ρu, ρE of the liquid). The directional derivative comes from `FluidPort::trace_tangent`, which makes J v exact in the fluid direction.

**Wall → fluid.** The heat structure provides these per station and time node:
- `surface_flux` gives q'' (W/m²), split by destination (`WallFlux`: to_liquid, to_vapour, to_interface);
- `surface_flux_tangent` gives its directional derivative in wall and fluid directions;
- `surface_flux_partials` gives ∂q''/∂y, for the fluid's own diagonal block;
- `wetted_perimeter` gives P_s = 2π r_s.

The fluid source per unit length is P_s q''. The same closure value enters both residuals, so wall + fluid enthalpy is conserved exactly (T5 Prop. 9.1, tested below).

**Boiling closures (L5b)** implement the same `SurfaceClosure` interface:
- `num_inputs()` declares the fluid variables they read (layout defined by the closure);
- `eval` returns the flux split by destination; `to_interface` is the part that drives wall evaporation Γ_w = to_interface · P_s / h_lv, which is fluid-side;
- one template `flux<S>` gives all four scalar types (`ClosureT`).

**Remaining for the production fluid (L3/L5b).** The SystemSlab of the Baer–Nunziato fluid (#67) must:
1. implement `FluidPort`;
2. add the per-node source P_s q''_s to its phase energy rows;
3. add ∂(P_s q'')/∂y · ∂y/∂U to its element blocks.

T5 Prop. 9.2 recommends a station block [fluid; wall] factored with the wall Schur complement as the preconditioner. That needs the network preconditioner and is not done here: the heat structure contributes its own station blocks (block Jacobi). The coupled test converges in 3–4 Newton iterations per slab with this.

## Solver scaling (D17, ADR 0017)

- `u_scale = 1/U`, with U = max over the slab-start nodes of ρc_p(T)|T|. This is the magnitude of the enthalpy content; H itself is zero at the lower end of the property range.
- `f_scale = 1/S`, with S = max(B, 100 γ_n T / uround^{1/3}), where:
  - B is the largest residual of the predictor (Hⁿ held constant in time; fluid inputs from the initial guess);
  - T = max_i Σ_j |J_ij| U over the own station blocks;
  - n is the station block size.

  `compute_scaling` exposes the numbers.
- KINSOL keeps its default tolerances.
- For a steady problem, the result is accepted as the new slab-start state and the solve is repeated until it returns at its initial guess. B is then the residual of the last iterate, and the solve ends at the round-off floor. In the coupled heat-up test this takes 3 calls (4, 4 and 0 Newton iterations), and the analytic energy balance then holds to 3.8·10⁻¹⁵.

## Materials

Each correlation is interpolated at the CGL nodes of degree 128 on its range and cut where the dropped tail is below the rounding error of the Clenshaw sum (u Σ|c_k|). No tolerance is chosen. The fit error against the correlation is measured at construction and stored.

Outside the range (T5 §7):
- k is extended as a constant;
- e is extended linearly with the end value of ρc_p, so Θ is defined globally.

Θ is computed by bracketed Newton to rounding, plus one Newton correction in the scalar type, so dT/dH = 1/ρc_p exactly.

| Material | Range (K) | k | ρc_p | Source (read) | Fit error k / ρc_p |
|---|---|---|---|---|---|
| UO₂ (95 % TD default) | 298.15–3120 | Fink (2000) k₉₅, porosity correction | Fink (2000) c_p, ρ = td · 10963 kg/m³ | IAEA-TECDOC-1496 §6.1.1 (reproduces Fink 2000 / ANL/RE-97/2); density and molar mass from ANL/RE-97/2 (OSTI 464186) | 2.1e-15 / 1.4e-15 |
| Zircaloy | 300–1100 (α phase) | 12.767 − 5.4348e-4 T + 8.9818e-6 T² | 6501 (255.66 + 0.1024 T) | IAEA-TECDOC-1496 §6.2.1 | 7.8e-16 / 6.8e-16 |
| SS304 | 300–1700 | 8.116 + 0.01618 T | 7894 · 4184 (0.1122 + 3.222e-5 T) | C.S. Kim, ANL-75-55 (1975), OSTI 4152287 | 1.3e-15 / 6.8e-16 |
| SS316 | 300–1700 | 9.248 + 0.01571 T | 7954 · 4184 (0.1097 + 3.174e-5 T) | same | 8.0e-16 / 1.2e-15 |
| Alloy 690 | 298.15–1373.15 | linear least-squares fit | linear least-squares fit, ρ = 8190 | Special Metals SMC-079 datasheet, Table 3 (manufacturer data) | fit to table ≤ 0.18 W/(m K), ≤ 0.85 J/(kg K) |

The provenance strings in `materials.hpp` say what was read where. Bibliographic data of Fink (2000), J. Nucl. Mater. 279:1–18, were checked against Crossref. The check values printed in the sources are reproduced in `test_heat_materials`: Zircaloy k(600 K) = 15.67, SS304 and SS316 k(300 K).

Not provided:
- **Carbon steel.** IAEA-TECDOC-1496 gives k only for one Russian grade and no c_p.
- **Alloy 600.** TECDOC gives k only.
- **A gap gas correlation.** None was read; the gas conductivity is a user `Material`.

Densities are constant: thermal expansion is not modelled.

## Wall heat transfer

**Transport properties.**
- **Viscosity:** IAPWS R12-08, industrial form (μ₂ = 1).
- **Thermal conductivity:** IAPWS R15-11 with the critical enhancement λ₂ and the industrial ζ_R (Eq. 25). λ₂ is 0.8–1.4 % of λ for PWR primary liquid, so it is kept.
- Both releases were read in full on iapws.org. Their check tables are reproduced to all printed digits: R12-08 Table 4 (6 points) and R15-11 Table 4 and Table 7 (λ = 481.485195 mW/(m K) at 620 K, 20 MPa).

**`LiquidConvection`.**
- q'' = F · Nu λ / D_h · (T_s − T_f), with Re = ρ|u|D_h/μ and Pr = μc_p/λ at the bulk liquid state.
- The bulk state comes from the EOS surrogate A runtime:

  T, c_v = 1/T_e, (∂p/∂ρ)_T = p_ρ − p_e T_ρ/T_e, c_p = c_v c²/(∂p/∂ρ)_T.

- Nu blends Nu_lam = 48/11 and the turbulent correlation (Dittus–Boelter 0.023 Re^0.8 Pr^n, default n = 0.4, or Gnielinski). The weight is the septic smoothstep of γ = (Re − 2300)/(10⁴ − 2300), so Nu is C³ in the state.
- At a PWR channel state (15.5 MPa, 580 K, 5 m/s, D_h = 11.8 mm):
  - Re = 4.89e5, Pr = 0.876;
  - Dittus–Boelter h = 36409 W/(m² K);
  - Gnielinski h = 34537 W/(m² K), 5.1 % lower.

**Sources.** The correlation formulas are the standard forms. The bibliographic data of Winterton (1998) and Gnielinski (2013) were checked against Crossref, but **the papers themselves were not read** (paywalled). The coefficients and the 2300/10⁴ transition bounds are flagged for verification in the PR.

## Verification

Tests are in `tests/heat/`, label `heat`; run them with `ctest -L heat`. All numbers below are from the test output (g++-13, RelWithDebInfo).

| Test | Case | Result |
|---|---|---|
| `test_heat_steady` | Rod with uniform source, Robin surface (exact: quadratic in s and in r), 1 or 3 elements | max error ≤ 6.8e-13 K at T ≈ 1020 K |
| | Annulus, Robin on both sides, vs log profile / series resistance | 1.5e-1, 2.5e-3, 6.2e-5, 1.6e-6, 1.2e-9, 1.3e-12 K for N = 1, 2, 3, 4, 6, 8; inflow = outflow to rounding |
| | Fuel (k = 1/(A+BT)) / gap / clad (k = c₀ + c₁T), Kirchhoff exact solution | 2.3e-2, 2.8e-3, 4.6e-6, 5.2e-9, 5.0e-12 K for N = 3, 4, 6, 8, 10 |
| `test_heat_transient` | Bessel-series cylinder, N_t = 8, 4 slabs, Bi = 1 | 1.1e-4, 1.3e-7, 9.3e-11, 8.5e-13, 2.8e-13 for N = 3, 5, 7, 9, 11 (as T5 §6) |
| | Same, Bi = 100 | 1.6e-4, 1.2e-6, 1.5e-9, 6.3e-13 for N = 3, 5, 7, 9 |
| | Slab-end order in time (Bessel, autonomous) | 3.1/2.9, 5.4/4.9, 8.1/7.0 for N_t = 1, 2, 3 (expected 2N_t + 1) |
| | Manufactured solution, k(T), ρc_p(T), time-dependent source and Robin data; space | 1.6e-1, 1.7e-4, 8.6e-8, 2.6e-11, 5.7e-13 K for N = 2, 4, 6, 8, 10 |
| | Manufactured solution; time orders | 1.8, 4.0, 4.2–4.9 for N_t = 1, 2, 3 (see open items) |
| | Enthalpy balance identity (T5 Prop. 7.2): UO₂ k(T) and non-polynomial ρc_p, SIP, gap with gas and radiation, nonlinear closure | ≤ 4.6e-16 relative at perturbed and converged states, N_t = 1, 2, 3 |
| | Power normalisation | exact to 8 ε |
| `test_heat_jacobian` | Station blocks vs complex step (same structure; steady, N_t = 1, 2, 3) | ≤ 5.2e-16 relative |
| | J v of wall rows incl. the fluid direction (liquid convection on the EOS) vs complex step | 8.8e-15 |
| | `surface_flux_partials` vs complex step | 2.0e-12 |
| | Safeguard probes of T5 `t5_kbound.py` | s = 0.874, 0.801, 0.771 (T5: 0.87, 0.80, 0.77), s = 1 when resolved; block with active safeguard vs complex step 8.5e-16 |
| | SIP operator, 3 layers + gap + Robin, N = 2..12 | symmetric to 3.5e-16, Cholesky succeeds (T5 Prop. 5.1) |
| `test_heat_closures` | IAPWS check tables | all printed digits |
| | Closure derivatives (duals vs complex step), laminar, blend and turbulent | ≤ 2.9e-12 relative |
| | Blend smoothness at Re = 2300 and 10⁴ | value and slope continuous |
| `test_heat_materials` | Fits, e' = ρc_p, Θ(e(T)) = T, extension | fit errors ≤ 2.1e-15; inverse ≤ 5.2e-16 |
| `test_heat_coupled` | Single-pipe steady heat-up: UO₂/gap/Zircaloy rod in a 1 m pipe (2 elements, N = 4, 10 stations), 18 kW/m, 0.3 kg/s at 15.5 MPa, liquid convection on the EOS surrogate, KINSOL with D17 scaling and default tolerances | ṁ(h_out − h_in) = P'L to 3.8e-15 relative |
| | Coupled J v (fluid + wall) vs central differences | ≤ 1.2e-9 (difference-quotient truncation) |
| | Transient after a 10 % power step, N_t = 2, 5 slabs: wall + fluid balance identity | identity to ≤ 6e-11 J on 90 J per slab; converged imbalance ≤ 1.1e-6 J |

The test fluid in `tests/heat/test_fluid.hpp` is an enthalpy-transport pipe at fixed pressure with a constant heat capacity density, so the analytic balance is exact. It exists only to exercise the interface; the production coupling is to the Baer–Nunziato slab.

## Open items

1. **Time order with time-dependent data.** In the manufactured solution, time-dependent data (source, Robin T_f(t)) are collocated at the N_t+1 CGL time nodes, as T5 §7 prescribes. The observed order is N_t+1 to 2N_t, compared with 2N_t+1 for the autonomous Bessel case. The cause (data collocation versus stiff order reduction) is not isolated.
2. **Gnielinski and Dittus–Boelter.** The formula text needs verification against the primary papers (see Sources).
3. **Fluid coupling.** The Baer–Nunziato SystemSlab (#67) needs the source hook and `FluidPort`. The station-block preconditioner with the wall Schur complement (T5 Prop. 9.2) belongs to L5a integration with `stdg::precond`.
4. **Doppler feedback functional and kinetics power coupling.** The power coefficients would become unknowns (T5 §8). Today the power is a given function P'(station, t).
5. **Further capabilities.** Two-sided walls with two different fluids (G4) and an annulus fed by two structures (G5) work through two `set_surface` calls. They are not yet tested with a real fluid on both sides.
