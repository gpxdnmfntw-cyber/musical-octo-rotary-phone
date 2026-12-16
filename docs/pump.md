# Pump component (`stdg::pump`, WP-PUMP, #82)

This module implements the reactor coolant pump of T6 §8.3 (PR #59, still under review). It has four parts:

- the four-quadrant homologous head and torque curves, stored as Chebyshev series;
- the pump model: rated data, head, hydraulic torque, friction torque and the shaft equation;
- the pump volume node `PumpNode<Nt>`, a `net::NodeCondition` with exact Jacobian blocks;
- an interface for two-phase degradation (interface only).

The pump node is single phase. The fluid is a stiffened gas (ideal gas included). It is not yet coupled to the DG pipes; see "Adapter for PR #67" below.

## Why a separate module

The curves and the shaft equation do not depend on the network. `stdg::net` describes itself as physics-agnostic (`net/interfaces.hpp`), and the merged `NodeCondition` interface was written so that physics layers implement it without changing the network code. The pump therefore lives in `stdg::pump`, which depends on `stdg::net`, `stdg::cheb` and `stdg::euler::dual`. `stdg::net` keeps no pump physics. Its `pump` node kind is still the two-port `dp=` placeholder until #68 changes the format.

## Homologous curves

Variables:

- a = ω/ω_R and v = Q/Q_R;
- r² = a² + v² and (c, s) = (a, v)/r = (cos θ, sin θ);
- θ = atan2(v, a) is the Suter angle.

The Suter form of a curve is W_H = h/(a²+v²) for head and W_B = β/(a²+v²) for torque. So H = H_R r² W_H and τ_hyd = τ_R (ρ/ρ_R) r² W_B. The torque scales with the fluid density; the head in metres does not.

**Representation (T6 Def. 8.1).** W(c, s) = E(c) + s O(c), with

- E = Σ_{n=0}^{M} e_n T_n(c);
- O = Σ_{n=1}^{M−1} o_n T_n′(c)/n.

Because T_n(cos θ) = cos nθ and sin θ T_n′(cos θ)/n = sin nθ, W is the trigonometric polynomial Σ e_n cos nθ + o_n sin nθ.

**How D15 is met for a periodic function:**

- The stored data are the Chebyshev coefficients of E and O.
- Evaluation goes through `cheb::eval` at c only. The code never forms θ, so the curve is periodic by construction and has no seam at θ = ±π.
- The curve is continuous through the eight octant boundaries of the classical tables, because one series covers all of them.
- r²W has value and gradient zero at a = v = 0. The code uses this exactly; there is no regularization.

**Fit.** W is sampled at the CGL abscissae c_j = cos(πj/M) on the upper and the lower half circle.

- The even part gives E by DCT-I (`cheb::values_to_coeffs`).
- The odd part times s_j gives the CGL values of (1 − c²) O(c). From (1 − c²) T_n′/n = (T_{n−1} − T_{n+1})/2 follow o_1 = 2h_0, o_2 = 2h_1 and o_{k+1} = 2h_k + o_{k−1}.

The result is the trigonometric interpolant at the 2M angles πj/M. It is exact for trigonometric polynomials of degree ≤ M − 1 (tested: coefficient error 2.8e-16).

**Tables.** `HomologousTable` holds the eight octant tables per quantity (HAN … HVR, BAN … BVR) in the classical form:

- "A" octants: x = v/a, y = h/a²;
- "V" octants: x = a/v, y = h/v².

Between table points the ordinate is interpolated linearly in the octant's own abscissa, and W = y/(1 + x²). This interpolation is only the preprocessing of raw data; the run-time object is the Chebyshev series. `read_homologous_tables` reads the text format of `data/pump/`.

**Data.** `data/pump/veloso2015_pwr_homologous.txt` is Tables 1–2 of Veloso & de Mattos, INAC 2015 (IAEA INIS, read 2026-12-16). The source calls it a "typical" PWR coolant pump and does not state its origin. **It is not APR1400 data.** Provenance and checks are in `data/pump/README.md`. No public APR1400 homologous curves were found.

**Fit accuracy against the table** (`test_pump_curves`). The error is the maximum or RMS of |W_fit − W_table| over the 88 table points. W is O(1); at the rated point W = 1/2.

| M | head max | head rms | torque max | torque rms |
|---|---|---|---|---|
| 16 | 1.02e-1 | 1.72e-2 | 4.80e-2 | 1.21e-2 |
| 32 | 5.66e-2 | 1.00e-2 | 2.89e-2 | 4.37e-3 |
| 64 | 2.54e-2 | 3.32e-3 | 1.01e-2 | 1.85e-3 |
| 128 | 6.17e-3 | 1.35e-3 | 3.99e-3 | 7.21e-4 |
| 256 | 3.95e-3 | 6.75e-4 | 2.59e-3 | 4.20e-4 |

The observed order from M = 16 to 256 is 1.17 (head) and 1.05 (torque). The interpolated table is continuous but has a derivative jump at every table point, so the order is algebraic, first order, as T6 §11 item 10 expects. The tests and the examples use M = 128.

**Admissibility (T6 Prop. 8.2(b)).** `PumpModel::admissibility()` reports the minimum of W_B cos θ − η_R W_H sin θ, with η_R = ρ_R g H_R Q_R/(τ_R ω_R). It reports and does not reject (D16).

- For the bundled data at η_R = 0.8 the minimum is 0.061, at θ = 0.87.
- At η_R = 1 it is −7e-4, at θ = 0.80.
- The data are admissible for η_R in about [0.55, 0.99].

## Pump model and shaft

`PumpModel` holds the following inputs:

- rated data: H_R [m], Q_R [m³/s], ω_R [rad/s], ρ_R [kg/m³], τ_R [N m], I [kg m²];
- the two curves;
- the friction torque τ_fr = f₁ a + f₂ a|a|;
- g.

Shaft: I dω/dt = τ_motor − τ_hyd − τ_fr. In a slab it is the upwind time-DG row of `cheb/lifting.hpp`:

    L_τ ω̂ − ℓ⁻ ω_prev − (Δt/2) Π_Nt I_Mt[(τ_m − τ_hyd − τ_fr)/I] = 0

The right-hand side is evaluated at the Mt + 1 = 2Nt + 2 padded CGL nodes, interpolated by DCT-I and projected with `l2_project`. `time_dg_rows<Nt>` implements this row and `nodal_projection<Nt>` is its linear map. The node uses both for its mass, energy and shaft rows. Because Π is the unweighted L² projection, every slab conserves exactly: y(+1) = y_prev + (Δt/2) ∫ I_Mt g.

**Two-phase degradation (interface only).** `Degradation` supplies the multipliers M_H(α) and M_B(α) with their derivatives, and the fully degraded curves W_H2 and W_B2. It is meant for the form W = W₁ − M(α)(W₁ − W₂). This form is described in the MELCOR homologous pump presentation SAND2019-13343PE (read 2026-12-16). No single-phase code path uses it.

## Pump volume node (`PumpNode<Nt>`, `node.hpp`)

Slot 0 is the suction and slot 1 the discharge, in `net::NodeSpec` order. All port quantities are in T6's outward coordinate, where u > 0 means flow into the pipe. With the connection's `outward_sign` σ, the outward velocity is u = −σ u_s.

**Unknowns.** There are 11 fields of Nt + 1 numbers each, so `LayoutOptions::node_fields` = 11.

| Fields | Content |
|---|---|
| 0 | ρ_J, Chebyshev coefficients in τ |
| 1 | E_J = ρ_J e_J (internal energy per volume; the node stores no kinetic energy) |
| 2 | ω |
| 3–4 | u*_s at the Mt + 1 padded CGL nodes |
| 5–6 | p*_s |
| 7–8 | u*_d |
| 9–10 | p*_d |

The star unknowns are nodal values at the padded nodes, as T6 Def. 4.1(ii) specifies. Because Mt + 1 = 2(Nt + 1), each star variable fills exactly two fields of the merged layout, so `stdg::net` and `stdg::precond` need no change.

**Rows.** All are collocated at the padded nodes. The ODE rows are time-DG.

| Row | Equation |
|---|---|
| mass | V dρ_J/dt = −(ṁ_s + ṁ_d), with ṁ_i = A_i ρ̂_i u*_i |
| energy | V dE_J/dt = τ_hyd ω − ṁ_s H*_s − ṁ_d H*_d |
| shaft | shaft ODE (mode `shaft`), or ω̂ = prescribed series (mode `prescribed`) |
| (C) per port | p* − p = ρc (u* − u) from the pipe trace |
| (M) per port | p₀(w*) − p_J − [discharge] ρ_J g H + K ½ ρ̂ u*\|u*\| = 0 |

Further definitions:

- ρ̂ is upwinded along u* (T6 (3.1)). For u* > 0 the state comes from the node: ρ̂ = ρ(p*, h_J − u*²/2) and H* = h_J. For u* ≤ 0 it carries the entropy of the pipe trace.
- K is the connection's `k_out` for u* > 0 and `k_in` for u* ≤ 0.
- Pump flow: Q = ṁ_d/ρ_J. H and τ_hyd are evaluated at a = ω/ω_R and v = Q/Q_R.
- Branches are taken on the sign of u* only and are frozen within a linearization. No threshold appears.

**Thermodynamics.** For a stiffened gas the inverse maps of T6 have closed forms:

- h − q = γ(p + p_∞)/((γ−1)ρ);
- the isentrope (p + p_∞)/ρ^γ is constant;
- p₀ + p_∞ = (p + p_∞)((H − q)/(h − q))^{γ/(γ−1)}.

An IF97 surrogate needs a backward p(h, s) (T6 §9 item 8). This is not done.

**Exact Jacobians.** `evaluate(..., jac = true)` returns every block:

- d(rows)/d(node);
- d(rows)/d(trace_i);
- the port fluxes f(q*) and their Jacobians;
- the ghost traces and their Jacobians.

Pointwise derivatives come from forward-mode `euler::dual<13>`. The curves, √ and powers enter through a first-order jet (`scalar.hpp`). The blocks are chained through the padded evaluation matrix and the projection. `jacobian()` fills `net::NodeJacobian` from the same numbers. The value path `values<T>()` is templated so that the tests can run it with `std::complex` for the complex-step check.

**Scaling (D17).** `unknown_magnitudes()` gives U for the node unknowns:

- ρ_J and |E_J| (their own magnitudes);
- ω_R for the speed;
- c_J for the star velocities and ρ_J c_J² for the star pressures (acoustic).

`operation_count()` gives the declared n of γ_n for the residual-scale floor.

## Adapter for PR #67, and what #68 must provide

**What PR #67 must provide.** Conservation over the network (T6 Prop. 4.2) needs the pipe face at a port to use exactly the flux the node balances: the face fluctuation must be f(q) − f(q*) with f(q*) at the same Mt + 1 padded τ nodes. Concretely:

1. A `FaceCondition`, or an equivalent hook on the end faces, that takes the port flux as **nodal values at the Mt + 1 padded τ nodes**, three components in the pipe's own coordinate. It must not take a ghost series, and it must form the fluctuation f(q) − f(q*) at those nodes.
2. The derivative of the face term with respect to those flux values. This is a linear map, and it gives the `attach_in` block together with `PumpEvaluation::dflux_dnode`.
3. The pipe's end trace as Chebyshev coefficients in τ, [var][degree], as in `net/interfaces.hpp`. `PumpNode` evaluates it at the padded nodes itself.

`PumpNode::evaluate` returns `port_flux` ([port][var][k]) and its Jacobians with respect to the node unknowns and both traces. With these, the `attach_out` block is `dres_dtrace` and the border block is `dres_dnode`.

`ghost_trace()`, which returns Π_Nt I_Mt q*, exists for the merged `NodeCondition` interface. It is not conservative: f(Π q*) ≠ Π f(q*).

The loop test does this coupling for a one-cell pipe. It shows mass conservation of node plus pipe to 6e-16 per slab, at any iterate.

**What #68 must provide (`stdg::net`).** The `pump` node needs:

- a volume;
- the rated data;
- a reference to a curve file;
- the speed mode and the motor-torque or speed series.

It replaces the `dp=` placeholder. `PumpNodeConfig` is the target of that input. `port_from_connection()` already reads the port area, orientation and loss coefficients from a built `Network`.

## Tests

| Test | What it checks | Result |
|---|---|---|
| `test_pump_curves` | table read and validation; octant boundaries agree | mismatch 0 |
| | exactness for trigonometric polynomials; value and dW/dθ against the closed form | 2.8e-16; 1.9e-15 / 8.9e-15 |
| | fit accuracy against the table, M = 16 … 256 | table above; order 1.17 / 1.05 |
| | periodicity θ vs θ + 2π; continuity at the 9 octant boundaries and the seam; r²W = O(r²) at the origin | 2.9e-15; linear in the gap |
| | admissibility at η_R = 0.8 (admissible) and η_R = 1 (not) | 0.061; −7e-4 |
| `test_pump_node` | Jacobian (rows, port fluxes, ghosts) against complex step; forward and reverse flow; shaft and prescribed speed | relative error ≤ 2.3e-15 (scaled rows) |
| | slab balances of mass and of energy (shaft work = enthalpy outflow + storage) with the port fluxes, for arbitrary unknowns | 1.3e-16 relative |
| `test_pump_loop` | steady single loop (pump + friction pipe + cooler), KINSOL defaults, D17 scaling, slabs to t = 319 s | Q = 6.2227 vs analytic 6.2203 m³/s: 4.0e-4 against the first-order bound M² + Δρ/ρ = 1.3e-3; mass identity 6e-16; efficiency 0.80; ṁ(H_d − H_s) = shaft work to 3.9e-10 |
| | coastdown, ω = ω₀/(1 + kω₀t), homologous flow, slab-end order | Nt = 1: 2.97, Nt = 2: 5.20 (2Nt + 1); Nt = 3 at the KINSOL floor (5e-11) |

**Notes on the loop test.**

- The pipe is a single finite-volume cell, the N = 0 member of the DG pipe. Its wall friction uses the throughflow, the mean of the two face mass fluxes.
- With the cell velocity instead, the velocity jump at the faces of a single first-order cell holding the pump's pressure rise, Δu = ρgH/(2ρc) ≈ 0.3 m/s, shifts Q by 1.1 %. That is a discretization effect of the one-cell pipe, not a property of the pump node.
- The analytic operating point is that of the incompressible loop, H_pump(Q) = K_f Q²/(2gA²).

**Note on the coastdown test.** The analytic solution is derived here by separation of variables for I ω′ = −τ_R a² (homologous flow v = a, so 2W_B(π/4) = 1 exactly for the bundled data). No published coastdown curve was used.

## Limitations

- Single phase, stiffened-gas thermodynamics. IF97 needs a backward p(h, s).
- All ports are at the node elevation. The T6 §3.4 rule for ports at different elevations is not implemented.
- Not yet coupled to the DG pipes: this needs the port-flux face of #67.
- The fitting error of tabulated data converges at first order (see the table above).
