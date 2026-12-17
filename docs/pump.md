# Pump component (`stdg::pump`, WP-PUMP, #82)

This module implements the reactor coolant pump of T6 §8.4 (merged). It has four parts:

- the four-quadrant homologous head and torque curves, stored as Chebyshev series;
- the pump model: rated data, head, hydraulic torque, friction torque and the shaft equation;
- the pump volume node `PumpNode<Nt>`, a `net::NodeCondition` with exact Jacobian blocks;
- an interface for two-phase degradation (interface only).

The pump node is single phase. The fluid is a stiffened gas (ideal gas included). The pump is coupled to the DG pipes as a node model of `jct::EulerNetwork`; see "The pump in the network" below (P2, issue #167). `PumpNode` with star unknowns is the earlier, uncoupled form (ADR 0063, ADR 0068 §3.4).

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

**Degree M (ADR 0031 §2 and §8).** M is an input without a library default, and it must be a positive multiple of 4 (`HomologousCurve::fit` and `fit_table` throw `contract_violation` otherwise). Then θ = π/4, the rated point a = v = 1, is one of the sample angles πj/M, and the fitted curves take W_H(π/4) = W_B(π/4) = 1/2 up to round-off: the curve passes through the rated point.

**Input report (ADR 0031 §2, §8, §9).** `input_report(data, M, rated, a, v)` (`input_report.hpp`) fits the tables at M and at 2M and reports, for both, without any threshold (D16):

- the rated-point residuals W_H(π/4) − 1/2 and W_B(π/4) − 1/2;
- the largest deviation |W_fit − W_table| at the table points, for head and torque;
- the head ratio h and the torque ratio β at the operating point (a, v), with their slopes ∂h/∂v and ∂β/∂v at fixed speed, in rated units;
- the admissibility minimum of T6 Prop. 8.2(b) at M and the angle where it occurs.

`InputReport::format()` gives the lines for the input log. The difference between the M and 2M lines is the user's measure of the fit error.

**Tables.** `HomologousTable` holds the eight octant tables per quantity (HAN … HVR, BAN … BVR) in the classical form:

- "A" octants: x = v/a, y = h/a²;
- "V" octants: x = a/v, y = h/v².

Between table points the ordinate is interpolated linearly in the octant's own abscissa, and W = y/(1 + x²). This interpolation is only the preprocessing of raw data; the run-time object is the Chebyshev series. `read_homologous_tables` reads the text format of `data/pump/`.

**Data (D30, D31).** The INAC 2015 set (Tables 1–2 of Veloso & de Mattos, IAEA INIS, read 2026-12-16) is the homologous shape accepted for M1, but it is **not in the repository**: the source states no terms of use, and under D30 a verbatim table from such a source is read from a path that the user supplies. `data/pump/README.md` gives the citation, the transcription instructions, the file format and the SHA-256 of the normalized correct file. The source calls the set a "typical" PWR coolant pump and does not state its origin. **It is not APR1400 data.** No public APR1400 homologous curves were found.

**Specific speed (D31).** The source states no specific speed for the set, and none can be computed from dimensionless homologous ratios; the 81.5 (metric) in the paper belongs to the CE/EPRI model pump of its error estimate. D23's criterion "closest specific speed to 5,020" is therefore **not claimed** for this set. It is accepted because it is the only tabulated set read and its head falls with flow at the operating point (ADR 0031 E2, E3, §2). U4 gives its sensitivity range.

**Test data.** The tests use a synthetic characteristic generated in the repository (`tests/pump/pump_cases.hpp`): trigonometric polynomials of degree 4 for W_H and W_B, the project's low-order least-squares fit of the INAC set (D30 §1.4; `tools/pump/homologous_data.py fit`), rounded to three decimals with e_0 recomputed so that W(π/4) = 1/2. Its residual against the INAC table is up to 0.165 (head) and 0.218 (torque), so it does not reproduce the table. Sampled at the abscissae of the eight octant tables it gives a synthetic table with a kink at every table point.

**Fit accuracy against the INAC table** (`test_pump_inac`, run with a user-supplied file). The error is the maximum or RMS of |W_fit − W_table| over the 88 table points. W is O(1); at the rated point W = 1/2.

| M | head max | head rms | torque max | torque rms |
|---|---|---|---|---|
| 16 | 1.02e-1 | 1.72e-2 | 4.80e-2 | 1.21e-2 |
| 32 | 5.66e-2 | 1.00e-2 | 2.89e-2 | 4.37e-3 |
| 64 | 2.54e-2 | 3.32e-3 | 1.01e-2 | 1.85e-3 |
| 128 | 6.17e-3 | 1.35e-3 | 3.99e-3 | 7.21e-4 |
| 256 | 3.95e-3 | 6.75e-4 | 2.59e-3 | 4.20e-4 |

The observed order from M = 16 to 256 is 1.17 (head) and 1.05 (torque). The interpolated table is continuous but has a derivative jump at every table point, so the convergence is algebraic (T6 §11 item 10 states algebraic convergence for kinks; with a kink at every table point the rate is about one). The tests and the examples use M = 128. On the synthetic table (`test_pump_curves`) the error at M = 128 is 1.6e-3 (head) and 1.9e-3 (torque), with order 1.31 and 1.22 from M = 64 to 1024 (its kinks are small, so the error is pre-asymptotic below M = 64).

**Admissibility (T6 Prop. 8.2(b)).** `PumpModel::admissibility()` reports the minimum of W_B cos θ − η_R W_H sin θ, with η_R = ρ_R g H_R Q_R/(τ_R ω_R). It reports and does not reject (D16).

- For the INAC set at η_R = 0.8 the minimum is 0.061, at θ = 0.87; it is admissible for η_R in [0.54, 0.99] (step 0.01, M = 128).
- For the synthetic test characteristic at η_R = 0.8 the minimum is 0.067, at θ = 0.85.
- For any η_R > 1 the condition fails at the rated point itself, where W_H = W_B = 1/2: the value there is (1 − η_R)/(2√2).
- `input_report` prints the minimum and its angle at input. The run log is to print it again once the application driver exists (pump node input, #68).

## Pump model and shaft

`PumpModel` holds the following inputs:

- rated data: H_R [m], Q_R [m³/s], ω_R [rad/s], ρ_R [kg/m³], τ_R [N m], I [kg m²];
- the two curves;
- the friction torque τ_fr = f₁ a + f₂ a|a|;
- g.

**Conventions (ADR 0031 §5 to §7).**

- **Pump flow.** Q = ṁ_d/ρ_J, the discharge mass flow over the node density, with sign. The power the head row delivers is then ρ_J g H Q exactly.
- **Torque scaling.** τ_hyd = τ_R (ρ_J/ρ_R) r² W_B; the head in metres does not scale with density. ρ_R is the density at which τ_R is stated. For the APR1400, τ_R = ρ_R g H_R Q_R/(η_R ω_R) with η_R the assumption U5.
- **Friction torque.** f₁ and f₂ are inputs; both default to zero (`FrictionTorque{}`), and there is no other library default. Friction torque is a bearing and seal loss: it acts on the shaft only and is **not a heat source of the fluid**. The fluid energy row receives τ_hyd ω and nothing from τ_fr. At M1 and M2 the speed is prescribed, so the friction torque does not enter.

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

## The pump in the network (P2, `network_pump.hpp`)

Rulings: #87 item 7 and #89 (P2); ADR 0063 (star states condensed, ADR 0031 §4 amended), ADR 0065 (a pump is a volume node with `V=`), ADR 0068 §3. Design brief: issue #167.

**What the pump adds to a volume node.** The pump is a volume node of `jct::EulerNetwork`. Its mass and energy balances, the condensed star states of its two ports and the port fluxes are those of every volume node (jct.md §2). The pump enters at two places:

- Row (M) of the discharge port (slot 1) receives the pressure rise ρ_J g H(a, v). It is evaluated at Q = ṁ_d/ρ_J, where ṁ_d = n A ρ̂ u\* is the outward mass flow from the discharge port's own star state (ADR 0031 §5). The head is therefore part of the local star solve of ADR 0063 and of its implicit-function derivatives.
- The energy balance of the node receives the hydraulic power τ_hyd ω, with τ_hyd = τ_R (ρ_J/ρ_R) r² W_B (ADR 0031 §6), at every padded τ-node. The friction torque does not enter the fluid (ADR 0031 §7).

The suction port and the mass balance are unchanged. In a steady state the power that the head row delivers, ρ_J g H Q, together with the rest of τ_hyd ω, leaves with the discharge enthalpy.

**Interface (ADR 0068 §3.1, §3.2).** `stdg::jct` holds no pump formula. It defines `jct::PumpWork` (`jct/pump_work.hpp`), which has four members:

- the prescribed speed ω(t);
- the pressure rise as a first-order jet, the value with ∂/∂ṁ_d, ∂/∂ρ_J and ∂/∂ω;
- the power, as the same kind of jet;
- the declared operation count.

`jct` lifts a jet to its scalar type with `lift2` (real, `dual`, complex step). This is the same convention by which the homologous series already enter the kernels (`scalar.hpp`), so the Jacobian stays exact.

`pump::NetworkPump` implements the interface. `pump::pressure_rise<T>` and `pump::hydraulic_power<T>` are templated on the scalar, and a jet is their `dual<3>` evaluation. The head in metres is converted with `PumpModel::gravity` (standard gravity), whatever the gravity vector of the network.

`EulerNetwork<E, N>` keeps its template signature. A pump node holds a `shared_ptr<const PumpWork>` from `NetworkOptions::pump_model`. `pump::network_pump_model(curves)` supplies that factory: it maps the statement's `curves=` key to the run's fitted curves, and reads the rated data and the speed series from the statement (net-format.md).

**Input (ADR 0068 §3.3, #68 item 3).** The statement is:

    pump <name> V= curves=<key> H_R= Q_R= omega_R= rho_R= tau_R=|eta_R= speed=<series> c_suction c_discharge

The builder rejects the following:

- missing rated data;
- rated data that are not positive constants;
- both or neither of `tau_R` and `eta_R`;
- both or neither of `curves=` and `dp=`.

The network rejects a `curves=` pump without `pump_model`, and the factory rejects an unknown key. The key, not a path, is in the file. The run reads the user's table and fits it at its degree M, which has no default (D30, ADR 0031 §1, §8). Under ADR 0053 §2 this fit is offline: a model package holds the coefficients. The `dp=` placeholder stays as a test device with a volume (ADR 0065 §2).

**Speed.** The speed is prescribed now (M1, M2). The shaft row follows before RT1: the speed becomes one more series of node unknowns, with I dω/dt = τ_m − τ_hyd − τ_fr as its row, a field of its own (ADR 0064 §4). The jets already carry ∂/∂ω, so the interface does not change.

**Real time, D17.** The head and the torque are explicit Chebyshev evaluations of fixed degree M, so no loop is added (ADR 0052 §4, ADR 0053 §2). `operation_count()` declares 6(M + 1) + 40 operations. The acceptance level of the star solve adds γ of that count times |ρ_J g H|. Otherwise the star solve keeps its bounds and its round-off test. In speed mode the pump adds no unknowns, magnitudes or residual groups.

**Cost** (`test_pump_network`, `cost_per_residual_and_jacobian`). This is the open test network: 3 pipes, a volume and the pump, N = 2, ideal gas, GCC 13 RelWithDebInfo, on a shared machine.

| Curves | Residual | Jacobian |
|---|---|---|
| M = 128, homologous pump | 0.29 ms | 1.0 ms |
| `dp=` placeholder | 0.15 to 0.16 ms | 0.78 to 0.89 ms |

The difference is the series evaluations. The residual evaluates them in every star-solve iteration, at every padded τ-node.

**Not yet.**

- The shaft row.
- Retiring `PumpNode` (ADR 0068 §3.4). This needs the coastdown case, which needs the shaft row, and the cooler of `test_pump_loop`, which needs the heat source of P1.
- Pump statements in `app/apr1400/primary.net`. These are data of PR #153.
- The admissibility line in the run log (ADR 0031 §9), which comes with the driver.

## Adapter for PR #67, and what #68 must provide

*Superseded by the network coupling above (ADR 0063, ADR 0068 §3); kept for `PumpNode`.*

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
| `test_pump_curves` | synthetic table: octant boundaries agree, rated point W = 1/2 | mismatch 0 |
| | M not a multiple of 4 and non-finite (c, s) rejected | |
| | exactness for trigonometric polynomials; value and dW/dθ against the closed form | 2.8e-16; 1.9e-15 / 8.9e-15 |
| | fit accuracy against the synthetic table, M = 16 … 1024; rated residual ≤ M ε | 1.6e-3 / 1.9e-3 at M = 128; order 1.31 / 1.22 |
| | input report at M = 128 and 256; h at the operating point against the closed form | h = 1.0686 / 1.0683 vs 1.0692 |
| | periodicity θ vs θ + 2π; continuity at the 9 octant boundaries and the seam; r²W = O(r²) at the origin | 2.3e-15; linear in the gap |
| | admissibility at η_R = 0.8 (admissible) and η_R = 1.02 (not) | 0.067; −7.9e-3 |
| `test_pump_inac` | only with `-DSTDG_PUMP_INAC_FILE=...`, otherwise skipped: boundaries, fit error and order, input report, admissible range of η_R | see above |
| `test_pump_inac_sha256` | only with the file: normalized SHA-256 against `data/pump/README.md` | |
| `test_pump_node` | Jacobian (rows, port fluxes, ghosts) against complex step; forward and reverse flow; shaft and prescribed speed | relative error ≤ 2.3e-15 (scaled rows) |
| | slab balances of mass and of energy (shaft work = enthalpy outflow + storage) with the port fluxes, for arbitrary unknowns | 1.3e-16 relative |
| `test_pump_loop` | steady single loop (pump + friction pipe + cooler), KINSOL defaults, D17 scaling with u = DBL_EPSILON, slabs to t = 319 s | Q = 6.2260 vs analytic 6.2235 m³/s: 4.0e-4 against the first-order bound M² + Δρ/ρ = 1.3e-3; mass identity 6e-16; efficiency 0.80; ṁ(H_d − H_s) = shaft work to 4.0e-10 |
| | coastdown, ω = ω₀/(1 + kω₀t), homologous flow, slab-end order | Nt = 1: 2.97, Nt = 2: 4.78 (2Nt + 1 = 5); Nt = 3 below Nt = 2 at the KINSOL floor (3.9e-10) |

| `test_pump_network` | pump jets (ρ g H, τ_hyd ω and their derivatives) against an independent closed form of the synthetic characteristic, differentiated by complex steps, all four quadrants | ≤ 7.5e-3 of γ_n times the term size |
| | port kernel with the pump head: dual against complex step (gas and water, both orientations, forward and reverse flow) | ≤ 4.3e-2 of γ_n times the scale |
| | exact network Jacobian against differences, all columns (reservoir, volume, homologous pump with a speed ramp, open end, gravity) | 6.1e-2 of the uncertainty |
| | mass and energy, with the pump work, at random states | 4.6e-16 relative (mass); 1.7e-16 (energy) |
| | head against flow at steady state, reservoir-pump-reservoir with the back pressure swept (v = 0.60 to 1.20), KINSOL defaults to a stationary slab | p₀(D) − p₀(S) = ρ_J g H(Q) to 3.2e-3 Pa of 5.8e5 to 9.2e5 Pa; bound: KINSOL's test on the pressure term size, 1.9e2 Pa |
| | the same on the synthetic eight-octant table fitted at M = 128 | defect 3.1e-3 Pa; head ratio differs from the table interpolant by 4.0e-4 (fit error at the table points 1.6e-3) |
| | net format: the pump statement and its errors | |
| `test_pump_network_inac` | only with `-DSTDG_PUMP_INAC_FILE=...`, otherwise skipped: the steady head relation with the user's table at M = 128, and the distance to the table interpolant | |

Apart from `test_pump_inac` and `test_pump_network_inac`, all tests run on the synthetic characteristic; none needs the INAC file. The unit round-off of D17 (γ_n and u^(1/3)) is u = DBL_EPSILON, as in SUNDIALS (`SUN_UNIT_ROUNDOFF`) and in the kinetics slab.

**Notes on the loop test.**

- The pipe is a single finite-volume cell, the N = 0 member of the DG pipe. Its wall friction uses the throughflow, the mean of the two face mass fluxes.
- With the cell velocity instead, the velocity jump at the faces of a single first-order cell holding the pump's pressure rise, Δu = ρgH/(2ρc) ≈ 0.3 m/s, shifts Q by 1.1 %. That is a discretization effect of the one-cell pipe, not a property of the pump node.
- The analytic operating point is that of the incompressible loop, H_pump(Q) = K_f Q²/(2gA²).

**Note on the coastdown test.** The analytic solution is derived here by separation of variables for I ω′ = −τ_R a² (homologous flow v = a, so 2W_B(π/4) = 1 up to round-off, since π/4 is a sample angle of the fit and the synthetic table holds β = 1 there). No published coastdown curve was used.

## Limitations

- Single phase, stiffened-gas thermodynamics. IF97 needs a backward p(h, s).
- All ports are at the node elevation. The T6 §3.4 rule for ports at different elevations is not implemented.
- `PumpNode` (star unknowns) is not coupled to the DG pipes; the network pump of `network_pump.hpp` is (P2).
- The fitting error of tabulated data converges at first order (see the table above).
- The INAC set has no stated specific speed (see "Data"). The SHA-256 of a user file is checked by `tools/pump/homologous_data.py`, not by the C++ reader.
