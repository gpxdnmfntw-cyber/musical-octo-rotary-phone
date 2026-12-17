# Junctions and volume nodes of single-phase pipe networks (WP-JCT)

`include/stdg/jct/` couples the L1-B space-time slabs of the pipes of a `stdg-net 1` network
(`dg::SystemSlab<EulerLaw<E>, N>`, [dg-systems.md](dg-systems.md)) into one network residual
with an exact Jacobian in the layout of the L1-E network preconditioner
([precond.md](precond.md)). Theory: T6 (junctions and critical flow; Def 3.1, Prop 3.2–3.9,
Def 4.1, Prop 4.2, §6.4, Def 6.7, Prop 7.1, §8.1), T7 (Jacobian structure). Decisions: PLAN.md
D15 (Chebyshev only), D16 (KINSOL defaults), D17 (scaling), D18 (break flow), D19
(admissibility), D24 (convergence), D33 (form losses). Issue #87; follow-up of #117.

| Header | Content |
|---|---|
| `scalar.hpp` | Scalar helpers shared by real, `euler::dual` and complex-step evaluation |
| `thermo.hpp` | Closed-form stiffened-gas thermodynamics of a port: `p(rho, rho e)`, `h`, `rho(p, h)`, isentrope, stagnation pressure |
| `port.hpp` | Port kernel: rows (C), (M)/(B), port flux, node inflow, loss derivatives (`port_point`) |
| `critical_flow.hpp` | Critical-flow junction row of D18 (ii); `ChebyshevSurface` for G_c(p_0, h_0) |
| `network.hpp` | `EulerNetwork<E, N>`: network residual, exact Jacobian, D17 hooks, conservation diagnostics |
| `solve.hpp` | `NetworkStepper`: one KINSOL solve per slab with D17 scaling and the L1-E preconditioner |
| `jct.hpp` | Umbrella header |

## 1. Network statements and junction models

| `stdg-net 1` statement | Model | Unknowns per slab |
|---|---|---|
| `volume V= [z=]` | volume node, T6 Def 4.1(iii) | `rho_J`, `E_J = rho_J e_J`: degree-N series in tau |
| `junction V= [z=]` | volume node (T6 decision 1: a node carries its physical volume; #68 item 1; D65) | as volume |
| `pump V= [z=] c_s c_d dp=` | placeholder: volume node (T6 §8.4: "a pump is a volume node; a volume is required") with the pressure rise `dp(t)` in row (M) of the discharge port | as volume |
| `junction` without `V=`, with `NetworkOptions::direct_junctions` | direct junction, V = 0 (T6 Def 4.1 with V = 0), for verification at flow only | `rho_J`, `E_J` at the gt = 2N+2 padded tau-nodes |
| `reservoir p= T=`, `outflow p= T=` | open end, D18 (i) | none |
| `wall`, `massflow mdot= T=` | the L1-B boundary conditions `EulerWall`, `EulerMassFlowInlet` | none |
| `NetworkOptions::critical_flow` | critical-flow junction from a volume node to a reservoir, D18 (ii) | flux `g`: degree-N series in tau |
| valve on a connection | rejected (T6 §8.2, #68 item 4) | |

A `junction` or `pump` without `V=` is an input error (D65, ADR 0065); there is no default
volume. A V = 0 node is singular at zero throughput (T6 Prop 3.7 (b)), which a simulator meets
at every start-up, pump trip and coast-down (see §2, Node balances); the V = 0 junction is
reachable only through the test option `NetworkOptions::direct_junctions`. The volume is
physical and is taken from the adjoining pipes, so the class G totals do not change:
`app/apr1400/primary.net` gives the RCPs the DCD pump volume (3.26 m^3, plant.kv, G3; the legs
keep G6) and JSURGE the tee volume A D = 0.95354 m^3 of T6, taken from the two hot-leg pipes
(G5 unchanged).
The pump placeholder stands in for the homologous pump of WP-PUMP (PR #114) and carries no
shaft work into the energy balance. Reservoir and outflow statements give a temperature (`outflow` requires `T=`, the backflow
state);
`NetworkOptions::density_from_temperature(p, T)` supplies the density until the EOS has a
temperature (L2), and `massflow_density(T)` the inflow density of a massflow boundary.

**Multiplicity.** `multiplicity <n>` in a pipe block (net format, [net-format.md](net-format.md))
makes the pipe stand for n identical parallel paths: the pipe slab is solved once, and its port
fluxes enter the node balances n times (`mass_in`, `energy_in` scaled by n). Totals count the
pipe n times.

**Degree** (D66, ADR 0066). One degree per network solve: SystemSlab ties the time degree to
N, and all ports of a node share one padded tau-grid. The network degree is an input of the
run (`net::BuildOptions::degree`): with it every pipe is meshed at that degree, the `degree`
keys are ignored and `Network::notes` says which; without it the pipes must agree, and
`EulerNetwork` rejects two that do not, naming both. The network must then have the degree N
of `EulerNetwork<E, N>`. The APR1400 test gives N = 4 as the run input (`primary.net`
declares TUBES degree 6; PR #153 changes the file).

**Area changes.** A flowing area change is a two-port node (T6 §2.3, §8.1): an area jump at a
face inside a pipe beyond the rounding of the two area evaluations is rejected
(`allow_face_area_jumps` admits it for rest tests). `borda_carnot_outflow(a_up, a_down)` gives
the Borda–Carnot loss of a sudden expansion as the k_out of the downstream port with the
upstream area as reference (D33).

## 2. Port relations

At each port and padded tau-node, in the outward coordinate of the port (u* > 0: from the node
into the pipe), with the pipe trace q and the node state (p_J, h_J, rho_J):

- **(C)** `p* - p - rho c (u* - u) = 0`: the characteristic leaving the pipe.
- **(M)** `p_0(w*) - p_Ji - dp + K (A/A_ref)^2 rho^ u*|u*|/2 = 0`: stagnation pressure of the
  star state against the node, with K = k_out for u* > 0 and k_in otherwise (D33: each
  coefficient with its reference area; derivative in K exact, `loss_derivative`).
- The star density is upwinded along the u-characteristic: u* > 0 `rho^ = rho(p*, H_Ji - u*^2/2)`,
  `H* = H_Ji`; u* <= 0 `rho^` on the isentrope of the pipe trace, `H* = h(rho^, p*) + u*^2/2`.
- **Elevation** (T6 §3.4): with `dphi = phi_port - phi_node` the node is seen at the port as
  `p_Ji = p_J - rho_J dphi`, `H_Ji = h_J - dphi`, and the energy carried into the node is
  `H* + dphi` per unit mass, so total energy including potential energy passes the node
  unchanged and a node at rest with uniform density balances hydrostatic pipes at any port
  elevation. Its entropy consistency for flow through a stratified node is open (T6 §11 item 7).
- **Open end** (D18 (i)): for u* > 0 (inflow) (M) with the reservoir as the node; for
  u* <= 0 the row (B) `min(p* - p_R, rho^ c* (c* + u*))` (|u*| = -u* there), i.e.
  p* = max(p_R, p_sonic): the exit chokes from the resolved equations, without a flux cap.
- **Tie rule** (ruling on #87, item 12): u* = 0 belongs to the branch u* <= 0 (upwind density,
  loss coefficient k_in, open-end row (B)) in the residual, the assembled Jacobian and the
  matrix-free product alike, which applies the assembled Jacobian; the branch is frozen at
  the current iterate (T1 C10), with no smoothing. The number of ports whose slab-end u*
  changed sign is counted per slab (`StarStatistics::sign_changes`).
- **Port flux** `f(q*)`, `q* = (A rho^, A rho^ u_s*, A rho^ E*)`, is used by the pipe end
  (`SystemSlab::set_port_flux`: the face fluctuation is the full flux difference) and by the
  node balance. That single evaluation is what makes mass and energy conservative (T6 Prop 4.2).

**Static condensation.** Rows (C) and (M) of a port at a tau-node involve only that port's
trace and the node state at that tau-node, so the star state (u*, p*) is solved locally
(`EulerNetwork::solve_star`: Newton on the 2x2 system with step halving, started from the
previous slab-end star state, iterated until a step no longer lowers |C| + |M|; accepted when
the rows are at gamma_n times the sum of the magnitudes of their terms, else the port is
inadmissible, D19). This is the layout of every node, the pump included (D63, ADR 0063; T6
Def 4.1 stays as the set of equations).
- *Limits.* At most `NetworkOptions::star_max_iterations` = 200 Newton iterations and
  `star_max_halvings` = 64 step halvings per solve: path parameters (D24 §2), listed in
  [solver.md](solver.md). They cannot change which star state is accepted; a solve that
  ends at a limit without passing the test makes the port inadmissible, which reaches KINSOL
  as `CallbackStatus::inadmissible` (residual) or `recoverable` (Jacobian, J v), never as an
  exception out of the solve (the scaling hook catches it too).
- *Counts.* `EulerNetwork::star_statistics()` (and `NetworkStepper::star_statistics()`, reset
  at every `solve()`) give the number of solves, the mean and largest iteration count, the
  solves that ended at the limit, the failed solves and the sign changes of u*. First slab of
  `primary.net` from rest: 3960 solves, mean 2.29, largest 31 iterations.
- *Start value.* The previous slab-end star state (u*, p*) of each port, set from the pipe
  trace by `set_initial` and updated by `accept`. It is part of the network state, not
  recomputed from the traces at a restart: a restart snapshot writes it (`star(node, port)`)
  and restores it (`set_star`), so that a restarted run is reproduced bit for bit (D53). The pipe and node rows see f(q*(x)) with
`ds/dx = -Js^{-1} R_x` (implicit function theorem, Js = d(C, M)/d(u*, p*)). The star state is
the ghost of an L1-B boundary condition made implicit. The first implementation kept (u*, p*)
as KINSOL unknowns; then rows (C), (M) at a consistent predictor have zero predictor residual
and sit at the D17 round-off floor, the pipe rows they drive carry the slab's change, and
KINSOL's line search backtracked on almost every Newton step (a reservoir opened onto a pipe
at rest: 200 iterations without convergence; condensed: 4 Newton iterations per slab).

**Node balances.** Volume node (T6 (3.3)): `L_tau Y - l^- Y_prev - (dt/2V) Pi_N W_Mt [sum of
port inflows + critical-flow inflows] = 0`, Y = (rho_J, E_J); this holds for `volume`,
`junction V=` and the pump placeholder. Direct junction (verification only): the sums
collocated at the padded tau-nodes. A direct junction is singular at zero throughput (T6
Prop 3.7 (b)). Near rest the factorization does not fail: the Schur block of the
preconditioner is nearly singular (no zero pivot), and GMRES does the work. `app/apr1400/primary.net` at
hydrostatic rest, pumps off, pressurizer +1 bar, dt = 0.05 s, first slab: with the four RCPs
and JSURGE as V = 0 nodes 6 Newton, 902 Krylov, 23 F evaluations; as volume nodes 3 Newton,
3 Krylov, 4 F evaluations (`test_jct_apr1400`, PR #150 review B2).

**Critical-flow junction** (D18 (ii), T6 Def 6.7(iv), Prop 6.8):
`mid(g + C_D G_c(Y_R), [v^ g|g|/(2 C_D^2) - (p_J - p_R)]/c_J, g - C_D G_c(Y_J)) = 0` with the
donor's specific volume v^, the node sound speed c_J, G_c(p_0, h_0) a stored bivariate
Chebyshev series (`ChebyshevSurface::interpolate`, D15; no critical-flow equation is solved at
run time). The division of the middle argument by c_J > 0 gives all three arguments the units
of a mass flux and does not move the root (Prop 6.8(a)).

## 3. Jacobian, scaling, status

The Jacobian is exact and assembled into `precond::NetworkMatrix`: the pipe lines (SystemSlab
element blocks plus, at a port, d f(q*)/d trace in the end element), `attach_in` =
d R_end / d u_node, `attach_out` = d R_node / d U_end, and the border d R_node / d u_node; an
open end has no unknowns and only adds to the end element. Couplings are stored dense
(`LowRank` of rank b with identity right factor). Kernels are differentiated with
`euler::dual` (branches frozen, T1 C10) and checked against complex steps.

D17: `magnitude()` gives U (pipes: SystemSlab; nodes: rho_J for the mass, rho_J c_J^2 for
the energy E_J, rho_J c_J for g; ADR 0017 sets U = A alpha rho (1, c, c^2) for mass, momentum
and energy, and a node has no area. Not |rho_J e_J|: e has an EOS-dependent zero, the q of the
stiffened gas or the IF97 zero, so |rho e| is arbitrary and can vanish),
`residual_groups()` the groups of B (pipe rows per pipe and component as in
`precond::network_residual_groups`, node rows per node and field), `operation_count()` n of
gamma_n. The node grouping is **provisional** (D64, ADR 0064): under D54 the mass and energy
rows of a node become rows of the law's mass and energy fields (not per node, not per
unknown), and the critical-flow row joins the momentum field; that change, and the alignment
or removal of `precond::network_residual_groups`, belong to the pull request that implements
D54. No magnitude contains e or h, whose zero is an EOS convention (D64; tested with a shifted
reference energy). `NetworkStepper` computes `precond::SlabScaling` at every slab start and equilibrates
the L1-E preconditioner with (T, U). KINSOL runs with its defaults (D16); `converged()` is the
D24 test.

Linearization reuse (WP-PERF, #154, D52). `StepperOptions` selects how J is used; the
defaults keep the D17 meaning of every quantity:

| Option | Values | Effect |
|---|---|---|
| `jv` | `tangent` (default), `assembled` | J v: `tangent` linearizes the ports once per iterate (`EulerNetwork::linearize_ports`) and applies the pipe tangents and the port couplings matrix-free (`jacobian_times_vector`); `assembled` assembles J at the iterate and multiplies. Both are the exact J v. |
| `scaling_source` | `recompute` (default), `held` | Source of T in D17: `recompute` assembles J at the slab predictor; `held` reuses the last assembled J. A held T changes `f_scale` and so the acceptance test: not a path parameter (D24 §2), pending the ruling on #91. |

The scaling and the preconditioner set-up share one assembly when they are at the same iterate
(`StepperStats::setup_shared`). With `KinsolOptions::reuse` (see `docs/solver.md`) the
factorized L1-E preconditioner is held across Newton iterations and slabs.
`NetworkStepper::invalidate()` drops it with every kept linearization (call it when the network
changes between solves); a change of dt calls it. `StepperStats` counts assemblies, shared uses and port linearizations.
`tests/jct/test_jct_kinsol.cpp` checks the matrix-free J v against the assembled J on the loop
network (bound gamma_n |J| |V|) and the counts of the four modes on the natural-circulation loop.

D19: an inadmissible pipe, node, reservoir or star state, or a port without admissible star
state, throws `dg::InadmissibleState`; the stepper returns `CallbackStatus::inadmissible` and
KINSOL backtracks.

## 4. Verification (`tests/jct/`)

Bounds are the D17 round-off level gamma_n T (n = `operation_count()`, T the term size of the
row's group) or the uncertainty of a difference quotient (truncation |D_h - D_2h| plus stencil
rounding), not chosen tolerances.

| Test | Check | Result (GCC 13) |
|---|---|---|
| `test_jct_kernels` | port rows, flux, inflow, dM/dK: dual vs complex step (gas and water, both orientations, both flow signs, pump dp, open end both branches) | 1.2e-15 |
| | critical-flow row: dual vs complex step; root vs the clamp formula of Prop 6.8 | 2.5e-16; 4.8e-16 |
| | T6 Prop 3.4(a) transparent two-port, Prop 3.4(b) nozzle invariants, Prop 3.5 scattering matrix at rest | round-off |
| `test_jct_network` | exact Jacobian vs differences, all columns, closed network (volume, junction with V=, losses) and open network (gravity, pump, direct junction, open end, massflow, wall, critical flow) | max \|J - D\| / uncertainty 2.4e-2, 1.4e-2 (a 1e-7 relative error in J gives 3e3) |
| | mass and energy: change of totals = residual totals at random states | 1e-16 relative (energy without gravity) |
| | dR/dK (D33) vs differences in K | 1.2e-2 of the uncertainty |
| | multiplicity 3 = three explicit tubes, row by row | 0 |
| | node energy magnitude = rho_J c_J^2, and every magnitude unchanged, for stiffened water with q = 0 and with q near -(p + gamma p_inf)/((gamma-1) rho) (D64) | 0 |
| | mixed pipe degrees rejected naming both pipes; network degree as run input (D66); junction or pump without `V=` rejected, V = 0 only with `direct_junctions` (D65) | |
| | D19 status; face area jump rejected | |
| `test_jct_wellbalanced` | hydrostatic rest with area changes at every node, nodes 4.9 m^2/s^2 off their pipe ends in phi, a junction with V=, a dead-end volume, a stub of another density at a wall | max \|R_i\| / (gamma_n T) = 1.05e-2; KINSOL march: \|u\| <= 8.7e-14 m/s |
| `test_jct_split` | T-junction and two-junction manifold (direct junctions, `direct_junctions`): closed form (nested bisection with ideal-gas formulas) is the discrete steady state | 1.2e-2, 2.2e-2 of gamma_n T |
| | KINSOL march from a uniform-pressure flowing state converges to it | mass fluxes to 1.8e-13, 2.1e-12 |
| `test_jct_kinsol` | natural circulation in a four-volume loop: 40 slabs, 2.95 Newton/slab, mass defect per slab 3.6e-16, flow up the light leg | |
| | isentropic blowdown through a choked critical-flow junction vs the closed form rho(t) | 2.4e-11 (5 slabs), 9.4e-13 (10 slabs) |
| | choked open end: uniform sonic state is the discrete steady state; in a march the exit star state is sonic above the outflow pressure | ||u*| - c*| = 0 |
| `test_jct_apr1400` (label `slow`) | `app/apr1400/primary.net` (18 pipes, 9 volumes, JSURGE and 4 pump placeholders as volume nodes; N = 4, stiffened water): residual finite, mass defect, exact Jacobian on all node columns and sampled pipe columns | defect 4e-19 relative; 4.9e-3 of the uncertainty |
| | first two slabs from hydrostatic rest (pumps off, pressurizer +1 bar, dt = 0.05 s) | 3 Newton and 3 Krylov, then 2 and 2; star solves mean 2.29 / 2.65, largest 31 / 15 iterations |

The L1-E preconditioner tests (`tests/precond`) are unchanged and pass.

## 5. Limits and open points

- A direct junction (V = 0) is singular at zero throughput (T6 Prop 3.7 (b)); it is only
  available through `NetworkOptions::direct_junctions`, for verification at flow.
- The upwind switch of the star density at u* = 0 is a kink of the residual (tie rule in §2);
  Newton converges through it in the tests, and the difference checks keep |u*| away from it.
- Known property of D17 until D54 is implemented (D64, ADR 0064; no further D17 amendment):
  with B from the canonical predictor, a quiescent pipe (zero predictor residual) sits at the
  round-off floor; when the slab's change reaches it through a node, the line search
  backtracks (blowdown, vessel with a closed stub: 15 Newton iterations per slab at
  dt = 0.2 s, 4 at dt = 0.1 s). Under D54, with the field taken over the whole solve, the
  quiet pipe shares the factor of the active rows.
- One degree N per network (run input); no friction (not part of the L1-B Euler law); pump placeholder without
  shaft work; the energy of a pipe with gravity is conserved only to truncation error
  (dg-systems.md §1), the node rule above conserves it exactly.
- Water enters as the L1-A stiffened gas; IF97 needs `rho(p, h)` and the isentrope in closed or
  surrogate form (L2).
