# Space-time DG slab for systems with non-conservative products (WP L1-B)

Issue #46, tracking #43. Theory: T1 (`docs/theory/T1-spacetime-dg.md`, contract C1–C10), design
decision #29 and its amendment. Built on the L0-D scalar slab (#31, `docs/dg.md`) and the L1-A
Euler kernels (#41, `docs/euler.md`).

## 1. Residual

System $\partial_tq+\partial_sf(q;a)+B(q;a)\,\partial_s(q,a)=S(q;a)$, $q\in\mathbb R^m$, with stationary
fields $a(s)\in\mathbb R^{n_a}$ (Euler: $a=(A,\varphi)$, $\varphi=-\mathbf g\cdot\mathbf x(s)$). Element
$i$, $\nu_i=\Delta t/\Delta s_i$, unknowns $\hat q_i[c][k][j]$ (C2):

$$
\mathcal R_i=L_\tau\hat q_i-\ell^-(\tau)\,q_i^n(\xi)
+\nu_i\Big[V_i+\ell^+(\xi)\,D^-_{i+1/2}(\tau)+\ell^-(\xi)\,D^+_{i-1/2}(\tau)\Big],
$$
$$
V_i=\Pi_N\Big[\partial_\xi\mathcal I_Mf+\mathcal I_M\big(B\,\partial_\xi(q,a)-\tfrac{\Delta s_i}{2}S\big)\Big].
$$

- **Volume (C5/C8, #29 amendment).** $q$ and $\partial_\xi q$ are evaluated on the padded tensor CGL grid
  $(M_x+1)\times(M_t+1)$, default $M_x=M_t=2N+1$. The law is applied pointwise, then the DCT-I of size $M$
  gives the coefficients. $\partial_\xi$ acts on the **unprojected** degree-$M_x$ interpolant and $\Pi_N$
  comes last. The composite matrices $\Pi_ND_{M}W_{M}$, $\Pi_NW_M$ (ξ) and $\Pi_NW_{M_t}$ (τ) are
  precomputed. The stationary fields are degree-$N$ Chebyshev series per element, and their
  $\xi$-derivatives are exact.
- **Faces (C6).** The fluctuations $D^\mp$ are computed pointwise at the $M_t+1$ CGL τ-nodes of the face
  traces, then DCT and $\Pi^\tau_N$. Each face is evaluated once. The lines $\xi=\pm1$ belong to the padded
  grid, so the trace of $\mathcal I_Mf$ equals $\mathcal I_{M_t}$ of the flux values that the
  fluctuations use. Hypothesis (H) therefore holds by construction. `face_flux_integrals` checks it
  from both sides of each face.
- **Time.** $L_\tau=\partial_\tau+\ell^-\mathrm{ev}_{-1}$, upwind coupling to the previous slab's
  $\tau=+1$ trace.
- **Mesh.** Non-uniform; periodic or open (`Ends::open`, Section 2). Geometry comes from
  `geom::map_to_mesh`. `pipe_fields<N>(mesh, area, g)` interpolates $A$ and $\varphi=-\mathbf g\cdot\mathbf x$
  at the CGL nodes of each element. CGL contains the endpoints, so continuous data stay continuous, and
  piecewise $A$ gives genuine face jumps.

**Gravity** is the L1-A non-conservative product in $\varphi$, not a source. This choice keeps the DLM
path integral exact and makes hydrostatic states discretely steady. The slab still supports genuine
sources through `has_source`; the toy law below uses that path. With gravity as a non-conservative
product, $\int A\rho E$ is not conserved, and $\int A\rho(E+\varphi)$ is conserved only to truncation
error (e.g. a relative energy drift of $4.5\cdot10^{-8}$ over 100 slabs in the stratified-loop test).
Long natural-circulation transients should monitor it.

## 2. Interfaces

- `SystemLaw` concept (`include/stdg/dg/system_law.hpp`): compile-time `m`, `n_aux`, `ncp_uses_dq` and
  `has_source`, plus pointwise `flux`, `nonconservative(q, dq, a, da)`, `fluctuations(qL, qR, aL, aR)`,
  optional `source`, `max_speed`, their exact Jacobians, and:
  - `status(q, a) -> stdg::eos_status` (the shared D19 type of `core.hpp`, ADR 0027 §7, ADR 0062; WP-L3
    replaced `admissible(q, a)`, which a law may keep only as `status != invalid`) and a `valid` flag on `FluctuationPair` / `FluctuationJacobian`: the
    **status channel**. An `invalid` volume node, subcell value or face state makes the residual, the
    Jacobians and $Jv$ throw `InadmissibleState` (`slab_system.hpp`). `SlabSystem::problem()` returns
    `CallbackStatus::inadmissible` for it, so KINSOL backtracks (#40). A state is never mapped to
    $D=0$ silently. `SystemSlab::status_report(U)` counts `in_table` / `extended` / `invalid` over every
    evaluated state (`for_each_state`).
  - `magnitude(q, a)`: the D17 magnitude $U$ of each unknown (Euler: $A\rho(1,c,c^2)$).
- `EulerLaw<Eos>` (`include/stdg/dg/euler_law.hpp`): forwards to the L1-A kernels (flux, NCP, DLM
  fluctuations, dual-number Jacobians, `eos_status`). It adds no physics. The dissipation is the L1-A
  default `roe` (#41); `roe_lm` is opt-in.
- **Open ends.** `SystemSlab(law, breaks, fields, Ends::open)` and `set_boundary(side, bc)` with a
  `BoundaryCondition<m, n_aux>`. The hook returns a ghost state and its exact Jacobian
  $\partial q_g/\partial q_{in}$, and it receives a `BoundaryPoint{side, node, tau, t}`: the padded τ-node
  index of the end face and its physical time $t^n+\frac{\Delta t}{2}(1+\tau)$. So time-dependent data are
  sampled exactly where the fluctuations are evaluated, which is a ghost τ-series on the padded grid.
  The end face is the law's fluctuation between ghost and interior (Roe takes the characteristic
  decision), and the end element's blocks include the ghost through the chain rule. The line Jacobian
  is non-periodic.
- **Euler boundary conditions** (`include/stdg/dg/euler_boundary.hpp`), the L1-C boundary components
  of `docs/net-format.md`:

  | Class | Network kind | Ghost |
  |---|---|---|
  | `EulerWall` | `wall` | $(A\rho,-A\rho u,A\rho E)$. Mass and energy fluxes vanish (Roe, Rusanov). |
  | `EulerPressureOutlet` | `outflow p=` | $(\rho,u,p_b(t))$ |
  | `EulerMassFlowInlet` | `massflow mdot= T=` | $(\rho_b(t),u_b,p)$ with $A\rho_bu_b=\dot m(t)$ into the pipe |
  | `EulerReservoirInlet` | `reservoir p= T=` | $(\rho_0(t),u,p_0(t)-\tfrac12\rho_0u^2)$, incompressible total-pressure form, exact to $O(M^2)$ |

  The L1-A EOS concept has no temperature, so the network's $T$ is given as a density here; the
  conversion $T\to\rho$, and an isentropic reservoir, need the EOS layer (L2). Data are functions of
  $t$, e.g. a wrapped `net::TimeSeries`.
- **Port ends (WP-JCT, #87, #117).** Junctions and nodes with their own unknowns are not in this
  class; `stdg::jct` ([jct.md](jct.md)) couples slabs through *port* ends. `set_port(side)` marks an
  end as a port; `set_port_flux(side, F)` gives the port flux $f(q^*)$ at the padded τ-nodes
  (layout `[c][k]`), and the end face then uses the full flux difference, $D=\Pi(f(q_{\rm in})-F)$ at
  the start and $\Pi(F-f(q_{\rm in}))$ at the end, so pipe and node see the same flux (T6 Prop 4.2).
  `end_trace(U, side)` (layout `[c][b]`), `tau_values()`, `tau_projection()`,
  `port_flux_coupling(side, a, b, k)` and `end_fields(side)` give the network the trace, the τ-grid
  maps, the projection of $F$ into the end element rows and the area and potential at the end; the
  end element's Jacobian includes $\partial f(q_{\rm in})/\partial q_{\rm in}$, and the network adds
  $\partial F/\partial$ trace and the node couplings.
- `SystemSlab<Law, N, Mx, Mt>` (`include/stdg/dg/system_slab.hpp`) is a `SlabComponent`. It provides
  `residual`, exact `tangent` ($Jv$), `element_jacobian`, `element_coupling` (±1; zero at an open end;
  for $K=2$ periodic both sides name the same neighbour and its true block is their sum),
  `line_jacobian`, `block_jacobian` and the D17 hooks, and works with `march()`. Diagnostics: `totals`,
  `residual_totals`, `face_flux_integrals`, `end_flux_integrals`, `value_at` and `l2_error`.

**Tangent.** The residual is linearized once per state: $\partial f/\partial q$,
$\partial(B\cdot)/\partial q$, $\partial(B\cdot)/\partial(\partial q)$ and $\partial S/\partial q$ on the grid,
and one fluctuation Jacobian per face τ-node (the ghost folded in at open ends). The linearization is
cached and recomputed only when the state, $t^n$, $\Delta t$ or a boundary changes. So within a
Newton step, $Jv$ in every Krylov iteration and the preconditioner setup reuse it, and each face
Jacobian is evaluated once. $Jv$, the element blocks ($m(N+1)^2$ columns) and the coupling blocks are
the same linear pipeline applied to that linearization. Everything is analytic. Branches are frozen
within a linear solve (C10).

**Public linearization** (for T7, #66): `linearization(U)` returns the pointwise Jacobians per grid
node and per face τ-node. `tau_mean_linearization(U)` returns their τ-means (Clenshaw–Curtis): per
element the $m(N+1)\times m(N+1)$ ξ-operator of $V'$, per face the τ-mean fluctuation Jacobians,
and $\nu_i$.

**KINSOL scaling (PLAN.md D17, ADR 0017 amended by ADR 0054).** The slab implements the
`SlabComponent` hooks of the shared D17 helper (`include/stdg/solver/scaling.hpp`, PR #99).
`SlabSystem` then sets $u_{scale}=1/U$ and $f_{scale}=1/S_i$,
$S_i=T_i\max(B_f/T_f,\,100\,\gamma_n/u^{1/3})$, with $B_f=\max_{j\in f}|F_j(u^0)|$ and
$T_f=\max_{j\in f}T_j$ over every row of field $f$ in the solve:
- `magnitude`: $U$ per element and component, the maximum of `law.magnitude` over the CGL nodes of the
  slab-start state (Euler: `stdg::euler::magnitude`, $A\rho(1,c,c^2)$);
- `residual_fields`: one field per law component $c$, the same in every element, and
  `residual_field_family` one key per `Law`, so a field spans all elements of every `SystemSlab` of
  that law in the solve. (Until ADR 0054 the field was $(e,c)$: rows of uniform data next to a jump
  had $B=0$ and sat at the round-off floor, $10^6$ times the weight of the rows at the jump, and
  the line search stalled the first slab of jump data; `test_dg_system_first_slab`.) The predictor
  is `initial_guess()`, the slab-start state held constant in time, with this slab's boundary data;
- `operation_count`: the law's pointwise count (`euler::pointwise_operation_count` $=64$) plus the
  accumulation chain $3M_x+2M_t+2N+6$, as in `euler::element_kernel::operation_count`.

$T=|J|U$ is taken from the line Jacobian (element and coupling blocks). KINSOL runs entirely on its
defaults: tolerances, forcing and `max_iterations` (D16). The wrapper's Krylov dimension (30) and
restarts (5) are resource limits, not tolerances.

## 3. Verification (`tests/dg/test_dg_system_*.cpp`, label `dg`)

All runs use KINSOL defaults with the D17 scaling, exact $Jv$, Roe dissipation, and the line
preconditioner unless stated otherwise. Asserted: orders, round-off identities, and "no slab accepted
at the initial guess" (D17, gate LM-3). Newton and Krylov counts are reported only.

| Test | Result |
|---|---|
| Toy-law pointwise Jacobians vs complex step | $4.4\cdot10^{-16}$ |
| Slab tangent vs 4th-order differences: Euler periodic (Roe, Rusanov), Euler open pipe (reservoir/outlet, massflow/wall, wall/outlet; Roe, Rusanov), toy NCP ($N=1,4$) | rel. $\le 4\cdot10^{-12}$ |
| Element blocks (both end elements and an interior one) and couplings vs tangent columns; line Jacobian vs $Jv$; zero coupling at open ends | $\le 4\cdot10^{-16}$ |
| Ghost Jacobians of the four Euler conditions vs differences | $1\cdot10^{-11}$ |
| Boundary hook: called once per padded τ-node and end, with $t=t^n+\frac{\Delta t}2(1+\tau)$ | exact |
| τ-mean linearization: volume operator vs differences of `volume_term`; face means vs law | $8\cdot10^{-10}$ (rel. $3\cdot10^{-11}$); $7\cdot10^{-16}$ |
| Inadmissible state ($A\rho<0$): residual throws, `problem().residual` returns `inadmissible` | yes |
| Slab volume term vs L1-A `element_kernel::volume_term` (stiffened gas, $N=4$) | $6\cdot10^{-15}$ rel. |
| Conservation, constant $A$, $\varphi$: $\Delta$totals $=\sum\frac{\Delta s}{2}\iint\mathcal R$, random state / march | $1\cdot10^{-15}$ / $1\cdot10^{-15}$ |
| Open ends: $\Delta$totals $=\sum\frac{\Delta s}2\iint\mathcal R-\frac{\Delta t}2(\Phi_{end}-\Phi_{start})$, all components, random state | $9\cdot10^{-17}$ |
| Uniform flow with consistent massflow or reservoir inlet and outlet: $\lVert\mathcal R\rVert_\infty$ | $\le 5\cdot10^{-15}$ |
| Walls, gravity, rest: $\lVert\mathcal R\rVert_\infty$ / walls, variable $A$, 10 slabs: end mass and energy flux, balance, drift | $2.6\cdot10^{-14}$ / $0$, $4\cdot10^{-16}$, $4\cdot10^{-16}$ |
| Massflow ramp inlet, outlet, variable $A$, gravity, 20 slabs: mass balance with end fluxes; zero-iteration slabs | $4\cdot10^{-16}$; 0 (4.0 Newton/slab) |
| Variable smooth $A$: mass and energy defects / momentum ($p\,\partial_sA$ source) | $4\cdot10^{-16}$, $5\cdot10^{-16}$ / $7\cdot10^{-4}$ |
| Toy NCP: $a+b$ / $a$ defects | $8\cdot10^{-17}$ / $1\cdot10^{-2}$ |
| Well-balanced closed loop (12 elements, $\max|\varphi|=0.98$, $A$ jumps at every face), at rest | $6\cdot10^{-14}$ |
| Well-balanced smooth $A\in P_4$, no gravity | $1.6\cdot10^{-14}$ |
| Stably stratified loop ($\rho=1-0.3\varphi$, $p=5-\varphi+0.15\varphi^2$, continuous $A$), $10^{-3}$ momentum perturbation, 100 slabs of 0.5: $\max|A\rho u|$; zero-iteration slabs; mass defect | $1.0\cdot10^{-3}\to9.5\cdot10^{-4}$; 0 (2.2 Newton/slab); $2\cdot10^{-15}$ |
| Density wave, $L^2(\rho)$ order $N=1,2,3$ | 1.99, 2.99, 3.98 |
| **Isentropic simple wave** (exact, nonlinear), CFL 0.5, $T=0.3$, order $N=1,2,3$ | 2.04, 2.99, 3.99 (2.0 Newton/slab, 0 zero-iteration slabs) |
| Review case: simple wave $N=3$, $K=16$ / $32$, $L^2$ error | $2.1\cdot10^{-6}$ / $1.3\cdot10^{-7}$ (unit scaling: $4.3\cdot10^{-6}$ / $5.1\cdot10^{-5}$) |
| **Variable $A$ + gravity**, smooth nonlinear flow, vs $K=64$ reference, order $N=2$ (K 8→16), $N=3$ (8→16), $N=4$ (4→8) | 2.95, 3.99, 5.11 (2.5–4 Newton/slab, 0 zero-iteration slabs) |
| Linear acoustics, CFL 0.5, $L^2$ order | 2.21, 3.05, 3.99 |
| Open-pipe acoustics with exact characteristic data at both ends, order | 2.17, 3.06, 3.98 |
| Acoustics, slab-end order on a fixed mesh (T1 Prop 7.2) | 3.01, 5.04, 6.88 |
| Review case: acoustics, amplitude $10^{-3}$, $N=2$, $K=16$, CFL $5\cdot10^{-4}$, 200 slabs: zero-iteration slabs; $L^2$ error / amplitude | 0 (unit scaling: 63 %); $2.97\cdot10^{-4}$, the same as at amplitude 1 |
| Acoustics Krylov/Newton ($K=32$, $N=2$), CFL 1 / 12 (reported) | block-Jacobi 2.5 / 21.5 (4 Newton/slab), line 1.0 / 1.0 (1 Newton/slab) |

Notes:
- The slab-end order needs $\Delta t\,|\lambda(L_h)|$ to be small, so the asserted pairs are acoustic CFL
  0.2→0.1 ($N=1$) and 0.4→0.2 ($N=2,3$).
- **Accuracy floor at default tolerances (D29, ADR 0029).** D17 stops each slab at
  $u^{1/3}\approx6\cdot10^{-6}$ of its predictor residual (ADR 0017). In the variable-$A$ + gravity
  flow at $N=4$ this algebraic error is about $10^{-7}$ in $L^2$. With $K=16\to32$ the order drops to
  3.2 (errors $1.0\cdot10^{-6}$, $1.1\cdot10^{-7}$). D29 rules this acceptable under D16/D17: the
  algebraic error of a slab is of the order of $u^{1/3}$ times the change of the solution over that
  slab, and the steady state is certified at round-off level. The asserted $N=4$ pair (K 4→8) is above
  the floor and stays a regression test at the default solve level.
- **Diagnostic, not part of the test suite.** A run with `fnorm_tol` $10^{-9}$ gives
  $7.3\cdot10^{-7}$, $2.4\cdot10^{-8}$, order 4.95. Per D29 it is a diagnostic only: no test changes a
  tolerance to recover an order.
- **Open gate item (D29): $N=4$, $K=16\to32$ at the `roundoff` solve level, expected order 5.** Gate
  evidence for a design order is computed at the `roundoff` level of `march()` (repeat the solve, with
  the D17 scaling recomputed, until KINSOL returns `KIN_INITIAL_GUESS_OK`), with the two-sided verdict
  of D24 §8. That level belongs to `stdg::solver` / `march()` as a follow-up to #99 and is not in this
  PR, so the item is open.
- `march()` reports $|\Delta m-$`residual_mass`$|$ as its mass defect. With open ends this includes the
  end mass flux; the open-end tests check the full balance with `end_flux_integrals`.

## 3a. Subcell rows and the PAD loop for systems (WP-L3)

`SystemSlab::set_flags(flags)` (requires at least 3 elements if any element is flagged) replaces the DG rows of a
flagged element by the space-time subcell finite-volume rows of the L1-D note (§5) for systems:
$R=W_b-W_{b-1}+\nu\tfrac{h_b}{h_a}(D^-_{a+1/2}+D^+_{a-1/2})-\nu\tfrac{\Delta s}{2}h_bS$ per
subcell $(a,b)$, with the law's fluctuations between subcell values, at mixed DG|FV faces per time
subcell with the DG side's series, and at an FV open end with the boundary ghost at
`BoundaryPoint{side, b, tau = upper edge of time subcell b, t}`. The tangent, element and coupling
blocks and the linearization cover these rows; `residual_totals` uses $\sum h_aR$ for FV elements
(Prop. 5.3). `accept` records the encoding; the next slab starts from subcell averages
(`start_subcells`). `include/stdg/dg/system_subcell.hpp` has the PAD loop `march_system_subcell`
for laws with linear positive functionals (`n_positive`, `positive_functional(i)`; D25): certificates
by `RangeCertifier`, `invalid` status at grid nodes and subcell values, sticky flags with release,
the D24 retry (all-FV solve after a Newton failure, PTC retry, opt-in subdivision) and the D29
`roundoff` solve level (at most the T8 Prop. 5.2 number of KINSOL calls; a slab that misses it is
not converged at the level, ADR 0061), and reports the DMP of ADR 0025 per field of the law (BN:
each $\alpha_k$ and each $\rho_k$; count, undecided, excess relative to the data range; an indicator,
ADR 0057). The option `all_fv` keeps every element on the subcell rows (verification). The subcell
rows are first order, conservative and admissible by check; they are not positivity preserving and
have no Newton-path extension (ADR 0060). A boundary condition sees an FV row's point through `side`
and `t` only; `node` is an ordinal (ADR 0058).
Measurements and open points: `docs/gates/L3.md`.

## 4. Limitations and open points

- Junctions, volumes and two-port nodes attach through port ends and `stdg::jct` (#87,
  [jct.md](jct.md)); valves and the other #68 components are not yet modelled. In tests with flow, $A$ is
  continuous across faces; area jumps appear only in rest tests (T6).
- Smooth $A$ together with gravity: $Ap$ has degree $2N$, so the hydrostatic state is not in $V_N$ in
  conservative unknowns and is preserved only to truncation error. The rest tests use piecewise-constant
  $A$ with gravity, or smooth $A$ without gravity.
- The reservoir and massflow conditions take densities instead of temperatures, until the EOS gives $T$.
- Roe at low Mach: see ADR 0017 / #76. The low-Mach cutoff is not part of this PR.
- FV rows with gravity are not well-balanced; with projected jump data the first slab at CFL about 1
  does not converge (Euler and BN); see `docs/gates/L3.md` §4.
