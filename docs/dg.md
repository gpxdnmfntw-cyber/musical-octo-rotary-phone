# Implicit space-time Chebyshev DG slab (WP L0-D)

Issue #4, design decision #29, theory chapter T1 (`docs/theory/T1-spacetime-dg.md`, §8
implementation contract C1–C10). This is the first end-to-end solver: 1D scalar conservation
laws (linear advection, inviscid Burgers) on a periodic uniform mesh, one implicit
space-time slab at a time, every slab one KINSOL system (JFNK, `docs/solver.md`). It is the
template for the n-phase Baer–Nunziato pipes of L1+, so the element-residual and
system-assembly design is documented first.

## 1. Discrete slab residual

Element $K_i\times[t^n,t^n+\Delta t]$, $x=x_{i-1/2}+\frac{\Delta x}{2}(1+\xi)$,
$t=t^n+\frac{\Delta t}{2}(1+\tau)$ (C1). Unknowns: Chebyshev coefficients
$\hat u_{i}[k][j]$ of $T_j(\xi)T_k(\tau)$, $\tau$-degree $k$, $\xi$-degree $j$, $\xi$ fastest,
elements contiguous (C2, D11). Residual in units of $u$ (C5), $\nu=\Delta t/\Delta x$:

$$
\mathcal R_i=\partial_\tau u_i+\ell^-(\tau)\big[u_i(\xi,-1)-u_i^{n}(\xi)\big]
+\nu\Big[\mathcal V_i+\ell^+(\xi)\,\mathcal D^-_{i+1/2}(\tau)+\ell^-(\xi)\,\mathcal D^+_{i-1/2}(\tau)\Big],
$$

$u_i^n$ = previous slab's $\tau=+1$ trace (upwind in time; $L_\tau=\partial_\tau+\ell^-\mathrm{ev}_{-1}$
is `cheb::time_dg_operator`), $\ell^\pm$ the Legendre-test liftings (`cheb::lift_plus/minus`,
$\int\ell^\pm p=p(\pm1)$ on $P_N$). Face $i+\frac12$: $q_L=u_i(+1,\tau)$, $q_R=u_{i+1}(-1,\tau)$
(C6), evaluated once per face.

Two treatments of the nonlinear flux (`SlabOptions::volume`):

| | `projection` (default, #29 item 3, C8) | `interpolation` (CGL collocation, = P0) |
|---|---|---|
| volume | $\mathcal V=\Pi_N\partial_\xi f(u)$, $f(u)\in Q_{pN}$ formed **exactly** (degree-$p$ flux) | $\mathcal V=\partial_\xi\mathcal I_Nf(u)$ |
| flux traces in $D^\mp$ | exact $f(q_L(\tau))$, $f(q_R(\tau))\in P_{pN}$, then $\Pi^\tau_N$ | values at the $\tau$-CGL nodes, $\mathcal I^\tau_N$ |
| conservation | exact $\int$ (weak form with exact integration) | Clenshaw–Curtis $\int$ (T1 Prop. 3.3) |

$D^-=\hat F-f(q_L)$, $D^+=f(q_R)-\hat F$ with the **same** single-valued numerical flux $\hat F$ on
both sides and flux traces in the same representation as the volume flux (T1 hypothesis (H),
binding). Exact products are formed by evaluating $u$ on the $(pN+1)^2$ CGL grid, applying $f$
pointwise and transforming back with the DCT-I of size $pN$, which is exact because
$f(u)\in Q_{pN}$ (padding $M\ge pN$ is exact, T1 §6.4); `test_dg_operators` checks it against
`cheb::product`. $\Pi_N$ is `cheb::l2_projection_matrix`; the composite matrices
$\Pi_N D_{pN}W_{pN}$ ($\xi$) and $\Pi_NW_{pN}$ ($\tau$) are precomputed, so a volume term costs
two tensor applications each way. The order is **differentiate, then project**:
$\Pi_N D_{pN}$ acts on the unprojected degree-$pN$ product, so
$\int\Pi_N\partial_\xi f=f(+1)-f(-1)$ with the same exact traces as in $D^\mp$. "Project, then
differentiate" ($\partial_\xi\Pi_Nf$) would leave $\Pi_Nf(\pm1)-f(\pm1)\ne0$, an $O(1)$ mass
defect at jumps (T1 review of PR #15). `burgers_rough_data_conservation` asserts this (§4.3). Integrating $\partial_\xi f$ by parts shows that the
`projection` residual equals the Galerkin weak form with exact integration (T1 §2.3).

Numerical fluxes (`SlabOptions::flux`, `::speed`):
- Rusanov, `FaceSpeed::slab_max` (default): one speed per face and slab,
  $s=\max_k\max(|f'(q_L(\tau_k))|,|f'(q_R(\tau_k))|)$ over the $\tau$-CGL nodes; then
  $\hat F=\frac12(f_L+f_R)-\frac s2(q_R-q_L)$ is a polynomial in $\tau$ and the face term is exact.
- Rusanov, `FaceSpeed::pointwise`: pointwise speed $s(\tau)$; the dissipation $\frac12 s\Delta q$
  is not polynomial (T1 Prop. 6.8; single-valued, so conservative); with `interpolation`
  this is the P0 setting.
- exact Godunov for convex flux (`NumericalFlux::godunov`): non-polynomial.

**Non-polynomial face terms (#29 amendment).** With `projection`, the Godunov flux and the
pointwise Rusanov dissipation are evaluated on the padded $\tau$-CGL grid of degree
$M=\max(pN,2N+1)$ and then projected, $\Pi^\tau_N\mathcal I^\tau_M$. The flux traces inside $D^\mp$ go
through the same operator: $\Pi_N\mathcal I_M f(q_L)=\Pi_N f(q_L)$ exactly, because $\deg f(q_L)=pN\le M$.
Volume and face therefore share one representation of $f$, as (H) requires. With
`interpolation`, all face terms are $\mathcal I^\tau_N$, consistent with the collocated volume.
Before the review of PR #31, Godunov used $\mathcal I^\tau_N\hat G$ together with
$\Pi^\tau_N f(q_L)$. In pure upwind flow that leaves $D^-=(\mathcal I_N-\Pi_N)f(q_L)\ne0$, and at
CFL 5 the slab-end order fell from $2N+1$ to about $N+1$. `burgers_slab_end_order_cfl5` now
asserts $2N+1$ for Godunov and Rusanov ($N=2$: 4.89, 4.89; $N=3$: 6.80, 6.80; $K=128\to256$).

Initial data: $\Pi_N$ of a degree-64 CGL interpolant per element (C8, exact mass of the
polynomial data), or CGL interpolation (P0 setting).

## 2. Element interface, Jacobians, preconditioners

**Tangent kernel.** The residual kernel is written once and run in two modes: residual
(pointwise $f(u)$, speeds) and tangent (pointwise $f'(u)\,\delta u$, derivative of the Rusanov
speed at its arg-max node). All linear parts (liftings, $L_\tau$, transforms, projections) are
shared. This gives, with no step size:
- `element_jacobian(U, e)`: the exact diagonal block $\partial\mathcal R_e/\partial\hat u_e$, column by
  column ($(N+1)^2$ tangent applications, i.e. the cost of a finite-difference block without its
  $O(\sqrt{\varepsilon})$ error — the reason for choosing exact differentiation; for systems the
  pointwise Jacobian $A(q)=\partial f/\partial q$ is needed anyway, D4 requires it exact);
- `element_coupling(U, e, ±1)`: the neighbour blocks, which act only through the neighbour's
  face trace (rank $\le N+1$, T1 Prop. 5.2);
- `tangent(U, V)`: the exact $J v$ (`MarchOptions::exact_jv`, **default on**; the global Jacobian
  is still never formed). DQ variant: `exact_jv = false`.
`test_dg_jacobian` checks the tangent against central differences, the blocks against tangent
columns ($\le10^{-13}$), and that the assembled line Jacobian reproduces $Jv$ for all
flux/volume options, $N=1,3,6$.

**Preconditioners** (`SlabSystem::Preconditioner`):
- `block_jacobi` (baseline, #4, C10): exact element blocks through `NonlinearProblem::block_jacobian`
  (dense LU per block, `solver::BlockJacobi`).
- `line` (T1 Rem. 5.5, recommended next step in C10): the exact slab Jacobian of a 1D component is
  (cyclic) block tridiagonal in the element index; `BlockTridiagonal` factorizes it by block
  elimination in natural order with the periodic corner fill carried in a last block column and
  row (bordered cyclic elimination). Cost $\approx4\times$ block-Jacobi per setup; it is a direct
  solve, so the Krylov count is 1 per Newton step when the Jacobian is current. For a pipe with
  boundaries it is plain block-Thomas (`periodic = false`); for networks (L6) the junction
  unknowns need a Schur complement on top (not done here).
- `none`.

**Non-smooth branches (C10, T1 Rem. 5.6(i)).** The exact $Jv$, the element blocks and the line
Jacobian are all linearized at the current Newton iterate, with the branch it selects
(slab-max arg-max node, sign of $|u|$, Godunov case). So the branches are frozen within a
linear solve, as C10 requires; this is why exact $Jv$ is the default. A difference-quotient $Jv$
re-evaluates the residual and differentiates across the kink. The default initial guess
($u^n$ extended constant in $\tau$) sits exactly on such a kink for every nonlinear law: the
slab-max speed is a tie over all $\tau$-nodes at every face. $F$ is then not differentiable,
and $v\mapsto[F(u+hv)-F(u)]/h$ is not linear in $v$. The exact tangent uses one element of
the generalized Jacobian (first arg-max node, left state preferred). On the step data of
§4.3 ($N=3$, slab-max, block-Jacobi or line) the DQ variant failed in Newton step 1 (KINSOL
line search). The cause is the tie, not the discontinuity: the review of PR #31 broke the
tie with a $10^{-6}T_1(\tau)$ perturbation of the initial guess, and DQ then converged with
the same counts as exact $Jv$. Exact $Jv$ is the default in `SlabSystem::ProblemOptions` and
`MarchOptions`; §4.4 reports both variants.

**Stopping test: KINSOL defaults plus the discretization's scaling (PLAN.md D16).** KINSOL
stops when $\|D_FF\|_\infty\le$ `fnormtol` $=\varepsilon^{1/3}$, or when the scaled step satisfies
$\|D_u\delta u\|\le$ `scsteptol` $=\varepsilon^{2/3}$ ($\varepsilon$ = machine epsilon). `ScalarSlab::scaling`
sets the scales from the initial guess at the start of every solve:
- $D_u=1/s$, with $s=\max(|u^n|,|U_0|)$ over the slab (state magnitude);
- $D_{F,e}=\varepsilon^{1/3}/\rho_e$ for the rows of element $e$, with $\rho_e=\gamma_{n_b}\|J_e\|_\infty s$, $\gamma_n=nu/(1-nu)$, $u=\varepsilon/2$, $n_b=(N+1)^2$, and $J_e$ the exact element block.

$\rho_e$ is the standard a priori bound on the rounding error of a residual whose terms have
size $|J_e||U|$ (Higham 2002, Ch. 3). The default `fnormtol` therefore stops exactly when
$|R_i|\le\rho_e$: the slab equations hold as accurately as they can be evaluated. No
tolerance is chosen; the forcing term is KINSOL's Eisenstat–Walker default. With this
scaling every CTest case converges with the status `converged`, not `stalled`.
Consequences:
- multi-component and separate solves agree to $2\cdot10^{-15}$;
- the energy identity holds to $\le8\cdot10^{-15}$;
- mass drift on the step data is $\le1.3\cdot10^{-15}$.

The tests assert only orders and round-off identities.

## 3. Multi-component slab system (design for L1+)

```
class SlabComponent {                     // owns a contiguous range of the KINSOL vector
  size(); block_sizes();                  // element-blocked partition (D11)
  residual(const SlabState& u, self, r);  // own rows; u views ALL components (coupling)
  block_jacobian(u, self, BlockJacobi&, first_block);
  line_shape(); line_jacobian(u, self, BlockTridiagonal&);   // optional
  jacobian_times_vector(u, v, self, jv);                     // optional exact J v
};
SlabSystem sys; sys.add(pipe1); sys.add(pipe2); sys.add(heat_structure); sys.add(kinetics);
KinsolSolver kin(ctx, sys.problem({Preconditioner::line, /*exact_jv=*/true}), opts);
```

- One KINSOL vector per slab, laid out component by component, element-blocked inside a
  component. A coupling term (wall heat flux, reactivity feedback, junction state) is a
  residual contribution of one component that *reads* another component's slice through
  `SlabState::of(c)`; its off-component Jacobian is not in the preconditioner and is left to
  the Krylov solver (or to a later Schur/bordering step, T1 Rem. 5.5).
- Block sizes may differ between components (different $N$, number of variables $m$, or a
  heat structure's radial degree); `solver::BlockJacobi` supports that.
- **Solver scaling (PLAN.md D17).** A component that overrides `magnitude(u0, self, U)` (and
  `residual_fields`, `operation_count`) is scaled by `SlabSystem` itself at every solve:
  $u_{scale}=1/U$, $f_{scale,i}=1/(T_i\max(B_f/T_f,100\gamma_n/u^{1/3}))$ (ADR 0054) with
  $B_f$ and $T_f$ the largest $|F(u_0)|$ and $T$ over residual field $f$ in the whole system
  (components that return the same `residual_field_family()` share their fields; the default
  `nullptr` keeps them the component's own), $T=|J|U$ from its line Jacobian (or its
  element blocks), and the PTC mass $T/U$ (`NonlinearProblem::ptc_mass`); helper
  `stdg/solver/scaling.hpp`. $u_0$, the initial guess, must be the canonical predictor.
  Couplings to other components are not in $T$. Components without `magnitude` keep their own
  `scaling()`; `ScalarSlab` keeps the L0 rule of §2 (unchanged). Cross-checked against
  `stdg::precond::SlabScaling` in `tests/verify/test_verify_lowmach.cpp`.
- **Shared linearization and reuse (WP-PERF, issue #154).** The Jacobian the scaling assembles
  at $u_0$ is kept, and KINSOL's first setup at bitwise the same $u_0$ factorizes it without
  assembling again (line preconditioner; block-Jacobi when $T$ also comes from element blocks).
  `ProblemOptions::scaling_source = held` takes $T$ from the unfactorized Jacobian of the last
  preconditioner setup. Whether that is allowed is pending the ruling on #91. Reuse of the
  factorization across slabs is `KinsolOptions::reuse` (docs/solver.md).
  `invalidate_linearization()` drops the held linearizations when the system changes (dt,
  flags); `march_subcell` calls it with `invalidate_preconditioner()` on every such change.
  `linearization_stats()` counts assemblies; see `tests/dg/test_dg_linearization.cpp`.
- `test_dg_solver.multi_component_system` solves an advection pipe ($N=3$) and a Burgers pipe
  ($N=2$) in one KINSOL vector and reproduces the separate solves to $10^{-13}$.

**Generalization of the element kernel to systems with non-conservative products** (L1, BN):
the scalar kernel's structure carries over component-wise with $u\to q\in\mathbb R^m$ and the
layout $[c][k][j]$:
1. volume: $\Pi_N\partial_\xi\mathcal Pf+\Pi_N\mathcal P(B(q)\partial_\xi q)$ (C5) — the physics object
   provides $f$, $B$ pointwise (and $A=\partial f/\partial q$, $\partial(B\partial_\xi q)/\partial q$ for the
   tangent); polynomial terms use the padded exact grid + $\Pi_N$, non-polynomial ones the
   $N$-grid ($\mathcal I_N$), selectable per term as `VolumeIntegration` is here;
2. faces: a fluctuation functor $(q_L,q_R)\mapsto(D^-,D^+)$ evaluated at the $\tau$-CGL nodes (or
   in closed form along the DLM path, C7), with the conservative part as the exact flux
   difference of the same flux representation as the volume (H); its tangent is the
   pointwise derivative, assembled exactly as `face_tangent` does here;
3. sources $-\frac{\Delta t}{2}\Pi_N\mathcal PS$ enter the volume term; the time-face term is unchanged.
Because the face functor and the pointwise flux are the only physics entry points, the
residual, tangent, element blocks and line blocks are generated from one kernel.

## 4. Verification (all numbers from `dg_study all`; CTest asserts the properties on subsets)

Problems = P0's: advection $u_0=\sin2\pi x+0.3\cos4\pi x$, $T=1$; Burgers
$u_0=0.5+0.25\sin2\pi x$, $T=0.3$ (breaking time 0.64). $\Pi_N$ initial data, KINSOL
default tolerances with the scaling of §2 (D16), exact $Jv$, block-Jacobi.
Convergence sequences halve $\Delta t$ with $\Delta x$ (slab count fixed on the coarsest mesh).

### 4.1 Linear advection: observed orders (finest pair)

| N | CFL 0.5: $L^2(T)$ | CFL 0.5: downwind / means | CFL 10: $L^2(T)$ | CFL 10: space-time $L^2$ |
|---|---|---|---|---|
| 1 | 2.11 | 2.99 / 2.99 | 2.98 | 2.12 |
| 2 | 3.00 | 4.99 / 4.98 | 4.97 | 3.01 |
| 3 | 4.00 | 5.3 / 7.1 (noisy, see below) | 6.96 | 4.00 |
| 4 | 4.99 | 6.2 / 6.6 | 8.71 | 5.00 |
| 5 | 5.98 | 6.99 / 6.94 | 10.9 | 5.98 |
| 6 | 6.98 | 7.1 / 9.5 | 8.5 (error $1.6\cdot10^{-14}$: round-off) | 6.98 |

- Order $N+1$ in $L^2$ at the final time (CFL 0.5) and in space-time $L^2$ (CFL 10), $N=1..6$.
- At CFL 10 the slab-end error is dominated by the time-DG Padé approximant $R_{N,N+1}$
  ($O(\Delta t^{2N+1})$ for resolved modes, T1 Prop. 7.2/Rem. 7.3): observed $2N+1$
  ($N\le5$); asymptotically the spatial $N+1$ takes over (visible for Burgers, §4.2).
- **Superconvergence at slab ends / downwind points:** downwind face values and element means
  converge with $2N+1$ for $N=1,2$ (2.99, 4.99). For $N\ge3$ the measured rates are between
  $N+2$ and $2N+2$ and erratic — the errors are $10^{-9}$–$10^{-12}$ after 32–64 slabs, and the
  $2N+1$ superconvergence of upwind DG in the method-of-lines setting is proved only with a
  special initial projection, which the $L^2$ initial data here does not provide. Not
  asserted for $N\ge3$.
- Space-time energy identity (T1 Prop. 7.1) holds per slab to $\le7\cdot10^{-14}$ relative
  (N = 1, 3, 5; CFL 0.3 and 10; $a=\pm1$).
- Conservation: $|\Delta\text{mass}-\frac{\Delta x}{2}\sum_i\iint\mathcal R_i|\le10^{-15}$ per slab and total
  mass drift $\le3\cdot10^{-14}$ in every run (C9).

### 4.2 Burgers before shock formation (CFL 0.5, finest pair $K=32\to64$, $N=1$: $64\to128$)

| N | $\Pi_N$ $L^2(T)$ order | $\mathcal I_N$ $L^2(T)$ order | $\Pi_N$ error | $\mathcal I_N$ error |
|---|---|---|---|---|
| 1 | 1.98 | 1.98 | 4.08e-05 | 5.57e-05 |
| 2 | 2.96 | 2.96 | 3.34e-06 | 4.44e-06 |
| 3 | 3.95 | 3.95 | 8.98e-08 | 1.33e-07 |
| 4 | 4.93 | 4.96 | 2.84e-09 | 4.31e-09 |
| 5 | 5.93 | 5.89 | 9.72e-11 | 1.50e-10 |
| 6 | 6.88 | 7.04 | 3.56e-12 | 5.52e-12 |

On coarser pairs the orders oscillate ($N=3$: 2.88, 4.14, 3.64 for $K=4\to32$): the solution at
$T=0.3$ already has a steep front (half the breaking time) and is pre-asymptotic on
4–16 elements; the asserted pairs are the ones above. At CFL 5 the space-time order is
$N+1$ (2.01, 3.00, 3.99, 4.98, 5.96, 6.94) with both schemes.

**Slab-end superconvergence distinguishes the two schemes:** at CFL 5 the downwind values
converge with $2N+1$ for exact products + $\Pi_N$ ($N=1$: 2.99, $N=2$: 5.02, $N=3$: 6.9) but only
with $N+1$ for collocation ($N=1$: 2.06, $N=2$: 4.05, $N=3$: 4.05) — the time-DG
superconvergence needs the exact Galerkin product (T1 Rem. 4.6, item 3 of #29).

### 4.3 $\Pi_N$ (exact product) vs $\mathcal I_N$ (collocation) for Burgers

- accuracy: $\Pi_N$ is more accurate on every mesh, by a factor 1.13–2.4 (typically 1.5) in
  $L^2(T)$, same order; and it keeps the $2N+1$ slab-end superconvergence (above).
- conservation on **discontinuous data** (T1 review of PR #15:
  $u_0=2$ for $x<\frac12$, $-1$ otherwise, plus $0.3\sin6\pi x$; $K=6$; $T=0.05$),
  $N=2,3$, all six volume/flux/speed combinations:
  - identity $\Delta\text{mass}=\frac{\Delta x}2\sum\iint\mathcal R$ at a random, unconverged
    slab state: $\le6\cdot10^{-16}$, with $|\Delta\text{mass}|\approx0.06$–$0.09$;
  - converged march: defect $\le6\cdot10^{-16}$, total drift $\le1.5\cdot10^{-14}$
    (asserted $10^{-14}$ and $10^{-12}$).
- conservation: both to round-off (drift $\le7\cdot10^{-14}$; element balance (3.4) with
  single-valued flux to $\le1.2\cdot10^{-16}$, `test_dg_burgers.burgers_element_balance`, all
  six volume/flux/speed combinations).
- Newton/Krylov: identical within ±0.5 iterations (default exact $Jv$, block-Jacobi, CFL 0.5,
  KINSOL defaults: 5–6 Newton steps per slab, 2.3–3.5 Krylov iterations per Newton step).
- cost per element (one core, $K=32$):

| N | residual $\Pi_N$ [µs] | residual $\mathcal I_N$ [µs] | ratio | exact block $\Pi_N$ [µs] | $\mathcal I_N$ [µs] | ratio |
|---|---|---|---|---|---|---|
| 1 | 0.10 | 0.09 | 1.1 | 0.5 | 0.7 | 0.8 |
| 2 | 0.29 | 0.20 | 1.4 | 3.2 | 2.8 | 1.2 |
| 3 | 0.84 | 0.38 | 2.2 | 9.3 | 7.0 | 1.3 |
| 4 | 1.34 | 0.97 | 1.4 | 29 | 26 | 1.1 |
| 5 | 2.18 | 1.56 | 1.4 | 90 | 80 | 1.1 |
| 6 | 5.18 | 2.48 | 2.1 | 249 | 135 | 1.8 |

  End-to-end run times on the finer meshes are 1.1–1.7× those of collocation. Recommendation: keep $\Pi_N$ as the
  default for polynomial terms (#29), as decided.

### 4.4 Newton/Krylov iterations ($K=64$, $\Delta t=\mathrm{CFL}\,\Delta x/a_{\max}$, 3 slabs; per slab / per Newton step)

KINSOL defaults (D16): Eisenstat–Walker forcing, stop at the rounding level of the
residual (§2). The study sets only the Krylov sizes, $50\times21$ restarts, for the
unpreconditioned reference. `none` and `line` use the DQ $Jv$.

Advection $N=3$, Krylov iterations per Newton step (cf. T1 Rem. 5.4: 9, 9, 32, 112, 257 GMRES iterations at CFL 0.1…64):

| CFL | none | block-Jacobi (DQ $Jv$) | block-Jacobi (exact $Jv$, default) | line | Newton/slab (BJ exact / line) |
|---|---|---|---|---|---|
| 0.1 | 6.5 | 2.0 | 2.0 | 1.0 | 5 / 2 |
| 1 | 24.7 | 3.0 | 3.0 | 1.0 | 5 / 2 |
| 4 | 85 | 7.0 | 6.8 | 1.0 | 6 / 2 |
| 16 | 401 | 26.9 | 24.7 | 1.0 | 6 / 2 |
| 64 | `step_tolerance` (step test, $\|D_FF\|_\infty$ 1.2× above the stop) | 139 | 110 | 1.0 | 6 / 2 |

**Dependence on $N$** (block-Jacobi, Krylov iterations per Newton step at CFL 1 / 16 / 64):

| $N$ | DQ $Jv$ | exact $Jv$ | unpreconditioned |
|---|---|---|---|
| 1 | 3.4 / 37 / 113 | 3.4 / 34 / 73 | 12 / 188 / 638 |
| 3 | 3.0 / 27 / 139 | 3.0 / 25 / 110 | 25 / 401 / `step_tolerance` |
| 6 | 2.6 / 24 / fails at 200 Newton steps | 2.6 / 22 / 121 | 46 / 851 / `step_tolerance` |

**Burgers $N=3$** (pre-shock; CFL 16 is a single slab of length 0.27): 5–7 Newton steps per slab.
Krylov iterations per Newton step at CFL 0.1 / 1 / 4 / 16:
- block-Jacobi: 2.0 / 3.0 / 6.6 / 21;
- line: 1.0 / 1.2 / 2.2 / 5.1 (the line Jacobian is reused for up to 10 Newton steps, KINSOL's default `max_setup_calls`).

Findings:
- Block-Jacobi removes the element-local stiffness (time derivative, liftings). It needs
  3–10× fewer Krylov iterations than no preconditioner at every CFL and does not depend
  on $N$. It still grows ∝ CFL (information crosses ≈ CFL elements per slab), as T1
  Rem. 5.4 predicts.
- The line solve is independent of CFL and $N$ (exact for linear problems), at ≈4× the
  setup cost. It is the recommended default from L1 on (T1 C10, open question 1).
- Newton takes 5–6 steps per slab with block-Jacobi and 2 with the line solve. That is more
  than with the earlier hand-set $\eta=10^{-4}$ and $\|F\|\le10^{-12}$: Eisenstat–Walker starts
  with loose linear solves, and the stop is now the rounding level.
- Exact $Jv$ cuts Krylov iterations at CFL ≥ 16 by 8–35 % and residual evaluations by
  10–100× (one tangent instead of one DQ residual per Krylov iteration).
- The unpreconditioned DQ variants can end with `step_tolerance` (not converged, PLAN.md D24,
  ADR 0024 §1): KINSOL's step test fires after a full Newton step before the residual reaches
  the stop. Recomputed at the returned iterate, $\|D_FF\|_\infty$ is 1.2–2.1× above
  `fnormtol` for advection ($N=1$ at CFL 0.1, $N=3$ and $N=6$ at CFL 64); Burgers $N=6$ at
  CFL 16 ends far above it. (Before D24 these runs printed `stalled`, with the L2 norm from
  `KINGetFuncNorm`, 6–15× above the stop.) One block-Jacobi DQ run, $N=6$ at CFL 64, needs
  more than 200 Newton steps. This is a property of the $O(\sqrt\varepsilon)$ DQ directional
  derivative. The default (exact $Jv$) converges in every case.

### 4.5 Comparison with the Python prototype P0

P0 = `prototypes/python/stdg1d.py` (branch `claude/p0-python-prototype`, commit ea075d7; no
`RESULTS.md` there yet, so P0 was run here with numpy 2.5/scipy 1.18:
`run(problem, N, Ne, cfl, linear="dense")`). Same settings in C++: CGL-interpolated $u_0$,
`interpolation`, Rusanov `pointwise`. Final-time $L^2$ errors:

| problem | N | K | CFL | P0 | C++ | rel. diff |
|---|---|---|---|---|---|---|
| advection | 1 | 8 | 0.5 | 1.4147085497e-01 | 1.4147085497e-01 | 8e-12 |
| advection | 2 | 16 | 0.5 | 5.7519941919e-04 | 5.7519941920e-04 | 1e-11 |
| advection | 3 | 16 | 10 | 1.2923869389e-01 | 1.2923869389e-01 | 1e-11 |
| advection | 4 | 16 | 0.5 | 1.0154329574e-06 | 1.0154329575e-06 | 1e-10 |
| Burgers | 1 | 16 | 0.5 | 4.4735443159e-03 | 4.4735443159e-03 | 8e-12 |
| Burgers | 2 | 8 | 2 | 3.7377691828e-03 | 3.7377691763e-03 | 2e-9 |
| Burgers | 3 | 16 | 0.5 | 3.0393938208e-05 | 3.0393938204e-05 | 1e-10 |
| Burgers | 4 | 16 | 2 | 8.2231650828e-06 | 8.2231650838e-06 | 1e-10 |

All 32 P0 cases ($N=1..4$, $K=8,16$, advection CFL 0.5/10, Burgers CFL 0.5/2) agree to
$\le2\cdot10^{-9}$ relative; the differences are the two codes' nonlinear stopping tests
(P0: rms residual $10^{-12}$ on nodal values; here KINSOL defaults with the rounding-level
scaling of §2).
`test_dg_burgers.reproduces_p0` asserts the eight cases above to $10^{-7}$.

### 4.6 Coverage of T1 §9 (tests for L0-D)

| T1 test | where | result |
|---|---|---|
| 1 lifting | `tests/cheb/test_cheb_legendre` (L0-A) | exact |
| 2 ODE $y'=\lambda y$, Padé, L-stability | `tests/cheb/test_cheb_time_dg` (L0-A) | $R_{N,N+1}$, order $2N+1$ |
| 3 $y'=-y^2$ | `test_dg_theory.riccati_exact_product_vs_collocation` | slab-end orders $\Pi_N$: 2.99, 5.91, 7.74, 9.20 ($N=1..4$; $\ge2N+1$); $\mathcal I_N$: 1.99, 3.98, 3.96, 5.78 ($N+1$ odd / $N+2$ even) |
| 4 energy identity | `test_dg_advection` | $\le7\cdot10^{-14}$, CFL 0.3 and 10 |
| 5 advection orders | `test_dg_advection` | §4.1 |
| 6 slab-end map $=R_{N,N+1}(\Delta tL_h)$ | `test_dg_theory.slab_end_map_is_subdiagonal_pade` | $\|QM-P\|/(\|Q\|\|M\|+\|P\|)\le2.2\cdot10^{-16}$, $N=1..4$, $K=4$, CFL 0.25, 1 |
| 7 strong = weak moments | `test_dg_theory.strong_form_moments_equal_weak_form` | random state, $N=1..8$, Burgers and advection: $\le5.4\cdot10^{-15}$ relative |
| 8 conservation | `test_dg_burgers` (+ discontinuous data, §4.3) | round-off |
| 9 Burgers orders | `test_dg_burgers` | §4.2 |
| 10 BJ iterations vs CFL | `test_dg_solver`, `dg_study iterations` | §4.4 |
| 11 face-Jacobian rank | `test_dg_jacobian.coupling_block_rank` | advection: $N+1$ / 0 (upwind); Burgers: $N+1$ / $N+1$ |

Test 7 evaluates the weak form independently: the moments against $T_a(\xi)T_b(\tau)$, with
65-point CGL quadrature that is exact for these integrands, and the Rusanov flux recomputed
in the test. In test 6, $L_h$ is read off the residual of time-constant states, and the
slab map comes from a dense solve with the exact Jacobian; no nonlinear solver is involved.
In test 3 the $N=4$ mesh pair is $n=2\to4$ slabs: at $n=4\to8$ the $\Pi_N$ error reaches
$3\cdot10^{-16}$ (round-off).

## 5. Files

| File | Content |
|---|---|
| `include/stdg/dg/scalar_slab.hpp` | `ScalarSlab<Law,N>`: residual, tangent, element/coupling blocks, line Jacobian, diagnostics |
| `include/stdg/dg/scalar_law.hpp` | `LinearAdvection`, `Burgers` (flux, speeds, Godunov), concepts |
| `include/stdg/dg/operators.hpp` | traces, element integral, padded values matrix (TODO #34) |
| `include/stdg/dg/slab_system.hpp`, `src/dg/slab_system.cpp` | `SlabComponent`, `SlabState`, `SlabSystem` → `NonlinearProblem` |
| `include/stdg/dg/block_tridiagonal.hpp`, `src/dg/block_tridiagonal.cpp` | (cyclic) block-tridiagonal factorization (line preconditioner) |
| `include/stdg/dg/march.hpp` | `march()`: slab-by-slab driver with statistics and conservation diagnostics |
| `tests/dg/test_dg_*.cpp` | CTest (label `dg`, ≈12 s total); `test_dg_theory`: T1 §9 tests 3, 6, 7 |
| `tests/dg/dg_study.cpp` | the tables above: `dg_study {advection,burgers,compare,iterations,p0,all}` |

## 6. Deviations and limitations

- C10 / T1 Rem. 5.6(i) (branches frozen within a linear solve) holds with the default exact $Jv$,
  not with the DQ option (§2). Troubled-cell switching between Newton solves belongs to L1.
- Burgers acceptance is restricted to pre-shock times (T1 Rem. 5.6(iii)); no limiting,
  no positivity, no shock capturing (D6, later layers). KINSOL line search is the default
  globalization.
- Downwind/slab-end superconvergence ($2N+1$) is asserted only for $N=1,2$ (§4.1).
- Unpreconditioned GMRES with DQ $Jv$ ends with `step_tolerance` (not converged) at CFL 64 for
  $N\ge3$ (§4.4). This is expected and is not tuned away.
- Periodic uniform mesh only; boundary conditions (ghost states in the fluctuations) come with L1.
- The padded values matrix lives in `stdg::dg` until #34 moves it to `stdg::cheb`.
- The cyclic block-tridiagonal elimination pivots inside each diagonal block (LU with
  partial pivoting) but not across blocks. The slab Jacobian is **not** block diagonally
  dominant in general. The multipliers $D_i^{-1}C_i$ can grow, and `BlockTridiagonal::growth()`
  reports $\max_i\max(\|D_i^{-1}C_i\|_\infty,\|D_i^{-1}E_i\|_\infty)$ after every factorization.
  The test checks the normwise backward error against the a priori bound of block LU
  without inter-block pivoting, $\eta\le n\,u\,(1+\text{growth})$ (Higham 2002, Ch. 13);
  observed $\eta/(n u(1+g))\le10^{-3}$. Growth reaches $5\cdot10^5$ for Burgers with Godunov,
  $N=6$, $\nu=5$ (η = $1.4\cdot10^{-12}$), and $7.8\cdot10^5$ in the PR #31 review (Godunov, $\nu=100$).
  As a preconditioner this is harmless. As a direct solver (L1: low Mach, large $\nu$,
  $m>1$) it needs block pivoting or one step of iterative refinement; `growth()` is the
  indicator to monitor. An earlier relative-residual test $\|Tx-b\|/\|b\|\le10^{-12}$ was
  replaced because it is not a backward error.
- **Solver tolerances (PLAN.md D16).** KINSOL runs with its default tolerances only. The
  slab supplies the scaling (`ScalarSlab::scaling`, see §2), so the defaults stop at the
  rounding level of the residual. No tolerance, forcing term or iteration limit is set in
  library code. The studies set only Krylov sizes ($50\times21$ restarts) for the
  unpreconditioned reference.
- The element kernel is scalar and periodic, with one $\nu$ and one global
  `VolumeIntegration`. L1 will write the system kernel anew (per-term representation,
  $B(q)\partial q$, sources, ghost states, $\nu_i$). `SlabSystem`, `BlockTridiagonal` and `march`
  are the reusable parts.
