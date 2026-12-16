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
- **Mesh.** Non-uniform, periodic (boundary conditions belong to L1-C). Geometry comes from
  `geom::map_to_mesh`. `pipe_fields<N>(mesh, area, g)` interpolates $A$ and $\varphi=-\mathbf g\cdot\mathbf x$
  at the CGL nodes of each element. CGL contains the endpoints, so continuous data stay continuous, and
  piecewise $A$ gives genuine face jumps.

**Gravity** is the L1-A non-conservative product in $\varphi$, not a source. This choice keeps the DLM
path integral exact and makes hydrostatic states discretely steady. The slab still supports genuine
sources through `has_source`; the toy law below uses that path.

## 2. Interfaces

- `SystemLaw` concept (`include/stdg/dg/system_law.hpp`): compile-time `m`, `n_aux`, `ncp_uses_dq` and
  `has_source`, plus pointwise `flux`, `nonconservative(q, dq, a, da)`, `fluctuations(qL, qR, aL, aR)`,
  optional `source`, `max_speed`, and their exact Jacobians.
- `EulerLaw<Eos>` (`include/stdg/dg/euler_law.hpp`): forwards to the L1-A kernels (flux, NCP, DLM
  fluctuations with Roe-LM/Roe/Rusanov dissipation, dual-number Jacobians). It adds no physics.
- `FaceCondition<m, n_aux>` and `SystemSlab::set_face_condition(j, cond)`: replace the law's fluctuations
  at selected faces. This is the hook for routing true area jumps through a junction or volume-node
  condition (T6, PR #59) instead of the face path integral.
- `SystemSlab<Law, N, Mx, Mt>` (`include/stdg/dg/system_slab.hpp`) is a `SlabComponent`. It provides
  `residual`, exact `tangent` ($Jv$), `element_jacobian`, `element_coupling` (±1),
  `line_jacobian` and `block_jacobian`, and works with `march()`. Diagnostics: `totals`,
  `residual_totals`, `face_flux_integrals` and `l2_error`.

**Tangent.** One linearization per call: $\partial f/\partial q$, $\partial(B\cdot)/\partial q$,
$\partial(B\cdot)/\partial(\partial q)$ and $\partial S/\partial q$ on the grid, and the four fluctuation
Jacobians at the face nodes. $Jv$, the element blocks ($m(N+1)^2$ columns) and the coupling blocks are
the same linear pipeline applied to that linearization. Everything is analytic: no difference
quotients and no step sizes. Branches are frozen within a linear solve (C10).

## 3. Verification (`tests/dg/test_dg_system_*.cpp`, label `dg`)

KINSOL runs with its default stopping tolerance and forcing term (D16, `fnorm_tol = 0`, `eta = 0`),
exact $Jv$, and the line preconditioner unless stated otherwise.

| Test | Result |
|---|---|
| Toy-law pointwise Jacobians vs complex step ($h=10^{-30}$) | $4.4\cdot10^{-16}$ |
| Slab tangent vs 4th-order central differences: Euler (Roe-LM, Rusanov; variable $A$, $\varphi$; non-uniform mesh; $N=3$), toy NCP with $\partial q$-dependent $B$ and source ($N=1,4$) | rel. $\le 3\cdot10^{-12}$ |
| Element and coupling blocks vs tangent columns; line Jacobian vs $Jv$; coupling factors through the neighbour trace | $\le 4\cdot10^{-16}$ |
| Slab volume term vs L1-A `euler::volume_term` (stiffened gas, $N=4$) | $3\cdot10^{-15}$ rel. |
| Face-condition hook: residual changes only in the two adjacent elements, linearization exact | yes; FD $3\cdot10^{-13}$ |
| Conservation, constant $A$ and $\varphi$: $\Delta$totals $=\sum\frac{\Delta s}{2}\iint\mathcal R$ at a random state, all 3 components | $1\cdot10^{-15}$ rel. ($\Delta$totals $3\cdot10^{-2}$) |
| Element balance from both face sides (H) | $3\cdot10^{-16}$ |
| March, 6 slabs: identity per slab; drift $=$ accumulated residual means | $6\cdot10^{-16}$; drift $\le7\cdot10^{-16}$ |
| Variable smooth $A$: mass and energy defects / momentum ($p\,\partial_sA$ source) | $4\cdot10^{-16}$, $6\cdot10^{-16}$ / $7\cdot10^{-4}$ |
| Toy NCP ($c^TB=c^TS=0$, T1 test 12): $a+b$ / $a$ defects | $8\cdot10^{-17}$ / $1\cdot10^{-2}$ |
| Well-balanced, closed circular loop in a vertical plane (geom fit, 12 elements), $\max|\varphi|=0.98$, piecewise-constant $A$ with jumps at every face, $\rho=1$, $p=5-\varphi_h$: $\lVert\mathcal R\rVert_\infty$ at rest; $A\rho u$ after 4 slabs with $\Delta t=1$ | $6\cdot10^{-14}$; $0$ |
| Well-balanced smooth $A\in P_4$, no gravity | $1.6\cdot10^{-14}$ |
| Density wave $\rho=1+0.2\sin2\pi(s-t)$, $u=p=1$ (exact), CFL 0.5, $L^2(\rho)$ order | $N=1$: 1.99, $N=2$: 2.99, $N=3$: 3.98 |
| Linear acoustics ($u_0=0.5$, $c=1$), CFL 0.5, $L^2$ order | 2.21, 3.05, 3.99 |
| Acoustics, slab-end order vs a fine-$\Delta t$ reference on a fixed mesh (T1 Prop 7.2) | $N=1$: 3.01, $N=2$: 5.04, $N=3$: 6.88 |
| Acoustics, Krylov/Newton, block-Jacobi vs line ($K=32$, $N=2$), CFL 1 / 12 | 2.3 / 15.1 vs 1.0 / 1.0 |

Notes:
- The slab-end order needs $\Delta t\,|\lambda(L_h)|$ to be small. At acoustic CFL 1.5–3 on $K=8$ the
  measured orders are 2.4 / 3.6, pre-asymptotic because of unresolved modes of $L_h$. The asserted pairs
  are CFL 0.2→0.1 ($N=1$) and 0.4→0.2 ($N=2,3$).
- With the KINSOL default tolerance ($\approx6\cdot10^{-6}$), the density-wave and acoustics solves still end
  at $\lVert F\rVert\approx10^{-15}$: exact Newton converges in one step, and the line preconditioner is
  an exact solve.

## 4. Limitations and open points

- Periodic meshes only. Boundary ghost states and networks come with L1-C, using the same face path:
  a `FaceCondition` or a ghost trace.
- Area jumps *under flow* are not tested as reference behaviour, pending the T6 review (#59). The face
  treatment is pluggable (`FaceCondition`). The only area-jump test is at rest, where the L1-A
  fluctuations are exactly well-balanced.
- Smooth $A$ together with gravity: $A\,p$ has degree $2N$, so the hydrostatic state is not in $V_N$ and
  is preserved only to truncation error (not asserted).
- `VolLin` stores $3(M+1)^2$ $m\times m$ matrices per element. For BN ($m=13$, $N=6$) that is about
  0.8 MB per element linearization, allocated per call. Caching it per Newton step is a later
  optimization.
- The L0-D `MarchOptions` defaults (`fnorm_tol = 1e-12`, `eta = 1e-4`) are fixed in #31 (D16). The
  tests here set the KINSOL defaults explicitly until then.
