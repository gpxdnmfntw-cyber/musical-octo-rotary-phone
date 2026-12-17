# Quasi-1D Euler kernels (L1-A)

WP L1-A, issue #38. Header-only kernels in `include/stdg/euler/` (namespace `stdg::euler`) for single-phase quasi-1D Euler on a curved pipe. The slab driver, boundary conditions, network coupling and the positivity-preserving fallback come in later L1 WPs.

## Equations

With arc length $s$, area $A(s)$ and potential $\varphi(s)=-\mathbf g\cdot\mathbf x(s)$ (so $\mathbf g\cdot\mathbf t=-\partial_s\varphi$):

$$
\partial_t q+\partial_s f(q;A)+B(\tilde q)\,\partial_s\tilde q=0,\qquad
q=\begin{pmatrix}A\rho\\A\rho u\\A\rho E\end{pmatrix},\quad
f=\begin{pmatrix}A\rho u\\A(\rho u^2+p)\\Au(\rho E+p)\end{pmatrix},\quad
B\,\partial_s\tilde q=\begin{pmatrix}0\\-p\,\partial_sA+A\rho\,\partial_s\varphi\\A\rho u\,\partial_s\varphi\end{pmatrix},
$$

with $\tilde q=(q,A,\varphi)$ and $\partial_tA=\partial_t\varphi=0$. This is PLAN.md §2 for one phase, with gravity written as a non-conservative product in the stationary variable $\varphi$ instead of a source. Two consequences follow. The path integral stays exact (below). The hydrostatic state is a discrete steady state.

## Variables (and why)

- **Element unknowns:** the conservative $q$, as Chebyshev coefficients `U[c][b][a]` (T1 C2). T1 Prop 3.3 needs conservative unknowns for conservation.
- **Path and dissipation variables:** the primitive set $w=(\rho,u,p;A,\varphi)$. This is T1 C7 / #29 item 2 with $\alpha=1$, plus $\varphi$. Along the linear path the integrands $p\,\Delta A$, $A\rho\,\Delta\varphi$ and $A\rho u\,\Delta\varphi$ are polynomials of degree 1, 2 and 3 in $\sigma$. Simpson's rule is therefore exact (T1 Prop 3.8). Since $p$ is a path variable, no EOS is evaluated along the path. Using $\rho$ rather than $A\rho$ keeps $\partial_\sigma A$ constant.
- **EOS variables:** $(\rho,e)$. They come directly from $q$, and L2 candidate (A) $s(\rho,e)$ uses the same variables. The concept `Eos` requires two functions:
  - `pressure(rho, e)`, returning an `eos_point` with $p$, its first partials $p_\rho,p_e$, its second partials $p_{\rho\rho},p_{\rho e},p_{ee}$, and an **evaluation status** `eos_status::{in_table, extended, invalid}`;
  - the inverse $e(\rho,p)$, used only to build states from primitive data.

  **Derivative order:** the residual needs $p,p_\rho,p_e$. The exact Jacobian also needs the three second partials, through $c^2$, $\kappa$ and $\varepsilon$. In the notation of T3 this is $m_F=2$: second derivatives of $p$, i.e. third derivatives of the potential.

  The thermodynamic factors $c^2=p_\rho+pp_e/\rho^2$, $\kappa=\partial(\rho e)/\partial\rho|_p=e-\rho p_\rho/p_e$ and $\varepsilon=\partial(\rho e)/\partial p|_\rho=\rho/p_e$ are computed by exact algebra.

## Admissibility and status

Every state is converted to primitives **once**, with one EOS evaluation, by `to_primitive`. The flux, the non-conservative term and the fluctuation then reuse that primitive state.

The rule is PLAN.md D19 (ADR 0019). The status is `invalid`, and the values are unspecified, in exactly these cases:
- $A\le0$;
- vacuum or negative density ($A\rho\le0$);
- the EOS reports `invalid` (ideal gas: $e\le0$; stiffened gas: $p+p_\infty\le0$; IF97 surrogate: outside the declared table set, $T\le0$ or $c^2\le0$);
- $c^2\le0$;
- any non-finite input or result.

The sign of $p$ is not tested. Negative pressure is admissible wherever the EOS is valid: a stiffened gas with $-p_\infty<p\le0$, and the IF97 liquid under tension (its table is `in_table` down to $-4$ MPa, T3 D2.5). The sign of $e$ is not tested either; it is a condition of the ideal gas only.

*Implementation status:* `to_primitive` has no test on the sign of $p$ (issue #169; D19, D62): admissibility is the `status` channel alone.

`in_table` and `extended` are both admissible. `extended` states are counted and reported with the slab result; they do not reject a step.

Each kernel returns the worst status it saw: `fluctuation_result::status`, `face_fluctuation_series::status`, and the return value of `element_kernel::volume_term` / `volume_tangent`. On `invalid` the outputs are zero and must not be used. The slab residual maps `invalid` to `CallbackStatus::inadmissible` (#40), which triggers step halving. A NaN or a silently finite garbage value never reaches the solver.

## Fluctuations

$D^\mp=\tfrac12\big(f(q_R)-f(q_L)+\mathcal N\big)\mp\tfrac12 d$. Hence $D^-+D^+=f(q_R)-f(q_L)+\mathcal N$ holds exactly, and $\mathcal N$ is evaluated in closed form by Simpson's rule.

**Dissipation (choice).** The dissipation is Roe-type upwinding (Roe 1981) in primitive variables, linearized at the path midpoint (arithmetic means of $\rho,u,c,\kappa,\varepsilon$):

$$
d=\bar A\,M_c\sum_k|\lambda_k|a_kr_k,\quad \lambda=(u-c,u,u+c),\quad
a_{1,3}=\frac{\Delta p^*\mp z\rho c\,\Delta u}{2c^2},\ a_2=\Delta\rho-\frac{\Delta p^*}{c^2},
$$

with $r_{1,3}=(1,\mp c/\rho,c^2)$, $r_2=(1,0,0)$ and $M_c=\partial(\rho,\rho u,\rho E)/\partial(\rho,u,p)$. This is not a Roe matrix of the augmented system, so upwinding in supersonic flow is approximate. The review measured $|D^-|/|D^+|=9\cdot10^{-6}$ to $1.6\cdot10^{-2}$ for jumps of 1 % to 50 %. Roe-type dissipation fails on the 1-2-3 problem, as expected; that case is for the D6 fallback WP.

1. **Hydrostatic correction** of the pressure jump: $\Delta p^*=\Delta p+\Delta\varphi\int_0^1A\rho\,d\sigma/\bar A$. The discrete hydrostatic jump is specific to the path. For the exact isothermal jump $p_R=p_Le^{-\Delta\varphi/RT}$ the face residual is $O(\Delta\varphi^3)$ with equal areas and $O(\Delta\varphi^2)$ with an area jump (review of #41). With $C^0$ potential traces (below) the correction acts only at intended jumps.
2. **Harten entropy fix**, applied to the acoustic fields only ($\delta=0.1\,\bar c$, $C^1$). The contact speed $|u|$ is not modified, so a stationary contact produces no dissipation. The value $0.1$ is a hand-picked constant; it is listed for D16 review below.
3. **Low-Mach scaling** $z$, opt-in.
   - **Default:** `dissipation::roe`, with $z=1$ (lead ruling on #41, D16).
   - **Opt-in:** `dissipation::roe_lm` uses $z=\min(1,\max(M_{loc},M_{cut}))$ with $M_{loc}=\max(|u_L|/c_L,|u_R|/c_R)$, after Rieper (2011). It deviates from Rieper in two ways: it uses the side-wise maximum instead of the Roe-averaged Mach number, and it has the optional lower bound $M_{cut}$, which Rieper does not. No value of $M_{cut}$ is recommended (D16).
   - **What the fix does:** it removes the $O(1/M)$ momentum dissipation $\rho c\,\Delta u$, giving $\sim\rho|u|\Delta u$ instead. `low_mach_scaling_of_dissipation` measures $|d_{mom}|/M^2=0.49, 0.40, 0.39, 0.39$ for $M=10^{-1}\dots10^{-4}$, against $3, 30, 300, 3000$ for Roe.
   - **Where the problem comes from:** the low-Mach accuracy problem of Roe-type schemes was analysed by Guillard & Viozat (1999) in several dimensions. Dellacherie (2010) locates it in 2D/3D on Cartesian meshes, not in constant-area 1D. In quasi-1D the mechanism is the area variation: Dellacherie, Jung & Omnes (2021) treat the isentropic Euler system with porosity.
   - **Why it is opt-in:** the fix leaves velocity jumps at rest almost undamped, because $z\to0$. This fails acoustically resolved low-Mach flows (Bruel, Delmas, Jung & Perrier 2019; Oßwald et al. 2016). The reviewer's finite-volume cases, re-run for this note (`/tmp/review41/py/t5.py`), give:

| Case | Roe (default) | Roe-LM, $M_{cut}=0$ | Roe-LM, $M_{cut}=0.05$ | Roe-LM, $M_{cut}=0.3$ |
|---|---|---|---|---|
| Velocity sawtooth at rest (ideal gas, 32 cells), amplitude after 20 acoustic crossings, $\epsilon=0.1$ m/s | $8\cdot10^{-19}$ | $0.988$ | $0.135$ | — |
| same, $\epsilon=10^{-3}$ m/s | $8\cdot10^{-19}$ | $0.9999$ | $0.135$ | — |
| Water hammer (stiffened gas, $\pm1$ m/s, $M=6\cdot10^{-4}$, 200 cells), plateau $\max|u|/u_0$ | $3.6\cdot10^{-6}$ | $5.6\cdot10^{-2}$ | $3.8\cdot10^{-4}$ | $2.9\cdot10^{-6}$ |
| Water hammer, total variation of $p/\Delta p_J$ (exact 2) | 2.00 | 2.13 | 2.01 | 2.00 |

   Deriving a cutoff from the discretization (e.g. the acoustic CFL of the time-DG slab) is left to the L1-V gate WP, where the sawtooth, water hammer and Mach $10^{-3}$ accuracy are gate cases. $M_{cut}>M$ reintroduces a momentum dissipation $\rho cM_{cut}\Delta u$.

4. **Form-loss correction** (WP-FRIC, [friction.md](friction.md)): with `fluctuation_options::form_loss` $=K$ the face adds $\hat F=\tfrac K2\bar A\bar\rho\bar u|\bar u|$ to the momentum component of $D^-+D^+$ (split equally) and $\hat F/\bar A$ to $\Delta p^*$, so the pressure jump that balances the loss is a stationary wave, like the hydrostatic jump. $K=0$ is the default and changes nothing.

**Rusanov** is available as `dissipation::rusanov`, with $d=\bar A s M_c\,\Delta w^*$. It is robust and intended as the basis for the low-order fallback.

**Jacobian kinks.** Branches are differentiated on the active branch (C10). The residual is only $C^0$ at three places: $M_{loc}=1$, $M_{loc}=M_{cut}$ (roe_lm only), and $|u_L|/c_L=|u_R|/c_R$. At a stationary contact ($\bar u=0$, $\Delta\rho\ne0$), which is exactly the advertised well-balanced state, the frozen derivative of $|\bar u|\Delta\rho$ is $0$ while the one-sided derivatives are $\pm\tfrac12\Delta\rho$.

## Well-balancing

**Proposition (faces).** Let $u_L=u_R=0$ and $\bar A\Delta p+\Delta\varphi\int_0^1A\rho\,d\sigma=0$ (so $\Delta p=0$ when $\Delta\varphi=0$). Let the jumps in $A$ and $\rho$ be arbitrary. Then the Roe-type fluctuations satisfy $D^-=D^+=0$.

*Proof.* Mass: $\Delta f_1=0$ and $\mathcal N_1=0$. Momentum: $A_Rp_R-A_Lp_L-\tfrac12(p_L+p_R)\Delta A=\bar A\Delta p$. With $\mathcal N_2=-\bar p\Delta A+\Delta\varphi\int A\rho$, the central part is $\bar A\Delta p+\Delta\varphi\int A\rho=0$. Energy: $u\equiv0$ on the path, so $\Delta f_3=\mathcal N_3=0$. Dissipation: $\Delta u=0$ and $\Delta p^*=0$ give $a_1=a_3=0$. The remaining wave strength $a_2=\Delta\rho$ is multiplied by $|\lambda_2|=|\bar u|=0$. $\square$

Rusanov is well-balanced in the same sense only for $\Delta\rho=0$, which is the case for a single fluid at an area jump.

**Geometry requirement.** The potential traces must be $C^0$: the geometry layer interpolates $\varphi$ at the element ends rather than projecting it, so $\Delta\varphi=0$ on a continuous centerline. With $\Delta\varphi\ne0$, $A\rho E$ is still balanced by $\mathcal N_3$. However, $A\rho(E+\varphi)$ then has a face defect $\Delta\varphi\,(\int A\rho u\,d\sigma-\hat F_{mass})$: the review measured $4\cdot10^{-2}$ for $\Delta\varphi=10^{-2}$.

**Proposition (elements).** Let $u\equiv0$ and let $A,\rho,p,\varphi$ be polynomials with $q\in P_N$, $\partial_\xi p=-\rho\,\partial_\xi\varphi$, and $Ap$, $p\,\partial_\xi A$, $A\rho\,\partial_\xi\varphi$ of degree $\le M$. Then $V=\Pi_N[\partial_\xi\mathcal I_M(Ap)-\mathcal I_M(p\partial_\xi A)+\mathcal I_M(A\rho\partial_\xi\varphi)]=\Pi_N[A(\partial_\xi p+\rho\partial_\xi\varphi)]=0$.

*Proof.* $\mathcal I_M$ is exact for polynomials of degree at most $M$. The mass and energy rows vanish because $u=0$. $\square$

**Degree condition.** For constant density, $q_3\propto A(p_0-\rho_0\varphi)$, so $q\in P_N$ requires $\deg A+\deg\varphi\le N$. This always holds for constant $A$ per element. Beyond it the state must be projected and the balance holds only up to the projection error. `volume_term_balance_beyond_degree_condition` measures this with $N=4$, $\varphi\in P_3$, $A\in P_2$: $\max|V_{mom}|/\max|A\rho\partial_\xi\varphi|=6.7\cdot10^{-2}$, for ideal gas, i.e. independent of the EOS. The review found $10^{-2}$–$10^{-3}$ for other combinations, including a projected bend.

Examples:

- Constant density on a curved pipe, with $p=p_0-\rho_0\varphi$, $\varphi\in P_3$ and $A\in P_1$, for ideal and stiffened gas.
- Stratified density in an inclined pipe.
- The combination of both cases with area jumps and stationary density jumps across faces, which gives a vanishing lifted element operator.

For a general EOS ($q_3=A\rho e(\rho,p)$ not polynomial) the hydrostatic state is not exactly representable either. In both cases, element-interior well-balancing holds only up to the projection error. This is open item 1 below.

## Element kernels

`element_kernel<N, Mx = 2N+1, Mt = 2N+1>` is one consistent discretization. Its volume term and its face fluctuations use the same $\tau$-grid, so T1 hypothesis (H) cannot be broken by mismatched arguments. The polynomial operations use the typed coefficient/nodal API `stdg::cheb::typed` (#39): `to_nodes`, `from_nodes`, `project`, `derivative`.

- `volume_term` computes $V=\Pi_N[\partial_\xi\mathcal I_Mf+\mathcal I_M(B\partial_\xi\tilde q)]$ on the padded tensor CGL grid. It applies the derivative to the **unprojected** interpolant and $\Pi_N$ last (T1 C5/C8, review finding B1). The gravity terms are products of unknowns and a geometry derivative, of degree $\le 2N-1\le M$, so for them this is exact-product-then-$\Pi_N$. The rational terms are padded interpolation followed by $\Pi_N$. There is one EOS evaluation per node. The function returns the worst status.
- `volume_tangent` computes the exact directional derivative, for KINSOL $Jv$ and element-block assembly.
- `face_fluctuations` evaluates $D^\mp$ pointwise at the $M_t+1$ CGL $\tau$-nodes, then applies DCT-I and $\Pi_N$, and returns the status.
- `xi_trace`, `face_geometry`, `lift_right_face` ($+\ell^+\otimes D^-$) and `lift_left_face` ($+\ell^-\otimes D^+$) are helpers for the slab driver.

## Solver scaling magnitudes (D17)

`magnitude(eos, q, A)` returns U = Aρ(1, c, c²) for (Aρ, Aρu, AρE): the magnitudes of the
acoustic eigenvector, nonzero at rest. `element_magnitude<N>(eos, U, geo, out)` takes the maximum
over the (N+1)² CGL nodes per field and writes it to every coefficient of that field (scales per
element and field). `pointwise_operation_count` (64, the measured margin is about 100, issue #76)
and `element_kernel<N, Mx, Mt>::operation_count` are the declared operation counts n of the
rounding bound γ_n. They feed `stdg/solver/scaling.hpp` (PLAN.md D17, ADR 0017); test
`test_euler_magnitude`.

## Jacobians

Each kernel is written once, templated on the scalar type. `dual<n>` (forward mode) propagates exact derivatives through the rational algebra. The EOS contributes its analytic partials through `chain2`, and IF97 surrogates will supply exact coefficient derivatives the same way. Branches ($|\cdot|$, min, max, Harten) are differentiated on the active branch, as T1 C10 requires.

- `flux_jacobian` and `nonconservative_jacobian` are $3\times3$.
- `dual` also provides `log`, `exp` and `pow` (real exponent), used by the friction factor.
- `fluctuation_jacobian` returns $\partial D^\mp/\partial q_{L,R}$, used for the face couplings of the line-solve preconditioner.

All of these are checked against fourth-order finite differences.

## References

- G. Dal Maso, P.G. LeFloch, F. Murat, J. Math. Pures Appl. 74 (1995) 483–548.
- C. Parés, SIAM J. Numer. Anal. 44 (2006) 300–321.
- P.L. Roe, J. Comput. Phys. 43 (1981) 357–372.
- F. Rieper, J. Comput. Phys. 230 (2011) 5263–5287.
- H. Guillard, C. Viozat, Comput. Fluids 28 (1999) 63–86.
- S. Dellacherie, J. Comput. Phys. 229 (2010) 978–1016.
- S. Dellacherie, J. Jung, P. Omnes, ESAIM: M2AN 55 (2021) 1199–1237.
- P. Bruel, S. Delmas, J. Jung, V. Perrier, J. Comput. Phys. 378 (2019) 723–759.
- K. Oßwald, A. Siegmund, P. Birken, V. Hannemann, A. Meister, Int. J. Numer. Meth. Fluids 81 (2016) 71–86.
- A. Harten, J. Comput. Phys. 49 (1983) 357–393.
- O. Le Métayer, J. Massoni, R. Saurel, Int. J. Therm. Sci. 43 (2004) 265–276.

## Open items

1. **Element-interior well-balancing** fails for any element with variable area on a non-straight centerline beyond $\deg A+\deg\varphi\le N$, and for any non-polynomial EOS. A candidate fix is reconstruction in equilibrium variables, to be benchmarked with L1-V and L2.
2. **Moving equilibria** across area jumps ($u\neq0$) are not preserved exactly.
3. **Resonance** $u\approx\pm c$ at area jumps (T1 §10 item 5).
4. **Low-Mach dissipation:** a discretization-derived cutoff or another all-speed scaling to replace the opt-in `roe_lm`. This is decided by the L1-V gate cases above.
5. **$C^1$ blends** for `min(1, ·)` / `max(·, M_cut)` and the Rusanov speed, as for Harten, to remove the Jacobian jumps.
6. **D16:** the Harten width $\delta=0.1\bar c$ is a hand-picked constant; to be derived or justified.
7. **Sign of $p_e$ (D19, #65):** $\kappa=e-\rho p_\rho/p_e$ and $\varepsilon=\rho/p_e$ are singular where $p_e=0$. For water this is the density maximum, inside the IF97 liquid table ($(\partial p/\partial T)_\rho<0$ at 275 K, 0.1 MPa). The kernels report `invalid` only when the quotient is not finite.
8. **EOS interface for L2:** temperature/entropy outputs (needed for heat transfer and $(p,T)$/$(p,h)$ boundary data) and batched evaluation over spans. To be agreed on #51.
