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
- **EOS variables:** $(\rho,e)$. They come directly from $q$, and L2 candidate (A) $s(\rho,e)$ uses the same variables. The concept `Eos` requires $p(\rho,e)$ with first and second partials (`eos_point`) and the inverse $e(\rho,p)$. The inverse is only used to build states from primitive data. The thermodynamic factors $c^2=p_\rho+pp_e/\rho^2$, $\kappa=\partial(\rho e)/\partial\rho|_p=e-\rho p_\rho/p_e$ and $\varepsilon=\partial(\rho e)/\partial p|_\rho=\rho/p_e$ are computed from these partials by exact algebra.

## Fluctuations

$D^\mp=\tfrac12\big(f(q_R)-f(q_L)+\mathcal N\big)\mp\tfrac12 d$. Hence $D^-+D^+=f(q_R)-f(q_L)+\mathcal N$ holds exactly, and $\mathcal N$ is evaluated in closed form by Simpson's rule.

**Dissipation (choice).** The dissipation is Roe-type upwinding in primitive variables, linearized at the path midpoint (arithmetic means of $\rho,u,c,\kappa,\varepsilon$):

$$
d=\bar A\,M_c\sum_k|\lambda_k|a_kr_k,\quad \lambda=(u-c,u,u+c),\quad
a_{1,3}=\frac{\Delta p^*\mp z\rho c\,\Delta u}{2c^2},\ a_2=\Delta\rho-\frac{\Delta p^*}{c^2},
$$

with $r_{1,3}=(1,\mp c/\rho,c^2)$, $r_2=(1,0,0)$ and $M_c=\partial(\rho,\rho u,\rho E)/\partial(\rho,u,p)$. Three modifications are made:

1. **Low-Mach fix** (Rieper 2011): $z=\min(1,\max(M_{loc},M_{cut}))$. Plain Roe dissipation adds $\rho c\,\Delta u$ to the momentum equation. Relative to the $O(M^2)$ pressure variations of the incompressible limit this is $O(1/M)$, and it produces $O(M)$ pressure fluctuations (Guillard & Viozat 1999; Dellacherie 2010). With the fix the momentum dissipation is $\sim\rho|u|\Delta u$, which is consistent with $p=p_0+O(M^2)$. `low_mach_scaling_of_dissipation` measures $|d_{mom}|/M^2$ as $0.49, 0.40, 0.39, 0.39$ for $M=10^{-1}\dots10^{-4}$, against $3, 30, 300, 3000$ for plain Roe. Within a slab the pressure dissipation $\sim c\,\Delta p^*$ is unchanged and remains $O(M^2)$.
2. **Hydrostatic correction** of the pressure jump: $\Delta p^*=\Delta p+\Delta\varphi\int_0^1A\rho\,d\sigma/\bar A$.
3. **Harten entropy fix**, applied to the acoustic fields only ($\delta=0.1\,\bar c$, $C^1$). The contact speed $|u|$ is not modified.

**Rusanov** is available as `dissipation::rusanov`, with $d=\bar A s M_c\,\Delta w^*$. It is robust and intended as the basis for the low-order fallback.

## Well-balancing

**Proposition (faces).** Let $u_L=u_R=0$ and $\bar A\Delta p+\Delta\varphi\int_0^1A\rho\,d\sigma=0$ (so $\Delta p=0$ when $\Delta\varphi=0$). Let the jumps in $A$ and $\rho$ be arbitrary. Then the Roe-type fluctuations satisfy $D^-=D^+=0$.

*Proof.* Mass: $\Delta f_1=0$ and $\mathcal N_1=0$. Momentum: $A_Rp_R-A_Lp_L-\tfrac12(p_L+p_R)\Delta A=\bar A\Delta p$. With $\mathcal N_2=-\bar p\Delta A+\Delta\varphi\int A\rho$, the central part is $\bar A\Delta p+\Delta\varphi\int A\rho=0$. Energy: $u\equiv0$ on the path, so $\Delta f_3=\mathcal N_3=0$. Dissipation: $\Delta u=0$ and $\Delta p^*=0$ give $a_1=a_3=0$. The remaining wave strength $a_2=\Delta\rho$ is multiplied by $|\lambda_2|=|\bar u|=0$. $\square$

Rusanov is well-balanced in the same sense only for $\Delta\rho=0$, which is the case for a single fluid at an area jump.

**Proposition (elements).** Let $u\equiv0$ and let $A,\rho,p,\varphi$ be polynomials with $q\in P_N$, $\partial_\xi p=-\rho\,\partial_\xi\varphi$, and $Ap$, $p\,\partial_\xi A$, $A\rho\,\partial_\xi\varphi$ of degree $\le M$. Then $V=\Pi_N[\partial_\xi\mathcal I_M(Ap)-\mathcal I_M(p\partial_\xi A)+\mathcal I_M(A\rho\partial_\xi\varphi)]=\Pi_N[A(\partial_\xi p+\rho\partial_\xi\varphi)]=0$.

*Proof.* $\mathcal I_M$ is exact for polynomials of degree at most $M$. The mass and energy rows vanish because $u=0$. $\square$

Examples:

- Constant density on a curved pipe, with $p=p_0-\rho_0\varphi$, $\varphi\in P_3$ and $A\in P_1$, for ideal and stiffened gas.
- Stratified density in an inclined pipe.
- The combination of both cases with area jumps and stationary density jumps across faces, which gives a vanishing lifted element operator.

For a general EOS ($q_2=A\rho e(\rho,p)$ not polynomial) the hydrostatic state is not exactly representable. Element-interior well-balancing then holds only up to the projection error. This is an open item below.

## Element kernels

- `volume_term<N,Mx,Mt>` computes $V=\Pi_N[\partial_\xi\mathcal I_Mf+\mathcal I_M(B\partial_\xi\tilde q)]$ on the padded tensor CGL grid ($M=2N+1$ by default). It applies the derivative to the **unprojected** interpolant and $\Pi_N$ last (T1 C5/C8, review finding B1). The gravity terms are products of unknowns and a geometry derivative, of degree $\le 2N-1\le M$, so for them this is exact-product-then-$\Pi_N$. The rational terms are padded interpolation followed by $\Pi_N$.
- `volume_tangent` computes the exact directional derivative, for KINSOL $Jv$ and element-block assembly.
- `face_fluctuations<N,Mt>` evaluates $D^\mp$ pointwise at the $M_t+1$ CGL $\tau$-nodes, then applies DCT-I and $\Pi_N$. The planes $\xi=\pm1$ are CGL lines of the padded grid, so the flux traces inside $D^\mp$ have the same representation as the volume flux (T1 (H)). This gives the element balance; see `spatial_operator_conserves_mass_and_energy`.
- `xi_trace`, `face_geometry`, `lift_right_face` ($+\ell^+\otimes D^-$) and `lift_left_face` ($+\ell^-\otimes D^+$) are helpers for the slab driver.

## Jacobians

Each kernel is written once, templated on the scalar type. `dual<n>` (forward mode) propagates exact derivatives through the rational algebra. The EOS contributes its analytic partials through `chain2`, and IF97 surrogates will supply exact coefficient derivatives the same way. Branches ($|\cdot|$, min, max, Harten) are differentiated on the active branch, as T1 C10 requires.

- `flux_jacobian` and `nonconservative_jacobian` are $3\times3$.
- `fluctuation_jacobian` returns $\partial D^\mp/\partial q_{L,R}$, used for the face couplings of the line-solve preconditioner.

All of these are checked against fourth-order finite differences.

## References

- G. Dal Maso, P.G. LeFloch, F. Murat, J. Math. Pures Appl. 74 (1995) 483–548.
- C. Parés, SIAM J. Numer. Anal. 44 (2006) 300–321.
- F. Rieper, J. Comput. Phys. 230 (2011) 5263–5287.
- H. Guillard, C. Viozat, Comput. Fluids 28 (1999) 63–86.
- S. Dellacherie, J. Comput. Phys. 229 (2010) 978–1016.
- A. Harten, J. Comput. Phys. 49 (1983) 357–393.
- O. Le Métayer, J. Massoni, R. Saurel, Int. J. Therm. Sci. 43 (2004) 265–276.

## Open items

1. Element-interior well-balancing for a non-polynomial EOS, for example by reconstruction in equilibrium variables. This is to be benchmarked with IF97 surrogates (L2).
2. Moving equilibria across area jumps, i.e. steady flow with $u\neq0$. These are not preserved exactly, because the dissipation sees the Bernoulli jumps.
3. The resonance $u\approx\pm c$ at area jumps (T1 §10 item 5). The Roe-type linearization is not a Roe matrix of the augmented system.
4. Choosing $M_{cut}>0$ against checkerboard modes at very low Mach. This is to be measured with the slab driver (L1 gate: Mach $10^{-3}$).
