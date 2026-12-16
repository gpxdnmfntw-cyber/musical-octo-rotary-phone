# T5. Radial conduction in Chebyshev DG: regularity at $r=0$, multi-layer interfaces, conjugate coupling

Status: draft for adversarial review. Spec: issue #10; plan: `PLAN.md` D8, §3b; notation: T1 (issue #6) and the Chebyshev algebra contract (issue #1).
Checks: `docs/theory/checks/t5_*.py` (all scripts print PASS/FAIL and exit non-zero on failure; `t5_run_all.py` runs them).
Labels: **Definition**, **Proposition** (proved here), **Proposition (cited)**, **Conjecture**, **Remark**. Bibliographic data of every reference were checked (books are cited without chapter or theorem numbers where these could not be confirmed); no unchecked citation is used.

## 0. Summary of decisions

1. Unknown in the wall: volumetric enthalpy $H(r,t)$ with $T=\Theta(H)$ (monotone, evaluated at collocation nodes); this makes total enthalpy exactly conserved in the fully discrete scheme (Prop. 7.2), whereas the temperature-unknown form with collocated $\rho c_p(T)$ is not (§7).
2. Every element, in every layer, is discretized with the same kernel: $C\,\partial_t u=\partial_x(a\,\partial_x u)+f$ on $x\in[x_a,x_b]$, Chebyshev trial functions, unweighted $L^2$ Galerkin (equivalent to Legendre test), exact products (Defn. 2.1). The geometry enters only through $(x,C,a,f)$.
3. **Recommended $r=0$ treatment (E):** the layer touching the axis has as its first element the even-parity basis $T_{2k}(r/R_1)=T_k(2r^2/R_1^2-1)$, i.e. a Chebyshev expansion in $s=r^2$, with the Galerkin form in $s$ (unweighted measure $ds$, no $1/r$, no condition at the axis, single face at $s=R_1^2$ with the unweighted lifting $\ell^+$ of T1, SIP constant $\mu_E=2kN(N+1)$). The evidence is moderate and stated as measured (§4): at equal degrees of freedom the Dirichlet eigenvalues are $10^4\times$ more accurate at 12 dofs and $10^{-8}$ needs 12 dofs instead of 15 (20% fewer; E at 12 dofs has degree 24 in $r$, P at 15 dofs degree 15), the mass matrix in the Chebyshev basis is $\sim400\times$ better conditioned at $N=32$, and the slab operator is better conditioned at equal accuracy. It is *not* better in the SIP/lifting constants at the common face (E is $2\times$ larger at equal $N$) and its spectral radius is $1.4$–$2.2\times$ larger at equal $N$. The plain map P with weighted Galerkin is a correct fallback. Off-axis layers use $x=r$ with the weight $r$ absorbed in $C,a$.
4. Faces: SIP between same-physics elements (penalty $\sigma_f=(\mu_L+\mu_R)/2$ proved sufficient, Prop. 5.1, and sharp on the tested grid; the weight is the *interpolant* $k_h$, with a positivity safeguard, §5.2); resistive (gap) faces use the physical flux $\hat\Phi=-H[T]$ and need no penalty; perfect contact between different materials uses SIP.
5. Coupling: wetted-surface heat flux enters the wall residual as a weakly imposed flux; wall DOFs stay in the monolithic KINSOL vector. The wall couples to the fluid through the surface traces only (rank $\le N_t+1$ per surface, Prop. 9.2, all Jacobian blocks verified against finite differences). Physics-split block-Jacobi has measured factors $\to1$ for large Biot or large $h\Delta t/\max(C_f,C_w)$ (Prop. 9.3); the station block (fluid + wall(s)) is factored together via the wall Schur complement.

## 1. Model

**Definition 1.1 (heat structure).** At each centerline station a heat structure occupies $r\in[r_{\rm in},r_{\rm out}]$, partitioned into layers $\ell=1..L$, $[\rho_\ell,\rho_{\ell+1}]$. In layer $\ell$,
$$\rho c_p(T)\,\partial_t T=\frac1r\partial_r\big(r\,k(T)\,\partial_rT\big)+q'''(r,t),\qquad e(T)=\int_{T_{\rm ref}}^T\rho c_p\,d\tau,\quad H=e(T)\ \ (\text{volumetric enthalpy}),$$
with $\rho c_p,k$ positive, smooth and layer dependent. Define the **heat flux per radian** $\Phi:=r\,k\,\partial_rT$; the heat flow per unit length in $+r$ direction through radius $r$ is $-2\pi\Phi$, and the heat flux density is $q''=-k\partial_rT=-\Phi/r$.

Geometries (all in the same discretization):
- G1 solid rod: $r_{\rm in}=0$, fluid outside ($r_{\rm out}$ wetted);
- G2 pipe wall, fluid inside: $r_{\rm in}>0$ wetted, $r_{\rm out}$ adiabatic or ambient (Robin);
- G3 tube with fluid outside; G4 double-sided wall (two fluids, e.g. SG tube): both surfaces wetted;
- G5 annulus: the fluid channel is bounded by a rod surface (G1) and a pipe inner surface (G2), two *separate* heat structures feeding one fluid with wetted perimeters $2\pi r_{\rm rod}$, $2\pi r_{\rm pipe}$.

**Interfaces** between layers $\ell,\ell+1$ at $r_-=\rho_{\ell+1}^-$, $r_+=\rho_{\ell+1}^+$ ($r_+>r_-$ allowed, thin gap not meshed):
- *contact*: $T$ and $\Phi$ continuous ($r_-=r_+$);
- *gap conductance* $H_g>0$ (per radian): $\Phi_-=\Phi_+=-H_g(T_--T_+)$. For a gas annulus $H_g=k_g/\ln(r_+/r_-)$; for a film coefficient $h_g$ referenced to $r_-$, $H_g=r_-h_g$. $H_g$ may depend on $T_\pm$ through closures.

**Surfaces.** At a wetted surface $s$ the outward-normal heat flux density is $q''_s=\sum_{\kappa}q''_{s\kappa}(T_s,U)$ (sum over fluid phases/closures, from T2/closure chapters); the flux per radian entering the weak form is $\hat\Phi_{\rm out}=-r_{\rm out}\,q''_{\rm out}$ at an outer surface and $\hat\Phi_{\rm in}=+r_{\rm in}\,q''_{\rm in}$ at an inner surface. Robin data: $q''=h(T-T_f)$.

**Remark 1.2.** Axial conduction is not modelled (D8). Fuel-rod gap closure, contact conductance and cracking models enter only as $H_g(T_\pm,\dots)$; none is assumed here.

## 2. Unified element form and the axis element

**Definition 2.1 (element kernel).** On an element with coordinate $x\in[x_a,x_b]$, $h=(x_b-x_a)/2$, $x=x_m+h\xi$, $\xi\in[-1,1]$, trial and test space $P_N$ in $\xi$ (Chebyshev basis $T_0..T_N$), the Galerkin form of $C\,\partial_tu=\partial_x(a\,\partial_xu)+f$ is
$$\int_e C\,\partial_tu\,v\,dx+\int_e a\,\partial_xu\,\partial_xv\,dx-\big[\hat\Phi v\big]_{x_a}^{x_b}=\int_e fv\,dx\qquad\forall v\in P_N .$$
Chebyshev trial/Legendre test and Chebyshev test give the same method (same trial and test space), so the Legendre-test machinery of T1 and the contract of issue #1 apply unchanged; weights that are polynomials of degree $\le1$ in $\xi$ ($r$ itself) are applied exactly with the $\xi$-multiplication of the contract (item 3), nonpolynomial $k(T)$ by collocation (§7).

| form | $x$ | $C$ | $a$ | $f$ | used for |
|---|---|---|---|---|---|
| r-form | $r\in[r_a,r_b]$, $r_a>0$ | $r\,\rho c_p$ | $r\,k$ | $r\,q'''$ | all off-axis elements |
| s-form | $s=r^2\in[0,R_1^2]$ | $\tfrac12\rho c_p$ | $2s\,k$ | $\tfrac12 q'''$ | axis element (E) |
| P-form | $r\in[0,R_1]$ | $r\rho c_p$ | $rk$ | $rq'''$ | axis element, plain map (P) |

In both forms the flux $a\,\partial_xu$ equals $\Phi=rk\,\partial_rT$ (for the s-form: $2sk\,\partial_sT=rk\,\partial_rT$ because $\partial_r=2r\partial_s$), so interface and surface conditions are written once, in terms of $\Phi$.

*Derivation of the s-form.* With $s=r^2$, $ds=2r\,dr$: $\int F\,r\,dr=\tfrac12\int F\,ds$ and $r\,k\,T_rv_r\,dr=2sk\,T_sv_s\,ds$. Hence the $r$-weighted form $\int(\rho c_p T_t v-\dots)r\,dr$ becomes the form above with unweighted measure $ds$. $\square$

**Proposition 2.2 (even-parity basis $\equiv$ Chebyshev in $s$; proved).** With $\eta=2s/R_1^2-1=2(r/R_1)^2-1$,
$$T_k(\eta)=T_{2k}(r/R_1),\qquad k\ge0,$$
so $\mathrm{span}\{T_k(\eta)\}_{k\le M}$ is exactly the space of even polynomials of degree $\le2M$ in $r$.
*Proof.* With $r/R_1=\cos\theta$, $\eta=2\cos^2\theta-1=\cos2\theta$ and $T_k(\cos2\theta)=\cos2k\theta=T_{2k}(\cos\theta)$. $\square$ (Checked symbolically for $k\le8$ in `t5_axis.py`.)

Consequently the "even-parity expansion on $[-R,R]$" and "Chebyshev in $s=r^2$" are one function space. The collocation points $s_j=\tfrac{R_1^2}{2}(1+\cos\frac{\pi j}N)$ are $r_j=R_1\cos\frac{\pi j}{2N}$, $j=0..N$: the non-negative half of the Chebyshev–Lobatto grid of degree $2N$.

**Proposition 2.3 (natural regularity at the axis; proved).** For any $v\in P_N$ and bounded $\hat\Phi$, the boundary term in Defn. 2.1 vanishes at the axis in the s-form and in the P-form, because $a(x_a)=0$ there ($a=2sk$ or $rk$). Hence no boundary or symmetry condition at $r=0$ is imposed or needed, and the axis contributes no face (no lifting, no penalty). In the strong form $T_r(0)=0$ is then a consequence of boundedness of the solution (natural condition), not an imposed one. $\square$

**Proposition 2.4 (smoothness in $s$).** If the physical temperature field is a real-analytic function of $(x,y)$ near the rod axis, then $T(r,t)=G(r^2,t)$ with $G$ analytic in $s$ on $[0,R_1^2]$. *Proof.* Rotational symmetry makes $g(r)=T(r,\cdot)$ even and analytic; the power series $\sum a_nr^{2n}$ defines $G(s)=\sum a_ns^n$ with radius of convergence $\rho^2$; for $s>0$, $G(s)=g(\sqrt s)$ is analytic as a composition. $\square$ For $C^\infty$ data the corresponding statement is Whitney's theorem on even functions (H. Whitney, *Differentiable even functions*, Duke Math. J. 10 (1943) 159–160). By Bernstein-ellipse arguments (Trefethen, *Approximation Theory and Approximation Practice*, SIAM 2013, Ch. 8, "Convergence for analytic functions") Chebyshev interpolation/projection in $s$ then converges geometrically, super-geometrically if $G$ is entire (Bessel eigenfunctions $J_0(\beta\sqrt s)$ are). The measured advantage of E over P in degrees of freedom (§4) is modest (12 vs 15 dofs for $10^{-8}$) and is not derived from this argument: the half interval $[0,R]$ in $r$ has its own Bernstein ellipse, and no factor 2 per degree of freedom follows.

## 3. Lifting operators for the $r$-weighted inner product

Contract notation (issue #1, item 5): $\ell^\pm\in P_N$ with $\int_{-1}^1\ell^\pm p\,d\xi=p(\pm1)$.

**Definition 3.1 (weighted lifting).** For a weight $w(x)>0$ on the element let $M_w=\int_e T_aT_b\,w\,dx$, $M_0=\int_eT_aT_b\,dx$, and $e_\pm=(T_j(\pm1))_j$. The *weighted lifting* $\ell_w^\pm\in P_N$ is the Riesz representer of evaluation at the face in $L^2_w(e)$: $\int_e\ell_w^\pm p\,w\,dx=p(\pm1)$ $\forall p\in P_N$; in coefficients $\ell_w^\pm=M_w^{-1}e_\pm$. Unweighted: $\ell_0^\pm=M_0^{-1}e_\pm$ (equals $\ell^\pm$ of the contract up to the factor $1/h$ from $dx=h\,d\xi$).

**Proposition 3.2 (proved).** (i) $\ell_w^\pm=M_w^{-1}M_0\,\ell_0^\pm$. (ii) For $w=r$ on $[r_a,r_b]$: $M_w=r_mM_0+hM_\xi$, where $M_\xi$ is the Gram matrix with an extra factor $\xi$ (exact product of degree $N+1$). (iii) A face term $e_\pm g$ of the Galerkin residual equals $M_w(\ell_w^\pm g)$, so in the strong form divided by the weight, $\rho c_p\,\partial_tT=\tfrac1r\partial_r(r k\partial_rT)+q'''+\sum_\pm\ell_w^\pm g_\pm$, the face data enter as the lifted fields $\ell_w^\pm g_\pm$. All three are exact algebra; (i),(ii) and the reproduction property are verified in `t5_lifting.py` (rational arithmetic $N\le6$; floating point $N\le24$, four elements incl. $[0,1]$).

**Proposition 3.3 (trace constants; proved, using standard Jacobi-polynomial facts).** Let $K(x_f)=\sup_{p\in P_N}p(x_f)^2/\|p\|_{L^2_w}^2=\ell_w(x_f)$ (the diagonal Christoffel function).
1. $w\equiv1$ on $[-1,1]$: $K(\pm1)=(N+1)^2/2$ (from $\sum_{j\le N}\frac{2j+1}2P_j(1)^2$).
2. $w=1+\xi$ on $[-1,1]$ (the axis element in the P-form, $r=R(1+\xi)/2$): with the Jacobi weight $(\alpha,\beta)=(0,1)$, $P_n^{(0,1)}(-1)=(-1)^n(n+1)$, $P_n^{(0,1)}(1)=1$ and $h_n=2/(n+1)$ (Abramowitz–Stegun Ch. 22; re-derived and confirmed numerically by the sums below):
$$K(-1)=\sum_{n=0}^N\frac{(n+1)^3}{2}=\frac{(N+1)^2(N+2)^2}{8}\sim\frac{N^4}8,\qquad K(+1)=\sum_{n=0}^N\frac{n+1}2=\frac{(N+1)(N+2)}4\sim\frac{N^2}4 .$$
3. On the physical axis element $[0,R]$: $\int p^2\,r\,dr=\tfrac{R^2}4\int p^2(1+\xi)d\xi$, so the constants are $\tfrac{4}{R^2}$ times those in 2; in the s-form, $\int_0^{R^2}p^2ds=\tfrac{R^2}2\int p^2d\xi$ and the constant is $(N+1)^2/R^2$.
4. SIP constant of the axis element: with $g=\partial_su\in P_{N-1}$, $a=2ks$: $\sup g(S)^2/\int a g^2ds=\frac{N(N+1)}{2kS^2}$ ($S=R_1^2$) and $\mu:=a_f^2\sup(\cdot)=\mathbf{2kN(N+1)}$, independent of $R_1$.

5. *Common face $r=R$, same norm.* In $\int p^2r\,dr$ (with $R=1$) the P-form has $K_P(+1)=(N+1)(N+2)/R^2$; the s-form, whose natural norm $\int p^2ds=2\int p^2r\,dr$, has $K_E=2(N+1)^2/R^2$ in the $r$-norm. Flux (SIP) constants at that face: $\mu_P=kN(N+1)$ (same derivation as 4 with $K(+1)$ of item 2), $\mu_E=2kN(N+1)$. So at equal $N$ the E element has the $2\times$ larger face constants.

All closed forms are verified to $10^{-8}$ relative (items 2, 4, 5) for $N\le24$ (and $N\le12$ for $\mu$, several $R$) in `t5_lifting.py`.

**Remark 3.4.** The constant $(N+1)^2(N+2)^2/8$ is the Christoffel function of the P-form at $r=0$. By Prop. 2.3 neither form has a face at the axis, so P-Gal never uses it; it matters only if a weighted lifting or penalty were formed at the axis point (e.g. a strong form with $\ell_w$ at $r=0$). It must not be read as an advantage of E: the comparison of that value with the s-form constant at $r=R$ is between different points and norms. The decision between P and E rests on §4. Off-axis, $K\sim N^2$ with a constant depending on $r_a/r_b$ (fitted exponents 1.86–1.91 for $N\le64$).

## 4. Treatment of $r=0$: comparison and recommendation

Candidates: **P-Gal** plain map $[0,R]\to[-1,1]$, weighted Galerkin, degree $N$ in $r$ (natural regularity, Prop. 2.3); **P-col** pseudospectral collocation at the Chebyshev–Lobatto nodes of $[0,R]$, strong form $u_{rr}+u_r/r$, the standard pole condition $u_r(0)=0$ imposed as a constraint row (generalized eigenproblem); **E-Gal** (recommended) Galerkin in $s=r^2$, i.e. even polynomials of degree $2N$ in $r$; **E-col** collocation in $s$ with $4(su_s)_s$ (at $s=0$ the equation itself reduces to $4u_s$). Test problem: $-\frac1r(ru')'=\lambda u$, $u(1)=0$, $\lambda_n=j_{0,n}^2$ (`t5_axis.py`). "dofs" = degrees of freedom after the Dirichlet constraint, the same count for P and E (E with $n$ dofs has polynomial degree $2n$ in $r$, P degree $n$).

Relative error of the first five eigenvalues:

| dofs | P-Gal | P-col (pole cond.) | E-Gal | E-col |
|---|---|---|---|---|
| 6 | 4.4e-1 | 2.9e-1 | 2.5e-1 | 8.0e-2 |
| 8 | 3.2e-2 | 6.8e-2 | 4.6e-3 | 2.5e-2 |
| 10 | 1.2e-3 | 5.5e-3 | 8.2e-6 | 2.8e-4 |
| 12 | 1.9e-5 | 2.2e-4 | 1.9e-9 | 1.2e-6 |
| 14 | 1.3e-7 | 2.9e-6 | 1.1e-13 | 2.2e-9 |
| 16 | 5.0e-10 | 2.0e-7 | 9.3e-14 | 2.8e-12 |

Dofs needed for $10^{-8}$: P-Gal 15, P-col 18, E-Gal 12 (E-col 14). All collocation eigenvalues are real and positive at $N=24$ (smallest $5.78=j_{0,1}^2$). *Caveat (not representative of polar collocation):* replacing the equation at $r=0$ by the row $2u_{rr}$ instead of the pole condition produced one spurious eigenvalue of real part $-1.6\cdot10^5$ at $N=24$ (reported earlier as "P-col"; the check keeps it as a labelled variant).

Further measurements:

| quantity ($N=4,8,16,24,32$) | P-Gal | E-Gal |
|---|---|---|
| $\rho(M^{-1}K)$ | 1.99e2, 1.55e3, 1.67e4, 7.4e4, 2.2e5 | 2.7e2, 2.7e3, 3.4e4, 1.6e5, 4.8e5 |
| $\mathrm{cond}(M)$ (Chebyshev basis) | 68, 365, 2.3e3, 7.3e3, 1.7e4 | 6.2, 11, 21, 32, 42 |
| fitted $\rho\sim N^p$ | $p=3.57$ | $p=3.73$ |

At equal accuracy ($10^{-8}$) $\rho(M^{-1}K)$ is $1.3\cdot10^4$ (P, 15 dofs) vs $1.2\cdot10^4$ (E, 12 dofs). Implicit slab operator $A_\tau\otimes M+\frac{\Delta t}2M_\tau\otimes K$ ($N_t=3$, Robin $Bi=1$, polynomial degrees 16 (P) and 13 (E), i.e. equal accuracy $10^{-8}$): raw condition numbers P/E $=$ 6.8e3/5.1e2 ($\Delta t=0.01$), 2.0e4/7.7e3 ($\Delta t=1$), 4.1e4/3.1e4 ($\Delta t=100$); after Jacobi scaling 5.8e2/3.9e2 at $\Delta t\ge1$.

What the evidence supports (and what it does not):
1. E-Gal reaches a given accuracy with fewer dofs (12 vs 15 at $10^{-8}$, i.e. 20% fewer) and keeps the lead as dofs grow; it does so at *higher* polynomial degree in $r$ (24 vs 15). We do not claim a factor 2 per degree of freedom, nor a derivation of the gain (§2, Prop. 2.4).
2. The Chebyshev-basis mass matrix of the weighted plain-map element is much worse conditioned ($1.7\cdot10^4$ vs 42 at $N=32$). This is a statement about the Chebyshev basis and the vanishing weight; it affects block factorisation accuracy and Krylov scaling mildly (Jacobi-scaled slab operator conditioning differs by $<2\times$).
3. Neither Galerkin form has a face or a lifting at the axis (Prop. 2.3). At the face they both have, $r=R$, E has the larger constants: $\mu_E=2kN(N+1)$ vs $\mu_P=kN(N+1)$; $K_E=2(N+1)^2/R^2$ vs $K_P=(N+1)(N+2)/R^2$ (same norm). The $(N+1)^2(N+2)^2/8$ value of Prop. 3.3.2 is not an argument for E (Rem. 3.4).
4. The E element uses the same unweighted kernel as the off-axis elements (the geometry factor is in $C,a$ only) and the s-coordinate has no weight function in the mass and stiffness integrals; for P the weight $r$ vanishes at one end of the element.
5. Cost: E has $1.4$–$2.2\times$ the spectral radius of P at equal $N$ (equal at equal accuracy); irrelevant for the implicit solve.

**Recommendation (E)** on the merits that survive: fewer dofs at equal accuracy, much better conditioned mass matrix, uniform unweighted kernel. The margin is moderate; P-Gal is a correct fallback and the P-form is retained as a cross-check in the tests. Hollow pellets ($r_{\rm in}>0$) have no axis and use r-form elements only.

## 5. Spatial DG scheme: faces, interfaces, coercivity

Let $u_h|_e\in P_N$ and define the face jump and mean for a face $f$ between $e_L$ (left, smaller $x$) and $e_R$: $[u]=u_L-u_R$, $\{\Phi\}=\tfrac12(\Phi_L+\Phi_R)$, $\Phi_\pm=a\,\partial_xu|_\pm$.

**Definition 5.1 (symmetric interior penalty form).**
$$B_h(u,v)=\sum_e\int_ea\,u_xv_x\,dx-\sum_{f\in F_{\rm sip}}\Big(\{\Phi(u)\}[v]+\{\Phi(v)\}[u]-\sigma_f[u][v]\Big)+\sum_{f\in F_{\rm gap}}H_f[u][v]+\sum_{s}\beta_s\,u_sv_s,$$
with Robin coefficients $\beta_{\rm out}=r_{\rm out}h_{\rm out}$, $\beta_{\rm in}=r_{\rm in}h_{\rm in}$ (flux-type surface terms $\hat\Phi=\mp\beta(T-T_f)$ with data $\beta T_f v$ on the right-hand side). The semi-discrete scheme is $\sum_e\int C\partial_tu\,v+B_h(u,v)=\sum_e\int fv+\sum_s\beta_sT_{f,s}v_s$ for all $v$. *Gap faces carry the physical flux $\hat\Phi=-H_f[T]$ in place of the SIP flux; there is no consistency or symmetrization term and no penalty.*

**Proposition 5.1 (coercivity; proved).** For an element side $(e,f)$ let
$$\mu_{e,f}:=a_f^2\sup_{g\in P_{N-1}}\frac{g(x_f)^2}{\int_ea\,g^2dx}\quad(=a_f^2K^a_{N-1}(x_f)),\qquad \sigma_f\ge\frac{\mu_{L}+\mu_R}{2\delta}\ \text{ for some }\delta\in(0,1].$$
Then $B_h(u,u)\ge(1-\delta)\sum_e\int_ea\,u_x^2\,dx\ge0$ for all $u$ in the broken space (Robin and gap terms are non-negative). In particular $\sigma_f=\mu_L+\mu_R$ ($\delta=\tfrac12$) gives $B_h(u,u)\ge\tfrac12\sum_eE_e$, and **$\sigma_f=(\mu_L+\mu_R)/2$ ($\delta=1$) already gives $B_h(u,u)\ge0$**: the bound is sharp on the tested grid (below). We keep $\sigma_f=\mu_L+\mu_R$ in the code (strict coercivity).
*Proof.* $\Phi_\pm(u)^2=a_f^2u_x(x_f)^2\le\mu_{e,f}\,E_e$ with $E_e=\int_ea\,u_x^2$ since $u_x\in P_{N-1}$. Then $|2\{\Phi\}[u]|\le\sum_{\rm sides}\sqrt{\mu E_e}\,|[u]|\le\sum_{\rm sides}\big(\tfrac\delta2E_e+\tfrac{\mu}{2\delta}[u]^2\big)$. Every element has at most two faces, so $\sum_f2|\{\Phi\}[u]|\le\delta\sum_eE_e+\sum_f\frac{\mu_L+\mu_R}{2\delta}[u]^2$. Inserting into $B_h(u,u)$ gives the claim. $\square$

$\mu_{e,f}$ is computed per element from the Gram matrix of $T_0..T_{N-1}$ in the weight $a$ (an $N\times N$ solve), or in closed form: $\mu=a_0N^2/(2h)$ for constant $a=a_0$ on an element of half-length $h$, $\mu_E=2kN(N+1)$ for the axis s-element, $\mu_P=kN(N+1)$ for the P-form axis element at $r=R$ (Prop. 3.3).

**Numerical threshold (check).** Three layers (fuel $k=3$, 2 elements incl. the E element; clad $k=17$, 2 elements; an outer layer $k=0.3$), a gap face, SIP faces and a Robin surface, $N\in\{2,3,4,6,8,12\}$: $K_h$ symmetric to $10^{-16}$ and positive semi-definite at $\sigma=\mu_L+\mu_R$ and at $\sigma=(\mu_L+\mu_R)/2$ (the $\delta=1$ bound of Prop. 5.1, hence a theorem, not an experimental finding); at $\sigma=(\mu_L+\mu_R)/4$ positivity was lost. The dyadic grid therefore only locates the true threshold in $(\tfrac14,\tfrac12]$ of the proved value.

### 5.2 Interpolated conductivity: the hypothesis of Prop. 5.1 and a safeguard

Prop. 5.1 is a statement for a given positive weight $a$. In the scheme the weight is $a_h=\mathrm{geo}\cdot k_h$ with $k_h=I_N[k(T_j)]$ the *interpolant* of nodal conductivities, and the interpolant is not bounded by the nodal values. **Assumption 5.2.** On every element $0<k_{\rm lo}\le k_h(x)\le k_{\rm hi}$ for all $x$ in the element (interpolant, not nodes). Under it, $a_h\ge k_{\rm lo}a_0$ and $a_f\le k_{\rm hi}a_{0,f}$, so $\mu\le(k_{\rm hi}^2/k_{\rm lo})\mu_0$ with $\mu_0$ the value for $k\equiv1$ (the exact Gram-solve value with the actual $k_h$ is also valid and cheaper to justify). Without the assumption $B_h$ can be indefinite: for steep fronts (nodal $k=1+\tfrac{\rm ratio-1}2(1+\tanh\frac{\xi-0.1}w)$ at CGL nodes) the interpolant undershoots: $\min k_h=-0.14$ ($N=8$, $w=0.05$, ratio 10), $-2.6$ ($N=6$, $w=0.05$, ratio 30; the s-element stiffness then has eigenvalue $-9.2$), $-12.9$ ($N=10$, $w=0.02$, ratio 100; eigenvalue $-4\cdot10^2$). For resolved profiles ($w\ge0.15$ at $N\ge6$) the effect is negligible.

**Safeguard rule for L5a (`damp_k`, `t5_model.py`).** After forming $k_h=\sum_jkc_jT_j$ on an element:
1. compute $m=\min k_h$ and $M=\max k_h$ exactly (endpoints and the real roots of $k_h'$, a companion-matrix solve of size $N-1$);
2. if $m\ge\kappa k_{j,\min}$ ($\kappa=\tfrac12$, $k_{j,\min}=\min_jk(T_j)$): accept ($s=1$);
3. otherwise replace $kc_j\to s\,kc_j$ for $j\ge1$ with the largest $s\in[0,1]$ (bisection; invariant "lower end admissible") such that $\min k_s\ge\kappa k_{j,\min}$.
**Proposition 5.3 (proved).** $kc_0=\frac1N\sum_j''k_j$ (Lobatto trapezoid weights, all positive, summing to 1; $kc_0$ is the Chebyshev-weighted mean $\frac1\pi\int_{-1}^1k_h(\xi)(1-\xi^2)^{-1/2}d\xi$, not the unweighted element mean) so $kc_0\ge k_{j,\min}>0$; hence $s=0$ is admissible, the rule terminates with $k_{\rm lo}\ge\kappa k_{j,\min}>0$, leaves $kc_0$ unchanged, and Assumption 5.2 holds with the computed $(k_{\rm lo},k_{\rm hi})=(m,M)$. $\square$ Why bisection returns the largest admissible $s$: for fixed $\xi$, $s\mapsto k_s(\xi)=kc_0+s\sum_{j\ge1}kc_jT_j(\xi)$ is affine, so $s\mapsto\min_\xi k_s(\xi)$ is concave (a pointwise minimum of affine functions); its superlevel set $\{s:\min_\xi k_s\ge\kappa k_{j,\min}\}$ is an interval containing $0$, and bisection converges to its right endpoint. Cheaper certificate if desired: $kc_0-\sum_{j\ge1}|kc_j|$ is a rigorous lower bound but was never positive in the probes (e.g. $-4.6$ for a resolved case), hence useless as a trigger. In the probes the active rule gave $s=0.87,0.80,0.77,0.87$ for the four failing cases above, $s=1$ (unchanged) for the resolved ones, and the damped $k_s$ restores positive semi-definite element stiffness and SIP chains at $\sigma_f=\mu_L+\mu_R$ and $(\mu_L+\mu_R)/2$ (`t5_kbound.py`). Implementation notes: $s$ is piecewise smooth in the state; the Newton Jacobian freezes $s$ (the damped modes are then differentiated with factor $s$), which is exact away from the switch; count and log the elements where $s<1$ (diagnostic for under-resolution; remedy by subdividing the element or raising $N$). Failure flag: none can occur since $s=0$ is always admissible.

**Proposition 5.4 (SIP constant scaling; hp).** The $N^2/h$ scaling of the penalty is the trace inequality of Prop. 3.3.1 applied to $u_x\in P_{N-1}$ and is proved here in one dimension (sharp constants). For general simplices the corresponding sharp penalty is given by Shahbazi, *An explicit expression for the penalty parameter of the interior penalty method*, J. Comput. Phys. 205 (2005) 401–407, doi:10.1016/j.jcp.2004.11.017 (bibliographic data checked against Crossref; formula not re-derived here). The $h$-version analysis of Arnold, Brezzi, Cockburn, Marini, *Unified analysis of discontinuous Galerkin methods for elliptic problems*, SIAM J. Numer. Anal. 39 (2002) 1749–1779, assumes a sufficiently large penalty of the form $\eta/h$ and does not give the $N$-dependence; we quote it only for quasi-optimality in the energy norm and $O(h^{N+1})$ in $L^2$ for constant-coefficient elliptic problems. The variable-coefficient / space-time statement is not proved here. Measured: clad $h$-refinement with $N=3$ and 1, 2, 4 elements, max error $9.7\cdot10^{-5},6.9\cdot10^{-6},3.5\cdot10^{-7}$ K (observed orders 3.82 and 4.29 over two refinement ratios; two ratios only) (`t5_steady.py`). The alternating-flux LDG alternative (Cockburn–Shu, SIAM J. Numer. Anal. 35 (1998) 2440–2463) was not used because the resistive interface flux does not fit the alternation.

## 6. Space-time slab (time upwind DG)

On a slab $[t_n,t_n+\Delta t]$, $t=t_n+\tfrac{\Delta t}2(\tau+1)$, trial/test space $P_N(x)\otimes P_{N_t}(\tau)$ per element. Let $A_\tau=M_\tau L_\tau$ with $L_\tau=\partial_\tau+\ell^-\mathrm{ev}_{-1}$ the contract operator (issue #1, item 6) and $M_\tau$ the time Gram matrix. For stacked coefficients $\mathbf U\in\mathbb R^{(N_t+1)n}$ the slab equations for the linear frozen-coefficient case $M\dot u+Ku=b$ are
$$\Big[A_\tau\otimes M+\tfrac{\Delta t}2M_\tau\otimes K\Big]\mathbf U=(v_{-1}\otimes Mu^n)+\tfrac{\Delta t}2\int_{-1}^1\phi(\tau)\otimes b(t(\tau))\,d\tau ,\qquad u^{n+1}=\sum_m\mathbf U_m ,$$
$v_{-1}=(T_m(-1))_m$. (`t5_stability.py` checks $M_\tau^{-1}A_\tau=D+\ell^-\mathrm{ev}_{-1}$ with $\ell^-=\sum\frac{2j+1}2(-1)^jP_j$ for $N_t=1,2,3,5$.)

**Proposition 6.1 (energy identity; proved).** If $M\succ0$, $K=K^T\succeq0$ and $b=0$, the slab solution satisfies
$$\tfrac12|u^{n+1}|_M^2+\tfrac12|u(\tau{=}{-}1)-u^n|_M^2+\tfrac{\Delta t}2\int_{-1}^1u^TKu\,d\tau=\tfrac12|u^n|_M^2 ,$$
hence $|u^{n+1}|_M\le|u^n|_M$ for any $\Delta t$ and any $N_t$.
*Proof.* Test with $v=u$: $\int u^TM\partial_\tau u=\tfrac12(|u(1)|^2-|u(-1)|^2)_M$, and the upwind term gives $(u(-1),M(u(-1)-u^n))=\tfrac12|u(-1)|^2+\tfrac12|u(-1)-u^n|^2-\tfrac12|u^n|^2$; add. Positivity of $K$ is Prop. 5.1. $\square$
*Scope.* The identity is for frozen, symmetric coefficients: $M\succ0$ and $K=K^T\succeq0$ (e.g. T-form with $\rho c_p$ constant per element, Prop. 5.1 supplying $K\succeq0$ under Assumption 5.2). It does not cover the frozen H-form with nodal $\rho c_p(x)$ or the nonlinear scheme (Prop. 7.4, Conj. 7.5).
Verified to $3\cdot10^{-16}$ relative (asserted $<10^{-9}$) for $N_t\in\{1,2,4\}$, $\Delta t\in\{10^{-3},0.1,10\}$ with fuel + gap + clad + Robin matrices (`t5_stability.py`).

**Proposition 6.2 (cited, T1).** For linear ODEs the slab end value is the subdiagonal Padé approximant $R_{N_t,N_t+1}(\lambda\Delta t)$, order $2N_t+1$ at slab ends, L-stable. Measured here with a Bessel-series solution: slab-end errors with 2 and 4 slabs give observed orders 3.09, 5.44, 8.12 for $N_t=1,2,3$ (expected $\ge3,5,7$; the last is pre-asymptotic/near roundoff) (`t5_transient.py`).

**Accuracy against analytic solutions** (`t5_transient.py`). Solid cylinder with Robin surface, exact solution $T=\sum_n\frac{2J_1(\beta_n)}{\beta_n(J_0^2+J_1^2)(\beta_n)}J_0(\beta_nr)e^{-\beta_n^2\alpha t}$, $\beta J_1(\beta)=Bi\,J_0(\beta)$ (Carslaw & Jaeger, solution for the cylinder), start from the exact profile at $t_0=0.02$, end $t=0.2$, $N_t=8$ with 4 slabs; E element; max error on 41 points:

| $N$ | 3 | 5 | 7 | 9 | 11 |
|---|---|---|---|---|---|
| $Bi=1$ | 1.1e-4 | 1.3e-7 | 9.3e-11 | 2.5e-13 | 1.0e-15 |
| $Bi=100$ | 1.6e-4 | 1.2e-6 | 1.5e-9 | 2.4e-13 | 5.4e-15 |

A two-element mesh (E element + r-form element with SIP face) reproduces the series to $1.4\cdot10^{-11}$. Manufactured multi-layer solution (fuel $\cos\kappa r$, clad $b+cr+de^{gr}$, gap conductance $H=7$, Robin outer surface, time factor $1+\tfrac12\sin3t$, interface conditions solved exactly): error $2.6\cdot10^{-5},8.4\cdot10^{-10},6.2\cdot10^{-15}$ for $N=3,5,7$.

## 7. Temperature-dependent properties, enthalpy form, collocation

**Definition 7.1 (H-form).** Unknown $H_h|_e\in P_N$ (Chebyshev coefficients). At the CGL nodes $\xi_j$: $T_j=\Theta(H_h(\xi_j))$ with $\Theta=e^{-1}$ ($e'=\rho c_p>0$, so $\Theta$ is strictly increasing; scalar Newton or bisection per node), $k_j=k(T_j)$; $T_h=I_N[T_j]$, $k_h=I_N[k_j]$ (then safeguarded, §5.2). Then $a_h=\mathrm{geo}\cdot k_h$ (exact product, degree $N+1$ with $\mathrm{geo}=r$ or $2s$) and every integral in Defn. 5.1 is of a polynomial of degree $\le3N-1$, integrated exactly by Gauss–Legendre with $\lceil3N/2\rceil$ points ($2\lceil3N/2\rceil-1\ge3N-1$). The mass term is $\int C\,\partial_tH_h\,v\,dx$ with *constant* geometry weight $C$ ($r$ or $\tfrac12$) and must be integrated exactly (it is: degree $\le N+1+N$).

*Time collocation.* Nonlinear quantities ($\Theta$, $k$, closures, $H_g$) are evaluated at the $N_t+1$ Chebyshev–Lobatto time nodes $\tau_q$ and interpolated in time; with $V_\tau=(T_m(\tau_q))_{qm}$ and $P_\tau:=M_\tau V_\tau^{-1}$, the time integral of a nodal field $S_q$ against the test $\phi_a$ is $\sum_qP_\tau[a,q]S_q$. The slab residual of the wall is
$$\mathbf R_w[a]=\sum_mA_\tau[a,m]\,M_C\mathbf W_m+\tfrac{\Delta t}2\sum_qP_\tau[a,q]\big(S(\mathbf H_q,U_q)-P_q\,g_L\big)-v_{-1}[a]\,M_C\mathbf H^n,\qquad \mathbf H_q=\sum_mV_\tau[q,m]\mathbf W_m,$$
where $S$ is the spatial residual (all $B_h$ terms with $a=a(T)$, surface closure term, no load) at node $q$ and $g_L$ the load vector of the unit power shape (§8). (This is exactly the residual implemented in `t5_jacobian.py`.)

**Proposition 7.2 (discrete conservation; proved).** Let $\mathcal E=\sum_e\int_eC\,H_h\,dx$ (wall enthalpy per radian). For the semi-discrete scheme and for the fully discrete slab scheme above (any $N_t$, any number of elements, SIP faces, gap faces with any $H_g(T_-,T_+)$, Robin or nonlinear surface closures, any $k(T)$, $\rho c_p(T)$),
$$\mathcal E(t^{n+1})-\mathcal E(t^n)+\frac{\Delta t}2\int_{-1}^1\Big(\sum_sr_s\,q''_s-\sum_e\int_ef\,dx\Big)_{\rm interp}d\tau=0 ,$$
where $(\cdot)_{\rm interp}$ is the time interpolant of the nodal values and $r_sq''_s$ is the flux through surface $s$ (positive out of the wall), i.e. the change equals the interpolated source minus the interpolated surface flow, with no collocation, gap or SIP error.
*Proof.* Take $v\equiv1$ on every element and $\phi=T_0\equiv1$ in time. In $B_h(u,1)$ the volume term has $v_x=0$; the SIP terms contain $[v]=0$ and $\{\Phi(v)\}=0$; the gap term $H_g[u][v]=0$ for any value of $H_g$; only the surface terms survive. The row $A_\tau[0,m]=\int\phi_m'd\tau+\phi_m(-1)=\phi_m(1)=1$ for every $m$, so $\sum_mA_\tau[0,m]M_C\mathbf W_m$ applied to the vector selecting $T_0$ in each element gives $\mathcal E(t^{n+1})$ (since $u^{n+1}=\sum_m\mathbf W_m$), and the row $P_\tau[0,\cdot]$ integrates the nodal interpolant over $[-1,1]$. $\square$
Mass exactness is essential: the proof uses $\int C\,\partial_t H_h$ with $C$ independent of the unknown. *Checks* (`t5_jacobian.py`): fuel (E element + r-form element, SIP) + gap with $H_g(T)$ + clad, $k(T)$ in both layers, non-polynomial $e(T)$, nonlinear surface closure and linear Robin, $N_t=1,2,3$, Newton solves to $|R|<10^{-9}$ (analytic Jacobian): the identity $\mathcal E^{n+1}-\mathcal E^n+\frac{\Delta t}2\int(\dots)=\mathbf 1^TR_w[0]$ holds to $<10^{-13}$ relative (algebraic), and the converged balance is $<10^{-11}$ (measured $\le6\cdot10^{-13}$, set by the Newton residual). Steady rod/gap/clad balance $R_{co}h_c(T_s-T_b)=qR_f^2/2$ to $<10^{-13}$ ($4\cdot10^{-16}$ measured). Semi-discrete adiabatic transient (`t5_stability.py`) with $\rho c_p=1+\tfrac12\tanh\frac{T-600}{150}$, $N=10$, $t\in[0,0.4]$: drift $3\cdot10^{-15}$ for the H-form vs $1.7\cdot10^{-5}$ for the T-form with $\rho c_p$ interpolated at nodes (aliasing destroys $\rho c_p(T_h)\partial_tT_h=\partial_te(T_h)$). For $\rho c_p$ linear in $T$ interpolation is exact and both forms conserve.

**Remark 7.3.** T-form with *exact* integration of $\rho c_p(T_h)\partial_tT_h$ is conservative up to quadrature error but integrates non-polynomials; the H-form keeps every integrand polynomial ("nonlinear $\to$ collocation") at the price of the pointwise inversion $\Theta$ and the factor $\partial T/\partial H=1/\rho c_p$ in the Jacobian.

**Extension of $\Theta$ and of the properties outside the table.** During Newton the nodal $H$ at space-time nodes may leave the range of tabulated $e(T)$. Define $e(T)$ for $T$ below/above the table by linear extrapolation with the end values of $\rho c_p$ (clamped to $\rho c_p\ge\rho c_{p,\min}>0$), and $k(T)$ by constant extrapolation of the end values; then $\Theta$ is globally defined, $C^1$ and strictly increasing, and $\Theta(H)$ can be evaluated by a safeguarded Newton/bisection on the extended $e$. Newton steps should be limited so that the nodal $T$ stays within a factor of the physical range (line search on the KINSOL step); no claim is made on convergence outside the table.

**Scaling.** Unknowns $H\sim10^9\,\mathrm{J/m^3}$ (e.g. $\rho c_p\sim3\cdot10^6\,\mathrm{J/m^3K}$, $\Delta T\sim10^2$–$10^3$ K) against fluid variables of order $1$–$10^7$. Use the nondimensional unknown $\hat H=H/H_{\rm ref}$ with $H_{\rm ref}=(\rho c_p)_{\rm ref}\Delta T_{\rm ref}$, and row scaling of the wall residual by $1/(r_{\rm ref}H_{\rm ref})$ (per-radian enthalpy scale; gap rows by $1/(H_g\Delta T_{\rm ref})$); supply them through KINSOL's solution/function scaling vectors. Untested in KINSOL; the Jacobian formulas are scale-covariant and unaffected.

**Proposition 7.4 (frozen-coefficient energy identity, scope; proved).** Prop. 6.1 applies to $M\dot u+Ku=0$ with $M\succ0$, $K=K^T\succeq0$. In T-form with $\rho c_p$ constant on each element this is the case with $M=\rho c_pM_C$ (and in H-form with $\rho c_p$ constant per element, $H=\rho c_pT$ is the same system). For general *nodal* $\rho c_p(x)$ the frozen H-form operator is $M_C^{-1}K\Lambda$, $\Lambda=V_N^{-1}\mathrm{diag}(1/\rho c_p(T_j))V_N$, which is not symmetric and Prop. 6.1 does not cover it. **Observation** (1200 random nodal $\rho c_p$ with contrast up to 100, $N\le10$, s- and r-form elements): complex eigenvalues occur (non-normal operator; max $|{\rm Im}\lambda|/|\lambda|=$ reported by `t5_stability.py`), no eigenvalue with negative real part was found (min $\mathrm{Re}/|\lambda|_{\max}>-10^{-9}$). Proving a bound in a suitable norm is open.

**Conjecture 7.5 (nonlinear stability).** For positive smooth $k(T)$, $\rho c_p(T)$ the H-form scheme with $\sigma$ from Prop. 5.1 (under Assumption 5.2) is entropy-stable: $\mathcal S_h=\sum_e\int C\,s(T_h)dx$, $s'=\rho c_p/T$, is non-decreasing for adiabatic surfaces. No proof: testing with $T_h^{-1}$ weights breaks under collocation (same obstruction as the loss of SBP/split-form entropy stability in T1 §5). Evidence: $\mathcal S_h$ non-decreasing on a 40-sample run (min increment $6\cdot10^{-14}$) in `t5_stability.py`.

**Jacobian of the wall residual (H-form), per time node $q$.** Let $c_q=$ nodal-interpolated $T$ coefficients, $\Lambda_q=\mathrm{blockdiag}_e\,V_N^{-1}\mathrm{diag}(1/\rho c_p(T_{j,q}))V_N$ (chain rule $\partial c/\partial\mathbf H$). Then
$$J_q:=\frac{\partial S}{\partial\mathbf H_q}=\Big(K_h(c_q)+D_q+G_q\Big)\Lambda_q+r_s\gamma_q\,e_s\,g_{s,q},\qquad g_{s,q}=e_s^T\Lambda_q=\frac{e_s^T}{\rho c_p(T_{s,q})},$$
with $K_h(c_q)$ the SIP matrix frozen at $k_h$ and $H_g$; $D_q=\sum_{e,l}(\partial B_h/\partial kc_{e,l})\,\partial kc_{e,l}/\partial c$ the contribution of $k'(T)$ ($\partial kc/\partial c=V_N^{-1}\mathrm{diag}(k'(T_j))V_N$, exactly linear assembly); $G_q$ the gap-conductance sensitivity, for a face with jump functional $w_j$ and traces $T_\mp$: $G_q=w_j\,[\,j\,(\partial H_g/\partial T_-\,\mathbf e_L+\partial H_g/\partial T_+\,\mathbf e_R)^T]$, a rank-one, non-symmetric term not contained in $D_q$; $\gamma_q=\partial q''/\partial T_s$; $e_s$ the surface test trace $(T_j(\pm1))_j$ (the *test* trace) and $g_{s,q}$ the *dependence* trace. Because the surface is a CGL node, $g_{s,q}=e_s^T/\rho c_p(T_{s,q})$. The blocks over the slab are $[\partial\mathbf R_w/\partial\mathbf W_m]_{a}=A_\tau[a,m]M_C+\frac{\Delta t}2\sum_qP_\tau[a,q]\,J_q\,V_\tau[q,m]$; there is no single Kronecker product $M_\tau\otimes(\cdot)$ because $J_q$ varies with the time node. All of these were verified against central finite differences (§9, `t5_jacobian.py`: block errors $\le7\cdot10^{-8}$, node Jacobians $\le3\cdot10^{-8}$).

## 8. Volumetric source from point kinetics

**Definition 8.1.** Heat deposition in layer $\ell$: $q'''_\ell(r,z,t)=\big[f_\ell\,P(z,t)\big]\,g_\ell(r)$ with $P$ the linear power (fission $+$ decay, from T4), $f_\ell$ the fraction deposited directly in layer $\ell$ ($\sum_\ell f_\ell+f_{\rm cool}=1$; fuel $f$, clad/structure gamma heating, and the coolant fraction $f_{\rm cool}$ which is *not* a wall term but a volumetric fluid source $f_{\rm cool}P$ in the fluid energy equations), $g_\ell$ a radial shape normalised by $\int_\ell2\pi r\,g_\ell\,dr=1$. The axial shape $\psi(z)$ (nodal values at the fluid collocation nodes) is renormalised in the *fluid's own axial quadrature* (the weights of the T1 element integral): $\sum_iw_i\psi_i=1$ per channel; otherwise the total power $\int P\psi\,dz$ is not exact. Radial: thermal-flux depression $g\propto I_0(\kappa r)$, $\int_0^RrI_0(\kappa r)dr=RI_1(\kappa R)/\kappa$; the shape is stored at the element nodes and **renormalised discretely** so that $\pi\int g_h\,ds=1$ exactly (E element); Prop. 7.2 then guarantees that the deposited power equals the nodal $f_\ell P\psi$ to roundoff (interpolated in time). Normalisation error of the interpolated shape before renormalisation ($\kappa R=1.4$): E element $8.4\cdot10^{-7},2.1\cdot10^{-7},4.3\cdot10^{-12},<10^{-16}$ for $N=2,3,4,6$; P-form $2.4\cdot10^{-3},1.3\cdot10^{-4},3.4\cdot10^{-6},1.5\cdot10^{-9}$ (`t5_source.py`).

**Jacobian columns.** $P$ is a polynomial of degree $N_t$ on the slab, so it has $N_t+1$ coefficients $p_m$ per axial node (not one column): $P_q=\sum_mV_\tau[q,m]p_m$ and
$$\frac{\partial\mathbf R_w[a]}{\partial p_m}=-\frac{\Delta t}2\sum_qP_\tau[a,q]V_\tau[q,m]\,f_\ell g_L=-\frac{\Delta t}2\,M_\tau[a,m]\,f_\ell\,g_L ,$$
i.e. $-\frac{\Delta t}2M_\tau\otimes f_\ell g_L$ (verified exactly, $<10^{-15}$, `t5_jacobian.py`). Fuel-temperature feedback (Doppler): the reactivity feedback uses the functional $\bar T_D=\sum_{\rm stations}\omega^T c(\mathbf H)$, a weighted average of the *temperature* $T_h=\Theta(H)$ with normalised weights $\omega$ (the mass-weighted fuel average $\omega=\mathbf1^TM_C/\mathbf1^TM_C\mathbf1$, or a Doppler-effective profile); its derivative is the dense row $\partial\bar T_D/\partial\mathbf H_q=\omega^T\Lambda_q$ over the wall dofs of every station (verified against finite differences, $3\cdot10^{-7}$). This couples all stations to the point-kinetics rows of T4 (a low-rank global block: not for block-Jacobi, to be handled by the global Krylov iteration).

## 9. Conjugate coupling to the fluid

**Surface flux and fluid source.** For a wetted outer surface $s$ with outward flux closure $q''_s=\sum_\kappa q''_{s\kappa}(T_s,U)$ ($T_s=$ the wall trace at the face, a CGL node, not an average), the wall weak form receives $+r_{\rm out}q''_s\,v(x_s)$ on the left-hand side (equivalently $\hat\Phi_{\rm out}=-r_{\rm out}q''_s$), and fluid phase $\kappa$ receives per unit length $P_s\,q''_{s\kappa}$, $P_s=2\pi r_{\rm out}$ (inner surface: $\hat\Phi_{\rm in}=+r_{\rm in}q''_s$, $P_s=2\pi r_{\rm in}$; G5: the fluid sees both). Per radian the fluid equations see $r_sq''_s$.

**Proposition 9.1 (conservation across the interface; proved).** If the fluid source uses the same nodal function of $\tau$ as the wall surface flux (same time nodes, same closure values), then wall + fluid enthalpy change over a slab equals boundary/volume inputs only: the wall side is exact by Prop. 7.2, the fluid side is T1's conservation. $\square$ (The closure must be evaluated once per node and used by both residuals.)

**Proposition 9.2 (Jacobian blocks and rank structure; proved, verified).** Station unknowns: fluid coefficients $\mathbf U$ (slab polynomial, $N_t+1$ coefficients per fluid variable; one scalar variable $U$ shown, the general case replaces $c_{s,q}$ by a row vector over fluid variables), power coefficients $p_m$, wall $\mathbf W_m$. With $P_\tau=M_\tau V_\tau^{-1}$, per surface $s$ and time node $q$: $\gamma_q=\partial q''/\partial T_s$, $c_q=\partial q''/\partial U$ (evaluated at node $q$), $e_s=(T_j(\pm1))_j$ the surface *test* trace, $g_{s,q}=e_s^T/\rho c_p(T_{s,q})$ the *dependence* trace:
$$\begin{aligned}
\frac{\partial\mathbf R_w[a]}{\partial U_m}&=\frac{\Delta t}2\sum_qP_\tau[a,q]\,r_sc_q\,V_\tau[q,m]\;e_s \quad\big(=\tfrac{\Delta t}2\,[P_\tau\,\mathrm{diag}(r_sc_q)\,V_\tau]_{am}\;e_s\big),\\
\frac{\partial\mathbf R_f[a]}{\partial\mathbf W_m}&=-\frac{\Delta t}2\sum_qP_\tau[a,q]\,P_s\gamma_q\,V_\tau[q,m]\;g_{s,q}\quad(\text{row vector, per radian: }r_s),\\
\frac{\partial\mathbf R_w[a]}{\partial\mathbf W_m}\Big|_{\rm surface}&=+\frac{\Delta t}2\sum_qP_\tau[a,q]\,r_s\gamma_q\,V_\tau[q,m]\;e_s\,g_{s,q}\qquad(\text{note the sign }+\text{, and }e_s\ne g_{s,q}^T),\\
\frac{\partial\mathbf R_f[a]}{\partial U_m}&=A_\tau[a,m]C_f+\frac{\Delta t}2\sum_qP_\tau[a,q]\,(G-r_sc_q)\,V_\tau[q,m]\quad(\text{lumped model}),
\end{aligned}$$
with the sign conventions of §9 intro (wall residual receives $+r_sq''_s$, fluid residual $-r_sq''_s$). Time factors are $P_\tau\mathrm{diag}_q(\cdot)V_\tau$, not $M_\tau\otimes(\cdot)$. Writing $\mathfrak G=\mathrm{blockdiag}_q(g_{s,q})$, the couplings have rank $\le N_t+1$ per surface *independently of the number of wall dofs*, and the Schur term is
$$J_{Uw}J_{ww}^{-1}J_{wU}=-\Big(\frac{\Delta t}2\Big)^2P_\tau\,\mathrm{diag}(r_s\gamma_q)\;Z\;P_\tau\,\mathrm{diag}(r_sc_q)V_\tau,\qquad Z=\mathfrak G\,(V_\tau\otimes I)\,J_{ww}^{-1}\,(I\otimes e_s)\in\mathbb R^{(N_t+1)\times(N_t+1)}$$
(the slab thermal impedance of the wall seen from the surface; for several surfaces $Z_{ss'}$ with $\mathfrak G_s$ on the left and $e_{s'}$ on the right). Hence a wall can be eliminated from a station at the cost of one factorisation of $J_{ww}$ (size $(N_t+1)n_w$, e.g. $4\times30=120$) and $\le(N_t+1)$ back-solves per surface. *Proof.* Differentiate the residual of §7: the surface closure depends on $\mathbf W$ only through the scalar traces $T_{s,q}$ and enters the wall weak form only through the test trace $e_s$. $\square$ **Verification** (`t5_jacobian.py`): fuel (E + r-form element) + temperature-dependent gap + clad, $n=17$ wall dofs, $k(T)$, non-polynomial $\rho c_p$, nonlinear closure $q''=h(1+0.002T_s)(T_s-U)$, $N_t=1,2,3$: every block ($J_{UU}$, $J_{Uw}$, $J_{wU}$, $J_{ww}$ incl. the gap derivative and $D_q$, $J_{wp}$) agrees with central finite differences to $\le7\cdot10^{-8}$ relative; node Jacobians $J_q\le3\cdot10^{-8}$; the formerly displayed $g_s^T$ form for $J_{wU}$ differs from FD by $0.3$–$0.5$; the impedance form of the Schur term reproduces the direct product to $5\cdot10^{-16}$; ranks $=N_t+1$ for $n=17$.

*Static wall resistance (check).* With the DG wall and Robin surfaces on both sides, the per-radian heat flow equals $Q=\dfrac{T_i-T_o}{1/(r_ih_i)+\ln(r_o/r_i)/k+1/(r_oh_o)}$ to $2\cdot10^{-14}$; a two-layer wall with perfect contact between different $k$ (SIP face): $2\cdot10^{-13}$; a wall with gap conductance in series: $1.3\cdot10^{-14}$ (`t5_coupling.py`). This is the static Dirichlet-to-Neumann map seen by the fluid, $h_{\rm eff}^{-1}=h^{-1}+r_{\rm out}\ln(r_{\rm out}/r_{\rm in})/k$.

**Proposition 9.3 (partitioned iteration; proved for the lumped model).** Backward Euler (the $N_t=0$ slab) for $C_f\dot T_f=-h(T_f-T_w)-G(T_f-T_{\rm in})$, $C_w\dot T_w=h(T_f-T_w)$. Gauss–Seidel between the fluid solve (given $T_w$) and the wall solve (given $T_f$) contracts the error by exactly
$$\rho_{GS}=\frac{h\Delta t}{C_f+(G+h)\Delta t}\cdot\frac{h\Delta t}{C_w+h\Delta t}<1 .$$
For $G=0$: $\rho_{GS}\to1$ **iff** $h\Delta t/\max(C_f,C_w)\to\infty$ (both factors must tend to 1); a thin wall alone ($C_w\to0$) gives only the fluid factor $h\Delta t/(C_f+h\Delta t)$. Counterexample to the min-form: $C_f=10^6$, $C_w=10^{-9}$, $h=\Delta t=1$: $h\Delta t/\min C=10^9$ but $\rho_{GS}=10^{-6}$ (`t5_coupling.py`). *Proof.* The two affine maps $T_f^{(m+1)}=\frac{C_fT_f^n+h\Delta t\,T_w^{(m)}+G\Delta tT_{\rm in}}{C_f+(G+h)\Delta t}$, $T_w^{(m+1)}=\frac{C_wT_w^n+h\Delta t\,T_f^{(m+1)}}{C_w+h\Delta t}$ give $e_w^{(m+1)}=\rho_{GS}e_w^{(m)}$. $\square$
*Scope.* Advection ($G\Delta t$) acts like additional fluid capacity and *reduces* $\rho_{GS}$; the regime $\rho_{GS}\to1$ is nearly stagnant or slowly convecting fluid ($h\Delta t\gg C_f+G\Delta t$) with a heavy-wall-or-large-slab and large $h$ (pools, pressurizer/lower-plenum volumes, quench with low flow), not the generic forced-flow case. The lumped model is therefore *motivation* for D8's monolithic coupling, not a proof that partitioning fails for every reactor transient; additional arguments for monolithic coupling are the consistency of the Newton Jacobian with nonlinear closures ($\gamma_s$, $c_s$) and the exact conservation (Prop. 9.1). A partitioned time-marching analysis in the literature treats loosely coupled interface conditions rather than iteration inside an implicit step, so no citation is made.

**Measured block-Jacobi factors for the slab Jacobian** (`t5_coupling.py`): rod $R=1$, $k=\rho c=1$, $N=8$, fluid $C_f'=0.5$, $G'=1$, $N_t=3$, $\Delta t=1$; $P_1=\mathrm{blockdiag}(J_{ff},J_{ww})$. $\rho(I-P_1^{-1}J)$ and $\mathrm{cond}(J)$ versus $Bi=hR/k$:

| $Bi$ | $10^{-2}$ | $10^{-1}$ | 1 | 10 | $10^2$ | $10^3$ | $10^4$ |
|---|---|---|---|---|---|---|---|
| $\rho(I-P_1^{-1}J)$ | 0.004 | 0.040 | 0.29 | 0.82 | 0.980 | 0.9979 | 0.99979 |
| cond$(J)$ | 1.9e3 | 1.9e3 | 1.9e3 | 2.0e3 | 3.2e3 | 1.9e4 | 1.9e5 |

Thin pipe wall ($[0.95,1]$, $k=16$, $\rho c=4$, $h=2000$, $N=4$, $N_t=2$, $C_f'=300$, so $h\Delta t/\max C=0.0067$ to $67$): $\rho_{BJ}=0.039,0.13,0.39,0.82,0.98$ for $\Delta t=10^{-3},..,10$. With the station block (wall eliminated by Schur) the two-block solve is exact ($\rho=0$); the Schur complement had condition number 1.8.

**Double-sided wall and annulus (G4, G5).** G4 (SG tube: channel A inside, channel B outside, one wall) couples two *different* fluid channels through the wall: eliminating the wall leaves a wall-mediated $A$–$B$ block $S_{AB}=-J_{AW}J_{WW}^{-1}J_{WB}$ of rank $\le N_t+1$, so a block-Jacobi "station" for G4 must contain both channel states at the wall's location together with the wall: $[U_A;U_B;W]$. Measured (thin wall $[0.95,1]$, $h_A=2000$, $h_B=1500$, $C'=300$ each, $N_t=2$, $\Delta t=1$): physics split $\rho_{BJ}=0.80$; station $[U_A,W]$ with $B$ separate $0.72$; station $[U_A,U_B,W]$ exact ($4\cdot10^{-16}$); $|S_{AB}|=2.3\cdot10^2$, rank 3. In a network code this makes the preconditioner block span two pipes at paired axial stations (or the rank-$(N_t+1)$ block $S_{AB}$ must be added as an off-diagonal correction). G5 (annulus: rod wall + pipe wall, one channel): the station block is $[U;W_{\rm rod};W_{\rm pipe}]$; the two walls do not couple except through $U$, so each is eliminated independently and the Schur update to the fluid block is the *sum* of the two impedance terms (rank $\le2(N_t+1)$).

**Station placement in $z$.** A heat-structure station is attached to every fluid collocation node of every axial DG element, *including the duplicated nodes on shared element interfaces*: each (element, node) pair has its own wall state. This keeps the fluid element-local Jacobian structure of T1 (a shared wall would couple adjacent fluid elements), counts each wall volume once through the element axial quadrature weights (the duplicate nodes have measure zero in the integral), and the two wall copies at an interface differ only by the small DG jump of the fluid state. Design recommendation, not tested.

**Further statements for L5a.** (i) *Gap heat capacity.* For $r_+>r_-$ the gap is a zero-thickness interface: its gas inventory and heat capacity are neglected (negligible against the solids); radiation and gas-conduction enter only through $H_g(T_-,T_+,\dots)$, whose derivatives give the rank-one term $G_q$ of §7 (verified). (ii) *Closures with $\gamma_s<0$* (transition boiling) make the wall block locally non-monotone; $J_{ww}$ is then not positive definite and the station LU must pivot (not tested). (iii) For large $h$ the surface condition stays a flux: it is not replaced by a Dirichlet/penalty condition.

**Preconditioning consequences.**
1. Keep wall DOFs inside the same unknown vector and the same Newton iteration as the fluid (no staggered sub-iteration).
2. The block-Jacobi "station block" of T1 must be $[U_f;\mathbf H_w]$ (G4: both channels; G5: both walls); factor $J_{ww}$ (dense, $\sim100$ unknowns; a modified Newton may reuse it) and apply the Schur update of Prop. 9.2 to the fluid block.
3. Scaling for large $h$ and $H\sim10^9$: §7 (nondimensional enthalpy, row scaling); Jacobi scaling reduced the rod slab operator condition number from $\sim10^4$ to $\sim4\cdot10^2$, independent of $\Delta t$ (§4).
4. The gap-flux form is positive semi-definite and consistent for every $H_g$; there is no need to switch the gap to a SIP contact for large $H_g$ (conditioning is handled by the station factorisation).

## 10. Implementation consequences for L5a

- **Element kernel** (once, shared by all layers): inputs $(x_a,x_b,N,\text{form})$; outputs $M_C$, stiffness $K_a$ (exact products), face vectors $T_j(\pm1)$, $T_j'(\pm1)/h$, trace constant $\mu_\pm$ (closed forms: axis s-element $2kN(N+1)$; off-axis by a Gram solve with the *safeguarded* $k_h$).
- **Degrees of freedom per layer:** $N+1$ per element; the axis element is a plain Chebyshev vector in $\eta$; sensible starting choices from the evidence: $N=6$–$8$ in fuel (E), $N=3$–$4$ per clad element (1–2 elements).
- **Quadrature:** $\lceil3N/2\rceil$ Gauss points (degree $3N-1$ integrands); the mass term must be integrated exactly.
- **Closures:** $T_s=\mathrm{ev}_{\pm1}$ of the wall element at the wetted face; a single evaluation per node feeds wall and fluid.
- **Tests to add in C++:** (i) basis identity $T_k(2x^2-1)=T_{2k}(x)$; (ii) Bessel-series cylinder ($Bi=1,100$) $<10^{-12}$ at $N=11$; (iii) series wall resistance $<10^{-12}$; (iv) steady fuel/gap/clad with $k(T)$ vs the Kirchhoff solution ($<10^{-10}$ K at $N=8$); (v) enthalpy balance of Prop. 7.2 to $10^{-13}$ with non-polynomial $\rho c_p$, gap and SIP faces; (vi) energy identity of Prop. 6.1 to $10^{-14}$; (vii) PSD of $K_h$ at $\sigma_f=\mu_L+\mu_R$ including the steep-front probe of `t5_kbound.py`; (viii) all Jacobian blocks of Prop. 9.2 against finite differences ($\le10^{-6}$).
- **Not covered:** axial conduction (deferred), transient conjugate solutions with fluid dynamics (L5a/L8), cladding mechanics, contact models.

## 11. Verification summary

| script | content |
|---|---|
| `t5_lifting.py` | weighted lifting reproduction (exact rational), $\ell_w=M_w^{-1}M_0\ell_0$, closed-form trace constants incl. common face $r=R$, $\mu_E=2kN(N+1)$, $\mu_P=kN(N+1)$ |
| `t5_axis.py` | $T_k(2x^2-1)=T_{2k}(x)$, eigenvalues P/E Galerkin and collocation (pole condition) vs dofs, conditioning, slab-operator conditioning |
| `t5_steady.py` | multilayer steady, gap, Kirchhoff exact solution with $k_f=1/(A+BT)$, $k_c=c_0+c_1T$, collocation vs exact quadrature, $h$-convergence, energy balance |
| `t5_transient.py` | Bessel-series cylinder ($Bi=1,100$), time order, two-element mesh, manufactured multilayer solution with gap |
| `t5_stability.py` | SIP coercivity ($\delta=\tfrac12,1$), time-DG energy identity, $L_\tau$ identity, semi-discrete enthalpy conservation, frozen H-form observation, entropy observation |
| `t5_kbound.py` | interpolant-positivity probe and safeguard (Prop. 5.3), SIP chain with damped $k_h$ |
| `t5_jacobian.py` | fully discrete H-form slab: all Jacobian blocks vs finite differences, impedance form, Doppler row, discrete enthalpy balance $N_t=1,2,3$ |
| `t5_coupling.py` | wall resistance, SIP contact, gap in series, Gauss–Seidel factor and counterexample, block-Jacobi factors, G4 station block, Schur complement |
| `t5_source.py` | radial source shape normalisation |

Run: `python3 -m venv /tmp/t5venv && /tmp/t5venv/bin/pip install sympy mpmath numpy scipy && /tmp/t5venv/bin/python docs/theory/checks/t5_run_all.py`. Pass counts per script and the total are printed by the runner (run time several minutes; `t5_stability.py`, `t5_jacobian.py` and `t5_transient.py` dominate).

## 12. Open items and risks

1. Prop. 5.4: the variable-coefficient / space-time convergence statement is not proved (measured orders only, two refinement ratios).
2. Conj. 7.5 (nonlinear entropy stability) and the non-normal frozen H-form operator (Prop. 7.4) are open; only conservation (Prop. 7.2) and the frozen symmetric-coefficient identity (Prop. 6.1) are proved.
3. The Schur/preconditioner claims are measured on lumped fluid models, not on the full Baer–Nunziato Jacobian; Prop. 9.3 is a lumped-model motivation (advection reduces $\rho_{GS}$).
4. The safeguard of §5.2 freezes $s$ in the Jacobian; behaviour of Newton across the switch is untested in the full code.
5. E-element spectral radius is $1.4$–$2.2\times$ that of P at equal $N$ and its SIP constants are $2\times$ larger; the advantage of E is moderate (§4).
6. Near tabulated property discontinuities (phase change in the wall) the Chebyshev convergence claims fail; $\Theta$ extension and $H$ scaling (§7) are design rules, untested in KINSOL.
7. Wall stations at duplicated interface nodes (§9) is a recommendation, not tested.

## References

- H. S. Carslaw, J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed., Oxford University Press, 1959 (Bessel-series solutions for the cylinder; the series coefficient used here equals the textbook $2Bi/((\beta^2+Bi^2)J_0(\beta))$).
- J. P. Boyd, *Chebyshev and Fourier Spectral Methods*, 2nd ed., Dover, 2001 (treatment of polar/cylindrical coordinates, parity and pole conditions).
- B. Fornberg, *A Practical Guide to Pseudospectral Methods*, Cambridge University Press, 1996.
- N. E. Todreas, M. S. Kazimi, *Nuclear Systems Volume I: Thermal Hydraulic Fundamentals*, 2nd ed., CRC Press (Taylor & Francis), 2012 (fuel-rod conduction and gap conductance).
- D. N. Arnold, F. Brezzi, B. Cockburn, L. D. Marini, Unified analysis of discontinuous Galerkin methods for elliptic problems, SIAM J. Numer. Anal. 39 (2002) 1749–1779.
- B. Cockburn, C.-W. Shu, The local discontinuous Galerkin method for time-dependent convection-diffusion systems, SIAM J. Numer. Anal. 35 (1998) 2440–2463.
- K. Shahbazi, An explicit expression for the penalty parameter of the interior penalty method, J. Comput. Phys. 205 (2005) 401–407, doi:10.1016/j.jcp.2004.11.017.
- H. Whitney, Differentiable even functions, Duke Math. J. 10 (1943) 159–160.
- L. N. Trefethen, *Approximation Theory and Approximation Practice*, SIAM, 2013 (Ch. 8).
- M. Abramowitz, I. A. Stegun (eds.), *Handbook of Mathematical Functions with Formulas, Graphs, and Mathematical Tables*, National Bureau of Standards Applied Mathematics Series 55, Washington, D.C.: U.S. Government Printing Office, 1964, Ch. 22 (Jacobi polynomials).
- Companion chapters: T1 (issue #6) and the Chebyshev algebra contract (issue #1) for $\ell^\pm$, $L_\tau$, slab residual.
