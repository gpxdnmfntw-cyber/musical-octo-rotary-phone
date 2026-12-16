# T5. Radial conduction in Chebyshev DG: regularity at $r=0$, multi-layer interfaces, conjugate coupling

Status: draft for adversarial review. Spec: issue #10; plan: `PLAN.md` D8, §3b; notation: T1 (issue #6) and the Chebyshev algebra contract (issue #1).
Checks: `docs/theory/checks/t5_*.py` (all scripts print PASS/FAIL and exit non-zero on failure; `t5_run_all.py` runs them).
Labels: **Definition**, **Proposition** (proved here), **Proposition (cited)**, **Conjecture**, **Remark**. A reference marked [to verify] has not been checked against the source.

## 0. Summary of decisions

1. Unknown in the wall: volumetric enthalpy $H(r,t)$ with $T=\Theta(H)$ (monotone, evaluated at collocation nodes); this makes total enthalpy exactly conserved in the fully discrete scheme (Prop. 7.1), whereas the temperature-unknown form with collocated $\rho c_p(T)$ is not (§7).
2. Every element, in every layer, is discretized with the same kernel: $C\,\partial_t u=\partial_x(a\,\partial_x u)+f$ on $x\in[x_a,x_b]$, Chebyshev trial functions, unweighted $L^2$ Galerkin (equivalent to Legendre test), exact products (Defn. 2.1). The geometry enters only through $(x,C,a,f)$.
3. **Recommended $r=0$ treatment (E):** the layer touching the axis has as its first element the even-parity basis $T_{2k}(r/R_1)=T_k(2r^2/R_1^2-1)$, i.e. a Chebyshev expansion in $s=r^2$, with the Galerkin form in $s$. No weight, no $1/r$, no boundary condition at the axis, same lifting $\ell^+$ as T1 at the single face; SIP trace constant $\mu=2kN(N+1)$ (Prop. 3.3). Evidence in §4: for equal degrees of freedom the Dirichlet eigenvalues are $10^4\times$ more accurate at 12 dofs, the mass matrix is $\sim 400\times$ better conditioned at $N=32$, the weighted trace constant at the axis is avoided ($578\times$ at $N=32$). Off-axis layers use $x=r$ with weight $r$ absorbed in $C,a$.
4. Faces: SIP between same-physics elements (penalty $\sigma_f=\mu_L+\mu_R$ proved sufficient, Prop. 5.1); resistive (gap) faces use the physical flux $\hat\Phi=-H[T]$ and need no penalty; perfect contact between different materials uses SIP.
5. Coupling: wetted-surface heat flux enters the wall residual as a weakly imposed flux; wall DOFs stay in the monolithic KINSOL vector. The wall couples to the fluid through at most two surface traces per station (rank structure, Prop. 9.2). Physics-split preconditioning degrades to contraction factor $\to1$ for large Biot / large $\Delta t$ (Prop. 9.3, measured); the station block (fluid + wall) must be factored together via the wall Schur complement.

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

**Proposition 2.4 (smoothness in $s$).** If the physical temperature field is a real-analytic function of $(x,y)$ near the rod axis, then $T(r,t)=G(r^2,t)$ with $G$ analytic in $s$ on $[0,R_1^2]$. *Proof.* Rotational symmetry makes $g(r)=T(r,\cdot)$ even and analytic; the power series $\sum a_nr^{2n}$ defines $G(s)=\sum a_ns^n$ with radius of convergence $\rho^2$; for $s>0$, $G(s)=g(\sqrt s)$ is analytic as a composition. $\square$ For $C^\infty$ data the corresponding statement is Whitney's theorem on even functions (H. Whitney, *Differentiable even functions*, Duke Math. J. 10 (1943) [pages to verify]). By Bernstein-ellipse arguments (Trefethen, *Approximation Theory and Approximation Practice*, SIAM 2013, Ch. 8 [theorem number to verify]) Chebyshev interpolation/projection in $s$ then converges geometrically, super-geometrically if $G$ is entire (Bessel eigenfunctions $J_0(\beta\sqrt s)$ are). This is the reason the recommended treatment converges at twice the rate per degree of freedom (§4).

## 3. Lifting operators for the $r$-weighted inner product

Contract notation (issue #1, item 5): $\ell^\pm\in P_N$ with $\int_{-1}^1\ell^\pm p\,d\xi=p(\pm1)$.

**Definition 3.1 (weighted lifting).** For a weight $w(x)>0$ on the element let $M_w=\int_e T_aT_b\,w\,dx$, $M_0=\int_eT_aT_b\,dx$, and $e_\pm=(T_j(\pm1))_j$. The *weighted lifting* $\ell_w^\pm\in P_N$ is the Riesz representer of evaluation at the face in $L^2_w(e)$: $\int_e\ell_w^\pm p\,w\,dx=p(\pm1)$ $\forall p\in P_N$; in coefficients $\ell_w^\pm=M_w^{-1}e_\pm$. Unweighted: $\ell_0^\pm=M_0^{-1}e_\pm$ (equals $\ell^\pm$ of the contract up to the factor $1/h$ from $dx=h\,d\xi$).

**Proposition 3.2 (proved).** (i) $\ell_w^\pm=M_w^{-1}M_0\,\ell_0^\pm$. (ii) For $w=r$ on $[r_a,r_b]$: $M_w=r_mM_0+hM_\xi$, where $M_\xi$ is the Gram matrix with an extra factor $\xi$ (exact product of degree $N+1$). (iii) A face term $e_\pm g$ of the Galerkin residual equals $M_w(\ell_w^\pm g)$, so in the strong form divided by the weight, $\rho c_p\,\partial_tT=\tfrac1r\partial_r(r k\partial_rT)+q'''+\sum_\pm\ell_w^\pm g_\pm$, the face data enter as the lifted fields $\ell_w^\pm g_\pm$. All three are exact algebra; (i),(ii) and the reproduction property are verified in `t5_lifting.py` (rational arithmetic $N\le6$; floating point $N\le24$, four elements incl. $[0,1]$).

**Proposition 3.3 (trace constants; proved, using standard Jacobi-polynomial facts).** Let $K(x_f)=\sup_{p\in P_N}p(x_f)^2/\|p\|_{L^2_w}^2=\ell_w(x_f)$ (the diagonal Christoffel function).
1. $w\equiv1$ on $[-1,1]$: $K(\pm1)=(N+1)^2/2$ (from $\sum_{j\le N}\frac{2j+1}2P_j(1)^2$).
2. $w=1+\xi$ on $[-1,1]$ (the axis element in the P-form, $r=R(1+\xi)/2$): with the Jacobi weight $(\alpha,\beta)=(0,1)$, $P_n^{(0,1)}(-1)=(-1)^n(n+1)$, $P_n^{(0,1)}(1)=1$ and $h_n=2/(n+1)$ (Abramowitz–Stegun Ch. 22, [table entries to verify]):
$$K(-1)=\sum_{n=0}^N\frac{(n+1)^3}{2}=\frac{(N+1)^2(N+2)^2}{8}\sim\frac{N^4}8,\qquad K(+1)=\sum_{n=0}^N\frac{n+1}2=\frac{(N+1)(N+2)}4\sim\frac{N^2}4 .$$
3. On the physical axis element $[0,R]$: $\int p^2\,r\,dr=\tfrac{R^2}4\int p^2(1+\xi)d\xi$, so the constants are $\tfrac{4}{R^2}$ times those in 2; in the s-form, $\int_0^{R^2}p^2ds=\tfrac{R^2}2\int p^2d\xi$ and the constant is $(N+1)^2/R^2$.
4. SIP constant of the axis element: with $g=\partial_su\in P_{N-1}$, $a=2ks$: $\sup g(S)^2/\int a g^2ds=\frac{N(N+1)}{2kS^2}$ ($S=R_1^2$) and $\mu:=a_f^2\sup(\cdot)=\mathbf{2kN(N+1)}$, independent of $R_1$.

All closed forms are verified to $10^{-9}$ relative for $N\le24$ in `t5_lifting.py` (including $\mu=2kN(N+1)$ against the numerical Christoffel function for several $R$).

**Remark 3.4.** The degenerate end of the weight costs a factor $(N+2)^2/2$ in the trace constant relative to the s-form ($578\times$ at $N=32$). In a method where the face lifting enters penalties or time-step limits this is the price of the plain map; the s-form (E) avoids it by removing the weight altogether. Off-axis, $K\sim N^2$ with constant depending on $r_a/r_b$ (fitted exponents 1.86–1.91 for $N\le64$).

## 4. Treatment of $r=0$: comparison and recommendation

Candidates: **P-Gal** plain map $[0,R]\to[-1,1]$, weighted Galerkin, degree $N$ in $r$ (natural regularity, Prop. 2.3); **P-col** pseudospectral collocation at the Chebyshev–Lobatto nodes of $[0,R]$, strong form $u_{rr}+u_r/r$, row at $r=0$ replaced by $2u_{rr}$; **E-Gal** (recommended) Galerkin in $s=r^2$, i.e. even polynomials of degree $2N$ in $r$; **E-col** collocation in $s$ with $4(su_s)_s$ and the row $4u_s$ at $s=0$. Test problem: $-\frac1r(ru')'=\lambda u$, $u(1)=0$, $\lambda_n=j_{0,n}^2$ (`t5_axis.py`). Unless stated, "dofs" = degrees of freedom after the Dirichlet constraint, identical for P and E.

Relative error of the first five eigenvalues:

| dofs | P-Gal | P-col | E-Gal | E-col |
|---|---|---|---|---|
| 6 | 4.4e-1 | 1.1e2 | 2.5e-1 | 8.0e-2 |
| 8 | 3.2e-2 | 3.3e2 | 4.6e-3 | 2.5e-2 |
| 10 | 1.2e-3 | 8.2e2 | 8.2e-6 | 2.8e-4 |
| 12 | 1.9e-5 | 1.7e3 | 1.9e-9 | 1.2e-6 |
| 14 | 1.3e-7 | 3.2e3 | 1.1e-13 | 2.2e-9 |
| 16 | 5.0e-10 | 5.4e3 | 9.3e-14 | 2.8e-12 |

Reaching $10^{-8}$ takes 15 dofs (P-Gal) vs 12 (E-Gal). Further measurements:

| quantity ($N=4,8,16,24,32$) | P-Gal | E-Gal |
|---|---|---|
| $\rho(M^{-1}K)$ | 1.99e2, 1.55e3, 1.67e4, 7.4e4, 2.2e5 | 2.7e2, 2.7e3, 3.4e4, 1.6e5, 4.8e5 |
| $\mathrm{cond}(M)$ (Chebyshev basis) | 68, 365, 2.3e3, 7.3e3, 1.7e4 | 6.2, 11, 21, 32, 42 |
| fitted $\rho\sim N^p$ | $p=3.57$ | $p=3.73$ |

At equal accuracy ($10^{-8}$) $\rho(M^{-1}K)$ is $1.3\cdot10^4$ (P, 15 dofs) vs $1.2\cdot10^4$ (E, 12 dofs). The implicit slab operator $A_\tau\otimes M+\frac{\Delta t}2M_\tau\otimes K$ ($N_t=3$, Robin $Bi=1$, polynomial degrees 16 (P) and 13 (E), i.e. equal accuracy $10^{-8}$): raw condition numbers P/E $=$ 6.8e3/5.1e2 ($\Delta t=0.01$), 2.0e4/7.7e3 ($\Delta t=1$), 4.1e4/3.1e4 ($\Delta t=100$); after Jacobi scaling 5.8e2/3.9e2 at $\Delta t\ge1$ (bounded in $\Delta t$ for both).

Findings:
1. E-Gal reaches roundoff at about half the polynomial degree in $r$: the odd modes of the plain map are pure waste for an even solution (Prop. 2.4).
2. The plain-map mass matrix is much worse conditioned (weight vanishing at one end) and the axis trace constant is $O(N^4)$ vs $O(N^2)$ (Prop. 3.3, Rem. 3.4).
3. P-col with the node at $r=0$ produced an eigenvalue of real part $-1.6\cdot10^5$ at $N=24$ (our implementation; the row replacement $2u_{rr}$ at $r=0$). E-col eigenvalues were real and positive. We do not claim this is intrinsic to every polar collocation; we only report that the Galerkin forms need no such special row.
4. Coupling to other layers: E has a single face (at $s=R_1^2$), identical in form to every off-axis face (SIP penalty $2kN(N+1)$ closed form, lifting $\ell^+$ unweighted). P has the same outer face but additionally a degenerate point at $r=0$ whose weighted trace constant is the $O(N^4)$ one of Prop. 3.3 whenever a lifting/penalty is formed there.
5. Equal-$N$ cost: E has the larger spectral radius at equal $N$ (factor 1.4–2.2) because the $s$-metric stretches near $r=R_1$; irrelevant for the implicit solve, and reversed at equal accuracy.

**Recommendation (E).** The axis element of every layer with $r_{\rm in}=0$ uses the s-form Galerkin with Chebyshev basis in $\eta=2s/R_1^2-1$ (equivalently $T_{2k}(r/R_1)$), degree $N$ in $\eta$. All off-axis elements (including the second element of a rod layer) use the r-form with the weight absorbed in $C,a$. P-form is retained only as a cross-check in tests. Because hollow pellets ($r_{\rm in}>0$) have no axis, they use r-form elements only.

## 5. Spatial DG scheme: faces, interfaces, coercivity

Let $u_h|_e\in P_N$ and define the face jump and mean for a face $f$ between $e_L$ (left, smaller $x$) and $e_R$: $[u]=u_L-u_R$, $\{\Phi\}=\tfrac12(\Phi_L+\Phi_R)$, $\Phi_\pm=a\,\partial_xu|_\pm$.

**Definition 5.1 (symmetric interior penalty form).**
$$B_h(u,v)=\sum_e\int_ea\,u_xv_x\,dx-\sum_{f\in F_{\rm sip}}\Big(\{\Phi(u)\}[v]+\{\Phi(v)\}[u]-\sigma_f[u][v]\Big)+\sum_{f\in F_{\rm gap}}H_f[u][v]+\sum_{s}\beta_s\,u_sv_s,$$
with Robin coefficients $\beta_{\rm out}=r_{\rm out}h_{\rm out}$, $\beta_{\rm in}=r_{\rm in}h_{\rm in}$ (flux-type surface terms $\hat\Phi=\mp\beta(T-T_f)$ with data $\beta T_f v$ on the right-hand side). The semi-discrete scheme is $\sum_e\int C\partial_tu\,v+B_h(u,v)=\sum_e\int fv+\sum_s\beta_sT_{f,s}v_s$ for all $v$. *Gap faces carry the physical flux $\hat\Phi=-H_f[T]$ in place of the SIP flux; there is no consistency or symmetrization term and no penalty.*

**Proposition 5.1 (coercivity; proved).** For an element side $(e,f)$ let
$$\mu_{e,f}:=a_f^2\sup_{g\in P_{N-1}}\frac{g(x_f)^2}{\int_ea\,g^2dx}\quad(=a_f^2K^a_{N-1}(x_f)),\qquad \sigma_f\ge\frac{\mu_{L}+\mu_R}{2\delta}\ \text{ for some }\delta\in(0,1).$$
Then $B_h(u,u)\ge(1-\delta)\sum_e\int_ea\,u_x^2\,dx\ge0$ for all $u$ in the broken space (Robin and gap terms are non-negative). In particular $\sigma_f=\mu_L+\mu_R$ ($\delta=\tfrac12$) is sufficient.
*Proof.* $\Phi_\pm(u)^2=a_f^2u_x(x_f)^2\le\mu_{e,f}\,E_e$ with $E_e=\int_ea\,u_x^2$ since $u_x\in P_{N-1}$. Then $|2\{\Phi\}[u]|\le\sum_{\rm sides}\sqrt{\mu E_e}\,|[u]|\le\sum_{\rm sides}\big(\tfrac\delta2E_e+\tfrac{\mu}{2\delta}[u]^2\big)$. Every element has at most two faces, so $\sum_f2|\{\Phi\}[u]|\le\delta\sum_eE_e+\sum_f\frac{\mu_L+\mu_R}{2\delta}[u]^2$. Inserting into $B_h(u,u)$ gives the claim. $\square$

$\mu_{e,f}$ is computed once per element from the Gram matrix of $T_0..T_{N-1}$ in the weight $a$ (a $N\times N$ solve), or in closed form: $\mu=a_0N^2/(2h)$ for constant $a=a_0$ on an element of half-length $h$, and $\mu=2kN(N+1)$ for the axis s-element (Prop. 3.3.4). With $k(T)$, bound $k$ by $k_{\max}^2/k_{\min}$ in $\mu$ (since $a=ka_0$, $\mu\le(k_{\max}^2/k_{\min})\mu_0$); in the code the cheapest safe choice is to evaluate $\mu$ with $k_{\rm ref}=k_{\max}^2/k_{\min}$ over the expected temperature range.

**Numerical threshold (check).** Three layers (fuel $k=3$, 2 elements incl. the E element; clad $k=17$, 2 elements; an outer layer $k=0.3$), a gap face, SIP faces and a Robin surface, $N\in\{2,3,4,6,8,12\}$: $K_h$ symmetric to $10^{-16}$, positive semi-definite at $\sigma=\mu_L+\mu_R$ for all $N$; on the tested grid $\{1,\frac12,\frac14,..\}$ the smallest scale factor keeping $K_h\succeq0$ was $\frac12$ for every $N$, so the proved penalty is within a factor 2 of the numerical threshold (Robin/gap terms present; the threshold would be sharper for a pure SIP chain).

**Proposition 5.2 (cited).** For constant coefficients and smooth solutions the symmetric interior-penalty method with $P_N$ elements and $\sigma\gtrsim N^2/h$ is quasi-optimal in the broken energy norm $O(h^N)$ and has $O(h^{N+1})$ in $L^2$ in the elliptic setting (Arnold, Brezzi, Cockburn, Marini, *Unified analysis of discontinuous Galerkin methods for elliptic problems*, SIAM J. Numer. Anal. 39 (2002) 1749–1779). We use the elliptic statement for the quasi-static spatial part; coefficients $a=rk(T)$ are smooth and bounded away from zero off-axis [application to variable coefficients: to verify]. Measured: clad $h$-refinement with $N=3$, 1/2/4 elements, error $9.7\cdot10^{-5},6.9\cdot10^{-6},3.5\cdot10^{-7}$ K-scale (order 4.3 between the last two, consistent with $N+1$) (`t5_steady.py`). The alternating-flux LDG alternative (Cockburn–Shu, SIAM J. Numer. Anal. 35 (1998) 2440–2463) was not used because the resistive interface flux does not fit the alternation.

## 6. Space-time slab (time upwind DG)

On a slab $[t_n,t_n+\Delta t]$, $t=t_n+\tfrac{\Delta t}2(\tau+1)$, trial/test space $P_N(x)\otimes P_{N_t}(\tau)$ per element. Let $A_\tau=M_\tau L_\tau$ with $L_\tau=\partial_\tau+\ell^-\mathrm{ev}_{-1}$ the contract operator (issue #1, item 6) and $M_\tau$ the time Gram matrix. For stacked coefficients $\mathbf U\in\mathbb R^{(N_t+1)n}$ the slab equations for the linear frozen-coefficient case $M\dot u+Ku=b$ are
$$\Big[A_\tau\otimes M+\tfrac{\Delta t}2M_\tau\otimes K\Big]\mathbf U=(v_{-1}\otimes Mu^n)+\tfrac{\Delta t}2\int_{-1}^1\phi(\tau)\otimes b(t(\tau))\,d\tau ,\qquad u^{n+1}=\sum_m\mathbf U_m ,$$
$v_{-1}=(T_m(-1))_m$. (`t5_stability.py` checks $M_\tau^{-1}A_\tau=D+\ell^-\mathrm{ev}_{-1}$ with $\ell^-=\sum\frac{2j+1}2(-1)^jP_j$ for $N_t=1,2,3,5$.)

**Proposition 6.1 (energy identity; proved).** If $M\succ0$, $K=K^T\succeq0$ and $b=0$, the slab solution satisfies
$$\tfrac12|u^{n+1}|_M^2+\tfrac12|u(\tau{=}{-}1)-u^n|_M^2+\tfrac{\Delta t}2\int_{-1}^1u^TKu\,d\tau=\tfrac12|u^n|_M^2 ,$$
hence $|u^{n+1}|_M\le|u^n|_M$ for any $\Delta t$ and any $N_t$.
*Proof.* Test with $v=u$: $\int u^TM\partial_\tau u=\tfrac12(|u(1)|^2-|u(-1)|^2)_M$, and the upwind term gives $(u(-1),M(u(-1)-u^n))=\tfrac12|u(-1)|^2+\tfrac12|u(-1)-u^n|^2-\tfrac12|u^n|^2$; add. Positivity of $K$ is Prop. 5.1. $\square$
Verified to $3\cdot10^{-16}$ relative for $N_t\in\{1,2,4\}$, $\Delta t\in\{10^{-3},0.1,10\}$ with fuel + gap + clad + Robin matrices (`t5_stability.py`).

**Proposition 6.2 (cited, T1).** For linear ODEs the slab end value is the subdiagonal Padé approximant $R_{N_t,N_t+1}(\lambda\Delta t)$, order $2N_t+1$ at slab ends, L-stable. Measured here with a Bessel-series solution: slab-end errors with 2 and 4 slabs give observed orders 3.09, 5.44, 8.12 for $N_t=1,2,3$ (expected $\ge3,5,7$; the last is pre-asymptotic/near roundoff) (`t5_transient.py`).

**Accuracy against analytic solutions** (`t5_transient.py`). Solid cylinder with Robin surface, exact solution $T=\sum_n\frac{2J_1(\beta_n)}{\beta_n(J_0^2+J_1^2)(\beta_n)}J_0(\beta_nr)e^{-\beta_n^2\alpha t}$, $\beta J_1(\beta)=Bi\,J_0(\beta)$ (Carslaw & Jaeger, ch. on the cylinder [chapter to verify]), start from the exact profile at $t_0=0.02$, end $t=0.2$, $N_t=8$ with 4 slabs; E element; max error on 41 points:

| $N$ | 3 | 5 | 7 | 9 | 11 |
|---|---|---|---|---|---|
| $Bi=1$ | 1.1e-4 | 1.3e-7 | 9.3e-11 | 2.5e-13 | 1.0e-15 |
| $Bi=100$ | 1.6e-4 | 1.2e-6 | 1.5e-9 | 2.4e-13 | 5.4e-15 |

A two-element mesh (E element + r-form element with SIP face) reproduces the series to $1.4\cdot10^{-11}$. Manufactured multi-layer solution (fuel $\cos\kappa r$, clad $b+cr+de^{gr}$, gap conductance $H=7$, Robin outer surface, time factor $1+\tfrac12\sin3t$, interface conditions solved exactly): error $2.6\cdot10^{-5},8.4\cdot10^{-10},6.2\cdot10^{-15}$ for $N=3,5,7$.

## 7. Temperature-dependent properties, enthalpy form, collocation

**Definition 7.1 (H-form).** Unknown $H_h|_e\in P_N$ (coefficients in the Chebyshev basis). At the CGL nodes $\xi_j$: $T_j=\Theta(H_h(\xi_j))$ ($\Theta=e^{-1}$, strictly increasing since $e'=\rho c_p>0$; scalar Newton/bisection per node), $k_j=k(T_j)$; $T_h=I_N[T_j]$, $k_h=I_N[k_j]$ (interpolants). Then $a_h=r\,k_h$ (exact product, degree $N+1$) and all integrals in Defn. 5.1 are of polynomials of degree $\le3N-1$, integrated exactly by Gauss–Legendre with $\lceil3N/2\rceil$ points. The mass term is $\int C\,\partial_tH_h\,v$ with *constant* $C$ ($r$ or $\tfrac12$).

**Proposition 7.1 (discrete conservation; proved).** Let $\mathcal E=\sum_e\int_eC\,H_h\,dx$ (total wall enthalpy per radian). For the semi-discrete scheme and for the fully discrete slab scheme with any $N_t$,
$$\mathcal E(t^{n+1})-\mathcal E(t^n)=\frac{\Delta t}2\int_{-1}^1\Big(\sum_e\int_efdx+\sum_s\beta_s(T_{f,s}-T_{h,s})\Big)d\tau ,$$
i.e. the change equals source minus surface heat flow, with *no* error from collocation, gap or SIP faces.
*Proof.* Take $v\equiv1$ on every element and $\phi\equiv1$ in time ($T_0$). In $B_h(u,1)$ the volume term has $v_x=0$, and the SIP terms contain $[v]=0$ and $\{\Phi(v)\}=0$, the gap term $H[u][v]=0$; only Robin terms survive. For time, $A_\tau$ row of $\phi=T_0$: $\int\phi_0\phi_m'd\tau+\phi_0(-1)\phi_m(-1)=\phi_m(1)-\phi_m(-1)+\phi_m(-1)=1$ for every $m$ (as $T_m(1)=1$), which yields $\sum_m\mathbf U_m=u^{n+1}$. $\square$
Check: steady rod/gap/clad balance $R_{co}h_c(T_s-T_b)=qR_f^2/2$ to $4\cdot10^{-16}$ (`t5_steady.py`); adiabatic transient with $\rho c_p(T)=1+\tfrac12\tanh\frac{T-600}{150}$ (non-polynomial) over $t\in[0,0.4]$, $N=10$: total enthalpy drift **$3.2\cdot10^{-15}$ for the H-form** vs **$1.7\cdot10^{-5}$ for the T-form** with $\rho c_p$ interpolated at nodes (aliasing destroys the chain rule $\rho c_p(T_h)\partial_tT_h=\partial_te(T_h)$). With polynomial $\rho c_p$ of degree one in $T$ the interpolation is exact and both forms conserve (also observed).

**Remark 7.2.** T-form with *exact* (non-collocated) integration of $\rho c_p(T_h)\partial_tT_h$ is conservative up to quadrature error, but requires non-polynomial integrands; the H-form keeps every integrand polynomial and is therefore the one consistent with the "nonlinear $\to$ collocation" rule. Its cost is a pointwise inversion $\Theta$ (monotone, tabulated or Newton, warm-started) and the chain-rule factor $\partial T/\partial H=1/\rho c_p$ in the Jacobian.

**Conjecture 7.3 (nonlinear stability).** For $k(T)$, $\rho c_p(T)$ positive and smooth, the H-form scheme with $\sigma$ from Prop. 5.1 (with $k_{\max}^2/k_{\min}$) is entropy-stable, i.e. $\mathcal S_h=\sum_e\int C\,s(T_h)dx$, $s'=\rho c_p/T$, is non-decreasing for adiabatic surfaces. No proof: testing with $T_h^{-1}$-weights breaks under collocation of $k(T)$ (same obstruction as the loss of SBP/split-form entropy stability in T1 §5). Evidence: $\mathcal S_h$ non-decreasing on a 40-sample run (min increment $6\cdot10^{-14}$) in `t5_stability.py`. For frozen coefficients within a slab, Prop. 6.1 holds exactly.

**Jacobian of the wall residual (H-form).** Let $\mathcal K(T)$ denote the spatial residual (all $B_h$ terms with $a=a(T)$) and $\mathbf R_w=A_\tau\otimes M_C\mathbf H+\tfrac{\Delta t}2M_\tau\otimes\mathcal K-(\text{loads})$. Then
$\partial\mathbf R_w/\partial\mathbf H=A_\tau\otimes M_C+\tfrac{\Delta t}2M_\tau\otimes\big[K_h(T)+\mathcal D(T)\big]\,\Lambda$, where $K_h(T)$ is the SIP matrix frozen at $T$, $\mathcal D$ collects $\partial a/\partial T=r\,k'(T)$ terms ($\int r\,k'(T)\,w\,T_x v_x$ and the corresponding trace terms in $\{a\,v_x\}[u]$), and $\Lambda=I_N\,\mathrm{diag}(1/\rho c_p)\,I_N^{-1}$ is the node-wise chain-rule factor. Because $k(T)$ and $\Theta(H)$ are evaluated at *nodes in $\xi$ and $\tau$* the nonlinear part is time-local at collocation nodes but is mapped through the time Gram $M_\tau$ (dense $(N_t+1)^2$ in time).

## 8. Volumetric source from point kinetics

$q'''(r,t)=P_\ell(t)\,g_\ell(r)\,\psi(z)$, with $P_\ell$ the fission plus decay power fraction from T4 and $g_\ell$ a radial shape normalised by $\int_{\rm layer}2\pi r\,g_\ell\,dr=1$ (per unit length and unit power; $\psi$ axial shape). Example: thermal-flux depression $g\propto I_0(\kappa r)$, $\int_0^R rI_0(\kappa r)dr=RI_1(\kappa R)/\kappa$. The shape is stored at the element nodes (collocation) and then **renormalised discretely** so that $\pi\int g_h\,ds=1$ exactly (E element) — Prop. 7.1 then guarantees that the deposited power equals $P_\ell\psi$ to roundoff. Normalisation error of the interpolated shape before renormalisation ($\kappa R=1.4$): E element $8.4\cdot10^{-7},2.1\cdot10^{-7},4.3\cdot10^{-12},<10^{-16}$ for $N=2,3,4,6$; P-form $2.4\cdot10^{-3},1.3\cdot10^{-4},3.4\cdot10^{-6},1.5\cdot10^{-9}$ (`t5_source.py`). Jacobian: the power enters $\mathbf R_w$ linearly, $\partial\mathbf R_w/\partial P_\ell=-\tfrac{\Delta t}2M_\tau\otimes\int v\,C_q\,g_\ell\,dx$ (one dense column per layer per axial node, a dyadic coupling to the point-kinetics unknowns of T4); feedback ($\partial P/\partial T$ through reactivity) enters through T4's rows, as a rank-small block over all stations (to be handled by the global Krylov, not by block-Jacobi).

## 9. Conjugate coupling to the fluid

**Surface flux and fluid source.** For a wetted outer surface $s$ with outward flux closure $q''_s=\sum_\kappa q''_{s\kappa}(T_s,U)$ ($T_s=$ the wall trace $\mathrm{ev}_{+1}T_h$, not an average), the wall weak form receives $\hat\Phi_{\rm out}=-r_{\rm out}q''_s$, the fluid phase $\kappa$ receives per unit length $P_s\,q''_{s\kappa}$, $P_s=2\pi r_{\rm out}$ (inner surface: $\hat\Phi_{\rm in}=+r_{\rm in}q''_s$, $P_s=2\pi r_{\rm in}$; for G5 the fluid sees both).

**Proposition 9.1 (conservation across the interface; proved).** If the fluid source is the *same* nodal function of $\tau$ as the wall surface flux (same time nodes, same $q''_{s\kappa}$ values), then wall + fluid enthalpy change over a slab equals boundary/volume inputs only, wall-side error free by Prop. 7.1; fluid-side conservation is T1's. $\square$ (Consequence: the closure must be evaluated once per node and used by both residuals.)

**Proposition 9.2 (rank structure; proved).** Let the station unknown be $(\mathbf U_f,\mathbf H_w)$ with $\mathbf U_f$ the fluid state at the collocation node (all $\tau$ nodes) and $\mathbf H_w$ the wall DOFs; no axial conduction. With $g_s=\partial T_s/\partial\mathbf H_w$ ($1\times n$ row: trace functional times $\Lambda$) and $\partial q''/\partial T_s=:\gamma_s$, $\partial q''/\partial U_f=:\mathbf c_s$,
$$J=\begin{pmatrix}J_{ff}+\sum_s P_s\,D\mathbf c_s&\ \sum_sP_s\gamma_s\,E\otimes g_s\\[2pt]-\tfrac{\Delta t}2\sum_s r_s\,M_\tau\otimes g_s^T\mathbf c_s&\ J_{ww}-\tfrac{\Delta t}2\sum_s r_s\gamma_sM_\tau\otimes g_s^Tg_s\end{pmatrix}$$
(schematic; $D,E$ node selectors, signs per surface). The couplings $J_{fw},J_{wf}$ have rank $\le2(N_t+1)$ (two surfaces) and the Schur complement onto the fluid is $S=J_{ff}'-J_{fw}J_{ww}^{-1}J_{wf}$ with
$$J_{fw}J_{ww}^{-1}J_{wf}=\sum_{s,s'}u_s\,Z_{ss'}\,v_{s'}^T,\qquad Z_{ss'}=(I\otimes g_s)\,J_{ww}^{-1}\,(I\otimes g_{s'})^T\in\mathbb R^{(N_t+1)\times(N_t+1)},$$
the (slab) thermal impedance of the wall seen from its surfaces ($u_s$, $v_{s'}$ are the fluid-side columns/rows of $J_{fw}$, $J_{wf}$). Hence the wall can be eliminated from each station at the cost of one factorisation of $J_{ww}$ of size $(N_t+1)n_w$ (e.g. $4\times30=120$) and $\le2(N_t+1)$ back-solves. *Proof.* Immediate from the fact that the surface closure depends on $\mathbf H_w$ only through the scalar traces $T_s$ and enters the wall weak form only through $v(x_s)$. $\square$

*Static wall resistance (check).* With the DG wall and Robin surfaces on both sides, the per-radian heat flow equals $Q=\dfrac{T_i-T_o}{1/(r_ih_i)+\ln(r_o/r_i)/k+1/(r_oh_o)}$ to $2\cdot10^{-14}$; a two-layer wall with perfect contact between different $k$ (SIP face): $2\cdot10^{-13}$; a wall with gap conductance $H_g=40$ in series: $1.3\cdot10^{-14}$ (`t5_coupling.py`). This is the static Dirichlet-to-Neumann map seen by the fluid, $h_{\rm eff}^{-1}=h^{-1}+r_{\rm out}\ln(r_{\rm out}/r_{\rm in})/k$ (outer surface referenced).

**Proposition 9.3 (partitioned iteration; proved for the lumped model).** Backward Euler (equal to the $N_t=0$ slab) for $C_f\dot T_f=-h(T_f-T_w)$, $C_w\dot T_w=h(T_f-T_w)$ (plus sources). Gauss–Seidel between the fluid solve (given $T_w$) and the wall solve (given $T_f$) contracts the error by exactly
$$\rho_{GS}=\frac{h\Delta t}{C_f+h\Delta t}\cdot\frac{h\Delta t}{C_w+h\Delta t}<1,\qquad\rho_{GS}\to1\ \ \text{as}\ \ \frac{h\Delta t}{\min(C_f,C_w)}\to\infty .$$
*Proof.* Iterate $T_f^{(m+1)}=\frac{C_fT_f^n+h\Delta t\,T_w^{(m)}}{C_f+h\Delta t}$, $T_w^{(m+1)}=\frac{C_wT_w^n+h\Delta t\,T_f^{(m+1)}}{C_w+h\Delta t}$; both maps are affine, so $e_w^{(m+1)}=\rho_{GS}\,e_w^{(m)}$. $\square$ (Verified to $2.5\cdot10^{-15}$ in `t5_coupling.py`. Compare M. B. Giles, *Stability analysis of numerical interface conditions in fluid–structure thermal analysis*, Int. J. Numer. Methods Fluids 25 (1997) [pages to verify].) The large slabs ($\mathrm{CFL}\gg1$), thin walls (small $C_w$) and large Biot numbers (large $h$) of reactor applications are exactly the regime $\rho_{GS}\to1$. This is the quantitative reason for the monolithic coupling of D8.

**Measured block-Jacobi factors for the slab Jacobian** (`t5_coupling.py`): rod $R=1$, $k=\rho c=1$, $N=8$, fluid $C_f'=0.5$, $G'=1$, $N_t=3$, $\Delta t=1$; $P_1=\mathrm{blockdiag}(J_{ff},J_{ww})$ (physics-split block Jacobi). $\rho(I-P_1^{-1}J)$ and $\mathrm{cond}(J)$ versus $Bi=hR/k$:

| $Bi$ | $10^{-2}$ | $10^{-1}$ | 1 | 10 | $10^2$ | $10^3$ | $10^4$ |
|---|---|---|---|---|---|---|---|
| $\rho(I-P_1^{-1}J)$ | 0.004 | 0.040 | 0.29 | 0.82 | 0.980 | 0.9979 | 0.99979 |
| cond$(J)$ | 1.9e3 | 1.9e3 | 1.9e3 | 2.0e3 | 3.2e3 | 1.9e4 | 1.9e5 |

Thin pipe wall ($[0.95,1]$, $k=16$, $\rho c=4$, $h=2000$, $N=4$, $N_t=2$): $\rho_{BJ}=0.039,0.13,0.39,0.82,0.98$ for $\Delta t=10^{-3},..,10$. Using the station block with the wall eliminated (Prop. 9.2) gives the exact station solve ($\rho=0$ for the two-block system); the Schur complement had condition number 1.8 in the thin-wall case.

**Preconditioning consequences.**
1. Keep wall DOFs inside the same unknown vector and the same Newton iteration as the fluid (no staggered sub-iteration).
2. In the block-Jacobi preconditioner of T1 the "station block" must be $[U_f;\mathbf H_w]$; factor $J_{ww}$ (dense, $\sim100$ unknowns, modified Newton may reuse it) and apply the Schur update of Prop. 9.2 to the fluid block. Cost per station: one $\sim100^3$ LU per Jacobian refresh.
3. Scaling for large $h$: write the surface closure as a flux ($\hat\Phi=-r\,q''$) and not as a penalty/Dirichlet constraint; scale wall rows by $1/(C\,|\cdot|)$ or by the diagonal (Jacobi scaling reduced $\mathrm{cond}$ from $\sim10^{4}$ to $\sim4\cdot10^2$ and made it independent of $\Delta t$ for the rod, §4).
4. Gap conductance: for $H_g\gg\sigma$ the gap face approaches perfect contact; switch to the SIP face when $H_g>10\,\sigma_f$ [threshold heuristic, not tested].
5. Surface closures with $\gamma_s=\partial q''/\partial T_s<0$ (transition boiling) make the wall block locally non-monotone; $J_{ww}$ is then not symmetric positive and the factorisation must pivot [Remark, not tested].

## 10. Implementation consequences for L5a

- **Element kernel** (once, shared by all layers): inputs $(x_a,x_b,N,\text{form})$; outputs $M_C$, stiffness $K_a$ (both via exact products), face vectors $T_j(\pm1)$, $T_j'(\pm1)/h$, trace constant $\mu_\pm$ (closed forms: axis s-element $2kN(N+1)$; off-axis via Gram solve).
- **Degrees of freedom per layer:** $N+1$ per element; the axis element is a plain Chebyshev vector in $\eta$ (no special storage); typical choices from the evidence: $N=6$–$8$ in fuel (E), $N=3$–$4$ in clad per element (1–2 elements).
- **Quadrature** $\lceil3N/2\rceil+1$ Gauss points (nonlinear $k$), or the same CGL nodes if collocated mass is accepted (not recommended for the H-form: mass must be exact).
- **Closures:** $T_s=\mathrm{ev}_{\pm1}$ of the wall element at the wetted face; single evaluation per node feeds wall and fluid.
- **Unit tests to add in C++:** (i) $T_k(2x^2-1)=T_{2k}(x)$ basis identity; (ii) Bessel-series cylinder (Bi=1,100) $<10^{-12}$ at $N=11$ (table §6); (iii) series wall resistance (§9) $<10^{-12}$; (iv) steady fuel/gap/clad with $k(T)$ against the Kirchhoff solution of `t5_steady.py` (error $1.5\cdot10^{-12}$ K at $N=8$); (v) total-enthalpy conservation to $10^{-13}$ with non-polynomial $\rho c_p$; (vi) energy identity of Prop. 6.1 to $10^{-14}$; (vii) $\sigma_f=\mu_L+\mu_R$ gives PSD $K_h$.
- **Not covered:** axial conduction (deferred), transient conjugate solutions with fluid dynamics (L5a/L8), cladding mechanics, contact models.

## 11. Verification summary

| script | checks | content |
|---|---|---|
| `t5_lifting.py` | 11 | weighted lifting reproduction (exact rational), $\ell_w=M_w^{-1}M_0\ell_0$, closed-form trace constants, $\mu=2kN(N+1)$ |
| `t5_axis.py` | 11 | $T_k(2x^2-1)=T_{2k}(x)$, eigenvalues P/E Galerkin/collocation vs dofs, conditioning, slab-operator conditioning |
| `t5_steady.py` | 5 | multilayer steady, gap conductance, Kirchhoff exact solution with $k_f=1/(A+BT)$, $k_c=c_0+c_1T$, collocation vs exact quadrature, $h$-convergence, energy balance |
| `t5_transient.py` | 9 | Bessel-series cylinder ($Bi=1,100$), time order, two-element mesh, manufactured multilayer solution with gap |
| `t5_stability.py` | 24 | SIP coercivity, time-DG energy identity, $L_\tau$ identity, enthalpy conservation H-form vs T-form, entropy observation |
| `t5_coupling.py` | 7 | wall resistance, two-layer SIP contact, gap in series, Gauss–Seidel factor, block-Jacobi factor, Schur complement |
| `t5_source.py` | 3 | radial source shape normalisation |

Run: `python3 -m venv /tmp/t5venv && /tmp/t5venv/bin/pip install sympy mpmath numpy scipy && /tmp/t5venv/bin/python docs/theory/checks/t5_run_all.py` (about four minutes; `t5_stability.py` ~165 s and `t5_transient.py` ~75 s dominate).

## 12. Open items and risks

1. Prop. 5.2 is quoted for the elliptic constant-coefficient setting; the variable-coefficient / space-time statement is untested analytically (measured order $N+1$ only).
2. Conj. 7.3 (nonlinear entropy stability) is unproved; only the conservation (Prop. 7.1) and frozen-coefficient stability (Prop. 6.1) are.
3. Closure evaluation at the surface trace couples wall and fluid steeply for large Biot; the Schur/preconditioner claims (§9) are measured on lumped fluid models, not yet on the full BN Jacobian.
4. Penalty threshold: proved $\sigma=\mu_L+\mu_R$; numerical experience says half would do; keep the proved value.
5. E-element spectral radius is $\sim2\times$ larger than P at equal $N$; harmless for the implicit solver, relevant if explicit stages are ever used for the wall.
6. $T\!\to\!H$ inversion near tabulated property discontinuities (phase change in the wall material) is non-smooth; the Chebyshev convergence claims assume smooth $\rho c_p$.

## References

- H. S. Carslaw, J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed., Oxford University Press, 1959 (cylinder Bessel-series solutions; chapter to verify).
- J. P. Boyd, *Chebyshev and Fourier Spectral Methods*, 2nd ed., Dover, 2001 (pole/parity treatment for polar and cylindrical coordinates; chapter to verify).
- B. Fornberg, *A Practical Guide to Pseudospectral Methods*, Cambridge University Press, 1996 (cylindrical coordinates; section to verify).
- N. E. Todreas, M. S. Kazimi, *Nuclear Systems*, (fuel-rod conduction, gap conductance; volume/chapter to verify).
- D. N. Arnold, F. Brezzi, B. Cockburn, L. D. Marini, Unified analysis of discontinuous Galerkin methods for elliptic problems, SIAM J. Numer. Anal. 39 (2002) 1749–1779.
- B. Cockburn, C.-W. Shu, The local discontinuous Galerkin method for time-dependent convection-diffusion systems, SIAM J. Numer. Anal. 35 (1998) 2440–2463.
- H. Whitney, Differentiable even functions, Duke Math. J. 10 (1943) [pages to verify].
- L. N. Trefethen, *Approximation Theory and Approximation Practice*, SIAM, 2013.
- M. B. Giles, Stability analysis of numerical interface conditions in fluid–structure thermal analysis, Int. J. Numer. Methods Fluids 25 (1997) [pages to verify].
- M. Abramowitz, I. A. Stegun, *Handbook of Mathematical Functions*, Ch. 22 (Jacobi polynomials) [entries to verify].
- Companion chapters: T1 (issue #6) and the Chebyshev algebra contract (issue #1) for $\ell^\pm$, $L_\tau$, slab residual.
