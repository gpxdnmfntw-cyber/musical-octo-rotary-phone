# T1 — Space-time Chebyshev DG for path-conservative systems

*Status: complete draft for review (issue #6). Needed by L0-D (#4) and L1.*
*Checks: `docs/theory/checks/t1_*.py` (run instructions in `docs/theory/README.md`; Section 12 maps checks to statements).*

This chapter is the mathematical reference for the implicit space-time discontinuous Galerkin (DG)
discretization: Chebyshev trial spaces with Chebyshev–Gauss–Lobatto (CGL) nodes, unweighted $L^2$
Galerkin testing realized by Legendre-test lifting (a mass-matrix-free strong form), path-conservative
fluctuations at spatial faces, upwind coupling at time faces, exact integration in coefficient space
("quadrature-free"), and slab-by-slab solution by Jacobian-free Newton–Krylov (KINSOL). Section 8 is
the **implementation contract** (binding signs and formulas); Section 9 lists the verification tests
that follow from the theory.

**Scope.** One space dimension (arc length $s$ along a pipe centerline), affine elements, fixed mesh
within a slab. Physics (Baer–Nunziato closures, admissibility of paths, $\partial_sA$ well-balancing,
low-Mach fluctuations, vanishing phases) belongs to T2 (#7); only structural consequences are recorded
here.

**Notation alignment with `stdg::cheb` (L0-A, `include/stdg/cheb/`).** $\ell^\pm$ = `lift_plus` /
`lift_minus`; $L_\tau=D+\ell^-(e^-)^T$ = `time_dg_operator`; the library's slab solve
$u=L_\tau^{-1}(f+\ell^-u_{\rm prev})$ is (4.1) below; $\Pi_N$ = `l2_project` (`projection.hpp`,
merged in #26; unweighted $L^2$ projection realized with the Legendre test space inside `stdg::cheb`).

**Representation (PLAN.md D15, "Chebyshev throughout").** Every representation in this chapter — unknowns,
traces, fluctuations as functions of $\tau$, products, projections, previous-slab traces — is a Chebyshev
series (or its values at CGL nodes). Legendre polynomials appear **only** as the test space of the
unweighted $L^2$ Galerkin method, i.e. inside the `stdg::cheb` operators $\ell^\pm$ and $\Pi_N$ (Props 2.2,
2.3), never as stored or exchanged data. Gauss–Legendre quadrature appears only in the check scripts, as an
independent reference.

## Contents

0. [Summary of results](#0-summary-of-results)
1. [Setting](#1-setting)
2. [Lifting, strong form, weak form, and the inner product](#2-lifting-strong-form-weak-form-and-the-inner-product)
3. [Path-conservative fluctuations and conservation](#3-path-conservative-fluctuations-and-conservation)
4. [Upwind DG in time](#4-upwind-dg-in-time)
5. [The slab residual, its Jacobian, and preconditioning](#5-the-slab-residual-its-jacobian-and-preconditioning)
6. [Nonlinear terms: exact products, collocation, aliasing, SBP](#6-nonlinear-terms-exact-products-collocation-aliasing-sbp)
7. [Linear stability and convergence](#7-linear-stability-and-convergence)
8. [Implementation contract](#8-implementation-contract)
9. [Test cases for L0-D and L1](#9-test-cases-for-l0-d-and-l1)
10. [Open questions and risks](#10-open-questions-and-risks)
11. [References](#11-references)
12. [Check scripts](#12-check-scripts)

## 0. Summary of results

| Label | Statement (short) | Status | Check |
|---|---|---|---|
| Prop 2.2 | $\ell^+=\tfrac12(P_N'+P_{N+1}')$, $\ell^-=\tfrac{(-1)^N}{2}(P_{N+1}'-P_N')$, lifting property, $\ell^\pm(\pm1)=(N+1)^2/2$ | proved | `t1_lifting.py` |
| Prop 2.3 | Chebyshev trial + Legendre test $\equiv$ unweighted Galerkin; no mass matrix at run time | proved | `t1_lifting.py` |
| Prop 2.5 | Chebyshev-*weighted* Galerkin violates conservation by $(1-c_N)\sum[f]$, $c_N=\frac{2}{\pi(2\lfloor N/2\rfloor+1)}\to0$ | proved | `t1_lifting.py` |
| Prop 2.6 | Strong and weak forms (same flux representation and fluctuations) give identical discrete solutions, space and time | proved | `t1_strong_weak.py` |
| Prop 3.3 | Element balance with a single-valued numerical flux under (H); exact conservation of $\sum_i\int u_i$; four ways to violate (H) | proved | `t1_conservation.py`, `t1_path_integral.py` |
| Prop 3.4 | Every $c^Tq$ with $c^TB\equiv0$, $c^TS\equiv0$ is conserved | proved | `t1_conservation.py` |
| Prop 3.8 | Primitive-linear path + closures linear in primitives: NCP path integral is a cubic in $\sigma$; Simpson closed form is exact | proved | `t1_path_integral.py` |
| Prop 4.2 | Slab-end factor of upwind time DG $=R_{N,N+1}(z)$ | proved; verified $N\le6$ | `t1_time_dg.py` |
| Prop 4.3 | A- and L-stability, energy identity | proved | `t1_time_dg.py` |
| Prop 4.4 | Uniform in-slab order $N+1$ (stage order $N$ in the Hairer–Wanner convention); slab-end order $2N+1$ (exact integration) | proved (linear) / cited (nonlinear) | `t1_time_dg.py` |
| Rem 4.6 | Collocation in time: slab-end order $N+1$ ($N$ odd) / $N+2$ ($N$ even); exact products/padding restore $\ge2N+1$ | numerical + explanation | `t1_time_dg.py` |
| Rem 4.7 | Stiff (Prothero–Robinson) order reduction to $N+1$ with projected ($\Pi_N$) forcing; CGL-collocated forcing is far more accurate at slab ends | numerical + explanation | `t1_time_dg.py` |
| Prop 5.2 | Jacobian: dense element blocks $m(N+1)^2$, face couplings of rank $\le m(N+1)$, slabs sequential | proved | `t1_spacetime_linear.py` |
| Rem 5.4 | Element-block-Jacobi degrades with the wave CFL (growth seen for CFL 4–16) and at low Mach; larger cases hit the GMRES finite-termination cap | analysis + numerical | `t1_spacetime_linear.py` |
| Rem 5.5 | Block-tridiagonal line solve reproduces the dense solve (non-periodic chain) | numerical | `t1_spacetime_linear.py` |
| Prop 6.1 | CGL aliasing $T_{2pN\pm j}\mapsto T_j$ | proved | `t1_collocation.py` |
| Prop 6.3 | No diagonal-norm SBP operator on $N+1$ CGL nodes for $N\ge3$ | proved | `t1_collocation.py` |
| Prop 6.4 | Exact integration square-entropy stable (cited); collocation not | cited + numerical | `t1_collocation.py` |
| Prop 6.5 | What is conserved under collocation; Lax–Wendroff form | proved (LW: sketch) | `t1_conservation.py` |
| Prop 6.6 | $\lVert\mathcal I_Ng-\Pi_Ng\rVert=O(h^{N+1})$; Clenshaw–Curtis defects; truncation defect | proved from cited estimates | `t1_conservation.py` |
| Prop 6.8 | Exact products: (H) with exact flux traces in the fluctuations $\Rightarrow$ conservation (sufficiency); necessity only for the $\tau$-integrals of the trace representations | proved | `t1_path_integral.py` |
| Prop 7.1 | Space-time energy identity for upwind fluctuations, any $\Delta t$ | proved | `t1_spacetime_linear.py` |
| Prop 7.2 | Constant coefficients: slab-end map $=R_{N,N+1}(\Delta t\,L_h)$ | proved | `t1_spacetime_linear.py` |
| Rem 7.3 | Measured orders $\ge N+1$ at CFL 0.5 and 10 | numerical | `t1_spacetime_linear.py` |

## 1. Setting

### 1.1 Equations

$$
\partial_t q+\partial_s f(q)+B(q)\,\partial_s q=S(q),\qquad q(s,t)\in\Omega\subset\mathbb R^m ,
\tag{1.1}
$$
with flux $f$, non-conservative matrix $B$, source $S$; $A(q):=f'(q)+B(q)$ is assumed diagonalizable
with real eigenvalues on $\Omega$ (fails at BN resonance; T2). The area-averaged n-phase model of
`PLAN.md` §2 is of this form with $A(s)$ appended to $q$ ($\partial_tA=0$), so that
$\alpha_kp_k\partial_sA$ and $P_{kl}\partial_s\alpha_l$ are entries of $B(q)\partial_sq$.

### 1.2 Mesh, reference element, spaces

**Definition 1.1 (space-time element).** $s_{1/2}<\dots<s_{K+1/2}$, $\Delta s_i=s_{i+1/2}-s_{i-1/2}$;
slabs $[t^n,t^{n+1}]$, $\Delta t=t^{n+1}-t^n$. $K_i^n=[s_{i-1/2},s_{i+1/2}]\times[t^n,t^{n+1}]$ is the
image of $\hat K=[-1,1]^2\ni(\xi,\tau)$ under
$$
s=s_{i-1/2}+\tfrac{\Delta s_i}{2}(1+\xi),\qquad t=t^n+\tfrac{\Delta t}{2}(1+\tau).
\tag{1.2}
$$
$\xi=-1$: left face; $\xi=+1$: right face; $\tau=-1$: inflow time face; $\tau=+1$: outflow time face.
$\nu_i:=\Delta t/\Delta s_i$; the CFL number is $\nu_i\max|\lambda(A)|$.

**Definition 1.2 (spaces, operators).** $V_N=P_N(\xi)\otimes P_N(\tau)$; $u|_{K_i^n}\in V_N^m$ in
Chebyshev coordinates $u=\sum_{j,k}\hat u_{kj}T_j(\xi)T_k(\tau)$ (array $[k][j]$, $\xi$ fastest). CGL
nodes $x_k=\cos(\pi k/N)$, $k=0..N$, **descending** ($x_0=+1$, $x_N=-1$). $\mathcal I_N$: interpolation
at the (tensor) CGL nodes (DCT-I). $\Pi_N$: orthogonal projection onto $P_N$ (resp. $V_N$) in
**unweighted** $L^2$. Traces: $p(+1)=\sum_j\hat p_j$, $p(-1)=\sum_j(-1)^j\hat p_j$. $h$: generic
element size.

## 2. Lifting, strong form, weak form, and the inner product

### 2.1 Lifting operators

**Definition 2.1.** $\ell^\pm\in P_N$ is the Riesz representer of evaluation at $\pm1$ in
$(P_N,\langle\cdot,\cdot\rangle_{L^2(-1,1)})$:
$$
\int_{-1}^1\ell^\pm\,p\,d\xi=p(\pm1)\qquad\forall p\in P_N.
\tag{2.1}
$$

**Proposition 2.2 (closed forms; proved here).**
$$
\ell^\pm=\sum_{j=0}^N\tfrac{2j+1}{2}(\pm1)^jP_j,\quad
\ell^+=\tfrac12\big(P_N'+P_{N+1}'\big),\quad
\ell^-=\tfrac{(-1)^N}{2}\big(P_{N+1}'-P_N'\big),\quad \ell^-(\xi)=\ell^+(-\xi),
$$
$$
\ell^+(1)=\ell^-(-1)=\tfrac{(N+1)^2}{2},\qquad \ell^+(-1)=\ell^-(1)=(-1)^N\tfrac{N+1}{2},
\qquad \int_{-1}^1\ell^\pm\,d\xi=1 .
$$
In Chebyshev coefficients $\hat\ell^\pm=M^{-1}\big(T_j(\pm1)\big)_j$, $M_{ij}=\int T_iT_j$, and
$\hat\ell^-_j=(-1)^j\hat\ell^+_j$.

*Proof.* With $\ell^\pm=\sum_ja_jP_j$, testing (2.1) with $P_k$ gives $a_k\frac{2}{2k+1}=(\pm1)^k$.
The identity $(2j+1)P_j=P_{j+1}'-P_{j-1}'$ ($P_{-1}:=0$) telescopes to
$\sum_{j=0}^N(2j+1)P_j=P_{N+1}'+P_N'$. From $P_n'(-\xi)=(-1)^{n+1}P_n'(\xi)$,
$\ell^+(-\xi)=\tfrac12\big((-1)^{N+1}P_N'+(-1)^NP_{N+1}'\big)$, which is the stated $\ell^-$ and equals
$\sum_j\frac{2j+1}{2}(-1)^jP_j$ since $P_j(-\xi)=(-1)^jP_j(\xi)$. Endpoint values are
$\sum_j\frac{2j+1}{2}=\frac{(N+1)^2}{2}$ and $\sum_j\frac{2j+1}{2}(-1)^j=(-1)^N\frac{N+1}{2}$. Test (2.1)
with $p=1$ and with $T_i$; parity gives the sign relation. $\square$

*Check:* `t1_lifting.py` (exact rationals, $N=1..12$; e.g. $\hat\ell^+=(\tfrac98,\tfrac32,\tfrac{15}{8})$
for $N=2$). *Remark:* up to sign, $\ell^\pm$ are derivatives of the Radau polynomials, i.e. the
$g_{DG}$ correction functions of flux reconstruction (Huynh 2007); $\ell^\pm(\pm1)=(N+1)^2/2$ is the
$O(N^2)$ face-penalty scaling.

### 2.2 Galerkin formulation and strong form

Let $\mathcal P$ denote the representation of a nonlinear term in $V_N$-compatible form: either
$\mathcal P=\mathcal I_N$ (CGL interpolation; non-polynomial terms) or $\mathcal P=$ "exact"
(the exact polynomial, for polynomial nonlinearities, followed by $\Pi_N$ where a result must lie in
$V_N$); see Section 6.4 for which is used where. The space-time DG method is: for all $v\in V_N$
(componentwise),
$$
\int_{K_i^n} v\Big(\partial_tu+\partial_s\mathcal Pf(u)+\mathcal P\big(B(u)\partial_su\big)-\mathcal PS(u)\Big)\,ds\,dt
+\int_{s_{i-1/2}}^{s_{i+1/2}}v(s,t^n_+)\,\big[u(s,t^n_+)-u(s,t^n_-)\big]\,ds
$$
$$
+\int_{t^n}^{t^{n+1}}\Big(v(s_{i+1/2}^-,t)\,\mathcal D^-_{i+1/2}(t)+v(s_{i-1/2}^+,t)\,\mathcal D^+_{i-1/2}(t)\Big)\,dt=0,
\tag{2.2}
$$
where $u(\cdot,t^n_-)$ is the previous slab's outflow trace (upwind in time) and $\mathcal D^\mp$ are
the face fluctuations as functions of $\tau$, assembled per Section 3 (in the purely collocated case
$\mathcal D^\mp=\mathcal I^\tau_ND^\mp$, the CGL-$\tau$ interpolant of pointwise fluctuations).
In $\mathcal P(B(u)\partial_su)$ the derivative is the exact polynomial derivative.

**Proposition 2.3 (Legendre-test equivalence; mass-matrix-free strong form; proved here).** Every
term of (2.2) has the form $\int_{\hat K}vR$ with $R\in V_N$. Hence (2.2) is equivalent to the
vanishing of the **Chebyshev coefficients** of
$$
\begin{aligned}
\mathcal R_i(u)={}&\partial_\tau u+\ell^-(\tau)\big[u(\xi,-1)-u^{n-1}_i(\xi,+1)\big]\\
&+\nu_i\Big[\Pi_N\partial_\xi\mathcal Pf(u)+\Pi_N\mathcal P\big(B(u)\partial_\xi u\big)
+\ell^+(\xi)\,\Pi^\tau_N\mathcal D^-_{i+1/2}(\tau)+\ell^-(\xi)\,\Pi^\tau_N\mathcal D^+_{i-1/2}(\tau)\Big]
-\tfrac{\Delta t}{2}\,\Pi_N\mathcal PS(u)
\end{aligned}
\tag{2.3}
$$
($\Pi_N$ acts as the identity on terms already in $V_N$, e.g. everything in the collocated case;
$\mathcal R_i$ has the units of $q$). **Order of operations (binding).** In $\Pi_N\partial_\xi\mathcal Pf$ and
$\Pi_N\mathcal P(B\partial_\xi u)$ the $\xi$-derivative acts on the **unprojected** exact product (degree $2N$ in
$\xi$ for a quadratic nonlinearity), and $\Pi_N$ in $\xi$ is applied **last**; $\partial_\xi\Pi_N\mathcal Pf\ne\Pi_N\partial_\xi\mathcal Pf$
in general, and the former breaks conservation (fourth failure mode after Prop 3.3). The projection in $\tau$
commutes with $\partial_\xi$ and may be applied at any stage. Testing with Chebyshev, Legendre, or any basis of $V_N$ gives
equivalent algebraic systems: $(M\otimes M)\hat{\mathcal R}=0$ resp. a Legendre-diagonal system,
both equivalent to $\hat{\mathcal R}=0$.

*Proof.* Map (2.2) with (1.2): $ds\,dt=\frac{\Delta s\Delta t}{4}d\xi d\tau$,
$\partial_t=\frac2{\Delta t}\partial_\tau$, $\partial_s=\frac2{\Delta s}\partial_\xi$, face measures
$\frac{\Delta s}2d\xi$, $\frac{\Delta t}2d\tau$. For $v\in V_N$ and any integrable $g$,
$\int vg=\int v\Pi_Ng$. For a face term, $\int_{-1}^1v(1,\tau)g(\tau)d\tau=\int_{-1}^1v(1,\tau)\Pi^\tau_Ng\,d\tau
=\int_{\hat K}v\,\ell^+(\xi)\,\Pi^\tau_Ng(\tau)$ by (2.1) in $\xi$ for each $\tau$; likewise for the
left face and for the time face ($\ell^-(\tau)$; the bracket is already in $P_N(\xi)$). Multiplying by
$\frac{4}{\Delta s\Delta t}\cdot\frac{\Delta t}{2}$ gives $\int_{\hat K}v\mathcal R_i=0$ $\forall v\in V_N$
with $\mathcal R_i\in V_N$; take $v=\mathcal R_i$. The test matrices are nonsingular ($M\otimes M$ SPD;
$\hat p\mapsto(\int P_ip)_i$ triangular). $\square$ *Check:* `t1_lifting.py`.

**Remark 2.4 (norms seen by KINSOL).** $\|R\|^2_{L^2(-1,1)}=\hat R^TM\hat R$,
$\lambda(M)\subset[\lambda_{\min},2.3221]$, $\lambda_{\min}\approx0.61,0.37,0.27,0.21,0.14,0.11$ for
$N=2,4,6,8,12,16$ (observed $\mathrm{cond}(M)\le1.5N+2$). Coefficient norms are equivalent to $L^2$ norms
within a factor $\le5$ per direction for $N\le16$; no mass weighting of KINSOL norms is needed;
component scaling (`uscale`/`fscale`) is.

### 2.3 Strong or weak form?

**The scheme is a strong form with lifting** (2.3): volume terms are differentiated, not integrated by
parts, and face/time-face terms enter through $\ell^\pm$. Because every volume integral is exact in
coefficient space, this choice is immaterial for the discrete solution:

**Proposition 2.6 (strong = weak; proved here).** Fix the flux representation $\mathcal Pf$ (CGL
interpolant, or exact polynomial) and the face fluctuations. Write
$\Phi^-_{i+1/2}:=\mathcal P^\tau f(q_L)+\mathcal D^-_{i+1/2}$ and $\Phi^+_{i-1/2}:=\mathcal P^\tau f(q_R)-\mathcal D^+_{i-1/2}$,
where $\mathcal P^\tau f(q_L)$ is the trace of $\mathcal Pf$ on the face. The weak form
$$
\int_{\hat K}\Big(-\partial_\tau v\,u-\nu_i\,\partial_\xi v\,\mathcal Pf\Big)
+\int_{-1}^1\big(v(\xi,1)u(\xi,1)-v(\xi,-1)u^{n-1}(\xi,1)\big)d\xi
+\nu_i\int_{-1}^1\big(v(1,\tau)\Phi^-_{i+1/2}-v(-1,\tau)\Phi^+_{i-1/2}\big)d\tau=0
$$
(conservative part; non-conservative and source terms are identical in both forms) has the same
solutions as (2.3). In time, the weak form is the classical upwind form "$v(1)u(1)-v(-1)u_{\rm prev}$".

*Proof.* For $v\in V_N$ and polynomial $\mathcal Pf$, integration by parts is an identity between
exactly evaluated integrals: $\int v\,\partial_\xi\mathcal Pf=[v\,\mathcal Pf]_{-1}^{1}-\int\partial_\xi v\,\mathcal Pf$.
Insert $(\mathcal Pf)(\pm1,\tau)=\mathcal P^\tau f(q_{L/R})$ and the definitions of $\Phi^\pm$:
$v(1)\mathcal P^\tau f(q_L)+v(1)\mathcal D^-=v(1)\Phi^-$ and
$-v(-1)\mathcal P^\tau f(q_R)+v(-1)\mathcal D^+=-v(-1)\Phi^+$. In time,
$\int v\partial_\tau u+v(-1)(u(-1)-u_{\rm prev})=v(1)u(1)-v(-1)u_{\rm prev}-\int\partial_\tau v\,u$. $\square$

For the collocated case, $\mathcal P^\tau f(q_L)$ is the CGL-$\tau$ interpolant of the pointwise trace
flux — which is the restriction of $\mathcal I_Nf$ to $\xi=1$ **because CGL contains the endpoints**;
for the exact case it is the exact trace. *Check:* `t1_strong_weak.py` (Burgers, Rusanov, random
space-time state, random neighbours and previous slab; weak moments computed independently by
Gauss–Legendre quadrature equal $(M\otimes M)\hat{\mathcal R}$ to $\le3\cdot10^{-14}$ for $N=1..8$).

**Remark 2.7 (where strong/weak equivalence fails, and why it does not here).**
1. With *inexact* quadrature of the Galerkin integrands, integration by parts holds discretely only if
   the rule is exact on the products involved or the nodal derivative and quadrature satisfy SBP.
   Kopriva & Gassner (2010) show that the integrate-once and integrate-twice forms are algebraically
   equivalent with **either Gauss or Gauss–Lobatto** quadrature when global polynomial interpolants of
   the solution and fluxes are used within the elements (checked against the published abstract).
   For LGL nodes the mechanism is diagonal-norm SBP with the LGL weights. On CGL nodes neither mechanism
   is available in general: the $(N+1)$-point Clenshaw–Curtis rule is exact only to degree $N$ / $N+1$
   (odd/even $N$), below the degree $2N-1$ of $v\,\partial_\xi\mathcal I_Nf$, and **no** diagonal-norm SBP
   operator exists for $N\ge3$ (Prop. 6.3); so a CGL-*quadrature* DG would in general make strong and weak
   forms different schemes (our statement, not taken from Kopriva & Gassner). We avoid this entirely: no
   quadrature is applied to any Galerkin integrand (Section 2.5).
2. *Non-conservative products have no weak form.* $B(u)\partial_su$ cannot be integrated by parts
   (there is no $G$ with $\partial_sG(u)=B(u)\partial_su$ unless $B$ is a Jacobian), and across
   discontinuities it is defined only through a path (DLM). Path-conservative DG is therefore
   necessarily in strong form in the NCP term: volume integral of $v\,B\partial_su$ on smooth element
   interiors plus path-defined face terms (Rhebergen, Bokhove & van der Vegt 2008, who state the
   weak/strong mixed form for the conservative part and the volume NCP term).
3. T5 (radial conduction) will use a primal weak (symmetric interior penalty) form for the diffusion
   operator — also with exact integration in coefficient space; strong/weak considerations there
   concern the penalty and consistency terms, not quadrature.

### 2.4 Why the Chebyshev-weighted inner product is rejected

**Proposition 2.5 (proved here).** Replace (2.1) by its $L^2_w$ counterpart, $w=(1-\xi^2)^{-1/2}$,
$\ell^\pm_w=\sum_{j=0}^N\frac{2}{\pi c_j}(\pm1)^jT_j$ ($c_0=2$, $c_j=1$), and project volume terms in
$L^2_w$. For $B=0$, $S=0$, a periodic mesh, $D^-=\hat F-f(u_L)$, $D^+=f(u_R)-\hat F$:
$$
\frac{d}{dt}\sum_i\int_{s_{i-1/2}}^{s_{i+1/2}}u\,ds=(1-c_N)\sum_{\text{faces}}\big(f(u_R)-f(u_L)\big),\qquad
c_N:=\int_{-1}^1\ell^+_w\,d\xi=\frac{2}{\pi(2\lfloor N/2\rfloor+1)}\xrightarrow[N\to\infty]{}0 .
$$
The mean update is not in flux-difference form, and the defect is $O(1)$ at every discontinuity of the
discrete solution, for every $N$.

*Proof.* The $L^2_w$-projection of $\partial_\xi\mathcal I_Nf\in P_{N-1}$ is the identity, so
$\partial_tu=-\frac2{\Delta s}(\partial_\xi\mathcal I_Nf+\ell^+_wD^-+\ell^-_wD^+)$. Integrate (unweighted), use
$\int\ell^-_w=\int\ell^+_w=c_N$ and $(\mathcal I_Nf)(\pm1)=f(u(\pm1))$:
$\frac{\Delta s}{2}\frac{d}{dt}\int u=-[f(u_{i,R})-f(u_{i,L})]-c_N(\hat F_{i+1/2}-f(u_{i,R})+f(u_{i,L})-\hat F_{i-1/2})$;
sum over a periodic mesh and regroup by faces. With $\int T_j=\frac{2}{1-j^2}$ ($j$ even) and
$\sum_{m=1}^M\frac{1}{4m^2-1}=\frac{M}{2M+1}$: $c_N=\frac2\pi(1-\frac{2M}{2M+1})$, $M=\lfloor N/2\rfloor$. $\square$

Interpretation: $c_N=\langle\ell^+_w,\sqrt{1-\xi^2}\rangle_w$ approximates the value of
$\sqrt{1-\xi^2}$ at $\xi=1$, i.e. $0$; the weighted lifting deposits a vanishing fraction of the face flux
into the element mean. The Lax–Wendroff hypothesis fails and shocks move at wrong speeds; the same
argument in $\tau$ shows that a weighted time test carries only $c_N$ of the time-face jump into the
slab mean. *Check:* `t1_lifting.py` (exact $c_N$, $N\le12$; semi-discrete Burgers defect reproduced to
$10^{-12}$, unweighted $4\cdot10^{-15}$). **Binding:** all Galerkin integrals are unweighted;
Chebyshev coefficients are coordinates only.

### 2.5 What "quadrature-free" means here

**Definition 2.8.** The scheme is *quadrature-free* in the sense of Atkins & Shu (1998): (i) every linear
operator (derivatives, traces, lifting, $L_\tau$, products of known polynomials, $\Pi_N$) and every
integral of a polynomial is evaluated **exactly** in coefficient space (Chebyshev integrals
$\int T_j=\frac{2}{1-j^2}$, product formula $T_iT_j=\frac12(T_{i+j}+T_{|i-j|})$); (ii) polynomial
nonlinearities are formed as exact polynomial products (Section 6.4); (iii) genuinely non-polynomial
terms (EOS, $u=m/\rho$, $\sqrt{\cdot}$, wave-speed bounds) enter only through CGL interpolation
$\mathcal I_N$ followed by exact operations; (iv) no quadrature rule is applied to any weak-form
integrand.

**Remark 2.9 (it is not quadrature in disguise).** $\int\mathcal I_N(g)\,\varphi$ (exact) equals
Clenshaw–Curtis quadrature of $g\varphi$ only when $\deg(\mathcal I_Ng\,\varphi)$ does not exceed the CC
exactness degree ($N$ for odd $N$, $N+1$ for even $N$), i.e. essentially only for $\varphi=1$ — which
is exactly why the *mean* (conservation) is governed by Clenshaw–Curtis sums (Prop. 3.3) while the
higher moments are not. For $\varphi=T_N$, $N=4$, $g=e^{\sin2\xi}$: $-0.4147$ (exact) vs $-0.6384$
(CC). *Check:* `t1_strong_weak.py`.

**Remark 2.10 (matrix-free).** The global Jacobian is never formed: KINSOL uses Jacobian-vector
products (finite differences of $\mathcal F$, or analytic directional derivatives). Stored matrices are
the fixed reference operators ($D$, $\hat\ell^\pm$, $L_\tau$, DCT matrices, $\Pi$-matrices) and the
element-block (or line) preconditioner matrices.

## 3. Path-conservative fluctuations and conservation

### 3.1 Paths and fluctuations

**Definition 3.1 (path; Dal Maso–LeFloch–Murat 1995).** A family of Lipschitz paths
$\psi:[0,1]\times\Omega\times\Omega\to\Omega$, $\psi(0)=q_L$, $\psi(1)=q_R$, $\psi(\sigma;q,q)=q$, with the
DLM regularity conditions. Across a discontinuity the non-conservative product is the Dirac measure
with mass $\int_0^1B(\psi)\partial_\sigma\psi\,d\sigma$. The path may be specified in any set of
variables $w$ with $q=q(w)$ a diffeomorphism: $\psi(\sigma)=q(\omega(\sigma))$.

**Definition 3.2 (path-consistent fluctuations; Parés 2006).** Lipschitz $D^\pm(q_L,q_R)$ with
$D^\pm(q,q)=0$ and
$$
D^-+D^+=\int_0^1A(\psi)\,\partial_\sigma\psi\,d\sigma=f(q_R)-f(q_L)+\mathcal N(q_L,q_R),\qquad
\mathcal N:=\int_0^1B(\psi)\,\partial_\sigma\psi\,d\sigma .
\tag{3.1}
$$
The conservative part is path-independent and **must be evaluated as the exact flux difference**
(Remark 3.5). **Sign convention (binding).** At face $i+\frac12$: $q_L=u_i(\xi{=}{+}1)$,
$q_R=u_{i+1}(\xi{=}{-}1)$; $D^-_{i+1/2}$ is added to element $i$ with $+\nu_i\ell^+(\xi)$;
$D^+_{i+1/2}$ to element $i+1$ with $+\nu_{i+1}\ell^-(\xi)$. Conservation law: $D^-=\hat F-f(q_L)$,
$D^+=f(q_R)-\hat F$. Path-conservative Rusanov:
$$
D^\pm=\tfrac12\Big(f(q_R)-f(q_L)+\mathcal N(q_L,q_R)\pm s_{\max}\,(q_R-q_L)\Big),
\tag{3.2}
$$
$s_{\max}\ge$ spectral radius of $A$ along the path. Constant-coefficient upwind:
$D^\pm=A^\pm(q_R-q_L)$. (Low-Mach-corrected dissipation: T2.)

**Remark 3.5 (binding).** Computing the conservative part as a quadrature of $f'(\psi)\partial_\sigma\psi$
breaks conservation: with one-point quadrature for $f=u^4/4$, `t1_conservation.py` measures
$\frac{d}{dt}\sum\int u=46$ on random data, vs $10^{-13}$ with the exact difference.

### 3.2 The non-conservative path integral in closed form

**Proposition 3.8 (proved here).** Let the path be linear in primitive variables
$w=(\alpha_k,\rho_k,u_k,p_k,A)$: $w(\sigma)=w_L+\sigma(w_R-w_L)$, and let the interface closures
$u_I$, $P_{kl}$, $V_{kl}$ be affine functions of $w$ (e.g. $u_I=u_1$, $p_I=p_2$ for two-phase BN, or
fixed linear combinations). Then each non-conservative integrand of the area-averaged BN system
(`PLAN.md` §2),
$$
u_I\,\partial_\sigma\alpha_k,\qquad -A\textstyle\sum_lP_{kl}\,\partial_\sigma\alpha_l-\alpha_kp_k\,\partial_\sigma A,\qquad
-A\textstyle\sum_lP_{kl}V_{kl}\,\partial_\sigma\alpha_l ,
$$
is a polynomial of degree $\le3$ in $\sigma$ ($\partial_\sigma\alpha_l=\Delta\alpha_l$, $\partial_\sigma A=\Delta A$
are constants; the coefficients are products of at most three affine functions), and therefore
$$
\mathcal N(q_L,q_R)=\tfrac16\big(\beta(0)+4\beta(\tfrac12)+\beta(1)\big),\qquad
\beta(\sigma):=\text{the integrand evaluated at }w(\sigma),
\tag{3.3}
$$
exactly (Simpson's rule is exact for cubics). No EOS evaluation along the path is needed, because
pressures are path variables; the EOS enters only through $f(q_L)$, $f(q_R)$ and $s_{\max}$.

*Proof.* Degree count as stated; Simpson's rule integrates $1,\sigma,\sigma^2,\sigma^3$ on $[0,1]$
exactly. $\square$ The "$\partial_\sigma\alpha$ is constant" step uses that $\alpha$ (not $\alpha\rho$) is a path
variable. *Check:* `t1_path_integral.py` (3-phase BN with random affine closures, 20 random state pairs:
(3.3) agrees with 30-digit quadrature to $1.3\cdot10^{-14}$; counter-checks: linear path in conservative
variables ($u=m/(\alpha\rho)$ rational in $\sigma$) gives a $3\cdot10^{-2}$ Simpson error; a mass-weighted
$u_I$ gives $3\cdot10^{-3}$).

**Remark 3.9.** (a) The choice of path is a modelling decision; its physical admissibility (consistency
with the LD-field Riemann invariants, entropy) is assessed in T2 (#7). (b) If a closure is non-polynomial
in every reasonable choice of path variables (mass-weighted $u_I=\sum\alpha_k\rho_ku_k/\sum\alpha_k\rho_k$,
EOS-dependent $P_I$), the fallback is Chebyshev interpolation in $\sigma$ followed by exact integration
(= Clenshaw–Curtis): it converges spectrally and costs only face evaluations (mass-weighted $u_I$:
relative error $5\cdot10^{-11}$, $4\cdot10^{-15}$ with 5 resp. 9 nodes). This is the **only** place an
interpolatory rule integrates a nonlinear function.

### 3.3 Conservation

**Proposition 3.3 (element balance; proved here).** Let $B\equiv0$, $S\equiv0$ and let $u$ solve
$\mathcal R_i(u)=0$ for all $i$. Assume **(H)**: on each face the flux-trace terms inside the
fluctuations are represented with the same operator as the trace of the volume flux, i.e. the face
contributions are $\mathcal D^-_{i+1/2}=\Phi_{i+1/2}-\mathcal P^\tau f(q_L)$ and
$\mathcal D^+_{i+1/2}=\mathcal P^\tau f(q_R)-\Phi_{i+1/2}$ with one single-valued function
$\Phi_{i+1/2}(\tau)$ (the numerical flux). Then
$$
\frac{\Delta s_i}{2}\int_{-1}^1\big[u_i(\xi,1)-u_i^{n-1}(\xi,1)\big]d\xi
+\frac{\Delta t}{2}\int_{-1}^1\big(\Phi_{i+1/2}-\Phi_{i-1/2}\big)d\tau=0,
\tag{3.4}
$$
and $\sum_i\int u(s,t^{n+1}_-)\,ds=\sum_i\int u(s,t^n_-)\,ds$ (periodic mesh; otherwise up to boundary
fluxes) exactly, for any $\Delta t$. In the fully collocated case,
$\Phi=\mathcal I^\tau_N\hat F$ and $\int\Phi\,d\tau=\sum_kw^{CC}_k\hat F(\tau_k)$, with $\hat F(\tau_k)=f(q_L)+D^-=f(q_R)-D^+$
the pointwise numerical flux at the CGL time nodes and $w^{CC}$ the Clenshaw–Curtis weights.

*Proof.* Integrate $\mathcal R_i$ over $\hat K$ ($v=1$; $\Pi_N$ preserves integrals).
$\iint\partial_\tau u=\int[u(\xi,1)-u(\xi,-1)]$ and $\int\ell^-=1$ give the time terms.
$\iint\partial_\xi\mathcal Pf=\int[(\mathcal Pf)(1,\tau)-(\mathcal Pf)(-1,\tau)]d\tau=\int[\mathcal P^\tau f(q_{L,i+1/2})-\mathcal P^\tau f(q_{R,i-1/2})]$;
with $\int\ell^\pm=1$ the face terms add $\int(\Phi_{i+1/2}-\mathcal P^\tau f(q_{L,i+1/2}))+\int(\mathcal P^\tau f(q_{R,i-1/2})-\Phi_{i-1/2})$.
The traces cancel by (H). Multiply by $\Delta s_i/2$. In the collocated case the restriction of the
tensor CGL interpolant to $\xi=\pm1$ is the 1D interpolant of the pointwise trace flux because
$\xi=\pm1$ **are** CGL node lines, so (H) holds automatically for pointwise fluctuations interpolated in
$\tau$. $\square$

Hypothesis (H) is **binding**. It fails, and conservation is lost, if (i) the volume nodes exclude the
endpoints (Gauss-type nodes: $(\mathcal I_Nf)(\pm1)\ne f(u(\pm1))$), (ii) neighbours evaluate a face at
different $\tau$-points, (iii) the volume flux is formed exactly while the fluctuation (including its
$f(q_L)$, $f(q_R)$ parts) is interpolated (Prop. 6.8), or (iv) the exact product is **projected before
it is differentiated**, $\partial_\xi\Pi_N f$ instead of $\Pi_N\partial_\xi f$, while the fluctuations use the
exact flux traces: then $\iint\partial_\xi\Pi_Nf=\int[(\Pi_Nf)(1,\tau)-(\Pi_Nf)(-1,\tau)]d\tau$, and the traces of
$\Pi_Nf$ do not cancel the exact traces $f(q_L)$, $f(q_R)$ in $\mathcal D^\mp$. Case (iv) occurs with exact
volume products *and* exact flux traces; it is excluded by the order of operations stated after (2.3)
and in C5/C8. *Check:* `t1_conservation.py` (collocated Burgers, Rusanov, CFL 2, Newton to $10^{-14}$:
(3.4) to $3\cdot10^{-16}$, global mass to $10^{-16}$); `t1_path_integral.py` (exact-product variant;
case (iv): Burgers slabs on discontinuous data, non-uniform periodic mesh, Newton residual $\le10^{-14}$,
mass change over two slabs $\le1.1\cdot10^{-16}$ with $\Pi_N\partial_\xi f$ vs $1.2\cdot10^{-1}$ / $1.1\cdot10^{-1}$ with
$\partial_\xi\Pi_Nf$ for $N=2,3$; for $N=1$ both are conservative because $P_2(1)=P_2(-1)$).

**Proposition 3.4 (conserved combinations; proved here).** Let $c\in\mathbb R^m$ with $c^TB\equiv0$ and
$c^TS\equiv0$ on $\Omega$. Then for any path-consistent fluctuations (3.1), with $\mathcal N$ evaluated by
any rule, $c^Tq$ satisfies (3.4) with $\Phi^c:=c^T(\mathcal P^\tau f(q_L)+\mathcal D^-)$; hence
$\sum_i\int c^Tu$ is conserved.

*Proof.* $c^T\mathcal N=\int_0^1c^TB(\psi)\partial_\sigma\psi=0$ for every rule evaluating the integrand
pointwise, so $c^T(\mathcal D^-+\mathcal D^+)=c^T(\mathcal P^\tau f(q_R)-\mathcal P^\tau f(q_L))$. In the
volume, $c^T\mathcal P(B\partial_\xi u)=\mathcal P(c^TB\,\partial_\xi u)=0$ ($\mathcal P$ linear and pointwise or
exact); likewise for $S$. Apply Prop. 3.3 to $c^T\mathcal R_i$. $\square$

For BN this covers the phase masses and, if the closures satisfy the pointwise identities (e.g.
$\sum_kP_{kl}=0$ and its energy analogue; T2), mixture momentum and energy — except for
$\alpha_kp_k\partial_sA$, a genuine momentum source. *Check:* `t1_conservation.py` (toy system with
$c^TB\equiv0$: $\sum\int(a+b)$ conserved to $2\cdot10^{-16}$; $\sum\int a$ changes by $2\cdot10^{-2}$).

**Remark 3.6 (solver tolerance).** Props. 3.3–3.4 hold for the exact discrete solution. After an inexact
Newton solve the slab's conservation defect is $\sum_i\frac{\Delta s_i}{2}\iint\mathcal R_i$ (the residual
mean), bounded by the KINSOL stopping test and accumulating over slabs. Report it in every conservation
test.

### 3.4 Caveats of path-conservative schemes

**Remark 3.7.**
1. *Convergence error.* Formally path-consistent schemes do not in general converge to the DLM solution
   of the chosen path across shocks of genuinely nonlinear fields on which the NCP is active; numerical
   viscosity leaves an $O(1)$ error that does not vanish under refinement (Castro, LeFloch, Muñoz-Ruiz,
   Parés 2008). Abgrall & Karni (2010) show this persists for carefully designed schemes and argue it is
   intrinsic to single-path discretizations. The DG volume term is correct only where $u$ is smooth.
2. *Why BN is mostly benign.* For standard closures the NCPs are active only across the linearly
   degenerate interface wave and stationary area jumps; across genuinely nonlinear phase shocks $\alpha$ and
   $A$ are continuous, and jump conditions across LD fields follow from Riemann invariants
   (path-independent). The problem appears (a) near resonance, (b) where numerical diffusion smears
   $\alpha$ through a phase shock, (c) at abrupt area changes and junctions (T2, T6). L3 must *measure* it
   on BN Riemann problems with exact solutions.
3. *Path policy.* Default: linear in primitive variables (Prop. 3.8). The fluctuation interface must
   accept the path/closure as a policy, not hard-code it.
4. *Entropy.* Entropy-stable path-conservative fluctuations exist only for special structures (Castro,
   Fjordholm, Mishra, Parés 2013). With Section 6.3, the high-order scheme has no built-in nonlinear
   stability for BN: robustness comes from the D6 fallback.

## 4. Upwind DG in time

### 4.1 Time DG for ODEs

For $y'=F(t,y)$ on one slab: find $y\in P_N$ with
$\int_{-1}^1v(y'-\frac{\Delta t}2F)\,d\tau+v(-1)(y(-1)-y_0)=0$ $\forall v\in P_N$, i.e.
$$
L_\tau y=\ell^-y_0+\tfrac{\Delta t}{2}\,\mathcal G(F),\qquad L_\tau:=\partial_\tau+\ell^-\mathrm{ev}_{-1}\ \ (=D+\hat\ell^-(e^-)^T),\qquad y_1:=y(+1),
\tag{4.1}
$$
with $\mathcal G=\Pi_N$ (exact integration) or $\mathcal G=\mathcal I_N$ (CGL collocation).

**Lemma 4.1.** $L_\tau-\frac z2I$ is invertible on $P_N$ for $\mathrm{Re}\,z\le0$.

*Proof.* If $(L_\tau-\frac z2)y=0$, testing with $\bar y$ and taking real parts gives
$\frac12(|y(1)|^2+|y(-1)|^2)-\frac{\mathrm{Re}z}{2}\|y\|^2=0$, so $y(\pm1)=0$, then $y'=\frac z2y$ in $P_N$,
hence $y=0$ by degree. $\square$

**Proposition 4.2 (Padé equivalence; proved here; cf. Lesaint–Raviart 1974).** For $F=\lambda y$,
$z=\lambda\Delta t$: $y_1=R_{N,N+1}(z)\,y_0$, the $(N,N+1)$ Padé approximant of $e^z$,
$$
R_{N,N+1}(z)=\frac{\sum_{i=0}^{N}\frac{N!\,(2N+1-i)!}{(2N+1)!\,i!\,(N-i)!}z^i}{\sum_{i=0}^{N+1}\frac{(N+1)!\,(2N+1-i)!}{(2N+1)!\,i!\,(N+1-i)!}(-z)^i},
\qquad e^z-R_{N,N+1}(z)=\frac{(-1)^{N+1}N!\,(N+1)!}{(2N+1)!\,(2N+2)!}z^{2N+2}+O(z^{2N+3}).
$$

*Proof.* (i) *Degrees.* $y_1=\mathbf 1^T(L_\tau-\frac z2I)^{-1}\hat\ell^-y_0$; by Cramer the denominator
$\det(L_\tau-\frac z2I)$ has degree $N+1$ (leading coefficient $(-\frac12)^{N+1}$) and the numerator
$\mathbf 1^T\mathrm{adj}(L_\tau-\frac z2I)\hat\ell^-$ degree $\le N$; the denominator is nonzero at $0$.
(ii) *Stage expansion.* $y=\sum_kz^ky_{(k)}$ with $L_\tau y_{(0)}=\ell^-y_0$,
$L_\tau y_{(k)}=\frac12y_{(k-1)}$. The exact $Y=y_0e^{z(1+\tau)/2}$ has
$Y_{(k)}=\frac{y_0}{k!}(\frac{1+\tau}2)^k\in P_N$ for $k\le N$, satisfying the same recursion
($Y_{(k)}(-1)=0$ for $k\ge1$). By invertibility $y_{(k)}=Y_{(k)}$, $k\le N$; so $E:=Y-y=O(|z|^{N+1})$ in
$W^{1,\infty}$. (iii) *Duality.* $\mathcal B(v,w):=\int v(w'-\frac z2w)+v(-1)w(-1)$; Galerkin orthogonality
$\mathcal B(v,E)=0$ $\forall v\in P_N$. With $\varphi=e^{z(1-\tau)/2}$, integration by parts gives
$\mathcal B(\varphi,E)=E(1)$, so $E(1)=\mathcal B(\varphi-v,E)$; with $v$ the degree-$N$ Taylor polynomial of
$\varphi$ in $z$, $\|\varphi-v\|_{W^{1,\infty}}=O(|z|^{N+1})$ and $E(1)=O(|z|^{2N+2})$. (iv) A rational
function of type $(N,N+1)$ with nonzero denominator at $0$ matching $e^z$ to $O(z^{2N+2})$ is the Padé
approximant (uniqueness; explicit form and error constant: Hairer & Wanner 1996, Sect. IV.3 [section number to verify]; the error constant is re-derived in `t1_time_dg.py`). $\square$

*Check:* `t1_time_dg.py` — for $N=1..6$, $\mathbf 1^T(L_\tau-\frac z2)^{-1}\hat\ell^-$ equals the formula at
$2N+3$ rational points in exact arithmetic (this identifies two type-$(N,N+1)$ rational functions), and
the error constants $\frac1{72},-\frac1{7200},\frac1{1411200},\dots$ match.

**Proposition 4.3 (A-, L-stability; proved here).** For $y'=\lambda y$,
$|y_1|^2+|y(-1)-y_0|^2-\mathrm{Re}(z)\|y\|^2_{L^2(-1,1)}=|y_0|^2$; hence $|R(z)|\le1$ for $\mathrm{Re}z\le0$,
and $R(z)\to0$ as $|z|\to\infty$.

*Proof.* Test with $\bar y$, take real parts and use
$\frac12|y(-1)|^2-\mathrm{Re}(\bar y(-1)y_0)=\frac12|y(-1)-y_0|^2-\frac12|y_0|^2$; L-stability by degrees. $\square$
*Check:* `t1_time_dg.py` (E-polynomial coefficients $\ge0$; poles in $\mathrm{Re}z>0$, smallest real
parts $2.00,2.68,3.21,3.66,4.04$ for $N=1..5$).

**Proposition 4.4 (orders).** (a) Uniform in-slab order $N+1$: $\sup_\tau|y-Y|=O(\Delta t^{N+1})$ (step (ii);
proved). *Terminology:* in the Hairer–Wanner convention (stage error $O(h^{q+1})$) this is stage order $q=N$;
to avoid ambiguity this chapter says "in-slab order $N+1$". (b) Slab-end order $2N+1$
for linear constant-coefficient problems (Prop. 4.2 + A-stability; proved), and for smooth nonlinear
problems with exact integration (Lesaint & Raviart 1974; Delfour, Hager & Trochu 1981; cited).

### 4.2 Time integration of nonlinear and time-dependent terms

**Remark 4.5 (slab identity).** Integrating (4.1): $y_1-y_0=\frac{\Delta t}2\int\mathcal G(F)$. Exact for any
$\mathcal G(F)\in P_N$; with $\mathcal G=\mathcal I_N$ it is $\frac{\Delta t}{2}\sum_kw^{CC}_kF(t_k,y(\tau_k))$ —
conservation relative to Clenshaw–Curtis sums of the collocated right-hand side, not relative to
$\int F(t,y(t))dt$ (`t1_conservation.py`, $N=1..5$: identity to $6\cdot10^{-16}$; difference to
$\frac{\Delta t}2\int F$ between $10^{-2}$ and $10^{-5}$).

**Remark 4.6 (loss of superconvergence under collocation; numerical with explanation).** With
$\mathcal G=\mathcal I_N$, $E(1)$ acquires $\frac{\Delta t}{2}\int\varphi(F-\mathcal I_NF)$; its leading part is
$\Delta t$ times the CC error, exact only to degree $N$ ($N$ odd) / $N+1$ ($N$ even) (Prop. 6.6), so the
local defect is $O(\Delta t^{N+2})$ / $O(\Delta t^{N+3})$ and the slab-end order **$N+1$ ($N$ odd), $N+2$
($N$ even)** — for nonlinear problems *and* linear problems with time-dependent coefficients. Exact
polynomial products (or padding $M=2N$) restore $\ge2N+1$. Measured slab-end orders (`t1_time_dg.py`,
50-digit arithmetic, $T=1$, 4–32 slabs):

| $N$ | $y'=-y^2$: exact / CGL / padded | $y'=\cos(t)\,y$: exact $\Pi_N$ / CGL / padded |
|---|---|---|
| 1 | 2.99 / 1.99 / 2.99 | 2.98 / 2.00 / 2.95 |
| 2 | 5.96 / 3.99 / 5.96 | 5.01 / 4.00 / 5.01 |
| 3 | 7.95 / 3.99 / 7.95 | 7.03 / 4.00 / 7.03 |
| 4 | 9.95 / 5.99 / 9.95 | 8.98 / 6.00 / 8.98 |

($y'=-y^2$ shows $2N+2$ for $N=2,3,4$, i.e. for odd $N=3$ as well — a problem-specific cancellation;
$\ge2N+1$ is the claim.)
**Consequence:** the L2b gate "order $2N+1$ at slab ends" requires exact products for the bilinear
kinetics/poison terms and exact (or padded) treatment of time-dependent coefficients; this is the default
of Section 6.4.

**Remark 4.7 (stiff order reduction; numerical + explanation).** Prothero–Robinson $y'=\lambda(y-g)+g'$,
$g=\sin t$, $\lambda=-10^8$, exact integration ($\mathcal G=\Pi_N$) of the forcing: observed slab-end orders
$1.99,3.01,3.99,5.02$ for $N=1..4$, i.e. $N+1$. *The reduction is a property of projecting the forcing, not of
the time DG itself:* in the stiff limit $y\to\mathcal G(g)$ on the slab, so the slab-end value is
$(\Pi_Ng)(1)\ne g(t^{n+1})$ (error $O(\Delta t^{N+1})$), whereas with CGL collocation $(\mathcal I_Ng)(1)=g(t^{n+1})$
because $\tau=+1$ is a CGL node. Slab-end error after 16 slabs on $[0,1]$ (`t1_time_dg.py`):

| $N$ | $\lambda=-10^8$: $\Pi_N$ / $\mathcal I_N$ forcing | $\lambda=-10^3$: $\Pi_N$ / $\mathcal I_N$ forcing |
|---|---|---|
| 1 | $2.7\cdot10^{-4}$ / $2.6\cdot10^{-10}$ | $2.5\cdot10^{-4}$ / $2.4\cdot10^{-5}$ |
| 2 | $1.1\cdot10^{-6}$ / $1.8\cdot10^{-12}$ | $1.0\cdot10^{-6}$ / $1.6\cdot10^{-7}$ |
| 3 | $7.5\cdot10^{-9}$ / $1.6\cdot10^{-14}$ | $5.6\cdot10^{-9}$ / $1.2\cdot10^{-9}$ |
| 4 | $1.8\cdot10^{-11}$ / $4.5\cdot10^{-17}$ | $1.2\cdot10^{-11}$ / $3.0\cdot10^{-12}$ |

(The review of #15 reports the same pattern for $g=\sin3t+e^t$.) **Tension with the exact-product default.**
Rem 4.6 needs exact products ($\Pi_N$) for slab-end order $2N+1$ on non-stiff terms; for stiff relaxation
toward a time-varying equilibrium (D5) CGL-collocated forcing is markedly more accurate at slab ends. The
default of Section 6.4 / issue #29 (exact products + $\Pi_N$ for polynomial terms) is **not** changed here;
whether stiff relaxation/source terms should be collocated instead is an open decision for the lead
(Section 10, item 8).

## 5. The slab residual, its Jacobian, and preconditioning

**Definition 5.1 (slab residual).** Unknowns: all coefficients $U=(\hat u_i)_{i=1}^K$,
$\hat u_i\in\mathbb R^{m\times(N+1)\times(N+1)}$; $\mathcal F(U)=(\hat{\mathcal R}_i(U))_i$ with (2.3). The
previous slab enters only through $u^{n-1}_i(\xi,+1)$; boundaries through ghost states in the fluctuations
(L6/T6). *Pipeline per element:* nodal values of $u$, $\partial_\xi u$ by inverse DCT; pointwise
non-polynomial terms; exact products for polynomial terms; forward DCT/$\Pi_N$; traces on the
$\xi=\pm1$ node columns; fluctuations per Section 3; assemble.

**Proposition 5.2 (Jacobian structure; proved here).** (a) $\partial\mathcal F/\partial U$ is block tridiagonal
in the element index (block-cyclic if periodic), with dense diagonal blocks of size $b=m(N+1)^2$.
(b) $\partial\mathcal R_i/\partial\hat u_{i\pm1}$ depends on $\hat u_{i\pm1}$ only through its trace
($m(N+1)$ numbers) and maps into $\ell^\pm(\xi)\otimes P_N(\tau)$; in the collocated case
$$
\frac{\partial\mathcal R_i}{\partial\hat u_{i+1}}=\nu_i\,(\ell^+_\xi\otimes W_\tau)\,\mathrm{diag}_k\Big(\frac{\partial D^-}{\partial q_R}(\tau_k)\Big)\,(V_\tau\otimes(e^-_\xi)^T),\qquad
\frac{\partial\mathcal R_i}{\partial\hat u_{i-1}}=\nu_i\,(\ell^-_\xi\otimes W_\tau)\,\mathrm{diag}_k\Big(\frac{\partial D^+}{\partial q_L}(\tau_k)\Big)\,(V_\tau\otimes(e^+_\xi)^T),
$$
so $\mathrm{rank}=\mathrm{rank}(\partial D^\mp)(N+1)\le m(N+1)$ ($=\mathrm{rank}(A^\mp)(N+1)$ for
constant-coefficient upwind; for linear Rusanov $\partial D^-/\partial q_R=\frac12(A-sI)$, full rank $m(N+1)$ if
$s>\rho(A)$, one block-rank $(N+1)$ less per eigenvalue equal to $\pm s$ if $s=\rho(A)$). (c) The diagonal block is computable exactly from coefficient derivatives (D4)
and pointwise derivatives of fluctuations. (d) Slabs couple only through $u^{n-1}(\xi,+1)$: they are
solved sequentially. *Proof:* differentiate (2.3). $\square$ *Check:* `t1_spacetime_linear.py`.

Consequences: inter-element coupling is low-rank, and in 1D the exact Jacobian is block tridiagonal,
so a block-Thomas (line) solve is possible (cost: Rem 5.5). The time direction lies entirely inside the
element block: element-block preconditioners are exact in time.

**Remark 5.3 (why element-block-Jacobi).** It inverts all element-local stiffness exactly (the slab's
time derivative, stiff relaxation (D5), heat-structure coupling within a station (D8), $O(N^2)$ lifting
penalties); it is parallel and matches the element-blocked layout (D11); cost: one dense LU of size
$b$ per element per Jacobian update, $\frac23b^3$ flops ($n=3$ phases, $m=4n+1=13$ per `PLAN.md` §2 with $A$
appended: $N=4\Rightarrow b=325$, $\approx2.3\cdot10^7$ flops; $N=6\Rightarrow b=637$, $\approx1.7\cdot10^8$ flops;
for comparison $b=400$: $4.3\cdot10^7$, $b=784$: $3.2\cdot10^8$); the Jacobian can be lagged (KINSOL `msbset`).

**Remark 5.4 (when it degrades; analysis + numerical).** The preconditioned operator is $I-\mathcal E$ with
$\mathcal E$ the inter-element coupling. For upwind advection $\mathcal E$ is a block shift times the
*trace-transfer map* $T(\nu)$ (inflow trace $\mapsto$ outflow trace of one element over one slab). Exact
transport delays the inflow trace by $\Delta s/a=\Delta t/\mathrm{CFL}$: for CFL $\gg1$ this is nearly the
identity on smooth traces, $\rho(T)\to1$; for CFL $\lesssim1$ the outflow is dominated by the initial data,
$\rho(T)$ small. Measured ($N=2$): $\rho(T)=0.06,0.09,0.26,0.59,0.76,0.95$ for CFL $=0.1,1,2,5,10,50$.
Krylov iterations propagate information one element per iteration and a signal crosses $\approx$ CFL
elements per slab, so iterations grow with the CFL. Full (unrestarted) GMRES to $10^{-10}$ (advection,
$N=3$, $K=64$, periodic, $n=1024$ unknowns):

| CFL | 0.1 | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| unpreconditioned | 45 | 154 | 445 | 929 | 1024$^\dagger$ | — |
| element-block-Jacobi | 9 | 10 | 32 | 113 | 257$^\ddagger$ | 257$^\ddagger$ |

$^\ddagger$ *Finite-termination cap, not a point on a growth law.* The preconditioned operator is $I-\mathcal E$
with $\mathrm{rank}(\mathcal E)=K\cdot r$ ($r$ = rank of the face couplings per element; here $r=N+1=4$,
$\mathrm{rank}\,\mathcal E=256$), so full GMRES terminates after at most $Kr+1=257$ iterations whatever the CFL.
$^\dagger$ $=n$: no convergence before the Krylov space is exhausted. The growth "$\propto$ CFL" is supported
only by the middle entries (32 $\to$ 113 for CFL 4 $\to$ 16); the periodic $K=64$ mesh also wraps the signal
once CFL $\ge K$. The counts are for *unrestarted* GMRES; KINSOL's **restarted** SPGMR with a small Krylov
dimension (`maxl`) stagnates far earlier, so the conclusion (block-Jacobi is inadequate at large CFL) is if
anything understated.

*Low Mach.* With $\Delta t$ set by the material CFL, the acoustic CFL is $O(1/M)$ and block-Jacobi degrades as
$M\to0$. Linear acoustics ($N=2$, $K=64$, material CFL 1; full GMRES): 19, 40, 97, 255, 385$^\ddagger$,
385$^\ddagger$ iterations at $M=1,0.3,0.1,0.03,0.01,0.001$; the cap is $\mathrm{rank}\,\mathcal E+1=385$
($r=6$). Only $M=1\to0.1$ (19 $\to$ 97) supports the $O(1/M)$ growth. This is intrinsic to locality: as $M\to0$ the implicit acoustic subsystem tends to
an elliptic pressure problem with global coupling; upwind/Rusanov dissipation scaled by $c$ additionally
spoils the low-Mach limit (Guillard & Viozat 1999).

**Remark 5.5 (remedies, recommended order).**
1. *Line (block-tridiagonal) solve per pipe* — exact for the frozen/lagged Jacobian of a single
   non-periodic pipe (slabs are sequential, the previous slab enters only the right-hand side, all time
   coupling is inside the element block), hence CFL- and Mach-independent. `t1_spacetime_linear.py`:
   block-Thomas reproduces the dense solve to $\le1.3\cdot10^{-14}$ (advection CFL 64; acoustics $M=0.01$,
   and $M=10^{-3}$ at $\nu=10$; $K=64$). **Cost** of the factorization relative to $K$ element LUs
   ($b=400$; measured in the #15 review, not by the check scripts): **$5.3\times$** with dense Schur
   updates ($7\times$ by flop count), **$2.2\times$** when the rank-$r$ structure of the couplings,
   $r\le m(N+1)$, is exploited (flop model $1+6r/b$). Caveats: (i) the element and coupling blocks must be
   **assembled** (the Schur complements differ per element and are dense), unlike matrix-free block-Jacobi
   with a lagged block; (ii) exact only for the frozen/lagged Jacobian; (iii) periodic pipes need a cyclic
   correction, networks (L6) a Schur complement on junction and 0D-volume unknowns, point kinetics/feedback
   (D9) a bordered system (or Sherman–Morrison–Woodbury); (iv) the sweep is inherently sequential along a
   pipe. **Recommended default beyond L0**; block-Jacobi stays as baseline (#4) and as smoother.
2. *Physics-based preconditioning* (Knoll & Keyes 2004; Mousseau, Knoll & Rider 2000):
   semi-implicit pressure-correction or the low-order D6 scheme's Jacobian as preconditioner.
3. *p-multigrid* with block-Jacobi smoothing for large $N$.
4. *Tensor/ADI approximations of the element block* ($L_\tau\otimes I+\nu I\otimes A_\xi$, fast
   diagonalization) to cut the $O(b^3)$ cost; does not cure the CFL dependence.

**Remark 5.6 (JFNK specifics).** (i) Freeze non-smooth branches ($s_{\max}$, limiter switches, clipping)
during each linear solve so that finite-difference $Jv$ products differentiate a smooth map.
(ii) Troubled-cell switching (D6) only between Newton solves: detect after convergence, flag, re-solve
(MOOD-type loop: Clain, Diot & Loubère 2011; Dumbser, Zanotti, Loubère & Diot 2014). (iii) Globalization:
in `t1_conservation.py` plain Newton (Burgers, $K=8$, CFL 2) converged quadratically for smooth data but
diverged once a shock formed inside the slab; line search / pseudo-transient continuation are needed for L1
shock tubes.

## 6. Nonlinear terms: exact products, collocation, aliasing, SBP

### 6.1 Aliasing

**Proposition 6.1 (proved here).** On CGL nodes $T_{2pN\pm j}(x_k)=T_j(x_k)$ ($p\ge0$, $0\le j,k\le N$),
since $\cos((2pN\pm j)\pi k/N)=\cos(j\pi k/N)$. $\square$

**Example 6.2.** $u=T_N$, $f=u^2/2=\frac14(T_0+T_{2N})$: $\mathcal I_Nf=\frac12T_0$; truncation
$\frac14T_0$; $\Pi_Nf$ has all even modes. Integrals ($N=4$): exact $0.4921$, $\Pi_N$ $0.4921$,
truncation $0.5000$, $\mathcal I_N$ $1.0000$ (`t1_collocation.py`). Only $\Pi_N$ preserves the integral.

### 6.2 Conservation and consistency under collocation

**Proposition 6.5 (what is conserved; proved here).** (a) The conserved quantity is the **cell mean of
the discrete solution**; it changes only by the time integrals of the single-valued numerical fluxes
$\Phi$ of (3.4). With collocated fluxes these are Clenshaw–Curtis sums of the pointwise numerical flux at
the CGL time nodes — not $\int f(u)$ nor $\int\Pi_Nf(u)$. (b) *Lax–Wendroff form.* The means satisfy
$\bar u_i^{n+1}=\bar u_i^n-\frac{\Delta t}{\Delta s_i}\big(\mathcal Q[\hat F_{i+1/2}]-\mathcal Q[\hat F_{i-1/2}]\big)$,
$\mathcal Q[g]=\frac12\sum_kw^{CC}_kg(\tau_k)$, with $\hat F$ consistent ($\hat F(q,q)=f(q)$), Lipschitz and
single-valued, and $w^{CC}_k>0$. Hence the Lax–Wendroff argument applies: bounded discrete solutions
converging in $L^1_{loc}$ converge to weak solutions. *Proof sketch:* Lax & Wendroff (1960), testing the
mean identity with smooth compactly supported $\phi$ and summing by parts; the difference between the
polynomial solution and its means vanishes in $L^1$ under the stated convergence. A complete proof for the
space-time polynomial solution is not given. (c) Pointwise cancellations (e.g. $\sum_k\Gamma_k=0$) are
preserved exactly by $\mathcal I_N$ (linear, pointwise) and by exact products.

**Proposition 6.6 (consistency of collocation; proved from cited estimates).** For smooth $g$ on an element
of size $h$: (a) $\|\mathcal I_Ng-\Pi_Ng\|_{L^2(K)}\le\|g-\mathcal I_Ng\|+\|g-\Pi_Ng\|\le Ch^{N+1}|g|_{H^{N+1}(K)}$
(standard interpolation/projection estimates, e.g. Canuto, Hussaini, Quarteroni & Zang 2006), geometric
in $N$ for analytic $g$. Measured absolute $L^2$ on an element of length $h$ ($\propto h^{N+3/2}$): rates
$2.4,3.5,4.5,5.8,6.5$ for $N=1..5$; on $[-1,1]$: $2.4\cdot10^{-1}\to5.5\cdot10^{-12}$ for $N=2\to16$.
(b) $\int_K(\mathcal I_Ng-g)=O(h^{N+2})$ ($N$ odd), $O(h^{N+3})$ ($N$ even) — the CC exactness degree is $N$
resp. $N+1$ (odd monomials vanish on symmetric nodes); measured $2.9,5.0,5.0,7.0,7.0$. (c) In the error
equation the collocation defect appears as $\int\partial_sv\,(f-\mathcal I_Nf)$ after integration by parts
(boundary terms vanish because $\mathcal I_Nf=f$ at endpoints), i.e. $O(h^{N+1})$; global order $N+1$ is
expected (consistent with Rem. 7.3) but not proved here for the nonlinear space-time scheme.
(d) Chebyshev **truncation** of products is neither interpolation nor projection and does not preserve
integrals: for generic coefficients $|\int\mathrm{trunc}_N(ab)-\int ab|=0.34,\,4.5\cdot10^{-3},\,1.4\cdot10^{-2}$
for $N=1,5,12$ (the #17 review measured $0.29,0.058,0.019$ on other data), while $\Pi_N$ is exact to round-off.
*Check:* `t1_conservation.py`.

### 6.3 Why SBP / split-form entropy stability does not transfer

Entropy-stable DGSEM (Gassner 2013; flux differencing: Fisher & Carpenter 2013) rests on SBP of the nodal
derivative $D$ with a **diagonal** norm $H$: $HD+D^TH=B:=\mathrm{diag}(-1,0,\dots,0,1)$; contracting the
nodal residual with $w(u_k)$ in the $H$-inner product reproduces the chain rule node by node.

**Proposition 6.3 (proved here).** Let $D$ be the collocation derivative on nodes $-1=x_N<\dots<x_0=1$.
A diagonal $H$ with $HD+D^TH=B$ exists iff the nodes are Legendre–Gauss–Lobatto (LGL). CGL and LGL coincide
only for $N\le2$; for $N\ge3$ no diagonal-norm SBP operator exists on CGL nodes.

*Proof.* ($\Rightarrow$) For $p,q\in P_N$: $\sum_kH_{kk}(pq'+p'q)(x_k)=(pq)(1)-(pq)(-1)=\int(pq)'$. Every
$x^r$, $r\le2N-1$, equals $\frac1{r+1}(x^ax^b)'$ with $a+b=r+1$, $a,b\le N$, so $H$ is an $(N+1)$-point rule
with both endpoints, exact on $P_{2N-1}$. For $p\in P_{N-2}$ and $\pi=\prod_{k=1}^{N-1}(x-x_k)$,
$(1-x^2)\pi p\in P_{2N-1}$ vanishes at all nodes, hence $\int(1-x^2)\pi p=0$: $\pi$ is orthogonal for the
weight $1-x^2$, $\pi\propto P^{(1,1)}_{N-1}\propto P_N'$, i.e. LGL. ($\Leftarrow$) LGL quadrature is exact on
$P_{2N-1}$ (Gassner 2013). CGL interior nodes are the zeros of $U_{N-1}\propto T_N'$. The monic $U_{N-1}$ has
$x^{N-3}$-coefficient $-\frac{N-2}{4}$, the monic $P_N'$ has $-\frac{(N-1)(N-2)}{2(2N-1)}$; for $N\ge3$
equality would require $4N-4=4N-2$. $\square$ *Check:* `t1_collocation.py` (least-squares residual for
diagonal $H$: $<10^{-15}$ for $N\le2$, $\ge0.5$ for $N=3..10$ on CGL; $<2\cdot10^{-13}$ on LGL).

**Proposition 6.4 (cited; numerical illustration).** For scalar conservation laws, semi-discrete DG with
**exact integration** and a monotone flux satisfies a cell entropy inequality for the square entropy (Jiang &
Shu 1994), so $\frac d{dt}\|u\|^2\le0$ (periodic). With CGL collocation this fails: Burgers, 400 random
states (`t1_collocation.py`): exact form always dissipative; collocated form produces energy in 2–5 % of
states (up to $+4\cdot10^2$).

**Implications.** (1) Entropy analysis needs the test function $w(u)\notin V_N$ and the chain rule
$\int\mathcal I_N[w(u)]\partial_tu=\int\partial_tU(u)$, which fails under exact integration; generalized-SBP /
entropy-projection DG (Chan 2018) is a different discretization (quadrature-based, degree-$2N$ rules).
(2) Linear stability is guaranteed (Prop. 7.1); nonlinear stability is not. Exact products restore the
Jiang–Shu inequality for polynomial scalar fluxes (Burgers), but EOS-driven fluxes are not polynomial.
(3) The D6 fallback is therefore mandatory: a posteriori troubled-cell detection (positivity of
$\alpha_k\rho_k$, admissible $p_k$, relaxed discrete maximum principle, Newton failure) with a
positivity-preserving, entropy-satisfying low-order subcell scheme (Dumbser et al. 2014; positivity
concepts as in Zhang & Shu 2010, which are explicit-time results and do not transfer directly to
large-CFL implicit slabs).

### 6.4 Policy: exact products where possible, interpolation where necessary

**Proposition 6.8 (conservation with exact products; proved here).** Let the volume flux be formed exactly
(e.g. $f(u)=u^2/2$ as a degree-$2N$ polynomial in each variable, then $\Pi_N\partial_\xi f$ — derivative of
the unprojected product, $\Pi_N$ last). (a) *Sufficiency.* If the flux-trace parts of the fluctuations are
also exact, i.e. (H) holds with $\mathcal P=$ exact, then (3.4) holds. (b) *Necessity, only in the mean.*
Conversely, (3.4) holds for all data only if, on each face side, the $\tau$-integral of the trace of the
volume-flux representation equals the $\tau$-integral of the flux-trace term used in $\mathcal D^\mp$; identity
of the two as functions of $\tau$ is not necessary. (Example: $\partial_\xi\Pi_Nf$ in the volume with the
traces of $\Pi_Nf$ in the fluctuations satisfies (H) with $\mathcal P:=\Pi_N$ and is conservative — verified
in `t1_path_integral.py` — but is not consistent, since its face flux is no longer $f$ of the trace.)
**Binding rule:** (H) with exact traces, as below. For Rusanov this means
$\mathcal D^-=\tfrac12\big(f(q_R)-f(q_L)\big)^{\rm exact}+\tfrac12\Pi^\tau_N\mathcal N-\tfrac12\mathcal I^\tau_N\big[s_{\max}\Delta q\big]$,
$\mathcal D^+=\tfrac12\big(f(q_R)-f(q_L)\big)^{\rm exact}+\tfrac12\Pi^\tau_N\mathcal N+\tfrac12\mathcal I^\tau_N\big[s_{\max}\Delta q\big]$,
where "exact" means the exact polynomial traces $f(u_i(1,\tau))$, $f(u_{i+1}(-1,\tau))$ (projected $\Pi^\tau_N$
in (2.3)). The non-polynomial dissipation (and any non-polynomial NCP) is interpolated pointwise — it is
single-valued, enters both sides with opposite signs, and does not affect the balance.

*Proof.* (a) (H) of Prop. 3.3 holds with $\Phi=\frac12(f(q_L)+f(q_R))^{\rm exact}-\frac12\mathcal I^\tau_N[s_{\max}\Delta q]$.
(b) Following the proof of Prop. 3.3 without (H), the sum of (3.4) over elements leaves, per face,
$\int[\text{volume trace}-\text{fluctuation trace}]_{q_L}d\tau-\int[\text{volume trace}-\text{fluctuation trace}]_{q_R}d\tau$;
since $q_L$, $q_R$ are independent this vanishes for all data only if each $\tau$-integral vanishes. For
example, if $f(q_{L/R})$ inside $D^\mp$ are interpolated, the face sum leaves
$\int[f(q_L)-\mathcal I^\tau_Nf(q_L)]-\int[f(q_R)-\mathcal I^\tau_Nf(q_R)]\neq0$. $\square$
*Check:* `t1_path_integral.py` (Burgers, random periodic state, $N=2,3,5$: collocated everywhere $\to0$;
exact volume + interpolated fluctuation: flux sums $-5,-15,-16$; exact volume + exact flux traces +
interpolated dissipation $\to10^{-14}$). The flux sums $-5,-15,-16$ are rates on a **random** state: the
hybrid defect is not round-off, but on resolved data it is a high-order consistency term (review of #15:
$3.6\cdot10^{-4}\to1.6\cdot10^{-5}$ for $N=1$, $1.9\cdot10^{-6}\to1.2\cdot10^{-9}$ for $N=2$, $K=6\to24$); it is
$O(1)$ only at discontinuities and on unresolved data ($1.1\cdot10^{-3}$ on discontinuous data, same review).

**Remark 6.7 (term-by-term policy; binding where marked).**

| Term | Representation | Reason |
|---|---|---|
| polynomial nonlinearities (Burgers flux, bilinear kinetics, I/Xe and Pm/Sm terms, $\rho(t)n(t)$) | **exact product, then $\partial_\xi$ if any, then $\Pi_N$ last** (`l2_project`) — default; never $\partial_\xi\Pi_N$ (**binding**) | exact Galerkin; $2N+1$ in time (Rem 4.6); Jiang–Shu for Burgers; conservation (Prop 3.3 (iv)) |
| non-polynomial terms (EOS, $u=m/\rho$, $\sqrt{\cdot}$, correlations) | $\mathcal I_N$ (CGL) | only feasible exact-operation route |
| flux traces inside fluctuations | same representation as the volume flux (**binding**, (H)) | Props 3.3, 6.8 |
| dissipation $s_{\max}\Delta q$, non-polynomial NCP | pointwise at CGL $\tau$-nodes, then $\mathcal I^\tau_N$ | single-valued |
| NCP path integral (BN, primitive-linear path) | closed form (3.3) | Prop 3.8 |
| $B(u)\partial_\xi u$ in the volume | exact if polynomial, else $\mathcal I_N$ | Prop 3.4 preserved either way |
| sources $S(u)$ | exact if polynomial, else $\mathcal I_N$ | pointwise cancellations preserved; caveat: for stiff relaxation toward a time-varying equilibrium, $\mathcal I_N$ is more accurate at slab ends (Rem 4.7; open, §10 item 8) |
| time-face term | exact | no projection if mesh and $N$ unchanged |
| previous-slab trace after mesh/degree change | $\Pi_N$ (**binding**) | interpolation changes the mean |
| initial data, $A(s)$ | $\Pi_N$ (recommended) | exact initial mass |
| padded evaluation $\mathcal I_M$, $M>N$ | then $\Pi_N$ (**binding**) | $\partial_\xi\mathcal I_Mf\notin P_N$ |
| Chebyshev truncation | **never** in a residual | Prop 6.6(d) |

*Benchmark options* (`PLAN.md` §4): Galerkin division for velocity, $u_h\in P_N$ with
$\Pi_N(\rho_hu_h)=m_h$ (a small linear solve per element), instead of $\mathcal I_N(m/\rho)$. Exact
treatment of EOS-dependent terms is not pursued: composing degree-$p$ surrogates with degree-$N$ states
gives degree $pN$ per variable (and rational/transcendental structure for $T(\rho,e)$), i.e. no bounded
exact representation. Exact polynomial products and their projection cost $O(N^2)$ per 1D product
(or $O(N\log N)$ via zero-padded DCT, which is exact for $M\ge2N$).

## 7. Linear stability and convergence

**Proposition 7.1 (space-time energy identity; proved here).** Let $f=Aq$, $A$ symmetric constant, $B=0$,
$S=0$, upwind $D^\pm=A^\pm(q_R-q_L)$, periodic mesh. For every $\Delta t>0$:
$$
\|u(t^{n+1}_-)\|^2+\|u(t^n_+)-u(t^n_-)\|^2+\sum_{\text{faces}}\int_{t^n}^{t^{n+1}}[u]^T|A|[u]\,dt=\|u(t^n_-)\|^2 .
$$

*Proof.* Test (2.2) with $v=u$. Time: $\frac12\|u(t^{n+1}_-)\|^2+\frac12\|u(t^n_+)-u(t^n_-)\|^2-\frac12\|u(t^n_-)\|^2$.
Space: per element $\frac12[u^TAu]$; per face, with $u_R=u_L+\Delta$:
$\frac12u_L^TAu_L-\frac12u_R^TAu_R+u_L^TA^-\Delta+u_R^TA^+\Delta=\frac12\Delta^T(A^+-A^-)\Delta$. Multiply by 2.
$\square$ Rusanov gives $\frac s2|\Delta|^2\ge\frac12\Delta^T|A|\Delta$. *Check:* `t1_spacetime_linear.py` (identity
to $\le3\cdot10^{-15}$, $N=1,3,5$, CFL 0.3 and 10, advection and symmetric acoustics).

**Proposition 7.2 (method-of-lines equivalence; proved here).** With constant coefficients ($A$ real
diagonalizable), the slab-end map is $u(t^{n+1}_-)=R_{N,N+1}(\Delta t\,L_h)\,u(t^n_-)$, $L_h$ the spatial
DG operator.

*Proof.* (2.3) reads $(L_\tau\otimes I-\frac{\Delta t}2I\otimes L_h)\hat u=(\hat\ell^-\otimes I)u^{n-1}$; its
slab-end map is $r(L_h)$ with $r(\lambda)=\mathbf 1^T(L_\tau-\frac{\lambda\Delta t}2)^{-1}\hat\ell^-=R_{N,N+1}(\lambda\Delta t)$,
whose poles lie in $\mathrm{Re}>0$ while $\sigma(L_h)\subset\{\mathrm{Re}\le0\}$. The latter follows by
decoupling into characteristic variables ($A=R\Lambda R^{-1}$, constant coefficients, upwind fluctuations act
per characteristic field), which reduces $L_h$ to scalar upwind advection operators, each dissipative in
$L^2$ (Prop 7.1 with $m=1$). $\square$ *Check:* `t1_spacetime_linear.py` ($\le3\cdot10^{-10}$, limited by evaluating
the matrix Padé by powers).

**Remark 7.3 (convergence).** Theory for linear problems: $O(h^{N+1/2})$ in general (Johnson & Pitkäranta
1986), $O(h^{N+1})$ on Cartesian tensor-product meshes (Lesaint & Raviart 1974 [to verify exact
statement]). Measured final-time $L^2$ orders, $u_t+u_s=0$, $u_0=\sin2\pi s$, $T=1$:

| CFL | $N=1$ | $N=2$ | $N=3$ | $N=4$ |
|---|---|---|---|---|
| 0.5 ($K=16\to32$) | 2.15 | 3.00 | 4.00 | 4.99 |
| 10 ($K=40\to80$) | 2.63 | 4.87 | 6.91 | 8.72 ($K=20\to40$) |

At CFL 10 the temporal error dominates; by Prop. 7.2 it is that of $R_{N,N+1}$ ($O(\Delta t^{2N+1})$ for
resolved modes), so pre-asymptotic rates exceed $N+1$.

**Remark 7.4 (accuracy at CFL $\gg1$).** Mode $\kappa$ is propagated by $R_{N,N+1}(\Delta t\lambda_h(\kappa))$:
accurate while $|\Delta t\lambda_h|$ is moderate, damped otherwise (L-stability). Fixed mesh ($N=3$, $K=20$):
error $2.1\cdot10^{-6}$ for CFL $\le2$, $1.5\cdot10^{-5}$ at 4, $6.8\cdot10^{-3}$ at 10, $0.24$ at 20. Large CFL is
accurate for slow transients (D2) and damps unresolved acoustics — desired for low-Mach transients, wrong
when pressure waves matter (water hammer, early LBLOCA): then $\Delta t$ must resolve acoustic time scales.

## 8. Implementation contract

> **Binding for L0-D (#4), L1 and later layers. Deviations require an issue comment and an update of this section.**
>
> **C1 Reference maps.** $s=s_{i-1/2}+\frac{\Delta s_i}{2}(1+\xi)$, $t=t^n+\frac{\Delta t}{2}(1+\tau)$. $\xi=+1$
> right face, $\xi=-1$ left face, $\tau=-1$ inflow time face, $\tau=+1$ outflow time face; $\nu_i=\Delta t/\Delta s_i$.
>
> **C2 Nodes, coefficients.** CGL $x_k=\cos(\pi k/N)$, descending. Element array $\hat u[c][k][j]$
> (component, $\tau$-degree, $\xi$-degree; $\xi$ fastest). $p(+1)=\sum_j\hat p_j$, $p(-1)=\sum_j(-1)^j\hat p_j$.
>
> **C3 Inner product.** Unweighted $L^2$ only.
>
> **C4 Lifting.** $\int\ell^\pm p=p(\pm1)$ on $P_N$; $\hat\ell^-_j=(-1)^j\hat\ell^+_j$; $\ell^\pm(\pm1)=(N+1)^2/2$; $\int\ell^\pm=1$.
>
> **C5 Strong form, element residual (Chebyshev coefficients, units of $q$).**
> $\mathcal R_i=\partial_\tau u+\ell^-(\tau)[u(\xi,-1)-u^{\rm prev}_i(\xi,+1)]+\nu_i\big[\Pi_N\partial_\xi\mathcal Pf+\Pi_N\mathcal P(B\partial_\xi u)+\ell^+(\xi)\Pi^\tau_N\mathcal D^-_{i+1/2}+\ell^-(\xi)\Pi^\tau_N\mathcal D^+_{i-1/2}\big]-\frac{\Delta t}{2}\Pi_N\mathcal PS$.
> **Order of operations (binding):** the $\xi$-derivative in $\Pi_N\partial_\xi\mathcal Pf$ (and in $\Pi_N\mathcal P(B\partial_\xi u)$) is applied to
> the **unprojected** degree-$2N$ product in $\xi$; $\Pi_N$ in $\xi$ is applied **last**. $\partial_\xi\Pi_N\mathcal Pf$ (project, then apply the
> $(N+1)\times(N+1)$ derivative matrix) is **not** allowed: with exact flux traces in the fluctuations it breaks conservation
> (Prop 3.3 (iv)). The projection in $\tau$ may be applied at any stage.
> Time upwinding: previous slab's $\tau=+1$ trace of the same element. Single ODE: $L_\tau y=\ell^-y_{\rm prev}+\frac{\Delta t}2\mathcal G(F)$.
>
> **C6 Fluctuations.** Face $i+\frac12$: $q_L=u_i(+1,\cdot)$, $q_R=u_{i+1}(-1,\cdot)$. $D^-$ to element $i$ via
> $+\nu_i\ell^+(\xi)$; $D^+$ to element $i+1$ via $+\nu_{i+1}\ell^-(\xi)$. $D^-+D^+=f(q_R)-f(q_L)+\mathcal N$ with the
> conservative part as the **exact flux difference**; $D^-=\hat F-f(q_L)$, $D^+=f(q_R)-\hat F$ for conservation
> laws. Each face evaluated **once** (single-valued). Flux traces inside $D^\mp$ use the **same representation as
> the volume flux** (exact traces if the volume flux is exact; CGL-$\tau$ values if collocated).
>
> **C7 Path.** Default: linear in primitive variables $(\alpha_k,\rho_k,u_k,p_k,A)$; with closures affine in
> these, $\mathcal N=\frac16(\beta(0)+4\beta(\frac12)+\beta(1))$ exactly (Prop. 3.8). Otherwise Chebyshev
> interpolation in $\sigma$ + exact integration (Clenshaw–Curtis), node count a parameter. Path/closure is a policy
> object (T2 decides admissibility).
>
> **C8 Nonlinear terms.** All data are Chebyshev (D15); Legendre appears only as the test space inside `stdg::cheb`.
> Polynomial: exact product, then $\partial_\xi$ where the term is a flux (C5: derivative of the **unprojected** product), then
> $\Pi_N$ (`l2_project`) **last** — `l2_project<N>(product(a, b))` is correct for undifferentiated terms (sources, kinetics) but must
> not be followed by the $P_N$ derivative matrix for a volume flux. Non-polynomial:
> $\mathcal I_N$ at the tensor CGL grid (endpoints included). Padding: $\mathcal I_M$ then $\Pi_N$. Chebyshev truncation
> never in a residual. $\Pi_N$ for initial data and inter-mesh transfer. No quadrature applied to Galerkin integrands.
>
> **C9 Conservation test.** $\sum_i\frac{\Delta s_i}{2}\int u_i(\xi,1)d\xi$ conserved up to boundary fluxes and the
> residual mean $\sum_i\frac{\Delta s_i}2\iint\mathcal R_i$; element balance (3.4) to round-off at convergence.
>
> **C10 Jacobian, solver.** Matrix-free JFNK; global Jacobian never formed. Block tridiagonal structure, element
> blocks $m(N+1)^2$, face couplings rank $\le m(N+1)$; slabs sequential. Baseline preconditioner: exact element
> blocks; recommended next: block-tridiagonal line solve per pipe (assembled blocks; cyclic correction if periodic; Schur
> complement at junctions/0D volumes; bordered system for point kinetics; Rem 5.5). Non-smooth branches frozen within a linear solve;
> troubled-cell switching only between Newton solves.

## 9. Test cases for L0-D and L1

| # | Test | Expected (from) |
|---|---|---|
| 1 | Lifting: $\int\ell^\pm T_j=T_j(\pm1)$, $\ell^+(1)=(N+1)^2/2$ | exact (Prop 2.2) |
| 2 | ODE slab $y'=\lambda y$: slab end $=R_{N,N+1}(\lambda\Delta t)$, order $2N+1$; L-stability at $\lambda\Delta t=-10^8$ | Props 4.2–4.4 |
| 3 | ODE $y'=-y^2$: exact products $\ge2N+1$; CGL collocation $N+1$ / $N+2$ (odd/even) | Rem 4.6 |
| 4 | Linear advection: energy identity per slab to round-off, CFL 0.3 and 10 | Prop 7.1 |
| 5 | Linear advection: $L^2$ order $N+1$ at CFL 0.5; $\ge N+1$ at CFL 10 | Rem 7.3 |
| 6 | Slab-end map vs $R_{N,N+1}(\Delta tL_h)$ (small $K$) | Prop 7.2 |
| 7 | Strong vs weak residual moments on a random state, $N=1..8$ | Prop 2.6 |
| 8 | Burgers (exact products and collocated variants), smooth **and discontinuous** data, non-uniform mesh: element balance (3.4) and $\sum\int u$ to round-off + residual mean; negative control: $\partial_\xi\Pi_Nf$ (project first) must fail for $N\ge2$ | Props 3.3 (iv), 6.8, Rem 3.6, C5/C8 |
| 9 | Burgers: order $N+1$ before shock formation | Rem 7.3, Prop 6.6 |
| 10 | Block-Jacobi GMRES iterations vs CFL $\{0.1,1,4,16,64\}$ (cf. Rem 5.4 table; entries at the cap $\mathrm{rank}\,\mathcal E+1$ are not growth data; report restarted SPGMR counts with the KINSOL `maxl` actually used) | Rem 5.4 |
| 11 | Face-Jacobian rank $=\mathrm{rank}(\partial D^\mp)(N+1)$ | Prop 5.2 |
| 12 (L1) | Toy NCP system with $c^TB\equiv0$: $c^Tq$ conserved, components not | Prop 3.4 |
| 13 (L1) | Acoustics at $M\in\{1,0.1,0.01\}$: block-Jacobi vs line solve iterations; line solve == dense solve (non-periodic) | Rem 5.4–5.5 |
| 14 (L3) | NCP closed form (3.3) vs high-precision quadrature for random BN states | Prop 3.8 |

## 10. Open questions and risks

1. **Preconditioner beyond L0 (decision needed).** Block-Jacobi will not suffice at low Mach or acoustic CFL
   $\gg1$ (and restarted SPGMR stagnates earlier than the full-GMRES counts of Rem 5.4). Proposal: per-pipe
   block-tridiagonal solve from L1 on, at $\approx2.2$–$5.3\times$ the block-Jacobi factorization cost with the
   caveats of Rem 5.5 (assembled blocks, cyclic correction, junction Schur complement, bordered kinetics).
2. **Newton robustness** with discontinuities at large CFL: globalization and the D6 slab-restart loop are
   needed before L1 shock tubes.
3. **L2b gate wording:** $2N+1$ at slab ends needs exact products for kinetics/poison terms (now the default).
4. **No nonlinear stability at high order:** positivity/entropy rest on D6; its coupling to implicit slabs
   (switching, smoothness for Newton) is open.
5. **Path-conservative convergence error** near resonance and at area jumps: to be measured in L3/L6.
6. **Closure linearity:** Prop. 3.8 requires closures affine in primitives; mass-weighted or EOS-dependent
   closures (T2) fall back to Clenshaw–Curtis in $\sigma$.
7. **Proof gaps:** Lax–Wendroff for the polynomial space-time solution (sketch); global $N+1$ for the nonlinear
   collocated scheme (not proved); stiff order $N+1$ (numerical, with the explanation of Rem 4.7).
8. **Stiff sources: exact products vs collocation (decision for the lead).** Exact products + $\Pi_N$ (default,
   #29) give $2N+1$ at slab ends for non-stiff terms (Rem 4.6), but for stiff relaxation toward a time-varying
   equilibrium (D5) CGL-collocated forcing is several orders more accurate at slab ends (Rem 4.7). The default
   is unchanged in this chapter.

## 11. References

- R. Abgrall, S. Karni, A comment on the computation of non-conservative products, *J. Comput. Phys.* 229 (2010) 2759–2763.
- H.L. Atkins, C.-W. Shu, Quadrature-free implementation of discontinuous Galerkin method for hyperbolic equations, *AIAA J.* 36 (1998) 775–782.
- C. Canuto, M.Y. Hussaini, A. Quarteroni, T.A. Zang, *Spectral Methods: Fundamentals in Single Domains*, Springer, 2006.
- M.J. Castro, P.G. LeFloch, M.L. Muñoz-Ruiz, C. Parés, Why many theories of shock waves are necessary: convergence error in formally path-consistent schemes, *J. Comput. Phys.* 227 (2008) 8107–8129.
- M.J. Castro, U.S. Fjordholm, S. Mishra, C. Parés, Entropy conservative and entropy stable schemes for nonconservative hyperbolic systems, *SIAM J. Numer. Anal.* 51 (2013) 1371–1391, doi:10.1137/110845379.
- J. Chan, On discretely entropy conservative and entropy stable discontinuous Galerkin methods, *J. Comput. Phys.* 362 (2018) 346–374, doi:10.1016/j.jcp.2018.02.033.
- S. Clain, S. Diot, R. Loubère, A high-order finite volume method for systems of conservation laws — Multi-dimensional Optimal Order Detection (MOOD), *J. Comput. Phys.* 230 (2011) 4028–4050.
- G. Dal Maso, P.G. LeFloch, F. Murat, Definition and weak stability of nonconservative products, *J. Math. Pures Appl.* 74 (1995) 483–548.
- M.C. Delfour, W. Hager, F. Trochu, Discontinuous Galerkin methods for ordinary differential equations, *Math. Comp.* 36 (1981) 455–473.
- M. Dumbser, O. Zanotti, R. Loubère, S. Diot, A posteriori subcell limiting of the discontinuous Galerkin finite element method for hyperbolic conservation laws, *J. Comput. Phys.* 278 (2014) 47–75.
- T.C. Fisher, M.H. Carpenter, High-order entropy stable finite difference schemes for nonlinear conservation laws: finite domains, *J. Comput. Phys.* 252 (2013) 518–557.
- G.J. Gassner, A skew-symmetric discontinuous Galerkin spectral element discretization and its relation to SBP-SAT finite difference methods, *SIAM J. Sci. Comput.* 35 (2013) A1233–A1253.
- H. Guillard, C. Viozat, On the behaviour of upwind schemes in the low Mach number limit, *Comput. Fluids* 28 (1999) 63–86.
- E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd rev. ed., Springer, 1996.
- H.T. Huynh, A flux reconstruction approach to high-order schemes including discontinuous Galerkin methods, AIAA Paper 2007-4079, 2007.
- G.-S. Jiang, C.-W. Shu, On a cell entropy inequality for discontinuous Galerkin methods, *Math. Comp.* 62 (1994) 531–538.
- C. Johnson, J. Pitkäranta, An analysis of the discontinuous Galerkin method for a scalar hyperbolic equation, *Math. Comp.* 46 (1986) 1–26.
- C.M. Klaij, J.J.W. van der Vegt, H. van der Ven, Space–time discontinuous Galerkin method for the compressible Navier–Stokes equations, *J. Comput. Phys.* 217 (2006) 589–611.
- D.A. Knoll, D.E. Keyes, Jacobian-free Newton–Krylov methods: a survey of approaches and applications, *J. Comput. Phys.* 193 (2004) 357–397.
- D.A. Kopriva, G.J. Gassner, On the quadrature and weak form choices in collocation type discontinuous Galerkin spectral element methods, *J. Sci. Comput.* 44 (2010) 136–155, doi:10.1007/s10915-010-9372-3.
- P.D. Lax, B. Wendroff, Systems of conservation laws, *Comm. Pure Appl. Math.* 13 (1960) 217–237.
- P. Lesaint, P.A. Raviart, On a finite element method for solving the neutron transport equation, in: C. de Boor (ed.), *Mathematical Aspects of Finite Elements in Partial Differential Equations*, Academic Press, 1974, 89–123, doi:10.1016/B978-0-12-208350-1.50008-X.
- V.A. Mousseau, D.A. Knoll, W.J. Rider, Physics-based preconditioning and the Newton–Krylov method for non-equilibrium radiation diffusion, *J. Comput. Phys.* 160 (2000) 743–765, doi:10.1006/jcph.2000.6488.
- C. Parés, Numerical methods for nonconservative hyperbolic systems: a theoretical framework, *SIAM J. Numer. Anal.* 44 (2006) 300–321.
- A. Prothero, A. Robinson, On the stability and accuracy of one-step methods for solving stiff systems of ordinary differential equations, *Math. Comp.* 28 (1974) 145–162.
- S. Rhebergen, O. Bokhove, J.J.W. van der Vegt, Discontinuous Galerkin finite element methods for hyperbolic nonconservative partial differential equations, *J. Comput. Phys.* 227 (2008) 1887–1922.
- X. Zhang, C.-W. Shu, On positivity-preserving high order discontinuous Galerkin schemes for compressible Euler equations on rectangular meshes, *J. Comput. Phys.* 229 (2010) 8918–8934.

## 12. Check scripts

Run from `docs/theory/checks/` with a venv containing `sympy`, `mpmath`, `numpy`; each prints PASS/FAIL and
exits nonzero on failure. Run with single-threaded BLAS (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) on a loaded
machine. Runtimes below were measured that way (209/209 checks).

| Script | Verifies | Checks | Runtime |
|---|---|---|---|
| `t1_lifting.py` | Prop 2.2, 2.3, 2.5, Rem 2.4 | 6 | ~45 s |
| `t1_strong_weak.py` | Prop 2.6, Rem 2.9 | 17 | ~1 s |
| `t1_conservation.py` | Props 3.3, 3.4, 6.5, 6.6, Rem 3.5, 4.5 | 27 | ~5 s |
| `t1_path_integral.py` | Props 3.8, 6.8; Prop 3.3 (iv) and C5/C8 order of operations (Burgers slabs, discontinuous data) | 21 | ~25 s |
| `t1_time_dg.py` | Props 4.2–4.4, Rem 4.6, 4.7 (incl. $\Pi_N$ vs $\mathcal I_N$ forcing) | 55 | ~30 s |
| `t1_spacetime_linear.py` | Props 5.2 (incl. Rusanov face Jacobian), 7.1, 7.2, Rem 5.4 (GMRES caps), 5.5 (line solve), 7.3, 7.4 | 48 | ~10 s |
| `t1_collocation.py` | Props 6.1, 6.3, 6.4, Ex 6.2 | 35 | ~3 s |
