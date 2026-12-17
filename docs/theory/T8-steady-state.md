# T8. Steady states, pseudo-transient continuation and calibration equations

Status: theory chapter for work package WP-T8 (issue #86). It supports decisions D21 and D22 (DCD steady-state acceptance and method, ADR 0021 and 0022), the proposed decision D24 (KINSOL outcome and steady-state certificate, PR #116, open when this was written) and the steady-state driver WP-SS (issue #88). It uses T1 (slab residual, lifting, time DG), D16 (KINSOL defaults only), D17 (solver scaling, ADR 0017), and refers to T6 (junctions) and T7 (Jacobians and preconditioners).

Every result carries one of these labels.

- **proved**: the proof is in this chapter.
- **cited**: taken from the literature. The reference list says for each source whether it was read.
- **numerical**: observed in the check scripts on a model problem; no proof.
- **conjecture / derived**: an argument is given, but it is not a proof for the full model.

All numbers quoted from check scripts come from `docs/theory/checks/t8_*.py` (Section 11). The model problem of the scripts is a closed or open loop of a perfect gas (quasi-1D Euler equations, Chebyshev coefficients per element, the liftings of T1, Rusanov fluctuations) with a pump-like momentum source, wall friction, two form losses, gravity on a loop with a riser and a downcomer, a heater with prescribed power and a cooler with a heat transfer coefficient. It is not the n-phase model. Statements about the n-phase Baer–Nunziato system and about the APR1400 model are consequences drawn from the structure, and are labelled as such.

## Summary of results

| # | Statement | Label |
|---|---|---|
| Prop. 2.1 | A state constant in slab time solves the slab equations if and only if the spatial residual vanishes, for every $\Delta t$ and every time degree | proved |
| Prop. 2.2 | Slab Jacobian at a steady state is $L_\tau\otimes I+\tfrac{\Delta t}{2}I\otimes J$; regular whenever $\operatorname{spec}(J)\subset\{\operatorname{Re}\ge 0\}$, also if $J$ is singular | proved |
| Prop. 2.4 | Linearized slab-end map is $R_{N_t,N_t+1}(-\Delta t\,J)$ | proved (uses T1) |
| Prop. 3.1 | Closed loop: $c^TG\equiv 0$ for the mass functional, so $J$ is singular at every state | proved; "exactly one zero singular value" numerical |
| Prop. 3.2 | Bordering with a mass-source multiplier and one level equation is regular iff $l^Tb\ne0$ and $c'n\ne0$; the multiplier vanishes at the root | proved |
| Prop. 3.4 | At rest without sources the kernel of $J$ contains $KN+2$ independent modes | proved ($\supseteq$), numerical ($=$) |
| Prop. 4.1 | With the D17 pseudo-mass $M=\operatorname{diag}(T/U)$: $\rho(M^{-1}J)\le1$; for $\Delta\tau<1$ the pseudo-step matrix is strictly diagonally dominant with inverse bounded by $\Delta\tau/(1-\Delta\tau)$, for any $J$ | proved |
| Prop. 4.2 | A limit of the continuation is a root; near a regular root the error contracts at rate $O(1/\Delta\tau)$ | proved |
| Thm. 4.3 | Convergence of pseudo-transient continuation (Kelley and Keyes) | cited, primary source **not read** |
| Prop. 4.4 | The linearization defect $\Theta$ of a pseudo-step is $O(\Delta\tau^2)$ | proved |
| Alg. 4.8 | Step rule: $\Delta\tau_0=\tfrac12$, growth $\max(1,1/(2\sqrt{\Theta}))$, halving on a failed solve | design; constants derived in 4.1, 4.4, 4.5; behaviour numerical |
| Def. 5.1, Prop. 5.2 | Certificate of a steady state; at most five KINSOL calls from a start with $B_0\le T$ | definition (as D24); bound proved from the stopping tests |
| Prop. 5.3 | A certified state is accepted at the initial guess by the null-transient slab for every $\Delta t$ ($N_t\ge1$; $N_t=0$ if $J_{ii}\ge0$) | proved for $N_t\le 8$ |
| Prop. 6.1, 6.2 | Slab identity; drift of the null transient bounded by $(1+C_P)\lVert J^{-1}\rVert\lVert G(w_0)\rVert$ | proved (linearized; nonlinear under a contraction assumption) |
| Rem. 6.3 | The null transient sees an instability with growth rate $\sigma$ only if $\sigma\Delta t<z^*_{N_t}$ | numerical evaluation of the Padé formula, real $\sigma$ |
| Rem. 6.4 | Slab size of the null transient $\Delta t_c$ (D26); for complex growth rates the visible set lies in $\operatorname{Re}z>0$ inside $\lvert z\rvert<z^*_{N_t}$ | decision (D26); numerical on a grid |
| Prop. 7.1 | Scaled condition number of $J$ grows as the Mach number falls | numerical |
| Prop. 7.2 | Round-off floor of dynamic-pressure terms in a certified state is $\gamma_n/M^2$ | derived |
| Prop. 8.1, 8.2 | Bordered calibration system: $\det\mathcal J=\det J\det\Sigma$ with $\Sigma=dy/d\theta$; norm bound of the inverse | proved |
| Prop. 8.4 | Calibration rows without pseudo-mass: $\Sigma(\Delta\tau)=O(\Delta\tau)$ if $c_\theta=0$ | proved (first order); orders numerical |
| Prop. 8.5 | Pseudo-stability implies $\det(M^{-1}\mathcal J)>0$; a reversed row gives a real unstable pseudo-mode | proved |
| Rem. 8.6 | Oriented rows with pseudo-mass can still have oscillatory unstable pseudo-modes | numerical |
| Alg. 8.7, Prop. 8.9 | Staged calibration with target-path fallback; the path terminates if $\mathcal J$ is regular along it | design; proved from the implicit function theorem |
| Prop. 8.11, 8.12 | Bordered preconditioners: identity for the full border; block-triangular form needs at most $p+2$ GMRES iterations with an exact field solve | proved |
| Rem. 8.13 | Without a shift, the Schur complement built from element-block Jacobi is singular | numerical, with reason |

## 1. Setting and notation

**Semi-discrete system.** After the spatial discretization of T1 the unknown is the vector $w\in\mathbb R^n$ of spatial Chebyshev coefficients of all fields in all components, and

$$\frac{dw}{dt}+G(w)=0. \tag{1.1}$$

$G$ is the spatial residual in coefficient form: volume terms, liftings of the interface fluctuations, sources, junction and boundary equations. Algebraic equations (junction constraints of T6, prescribed boundary states) have no time derivative; they are rows of $G$ with a zero entry in the mass matrix. For readability (1.1) is written with a unit mass matrix. Section 4 does not need it. In Section 2 an algebraic row of a $\tau$-constant state reduces to $G_i(w)=0$ directly. $J(w)=G'(w)$ is the steady Jacobian.

**Slab residual.** On a slab $[t^n,t^n+\Delta t]$ with $\tau\in[-1,1]$ and $u(\tau)=\sum_{k=0}^{N_t}\hat u_kT_k(\tau)$, T1 (2.3) and (4.1) give

$$R(\hat u;u^{\rm prev})=(L_\tau\otimes I)\,\hat u-\hat\ell^-\otimes u^{\rm prev}+\frac{\Delta t}{2}\,\Pi_\tau\big[G(u(\tau))\big],\qquad L_\tau=D+\hat\ell^-(e^-)^T. \tag{1.2}$$

$D$ is the Chebyshev differentiation matrix in $\tau$, $\hat\ell^-$ the coefficient vector of the lifting at $\tau=-1$, $e^-_k=T_k(-1)=(-1)^k$, and $\Pi_\tau$ the interpolation at the Chebyshev–Gauss–Lobatto nodes in $\tau$ followed by the transform to coefficients. The end value is $u(1)=\sum_k\hat u_k$.

**D17 quantities.** $U_i>0$ is the magnitude of unknown $i$, $T_i=\sum_j\lvert J_{ij}\rvert U_j$ the magnitude of row $i$, $B$ the per-field maximum of the residual of the canonical predictor, $\gamma_n=nu_r/(1-nu_r)$ with $u_r=\varepsilon/2$, and $S_i=\max(B_i,\,100\,\gamma_nT_i/u^{1/3})$ with $u=\varepsilon$ (KINSOL's `uround`). KINSOL's default tests are $\max_i\lvert F_i\rvert/S_i\le u^{1/3}$ after a step and $\le0.01\,u^{1/3}$ at the initial guess (`kinsol.c`, v7.9.0, read in the pinned source). In terms of the residual:

$$\text{initial-guess test:}\quad \lvert F_i\rvert\le\max\big(0.01\,u^{1/3}B_i,\ \gamma_nT_i\big),\qquad \text{stopping test:}\quad \lvert F_i\rvert\le\max\big(u^{1/3}B_i,\ 100\,\gamma_nT_i\big). \tag{1.3}$$

**Scaled quantities.** $\hat U=\operatorname{diag}(U)$, $\hat T=\operatorname{diag}(T)$, $\hat J=\hat T^{-1}J\hat U$, $\hat g=\hat T^{-1}G$, and $\rho(w)=\lVert\hat g\rVert_\infty=\max_i\lvert G_i\rvert/T_i$. By construction every row of $\lvert\hat J\rvert$ sums to one.

**Definition 1.1 (discrete steady state).** $w^*$ is a discrete steady state for a slab size $\Delta t$ and a time degree $N_t$ if the slab equations $R(\hat u;w^*)=0$ have the solution $u(\tau)\equiv w^*$.

## 2. Steady states of the slab equations

**Proposition 2.1 (equivalence; proved).** Let $w,w^{\rm prev}\in\mathbb R^n$ and $\hat u=e_0\otimes w$ (constant in $\tau$).

(a) If $w^{\rm prev}=w$, then $R=\frac{\Delta t}{2}\,e_0\otimes G(w)$: the residual is $\frac{\Delta t}{2}G(w)$ in the $T_0$ rows and zero in all other rows.

(b) In general $R=\hat\ell^-\otimes(w-w^{\rm prev})+\frac{\Delta t}{2}\,e_0\otimes G(w)$. For $N_t\ge1$, $\hat\ell^-$ is not a multiple of $e_0$, so a $\tau$-constant state solves the slab equations if and only if $w=w^{\rm prev}$ and $G(w)=0$.

(c) For $N_t=0$ the slab equation is backward Euler, $\tfrac12(w-w^{\rm prev})+\tfrac{\Delta t}{2}G(w)=0$; every solution is $\tau$-constant, and $w=w^{\rm prev}$ holds if and only if $G(w)=0$.

Hence $w^*$ is a discrete steady state in the sense of Definition 1.1 if and only if $G(w^*)=0$, for every $\Delta t>0$ and every $N_t\ge0$.

*Proof.* $De_0=0$ and $(e^-)^Te_0=1$, so $(L_\tau\otimes I)(e_0\otimes w)=\hat\ell^-\otimes w$. $G(u(\tau))=G(w)$ at every node, and the interpolant of a constant has the coefficients $e_0\otimes G(w)$. This gives (b), and (a) with $w^{\rm prev}=w$. For $N_t\ge1$ the lifting has a nonzero coefficient with index $k\ge1$ (T1 Section 2.1; in the script the norm of the coefficients with $k\ge1$ is at least $2.13\,\lvert\hat\ell^-_0\rvert$ for $N_t=1..4$), so the rows $k\ge1$ of (b) force $w=w^{\rm prev}$ and row 0 then gives $G(w)=0$. (c): for $N_t=0$, $L_\tau=\hat\ell^-=\tfrac12$. $\square$

Checks: E1 (deviation $6\times10^{-17}$ for $N_t=0..4$, $\Delta t=0.1$ and $10$), E2, E3, E8.

Part (a) is the relation D17 uses: for the constant predictor, $B=\frac{\Delta t}{2}\max\lvert G(w)\rvert$. The steady residual is the slab residual of the constant predictor divided by $\Delta t/2$, so the steady-state driver needs no second residual code path.

**Proposition 2.2 (slab Jacobian at a steady state; proved).** At $\hat u=e_0\otimes w^*$,

$$\frac{\partial R}{\partial\hat u}=L_\tau\otimes I+\frac{\Delta t}{2}\,I\otimes J(w^*).$$

Its eigenvalues are $\lambda+\frac{\Delta t}{2}\mu$ with $\lambda\in\operatorname{spec}(L_\tau)$, $\mu\in\operatorname{spec}(J)$. $\operatorname{spec}(L_\tau)\subset\{\operatorname{Re}>0\}$. Therefore the slab Jacobian is regular if $\operatorname{spec}(J)\subset\{\operatorname{Re}\ge0\}$, in particular also when $J$ is singular. If $J$ has an eigenvalue $\mu$ with $\operatorname{Re}\mu<0$, the slab Jacobian is singular for the slab sizes $\Delta t=-2\lambda/\mu$, $\lambda\in\operatorname{spec}(L_\tau)$, that are real and positive.

*Proof.* The derivative of $\Pi_\tau[G(u(\tau))]$ at a $\tau$-constant state is $\Pi_\tau\circ(I\otimes J)\circ\Pi_\tau^{-1}=I\otimes J$, because $J$ is the same at every node. The two terms commute, so with Schur forms of $L_\tau$ and $J$ the sum is upper triangular with diagonal $\lambda_i+\frac{\Delta t}{2}\mu_j$. The stability function of the slab is $R(z)=\mathbf 1^T(L_\tau-\tfrac z2I)^{-1}\hat\ell^-$, the Padé approximant $R_{N_t,N_t+1}$ (T1 Section 4.1). Its poles are $2\lambda$; it is A-stable, so no pole has $\operatorname{Re}\le0$ (T7 Prop. 4.2 states the same). $\square$

Checks: E4 to E7 ($\min\operatorname{Re}\operatorname{spec}(L_\tau)=0.5$ for $N_t=0..6$).

**Remark 2.3.** (i) The slab problem started at a steady state is well posed even where the steady problem is not (closed loop, Section 3): the time derivative fixes the conserved quantities. This is why a transient run "to steady state" never notices the singular steady Jacobian, and why it converges only as fast as the slowest physical mode. (ii) A slab solution with $u(1)=u^{\rm prev}$ that is not constant in $\tau$ is not a steady state. By Proposition 6.1 it only has $\int G\,d\tau=0$. Near a root with regular slab Jacobian it cannot occur, because the constant solution is locally unique.

**Proposition 2.4 (linearized slab-end map; proved with T1).** Let $\Phi_{\Delta t}$ map $u^{\rm prev}$ to $u(1)$. At a root $w^*$ with regular slab Jacobian, $\Phi_{\Delta t}'(w^*)=P:=R_{N_t,N_t+1}(-\Delta t\,J)$.

*Proof.* Differentiating $R(\hat u;u^{\rm prev})=0$: $\delta\hat u=(L_\tau\otimes I+\frac{\Delta t}{2}I\otimes J)^{-1}(\hat\ell^-\otimes\delta u^{\rm prev})$ and $\delta u(1)=(\mathbf 1^T\otimes I)\,\delta\hat u$. This is the scalar formula $R(z)=\mathbf 1^T(L_\tau-\frac z2)^{-1}\hat\ell^-$ evaluated at the matrix $z=-\Delta t\,J$. $\square$

Checks: E9, E10.

## 3. When the steady problem is singular

### 3.1 Closed loops

**Proposition 3.1 (closed loop; proved).** Let the model have no boundary through which mass passes, and let $c\in\mathbb R^n$ be the mass functional, $c^Tw=\sum_k\int A\,\alpha_k\rho_k\,dx$ (linear in the coefficients). Then $c^TG(w)=0$ for every $w$, $c^TJ(w)=0$ for every $w$, and $J$ is singular at every state. Roots of $G$ are not isolated: if $\operatorname{rank}J=n-1$ at a root, the roots form a curve parametrized by the mass.

*Proof.* The scheme conserves mass (T1 Section 3.3; T6 Prop. 4.2 for networks), so $\frac{d}{dt}c^Tw=-c^TG(w)=0$ along every solution, and every $w$ is an initial value. Differentiate. The last statement is the implicit function theorem applied to $G$ restricted to a level set of $c^Tw$. $\square$

Checks: P5, P6 (scaled singular values of the toy loop: $3\times10^{-18}$, then $5.8\times10^{-5}$: exactly one zero, numerical).

If every heat exchange is a prescribed power, the total energy is a second invariant, $J$ has a second zero singular value, and a steady state exists only if the powers sum to zero. A steady closed loop therefore needs at least one heat sink that depends on the state. In the plant model this is the steam generator.

**Proposition 3.2 (bordering; proved).** Let $\operatorname{rank}J=n-1$ with $l^TJ=0$, $Jn=0$, $l,n\ne0$. For $b\in\mathbb R^n$ and a row $c'$,

$$\begin{pmatrix}J&b\\c'&0\end{pmatrix}\ \text{is regular}\iff l^Tb\ne0\ \text{and}\ c'n\ne0.$$

Consider $G(w)+b\,\lambda=0$, $\ell(w)=\bar\ell$ with $\ell'=c'$, for a closed loop with $l=c$ and $c^Tb\ne0$. Every solution has $\lambda=0$, so it is a root of $G$ itself.

*Proof.* ($\Leftarrow$) If $Jv+b\mu=0$ and $c'v=0$, multiply by $l^T$: $\mu\,l^Tb=0$, so $\mu=0$, $v=\alpha n$, $\alpha\,c'n=0$, so $v=0$. ($\Rightarrow$) If $l^Tb=0$, then $(l^T,0)$ is a left null vector; if $c'n=0$, then $(n,0)$ is a right null vector. For the last statement multiply $G+b\lambda=0$ by $c^T$ and use Proposition 3.1. $\square$

This is the standard bordering lemma (see Govaerts 2000, not read). Checks: P7 ($\lvert l^Tb\rvert/\lvert b\rvert=0.065$, $\lvert c'n\rvert/\lvert c'\rvert=0.11$, scaled condition number $2.3\times10^4$), P8 ($\lambda=-4\times10^{-15}$).

**Remark 3.3 (how the pressure level is fixed).** $b$ is a mass source in one element or node and $\ell$ the quantity that fixes the level: a pressure, or the total mass.

- *M1 (D22): pressure boundary at the surge line.* The loop is open; a reservoir fixes the pressure. No border is needed, $J$ is regular (P9: scaled condition number $2.4\times10^4$), and all pseudo-modes are stable (Remark 8.6).
- *Closed system with a level equation.* The multiplier is a numerical device with value zero at the root. The source must add fluid with its enthalpy. A source in the mass equation alone, at fixed momentum and total energy, does not change the pressure of a fluid at rest ($\partial p/\partial\rho$ at fixed $m$, $E$ is $(\gamma-1)u^2/2$ for the perfect gas), and the bordered matrix was singular at rest in the toy. This was observed during development; it is not in the check scripts.

### 3.2 States at rest and stagnant branches

**Proposition 3.4 (kernel at rest; inclusion proved, equality numerical).** Consider a closed ring of $K$ elements of degree $N$, single-phase Euler equations, Rusanov fluctuations, no sources and no gravity, at a uniform state at rest. The kernel of $J$ contains (i) every continuous piecewise polynomial density perturbation at constant pressure and zero velocity ($KN$ dimensions), (ii) the uniform pressure perturbation, (iii) the uniform momentum perturbation. The scripts find $\dim\ker J=KN+2$ exactly (P10: 8, 14, 26 for $(K,N)=(6,1),(6,2),(8,3)$).

*Proof of the inclusion.* For (i): $\delta m=0$, $\delta p=0$ give $\delta f=0$ for $f=(m,\,m^2/\rho+p,\,(E+p)m/\rho)$ at $m=0$, so the volume terms vanish; the Rusanov fluctuation is proportional to the jump of $\delta w$, which vanishes for continuous $\delta\rho$. Continuous piecewise polynomials of degree $N$ on a ring of $K$ elements have dimension $K(N+1)-K$. For (ii) and (iii) the perturbation of the flux is uniform and the state is continuous. $\square$

**Remark 3.5 (consequences; derived).**

1. *Stagnant branches.* In a branch without throughflow and without heat exchange the temperature profile is not determined by the steady equations. Gravity reduces the kernel but does not remove it: every hydrostatic stratification is steady. A continuation started from an initial guess converges to a state whose stagnant temperature is that of the guess. For the plant model this concerns the surge line, the pressurizer liquid at M1 and dead legs. The model must fix their thermal state: a heat structure with losses, or a declared temperature as an input (class I).
2. *Zero-flow limit.* Along a continuation from rest, the first steps pass through states with a large near-kernel. Proposition 4.1 covers them: the pseudo-step matrix is regular for $\Delta\tau<1$ whatever the kernel of $J$ is.
3. *M2 (two-phase pressurizer node).* In the steady state the surge flow is zero and, with frozen controllers, heater power and spray flow are zero or prescribed. The pressurizer is then a stagnant node. Counting invariants: the total mass of the closed system (Proposition 3.1) and the energy of the stagnant node. Two inputs are needed. D22 provides them: the pressure (A3) and the pressurizer water volume (E4). In equations: the node state is prescribed by $(p,V_w)$ at saturation, and the surge-line flow equation is replaced by one border pair as in Proposition 3.2 (multiplier: mass exchange with the node; level equation: the prescribed state). This count is an argument, not a proof for the n-phase model. By D26 (ADR 0026 §5) it is the design of record for M2, and the rank is checked numerically: WP-SS provides the check and WP-S2 runs it on the model. The check computes the singular values of the D17-scaled bordered steady Jacobian at the stage 1 state. The model is rank deficient, and the gate cannot be evaluated, if a pivot is zero or not finite or if $\sigma_{\min}\le\gamma_n\,\sigma_{\max}$, with $\gamma_n$ of D17 (the round-off level of the scaled matrix, not a chosen threshold). Reported, not judged (D16): $\sigma_{\min}/\sigma_{\max}$ and the unknowns with the largest components in the singular vector of $\sigma_{\min}$. If the check fails, the count is wrong for the model and the question returns to the decision authority with that singular vector (Section 9, R9).

## 4. Pseudo-transient continuation

### 4.1 The pseudo-step

Pseudo-transient continuation (PTC) integrates $M\,dw/d\tilde\tau+G(w)=0$ with backward Euler steps and a step size that grows:

$$G(u)+\frac{M_k}{\Delta\tau_k}(u-u_k)=0,\qquad M_k=\operatorname{diag}\big(T_i(u_k)/U_i(u_k)\big). \tag{4.1}$$

The mass is that of D17. $T_i/U_i$ has the unit of the residual row divided by the unit of the unknown, so $\Delta\tau$ is a pure number. The local pseudo-time step of unknown $i$ is $\Delta\tau\,U_i/T_i$. For an advection row $T_i/U_i$ is of the order of the wave speed divided by the local node spacing, so $\Delta\tau$ is a CFL number and (4.1) is local time stepping. Algebraic rows get a pseudo-mass as well; this is allowed because pseudo-time has no physical meaning.

In scaled variables, $\hat T^{-1}\big(J+M/\Delta\tau\big)\hat U=\hat J+I/\Delta\tau$.

**Proposition 4.1 (the D17 pseudo-mass normalizes the step; proved).** For any $J$ with $T_i>0$ in every row:

(a) $\lVert\hat J\rVert_\infty=1$, and $M^{-1}J=\hat U\hat J\hat U^{-1}$, so $\rho(M^{-1}J)\le1$.

(b) For $\Delta\tau<1$ the matrix $\hat J+I/\Delta\tau$ is strictly diagonally dominant by rows, hence regular, and

$$\big\lVert(\hat J+I/\Delta\tau)^{-1}\big\rVert_\infty\le\frac{\Delta\tau}{1-\Delta\tau}.$$

(c) The linearized pseudo-step $\delta=-(J+M/\Delta\tau)^{-1}G(u_k)$ satisfies $\max_i\lvert\delta_i\rvert/U_i\le\frac{\Delta\tau}{1-\Delta\tau}\,\rho(u_k)$. For $\Delta\tau\le\tfrac12$ the relative change of every unknown is at most the relative residual $\rho(u_k)$.

This holds for singular $J$, for a closed loop without border, and at rest.

*Proof.* (a) Row sums of $\lvert\hat J\rvert$ are $\sum_j\lvert J_{ij}\rvert U_j/T_i=1$. (b) $1/\Delta\tau+\hat J_{ii}\ge1/\Delta\tau-\lvert\hat J_{ii}\rvert>1-\lvert\hat J_{ii}\rvert=\sum_{j\ne i}\lvert\hat J_{ij}\rvert$. The bound is the Neumann series of $\Delta\tau\,(I+\Delta\tau\hat J)^{-1}$ with $\lVert\Delta\tau\hat J\rVert_\infty=\Delta\tau<1$. (c) $\hat U^{-1}\delta=-(\hat J+I/\Delta\tau)^{-1}\hat g$. $\square$

Checks: P11 (four cases including the singular closed loop), P12 (the bound is attained to 0.994).

**Proposition 4.2 (limit and terminal rate; proved).** (a) If the iterates of (4.1) converge, $\Delta\tau_k$ is bounded below and $M_k$ is bounded, the limit is a root of $G$. (b) Let $u^*$ be a root with regular $J$, $J$ Lipschitz with constant $\gamma$ near $u^*$, $e=u_k-u^*$, and let $u_+$ be one Newton step for (4.1) from $u_k$. Then

$$u_+-u^*=\Big(J_k+\frac{M_k}{\Delta\tau}\Big)^{-1}\Big(\frac{M_k}{\Delta\tau}\,e-r\Big),\qquad\lVert r\rVert\le\frac\gamma2\lVert e\rVert^2 .$$

The error contracts linearly with a factor $O(1/\Delta\tau)$, superlinearly if $\Delta\tau_k\to\infty$, and quadratically if $1/\Delta\tau_k=O(\lVert e_k\rVert)$.

*Proof.* (a) $G(u_{k+1})=-\frac{M_k}{\Delta\tau_k}(u_{k+1}-u_k)\to0$. (b) $G(u_k)=J_ke+r$ by Taylor expansion about $u_k$ and $G(u^*)=0$; insert in $u_+=u_k-(J_k+M_k/\Delta\tau)^{-1}G(u_k)$. $\square$

### 4.2 What the literature provides

**Theorem 4.3 (Kelley and Keyes 1998; cited, primary source not read).** The following is taken from the summary in Gropp, Keyes, McInnes and Tidriri (ICASE Report 98-24, Section 2.1), which I read; the paper itself was not obtainable. The analysed iteration is one Newton step per pseudo-time step,

$$u^{l+1}=u^l-\big(\tau_l^{-1}I+f'(u^l)\big)^{-1}f(u^l),$$

with the step size from switched evolution relaxation (SER), $\tau_l=\tau_{l-1}\lVert f(u^{l-1})\rVert/\lVert f(u^l)\rVert$. The analysis distinguishes three phases: an initial phase in which the step is small and the iteration follows the pseudo-transient, a middle phase in which the step grows, and a terminal phase of Newton convergence. The summary names as the critical assumption a bound $\lVert(I+\tau f'(u))^{-1}\rVert\le(1+\beta\tau)^{-1}$ near the steady state, a stability condition on the root. The stated conclusion is: "either convergence or easily detectable contraction of $\tau$ toward 0". The summary also lists two other step-size laws (based on the temporal truncation error and on the change of the solution) and notes that implementations clip the growth of the step.

What this chapter does **not** claim (as required by D24 item 4): that this theorem covers Algorithm 4.8 or the current stdg wrapper. Both differ from the analysed form: they solve each pseudo-step with several line-search Newton iterations, they use a different mass, and Algorithm 4.8 uses a different step law. Remark 8.6 shows that the stability assumption fails for bordered systems. The guarantees for Algorithm 4.8 are Propositions 4.1, 4.2 and 4.4 and the stall detection of Algorithm 4.8, and nothing more. Its convergence from a given start is a numerical observation.

Later analyses exist for differential-algebraic systems (Coffey, Kelley and Keyes 2003), nonsmooth residuals (Fowler and Kelley 2005) and projected dynamics (Kelley, Liao, Qi, Chu, Reese and Winton 2008). They were not read; they are listed so that WP-SS knows where to look, not as support.

### 4.3 Step-size rule

**Proposition 4.4 (linearization defect; proved).** For an accepted pseudo-step $\delta=u_{k+1}-u_k$ let

$$\Theta_k=\frac{\lVert G(u_k+\delta)-G(u_k)-J(u_k)\,\delta\rVert}{\lVert G(u_k)\rVert}$$

in the norm weighted with the D17 `f_scale` of the step. The shift is linear, so $\Theta_k$ is also the relative defect of the shifted residual. If $J$ is Lipschitz with constant $\gamma$ (from the scaled max norm of the unknowns to the residual norm), then $\Theta_k\le\frac\gamma2\lVert\delta\rVert^2/\lVert G(u_k)\rVert$, and for the linearized step with $\Delta\tau<1$, $\Theta_k=O(\Delta\tau^2)$.

*Proof.* Taylor's theorem with the integral remainder gives the first bound. Proposition 4.1(c) gives $\lVert\delta\rVert=O(\Delta\tau)\lVert\hat g\rVert$. $\square$

Check: P13 (observed order 1.97 for $\Delta\tau=1/4..1/128$ at rest).

**Remark 4.5 (where the constants come from).**

- *$\Delta\tau_0=\tfrac12$.* It is the largest step for which Proposition 4.1(c) bounds the relative change of every unknown by the relative residual. No estimate of the physics enters.
- *Target $\Theta=\tfrac14$.* Let $\beta$ bound the inverse of the pseudo-step matrix and $\eta=\lVert\delta\rVert$ be the first Newton correction. Kantorovich's theorem guarantees convergence of Newton's method for the pseudo-step if $h=\beta\gamma\eta\le\tfrac12$ (Ortega and Rheinboldt; quoted from memory, not re-read). With $\lVert\delta\rVert\le\beta\lVert G(u_k)\rVert$, Proposition 4.4 gives $\Theta\le\frac\gamma2\beta\eta=h/2$. $\Theta$ is thus a computable lower estimate of $h/2$, and $\Theta=\tfrac14$ corresponds to Kantorovich's limit. Estimating such quantities from computed residuals follows Deuflhard (book not re-read for this chapter).
- *Exponent $\tfrac12$.* $\Theta\propto\Delta\tau^2$ (Proposition 4.4), so the step that would have given $\Theta=\tfrac14$ is $\Delta\tau/(2\sqrt{\Theta})$.
- *An accepted step does not reduce $\Delta\tau$.* The factor is $\max(1,1/(2\sqrt\Theta))$. Reduction happens only after a failed solve, by KINSOL's own factor $\tfrac12$ (the factor of its line search). This is a numerical finding: with reduction on accepted steps the natural-circulation cases at low Mach number needed several times more steps. The step was accepted by KINSOL's test, so the estimate $\Theta>\tfrac14$ was pessimistic for it.
- *Stall.* If $\Delta\tau\,\rho(u_k)<u^{2/3}$ (KINSOL's default `scsteptol`), Proposition 4.1(c) says that the pseudo-step can no longer change any unknown by more than the step tolerance. The continuation stops with the status `stalled`. This is the "contraction of $\tau$ toward 0" of Theorem 4.3 made detectable with a KINSOL default.

All constants are either derived here ($\tfrac12$, $\tfrac14$, exponent $\tfrac12$) or KINSOL defaults. Under D24 item 2 they are path parameters: they cannot change which state is accepted.

**Remark 4.6 (SER; numerical).** With the same start and $\Delta\tau_0=\tfrac12$, SER did not leave the start-up phase of the toy problem: after 200 steps $\rho$ was $1.4\times10^{-3}$ (start $1.1\times10^{-3}$) and $\Delta\tau$ stayed between 0.37 and 0.73 (P15). The reason is visible in the formula: from rest the residual first grows while the flow develops, and SER reduces the step when the residual grows. SER with $\Delta\tau_0=1/\rho_0$ put the first solve into a creeping line search. This is one problem and one implementation of SER, without the clipping used in practice; it is not a general statement about SER.

**Remark 4.7 (current wrapper).** `PtcOptions` in `stdg/solver` has `initial_dt`, `max_dt = 1e12`, `max_dt_growth = 100`, `min_dt_ratio = 0.1`, `reject_shrink = 0.25`, `max_steps = 200`, `max_rejections = 20`, `inner_iterations = 5`, `polish_iterations = 10`, `polish_reduction = 0.1`. D24 classifies them as path parameters and keeps the current form as the default until WP-SS has measured the alternatives. Algorithm 4.8 needs none of them. Mapping: `initial_dt` $\to\tfrac12$; growth law $\to\max(1,1/(2\sqrt\Theta))$ with no cap; `reject_shrink` $\to\tfrac12$; `min_dt_ratio`, `max_rejections` $\to$ stall test; `inner_iterations` $\to$ KINSOL default `mxiter`; polish phase $\to$ the unshifted solve in step 2 of the algorithm; `max_dt` $\to$ not needed. The mass must be $T/U$ (audit item A4 of `docs/kinsol-best-practices.md`, issue #104), not `u_scale/f_scale`.

**Algorithm 4.8 (continuation to a certified steady state).**

Input: start state $u_0$. Set $\Delta\tau=\tfrac12$.

1. Evaluate $G(u_k)$, $U$, $T$ at $u_k$. If the certificate test of Definition 5.1 passes: stop, `certified`.
2. Form the pseudo-step (4.1) with $M_k=\operatorname{diag}(T/U)$. Compute the D17 scaling of the pseudo-step with predictor $u_k$: $B=$ per-field maximum of $\lvert G(u_k)\rvert$, row magnitudes $T+M_kU/\Delta\tau$. If $u_k$ already passes the initial-guess test (1.3) of the shifted problem, drop the shift for this step ($\Delta\tau=\infty$) and use the scaling of the unshifted residual.
3. One KINSOL solve with default settings from $u_k$.
4. If the solve is not converged (D24 item 1): reject, $\Delta\tau\leftarrow\Delta\tau/2$. If $\Delta\tau\,\rho(u_k)<u^{2/3}$: stop, `stalled`. Go to 2.
5. Accept $u_{k+1}$. Compute $\Theta_k$ (one product $J(u_k)\delta$; $G(u_{k+1})$ is needed in step 1 anyway). $\Delta\tau\leftarrow\Delta\tau\cdot\max\big(1,\,1/(2\sqrt{\Theta_k})\big)$, with $\Delta\tau=\infty$ if $\Theta_k=0$. Go to 1.

Each pseudo-step is one complete KINSOL solve and not one Newton iteration, because KINSOL restarts its Eisenstat–Walker forcing at $\eta=0.5$ in every call (`docs/kinsol-best-practices.md` §4), and because its stopping tests are then the only tests in the loop.

Numerical behaviour on the toy loop (pump, heater, cooler, gravity, from rest): 20 pseudo-steps, 51 Newton iterations, no rejection, final $\Delta\tau=1.2\times10^9$ (P1). A direct Newton solve from rest fails in the line search after 86 iterations (P3); from a start with the flow imposed it reaches the same root (scaled difference $1.2\times10^{-12}$, P2). The number of pseudo-steps does not grow with resolution: 21, 20, 22, 19 for $(K,N)=(8,2),(16,3),(32,3),(16,5)$ (P14).

## 5. Certification and stopping

**Definition 5.1 (certified steady state; the certificate of the proposed D24, item 6).** A state $w$ is a certified steady state if KINSOL's initial-guess test passes for the unshifted steady residual $G$ with the D17 scaling computed at $w$ itself ($w$ is its own predictor). By (1.3) this means

$$\lvert G_i(w)\rvert\le\max\big(\gamma_nT_i,\ 0.01\,u^{1/3}B_f\big)\ \text{for all }i,\qquad B_f=\max_{i\in f}\lvert G_i(w)\rvert ,$$

so the largest entry of every field satisfies $\lvert G_i\rvert\le\gamma_nT_i$: every balance closes to the a priori round-off bound of its own terms.

Why one default solve is not enough. `KIN_SUCCESS` means a reduction to $u^{1/3}\approx6\times10^{-6}$ of the residual of the start, whatever the start was. In the toy loop $\lVert J^{-1}\rVert\approx1.2\times10^4$ in scaled norms (E13): a relative residual of $10^{-6}$ permits a state error of the order of one percent. The certificate does not depend on the start.

**Proposition 5.2 (number of repeated solves; proved from the stopping tests).** Repeat default KINSOL solves of the unshifted residual, each started from the result of the previous one with the scaling recomputed. Assume each returns `KIN_SUCCESS`, and let $T_f=\max_{i\in f}T_i$. Then after $r$ solves

$$B_f^{(r)}\le\max\big(u^{r/3}B_f^{(0)},\ 100\,\gamma_nT_f\big).$$

If $B_f^{(0)}\le T_f$, three solves reach the floor $100\,\gamma_nT_f$, because $u^{3/3}=u<100\,\gamma_n$. In general $r=\lceil 3\ln(B^{(0)}/(100\gamma_nT))/\ln(1/u)\rceil$ solves reach it. The stopping test guarantees nothing below this floor. A state at the floor fails the initial-guess test (threshold $\gamma_nT$), so the next solve takes at least one Newton step. Whether that step reaches $\gamma_nT$ depends on Newton's method and on the rounding error of the residual, which D17 bounds by $\gamma_nT$; it is not implied by the tests.

*Bound for the driver.* $r+2$ KINSOL calls: $r$ to reach the floor, one at the floor, one that returns at the initial guess. With $B^{(0)}\le T$ this is five calls. If the certificate is not obtained within them, the state is reported as not certified, with $\max_i\lvert G_i\rvert/(\gamma_nT_i)$.

*Proof.* (1.3), second relation, applied $r$ times with $B$ of each solve equal to the residual left by the previous one. $\square$

Measured: two calls (`success`, then `initial_guess_ok`) in P2 and P4. In Algorithm 4.8 the repeated solves are the last pseudo-steps: once $\Delta\tau$ is so large that the shift is below round-off, step 2 drops it.

**Proposition 5.3 (the certificate implies acceptance of the null-transient slab; proved for $N_t\le8$).** Let $w$ be certified and consider the slab (1.2) with $u^{\rm prev}=w$, the constant predictor and the D17 scaling of the slab. For $N_t\ge1$ the slab passes KINSOL's initial-guess test for every $\Delta t>0$. For $N_t=0$ this holds if $J_{ii}\ge0$ for all $i$; in general the $T_0$-row magnitude satisfies only $T^{\rm slab}_i\ge\frac{\Delta t}{2}T_i-\frac12U_i$.

*Proof.* By Proposition 2.1(a) the residual is $\frac{\Delta t}{2}G(w)$ in the $T_0$ rows and zero elsewhere, so $B^{\rm slab}_f=\frac{\Delta t}{2}B_f$. By Proposition 2.2 the magnitude of the $T_0$ row of unknown $i$ is

$$T^{\rm slab}_i=\Big\lvert(L_\tau)_{00}+\tfrac{\Delta t}{2}J_{ii}\Big\rvert U_i+\sum_{k\ge1}\lvert(L_\tau)_{0k}\rvert U_i+\tfrac{\Delta t}{2}\sum_{j\ne i}\lvert J_{ij}\rvert U_j\ \ge\ \tfrac{\Delta t}{2}T_i+\Big(\sum_{k\ge1}\lvert(L_\tau)_{0k}\rvert-(L_\tau)_{00}\Big)U_i .$$

For $N_t=1,\dots,8$ the bracket is nonnegative (direct evaluation of $L_\tau$; equality at $N_t=1$; check E17). Then $\frac{\Delta t}{2}\lvert G_i\rvert\le\max(\gamma_n\frac{\Delta t}{2}T_i,\ 0.01u^{1/3}\frac{\Delta t}{2}B_f)\le\max(\gamma_nT^{\rm slab}_i,\ 0.01u^{1/3}B^{\rm slab}_f)$, which is the test. For $N_t=0$ the sum over $k\ge1$ is empty and $(L_\tau)_{00}=\frac12$. $\square$

The converse is false (D24 item 6): a slab accepted at the initial guess shows only $\lvert G_i\rvert\le\gamma_n\cdot O(U_i/\Delta t+T_i)$, which every state passes for small $\Delta t$. Check E17: 52 of 52 slabs accepted for $N_t=0..3$, $\Delta t=10^{-6}..10^{6}$.

**Remark 5.4 (what KINSOL provides and what must be built).**

| Need | KINSOL 7.9.0 | To be built in `stdg` |
|---|---|---|
| Newton with line search, default tests, forcing | yes | nothing; defaults only (D16) |
| Scaling vectors per call | yes (`u_scale`, `f_scale`) | D17 scaling of the steady residual and of the pseudo-step (issues #102, #104) |
| Initial-guess return | `KIN_INITIAL_GUESS_OK` | expose and count it (issue #105); it is the certificate |
| Pseudo-time term | no | shifted residual, shift in $J\!\cdot\!v$ and in the preconditioner setup |
| Step-size law, rejection, stall | no | Algorithm 4.8 |
| $\Theta_k$ | no | one $J\!\cdot\!v$ per accepted step |
| Repeated solves, bound, status | no | Proposition 5.2 |
| Bordered unknowns and rows | vectors of any length | block layout, magnitudes, preconditioner (Section 8) |
| Stability of the root | no | null transient (Section 6) |

The general KINSOL findings are in `docs/kinsol-best-practices.md` (PR #110, open when this was written; read on its branch) and are not repeated here.

## 6. Null transient

**Proposition 6.1 (slab identity; proved).** For every solution of the slab equations, $u(1)-u^{\rm prev}=-\frac{\Delta t}{2}\int_{-1}^{1}\Pi_\tau[G(u)]\,d\tau$.

*Proof.* T1 Section 4.1 with the test function 1 in $\tau$: the functional $\int_{-1}^1\cdot\,d\tau$ applied to (1.2) gives $\int\partial_\tau u+(u(-1)-u^{\rm prev})=u(1)-u^{\rm prev}$ by the defining property of the lifting. $\square$ Check: E12.

**Proposition 6.2 (drift bound; proved for the linearization).** Let $w^*$ be a root with regular $J$, $P$ as in Proposition 2.4 with $C_P=\sup_{n\ge0}\lVert P^n\rVert<\infty$, and let the null transient start at $w_0$. For the linearized problem

$$\lVert w_n-w_0\rVert\le(1+C_P)\,\lVert J^{-1}\rVert\,\lVert G(w_0)\rVert\quad\text{for all }n .$$

For the nonlinear problem the same holds with the constant 4 in place of $1+C_P$, in a norm in which the slab map is a contraction near $w^*$ and for $w_0$ so close that $\lVert G(w)-J(w-w^*)\rVert\le\frac{1}{2\lVert J^{-1}\rVert}\lVert w-w^*\rVert$.

*Proof.* $w_n-w^*=P^n(w_0-w^*)$, so $w_n-w_0=(P^n-I)(w_0-w^*)$, and $w_0-w^*=J^{-1}G(w_0)$ for the linearization. Nonlinear: $\lVert w_n-w^*\rVert\le\lVert w_0-w^*\rVert$ by contraction, and $\lVert w_0-w^*\rVert\le2\lVert J^{-1}\rVert\lVert G(w_0)\rVert$ by the assumption. $\square$

Checks: E11 ($\rho(P)=0.99398$, $C_P=2.35$ for $N_t=1$, $\Delta t=4$), E13 (drift $1.0\times10^{-2}$, bound $0.34$, for a start with scaled residual $8.7\times10^{-6}$, which is the level one default solve guarantees), E14.

Consequences for D21 §4.4 item 2.

- From a certified state, $\lVert G(w_0)\rVert\le\gamma_n$ in scaled norm and the drift is at most $(1+C_P)\lVert J^{-1}\rVert\gamma_n$: about $10^{-9}$ relative in the toy. From a state that only passed one default solve the drift bound is of the order of a percent, more than one tenth of the D21 tolerances (0.33 K on about 33 K temperature rise is 1 %, and one tenth of it is 0.1 %). The certificate is therefore what makes item 2 pass for a stable root.
- The bound needs $C_P<\infty$. If the root is unstable, a certified state still drifts, starting from round-off, at the rate of the unstable mode.

**Remark 6.3 (what the null transient tests; evaluated for real growth rates; complex ones in Remark 6.4(ii)).** Neither Newton's method nor PTC with large $\Delta\tau$ tests the stability of the root: both converge to any regular root. The null transient is the only stability test in D21. It tests the *discrete* dynamics. For an eigenvalue $\mu=-\sigma<0$ of $J$ (growth rate $\sigma$) the amplification per slab is $R_{N_t,N_t+1}(\sigma\Delta t)$, and $\lvert R_{N,N+1}(z)\rvert>1$ on the positive real axis exactly for $0<z<z^*_N$ with $z^*_0=2$, $z^*_1=6$, $z^*_2=11.84$, $z^*_3=19.16$ (E15). An instability with $\sigma\Delta t>z^*_{N_t}$ is damped by the scheme and is invisible in the null transient (E16: factor 0.58 at $\sigma\Delta t=8$, $N_t=1$). This is the L-stability of the scheme at work.

**Remark 6.4 (procedure).** (i) Start: the certified state. By Proposition 5.3 the first slab returns at the initial guess; the driver reports the number of initial-guess returns (D24). (ii) Slab size (D26, ADR 0026 §2): by Remark 6.3 the test sees real growth rates $\sigma<z^*_{N_t}/\Delta t$ only; rates far below the inverse of the D21 duration do not grow enough to be seen either. The slab size of record is the convective one of the state itself,
$$\Delta t_c=\min_e\frac{\Delta s_e}{\max_k\lvert u_k\rvert_e},$$
the smallest transit time of an element, over the elements with flow at the certified state; the time degree $N_t$ is that of the transient solver of the model, and the duration is that of D21 §4.4. No number is chosen by hand. Reported with the result: $\Delta t_c$, $N_t$, the largest visible real growth rate $z^*_{N_t}/\Delta t_c$, the duration, the number of slabs, the number of initial-guess returns, and the largest drift of every class P and class C quantity relative to one tenth of its tolerance. The claim states that growth rates above $z^*_{N_t}/\Delta t_c$ are not tested: the scheme damps them at this slab size. An instability above that rate remains a property of the model. *Rule for L8:* a transient analysis that starts from the state with a first slab shorter than $\Delta t_c$ repeats the null transient at its own slab size, because its discrete dynamics see a wider window. *Complex growth rates (numerical, check E18):* an eigenvalue $\mu$ of $J$ is visible iff $\lvert R_{N_t,N_t+1}(-\mu\Delta t)\rvert>1$. On a grid of spacing 0.02 that set lies in the open right half-plane $\operatorname{Re}z>0$ (A-stability) and inside the disc $\lvert z\rvert<z^*_{N_t}$; its largest imaginary extent is $\lvert\operatorname{Im}z\rvert\approx0.98,\ 3.88,\ 7.50,\ 11.82$ for $N_t=0..3$ ($N_t=0$: the disc $\lvert z-1\rvert<1$). So a mode with $\lvert\mu\rvert\Delta t\ge z^*_{N_t}$ is invisible whatever its frequency, and $z^*_{N_t}/\Delta t_c$ bounds the modulus of every visible growth rate, not only of the real ones. Near the imaginary axis the set narrows to the origin: a weakly growing mode with $\lvert\operatorname{Im}\mu\rvert\Delta t$ of order one is visible only if its growth rate is not too small relative to its frequency. (iii) Frozen: controllers and class C parameters, as in D21. (iv) Reported: the maximal drift of every class P and class C quantity relative to one tenth of its tolerance, and $\max_i\lvert G_i\rvert/(\gamma_nT_i)$ at the end.

## 7. Natural circulation and low Mach number

Orders of magnitude for the plant (sound speeds from IAPWS-IF97 at 15.513 MPa, computed with the `iapws` package: 1022 m/s at 563.71 K, 816 m/s at 597.04 K): with the core average velocity 4.94 m/s (target A17) the Mach number in the core is about $5\times10^{-3}$ at full flow. Natural circulation at a few percent of that flow (an assumed order, not a DCD value) is at $M\approx10^{-4}$, the lower limit for which D17 was designed.

**Proposition 7.1 (conditioning; numerical).** In the toy loop without pump the scaled condition number of the steady Jacobian was $2.3\times10^4$, $5.6\times10^4$, $9.2\times10^5$, $2.3\times10^7$ at $M=2.7\times10^{-2}$, $6.0\times10^{-3}$, $1.6\times10^{-4}$, $8.6\times10^{-6}$ (P18; fitted exponent $-0.85$). Algorithm 4.8 certified all four states from rest in 24, 35, 77 and 72 pseudo-steps (P16).

**Proposition 7.2 (round-off floor; derived).** In a certified state the momentum balance closes to $\gamma_nT$, and $T$ in a momentum row is of the order of the pressure term. The dynamic pressure is $\gamma M^2p$ for the perfect gas. Terms of the size of the dynamic pressure (form losses, friction, acceleration) are therefore resolved to a relative accuracy $\gamma_n/M^2$: $3\times10^{-11}$, $6\times10^{-10}$, $9\times10^{-7}$, $3\times10^{-4}$ for the four cases (P19). A state that only passed one default solve resolves them to $u^{1/3}/M^2$, which exceeds one for $M<2.5\times10^{-3}$. In natural circulation the buoyancy head balances losses of the size of the dynamic pressure. A natural-circulation flow rate is therefore meaningful only for a certified state. At $M=10^{-4}$ the floor is $2\times10^{-6}$, which is consistent with the D17 design limit.

**Remark 7.3 (which mass flow is the steady mass flow; numerical).** In a steady state the conserved mass flow is the numerical flux at the element faces. It is uniform around the loop to round-off, while the trace of the polynomial momentum is not: relative spread $3.2\times10^{-5}$, $1.6\times10^{-4}$, $5.5\times10^{-2}$, $0.5$ for the four Mach numbers above (P17). The difference is the dissipation term of the Rusanov flux, $\tfrac12c\,[\rho]$, which is of relative size $[\rho]/(\rho M)$. Flow targets, bypass fractions and energy balances must be evaluated with the numerical face flux.

**Remark 7.4 (numerical dissipation and calibration; derived).** The same term produces a numerical pressure loss and numerical heat conduction that grow relative to the physical terms as $M\to0$ (issue #65). A calibrated form loss absorbs the numerical loss: the targets are met, and the error is hidden in the parameter. The only visible symptom is that the calibrated parameters change under refinement. WP-SS reports the calibrated parameters for at least two resolutions (R12).

**Remark 7.5 (direction and stability).** A symmetric loop has natural-circulation roots in both directions and, for symmetric heating, a root at rest. Newton and PTC select the root by the start state; the driver must take the direction from the start state and report it. Natural-circulation loops can have unstable steady states (Welander 1967; cited, not read). By Remark 6.3 only the null transient can detect this.

## 8. Calibration equations as a bordered system

### 8.1 The system

D21 class C: a set of $p$ parameters $\theta$ is determined by $p$ target equations. With $y=c(w,\theta)$ the computed target quantities:

$$\mathcal H(w,\theta)=\begin{pmatrix}G(w,\theta)\\ c(w,\theta)-\bar y\end{pmatrix}=0,\qquad\mathcal J=\begin{pmatrix}J&G_\theta\\c_w&c_\theta\end{pmatrix}. \tag{8.1}$$

If the loop is closed, $J$ and $w$ here include the level border of Proposition 3.2.

**Proposition 8.1 (solvability; proved).** If $J$ is regular, $\det\mathcal J=\det J\cdot\det\Sigma$ with $\Sigma=c_\theta-c_wJ^{-1}G_\theta$, and $\Sigma=dy/d\theta$ is the sensitivity matrix of the targets along the family of steady states $w(\theta)$. The calibration problem is locally uniquely solvable if and only if the steady state is regular and the sensitivity matrix is regular.

*Proof.* Block elimination. $G(w(\theta),\theta)=0$ gives $w_\theta=-J^{-1}G_\theta$, and $dy/d\theta=c_ww_\theta+c_\theta$. $\square$

Checks: C1 ($\Sigma$ against differences of re-converged steady states: $10^{-8}$), C2.

**Proposition 8.2 (conditioning; proved).** In any consistent norms

$$\lVert\mathcal J^{-1}\rVert\le\big(1+\lVert J^{-1}G_\theta\rVert\big)\,\max\big(\lVert J^{-1}\rVert,\lVert\Sigma^{-1}\rVert\big)\,\big(1+\lVert c_wJ^{-1}\rVert\big).$$

*Proof.* $\mathcal J=\begin{pmatrix}I&0\\c_wJ^{-1}&I\end{pmatrix}\begin{pmatrix}J&0\\0&\Sigma\end{pmatrix}\begin{pmatrix}I&J^{-1}G_\theta\\0&I\end{pmatrix}$; invert the factors. $\square$

Check: C3 (scaled: $4.5\times10^4\le6.2\times10^7$; the bound is not sharp). The quantity to watch is $\Sigma$ in scaled form, $\Sigma_{ij}\theta_j/s_i$ with $s_i$ the D21 scale of target $i$: its condition number says how well the pairing determines the parameters (toy: 17.7).

**Remark 8.3 (flow against a form loss).** For a loop with pump head $H(\dot m)$ and total loss $\propto K_{\rm tot}\dot m^2$, logarithmic differentiation of $H=CK_{\rm tot}\dot m^2$ gives

$$\frac{d\ln\dot m}{d\ln K}=-\frac{\varphi}{2-h'},\qquad\varphi=\frac{\text{loss in }K}{\text{total loss}},\quad h'=\frac{d\ln H}{d\ln\dot m}.$$

The toy reproduces it at low Mach number: $-0.16589$ against $-0.16574$ (C4). The flow is a weak function of a single loss coefficient when its share $\varphi$ is small. For the plant: the steam generator loss must carry what remains of the pump head after the vessel losses C1–C4 and the pipe friction. If the model's pump head at the target flow is smaller than those, the calibration returns $K_{SG}<0$ (Remark 8.10).

### 8.2 Calibration rows in pseudo-time

**Proposition 8.4 (rows without pseudo-mass; proved to first order).** Let the calibration rows be algebraic in the pseudo-step, i.e. the pseudo-step matrix is $\mathcal J$ with $J$ replaced by $J+M/\Delta\tau$. Its Schur complement is

$$\Sigma(\Delta\tau)=c_\theta-c_w\big(J+M/\Delta\tau\big)^{-1}G_\theta=c_\theta-\Delta\tau\,c_wM^{-1}G_\theta+O(\Delta\tau^2).$$

If the targets do not depend on the parameters directly ($c_\theta=0$, the normal case: a flow does not depend explicitly on a loss coefficient), $\Sigma(\Delta\tau)=O(\Delta\tau^{d})$ with $d\ge1$, and the parameter update of a pseudo-step is $O(\Delta\tau^{-d})$ times the target mismatch.

*Proof.* Neumann series of $(J+M/\Delta\tau)^{-1}=\Delta\tau M^{-1}(I+\Delta\tau JM^{-1})^{-1}$. $\square$

Check: C10 (fitted orders 3.7, 1.1, 2.0 for the three pairs; scaled condition number $2\times10^{17}$ at $\Delta\tau=10^{-3}$, against 1.0 with pseudo-mass). Calibration rows cannot be active as algebraic rows while $\Delta\tau$ is small.

**Proposition 8.5 (orientation; proved).** Give the calibration rows a pseudo-mass and a sign: row $j$ is $\sigma_j\,(c_j(w,\theta)-\bar y_j)$, with pseudo-mass $T_j/U_{\theta_j}$. If all eigenvalues of $M^{-1}\mathcal J_\sigma$ have positive real part (the root is stable in pseudo-time), then $\det\mathcal J_\sigma>0$. Reversing the sign of one row changes the sign of the determinant, so $M^{-1}\mathcal J_\sigma$ then has an odd number of negative real eigenvalues: at least one real unstable pseudo-mode.

*Proof.* The determinant of a real matrix is the product of its eigenvalues; complex pairs contribute positive factors; $\det M>0$. $\square$

For one pair and a field that relaxes fast, the reduced pseudo-dynamics are $m\,d\theta/d\tilde\tau=-\sigma\Sigma\,(\theta-\theta^*)$: stable if and only if $\sigma=\operatorname{sign}(\Sigma)=\operatorname{sign}(dy/d\theta)$. The row is an integral controller, and the orientation is the sign of its gain. Checks: C8, C9 (with the flow row reversed the continuation drives $K$ to $3\times10^{13}$).

**Remark 8.6 (orientation is not sufficient; numerical).** With correctly oriented rows the bordered toy system still has 12 complex eigenvalues with negative real part (largest growth rate $1.4\times10^{-2}$), and 2 with the mass border of Proposition 3.2 alone. The loop with a pressure boundary has none ($\min\operatorname{Re}=2.5\times10^{-5}$) (C9b). An integral controller acting through a system with lag oscillates unstably if its gain is high, and the pseudo-mass $T/U$ fixes the gain. Backward Euler damps these modes for $\Delta\tau>95$, and the continuation of the toy passes that range and converges (C7). The stability assumption of Theorem 4.3 does not hold for such systems, so no part of Section 4 beyond Proposition 4.1 supports a continuation with active border rows.

### 8.3 Algorithm

**Algorithm 8.7 (staged calibration; algorithm of record proposed for D22).**

- *Stage 1.* Parameters frozen at start values $\theta_0$. Algorithm 4.8 on the field equations, with the pressure level fixed by a boundary or a prescribed node state (Remark 3.3, Remark 3.5). Result: a certified steady state $w_0$ with targets $y_0=c(w_0,\theta_0)$. $y_0-\bar y$ is the uncalibrated prediction error and is reported (D21 asks for the uncalibrated flow as information).
- *Stage 2.* Bordered system (8.1) without pseudo-time. Repeated default KINSOL solves from $(w_0,\theta_0)$ until the certificate of Definition 5.1 holds for $\mathcal H$ (Proposition 5.2).
- *Fallback.* If a solve of stage 2 is not converged: targets $\bar y(s)=y_0+s\,(\bar y-y_0)$. From the last certified point $s$, attempt the whole remaining interval; after a failure halve the increment. Stop with `stalled` if the increment falls below $u^{2/3}$.
- *Report.* $\theta$, admissibility of each parameter, the scaled $\Sigma$ and its condition number, the signs of $\Sigma_{jj}$ against the declared orientations, the number of solves and failures, the path.

Numerical behaviour: targets $(0.06,0.05,1.03)$ from the state with $y_0=(0.0700,0.0463,1.0473)$: one bordered solve, 42 Newton iterations, $\theta=(5.538,7.325,0.0866)$ from $\theta_0=(4,4,0.08)$ (C5). Distant targets $(0.02,0.012,0.95)$: the direct solve ends at the iteration limit, the path needs 20 solves of which 12 fail, with accepted points $s=0.25,0.44,0.58,0.68,0.76,0.88,0.94,1$ (C6). The resulting $K_{\rm heat}$ is negative, so these targets are not admissible; the case only exercises the path.

**Remark 8.8 (simultaneous variant; numerical).** One continuation from rest with oriented, massed calibration rows reached the same root in 23 pseudo-steps and 65 Newton iterations (C7), which is cheaper than stage 1 plus stage 2. By Remark 8.6 it is not covered by any statement of this chapter. It may be offered as an option; it is not the algorithm of record.

**Proposition 8.9 (target path; proved from standard theorems).** If $\mathcal J$ is regular at every solution of $\mathcal H(x)=(0,\bar y(s)-\bar y)$ for $s\in[0,1]$ on the branch through $(w_0,\theta_0)$ and the branch stays in the admissible set, then the branch is a $C^1$ curve $x(s)$ on $[0,1]$, and there is $\delta>0$ such that Newton's method started at $x(s)$ converges to $x(s')$ for $\lvert s'-s\rvert\le\delta$. The fallback of Algorithm 8.7 then reaches $s=1$ after finitely many halvings, provided the globalized solver converges whenever the undamped method does.

*Proof.* Implicit function theorem for the curve; local convergence of Newton's method with a convergence radius that is uniform on the compact curve (Ortega and Rheinboldt; Deuflhard; not re-read). $\square$

If $\Sigma$ becomes singular on the path (a fold: the target is not reachable by this parameter), the increments shrink and the status is `stalled`.

**Remark 8.10 (admissibility, pairing, magnitudes).** For the APR1400 steady state the parameter identifiers and the admissible intervals are those of D28 (ADR 0028 §3; registry `app/apr1400/validation/targets.json`, PR #111): `K_SG_PRIMARY`, `K_BYPASS`, `K_VESSEL_C1` to `K_VESSEL_C4`, `H_SECONDARY` (M1), `R_FOULING` (M2), `LEVEL_DOWNCOMER` (M2). A parameter is admissible iff it is finite and inside its declared interval, compared exactly: form losses $K\ge0$, fouling resistance $R\ge0$, secondary heat transfer coefficient $h>0$, downcomer level between the bottom and the top elevation of the downcomer of the model (both from WP-DATA). An inadmissible parameter fails the gate; the driver's own `admissible: false` also fails, and its `true` does not override the interval.

1. *No constraints.* Parameters are not constrained in the solve (ADR 0026 §3); admissibility is evaluated afterwards against the intervals above. A flow target above the flow at $K=0$ has a root with $K<0$: target 0.09 gives $K_{\rm cool}=-0.73$ in the toy, certified by stage 2 with one failed solve and a path through $s=0.5$ (C13). The driver reports the parameter as inadmissible ($K<0$ is outside $K\ge0$). This is information about the model (missing pump head, too much friction); a constraint would hide it, and KINSOL constraints on coefficients are not usable in general (`docs/kinsol-best-practices.md` §1).
2. *Pairing.* Each parameter must act on its own target through a path the other parameters do not share. Two loss coefficients against flow and cold temperature (in a loop without gravity both act mainly through the flow) gave a scaled condition number of $\Sigma$ of 140, against 20 for a loss coefficient and a heat transfer coefficient (C14). The effect is moderate in the toy.
3. *Magnitudes.* D17 needs $U_\theta>0$. A parameter that starts at zero has no magnitude; each class C parameter gets a declared magnitude with its declaration (field `magnitude` of the registry, D28). The row magnitude is $T_j=\sum_i\lvert c_{w,ji}\rvert U_i+\sum_k\lvert c_{\theta,jk}\rvert U_{\theta_k}$, as for every other row.
4. *Orientation.* The declared sign $\sigma_j$ (field `expected_sign` of the registry, D28) is checked against $\operatorname{sign}(\Sigma_{jj})$ at the end of stage 1. A mismatch means the model responds opposite to the expectation and is reported before stage 2.

### 8.4 The class C pairs of the APR1400 steady state

Pairs as in `app/apr1400/validation/steady-state.md` §4.3, with the identifiers, the quantity that carries the equation (`equation_on`) and the admissible intervals of D28 (ADR 0028 §1, §3; registry `targets.json`). The orientation is the expected sign of $dy_j/d\theta_j$; it is an expectation to be verified by item 4 above, not a result.

| Target (`equation_on`) | Parameter | Identifier | Admissible | Expected sign | Remarks |
|---|---|---|---|---|---|
| RCS mass flow (A9) | SG primary form loss, same in both SGs | `K_SG_PRIMARY` | $K\ge0$ | $-$ | Remark 8.3; flow as numerical face flux (Remark 7.3) |
| Core bypass fraction (A11) | form loss of the bypass path | `K_BYPASS` | $K\ge0$ | $-$ | ratio of two face fluxes |
| Vessel segment pressure losses (C1–C4) | one form loss per segment | `K_VESSEL_C1`–`K_VESSEL_C4` | $K\ge0$ | $+$ | nearly explicit: $K=2\rho A^2\Delta p/\dot m^2$ at given flow |
| Cold leg temperature (A4) | M1: secondary heat transfer coefficient | `H_SECONDARY` | $h>0$ | $-$ | acts through the SG energy balance |
| Cold leg temperature (A4) | M2: tube fouling resistance | `R_FOULING` | $R\ge0$ | $+$ | |
| SG secondary inventory (F7), M2 | downcomer water level | `LEVEL_DOWNCOMER` | bottom $\le$ level $\le$ top of the model downcomer (WP-DATA) | $+$ | |

$p=7$ at M1 and $p=8$ at M2. The hydraulic parameters act on the flow and the pressure distribution, the thermal one on the temperature level: $\Sigma$ is expected to be close to block triangular. The scaled $\Sigma$ and its condition number are reported by WP-SS; this chapter gives no value for the plant.

### 8.5 Linear algebra

Let $P_J$ be a preconditioner of the field block (T7).

**Proposition 8.11 (full bordered preconditioner; proved).** Let $\mathcal P$ be $\mathcal J$ with $J$ replaced by $P_J$, and $\Sigma_P=c_\theta-c_wP_J^{-1}G_\theta$ regular. With $E=J-P_J$:

$$\mathcal J\mathcal P^{-1}=\begin{pmatrix}JP_J^{-1}+EP_J^{-1}G_\theta\Sigma_P^{-1}c_wP_J^{-1}&-EP_J^{-1}G_\theta\Sigma_P^{-1}\\0&I\end{pmatrix}.$$

The calibration block is the identity, and the field block differs from $JP_J^{-1}$ by a matrix of rank at most $p$. Setup costs $p$ applications of $P_J^{-1}$ and one $p\times p$ factorization; each application costs one $P_J^{-1}$ and $p$ inner products (T7 Prop. 3.3 treats borders in the same way).

*Proof.* $\mathcal J=\mathcal P+\begin{pmatrix}E&0\\0&0\end{pmatrix}$ and the block inverse of $\mathcal P$. $\square$

Checks: C11, C12 (element-block Jacobi on a pseudo-step matrix with $\Delta\tau=10$: 26 GMRES iterations without and with three calibration pairs).

**Proposition 8.12 (block-triangular preconditioner; proved).** Let $\mathcal P_\triangle=\begin{pmatrix}J&G_\theta\\0&\tilde\Sigma\end{pmatrix}$ with $\tilde\Sigma$ regular. Then

$$\mathcal J\mathcal P_\triangle^{-1}=\begin{pmatrix}I&0\\c_wJ^{-1}&\Sigma\tilde\Sigma^{-1}\end{pmatrix},$$

and GMRES converges in at most $p+2$ iterations, in 2 if $\tilde\Sigma=\Sigma$.

*Proof.* Multiply out. The matrix $I-\mathcal J\mathcal P_\triangle^{-1}$ maps onto vectors with zero field part, and on those it acts as $I-\Sigma\tilde\Sigma^{-1}$. If $q$ is the minimal polynomial of $\Sigma\tilde\Sigma^{-1}$ (degree at most $p$), then $(z-1)^2q(z)$ annihilates $\mathcal J\mathcal P_\triangle^{-1}$; for $\tilde\Sigma=\Sigma$ the polynomial $(z-1)^2$ does. $\square$

Check: C15 (2 iterations with $\Sigma$; 4 with $\tilde\Sigma$ taken from the $\theta_0$ state, $p=3$).

**Remark 8.13 (stage 2 has no shift; numerical, with reason).** In stage 2 the field block is the unshifted steady Jacobian. If $P_J$ is element-block Jacobi and a target is evaluated outside the element that contains its parameter, the corresponding row of $c_wP_J^{-1}G_\theta$ vanishes, and with $c_\theta=0$ the matrix $\Sigma_P$ of Proposition 8.11 is singular: 2 of 3 rows vanish in the toy (C16). The sensitivity of a flow to a loss coefficient is a global quantity. Consequences: (i) in stage 2, $\tilde\Sigma$ must come from true sensitivities, i.e. $p$ solves with the field Jacobian at the stage 1 state, kept fixed afterwards (Proposition 8.12); (ii) the field solve inside $\mathcal P_\triangle$ needs a solve with the unshifted steady Jacobian that has a global component. By D26 (ADR 0026 §4) this is the exact line solve of T7 Prop. 3.2 with the borders of T7 Prop. 3.3, applied to the unshifted steady Jacobian: block tridiagonal per pipe with blocks of size $m(N+1)$; junction, volume-node and global unknowns, the level border of a closed loop and one element of every ring in the border; a dense Schur complement of the size of the border. For a one-dimensional network this is a direct factorization, so the field solve in $\mathcal P_\triangle$ is exact and Proposition 8.12 applies with its bound. $\tilde\Sigma$ of (i) comes from $p$ such solves at the stage 1 state. The same solve is used in the last pseudo-steps without shift (Algorithm 4.8 step 2). A singular pipe block of a stagnant branch (Remark 3.5) is handled by moving elements of that pipe to the border; a singular Schur complement is the rank failure of Remark 3.5(3). No new theory chapter of T7 is needed (Section 10, Q4).

## 9. Requirements on the steady-state driver (WP-SS, issue #88)

R1. *Residual.* The steady residual is the slab residual of the constant predictor divided by $\Delta t/2$ (Proposition 2.1(a)), or the spatial residual directly. No separate physics code path. Algebraic rows are included unchanged.

R2. *Jacobian blocks.* $J$ (from T7), the shift $\operatorname{diag}(T/U)/\Delta\tau$ in $J\!\cdot\!v$ and in the preconditioner setup, the columns $G_\theta$, the rows $c_w$, $c_\theta$, and the level border of Proposition 3.2 where the system is closed. $T$ is recomputed at every pseudo-step from $\lvert J\rvert U$, as D17 prescribes.

R3. *Pseudo-step.* One KINSOL solve with default settings per pseudo-step; D17 scaling of the shifted problem with predictor $u_k$.

R4. *Step rule (candidate).* Algorithm 4.8 is a candidate, the third of the comparison that D24 item 4 asks for, next to the current wrapper with `inner_iterations` 1 and 5 (D26, ADR 0026 §1). D24 §4 stands: the driver default remains the current PTC form until the decision authority decides the default from that comparison. Algorithm 4.8: $\Delta\tau_0=\tfrac12$; after an accepted step $\Delta\tau\leftarrow\Delta\tau\max(1,1/(2\sqrt{\Theta_k}))$; after a failed solve $\Delta\tau\leftarrow\Delta\tau/2$; no cap on $\Delta\tau$ or its growth, no polish phase, no cap on Newton iterations other than KINSOL's default. $\Theta_k$ costs one $J\!\cdot\!v$. All of these are path parameters under D24; they are listed and reported. R3 and R4 are requirements on the Algorithm 4.8 candidate; R5 and R6 hold for every candidate, and every candidate uses the pseudo-mass $\operatorname{diag}(T/U)$, the D17 scaling of the shifted problem, and the statuses and certificate of D24 §6. WP-SS reports, for its closed-loop case from rest at two resolutions and for each candidate: final status, pseudo-steps, Newton iterations, residual evaluations, Krylov iterations and rejected steps.

R5. *Stopping.* Only KINSOL defaults. Statuses: `certified` (Definition 5.1), `stalled` ($\Delta\tau\rho<u^{2/3}$, or path increment below $u^{2/3}$), `not_certified` (Proposition 5.2: more than $r+2$ calls, with $\max\lvert G_i\rvert/(\gamma_nT_i)$ reported). No iteration cap decides acceptance.

R6. *Certificate.* Evaluated on the unshifted residual with the scaling of the state itself; implemented as the `KIN_INITIAL_GUESS_OK` return (issue #105).

R7. *Calibration.* Class C pairs are declared with parameter, target functional, nonzero magnitude and expected sign, with the identifiers and admissible intervals of D28 (Remark 8.10, Section 8.4). They are frozen in stage 1 and in the null transient, active in stage 2. Staged Algorithm 8.7 with the target-path fallback. No positivity constraints; admissibility is reported. The scaled $\Sigma$, its condition number and the sign check are reported.

R8. *Flows.* Mass flows, flow fractions and energy balances in targets and reports are numerical face fluxes (Remark 7.3).

R9. *Pressure level and stagnant parts.* M1: pressure boundary. M2: prescribed node state plus one border pair (Remark 3.5(3), design of record by D26). Rank check, provided by WP-SS and run by WP-S2: singular values of the D17-scaled bordered steady Jacobian at the stage 1 state. Rank deficient iff a pivot is zero or not finite, or $\sigma_{\min}\le\gamma_n\sigma_{\max}$; then the gate cannot be evaluated and the question returns to the decision authority with the singular vector. Reported, not judged: $\sigma_{\min}/\sigma_{\max}$ and the largest components of the singular vector of $\sigma_{\min}$. Stagnant branches need a declared thermal state or a heat structure (Remark 3.5).

R10. *Linear algebra.* Stage 1: shift-aware preconditioner of T7. Stage 2 and the last pseudo-steps without shift: the exact line solve of T7 Prop. 3.2 with the borders of T7 Prop. 3.3 on the unshifted steady Jacobian (D26, Remark 8.13); block-triangular preconditioner with $\tilde\Sigma$ from $p$ such solves at the stage 1 state (Proposition 8.12). Reported: the smallest pivot of each pipe factorization and of the Schur complement relative to its block norm, and the Krylov iterations per Newton iteration in stage 2.

R11. *Null transient.* Remark 6.4, with the slab size $\Delta t_c$ of D26 and the time degree of the transient solver. Reports $\Delta t_c$, $N_t$, $z^*_{N_t}/\Delta t_c$, the duration, the number of slabs, the number of initial-guess returns and the largest drift of every class P and class C quantity relative to one tenth of its D21 tolerance; the claim states that growth rates above $z^*_{N_t}/\Delta t_c$ are not tested. L8: a transient from the state with a first slab shorter than $\Delta t_c$ repeats the null transient at its own slab size.

R12. *Refinement.* Calibrated parameters are reported for at least two resolutions (Remark 7.4).

R13. *Direction.* For natural circulation the direction is taken from the start state and reported (Remark 7.5).

## 10. Decisions (D26, ADR 0026)

The questions this chapter left open were decided by the decision authority in D26 (PLAN.md D26, `docs/decisions/0026-steady-state-algorithm-of-record.md`).

Q1. *Algorithm 4.8 against the current wrapper: decided by WP-SS data.* D24 §4 stands; the driver default remains the current PTC form. Algorithm 4.8 is the third candidate of the comparison, next to the wrapper with `inner_iterations` 1 and 5. WP-SS reports, for its closed-loop case from rest at two resolutions: final status, pseudo-steps, Newton iterations, residual evaluations, Krylov iterations, rejected steps. Decided now: every candidate uses the pseudo-mass $\operatorname{diag}(T/U)$, the D17 scaling of the shifted problem, and the statuses and certificate of D24 §6. No preference is recorded from the toy problem, because this chapter has no run of the wrapper form on it (R4).

Q2. *Slab size of the null transient.* $\Delta t_c=\min_e\Delta s_e/\max_k\lvert u_k\rvert_e$ over the elements with flow at the certified state; time degree of the transient solver of the model; duration as in D21. The reported quantities and the statement on growth rates above $z^*_{N_t}/\Delta t_c$ are listed in Remark 6.4(ii) and R11. The proposal of the earlier Remark 6.4(ii) is kept as an additional rule for L8: a transient that starts from the state with a first slab shorter than $\Delta t_c$ repeats the null transient at its own slab size.

Q3. *Staged calibration: yes.* Algorithm 8.7 is the algorithm of record for D22. D22 fixes the accepted state (a certified root including the class C equations), not the path. The simultaneous variant is an option, reported when used, with the same certificate; it is not the default (Remark 8.6, Remark 8.8).

Q4. *Stage-2 preconditioner: the line solve with borders.* The field solves of stage 2 and the last pseudo-steps without shift use the exact line solve of T7 Prop. 3.2 with the borders of Prop. 3.3 on the unshifted steady Jacobian; $\tilde\Sigma$ of Prop. 8.12 comes from $p$ such solves at the stage 1 state; WP-SS reports the smallest pivots and the Krylov iterations per Newton iteration in stage 2; a singular pipe block of a stagnant branch is handled by moving elements to the border (Remark 8.13, R10). No new theory chapter is required of T7.

Q5. *M2 pressurizer.* The count of Remark 3.5(3) is the design of record. WP-SS provides the rank check and WP-S2 runs it: singular values of the D17-scaled bordered steady Jacobian at the stage 1 state; rank deficient iff a pivot is zero or not finite, or $\sigma_{\min}\le\gamma_n\sigma_{\max}$; everything else is reported, not judged. On failure the question returns to the decision authority with the singular vector (R9).

Q6. *Kelley–Keyes.* The treatment in this chapter is accepted as written: Theorem 4.3 stays cited through the secondary source, primary source not read. Reading the paper is not a precondition for T8, WP-SS, M1 or M2; acceptance rests on the certificate of D24 §6. No project document may state that a published analysis covers the implemented continuation (D24 §4). If the paper becomes available, this chapter gets an addendum.

Limits of the evidence: all numerical statements come from a single-phase perfect-gas loop with at most 32 elements, exact linear solves and an emulation of KINSOL's stopping logic in Python (same tests and constants as `kinsol.c` v7.9.0, not KINSOL itself). Phase change, the n-phase closure, junction networks and Krylov solves are not represented.

## 11. Verification summary

| Script | Content | Checks |
|---|---|---|
| `t8_common.py` | toy loop, D17 scaling, emulated KINSOL logic, Algorithm 4.8, stage 2 of Algorithm 8.7, time-DG operators of T1 | (library) |
| `t8_equivalence.py` | Props. 2.1, 2.2, 2.4, 5.3, 6.1, 6.2, Remarks 6.3, 6.4 | 19 |
| `t8_ptc.py` | Props. 3.1, 3.2, 3.4, 4.1, 4.4, Alg. 4.8, Def. 5.1, Section 7 | 19 |
| `t8_calibration.py` | Props. 8.1, 8.2, 8.4, 8.5, 8.9, 8.11, 8.12, Alg. 8.7, Remarks 8.3, 8.6, 8.8, 8.10, 8.13 | 18 |

Run: `python3 docs/theory/checks/t8_run_all.py` (needs `numpy`; about 90 s on one core). 56 checks, all pass. The acceptance items of issue #86: the bordered Jacobian is regular (P7, C2, C3); the continuation reaches the root of a direct solve (P1, P2); the equivalence is checked numerically (E1 to E8). The scripts use $u_r=\varepsilon/2$ in $\gamma_n$ and $u=\varepsilon$ in KINSOL's tolerances, as `stdg/solver/scaling.hpp` does (D24).

## References

Bibliographic data were checked against Crossref. "Read" means read for this chapter.

- C. T. Kelley, D. E. Keyes, Convergence analysis of pseudo-transient continuation, SIAM J. Numer. Anal. 35 (1998) 508–523, doi:10.1137/S0036142996304796. **Not read** (full text not obtainable). Used only through the next entry.
- W. D. Gropp, D. E. Keyes, L. C. McInnes, M. D. Tidriri, Globalized Newton–Krylov–Schwarz algorithms and software for parallel implicit CFD, ICASE Report 98-24, NASA/CR-1998-208435, 1998 (NASA Technical Reports Server, document 19980233244). **Read**: Section 2.1.
- W. A. Mulder, B. van Leer, Experiments with implicit upwind methods for the Euler equations, J. Comput. Phys. 59 (1985) 232–246, doi:10.1016/0021-9991(85)90144-5. Not read (origin of SER according to the report above).
- T. S. Coffey, C. T. Kelley, D. E. Keyes, Pseudotransient continuation and differential-algebraic equations, SIAM J. Sci. Comput. 25 (2003) 553–569, doi:10.1137/S106482750241044X. Not read.
- K. R. Fowler, C. T. Kelley, Pseudo-transient continuation for nonsmooth nonlinear equations, SIAM J. Numer. Anal. 43 (2005) 1385–1406, doi:10.1137/S0036142903431298. Not read.
- C. T. Kelley, L.-Z. Liao, L. Qi, M. T. Chu, J. P. Reese, C. Winton, Projected pseudotransient continuation, SIAM J. Numer. Anal. 46 (2008) 3071–3083, doi:10.1137/07069866X. Not read.
- M. Ceze, K. J. Fidkowski, Constrained pseudo-transient continuation, Int. J. Numer. Methods Eng. 102 (2015) 1683–1703, doi:10.1002/nme.4858. Not read; listed for WP-SS (admissibility constraints in PTC for DG).
- P. Deuflhard, Newton Methods for Nonlinear Problems: Affine Invariance and Adaptive Algorithms, Springer Series in Computational Mathematics 35, 2011, doi:10.1007/978-3-642-23899-4. Not re-read for this chapter.
- J. M. Ortega, W. C. Rheinboldt, Iterative Solution of Nonlinear Equations in Several Variables, SIAM Classics in Applied Mathematics 30, 2000, doi:10.1137/1.9780898719468. Not re-read (Newton–Kantorovich theorem, local convergence).
- S. C. Eisenstat, H. F. Walker, Choosing the forcing terms in an inexact Newton method, SIAM J. Sci. Comput. 17 (1996) 16–32, doi:10.1137/0917003. Not read; the behaviour of KINSOL's forcing term was read in the KINSOL source.
- W. J. F. Govaerts, Numerical Methods for Bifurcations of Dynamical Equilibria, SIAM, 2000, doi:10.1137/1.9780898719543. Not read (bordered systems); Proposition 3.2 is proved here.
- P. Welander, On the oscillatory instability of a differentially heated fluid loop, J. Fluid Mech. 29 (1967) 17–30, doi:10.1017/S0022112067000606. Not read.
- E. Turkel, Preconditioned methods for solving the incompressible and low speed compressible equations, J. Comput. Phys. 72 (1987) 277–298, doi:10.1016/0021-9991(87)90084-2. Not read; listed for issue #65.
- SUNDIALS KINSOL v7.9.0, `src/kinsol/kinsol.c` (pinned source). **Read** for the stopping tests and defaults in (1.3).
- Project documents: T1, T6, T7 (`docs/theory/`), ADR 0017, 0021, 0022, `docs/roadmap-dcd-steady.md`, `app/apr1400/validation/steady-state.md`; and, on open pull requests when this was written, ADR 0024 (PR #116) and `docs/kinsol-best-practices.md` (PR #110).
