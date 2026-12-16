# T7 — Analytic Jacobians and Chebyshev-structured preconditioners

Status: theory chapter for issue #47. Reference for L1-E (#44), L1-B (#46) and the solver parts of L3/L4.
Builds on T1 (contract C1–C10, §5), T4 §6.2E–6.3, `docs/dg.md` (L0-D), `docs/solver.md` (KINSOL layer),
`docs/euler.md` (L1-A). Binding decisions used: D2 (JFNK, KINSOL), D15 (Chebyshev throughout),
D16 (KINSOL default tolerances only, no hand-picked solver gates).

**Question.** Chebyshev coefficients are used for every unknown, in space and in time (D15). Does this
structure give an analytic Jacobian and a structured preconditioner? **Answer.** Yes to both.

1. The Jacobian of the slab residual is an explicit product of fixed 1D Chebyshev matrices and pointwise
   physics Jacobians (Prop 2.1). $Jv$ costs about one residual evaluation; element blocks are assembled
   in $O(b^2(N+1))$ operations, less than their LU (Prop 2.3).
2. The time direction enters every element through one fixed $(N+1)\times(N+1)$ matrix,
   $L_\tau=\partial_\tau+\ell^-\mathrm{ev}_{-1}$. If the linearized coefficients are frozen in $\tau$ (not in
   $\xi$, and with no characteristic decomposition), the whole slab Jacobian of a pipe is
   $L_\tau\otimes I+I\otimes\mathcal G$ and decouples exactly into $N+1$ block-tridiagonal systems with
   blocks of size $m(N+1)$ instead of one with blocks $m(N+1)^2$ (Prop 4.5). Used as a preconditioner
   ("TDL") it needs 3–9 Krylov iterations in total per Newton solve under KINSOL defaults for Mach
   $10^{-3}$–$0.5$, CFL $0.1$–$256$, $N=1$–$8$ (numerical, §7), at a setup cost below one block-Jacobi
   factorization for $N\ge2$ (cost model, §6). It fails in one identified situation: a characteristic speed
   changes sign in time inside the slab at large CFL (Rem 4.7). The exact line solve (LINE, merged in L1-E
   #60) therefore stays the default, and TDL is used for a pipe line only when an exact, threshold-free
   predicate excludes that situation (Def 9.1, §9.1).
3. The full Kronecker form with a characteristic decomposition ("KFD") is exact only for constant
   coefficients without sources. It is the cheapest element approximation but cannot contain stiff
   relaxation (Rem 8.2), and as an element-local preconditioner it inherits the CFL and Mach growth of
   block-Jacobi.
4. $p$-multigrid works only if the polynomial degree in $\tau$ is **not** coarsened (Prop 5.3); the
   Galerkin coarse operator for $L^2$-projection restriction is the low-degree DG operator itself
   (Prop 5.1). It is bounded in CFL for upwind fluxes but not Mach-robust with Rusanov dissipation.

## Contents

0. Summary of results · 1. Setting and measure · 2. Exact tangent · 3. Rank structure, line solve, borders ·
4. Kronecker structure and $L_\tau$ · 5. $p$-multigrid · 6. Cost model · 7. Numerical study ·
8. Low Mach, relaxation, non-smooth branches · 9. Recommendation and interfaces · 10. Open questions ·
11. References · 12. Check scripts

## 0. Summary of results

| Label | Statement (short) | Status | Check |
|---|---|---|---|
| Prop 2.1 | $J_{ii}=I_m\otimes L_\tau\otimes I+\sum_kQ_k\otimes G_i(\tau_k)$, explicit $G$; couplings likewise | proved | `t7_tangent.py` |
| Prop 2.3 | $Jv$ by sum factorization $\approx$ one residual; block assembly $2m^2p^2n^2+m^2pn^4$ flops $<$ LU | proved (operation count) | `t7_tangent.py` |
| Prop 2.4 | Chebyshev EOS surrogate: $\partial F/\partial q$ from coefficient derivatives, no differencing | proved | `t7_tangent.py` |
| Prop 3.1 | $J_{i,i\pm1}=\mathrm{Lift}^\pm C_i\,\mathrm{Tr}^\mp$, core $r\times r$, $r=m(N+1)$; per $\tau$-stage rank $\le m$ | proved | `t7_rank_line.py` |
| Prop 3.2 | Condensed line solve on $2r$ traces per element $\equiv$ block-Thomas | proved | `t7_rank_line.py` |
| Prop 3.3 | Network/bordered system: Schur complement of border size, one line solve per border column | proved | `t7_rank_line.py` |
| Prop 4.1 | Constant coefficients: element block $=\sum_f r_fl_f^T\otimes(L_\tau\otimes I+\nu I\otimes G_f)$; upwind $G_f=\lvert\lambda_f\rvert L$ or $\lvert\lambda_f\rvert PLP$ | proved | `t7_ltau.py` |
| Prop 4.2 | $\mathrm{spec}(L_\tau)=\{z/2:\ z$ pole of $R_{N,N+1}\}$, $\mathrm{Re}>0$; simple | proved (normality of the Padé table cited, not looked up); simplicity proved via Kummer's equation | `t7_ltau.py` |
| Rem 4.3 | $\kappa_2$ of the eigenvector matrix of $L_\tau$ grows $\approx3.6^N$; Schur form has $\kappa=1$; costs of the two TDL variants | numerical; operation count | `t7_ltau.py` |
| Prop 4.4 | Fast-diagonalization inverse, denominators $\theta_k+\nu\mu_j\ne0$ | proved (upwind); accuracy numerical | `t7_ltau.py` |
| Prop 4.5 | Coefficients constant in $\tau$ $\Rightarrow$ slab Jacobian decouples into $N+1$ shifted block-tridiagonal systems (blocks $r$) | proved | `t7_ltau.py` |
| Rem 4.7 | TDL fails when a characteristic speed changes sign in time at large CFL; flow-reversal analogue | numerical + explanation; flow reversal untested (conjecture) | `t7_study.py extra` |
| Prop 5.1 | $R=\Pi_{N_c}$, $P$ = zero padding: Galerkin coarse operator = degree-$N_c$ DG operator | proved | `t7_pmg.py` |
| Rem 5.2 | Chebyshev truncation as restriction is not Galerkin and is worse | proved (defect) + numerical | `t7_pmg.py`, `t7_study.py extra` |
| Prop 5.3 | All $N+1$ $\tau$-modes of the trace-transfer map have modulus $\to1$ as CFL $\to\infty$: $\tau$ must not be coarsened | numerical + explanation | `t7_pmg.py` |
| §6 | Flop and memory model | operation count (model) | `t7_rank_line.py` |
| §7 | Iteration tables under KINSOL defaults | numerical | `t7_study.py`, `t7_precond_*.py` |
| Rem 8.1 | Conditioning vs Mach at fixed acoustic and at fixed material CFL; solution error admitted by the default `fnormtol` under acoustic `fscale` (the case D17 rejects) | numerical | `t7_lowmach_nonsmooth.py` |
| Rem 8.2 | Stiff relaxation: KFD fails, TDJ $\approx$ BJ, TDL and LINE independent of $\kappa\Delta t$ | numerical | `t7_relaxation.py` |
| Rem 8.3 | Active-branch derivative vs frozen dissipation vs differencing across a kink | numerical | `t7_lowmach_nonsmooth.py` |
| Def 9.1 | TDL admissibility: no characteristic speed changes sign across an element's $\tau$-nodes; otherwise LINE | definition; selection measured | `t7_escalation.py` |

"Proved" means proved in this chapter from T1's definitions. "Numerical" means measured by the listed
script on the stated cases only.

## 1. Setting and measure

Notation of T1: element unknowns $\hat u[c][k][j]$ (component, $\tau$-degree, $\xi$-degree), $n=N+1$,
$b=mn^2$ (element block), $r=mn$ (trace size), $\nu=\Delta t/\Delta s$, traces $e_+=(1,\dots,1)$,
$e_-=((-1)^j)_j$, lifting coefficients $\hat\ell^\pm$, $D$ the coefficient-space derivative matrix,
$L_\tau=D+\hat\ell^-e_-^T$. Nonlinear terms use the padded tensor CGL grid with $p=M+1$ nodes per
direction ($M\ge N$; L1-A uses $M=2N+1$). Three fixed 1D matrices carry all of the discretization:
$$
E=\big[T_j(x^M_k)\big]\in\mathbb R^{p\times n},\qquad
\mathsf B=\Pi_{N\leftarrow M}W_M\in\mathbb R^{n\times p},\qquad
\mathsf B_D=\Pi_{N\leftarrow M}D_MW_M\in\mathbb R^{n\times p},
\tag{1.1}
$$
evaluation at the padded nodes, back-transform ($W_M$: DCT-I, then $\Pi_N$), and back-transform of the
derivative of the **unprojected** interpolant (C5: derivative before $\Pi_N$). Since $\Pi_N\mathcal I_M$
is the identity on $P_N$ and $\Pi_N\partial_\xi$ maps $P_N$ to $P_{N-1}$,
$$
\mathsf BE=I_n,\qquad \mathsf B_DE=D.
\tag{1.2}
$$

**Fluctuations.** $D^\mp=\tfrac12\big(f(q_R)-f(q_L)+\mathcal N\big)\mp\tfrac12 d$ (C6, L1-A). The check scripts
use $d=\Theta\,(q_R-q_L)$ with a dissipation matrix $\Theta$ evaluated at the current iterate and held fixed
in the linearization: $\Theta=sI$ (Rusanov) or $\Theta=\lvert A(\bar q)\rvert$ (upwind, labelled "roe").
The production kernels differentiate $d$ on the active branch (L1-A dual numbers); this changes the
$m\times m$ matrices $\partial D^\mp/\partial q_{L,R}$ but none of the structure below (Rem 8.3).

**Measure (D16).** All iteration counts in this chapter are the total number of Krylov iterations of
KINSOL's default inexact Newton iteration, emulated line by line from the pinned SUNDIALS source
(`kinsol.c`: `KINForcingTerm`, `KINStop`, `KINLinSolDrv`), applied to the exactly linearized slab
$F_0+Jx=0$:

* forcing term: Eisenstat–Walker choice 1 (KINSOL default), $\eta_0=0.5$, safeguard
  $\eta_{\rm safe}=\eta_{\rm old}^{(1+\sqrt5)/2}$ if $\ge0.1$, $\eta\in[10^{-4},0.9]$;
* linear stop $\lVert F+Jp\rVert_2\le\max(0.01\,\texttt{fnormtol},(\eta+u)\lVert F\rVert_2)$;
* nonlinear stop $\lVert F\rVert_\infty\le\texttt{fnormtol}=u^{1/3}\approx6.06\cdot10^{-6}$ (default),
  `mxiter` $=200$ (default);
* right-preconditioned SPGMR with the stdg wrapper defaults `krylov_max_dim` $=30$, 5 restarts
  (`kinsol_solver.hpp`); one table uses the SUNDIALS-native SPGMR defaults (`maxl` 5, no restart).

$F_0$ is a random vector scaled to $\lVert F_0\rVert_\infty=1$ (i.e. `fscale` $=1$ on a residual of unit
size). For a linear problem the choice-1 formula returns $\eta=0$, so the sequence is
$0.5,\,0.326,\,0.163,\,10^{-4}$ and convergence takes four Newton steps when every linear solve meets its
tolerance. No tolerance, restart length or threshold in this chapter is tuned. The only non-KINSOL
number is a reporting cap: a run is abandoned and printed as "cap" once its count exceeds 1000 Krylov
iterations at the end of a Newton step. A failed run is printed with the KINSOL return it would produce:
"NR" = `KIN_LINSOLV_NO_RECOVERY` (SPGMR could not reduce the linear residual at all; KINSOL rebuilds the
preconditioner once, which for a linear problem gives the same preconditioner, and stops), "MXIT" =
`KIN_MAXITER_REACHED`. A linear solve that reduces the residual without meeting its test
(`SUNLS_RES_REDUCED`) is accepted by `kinLsSolve` at every Newton step and raises no flag; the step is
taken, as in KINSOL 7.9.0.

## 2. Exact tangent of the discrete residual

**Proposition 2.1 (exact Jacobian; proved).** Let the element residual be C5 with
$\mathcal P=\Pi_N\mathcal I_M$ for all nonlinear terms and fluctuations evaluated at the $p$ padded
$\tau$-nodes. Then
$$
\frac{\partial\mathcal R_i}{\partial\hat u_i}=I_m\otimes L_\tau\otimes I_n+\sum_{k=0}^{M}Q_k\otimes G_i(\tau_k),
\qquad Q_k:=\mathsf B_{:,k}E_{k,:}\in\mathbb R^{n\times n},\quad \sum_kQ_k=I_n,
\tag{2.1}
$$
where $Q_k$ acts on the $\tau$-degree index and $G_i(\tau_k)\in\mathbb R^{r\times r}$ (indices $[c][j]$)
is the spatial operator at time node $\tau_k$:
$$
\begin{aligned}
G_i(\tau_k)={}&\nu\,\mathsf B_D\,\mathrm{diag}_j\big[A(q(\xi_j,\tau_k))\big]\,E
-\tfrac{\Delta t}{2}\,\mathsf B\,\mathrm{diag}_j\big[S_q(q(\xi_j,\tau_k))\big]\,E\\
&+\nu\,\hat\ell^+e_+^T\otimes\frac{\partial D^-_{i+1/2}}{\partial q_L}(\tau_k)
+\nu\,\hat\ell^-e_-^T\otimes\frac{\partial D^+_{i-1/2}}{\partial q_R}(\tau_k),
\end{aligned}
\tag{2.2}
$$
($\mathrm{diag}_j[\cdot]$ is block diagonal over the $\xi$-nodes with $m\times m$ blocks;
$A=\partial f/\partial q$ plus the non-conservative part $\partial(B\,\partial_\xi q)/\partial q$, the
latter also contributing $\nu\,\mathsf B\,\mathrm{diag}_j[B]\,ED$; the non-conservative part is not
exercised by the check scripts). The neighbour blocks are
$$
\frac{\partial\mathcal R_i}{\partial\hat u_{i+1}}=\sum_kQ_k\otimes\nu\,\hat\ell^+e_-^T\otimes\frac{\partial D^-_{i+1/2}}{\partial q_R}(\tau_k),
\qquad
\frac{\partial\mathcal R_i}{\partial\hat u_{i-1}}=\sum_kQ_k\otimes\nu\,\hat\ell^-e_+^T\otimes\frac{\partial D^+_{i-1/2}}{\partial q_L}(\tau_k).
\tag{2.3}
$$

*Proof.* Every operation in C5 other than the pointwise maps $q\mapsto f,S,D^\mp$ is linear and acts on one
index: evaluation $E\otimes E$, back-transforms $\mathsf B$, $\mathsf B_D$, lifting, $L_\tau$. The chain rule
gives, for the volume flux, $(\mathsf B\otimes\mathsf B_D)\,\mathrm{diag}_{k,j}[A]\,(E\otimes E)
=\sum_k(\mathsf B_{:,k}E_{k,:})\otimes(\mathsf B_D\mathrm{diag}_j[A(\cdot,\tau_k)]E)$, and the same
factorization for the source and for the face terms, whose $\xi$-factors are $\hat\ell^\pm e_\pm^T$.
$\sum_kQ_k=\mathsf BE=I$ by (1.2). $\square$

*Check:* `t7_tangent.py` — assembled blocks and the matrix-free tangent agree with complex-step
differentiation of the nonlinear residual to $\le2\cdot10^{-15}$ (Burgers; quasi-1D Euler with area source
at Mach $0.3$ and $10^{-3}$; both fluxes; $(N,M)=(1,1),(2,5),(4,4),(4,9),(6,13)$).

*Remarks.* (i) For polynomial nonlinearities "exact product, then $\Pi_N$" equals $\Pi_N\mathcal I_M$ with
$M$ at least the product degree, so (2.1) covers the exact-product option of C8. (ii) (2.1) holds for
any $\tau$-dependent physics: only $G_i(\tau_k)$ changes. (iii) The structure (2.1) is specific to the
modal space-time basis with one tensor grid: the time derivative, the time-face term and the upwinding in
time are the single matrix $L_\tau$, the same for every element, component and slab length.

**Remark 2.2 (difference quotients).** KINSOL's default $Jv$ is a difference quotient with relative
increment $\sim\sqrt u$. On the Euler slab its relative error is $8.6\cdot10^{-9}$ (`t7_tangent.py`),
harmless for smooth residuals; it is unusable across non-smooth branches (Rem 8.3; `docs/dg.md` §2
reports the failure on discontinuous Burgers data). The exact tangent is the default.

**Proposition 2.3 (costs; operation counts).** Per element, leading terms, in flops:

| operation | count |
|---|---|
| residual, or $Jv$ by sum factorization (transforms one index at a time) | $4mpn(p+n)+m^2p^2$ |
| element block by $b$ tangent applications (L0-D route) | $b\times$ the line above |
| element block from (2.1): $G(\tau_k)$ for all $k$, then $\sum_kQ_k\otimes G_k$ | $2m^2p^2n^2+m^2pn^4$ |
| $\tau$-mean spatial block $\bar G=\sum_kw_kG(\tau_k)$ only (needed by TDL/TDJ, §4) | $2m^2p^2n^2$ |
| dense LU of the block | $\tfrac23m^3n^6$ |

Derivation: evaluating $E\otimes E$ on one component costs $2pn(p+n)$, likewise each back-transform;
the pointwise product $A\,\delta q$ costs $m^2p^2$. $G(\tau_k)$ is, for each of the $p$ time nodes and
$m^2$ component pairs, the product $\mathsf B_D\,\mathrm{diag}\,E$ ($2pn^2$ flops). The final contraction
with $Q_k$ costs $pn^2$ per entry of $G$. Values for $M=2N+1$ (`t7_tangent.py`):

| $m$ | $N$ | $Jv$ | block by columns | block from (2.1) | LU | (2.1)/LU |
|---|---|---|---|---|---|---|
| 3 | 2 | $2.3\cdot10^3$ | $6.1\cdot10^4$ | $1.0\cdot10^4$ | $1.3\cdot10^4$ | 0.78 |
| 3 | 4 | $9.9\cdot10^3$ | $7.4\cdot10^5$ | $1.0\cdot10^5$ | $2.8\cdot10^5$ | 0.36 |
| 3 | 8 | $5.5\cdot10^4$ | $1.3\cdot10^7$ | $1.5\cdot10^6$ | $9.6\cdot10^6$ | 0.16 |
| 13 | 4 | $5.6\cdot10^4$ | $1.8\cdot10^7$ | $1.9\cdot10^6$ | $2.3\cdot10^7$ | 0.08 |
| 13 | 6 | $1.4\cdot10^5$ | $8.9\cdot10^7$ | $8.9\cdot10^6$ | $1.7\cdot10^8$ | 0.05 |

So the exact $Jv$ costs about one residual; structured assembly is 6–10 times cheaper than assembling by
tangent columns and never dominates the LU. These are operation counts, not timings.

**Proposition 2.4 (EOS surrogates; proved).** Let $p(\rho,e)=\sum_{ij}c_{ij}T_i(x)T_j(y)$ with $x,y$
affine in $(\rho,e)$ (D4/T3). Then $\partial p/\partial\rho$ and $\partial p/\partial e$ are the Chebyshev
series with coefficients $D_xc$ and $cD_y^T$ times the affine scale factors, evaluated by the same
Clenshaw recurrence; $A(q)=\partial f/\partial q$ follows from the chain rule through
$e=E/\rho-u^2/2$. No differencing and no extra surrogate are involved, and the derivative is the exact
derivative of the function that the residual evaluates, so Newton's method sees a consistent Jacobian.
*Proof.* Term-wise differentiation of a finite sum. $\square$ *Check:* `t7_tangent.py`, $8.9\cdot10^{-16}$
against complex step on a degree-8 surrogate. For variant (B), $f(\rho,T)$ with an inner Newton solve for
$T$, the derivative is obtained from the implicit function theorem at the converged $T$ (T3); it is exact
only to the accuracy of the inner solve.

**Remark 2.5 (point kinetics).** The kinetics rows and their Jacobian are given in T4 §6.2E in the same
form: time operator $\mathsf A+LL^T$ (the nodal form of $L_\tau$) plus exact triple-product tensors.
The coupling blocks have rank $\le(N+1)n_{\rm obs}$ and $\le(N+1)n_{\rm src}$ (T4 §6.3), i.e. they are a
border in the sense of Prop 3.3.

## 3. Rank structure, line solve and borders

**Proposition 3.1 (factored couplings; proved).** With $\mathrm{Lift}^\pm=I_m\otimes I_n\otimes\hat\ell^\pm$
($b\times r$) and $\mathrm{Tr}^\pm=I_m\otimes I_n\otimes e_\pm^T$ ($r\times b$),
$$
J_{i,i+1}=\mathrm{Lift}^+\,C^u_i\,\mathrm{Tr}^-,\qquad J_{i,i-1}=\mathrm{Lift}^-\,C^l_i\,\mathrm{Tr}^+,
\qquad C^u_i=\nu\sum_kQ_k\otimes\frac{\partial D^-}{\partial q_R}(\tau_k)\in\mathbb R^{r\times r}.
$$
Hence $\mathrm{rank}\,J_{i,i\pm1}\le r=m(N+1)$, with equality $(N+1)\,\mathrm{rank}(\partial D^\mp/\partial q)$
for constant states (T1 Prop 5.2), and at a fixed $\tau$-stage the coupling
$\nu\hat\ell^+e_-^T\otimes\partial D^-/\partial q_R$ has rank $\le m$. *Proof:* (2.3). $\square$
*Check:* `t7_rank_line.py` (factorization to $4\cdot10^{-16}$; uniform Euler $u/c=0.3$: ranks $4$ and $8$
for $N=3$; $u/c=1.5$: $0$ and $12$).

**Proposition 3.2 (condensed line solve; proved).** Let $t^\pm_i=\mathrm{Tr}^\pm x_i$. The slab system
$J_{ii}x_i+J_{i,i-1}x_{i-1}+J_{i,i+1}x_{i+1}=f_i$ is equivalent to
$$
x_i=J_{ii}^{-1}f_i-Y^l_it^+_{i-1}-Y^u_it^-_{i+1},\qquad Y^l_i=J_{ii}^{-1}\mathrm{Lift}^-C^l_i,\quad
Y^u_i=J_{ii}^{-1}\mathrm{Lift}^+C^u_i,
$$
together with the block-tridiagonal system for $z_i=(t^-_i,t^+_i)\in\mathbb R^{2r}$,
$$
z_i+\begin{pmatrix}\mathrm{Tr}^-\\ \mathrm{Tr}^+\end{pmatrix}Y^l_i\,t^+_{i-1}
+\begin{pmatrix}\mathrm{Tr}^-\\ \mathrm{Tr}^+\end{pmatrix}Y^u_i\,t^-_{i+1}
=\begin{pmatrix}\mathrm{Tr}^-\\ \mathrm{Tr}^+\end{pmatrix}J_{ii}^{-1}f_i .
$$
*Proof.* Substitute Prop 3.1, solve for $x_i$, apply the traces. Conversely a solution $z$ of the trace
system defines $x_i$ by the first formula, and applying the traces shows $\mathrm{Tr}^\pm x_i=t^\pm_i$. $\square$
*Check:* `t7_rank_line.py` (agreement with the dense solve to $\le9\cdot10^{-12}$, including Mach
$10^{-3}$ at CFL 256).

This is the factored-coupling line solve of #44 item 1 (merged in #60 as `precond::BlockLine` with
`LowRank` couplings) written on the traces. Its cost is
$\tfrac23b^3+4b^2r+O(br^2)$ per element, i.e. $(1+6/n+3/n^2)\times$ block-Jacobi ($2.3\times$ for $N=4$;
T1 Rem 5.5 quotes $1+6r/b=2.2$). The element solves $J_{ii}^{-1}$ are the only $b$-sized work. With the
dense Schur recursion (`dg::BlockTridiagonal`) it is $\tfrac{14}{3}b^3$, $7\times$ block-Jacobi.

**Proposition 3.3 (borders: junctions, 0D volumes, global scalars; proved).** Order the unknowns as
(pipes, border), $\mathcal J=\begin{pmatrix}J_P&E\\F&J_w\end{pmatrix}$ with $J_P$ block diagonal over pipes
and each pipe block tridiagonal. Then $\mathcal J^{-1}$ needs: one line solve per pipe and per nonzero
column of $E$ restricted to that pipe; the Schur complement $S=J_w-FJ_P^{-1}E$ of the size of the border;
one more line solve per pipe for the right-hand side. A junction attached to a pipe end enters that pipe
only through $\mathrm{Lift}^\pm$ of its end element ($\le r$ columns) and reads only $\mathrm{Tr}^\pm$ of it;
a global scalar (kinetics) contributes one column on every element it feeds. A periodic pipe is the same
construction with one element moved to the border. *Proof.* Block elimination. $\square$
*Check:* `t7_rank_line.py`: three Euler pipes, one junction with $r$ unknowns and two global scalars,
synthetic coupling matrices with the stated structure; Schur complement of size $r+2=11$ reproduces the
dense solve to $3\cdot10^{-15}$. The junction physics itself is T6; only the algebraic structure is tested.

## 4. Kronecker structure and the operator $L_\tau$

**Proposition 4.1 (Kronecker sum for frozen coefficients; proved).** Suppose that on element $i$ the flux
Jacobian is a constant $\bar A=R\Lambda R^{-1}$ with real eigenvalues, there is no source, and the
dissipation matrices at both faces are $R\,\mathrm{diag}(\theta^{L}_f)R^{-1}$ and
$R\,\mathrm{diag}(\theta^R_f)R^{-1}$ (upwind: $\theta_f=\lvert\lambda_f\rvert$; Rusanov: $\theta_f=s$). Then
$$
J_{ii}=\sum_{f=1}^m r_fl_f^T\otimes\big(L_\tau\otimes I_n+\nu\,I_n\otimes G_f\big),\qquad
G_f=\lambda_fD+\tfrac12(\theta^R_f-\lambda_f)\,\hat\ell^+e_+^T+\tfrac12(\theta^L_f+\lambda_f)\,\hat\ell^-e_-^T ,
\tag{4.1}
$$
with $r_f$, $l_f^T$ the columns of $R$ and rows of $R^{-1}$. For upwind fluctuations
$$
G_f=\lvert\lambda_f\rvert\,L\ \ (\lambda_f>0),\qquad G_f=\lvert\lambda_f\rvert\,PLP\ \ (\lambda_f<0),\qquad
L:=D+\hat\ell^-e_-^T=L_\tau,\quad P=\mathrm{diag}((-1)^j).
\tag{4.2}
$$
*Proof.* In (2.1)–(2.2) all $G(\tau_k)$ coincide, so $\sum_kQ_k\otimes G=I\otimes G$; by (1.2)
$\mathsf B_D\,\mathrm{diag}[\bar A]\,E=D\otimes\bar A$. With $\partial D^-/\partial q_L=-\tfrac12(\bar A-\Theta^R)$
and $\partial D^+/\partial q_R=\tfrac12(\bar A+\Theta^L)$ every $m\times m$ factor is diagonalized by $R$,
which gives (4.1). For (4.2) insert $\theta=\lvert\lambda\rvert$ and use $PDP=-D$, $P\hat\ell^-=\hat\ell^+$,
$e_-^TP=e_+^T$ (parity of $T_j$). $\square$ *Check:* `t7_ltau.py` (uniform Euler state, both fluxes:
exact block $=$ (4.1) to $1.2\cdot10^{-15}$).

So for scalar advection the element operator is $L\otimes I+\nu a\,I\otimes L$ with a **single**
$(N+1)\times(N+1)$ matrix: the space-time DG element is a Sylvester operator.

**Proposition 4.2 (spectrum of $L_\tau$; proved, simplicity numerical).**
$\mathrm{spec}(L_\tau)=\{z/2:\ Q_{N+1}(z)=0\}$, where $Q_{N+1}$ is the denominator of the Padé approximant
$R_{N,N+1}$; all eigenvalues satisfy $\mathrm{Re}\,\theta>0$.
*Proof.* T1 Prop 4.2 step (i): $\det(L_\tau-\tfrac z2I)$ is, up to a constant, the denominator of
$\mathbf 1^T(L_\tau-\tfrac z2)^{-1}\hat\ell^-=R_{N,N+1}(z)$; both have exact degree $N+1$, and
$P_N/Q_{N+1}$ is in lowest terms (normality of the Padé table of $e^z$: classical, reference not looked up
[to verify]; the identity itself is confirmed numerically below). T1 Lemma 4.1 gives
$\mathrm{Re}\,\theta>0$.
*Simplicity.* The denominator is the terminating confluent hypergeometric series
$Q_{N+1}(z)={}_1F_1(a;b;-z)$ with $a=-(N+1)$, $b=-(2N+1)$; the series stops at $k=N+1$, before the
Pochhammer symbol $(b)_k$ vanishes ($k=2N+2$). Kummer's equation $xw''+(b-x)w'-aw=0$ for
$w={}_1F_1(a;b;x)$ holds coefficientwise for the terminating series (its recurrence
$(k+1)(k+b)c_{k+1}=(k+a)c_k$ is the defining one, and both sides vanish at $k=N+1$), so
$y(z)=Q_{N+1}(z)$ satisfies
$$
z\,y''+(b+z)\,y'+a\,y=0 .
$$
This equation is regular at every $z_0
e0$, and $Q_{N+1}(0)=1$, so every zero $z_0$ is nonzero. If
$y(z_0)=y'(z_0)=0$, uniqueness for the regular initial-value problem at $z_0$ gives $y\equiv0$, which
contradicts $y(0)=1$. Hence all zeros of $Q_{N+1}$ are simple, for every $N$, and with the identity above
the eigenvalues of $L_\tau$ are simple. $\square$
*Check* (`t7_ltau.py`): the Padé coefficients equal the ${}_1F_1$ coefficients and satisfy the equation in
exact rational arithmetic for $N=1..40$; at 60 digits, $N\le16$, the minimal eigenvalue separation is
$\ge1.41$ and $\min\mathrm{Re}\,\theta=1.00,1.34,1.61,1.83,2.02,2.19,2.34,2.48$ for $N=1..8$. Saff & Varga
(1975) treat the zeros and poles of the Padé approximants to $e^z$; only its bibliographic data were
checked (Crossref), not its content, and the argument above does not depend on it.

**Remark 4.3 (non-normality; numerical).** $L_\tau$ is a rank-one perturbation of a nilpotent matrix and is
far from normal (Henrici departure $/\lVert L\rVert_F=0.50,0.79,0.88,0.94$ for $N=1,4,8,16$, in the
$L^2$-orthonormal basis). The eigenvector matrix $S$ with unit columns, in that basis, has

| $N$ | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| $\kappa_2(S)$ | 1.9 | 5.3 | 18 | 61 | $2.2\cdot10^2$ | $7.8\cdot10^2$ | $1.0\cdot10^4$ | $1.8\cdot10^6$ | $3.4\cdot10^8$ |

a growth of about $3.6$ per degree. In Chebyshev coefficients the values are within a factor 1.4 of these.
Consequence for a diagonalization-based solve of $LX+\nu XL^T=F$ in double precision (relative error
against a dense solve): $2\cdot10^{-14}$ ($N=4$), $10^{-12}$ ($N=6$), $10^{-10}$ ($N=8$),
$5\cdot10^{-6}$ ($N=12$), $4\cdot10^{-2}$ ($N=16$). These figures are for the two-sided (KFD) solve. The
complex Schur form $L_\tau=UTU^H$ ($U$ unitary, $T$ upper triangular, Bartels & Stewart 1972) gives
$\le10^{-14}$ for all $N\le16$.

TDL diagonalizes only the $\tau$ side, so its error grows like $\kappa(S)\,u$, not like $\kappa(S)^2u$:
on $(L\otimes I+I\otimes\nu L)x=f$, $\nu=100$, the $\tau$-only diagonalization has relative error
$9\cdot10^{-16}$, $6\cdot10^{-15}$, $3\cdot10^{-13}$, $4\cdot10^{-11}$, $4\cdot10^{-9}$ for
$N=2,4,8,12,16$ (two-sided: up to $6\cdot10^{-3}$ at $N=16$; $\tau$-Schur sweep (4.4): $\le2\cdot10^{-15}$),
and the Krylov count of a preconditioner with that error is unaffected. Plain diagonalization is therefore
adequate for TDL at every $N\le16$; only KFD needs the Schur form for $N\ge9$.

The two TDL variants do not cost the same. *Setup:* both need $\lceil(N+1)/2\rceil$ complex
block-tridiagonal factorizations, the Schur variant provided the factors of $T_{kk}I+\bar{\mathcal G}$ are
reused, conjugated, for the conjugate diagonal entries of $T$ (real $\bar{\mathcal G}$). *Apply:* the
diagonalized systems have conjugate-paired right-hand sides for real data, so $\lceil(N+1)/2\rceil$
complex solves suffice; the Schur sweep (4.4) needs all $N+1$ complex solves, because the right-hand
sides $g_k-\sum_{l>k}T_{kl}y_l$ are not conjugate-paired, plus the $O(N^2Kr)$ coupling sums, and it is
sequential over the stages. The Schur apply therefore costs about twice the diagonalized apply.

**Proposition 4.4 (fast-diagonalization inverse; proved for upwind).** In the setting of Prop 4.1 let
$L_\tau=S\,\mathrm{diag}(\theta)S^{-1}$ and $\nu G_f=Z_f\,\mathrm{diag}(\mu^f)Z_f^{-1}$. Then
$J_{ii}^{-1}F$ is computed field by field as
$$
W=R^{-1}F,\qquad X_f=S\Big[\frac{(S^{-1}W_fZ_f^{-T})_{kj}}{\theta_k+\mu^f_j}\Big]Z_f^T,\qquad J_{ii}^{-1}F=RX,
$$
at $O(mn^3+m^2n^2)$ operations (Lynch, Rice & Thomas 1964). For upwind fluctuations
$\mu^f_j=\nu\lvert\lambda_f\rvert\theta_j$, so $\mathrm{Re}(\theta_k+\mu^f_j)\ge(1+\nu\lvert\lambda_f\rvert)\min\mathrm{Re}\,\theta>0$:
no small denominators at any CFL. *Proof.* (4.1), (4.2) and Prop 4.2. $\square$
For Rusanov $G_f$ depends on $\lambda_f/s$ and its spectrum was only checked numerically. *Check:*
`t7_ltau.py`. "KFD" below denotes this inverse with $\bar A$ taken at the element mean state.

**Proposition 4.5 (stage diagonalization; proved).** Suppose only that the coefficients are constant in
$\tau$ within the slab, i.e. $G_i(\tau_k)=\bar G_i$ and the couplings likewise; $\xi$-dependence, sources,
any EOS and any numerical flux are allowed. Then the slab Jacobian of a pipe is
$$
J=L_\tau\otimes I+I\otimes\mathcal G,\qquad\mathcal G\ \text{block tridiagonal with blocks } r=m(N+1)
\text{ and couplings of rank}\le m,
\tag{4.3}
$$
($L_\tau$ acting on the $\tau$-degree index of every element), and with the Schur form $L_\tau=UTU^H$ the
system $Jx=f$ is solved by back substitution over the $\tau$-modes:
$$
(T_{kk}I+\mathcal G)\,y_k=g_k-\sum_{l>k}T_{kl}\,y_l,\qquad k=N,\dots,0,\qquad g=(U^H\otimes I)f,\quad x=(U\otimes I)y .
\tag{4.4}
$$
Each step is one complex block-tridiagonal solve with blocks of size $r$. With a diagonalization
($T$ diagonal) the $N+1$ systems are independent, and for real data the systems of a conjugate pair are
conjugate, so $\lceil(N+1)/2\rceil$ factorizations suffice. All shifted systems are nonsingular if and
only if the $\tau$-frozen operator (4.3) is. *Proof.* (2.1) with $\sum_kQ_k=I$ gives (4.3); (4.4) is the Bartels–Stewart recursion; the spectrum
of $J$ is $\{\theta_k+\gamma\}$ over eigenvalues $\gamma$ of $\mathcal G$. $\square$
Here $J$ is the $\tau$-frozen operator (4.3) itself. For a general state the true Jacobian and the TDL
preconditioner $J_{\rm TD}=L_\tau\otimes I+I\otimes\bar{\mathcal G}$ (Def 4.6) differ, and nonsingularity of
the true Jacobian does not imply nonsingularity of $J_{\rm TD}$; this matters for the non-hyperbolic
states of the Dalton-force model (T2), see §10 item 8.
*Check:* `t7_ltau.py` (states with $\phi=0$: element blocks equal to $6\cdot10^{-16}$; TDL solve equals
the exact line solve to $3\cdot10^{-13}$ for $N=8$ Burgers and $3\cdot10^{-11}$ for $N=8$ Euler).

This is the transformation used for implicit Runge–Kutta stages (Butcher 1976; Bickart 1977), available
here because upwind time DG *is* an implicit Runge–Kutta method with stability function $R_{N,N+1}$
(T1 Prop 4.2) and because D15 puts the time direction of every component into the same Chebyshev basis.
Related constructions for space-time DG and Radau methods: Diosady & Murman (2017), Pazner & Persson
(2018), Southworth, Krzysik, Pazner & De Sterck (2022), Jay & Braconnier (1999), Maday & Rønquist (2008).

**Definition 4.6 (TDJ, TDL).** For a general state let $\bar G_i=\sum_kw_kG_i(\tau_k)$ with $w$ the
Clenshaw–Curtis mean weights at the padded $\tau$-nodes (the exact slab mean of the interpolant), likewise
for the couplings. **TDJ**: element preconditioner $L_\tau\otimes I+I\otimes\bar G_i$. **TDL**: the slab
preconditioner (4.3)–(4.4) with $\bar{\mathcal G}$. Both are exact when the coefficients do not depend on
$\tau$, need only the $r\times r$ spatial blocks (never the $b\times b$ blocks), and contain sources,
the EOS and the face terms exactly in their $\tau$-mean. The error is
$J-J_{\rm TD}=\sum_kQ_k\otimes(\mathcal G(\tau_k)-\bar{\mathcal G})$.

**Remark 4.7 (where TDL fails; numerical + explanation).** For one characteristic field the error
relative to the preconditioner is of size $\nu\lvert\lambda(\tau)-\bar\lambda\rvert/(\lvert\theta\rvert+\nu\lvert\bar\lambda\rvert)$:
bounded by the relative variation of the wave speed in time when $\bar\lambda\ne0$, but equal to the CFL
number of the *variation* when $\bar\lambda\approx0$. Measured (Euler, upwind, $N=4$, base state travelling
$\phi$ wavelengths per slab, amplitude 10 %; total Krylov iterations at CFL 4/16/64/256):

| Mach | $\phi=0$ | $\phi=0.02$ | $\phi=0.05$ | $\phi=0.25$ |
|---|---|---|---|---|
| 0.8 | 1/1/1/1 | 6/6/6/6 | 6/7/7/7 | 10/15/14/13 |
| 1.0 (sonic points move) | 1/1/1/1 | 6/7/11/16 | 7/11/22/51 | 13/33/920/NR |
| 1.3 | 1/1/1/1 | 6/6/6/6 | 7/7/7/7 | 12/18/17/16 |
| 2.0 | 1/1/1/1 | 5/5/5/5 | 6/7/7/6 | 10/11/10/11 |

TDL is CFL-independent except when $u-c$ changes sign in time within the slab. In these cases the exact
line solve (1 iteration in every row) is required. "NR" is `KIN_LINSOLV_NO_RECOVERY` at Newton step 3;
the 920 at CFL 64 is a converged run (7 Newton steps) with no KINSOL flag. *Conjecture (untested):* the
same happens for $\lambda=u$ under flow reversal within a slab when the *material* CFL of the reversal is
large. The predicate of Def 9.1 covers both cases, since it tests all characteristic speeds.

## 5. $p$-multigrid through the hierarchical basis

Prolongation $P$: zero padding of Chebyshev coefficients (exact embedding $P_{N_c}\subset P_N$).
Restriction: $R=\Pi_{N_c}$ (unweighted $L^2$ projection, an operator of `stdg::cheb`) or Chebyshev
truncation $R=P^T$. Two-level cycle used as a preconditioner: coarse correction with the coarse operator
$RJP$ solved exactly by a line solve, then one element-block smoothing step (V(0,1), one extra $Jv$), or
pre- and post-smoothing (V(1,1), two extra $Jv$).

**Proposition 5.1 (Galerkin coarse operator = low-degree DG; proved).** "Galerkin" is meant in the $L^2$
sense: $R=\Pi_{N_c}=M_c^{-1}P^TM$, with $M$, $M_c$ the $L^2(-1,1)$ Gram matrices of the Chebyshev bases of
degree $N$ and $N_c$, not the algebraic $R=P^T$ (Rem 5.2). With $R=\Pi_{N_c}$:
$R\hat\ell^\pm_N=\hat\ell^\pm_{N_c}$, $RD_NP=D_{N_c}$, $RL_{\tau,N}P=L_{\tau,N_c}$, $RP=I$. Consequently
$RJ_NP$ is the Jacobian of the degree-$N_c$ scheme with the coefficient functions of the degree-$N$ state;
for constant coefficients it is the degree-$N_c$ discretization itself, and for $N_c=0$ it is implicit
upwind finite volumes in space. *Proof.* The scheme is a Galerkin method (T1 (2.2)) and
$\hat{\mathcal R}$ is the $L^2$ Riesz representative of the residual functional on $V_N$ (T1 Prop 2.3).
Restricting trial functions to $V_{N_c}$ is $P$; the representative on $V_{N_c}$ of the same functional is
$\Pi_{N_c}\mathcal R$. For the lifting: $\int\Pi_{N_c}\ell^\pm_N\,v=\int\ell^\pm_Nv=v(\pm1)$ for
$v\in P_{N_c}$. $\square$ *Check:* `t7_pmg.py` ($RJ_4P=J_2$ assembled independently, $3\cdot10^{-14}$;
$N_c=0$ advection: diagonal $\tfrac12(1+\nu a)$, sub-diagonal $-\tfrac12\nu a$).

**Remark 5.2 (truncation).** $R=P^T$ tests with a different space: $P^T\hat\ell^+_N\ne\hat\ell^+_{N_c}$
(defect 1.31 for $4\to1$) and the lifted face term no longer integrates to one ($3.52$ instead of $1$), so
the coarse problem is not a conservative DG scheme. Measured, it needs 1.5–4 times more iterations
(§7.4). "Truncation and zero padding" of #47 item 4 should therefore read: zero padding for
prolongation, $\Pi_{N_c}$ for restriction. Both are Chebyshev-native (D15).

**Proposition 5.3 (do not coarsen in $\tau$; numerical + explanation).** For one upwind element the
map from the inflow trace to the outflow trace, as an $(N+1)\times(N+1)$ matrix on $\tau$-coefficients, is
$T(\mathrm{CFL})=(I\otimes e_+^T)(L\otimes I+\mathrm{CFL}\,I\otimes L)^{-1}\mathrm{CFL}\,(I\otimes\hat\ell^-)$.
Its eigenvalue moduli for $N=4$:

| CFL | 0.1 | 1 | 16 | 256 | 4096 |
|---|---|---|---|---|---|
| min … max modulus | 0.036 … 0.049 | 0.002 … 0.031 | 0.675 … 0.796 | 0.976 … 0.986 | 0.998 … 0.999 |

At large CFL *every* temporal mode of a trace is transported through the element almost unchanged (the
transit time $\Delta t/\mathrm{CFL}$ is short compared with the time scale of any polynomial of degree
$\le N$ on the slab). The error left by an element-local smoother consists of exactly these modes, so the
coarse space must contain all $N+1$ of them: coarsening in $\tau$ discards $N-N_c$ of them. The correct
coarse space is $P_N(\tau)\otimes P_{N_c}(\xi)$, whose line solve has blocks of size $m(N+1)(N_c+1)$.
Measured in §7.4: with $\tau$ coarsened the count grows with CFL (20 → 101 → 273 for $N_c=0$), with
$\xi$-only coarsening it stays at 13–18.

## 6. Cost model

Per element, leading terms, real flops; $n=N+1$, $b=mn^2$, $r=mn$, $n_c=\lceil n/2\rceil$ complex systems,
one complex multiply-add counted as 4 real flops; "low-rank" uses Prop 3.1. Relative to block-Jacobi
(setup $\tfrac23b^3$, apply $2b^2$, memory $b^2$), from `t7_rank_line.py`:

| | | $m=3$, $N=2$ | $m=3$, $N=4$ | $m=3$, $N=8$ | $m=13$, $N=2$ | $m=13$, $N=4$ | $m=13$, $N=6$ |
|---|---|---|---|---|---|---|---|
| LINE, dense Schur | setup | 7.0 | 7.0 | 7.0 | 7.0 | 7.0 | 7.0 |
| | apply / memory | 3.0 / 3.0 | 3.0 / 3.0 | 3.0 / 3.0 | 3.0 / 3.0 | 3.0 / 3.0 | 3.0 / 3.0 |
| LINE, low-rank (#44 item 1) | setup | 3.3 | 2.3 | 1.7 | 3.3 | 2.3 | 1.9 |
| | apply / memory | 2.3 / 2.3 | 1.8 / 1.8 | 1.4 / 1.4 | 2.3 / 2.3 | 1.8 / 1.8 | 1.6 / 1.6 |
| KFD (element) | setup | 0.21 | 0.036 | 0.006 | 0.060 | 0.004 | 0.001 |
| | apply / memory | 1.1 / 0.10 | 0.61 / 0.03 | 0.32 / 0.01 | 0.43 / 0.04 | 0.20 / 0.01 | 0.13 / 0.004 |
| TDJ (element) | setup | 0.30 | 0.096 | 0.027 | 0.30 | 0.096 | 0.047 |
| | apply / memory | 1.8 / 0.44 | 1.0 / 0.24 | 0.54 / 0.12 | 1.1 / 0.44 | 0.60 / 0.24 | 0.41 / 0.16 |
| **TDL, low-rank** | setup | 0.99 | 0.22 | 0.047 | 0.99 | 0.22 | 0.090 |
| | apply / memory | 3.0 / 1.0 | 1.4 / 0.43 | 0.65 / 0.18 | 2.3 / 1.0 | 0.99 / 0.43 | 0.60 / 0.26 |
| TDL, dense Schur | setup | 2.1 | 0.67 | 0.19 | 2.1 | 0.67 | 0.33 |
| pMGx0 coarse solve (plus a smoother) | setup | 0.12 | 0.019 | 0.002 | 0.12 | 0.019 | 0.006 |

Formulas: LINE dense $\tfrac{14}{3}b^3$; LINE low-rank $\tfrac23b^3+4b^2r+2br^2$; KFD
$25mn^3+25m^3$ (small eigenproblems) and apply $4m^2n^2+16mn^3$; TDJ $4n_c\cdot\tfrac23r^3$; TDL low-rank
$4n_c(\tfrac23r^3+4r^2m+2rm^2)$, i.e. TDL/BJ $\approx4n_c/n^3\cdot(1+6/n)$. The assembly cost of Prop 2.3
is not included; TDL and TDJ need only the $2m^2p^2n^2$ part. Memory of TDL low-rank:
$2n_c(r^2+4rm)$ reals.

For the three-phase target ($m=13$, $N=4$): TDL setup $\approx0.22$ block-Jacobi factorizations, about
$10\times$ less than the low-rank exact line solve and $30\times$ less than the dense one, with $0.43\,b^2$
memory per element instead of $1.8$–$3\,b^2$. For $N\le2$ the complex arithmetic cancels the gain. These
are flop models; cache effects and BLAS-3 efficiency of the large LU are not modelled, and no timings
were taken.

## 7. Numerical study (KINSOL defaults)

Set-up: one slab of a non-periodic pipe $[0,1]$, $K=32$ elements, $M=2N+1$, fixed ghost states at both
ends, linearization at the tensor-CGL interpolant of a prescribed smooth state travelling $\phi=0.25$
wavelengths during the slab (unless stated), measure as in §1. Problems: (a) advection $a=1$; Burgers at
$u=1+0.5\sin2\pi(x-ct)$; (b) quasi-1D Euler per unit area, ideal gas $\gamma=1.4$, area source with
$(\ln A)'=0.5\cos2\pi x$, base state with 10 % density and velocity and $10\%\cdot$Mach pressure
perturbations at mean Mach number 'Mach'. CFL is the largest wave CFL, $\Delta t\,\max\lvert\lambda\rvert/\Delta s$
(acoustic for Euler; the material CFL is $\approx$ CFL$\cdot M/(1+M)$). Preconditioners: BJ (exact element
blocks), KFD (§4, Prop 4.4), TDJ and TDL (Def 4.6), pMGx0 (coarse space $P_N(\tau)\otimes P_0(\xi)$, BJ
smoother, V(0,1)), pMG1 (coarse space $P_1\otimes P_1$), LINE (exact line solve). Complete tables for
$N=1..8$: `checks/t7_output/{scalar,euler,extra}.txt`, regenerated by `t7_study.py`. A failed run
shows the emulated KINSOL return ("NR", "MXIT") or "cap" (reporting cap), see §1.

### 7.1 Scalar problems

Advection (upwind). KFD and TDJ blocks equal the exact blocks, TDL equals LINE (constant coefficients):

| $N$ | prec. | CFL 0.1 | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|---|
| 2 | BJ / pMGx0 / pMG1 | 7 / 6 / 8 | 8 / 14 / 11 | 27 / 14 / 17 | 91 / 9 / 33 | 135 / 5 / 62 | 198 / 3 / 103 |
| 4 | BJ / pMGx0 / pMG1 | 7 / 6 / 8 | 7 / 13 / 13 | 21 / 22 / 38 | 78 / 11 / 58 | 121 / 8 / 123 | 235 / 5 / 140 |
| 8 | BJ / pMGx0 / pMG1 | 8 / 8 / 8 | 10 / 12 / 13 | 26 / 39 / 46 | 83 / 30 / 100 | 204 / 9 / 200 | 264 / 7 / 236 |
| all | TDL = LINE | 1 | 1 | 1 | 1 | 1 | 1 |

Burgers (Rusanov), cells BJ / KFD / TDJ / pMGx0 / TDL (LINE: 1 everywhere):

| $N$ | CFL 0.1 | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| 2 | 7/7/7/6/5 | 8/13/13/12/10 | 21/22/21/14/11 | 55/68/69/10/10 | 199/138/130/6/10 | 194/208/197/3/10 |
| 4 | 7/7/7/6/6 | 8/16/15/12/11 | 24/25/25/21/13 | 67/61/67/13/13 | 151/192/206/8/11 | 233/239/263/6/11 |
| 8 | 8/8/8/8/7 | 11/16/19/12/13 | 17/29/29/33/17 | 55/78/78/38/17 | 195/304/243/13/15 | 253/246/159/8/12 |

With $\phi=0.05$ TDL needs 3–7 iterations at every CFL and $N\in\{2,4,8\}$; with $\phi=0$ exactly 1.

### 7.2 Linearized quasi-1D Euler, upwind ("roe") fluctuations

Cells BJ / pMGx0 / TDL (LINE: 1 Krylov iteration in every case of the study, all Mach, CFL, $N$, both fluxes):

| Mach | $N$ | CFL 0.1 | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|---|
| $10^{-3}$ | 2 | 7/6/3 | 11/14/5 | 25/14/6 | 84/9/6 | 160/6/6 | 173/7/6 |
| | 4 | 8/8/3 | 10/13/6 | 21/22/6 | 78/13/6 | 179/7/6 | 281/7/7 |
| | 8 | 8/7/5 | 10/12/7 | 26/31/7 | 64/26/7 | 237/13/7 | 140/8/7 |
| $10^{-2}$ | 2 | 7/6/3 | 11/14/5 | 24/14/6 | 85/9/6 | 159/10/7 | 163/14/7 |
| | 4 | 8/8/3 | 10/13/6 | 21/22/6 | 77/13/6 | 174/9/7 | 286/18/7 |
| | 8 | 8/7/5 | 10/12/7 | 26/32/7 | 82/26/7 | 234/13/8 | 142/23/8 |
| $0.1$ | 2 | 7/6/3 | 11/13/6 | 23/14/7 | 81/15/7 | 190/11/7 | 174/6/7 |
| | 4 | 7/8/3 | 10/13/6 | 20/26/7 | 75/14/7 | 208/17/7 | 287/10/7 |
| | 8 | 8/7/5 | 7/12/7 | 25/31/7 | 71/30/8 | 212/37/8 | 180/17/8 |
| $0.5$ | 2 | 7/6/3 | 8/13/6 | 27/15/7 | 56/13/7 | 95/8/7 | 160/5/7 |
| | 4 | 7/6/5 | 8/13/7 | 21/21/8 | 76/21/8 | 165/10/8 | 237/8/8 |
| | 8 | 8/8/6 | 10/12/7 | 25/31/8 | 72/39/8 | 216/20/8 | 195/11/8 |
| $1$ | 2 | 7/6/3 | 11/13/6 | 24/15/9 | 61/11/18 | 109/14/62 | 150/16/566 |
| | 4 | 7/6/5 | 10/13/7 | 25/27/13 | 78/17/33 | 171/22/920 | 274/25/NR |
| | 8 | 7/7/6 | 10/12/9 | 25/38/19 | 74/39/100 | 223/28/NR | 195/29/NR |

KFD and TDJ against BJ (cells BJ / KFD / TDJ, $N=4$): Mach $10^{-3}$: 8/8/8, 10/10/10, 21/21/21, 78/77/78,
179/275/269, 281/298/298; Mach 0.5: 7/7/7, 8/11/11, 21/21/21, 76/73/74, 165/118/117, 237/209/209. The
frozen-coefficient element inverses are as good as the exact element blocks; none of the three is usable
beyond CFL $\approx4$.

### 7.3 Linearized quasi-1D Euler, Rusanov fluctuations

Cells BJ / pMGx0 / TDL:

| Mach | $N$ | CFL 0.1 | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|---|
| $10^{-3}$ | 2 | 7/7/3 | 21/18/5 | 60/32/6 | 203/62/6 | 721/143/6 | cap/457/6 |
| | 4 | 10/9/3 | 32/30/6 | 87/73/6 | 308/108/6 | 1091/212/6 | cap/727/6 |
| | 8 | 15/15/5 | 78/59/7 | 171/163/7 | 608/268/7 | cap/516/6 | cap/986/7 |
| $0.1$ | 2 | 7/7/3 | 21/18/6 | 58/34/6 | 162/53/7 | 465/46/7 | 509/25/7 |
| | 4 | 10/9/3 | 33/29/6 | 76/63/7 | 176/86/7 | 470/99/7 | 565/51/9 |
| | 8 | 15/15/5 | 56/59/7 | 110/114/7 | 270/221/8 | 583/251/8 | 899/162/7 |
| $0.5$ | 4 | 10/9/3 | 27/27/7 | 41/45/8 | 108/48/8 | 221/22/8 | 262/13/8 |
| $1$ | 4 | 10/9/5 | 32/30/7 | 87/70/9 | 262/143/24 | cap/497/487 | NR/NR/NR |

### 7.4 Further measurements (`t7_study.py extra`)

* **Unsteadiness and amplitude** (Euler, upwind, Mach 0.1, CFL 64; TDL total Krylov, always 4 Newton
  steps unless exact): amplitude 10 %: $\phi=0$: 1; $\phi=0.05$: 5–6; $\phi=0.25$: 7–8; $\phi=0.5$: 7–10;
  $\phi=1$: 7–10 ($N=2,4,8$). Amplitude 30 %: 1; 7; 11–14; 12–24; 12–24.
* **Mesh size** (Euler, upwind, Mach 0.01, CFL 64, $N=4$; BJ / pMGx0 / TDL / LINE):
  $K=8$: 35/8/7/1; 16: 64/9/7/1; 32: 174/9/7/1; 64: 226/9/7/1; 128: 303/9/7/1.
* **SUNDIALS-native SPGMR defaults** (`maxl` 5, no restart; Euler, upwind, $N=4$; BJ / pMGx0 / TDL / LINE at
  CFL 0.1 … 256): Mach $10^{-3}$: 8/8/3/1, 10/17/6/1, 21/25/6/1, NR/11/6/1, NR/7/6/1, NR/7/7/1;
  Mach 0.5: 7/6/5/1, 8/12/7/1, 21/20/8/1, NR/20/8/1, NR/10/8/1, NR/8/8/1. BJ does not converge beyond CFL 4
  with a Krylov dimension of 5; TDL and LINE are unaffected.
* **$p$-multigrid variants** (Euler, upwind, Mach 0.01, $N=4$; CFL 1 / 16 / 256):
  BJ smoother, $\xi\to0$, Galerkin, V(0,1): 13 / 13 / 18; same with V(1,1): 4 / 10 / 8 (but two extra $Jv$
  and two smoother applications per iteration); truncation restriction: 19 / 49 / 38; $\xi\to1$: 13 / 8 / 11;
  TDJ smoother: 13 / 13 / 18; $\xi,\tau\to0$: 20 / 101 / 273; $\xi,\tau\to1$: 12 / 83 / 201;
  $\xi,\tau\to2$: 12 / 49 / 164.

### 7.5 Findings (numerical, for the cases above)

1. **LINE** is an exact solve: one Krylov iteration per Newton solve in every case, as T1 Rem 5.5 states.
2. **TDL** needs 3–9 iterations in total for Mach $\le0.5$, independent of CFL ($0.1$–$256$), Mach
   ($10^{-3}$–$0.5$), $N$ ($1$–$8$), $K$ ($8$–$128$), the flux and the Krylov dimension. It grows with the
   unsteadiness of the linearization state (up to 24 for a 30 % perturbation travelling half a wavelength
   per slab). It degrades for moving sonic points from CFL 16 on and fails at CFL $\ge64$ (Rem 4.7): either
   silently (hundreds of Krylov iterations, converged, no KINSOL flag) or with `KIN_LINSOLV_NO_RECOVERY`.
   Def 9.1 selects LINE for exactly these slabs (§9.1).
3. **BJ, KFD, TDJ** behave alike: fine up to CFL $\approx4$, growing roughly in proportion to the CFL, and
   with Rusanov dissipation at low Mach not convergent at CFL 256. This confirms T1 Rem 5.4 with restarted
   GMRES and KINSOL's tolerances. The cheap element inverses (KFD, TDJ) lose nothing against exact blocks.
4. **pMGx0** is bounded in CFL for upwind fluctuations (3–42 iterations) and improves as CFL grows, but
   is worst around CFL 4–16 for large $N$, costs an extra $Jv$ per iteration, and is not robust with
   Rusanov dissipation at low Mach (hundreds of iterations, or no convergence within the cap).
5. $p$-multigrid with $\tau$-coarsening and truncation restriction are not competitive (Prop 5.3, Rem 5.2).

## 8. Low Mach, relaxation stiffness, non-smooth branches

**Remark 8.1 (low Mach: what the preconditioner sees; numerical).** (i) *Iterations.* With $\Delta t$
set by the material CFL the acoustic CFL is $O(1/M)$; the tables of §7 are indexed by the acoustic CFL,
so "Mach $10^{-3}$, CFL 256" is a material CFL of $0.26$. Slab-wide solves (LINE, TDL) are independent of
it; element-local ones are not, and Rusanov dissipation makes them 2–5 times worse than upwind
dissipation at Mach $10^{-3}$ (BJ, $N=4$, CFL 16: 308 vs 78). (ii) *Scaling.* In dimensional conservative
variables ($\rho_0=10^3$, $c_0=1.5\cdot10^3$) the element block has $\kappa_2=1.7\cdot10^{15}$,
$2.3\cdot10^{12}$, $2.4\cdot10^{10}$, $3.2\cdot10^{8}$ at Mach $1,0.1,10^{-2},10^{-3}$ ($N=3$, CFL 16); with
the diagonal scaling $D=\mathrm{diag}(\rho_0,\rho_0c_0,\rho_0c_0^2)$ (KINSOL `uscale` $=$ `fscale` $=D^{-1}$,
T1 Rem 2.4) it is $890,270,390,380$. This absence of growth as $M\to0$ holds **at fixed acoustic CFL
only**. In the low-Mach regime the step is set by the material CFL, and then the conditioning grows like
$1/M$: at material CFL $0.5$ ($N=3$, $K=8$, scaled) the slab Jacobian has $\kappa_2=1.6\cdot10^2$,
$3.4\cdot10^2$, $2.6\cdot10^3$, $2.6\cdot10^4$, $2.6\cdot10^5$ at $M=1,0.1,10^{-2},10^{-3},10^{-4}$
(independently reproduced in the review of #66 for $M\ge10^{-3}$; in line with the merged
`docs/precond.md`, where the remaining conditioning grows like $1/M^2$ and then $1/M$). The
backward error of block-Thomas without inter-block pivoting is $\le7\cdot10^{-17}$ scaled and
$\le2\cdot10^{-20}$ unscaled in this element-block study; `docs/precond.md` measures a loss of backward
stability without scaling in its SI finite-volume test.

(ii-b) *Stopping test at low Mach with acoustic residual scaling (measured; superseded by D17).* KINSOL's default test
$\lVert\texttt{fscale}\,F\rVert_\infty\le\texttt{fnormtol}=6.06\cdot10^{-6}$ with
$\texttt{fscale}=\texttt{uscale}=D^{-1}$ admits the solution error $\delta q=J^{-1}D^{-1}r$,
$\lVert r\rVert_\infty\le\texttt{fnormtol}$. At material CFL $0.5$ ($N=3$, $K=8$; pressure in units of
$\rho_0c_0^2$ at the CGL nodes, maximum over the slab):

| Mach | $\delta p$, random-sign $r$ | $\delta p$, worst $r$ | $/\rho_0u_0^2$: random | worst | $\delta u/u_0$, worst $r$ |
|---|---|---|---|---|---|
| 1 | $4.1\cdot10^{-5}$ | $1.6\cdot10^{-4}$ | $4\cdot10^{-5}$ | $2\cdot10^{-4}$ | $1.6\cdot10^{-4}$ |
| 0.1 | $7.4\cdot10^{-6}$ | $6.5\cdot10^{-5}$ | $7\cdot10^{-4}$ | $7\cdot10^{-3}$ | $6.2\cdot10^{-4}$ |
| $10^{-2}$ | $1.2\cdot10^{-6}$ | $6.4\cdot10^{-6}$ | 1.2 % | 6 % | $6.9\cdot10^{-4}$ |
| $10^{-3}$ | $1.8\cdot10^{-7}$ | $7.9\cdot10^{-7}$ | 18 % | 79 % | $8.6\cdot10^{-4}$ |
| $10^{-4}$ | $1.5\cdot10^{-8}$ | $8.1\cdot10^{-8}$ | 150 % | 810 % | $9.0\cdot10^{-4}$ |

The velocity error stays below $10^{-3}$ relative, but with acoustic scaling and the default `fnormtol`
the dynamic pressure $\rho_0u_0^2$ is not resolved at $M\lesssim10^{-3}$, the range of loop flows and
natural circulation in the target plant. The independent review of #66 found the same picture with
smaller worst-case values (20 % and 190 % at $M=10^{-3}$, $10^{-4}$; different state). This is a property
of the scaling and the stopping test, not of the preconditioner. PLAN.md D17 (ADR 0017) has since fixed
the scaling: acoustic magnitudes are kept for `u_scale`, but `f_scale` comes from the residual magnitude of
the slab (canonical predictor and round-off bound), which ADR 0017 reports to certify the dynamic pressure
down to $M\approx10^{-4}$. The table above documents why the acoustic residual scaling was rejected; T7
makes no scaling recommendation of its own (§9.1 item 8).

(iii) *Characteristic decomposition.* The eigenvector matrix of the frozen flux Jacobian has $\kappa_2(R)=7\cdot10^3$–$8\cdot10^6$ in dimensional variables and
$2.9$–$5.0$ after the same scaling, so KFD must be applied in scaled variables. (iv) *Accuracy*
at low Mach is a property of the fluctuation (Guillard & Viozat 1999; Rieper 2011, as implemented in
L1-A), not of the preconditioner; the Rieper-fixed dissipation is closer to the upwind than to the Rusanov
rows of §7.

**Remark 8.2 (stiff relaxation; numerical).** Model for D5: two ideal-gas Euler phases ($m=6$, density
ratio 5, Mach 0.05 and 0.2) with linear velocity and energy exchange of rate $\kappa$, Rusanov
fluctuations, $N=3$, $K=16$, $\phi=0.25$ (`t7_relaxation.py`). Total Krylov iterations,
cells BJ / KFD / TDJ / pMGx0 / TDL / LINE:

| $\kappa\Delta t$ | CFL 1 | CFL 64 |
|---|---|---|
| 0 | 24/24/24/23/6/1 | 497/498/494/255/7/1 |
| 1 | 24/27/25/23/6/1 | 482/490/483/329/7/1 |
| $10^2$ | 24/211/25/24/6/1 | 478/NR/478/472/7/1 |
| $10^4$ | 24/785/25/24/6/1 | 760/NR/768/501/8/1 |
| $10^6$ | 24/1034/25/24/6/1 | 744/NR/744/503/8/1 |

The source Jacobian does not commute with the flux Jacobian, so the characteristic Kronecker form cannot
contain it and KFD fails once $\kappa\Delta t\gg1$. TDJ contains the $\tau$-mean source in $\bar G$ and
matches BJ. TDL and LINE do not see the stiffness at all. Caveat: the model source is linear with constant
coefficients; real relaxation rates depend on the state and may vary strongly in $\tau$ within a slab
(e.g. $\alpha$-scaled rates near a vanishing phase, D6), which is the same limitation as Rem 4.7 and
has not been tested.

**Remark 8.3 (non-smooth branches, C10).** The residual is piecewise smooth ($\lvert\cdot\rvert$, max,
min, Harten fix, limiter and regime switches). On each smooth piece Prop 2.1 holds with the pointwise
derivative of the active piece; this is an element of the B-subdifferential, and Newton's method with any
such element converges locally superlinearly for semismooth residuals (Qi & Sun 1993; generalized
Jacobian: Clarke 1990). `t7_lowmach_nonsmooth.py`, Burgers with $s=\max(\lvert u_L\rvert,\lvert u_R\rvert)$,
sign-changing data:

* active-branch derivative: residual $0.22,\ 8\cdot10^{-2},\ 3\cdot10^{-3},\ 2.5\cdot10^{-6},\ 9\cdot10^{-13}$;
* dissipation matrix frozen (the term $(\partial\Theta/\partial q)[q]$ dropped): linear convergence,
  contraction $0.006$–$0.03$ per step, 9 steps instead of 5. The dropped term is proportional to the
  interface jump, $O(h^{N+1})$ for resolved solutions and $O(1)$ at shocks;
* a centred difference across the kink $\lvert u_L\rvert=\lvert u_R\rvert$ returns $0.25$, the mean of the
  one-sided derivatives $0.5$ and $0$: an element of Clarke's convex hull that is the derivative of
  neither branch.

For preconditioning the consequence is: all preconditioners of this chapter are built from the same
pointwise Jacobians as the tangent, on the branch selected at the current iterate, so preconditioner and
operator are consistent; the choice between "active-branch" and "frozen" derivative affects the Newton
convergence rate, not the linear iteration counts of §7.

## 9. Recommendation and interfaces

L1-E (#60) has merged the exact network preconditioner of this chapter's LINE level (`docs/precond.md`,
`include/stdg/precond/`): `BlockLine` with `LowRank` couplings, `NetworkSolver` (Schur complement on the
border), `JacobianReuse`/`ReuseMode`, and `NetworkPreconditioner`, installed through the KINSOL wrapper's
`prec_setup_shifted`/`prec_solve`. This section states T7's results as changes to that API.
`dg::BlockTridiagonal` is not changed.

### 9.1 L1-E (single-phase Euler on pipe networks)

1. **Default: LINE.** The merged exact line/network solve stays the default preconditioner of every slab.
   It is the only preconditioner here that is exact for every state: one Krylov iteration per Newton step
   in every case of §7 and Rem 8.2.

2. **TDL as an opt-in level, selected a priori per pipe line.**

   **Definition 9.1 (TDL admissibility).** Let $u$ be the iterate at which a setup reassembles. Element $i$
   *passes* if, for every characteristic speed $\lambda_f$ (Euler: $u-c$, $u$, $u+c$) and every spatial
   node $\xi_j$ of the element (its CGL nodes, the face nodes $\xi=\pm1$ included), the values
   $\lambda_f(u(\tau_k,\xi_j))$ at the element's CGL $\tau$-nodes (the nodes at which $G_i(\tau_k)$ is
   evaluated: the padded nodes when padding is on) are not of both strict signs, i.e. there are no $k,l$
   with $\lambda_f(\tau_k)<0<\lambda_f(\tau_l)$. If a speed is not real at some node (non-hyperbolic state,
   §10 item 8), the element does not pass. A pipe line uses TDL for this setup if and only if all its
   elements pass; otherwise it uses LINE.

   The predicate is exact and has no parameter: no Krylov count, residual ratio, age or KINSOL flag enters
   it. It excludes the failure mechanism of Rem 4.7 ($\bar\lambda\approx0$ with $\lambda$ varying in
   $\tau$). It is not a convergence guarantee: for a speed of one sign the relative perturbation is bounded
   by $\max_\tau\lvert\lambda-\bar\lambda\rvert/\lvert\bar\lambda\rvert$, which is large when $\lambda$
   stays of one sign but comes close to zero. In every studied case in which the predicate passes, TDL
   needed 1–24 Krylov iterations in total (§7, Rem 4.7 at Mach $\ne1$ and at Mach 1 with $\phi=0$, §7.4,
   Rem 8.2). The level is chosen per pipe line because the stage decoupling (4.3) is a property of the whole
   line operator. A line split into TDL runs and LINE
   runs, joined through the Schur border of `NetworkSolver` (Prop 3.3), is possible but was not
   implemented or tested. The predicate is conservative: it also sends to LINE slabs in which TDL works
   (Mach 1, $\phi=0.02$, CFL 4: TDL 6, LINE 1).

   *Measured* (`t7_escalation.py`, $K=32$, KINSOL-default emulation; cells: failing elements of 32 /
   selected level / Krylov iterations of the selected preconditioner / TDL alone):

   | Case | CFL 64 | CFL 256 |
   |---|---|---|
   | Mach 1, $\phi=0.25$, upwind, $N=2$ | 21 / LINE / 1 / 62 | 21 / LINE / 1 / 566 |
   | Mach 1, $\phi=0.25$, upwind, $N=4$ | 18 / LINE / 1 / 920 | 18 / LINE / 1 / NR |
   | Mach 1, $\phi=0.25$, upwind, $N=8$ | 18 / LINE / 1 / not run | 18 / LINE / 1 / not run |
   | Mach 1, $\phi=0.25$, Rusanov, $N=2$ | 21 / LINE / 1 / 36 | 21 / LINE / 1 / 405 |
   | Mach 1, $\phi=0.25$, Rusanov, $N=4$ | 18 / LINE / 1 / 487 | 18 / LINE / 1 / NR |
   | Mach 1, $\phi=0.25$, Rusanov, $N=8$ | 18 / LINE / 1 / not run | 18 / LINE / 1 / not run |

   For the whole Rem 4.7 sweep ($N=4$, CFL 4–256): every element passes for $\phi=0$ at every Mach number
   and for every $\phi$ at Mach 0.8, 1.3 and 2.0, so the selected level is TDL with the counts of Rem 4.7.
   At Mach 1 with $\phi=0.02$, $0.05$, $0.25$, 3, 5 and 18 elements fail at every CFL, the line uses LINE
   and takes 1 Krylov iteration. Every element passes in every Mach $\le0.5$ case of §7.2–7.3, so the TDL
   rows there are unchanged. Evaluating the predicate on the $N+1$ unpadded CGL nodes, or adding the face
   mean states used by the upwind dissipation, changes no line's level in these cases.

3. **Where the choice sits relative to KINSOL and the PTC fallback.** The predicate is evaluated inside
   `NetworkPreconditioner::setup` (the `prec_setup_shifted` callback), from the iterate KINSOL passes,
   whenever `JacobianReuse` returns `reassemble`. Hence:
   * KINSOL decides when setups happen (`msbset`, a linear-solver failure), as now.
   * There is no re-solve with a raised level and no reaction to `KIN_LINSOLV_NO_RECOVERY`. That flag
     is also the return of a line-search stall (`docs/solver.md`, cubic test), so it does not identify the
     preconditioner as the cause.
   * A failed solve takes the wrapper's existing path unchanged. With `PtcMode::fallback` the PTC restarts
     from the initial guess (`restart_from_initial_guess = true`, the default). Each pseudo step is a new
     `KINSol` call whose first setup reassembles (`docs/precond.md`, limitation of `across_solves`) and so
     re-evaluates the predicate at the current pseudo-time iterate. With the default restart, the first
     PTC setup sees the same state as the failed solve's first setup and selects the same level. The level
     is a function of the state at the setup only, identical in the line-search phase and under PTC.
   * `refactor` and `reuse` (both only under `ReuseMode::across_solves`, at the first setup of a new
     solve) keep the Jacobian of the previous solve, and with it the level computed when it was assembled.
   * The PTC shift $\mathrm{diag}(M)/\Delta\tau_k$ (under D17 the separate PTC mass vector
     $M=\mathrm{diag}(T/U)$, ADR 0017; before D17 the wrapper used $\mathrm{diag}(\texttt{uscale}/\texttt{fscale})$)
     has the form $I_\tau\otimes s$ when $M$ does not depend on the $\tau$-degree index of an unknown, as
     for vectors defined per component and field. It then adds to
     $\bar{\mathcal G}$, and a new shift costs a refactorization of the $\lceil(N+1)/2\rceil$ complex
     $r$-sized systems, not a reassembly. If $M$ depends on the $\tau$-degree index, the shift does not
     commute with $L_\tau\otimes I$, and the pipe line uses LINE for the PTC steps.

4. **Silent degradation is a diagnostic, not a switch.** `kinLsSolve` accepts `SUNLS_RES_REDUCED` at
   every Newton step, so a degraded TDL raises no flag. Without the predicate, Mach 1, CFL 64, $N=4$
   converges in 7 Newton steps with 920 Krylov iterations (67, 51, 82, 180, 180, 180, 180 per step) and no
   flag, against LINE's 1. The statistics report, per slab: the level of each pipe line, the number of
   failing elements, and the Krylov iterations per Newton step (KINSOL's `nli`, `ncfl`, `npe` as they are).
   These are reported, never compared with a threshold (D16).

5. **Changes to the merged API** (all in `stdg::precond` unless stated):
   * `LowRank`, `BlockLine`: a complex instantiation (template on the scalar type, real stays the
     default). TDL's stage systems $\theta_kI+\bar{\mathcal G}$ are complex block-tridiagonal with block size
     $r=m(N+1)$ and couplings of rank $\le m$ per stage (Prop 3.1), i.e. `BlockLine(K, r, face_rank = m)`.
     `factorize(shift)` takes the complex diagonal $\theta_k$ (plus the PTC shift, item 3).
     $\lceil(N+1)/2\rceil$ factorizations per line, the conjugate stage reusing the conjugated factors.
   * `NetworkStructure`/`NetworkMatrix`: a second block set of the same layout with $b$ replaced by $r$,
     holding the $\tau$-mean spatial blocks $\bar G_i$ and the $\tau$-mean face couplings. It is filled by
     an optional second assembler callback next to `Assemble`. A third callback returns the Def 9.1 result
     per element (or the characteristic speeds at the nodes, from which the preconditioner evaluates it).
   * `NetworkSolver`: unchanged algorithm. For a TDL line, the pipe-block inverse used in the Schur
     complement $S=A_{BB}-R\,T^{-1}C$ is the TDL solve (real in, real out, after the stage back-transform),
     so the border keeps its size and $S$ stays real. The per-stage decoupling of the border itself
     (junction and volume rows also frozen in $\tau$, Schur size $m\,n_J$ per stage) follows from Prop 4.5
     but was **not tested**.
   * `NetworkPreconditionerOptions`: one new option, the level policy `{line (default), tdl_where_admissible}`.
     No other option and no threshold. `NetworkPreconditionerStats`: the diagnostics of item 4.
   * `JacobianReuse`, `ReuseMode`, `SetupAction`: unchanged. The level is stored with the assembled
     Jacobian (item 3).
   * `prec_setup_shifted`: unchanged interface; shift handling as in item 3.
   * `stdg::cheb`: $L_\tau$ with its eigendecomposition and complex Schur form per $N$ (computed once), and
     the Clenshaw–Curtis mean weights at the padded nodes. These are internal operators (D15).
   * `dg::BlockTridiagonal`: not changed.

6. **Diagonalization or Schur form inside TDL.** Use the diagonalization of $L_\tau$: its error in TDL
   grows like $\kappa(S)u$ ($4\cdot10^{-9}$ at $N=16$, Rem 4.3), and it needs half the apply work of the
   Schur sweep. The Schur form is required only for KFD at $N\ge9$. For $N=1$ use LINE (blocks are small and
   TDL has no cost advantage).

7. **Before TDL is more than opt-in**, L1-E repeats the Mach/CFL table (§7.2 and the Rem 4.7 rows) in C++
   with the real nonlinear iteration (§10 item 1).

8. **Scaling: PLAN.md D17 (ADR 0017).** T7 makes no scaling recommendation; D17 decides it (SI unknowns,
   `u_scale = 1/U` from slab-start magnitudes, `f_scale = 1/S` from the residual magnitude and its round-off
   bound, internal equilibration of the preconditioner with $(T,U)$, PTC mass $\mathrm{diag}(T/U)$). For this
   chapter only two facts matter. (a) A diagonal equilibration $DJD^{-1}$ with $D$ constant in $\tau$
   commutes with the $\tau$-mean, so $P_{\rm TD}(DJD^{-1})=D\,P_{\rm TD}(J)\,D^{-1}$, and LINE is exact for any
   scaling; D17's per-component-and-field vectors are of that form, so TDL, LINE and Def 9.1 (which uses
   signs of speeds only) are unaffected, and the scaling enters the Krylov counts only through the norms.
   (b) The measurements of Rem 8.1 that informed the decision:
   * at fixed material CFL the condition number of the scaled slab Jacobian grows like $1/M$
     ($1.6\cdot10^2$ at $M=1$ to $2.6\cdot10^5$ at $M=10^{-4}$); the absence of growth holds only at fixed
     acoustic CFL;
   * with acoustic $\texttt{fscale}=\texttt{uscale}=\mathrm{diag}(\rho_0,\rho_0c_0,\rho_0c_0^2)^{-1}$ and the
     default `fnormtol`, the admitted pressure error reaches 18 % (random-sign residual) to 79 % (worst case)
     of the dynamic pressure at $M=10^{-3}$ and exceeds it at $M=10^{-4}$, while the velocity error stays
     below $10^{-3}$ relative. D17 replaces the acoustic `f_scale` for this reason.

9. **Do not pursue** for L1-E: $p$-multigrid (needs a smoother of block-Jacobi cost, one extra $Jv$ per
   iteration, not Mach-robust with Rusanov dissipation, and in 1D the line solve is already $O(K)$); KFD as
   a stand-alone preconditioner (element-local; excluded by Rem 8.2 for L3/L4). Block-Jacobi stays as the
   L0 baseline.

### 9.2 L3/L4 (relaxation stiffness, $m=5n$–$13$)

TDL and LINE are unaffected by $\kappa\Delta t$ up to $10^6$ in the model problem; the characteristic
Kronecker form is not usable. The cost argument for TDL becomes stronger with $m$: for $m=13$, $N=4$ the
exact low-rank line solve costs $\approx5\cdot10^7$ flops per element and setup, TDL $\approx5\cdot10^6$.
Three risks are specific to L3/L4. Two are unmeasured: state-dependent rates varying in $\tau$ (Rem 8.2),
and non-hyperbolic states of the Dalton-force model (T2), for which the real characteristic
decomposition used by KFD does not exist (TDL and LINE make no use of eigenvectors of $A$; Def 9.1 sends
such elements to LINE). The third is the failure mode of Rem 4.7 itself: critical flow at breaks (T6,
D10 LOCA) is a sonic point that forms and moves, and the mixture sound speeds of two-phase flow make sign
changes of $u-c$ more frequent than in the single-phase study. Def 9.1 then selects LINE, so the cost
advantage of TDL applies only to the lines without such elements. Heat structures and kinetics (D8, D9)
are time-DG ODE rows with the same $L_\tau$ and fit Prop 4.5 / Prop 3.3 without change.

### 9.3 Interface implications outside `stdg::precond`

* **Component interface** (`SlabComponent`, `docs/dg.md` §3): add an optional
  `stage_jacobian(u, self, ...)` that delivers, per element, the $\tau$-mean spatial block $\bar G_i$
  ($r\times r$) and the $\tau$-mean face Jacobians $\partial D^\mp/\partial q_{L,R}$ ($m\times m$ each), and
  the characteristic speeds at the nodes for Def 9.1. The liftings and traces are supplied by `stdg::cheb`.
  The physics kernels of L1-A already provide `flux_jacobian`, `nonconservative_jacobian` and
  `fluctuation_jacobian` pointwise; the slab driver (L1-B) applies $\mathsf B_D\,\mathrm{diag}\,E$ and the
  mean weights. The $b\times b$ blocks are needed only for the LINE level.
* **Statistics**: the level per pipe line and slab, the failing-element count, KINSOL's `nli`, `ncfl`,
  `npe` counters as they are (§9.1 item 4).

## 10. Open questions and limits

1. All iteration counts are for *linearized* slabs with a prescribed smooth state and KINSOL's rules
   emulated in Python; the real nonlinear iteration (line search, lagged setups over 10 Newton steps,
   limiter switching) is not covered. L1-E must repeat the Mach/CFL table in C++.
2. TDL with a lagged Jacobian: lagging and $\tau$-freezing are both perturbations of the same kind;
   their combined effect was not measured.
3. Moving sonic points and flow reversal at large CFL (Rem 4.7): handled a priori by Def 9.1 (LINE for
   the affected pipe line), not by KINSOL's failure flags. Flow reversal itself was not tested. Cheaper
   remedies (TDL on a split slab, TDL and LINE runs within one line joined through the Schur border) were
   not studied.
4. Shocks, limiters and the D6 subcell fallback: not studied.
5. Boundary conditions other than fixed ghost states, and real junction closures (T6): only the algebraic
   structure was tested.
6. Simplicity of the eigenvalues of $L_\tau$: proved for all $N$ (Prop 4.2); the identity
   $\mathrm{spec}(L_\tau)=\{z/2:Q_{N+1}(z)=0\}$ relies on the normality of the Padé table of $e^z$, cited but
   not looked up, and confirmed numerically for $N\le16$.
7. No wall-clock timings; §6 is a flop model.
8. Non-hyperbolic states (T2 Dalton force): $\mathcal G$ may have eigenvalues with either sign of real
   part; invertibility of the shifted systems $\theta_kI+\bar{\mathcal G}$ is then not guaranteed by
   Prop 4.5 beyond "nonsingular iff $J_{\rm TD}$ is", and nonsingularity of the true Jacobian does not
   imply it. Def 9.1 sends elements with non-real speeds to LINE; a zero or non-finite pivot of a stage
   factorization is an exactly invalid quantity and fails the setup (D16).

## 11. References

All bibliographic data below were checked against Crossref (DOI given) on 2026-12-16 unless marked.

* R. H. Bartels, G. W. Stewart, Algorithm 432: Solution of the matrix equation $AX+XB=C$, Comm. ACM 15 (1972) 820–826. doi:10.1145/361573.361582
* T. A. Bickart, An efficient solution process for implicit Runge–Kutta methods, SIAM J. Numer. Anal. 14 (1977) 1022–1027. doi:10.1137/0714069
* J. C. Butcher, On the implementation of implicit Runge–Kutta methods, BIT 16 (1976) 237–240. doi:10.1007/BF01932265
* F. H. Clarke, Optimization and Nonsmooth Analysis, SIAM Classics in Applied Mathematics, 1990. doi:10.1137/1.9781611971309
* L. T. Diosady, S. M. Murman, Tensor-product preconditioners for higher-order space–time discontinuous Galerkin methods, J. Comput. Phys. 330 (2017) 296–318. doi:10.1016/j.jcp.2016.11.022
* S. C. Eisenstat, H. F. Walker, Choosing the forcing terms in an inexact Newton method, SIAM J. Sci. Comput. 17 (1996) 16–32. doi:10.1137/0917003
* K. J. Fidkowski, T. A. Oliver, J. Lu, D. L. Darmofal, $p$-Multigrid solution of high-order discontinuous Galerkin discretizations of the compressible Navier–Stokes equations, J. Comput. Phys. 207 (2005) 92–113. doi:10.1016/j.jcp.2005.01.005
* H. Guillard, C. Viozat, On the behaviour of upwind schemes in the low Mach number limit, Comput. Fluids 28 (1999) 63–86. doi:10.1016/S0045-7930(98)00017-6
* A. C. Hindmarsh, P. N. Brown, K. E. Grant, S. L. Lee, et al., SUNDIALS: suite of nonlinear and differential/algebraic equation solvers, ACM Trans. Math. Softw. 31 (2005) 363–396. doi:10.1145/1089014.1089020 (KINSOL constants were read from the source pinned in this repository's build, not from the paper.)
* L. O. Jay, T. Braconnier, A parallelizable preconditioner for the iterative solution of implicit Runge–Kutta-type methods, J. Comput. Appl. Math. 111 (1999) 63–76. doi:10.1016/S0377-0427(99)00132-6
* R. E. Lynch, J. R. Rice, D. H. Thomas, Direct solution of partial difference equations by tensor product methods, Numer. Math. 6 (1964) 185–199. doi:10.1007/BF01386067
* Y. Maday, E. M. Rønquist, Parallelization in time through tensor-product space–time solvers, C. R. Math. 346 (2008) 113–118. doi:10.1016/j.crma.2007.09.012
* W. Pazner, P.-O. Persson, Approximate tensor-product preconditioners for very high order discontinuous Galerkin methods, J. Comput. Phys. 354 (2018) 344–369. doi:10.1016/j.jcp.2017.10.030
* P.-O. Persson, J. Peraire, Newton-GMRES preconditioning for discontinuous Galerkin discretizations of the Navier–Stokes equations, SIAM J. Sci. Comput. 30 (2008) 2709–2733. doi:10.1137/070692108
* L. Qi, J. Sun, A nonsmooth version of Newton's method, Math. Program. 58 (1993) 353–367. doi:10.1007/BF01581275
* F. Rieper, A low-Mach number fix for Roe's approximate Riemann solver, J. Comput. Phys. 230 (2011) 5263–5287. doi:10.1016/j.jcp.2011.03.025
* E. M. Rønquist, A. T. Patera, Spectral element multigrid. I. Formulation and numerical results, J. Sci. Comput. 2 (1987) 389–406. doi:10.1007/BF01061297
* E. B. Saff, R. S. Varga, On the zeros and poles of Padé approximants to $e^z$, Numer. Math. 25 (1975) 1–14. doi:10.1007/BF01419524 (bibliographic data checked on Crossref on 2026-12-16; content not read)
* Y. Saad, M. H. Schultz, GMRES: a generalized minimal residual algorithm for solving nonsymmetric linear systems, SIAM J. Sci. Stat. Comput. 7 (1986) 856–869. doi:10.1137/0907058
* B. S. Southworth, O. Krzysik, W. Pazner, H. De Sterck, Fast solution of fully implicit Runge–Kutta and discontinuous Galerkin in time for numerical PDEs, Part I: the linear setting, SIAM J. Sci. Comput. 44 (2022) A416–A443. doi:10.1137/21M1389742
* L. N. Trefethen, M. Embree, Spectra and Pseudospectra, Princeton University Press, 2005. doi:10.1515/9780691213101 (background for Rem 4.3)

The contents of the cited papers were not re-read for this chapter; they are cited for the named
construction only (Sylvester solve, tensor-product solve, IRK stage transformation, tensor-product and
$p$-multigrid preconditioners for DG, forcing terms, semismooth Newton), and no numerical result of this
chapter is taken from them.

## 12. Check scripts

Run from `docs/theory/checks/` with NumPy, mpmath (SciPy optional: Schur-form rows of `t7_ltau.py`);
`OMP_NUM_THREADS=1 python t7_run_all.py` takes about five minutes.

| Script | Content | Result |
|---|---|---|
| `t7_common.py` | operators (1.1), nonlinear residual, exact block Jacobian (2.1)–(2.3), tangent, KINSOL-default emulation, preconditioners | — |
| `t7_tangent.py` | Prop 2.1, Rem 2.2, Prop 2.3, Prop 2.4 | 36/36 |
| `t7_rank_line.py` | Prop 3.1–3.3, cost model §6 | 16/16 |
| `t7_ltau.py` | Prop 4.1, 4.2 (incl. exact Kummer check), Rem 4.3 (incl. TDL vs KFD accuracy), Prop 4.4, 4.5 | 53/53 |
| `t7_pmg.py` | Prop 5.1, Rem 5.2, Prop 5.3 | 13/13 |
| `t7_precond_scalar.py` | §7.1 on a reduced grid; structural assertions | 6/6 |
| `t7_precond_euler.py` | §7.2–7.3 on a reduced grid; structural assertions | 8/8 |
| `t7_relaxation.py` | Rem 8.2 | 4/4 |
| `t7_lowmach_nonsmooth.py` | Rem 8.1 (incl. material CFL and stopping-test resolution), Rem 8.3 | 7/7 |
| `t7_escalation.py` | Def 9.1: predicate, selected level, B1 cases (Mach 1, CFL 64/256); output in `t7_output/escalation.txt` | 7/7 |
| `t7_study.py {scalar,euler} --full`, `t7_study.py extra` | full tables of §7 (about 20 minutes); output stored in `t7_output/` | tables |

The assertions of the two `t7_precond_*` scripts are relations between measured counts (e.g. LINE takes
one iteration; TDL takes fewer iterations than BJ at CFL $\ge16$), not tuned thresholds (D16).
