# T3 — Chebyshev surrogates of IAPWS-IF97: thermodynamic consistency, metastable extension, error propagation, Jacobians

Status: draft for review. Needed by L2 (`PLAN.md` D4, §3b). Reference IF97 implementation: PR #25 (issue #12), merged.
Check scripts: `docs/theory/checks/t3_*.py` (§13). All numbers quoted as "measured" are printed by those scripts.

Labels: **Definition**, **Proposition** (proved here), **Proposition (cited)**, **Conjecture**, **Remark**.
A claim tagged *[to verify]* is recalled from the literature but has not been checked against the source by the author of this chapter.

## 0. Summary of results

1. **Which function must be concave.** Thermodynamic stability is concavity of $s$ in $(v,e)$, equivalently of $\rho s$ in $(\rho,\rho e)$ (the two Hessians are congruent, P3.3). It is *not* concavity of $s(\rho,e)$: the ideal gas has $s_{\rho\rho}=R/\rho^2>0$. Stability implies $c^2>0$; the converse is false (R3.5). Baer–Nunziato hyperbolicity needs only $c_k^2>0$, $T_k>0$.
2. **Gibbs-form equations cannot have a spinodal (P2.1).** Regions 1, 2 and the metastable-vapour equation are $g(p,T)$. Their continuation beyond saturation never reaches $(\partial p/\partial v)_T=0$; it ends at a *fold* $c_v\to0^+$ where $c\to+\infty$. Measured: region 1 keeps $c\ge 477$ m/s and $\kappa_T>0$ down to its fold at $-392$ MPa (300 K) … $+6.2$ MPa (623.15 K), far beyond the liquid spinodal of IAPWS-95. Only region 3 (Helmholtz) has van der Waals loops.
3. **"Metastable extension" therefore means three different things** (§2.6): polynomial continuation with a validated window (region 1), a separate supplementary equation that does not join the basic equation continuously (region 2), and a genuine loop (region 3).
4. **Derivative errors.** For a degree-$N$ Chebyshev interpolant, the $m$-th derivative error is bounded by the coefficient tail weighted with $T_k^{(m)}(1)\sim k^{2m}/(2m-1)!!$ (P6.2, P6.3); nodal noise $\delta$ is amplified by at most $\Lambda_N T_N^{(m)}(1)(2/\Delta)^m$ (P6.4), which creates an optimal patch width (R6.6).
5. **Saturation.** The Gibbs-relaxation equilibrium of two phase surrogates is the Maxwell line of the two potentials. Its shift depends, to first order, only on the *potential* errors, not on derivative errors (P7.3): $\delta T_{sat}=-T^2(\delta s_v-\delta s_l)/h_{fg}$ for (A), $T(\delta f_v-\delta f_l)/h_{fg}$ for (B). IF97 itself is consistent only to 11.5 J/kg in $g$ (3.5 mK); the surrogate target is one tenth of that.
6. **Continuity.** Independent patches make the residual discontinuous and Newton stagnates at the jump (R9.1). A partition-of-unity blend of *potentials* is thermodynamically consistent and as smooth as its weight (P9.2); blending two *mismatched IF97 equations* costs $5.77\,|\Delta\psi|/L^2$ in second derivatives and needs wide bands (R9.4).
7. **Prototype** (one patch per phase, §11.4): both candidates converge spectrally; $N=20$ gives $|\delta T|<0.1$ mK, $|\delta p|<1.3\times10^{-7}\rho c^2$, $|\delta c^2|/c^2<5\times10^{-5}$, $|\delta g|<0.13$ J/kg. On the liquid band (A) is 4–9 times more accurate than (B) at equal $N$; on the vapour patch they are equal. (B) needs 2–4 inner iterations and a safeguard outside the patch.
8. **Recommendation** (§14): implement both behind one interface as planned; expected outcome (A) for the solver, with (B)/Helmholtz retained for region 3 and as fitting intermediate.

## 1. What phase-wise Baer–Nunziato thermodynamics requires

In the model of `PLAN.md` §2 each phase $k$ carries its own $(\rho_k,e_k)$ with $e_k=E_k-u_k^2/2$, and its own pressure, temperature and Gibbs energy. Phases are not in equilibrium; relaxation (D5) drives $p_k$, $T_k$, $g_k$ together at finite rates. Consequences for the water and steam EOS:

* (R1) **Complete EOS per phase**: $p,T,s,g,c$ as functions of $(\rho,e)$ from one potential, so that the entropy inequality of T2 holds for the discrete closures (Gibbs relation $de=T\,ds+p\rho^{-2}d\rho$ exact).
* (R2) **Validity off saturation**: superheated liquid and subcooled vapour occur whenever relaxation is not instantaneous. The domain of each phase EOS must contain a neighbourhood of the saturation line on the metastable side, whose required depth is set by the slowest relaxation the closures allow.
* (R3) **Hyperbolicity**: $c_k^2>0$ and $T_k>0$ on the whole admissible domain, with a margin that survives the fit error.
* (R4) **Smoothness**: the slab residual is solved by Newton–Krylov (D2); it must be at least $C^1$ in the unknowns with Lipschitz Jacobian (§9).
* (R5) **Defined behaviour outside the table**: Newton iterates leave the admissible set; the EOS must return finite, smooth values there and say so (§10).
* (R6) **Cost**: evaluation at every collocation node of every nonlinear residual evaluation (§12.3).

IF97 in its native form fails (R4) at region boundaries and at the switch between basic and metastable equations, and needs iterative inversion from $(\rho,e)$. This is the reason for surrogates in $(\rho,e)$ or $(\rho,T)$.

Notation: $v=1/\rho$; $e$ specific internal energy; $s$ specific entropy; $f=e-Ts$; $g=e+pv-Ts$; $c_v=(\partial e/\partial T)_v$; $\kappa_T=-v^{-1}(\partial v/\partial p)_T$; $\alpha_v=v^{-1}(\partial v/\partial T)_p$; $\Gamma=v(\partial p/\partial e)_v$ (Grüneisen); $c^2=(\partial p/\partial\rho)_s$. Subscripts on $s$, $f$, $g$ denote partial derivatives in the stated variables. $R=461.526$ J/(kg K) is the IF97 gas constant.

## 2. IAPWS-IF97: what is valid where, and what happens beyond saturation

### 2.1 Regions (Proposition (cited): IAPWS R7-97(2012))

| Region | Form | Stated range | Role here |
|---|---|---|---|
| 1 | $g(p,T)$, polynomial in $(7.1-\pi)$, $(\tau-1.222)$, 34 terms | $273.15\le T\le623.15$ K, $p_{sat}(T)\le p\le100$ MPa | liquid phase |
| 2 | $g(p,T)=RT(\ln\pi+\gamma^o(\tau)+\gamma^r(\pi,\tau))$, 43 residual terms (eq. 15) | $273.15$–$1073.15$ K, $0<p\le p_{sat}$ or $p\le p_{B23}$, $\le100$ MPa | vapour phase, stable |
| 2-meta | same form, 13 residual terms (eq. 18) | from the saturated-vapour line to the 5 % equilibrium-moisture line, $p\le10$ MPa | vapour phase, subcooled |
| 3 | $f(\rho,T)$, 40 terms | $623.15$ K $\le T\le T_{B23}(p)$, $p\le100$ MPa | near-critical liquid and vapour |
| 4 | $p_{sat}(T)$, $T_{sat}(p)$ | $273.15$–$647.096$ K | not used by the solver (§7) |
| 5 | $g(p,T)$ | $1073.15$–$2273.15$ K, $\le50$ MPa | out of scope for v1 |

The release states that the region-1 equation "yields reasonable values" for the superheated liquid close to the saturated-liquid line, that eq. 15 does so for subcooled vapour only above 10 MPa, and that region 3 does so for metastable states close to the saturation lines *[wording to verify against the release; the quantitative content used below is measured, not quoted]*. The release gives no quantitative limit for regions 1 and 3.

The evaluator used for all measurements is verified in `t3_if97_evaluator.py` (release verification values reproduced to $3.2\times10^{-9}$; agreement with the `iapws` package 1.5.5 to $2\times10^{-14}$). **Pitfall, asserted by that script:** the package's region functions silently replace $p<0$ by the triple-point pressure, so they cannot be used for tension states; `t3_common.py` implements the equations without clamping.

### 2.2 Structural fact about Gibbs-form equations

**Proposition P2.1 (no spinodal in a Gibbs potential; fold instead).** Let $g\in C^2$ on an open set of the $(p,T)$ plane with $v=g_p>0$, $T>0$. Then

1. $(\partial p/\partial v)_T=1/g_{pp}$ wherever $g_{pp}\ne0$; it cannot vanish at a point where $g_{pp}$ is finite. The equation has no mechanical spinodal.
2. $\det\dfrac{\partial(v,e)}{\partial(p,T)}=-T\,(g_{pp}g_{TT}-g_{pT}^2)=-v\,\kappa_T\,c_v$.
3. $c^2=\dfrac{-v^2g_{TT}}{g_{pp}g_{TT}-g_{pT}^2}=\dfrac{v\,c_p}{c_v\,\kappa_T}$.
4. Along any continuous path that starts in the stable set $\{g_{pp}<0,\ g_{TT}<0,\ D>0\}$, $D:=g_{pp}g_{TT}-g_{pT}^2$, the first point where stability is lost has $D=0$. If $g_{pp}<0$ and $g_{TT}<0$ there, then $c_v\to0^+$ and $c^2\to+\infty$ on approach, and the map $(p,T)\mapsto(\rho,e)$ folds.

*Proof.* (1) $v=g_p$ gives $(\partial v/\partial p)_T=g_{pp}$. (2) $e=g-Tg_T-pg_p$, so $v_p=g_{pp}$, $v_T=g_{pT}$, $e_p=-Tg_{pT}-pg_{pp}$, $e_T=-Tg_{TT}-pg_{pT}$ and the determinant is $-T D$; with $\kappa_T=-g_{pp}/v$, $c_p=-Tg_{TT}$, $c_v=c_p-Tv\alpha_v^2/\kappa_T=-TD/g_{pp}$ this equals $-v\kappa_Tc_v$. (3) $(\partial v/\partial p)_s=g_{pp}-g_{pT}^2/g_{TT}=D/g_{TT}$ and $c^2=-v^2/(\partial v/\partial p)_s$. (4) If $g_{pp}=0$ or $g_{TT}=0$ at a point then $D=-g_{pT}^2\le0$ there, so by continuity $D$ has vanished no later than $g_{pp}$ or $g_{TT}$. With $g_{pp},g_{TT}<0$ and $D\to0^+$, (2) and (3) give the claim. $\square$ (Identities: `t3_identities.py`, P2.1.)

**Remark R2.2.** The failure mode is the opposite of the physical one. At a physical adiabatic spinodal $c\to0$; at the fold of a Gibbs polynomial $c\to\infty$. A solver that runs into the fold sees wave speeds diverge (conditioning collapses) rather than a loss of hyperbolicity. The reference implementation returns finite but meaningless numbers beyond it, so its `validity` flag must be checked when generating fitting data.

### 2.3 Region 1 continued into the superheated liquid (measured, `t3_metastable_limits.py`)

| $T$ [K] | $p_{sat}$ [MPa] | fold $c_v=0$ at $p$ [MPa] | min $c$ on the isotherm [m/s] | IAPWS-95 liquid spinodal [MPa] | $p_{IF97}-p_{95}(\rho,T)$ at 50 % / 75 % / 100 % of the way [MPa] |
|---|---|---|---|---|---|
| 300 | 0.0035 | −392.2 | 734 | −165.9 | −1.00 / −2.79 / −8.87 |
| 400 | 0.246 | −178.1 | 695 | −142.8 | +0.04 / −0.02 / −3.86 |
| 500 | 2.639 | −70.6 | 530 | −60.6 | −0.01 / −0.41 / −9.44 |
| 550 | 6.117 | −34.4 | 487 | −25.4 | −0.10 / −0.01 / −1.30 |
| 600 | 12.344 | −5.4 | 478 | +3.3 | +0.01 / +0.11 / −0.13 |
| 620 | 15.900 | +4.7 | 485 | +12.5 | −0.01 / −0.07 / −0.28 |

On every isotherm $\kappa_T>0$ and $v>0$ up to the fold, and $c>10^4$ m/s just before it. At the IAPWS-95 spinodal, where $(\partial p/\partial\rho)_T=0$ for IAPWS-95, region 1 still has $(\partial p/\partial\rho)_T>5\times10^4$ m²/s².

PR #25 reports, for the window "equilibrium quality $\le0.05$ mirrored to the liquid side, and down to −20 MPa for $T\le400$ K", agreement of region 1 with IAPWS-95 within $2\times10^{-4}$ in $v,h,s$ and $0.8$ % in $c_p$, $w$. The table above is consistent with it and adds where the equation stops being meaningful.

**Remark R2.3 (authority of the comparison).** IAPWS-95 is the scientific formulation (Wagner & Pruß 2002). Its own behaviour deep in the metastable regions is an extrapolation; statements here of the form "agrees with IAPWS-95" are statements about two equations, and the spinodal positions are properties of IAPWS-95, not measured properties of water.

### 2.4 Vapour side: eq. 15 and eq. 18 (measured)

Fold positions along isotherms, as supersaturation $S=p/p_{sat}(T)$: eq. 15 at $S=22.5$ (300 K), $7.98$ (350 K), $4.21$ (400 K), $2.81$ (450 K), $1.93$ (500 K), $1.49$ (550 K), $1.30$ (584.15 K), $1.12$ (623.15 K); eq. 18 further out ($>80$, $24.8$, $9.96$, $4.79$, $2.75$, $1.84$, $1.52$, $1.28$).

On the 5 % equilibrium-moisture line (the stated limit of eq. 18) eq. 18 is stable ($c_v,\kappa_T,c^2>0$). There, eq. 15 deviates from eq. 18 by $-5$ % / $-3.6$ % / $-0.6$ % / $-0.5$ % in $v$, by a factor $5.4$ / $2.8$ / $1.32$ / $1.17$ in $c_v$ and by $-16$ % / $-9.6$ % / $-4.3$ % / $-3.1$ % in $c^2$ at $0.1$ / $1$ / $5$ / $10$ MPa (subcooling $48$ / $32$ / $16$ / $8$ K); at $\le0.01$ MPa eq. 15 is meaningless there. PR #25 reports against IAPWS-95: $c_p$ within 2–4 % for 0–5 K subcooling, 30–100 % beyond 15 K.

On the saturation line the two equations do not join: over 273.16–584.15 K, $|\Delta v|/v\le1.4\times10^{-4}$, $|\Delta c_p|/c_p\le0.8$ %, $|\Delta c^2|/c^2\le1.0\times10^{-3}$, $|\Delta g|\le23$ J/kg, $|\Delta s|\le0.082$ J/(kg K), $|\Delta h|\le43$ J/kg.

**Remark R2.4.** Near saturation, caloric properties of subcooled vapour are uncertain at the level of several per cent, and at 15 K subcooling and beyond at the level of tens of per cent, whichever equation is used. $p(\rho,T)$ and $c^2$ are far less affected (per cent level). Consequence for BN: wave speeds are robust; the heat capacity entering temperature relaxation of subcooled vapour is not.

### 2.5 Region 3 (measured)

For $623.15\le T\le646$ K region 3 has a van der Waals loop with two mechanical spinodals (at 623.15 K: vapour side $\rho=161$ kg/m³, $p=17.37$ MPa; liquid side $\rho=503$ kg/m³, $p=13.42$ MPa; $p_{sat}=16.53$ MPa). Its Maxwell construction reproduces region 4 within $2.5\times10^{-5}$. $c^2>0$ and $c_v>0$ across the entire loop (min $c=141$ m/s at 623.15 K): the unstable states are still hyperbolic (R3.5). Region 3 cannot be continued far below 623.15 K: at the IF97 saturated-liquid density its pressure is off by $0.02$ MPa at 600 K, $1.5$ MPa at 580 K and $43$ MPa at 550 K.

Regions 1 and 3 do not join at 623.15 K: $|\Delta v|/v\le3.6\times10^{-5}$ (as in PR #25), $|\Delta c_v|/c_v\le3.8\times10^{-3}$, $|\Delta c^2|/c^2\le5.9\times10^{-3}$, $|\Delta s|\le0.041$ J/(kg K), $|\Delta g|\le4.9$ J/kg. PR #25 reports $1.8\times10^{-4}$ in $v$ across B23 and $8.2\times10^{-5}$ across 2/5.

### 2.6 What "metastable extension" can and cannot mean

**Definition D2.5 (phase domains).** For each phase the surrogate is built on an *admissible domain* $\mathcal D_k$ in the $(\rho,e)$ plane and extended smoothly outside (§10):

* **Liquid.** $\mathcal D_l$ = image of region 1 for $p_{lo}(T)\le p\le p_{hi}$, where $p_{lo}$ is the validated window of §2.3 (superheat with mirrored equilibrium quality $\le0.05$, not below −20 MPa) and $p_{hi}$ is an application limit (25 MPa in the prototype). Inside, region 1 is a faithful stand-in for IAPWS-95 ($\le0.8$ % in $w$). Between $p_{lo}$ and about three quarters of the way to the IAPWS-95 spinodal it is still smooth and plausible ($|\Delta p|\lesssim0.4$ MPa for $T\ge400$ K). Beyond, it is a stiff liquid without a spinodal: usable as a numerical continuation, physically wrong.
* **Vapour.** $\mathcal D_v$ = image of eq. 15 for stable states and for subcooling up to a limit $\Delta T_{sub}^{max}$ (decision D-2, §14; proposal 10 K, about half of the way to the eq. 15 fold at 10 MPa and well inside it at low pressure). Deeper subcooling requires eq. 18, which cannot be attached without a wide blend (R9.4).
* **Region 3.** Needed for liquid above 623.15 K, i.e. for saturated states above 16.53 MPa. Not part of the first surrogate set (decision D-3); to be added as Helmholtz patches blended to region 1 over a temperature band (R9.4).

**Remark R2.6 (is the BN requirement met?).** Partly. (i) Hyperbolicity is met on a far larger set than the physically meaningful one, because of P2.1. (ii) Physical fidelity is established only in the windows above. (iii) No IF97 equation below 623.15 K represents the approach to the spinodal. A BN computation in which the liquid crosses $p_{lo}(T)$ is therefore a statement about the relaxation closure being too slow, and must be flagged, not silently computed (§10). (iv) For subcooled vapour the limiting factor is the caloric uncertainty R2.4, not the surrogate.

## 3. Candidate (A): entropy $s(\rho,e)$ as fundamental relation

**Definition D3.1.** Given $s(\rho,e)\in C^2$ with $s_e>0$, write $\tilde s(v,e)=s(1/v,e)$ and define

$$T=\frac1{s_e},\qquad p=T\,\tilde s_v=-\frac{\rho^2s_\rho}{s_e},\qquad g=e+\frac p\rho-Ts,\qquad c_v=-\frac{s_e^2}{s_{ee}},\qquad \Gamma=vT(\tilde s_{ve}-p\,\tilde s_{ee}).$$

This is the Gibbs relation $ds=T^{-1}de+pT^{-1}dv$ read as a definition (Callen 1985, ch. 2–3).

**Proposition P3.2 (sound speed).** With $w=(1,-p)^{\mathsf T}$ and $H=\mathrm{Hess}_{(v,e)}\tilde s$,

$$c^2=-v^2\Big(\frac{\partial p}{\partial v}\Big)_s=-v^2T\,w^{\mathsf T}Hw=-v^2T\,(\tilde s_{vv}-2p\,\tilde s_{ve}+p^2\tilde s_{ee}),$$

and in the variables actually stored,

$$c^2=\Big(\frac{\partial p}{\partial\rho}\Big)_e+\frac p{\rho^2}\Big(\frac{\partial p}{\partial e}\Big)_\rho=\frac{2p}\rho-\frac{\rho^2}{s_e^3}\big(s_e^2s_{\rho\rho}-2s_es_\rho s_{\rho e}+s_\rho^2s_{ee}\big).$$

*Proof.* On an isentrope $de=-p\,dv$, hence $(\partial/\partial v)_s=\partial_v-p\,\partial_e$. With $p=\tilde s_v/\tilde s_e$ and $T=1/\tilde s_e$: $\partial_vp=T(\tilde s_{vv}-p\,\tilde s_{ve})$ and $\partial_ep=T(\tilde s_{ve}-p\,\tilde s_{ee})$, so $(\partial p/\partial v)_s=T(\tilde s_{vv}-2p\,\tilde s_{ve}+p^2\tilde s_{ee})$. The $(\rho,e)$ form follows from $\partial_v=-\rho^2\partial_\rho$. $\square$ (Exact check: `t3_identities.py`, P3.2, three equivalent forms.)

**Proposition P3.3 (stability, the right Hessian).** Let $\tilde s\in C^2$, $T>0$. Then

1. $\tilde s_{ee}=-\dfrac1{T^2c_v}$ and $\det H=-\dfrac{(\partial p/\partial v)_T}{T^3c_v}=\dfrac1{T^3\,c_v\,v\,\kappa_T}$.
2. $H$ is negative definite iff $0<c_v<\infty$ and $0<\kappa_T<\infty$.
3. $c^2=\dfrac1{\rho\kappa_T}+\dfrac{Tv^2}{c_v}\Big(\dfrac{\partial p}{\partial T}\Big)_v^2$. Hence $H\prec0\Rightarrow c^2>0$.
4. With $m=\rho e$ and $S(\rho,m)=\rho\,\tilde s(1/\rho,m/\rho)$:
   $\mathrm{Hess}_{(\rho,m)}S=\dfrac1\rho B^{\mathsf T}HB$, $B=\begin{pmatrix}-v&0\\\\-e&1\end{pmatrix}$, $\det B=-v\ne0$. The Hessians are congruent, so $\rho s$ is concave in $(\rho,\rho e)$ iff $\tilde s$ is concave in $(v,e)$.
5. $\mathrm{Hess}_{(\rho,e)}s=C^{\mathsf T}HC+\mathrm{diag}\big(2v^3p/T,\,0\big)$, $C=\mathrm{diag}(-v^2,1)$. This is not a congruence: concavity of $s(\rho,e)$ is not the stability condition. For $p>0$ it is sufficient but not necessary.

*Proof.* (1)–(3): express $\tilde s$ through $f(v,T)$ ($s=-f_T$, $e=f-Tf_T$, $p=-f_v$) and transform derivatives with the Jacobian $\partial(v,e)/\partial(v,T)$, whose determinant is $c_v$; (2) is Sylvester's criterion applied to (1); (3) is P3.2 rewritten. (4), (5): chain rule; in (4) the first-derivative terms cancel because $S$ is the restriction to $V=1$ of the degree-one homogeneous extensive entropy. $\square$ (Exact check of all five identities: `t3_identities.py`, P3.3; ideal-gas counterexample to concavity in $(\rho,e)$ ibid.)

**Remark R3.4 (conservative variables with momentum).** Concavity of $\rho s$ in $(\rho,\rho u,\rho E)$ for $T>0$ is equivalent to concavity in $(\rho,\rho e)$; this is the standard statement that $-\rho s$ is a convex mathematical entropy of the Euler equations *[to verify: Godlewski & Raviart 1996; Menikoff & Plohr 1989 discuss the thermodynamic side]*. T2 uses it; nothing here depends on it.

**Remark R3.5 (hyperbolic but unstable).** The converse of P3.3(3) fails: between the isothermal spinodal ($\kappa_T^{-1}=0$) and the adiabatic spinodal ($c^2=0$) one has $\det H<0$ and $c^2>0$. Exact example (`t3_identities.py`): van der Waals with $c_v=4$ in reduced units at $\rho=\rho_c$, $T=0.9T_c$: $(\partial p/\partial\rho)_T=-3/5$, $\det H=-50/243$, $c^2=3$. Region 3 of IF97 behaves the same way across its whole loop (§2.5). For BN this means: hyperbolicity is the weaker requirement and is what the surrogate must guarantee; thermodynamic stability of each phase is what the *entropy-production* argument of T2 uses (concavity enters the sign of relaxation terms), and it fails inside a loop.

**Proposition P3.4 (structural consistency).** For any $s\in C^2$ with $s_e>0$, the quantities of D3.1 satisfy $dg=v\,dp-s\,dT$, $de=T\,ds-p\,dv$ and the Maxwell relations identically. In particular a surrogate $s_N$ of any accuracy defines an exactly consistent (different) fluid.

*Proof.* $de=T\,ds-p\,dv$ is D3.1. Then $dg=de+p\,dv+v\,dp-T\,ds-s\,dT=v\,dp-s\,dT$. Maxwell relations are symmetry of the Hessians. $\square$ (Symbolic: `t3_identities.py` P3.4. Numerical on a deliberately coarse fit, $N=8$, with 0.8 % error in $c^2$: analytic $c^2$ equals the finite-difference isentropic $dp/d\rho$ of the same surrogate to $1.2\times10^{-9}$, `t3_surrogate_fit.py`.)

**Jacobian entries for (A).** From D3.1,

$$T_\rho=-\frac{s_{\rho e}}{s_e^2},\quad T_e=-\frac{s_{ee}}{s_e^2},\quad p_\rho=-\frac{2\rho s_\rho}{s_e}-\frac{\rho^2s_{\rho\rho}}{s_e}+\frac{\rho^2s_\rho s_{\rho e}}{s_e^2},\quad p_e=-\frac{\rho^2s_{\rho e}}{s_e}+\frac{\rho^2s_\rho s_{ee}}{s_e^2},$$

$$g_\rho=\frac{p_\rho}\rho-s\,T_\rho,\qquad g_e=\frac{p_e}\rho-s\,T_e,\qquad c^2=p_\rho+\frac{p\,p_e}{\rho^2}.$$

Derivatives of $c^2$ (needed only if a wave speed appears in the residual, §9) require the 3-jet of $s$.

## 4. Candidate (B): Helmholtz energy $f(\rho,T)$ with inner Newton

**Definition D4.1.** Given $f(\rho,T)\in C^2$:

$$p=\rho^2f_\rho,\quad s=-f_T,\quad e=f-Tf_T,\quad c_v=-Tf_{TT},\quad g=f+\rho f_\rho,\quad c^2=2\rho f_\rho+\rho^2f_{\rho\rho}-\frac{\rho^2f_{\rho T}^2}{f_{TT}}=p_\rho\big|_T+\frac{T\,p_T^2}{\rho^2c_v}.$$

The solver's unknowns give $(\rho,e)$; $T$ is defined implicitly by $\phi(T):=e_B(\rho,T)-e=0$, $\phi'=c_v$.

**Proposition P4.2 (implicit-function derivatives).** Where $c_v\ne0$, $T(\rho,e)$ is as smooth as $f_T$ and

$$T_e=\frac1{c_v},\quad T_\rho=-\frac{p-Tp_T}{\rho^2c_v},\quad p_e=\frac{p_T}{c_v},\quad p_\rho\big|_e=p_\rho\big|_T-\frac{p_T\,(p-Tp_T)}{\rho^2c_v},\quad T_{ee}=-\frac{\partial_Tc_v}{c_v^3},$$

$g_\rho|_e=p_\rho|_e/\rho-s\,T_\rho$, $g_e|_\rho=p_e/\rho-s\,T_e$, and $p_\rho|_e+p\,p_e/\rho^2$ equals $c^2$ of D4.1. All quantities coincide with those of (A) applied to the Legendre-related $s(\rho,e)$.

*Proof.* Differentiate $e_B(\rho,T(\rho,e))=e$; $(\partial e_B/\partial\rho)_T=f_\rho-Tf_{\rho T}=(p-Tp_T)/\rho^2$. $\square$ (`t3_identities.py`, P4.2 and "A == B".)

**Proposition P4.3 (inner Newton).** Fix $\rho$ and let $c_v\ge c_{min}>0$, $|\partial_Tc_v|\le L$ on an interval $I\ni T^*$. Then (i) $\phi$ is strictly increasing on $I$, the root is unique; (ii) Newton iterates satisfy $|T_{k+1}-T^*|\le\dfrac{L}{2c_{min}}|T_k-T^*|^2$ as long as they stay in $I$, so they converge quadratically from $|T_0-T^*|<2c_{min}/L$; (iii) Newton safeguarded by bisection on a bracket in $I$ converges from any start in $I$.

*Proof.* (i) $\phi'=c_v>0$. (ii) Taylor: $T_{k+1}-T^*=\phi''(\xi)(T_k-T^*)^2/(2\phi'(T_k))$. (iii) standard. $\square$

Measured (`t3_surrogate_fit.py`, tolerance $10^{-13}$, $N=20$): mean (max) iterations for start errors 0.1 / 1 / 5 / 30 K are 2.0 (2) / 2.95 (3) / 3.0 (3) / 3.6 (4) on the liquid band and 2.0 (2) / 2.3 (3) / 2.85 (3) / 3.15 (4) on the vapour patch. With $N\le12$ a few states did not converge within 50 iterations: an under-resolved fit can violate $c_v>0$ locally.

**Remark R4.4 (three hazards specific to (B)).**
1. *Inexact inner solve.* Stopping at residual $r$ perturbs $T$ by $r/c_v$ and every output accordingly, as a non-smooth function of the input (the iteration count changes). The inner tolerance must sit at rounding level; derivatives must come from P4.2 at the converged $T$, never from differentiating the iteration.
2. *Thin bands.* On the liquid band the admissible $T$-interval at fixed $\rho$ is only 20–40 K wide (band half-width in $\ln\rho$ divided by $\alpha_v$). A start 5 K off puts 25 % of the test states outside the band, 30 K puts all of them outside ($|x|$ up to 4.1). The iteration therefore runs through the extension of §10 by design.
3. *Loop regions.* Where $c_v$ changes sign the implicit function ceases to exist; (A) has the analogous singularity $s_{ee}=0$, so this is not a difference between the candidates.

## 5. (A) and (B) are the same thermodynamics; what differs

Both are Legendre-equivalent complete EOS (P4.2). They differ only numerically:

| | (A) $s(\rho,e)$ | (B) $f(\rho,T)$ |
|---|---|---|
| evaluation from $(\rho,e)$ | direct | inner Newton, 2–4 jet evaluations |
| derivative order for $p,T,g$ / $c^2$ | 1 / 2 | 1 / 2 (plus IFT algebra) |
| native IF97 form | none (regions 1, 2 need a 2D inversion offline) | region 3; regions 1, 2 need a 1D inversion offline |
| saturation sensitivity (P7.3) | $-T\,\delta s$ | $\delta f$ |
| out-of-patch behaviour | one evaluation of the extension | iterates travel through the extension |
| energy consistency | $e$ is an input, exact | $e$ reproduced to inner tolerance |

Offline inversions are irrelevant to the comparison (the reference implementation's $T(\rho,e)$ round-trips to $4.4\times10^{-14}$; its inner Newton may take tens of iterations, and region-3 $\rho(p,T)$ costs about 10 ms per call, so region-3 fitting data are generated on $(\rho,T)$ grids). Only (B)'s *online* inversion enters the cost model (§12.3).

## 6. Chebyshev approximation: from the potential to its derivatives

Throughout, $x\in[-1,1]$, $f=\sum_{k\ge0}a_kT_k$, $f_N$ the truncation, $p_N$ the interpolant in the $N+1$ Chebyshev–Gauss–Lobatto points, $E_\rho$ the Bernstein ellipse with foci $\pm1$ and semi-axis sum $\rho>1$.

**Proposition P6.1 (cited: Trefethen, ATAP, Thms 8.1, 8.2, 4.2, 15.2).** If $f$ is analytic in $E_\rho$ with $|f|\le M$ there, then $|a_k|\le2M\rho^{-k}$ ($k\ge1$), $\|f-f_N\|_\infty\le2M\rho^{-N}/(\rho-1)$, $\|f-p_N\|_\infty\le4M\rho^{-N}/(\rho-1)$. The interpolant's coefficients are the aliased sums of the $a_k$: $T_k$ and $T_{k'}$ coincide on the grid for $k'=|((k+N)\bmod 2N)-N|\le N$. The Lebesgue constant satisfies $\Lambda_N\le\frac2\pi\log(N+1)+1$.

**Proposition P6.1b (cited: V. A. Markov's inequality).** For a polynomial $q$ of degree $\le N$, $\|q^{(m)}\|_\infty\le T_N^{(m)}(1)\,\|q\|_\infty$, with
$T_N^{(m)}(1)=\prod_{j=0}^{m-1}\dfrac{N^2-j^2}{2j+1}$, i.e. $N^2$, $N^2(N^2-1)/3$, $N^2(N^2-1)(N^2-4)/15$ for $m=1,2,3$ *[to verify: section in Rivlin, Chebyshev Polynomials]*. In particular $\|T_k^{(m)}\|_\infty=T_k^{(m)}(1)$.

**Proposition P6.2 (derivative error of truncation and interpolation).** For $m\ge0$, if the series below converges,

$$\|(f-f_N)^{(m)}\|_\infty\le\sum_{k>N}|a_k|\,T_k^{(m)}(1),\qquad\|(f-p_N)^{(m)}\|_\infty\le2\sum_{k>N}|a_k|\,T_k^{(m)}(1).$$

Under the hypothesis of P6.1, both are bounded by $2M\,S_m$ resp. $4M\,S_m$ with
$S_m(N,\rho)=\sum_{k>N}T_k^{(m)}(1)\rho^{-k}\le\dfrac{T_{N+1}^{(m)}(1)\,\rho^{-(N+1)}}{1-q_N}$, $q_N=\dfrac{T_{N+2}^{(m)}(1)}{\rho\,T_{N+1}^{(m)}(1)}$, whenever $q_N<1$.

*Proof.* Truncation: termwise differentiation and P6.1b. Interpolation: by aliasing, $f-p_N=\sum_{k>N}a_k(T_k-T_{k'})$ with $k'\le N<k$; $T_j^{(m)}(1)$ is nondecreasing in $j$, so $\|(T_k-T_{k'})^{(m)}\|_\infty\le2T_k^{(m)}(1)$. Geometric bound: the ratio $T_{k+1}^{(m)}(1)/T_k^{(m)}(1)=\prod_j\frac{(k+1)^2-j^2}{k^2-j^2}$ decreases in $k$, so the terms of $S_m$ are dominated by a geometric series with ratio $q_N$. $\square$

Measured for $f=1/(1.25-x)$ ($\rho=2$), $N\le32$, $m\le3$ (`t3_cheb_derivative_error.py`): the bounds hold; they overestimate by a factor between 1.5 and 9; the observed amplification $\mathrm{err}_m/\mathrm{err}_0$ is between 0.18 and 8.8 times $T_{N+1}^{(m)}(1)$. So the loss is genuinely $\sim N^{2m}$ in the maximum norm: roughly $10^{2.5}$ ($m=1$) and $10^{4.8}$ ($m=2$) at $N=20$.

**Proposition P6.3 (tensor product).** Let $f(x,y)$ be analytic and bounded by $M$ on $E_{\rho_1}\times E_{\rho_2}$, $f=\sum a_{jk}T_j(x)T_k(y)$. Then $|a_{jk}|\le4M\rho_1^{-j}\rho_2^{-k}$, and the tensor interpolant $p_{N,N'}$ satisfies

$$\|\partial_x^{m_1}\partial_y^{m_2}(f-p_{N,N'})\|_\infty\le2\sum_{j>N\ \text{or}\ k>N'}|a_{jk}|\,T_j^{(m_1)}(1)\,T_k^{(m_2)}(1).$$

*Proof.* For fixed $y\in E_{\rho_2}$ the $x$-coefficient $a_j(y)$ is a contour integral of $f(\cdot,y)$, analytic in $y$ and bounded by $2M\rho_1^{-j}$ (P6.1); apply P6.1 again in $y$. The error bound is the aliasing argument of P6.2 in each index. $\square$ (Checked with mixed derivatives up to total order 2.)

**Proposition P6.4 (noise floor).** If the nodal data carry perturbations $|\delta_j|\le\delta$, the interpolant on a patch of width $\Delta$ in the physical variable changes by $q$ with

$$\|q^{(m)}\|_\infty\le\Big(\frac2\Delta\Big)^m\Lambda_N\,T_N^{(m)}(1)\,\delta .$$

The Markov factor is attained: data $\delta(-1)^j$ give $q=\pm\delta T_N$. In two dimensions the factors multiply ($\Lambda_N\Lambda_{N'}$, one Markov factor per differentiated direction).

*Proof.* $\|q\|_\infty\le\Lambda_N\delta$ and P6.1b; chain rule for the affine map. $\square$ (200 random and the alternating data set per $N$: bound holds, random data reach 0.31 of it.)

**Remark R6.5 (edges).** Derivative errors concentrate at the patch edges (measured at $N=16$: edge/interior ratio 4 for $m=1$, 26 for $m=2$ with interior $=[-0.8,0.8]$), in line with Bernstein's inequality $|q'(x)|\le N(1-x^2)^{-1/2}\|q\|_\infty$ (cited, *[to verify: ATAP or Rivlin]*). Overlapping patches blended by weights that vanish at the edges (§9) remove exactly the worst part.

**Remark R6.6 (optimal patch width).** Shrinking a patch increases $\rho$ (faster truncation decay) but multiplies the noise floor by $(2/\Delta)^m$. Measured for $g=1+\ln t$, $N=12$, relative noise $10^{-13}$: the second-derivative error is $9.9\times10^{-6}$, $9.5\times10^{-9}$, $3.9\times10^{-8}$, $6.5\times10^{-7}$ at $\Delta=0.8$, $0.4$, $0.2$, $0.05$. For the liquid band the relevant width is the band width in $\ln\rho$ (0.012–0.06), so the floor is visible: $|\delta c^2|/c^2$ saturates near $10^{-6}$ at $N\ge24$ for (A).

**Consequence for the source data.** $\delta$ is the accuracy of the *reference values at the nodes*, including the offline inversion to $(\rho,e)$ or $(\rho,T)$. The inversions must be converged to rounding, and the reference evaluator must not lose digits by cancellation (PR #25's $T\,\partial_T=-\tau\partial_\tau$ formulation addresses this).

## 7. From fit errors to physics

Write $\delta(\cdot)$ for surrogate minus exact at the same $(\rho,e)$.

**Proposition P7.1 (first-order error of $c^2$).** With $w=(1,-p)^{\mathsf T}$ and $\delta H$ the error of $\mathrm{Hess}_{(v,e)}\tilde s$,

$$\delta c^2=-v^2T\,w^{\mathsf T}\delta H\,w+c^2\frac{\delta T}T+2v\,\Gamma\,\delta p+O(\delta^2),\qquad\delta T=-T^2\delta s_e,\quad\delta p=T\,\delta\tilde s_v-pT\,\delta s_e .$$

*Proof.* Differentiate $c^2=-v^2T\,w^{\mathsf T}Hw$; $\delta w=(0,-\delta p)$ and $w^{\mathsf T}H(0,1)^{\mathsf T}=\tilde s_{ve}-p\tilde s_{ee}=\Gamma/(vT)$. $\square$ (`t3_identities.py`, P7.1.)

**Proposition P7.2 (hyperbolicity margin).** Let $c^2\ge c_{min}^2>0$ on $\mathcal D_k$ and let the surrogate satisfy $|\delta c^2|\le\theta\,c_{min}^2$ there, $\theta<1$. Then $\tilde c^2\ge(1-\theta)c_{min}^2>0$ on $\mathcal D_k$, the phase characteristic speeds $u_k$, $u_k\pm\tilde c_k$ are real, and $|\tilde c/c-1|\le\theta/(1+\sqrt{1-\theta})$.

*Proof.* Immediate. $\square$ On the IF97 domains of D2.5, $c_{min}\approx477$ m/s (liquid) and $\approx400$ m/s (vapour); loss of hyperbolicity through fit error would need $\theta\sim1$, about four orders of magnitude above the targets below. Hyperbolicity is threatened by leaving $\mathcal D_k$, not by the fit.

**Proposition P7.3 (saturation line of a surrogate pair).** Let liquid and vapour be described by potentials perturbed by $\delta s_l,\delta s_v$ (A) or $\delta f_l,\delta f_v$ (B). The full relaxation equilibrium $p_l=p_v$, $T_l=T_v$, $g_l=g_v$ is the Maxwell line of the perturbed potentials, and at fixed pressure

$$\delta T_{sat}=\frac{\delta g_v-\delta g_l}{s_v-s_l}+O(\delta^2),\qquad\delta g\big|_{p,T}=-T\,\delta s\big|_{\rho,e}\ \text{(A)},\qquad\delta g\big|_{p,T}=\delta f\big|_{\rho,T}\ \text{(B)},$$

with the errors evaluated at the unperturbed saturation states; at fixed temperature $\delta p_{sat}=-(\delta g_v-\delta g_l)/(v_v-v_l)$. No derivative error enters at first order.

*Proof.* $g(p,T)=\mathrm{ext}_{(v,e)}\,[\,e+pv-T\tilde s(v,e)\,]$: the stationarity conditions are $p=T\tilde s_v$, $1=T\tilde s_e$. By the envelope theorem the derivative of the extremal value with respect to a parameter of $\tilde s$ is the partial derivative at fixed $(v,e)$, i.e. $-T\,\delta s$. Likewise $g(p,T)=\mathrm{ext}_v[f(v,T)+pv]$ gives $\delta f$. Then linearise $g_v-g_l=0$ using $\partial_T(g_v-g_l)=-(s_v-s_l)$, $\partial_p(g_v-g_l)=v_v-v_l$. $\square$

Measured (`t3_surrogate_fit.py`): at 0.5, 2, 6 MPa, for both candidates and $N=8,12$, the actual shift (solving the four equilibrium equations with the surrogates) agrees with the prediction to three digits (e.g. (A), 6 MPa, $N=8$: $+2.867$ mK actual, $+2.868$ mK predicted). At $N=20$ the shift is below $1.5\times10^{-7}$ K.

**Definition D7.4 (what "saturation" means in this code).** The model's saturation line is the Maxwell line of the two phase potentials, not the region-4 equation. For IF97 regions 1/2 it differs from region 4 by up to $6.9\times10^{-5}$ in $p_{sat}$, $11.5$ J/kg in $g$, $3.5$ mK in $T_{sat}$ (measured; PR #25 reports the same 11.5 J/kg and a Clausius–Clapeyron defect up to $1.27\times10^{-3}$). Consequences: (a) saturated initial and boundary states must be computed from the surrogate pair, otherwise every "saturated" state starts with a spurious Gibbs imbalance of up to 11.5 J/kg; (b) comparisons against steam-table saturation data carry this floor; (c) fit accuracy beyond one tenth of the floor buys nothing physically.

**Tolerances (proposal; decision D-1).**

| Quantity | Target on $\mathcal D_k$ | Rationale | Potential-level requirement |
|---|---|---|---|
| $g$ (hence $T_{sat}$) | $\lvert\delta g\rvert\le1$ J/kg ($\lvert\delta T_{sat}\rvert\lesssim0.35$ mK) | 1/10 of IF97's own defect | (A) $\lvert\delta s\rvert\le1/T\approx2\times10^{-3}$ J/(kg K); (B) $\lvert\delta f\rvert\le1$ J/kg |
| $T$ | $\lvert\delta T\rvert\le1$ mK | below IF97 boundary inconsistencies | first derivative |
| $p$ | $\lvert\delta p\rvert\le10^{-6}\rho c^2$ (≈2 kPa liquid, ≈$10^{-6}p$ vapour) | liquid stiffness: $\delta p=\rho c^2\,\delta\rho/\rho$ | first derivative |
| $c^2$, $c_v$ | relative $10^{-4}$ | well below IF97 boundary mismatch ($6\times10^{-3}$) | second derivative |
| interface jumps of $p,T,g$ | none (blend) | Newton, §9 | — |
| third derivatives | relative $10^{-1}$ | Lipschitz constant of the Jacobian, P9.3 | third derivative |

The second-derivative row is the binding one. In the prototype the relative error of $c^2$ exceeds that of $p/(\rho c^2)$ by a factor 49–350 at equal $N$.

## 8. Patches and transformed variables

### 8.1 Where the potentials are analytic

**Proposition P8.2 (singularities seen by the fit).**
1. If $f(\rho,T)$ is analytic near a real point with $0<|c_v|<\infty$, then $(\rho,T)\mapsto(\rho,e)$ is locally bi-analytic there and $s(\rho,e)$ is analytic. The mechanical spinodal ($\kappa_T^{-1}=0$) is *not* a singularity of $f(\rho,T)$ or $s(\rho,e)$.
2. If the phase is given as $g(p,T)$, then $s(\rho,e)$ and $f(\rho,T)$ are analytic where $g$ is analytic and $v\kappa_Tc_v\ne0$ resp. $v\kappa_T\ne0$; at the fold of P2.1 the map $(p,T)\mapsto(\rho,e)$ is not locally invertible.

*Proof.* Analytic inverse function theorem with the Jacobians $c_v$ (case 1) and $-v\kappa_Tc_v$, $g_{pp}$ (case 2, P2.1). $\square$

So for regions 1 and 2 the nearest candidate singularities are the folds of §2.3–2.4 (and $\rho\to0$ for the vapour), and for region 3 nothing on the real axis inside its loop. The Bernstein parameters of real patches were not determined analytically; the measured rates in §11.4 are the working numbers.

### 8.2 Coordinates

Three transformations are used, all analytic and explicit, so the surrogate remains a single smooth function of $(\rho,e)$ and P3.4 applies.

* **Logarithmic density** $q=\ln\rho$: moves the $\rho\to0$ singularity to infinity; the vapour spans $\Delta q\approx10$ from the triple point to 16.5 MPa.
* **Ideal part carried analytically** (vapour): fit $\sigma=s+R\ln\rho$ for (A) and $\varphi=f-RT\ln\rho$ for (B). In the dilute limit $\sigma$ depends on $e$ only and $\varphi$ on $T$ only.
* **Sheared bands.** The liquid occupies a thin curved band of the $(\rho,e)$ plane ($\ln\rho$ half-width 0.006–0.03 over an energy range of 1.3 MJ/kg); an axis-parallel rectangle would contain states at GPa pressures or beyond the fold. With $z=e$ or $T$:

$$y=\frac{z-z_0}{h},\qquad x=\frac{q-a(y)}{w(y)}\quad\text{(liquid: sheared in }q),\qquad\text{or}\qquad x=\frac{q-q_0}{h},\quad y=\frac{z-a(x)}{w(x)}\quad\text{(vapour: sheared in }z),$$

with $a$, $w$ low-degree Chebyshev polynomials (centre and half-width of the band, fitted once to the boundary curves of $\mathcal D_k$; the vapour needs shear in $z$ because $e''$ is not monotone along the saturation line).

**Proposition P8.1 (chain rule through the patch map).** For $\Psi(q,y)=S(x(q,y),y)$ with $x=(q-a(y))/w(y)$:

$$x_q=\frac1w,\quad x_y=-\frac{a'+xw'}w,\quad x_{qy}=-\frac{w'}{w^2},\quad x_{yy}=-\frac{a''+xw''+2x_yw'}w,$$

$$\Psi_q=S_xx_q,\quad\Psi_y=S_xx_y+S_y,\quad\Psi_{qq}=S_{xx}x_q^2,\quad\Psi_{qy}=S_{xx}x_qx_y+S_{xy}x_q+S_xx_{qy},\quad\Psi_{yy}=S_{xx}x_y^2+2S_{xy}x_y+S_{yy}+S_xx_{yy},$$

and for the density, $\partial_\rho=\rho^{-1}\partial_q$, $\partial_\rho^2=\rho^{-2}(\partial_q^2-\partial_q)$. *Proof:* differentiate $xw=q-a$ twice. $\square$ (`t3_identities.py`, P8.1.)

## 9. Patch continuity and Newton

**Remark R9.1 (independent patches break Newton).** If two patches are switched at an interface, every derived quantity jumps there by its fit error $\eta$. A residual whose root falls into the jump has no root (upward jump) or two (downward jump). Measured on a scalar model (`t3_patch_continuity.py`, $\eta\approx9\times10^{-5}$): Newton cycles with $\min|F|\ge0.3\,\eta$ after 40 iterations in the first case and returns start-dependent answers $6\times10^{-5}$ apart in the second. The nonlinear tolerance of the slab solve would have to stay above the largest interface jump anywhere in the table, and the Jacobian is undefined on the interface.

**Proposition P9.2 (partition-of-unity blend of potentials).** Let $\psi_1,\psi_2$ approximate $\psi$ on an overlap $\Omega$, let $\omega\in C^r(\Omega)$, $0\le\omega\le1$, and $\psi_b=\omega\psi_1+(1-\omega)\psi_2$. Then

1. $\psi_b$ is a single potential, so P3.4 holds for it; it joins $\psi_1$ (resp. $\psi_2$) with $r$ continuous derivatives where $\omega-1$ (resp. $\omega$) vanishes to order $r$.
2. $\psi_b-\psi=\omega(\psi_1-\psi)+(1-\omega)(\psi_2-\psi)$ and for a derivative $\partial^m$ in one variable $z$

$$|\partial^m(\psi_b-\psi)|\le\max_i|\partial^m(\psi_i-\psi)|+\sum_{k=1}^m\binom mk\|\partial^k\omega\|_\infty\big(|\partial^{m-k}(\psi_1-\psi)|+|\partial^{m-k}(\psi_2-\psi)|\big).$$

3. For the quintic smoothstep over a width $L$ ($r=2$): $\|\omega'\|=1.875/L$, $\|\omega''\|=5.774/L^2$.

*Proof.* Leibniz rule applied to $\psi_b-\psi=(\psi_2-\psi)+\omega(\psi_1-\psi_2)$. $\square$ (Bound and constants checked; Newton on the blend converges quadratically in 4 iterations where the switched version stagnates.)

**Proposition P9.3 (Lipschitz Jacobian).** Let the residual $F$ depend on the EOS through derivatives of the potential up to order $m_F$ ($m_F=1$ if only $p,T,g$ enter; $m_F=2$ if a sound speed enters, e.g. through wave-speed estimates or the low-Mach fluctuation scaling). Then $F\in C^1$ if the potential is $C^{m_F+1}$ in the states visited, and $F'$ is Lipschitz with constant $\gamma\le C\,\sup\|D^{m_F+2}\psi\|$ if the potential is piecewise $C^{m_F+2}$ with $C^{m_F+1}$ joins. With $\beta=\|F'(x_0)^{-1}\|$, $\eta=\|F'(x_0)^{-1}F(x_0)\|$, the Newton–Kantorovich condition $\beta\gamma\eta\le\frac12$ then gives local quadratic convergence *(cited: Kantorovich theorem, [to verify a specific reference])*.

*Proof.* Chain rule. $\square$

Consequences. (i) The blend weight and the extension of §10 must be $C^{m_F+1}$: quintic smoothstep and second-order extension if $m_F=1$; septic smoothstep $\omega=1-(35u^4-84u^5+70u^6-20u^7)$ and third-order extension if $m_F=2$. T1/T2 must state $m_F$. (ii) $\gamma$ of the surrogate involves derivatives of order $m_F+2\ge3$, whose error is amplified by $\sim N^6$ or more (P6.2): an under-resolved patch has a perfectly consistent EOS (P3.4) with a rough Jacobian. Hence the last row of the tolerance table. (iii) With a merely $C^{m_F}$ potential, $F$ is piecewise smooth and only semismooth-Newton theory applies; not pursued.

**Remark R9.4 (blending mismatched IF97 equations is expensive).** P9.2 with $\psi_1-\psi_2=\Delta\psi$ a genuine mismatch rather than a fit error: the second derivative of the blend is perturbed by up to $5.77|\Delta\psi|/L^2+3.75|\Delta\psi_z|/L$. Relative to $|s_{ee}|=1/(T^2c_v)$ and with $L_e=c_v\,\Delta T$:

$$\frac{\delta c_v}{c_v}\lesssim\frac{5.77\,|\Delta s|\,T^2}{c_v\,\Delta T^2}.$$

* eq. 15 → eq. 18 at saturation ($|\Delta s|=0.08$ J/(kg K), $T=400$ K, $c_v\approx1600$): 46 % for a 10 K band, 1 % only for $\Delta T\approx68$ K.
* region 1 → region 3 at 623.15 K ($|\Delta s|=0.041$, $c_v\approx3000$): 1 % needs $\Delta T\approx55$ K, 4 % at 28 K.

These are worst-case estimates from the leading term (the mismatch is treated as constant over the band; they are not measured on a blended fit). The scaling is not a defect of the blend: any $C^2$ function that follows two equations disagreeing by $\Delta\psi$ must bend by $\sim\Delta\psi/L^2$. It follows that (a) patches must not straddle an IF97 boundary as if it were smooth, (b) transitions between equations need bands of tens of kelvin, placed where the induced error is tolerable and verified at build time ($c_v>0$, $c^2>0$, deviation report), and (c) for own overlapping patches, where $\Delta\psi$ is the fit error ($\lesssim10^{-7}$ J/(kg K)), the same formula gives a negligible perturbation.

## 10. Outside the table, spinodal and critical point

**Definition D10.1 (clamped Taylor extension of order $r$).** For $(x,y)\notin[-1,1]^2$ let $(x_c,y_c)$ be the componentwise clamp and $d=(x-x_c,\,y-y_c)$. The extended patch function is

$$S_{ext}(x,y)=\sum_{i=0}^r\sum_{j=0}^rS^{(i,j)}(x_c,y_c)\frac{d_x^i\,d_y^j}{i!\,j!}.$$

**Proposition P10.2.** $S_{ext}\in C^r(\mathbb R^2)$, equals $S$ on the patch, and grows like $|d|^{2r}$ at most, whereas the raw polynomial grows like $T_N$.

*Proof.* For $|x|>1\ge|y|$, $S_{ext}$ is the degree-$r$ Taylor polynomial in $x$ at $x_c=\pm1$ with coefficients $S^{(i,0)}(\pm1,y)$; its $x$-derivatives up to order $r$ at $d_x=0$ are those of $S$, and $y$-derivatives commute. Corners likewise. $\square$

Measured (liquid band (B), error of $f$ against the continued region-1 equation, states displaced by $\Delta T_0$ at fixed $\rho$, $N=24$): at 5 K ($|x|\le1.55$) raw 0.5 J/kg, extension 1.5 J/kg; at 15 K ($|x|\le2.6$) raw $8.9\times10^5$, extension 40; at 30 K ($|x|\le4.1$) raw $9\times10^{10}$, extension 300. The raw polynomial is harmless just outside and catastrophic a few band widths out; the extension is uniformly mediocre and bounded, which is what a Newton iterate needs. Continuity of value, gradient and Hessian across the edge is verified to $10^{-9}$ (order $r=2$ implemented in the prototype).

**Admissibility policy.** Every evaluation returns a flag: *inside* $\mathcal D_k$; *blend zone*; *extended* (outside all patches). A converged slab solution containing extended states is rejected or reported (run-time policy belongs to L3/D6); extended states during Newton iterations are normal. The extension carries no guarantee of $T>0$ or $c^2>0$ far out; a line search that rejects steps with $s_e\le0$ is the backstop.

**Spinodal.** Below 623.15 K there is none in the equations (P2.1); the domain edge $p_{lo}(T)$ of D2.5 is a validity limit imposed by us. In region 3 the loop is analytic (P8.2) and hyperbolic (§2.5); a liquid surrogate from region 3 may be cut at the liquid-side mechanical spinodal or carried through; decision deferred with D-3.

**Critical point.** IF97 region 3 is analytic at the critical point, unlike the real fluid; fits converge there, but $c_v$ and $\kappa_T$ are large and rapidly varying, phases lose their identity ($\rho\gtrless\rho_c$ is the only label), and P7.3 degenerates because $h_{fg},\,v_v-v_l\to0$: the sensitivities of $T_{sat}$ and $p_{sat}$ diverge. Out of scope for v1.

## 11. Benchmark protocol for (A) versus (B)

### 11.1 Fixed conditions

Same IF97 source (PR #25, `if97_eval` on Chebyshev grids with partials up to order 3, `validity` checked), same domains $\mathcal D_l$, $\mathcal D_v$ (D2.5), same patch layout, coordinates and degrees for both candidates, same blend and extension order, same compiler flags. Candidates sit behind one interface (§12.4).

### 11.2 Metrics

| # | Metric | How | Pass / comparison |
|---|---|---|---|
| M1 | Accuracy of $T,p,g,s,c^2,c_v,\Gamma$ | max and 99.9-percentile over $10^6$ quasi-random states per patch, vs PR #25, at input $(\rho,e)$ | tolerance table §7; report degree needed by each candidate |
| M2 | Third-derivative accuracy | same, against PR #25 third-order partials | relative $10^{-1}$ |
| M3 | Consistency residuals | FD isentropic $dp/d\rho$ vs $c^2$; $dg-v\,dp+s\,dT$; symmetry of the Hessian | at FD truncation level for both (P3.4) |
| M4 | Saturation line | Maxwell line of the surrogate pair vs Maxwell line of regions 1/2, 273.16–623.15 K | $\lvert\delta T_{sat}\rvert\le0.35$ mK; compare with P7.3 prediction |
| M5 | Stability map | sign of $c_v$, $\kappa_T$, $c^2$, $s_e$ on a dense grid of each patch, blend zone and a margin of the extension | no sign change inside $\mathcal D_k$ |
| M6 | Jacobian quality | Lipschitz estimate $\max\|J(x)-J(x')\|/\|x-x'\|$ on random pairs; Jacobian vs FD of outputs | compare candidates; FD agreement $10^{-6}$ |
| M7 | Cost per state | ns per call for (value), (value+Jacobian), (value+Jacobian+$c^2$ derivatives); batched over the padded node set of a space-time element (§12.3); inner-iteration histogram for (B) with warm start from the previous Newton iterate and from a cold start | report; (B)/(A) ratio |
| M8 | Solver-level | L1/L3 problems with each candidate: single-phase acoustic pulse in liquid and in vapour (Mach $10^{-3}$), shock tube, two-phase relaxation to saturation (0D), Edwards–O'Brien blowdown: KINSOL nonlinear iterations, Krylov iterations, line-search rejections, wall time, final residual | report; any stagnation above tolerance is a fail |
| M9 | Robustness | number of extended-state evaluations and failures of the inner Newton during M8; behaviour with perturbed starts | (B) must not fail; report counts |
| M10 | Round-trip | $e\to T\to e$ (B), and conservation of $\sum\alpha_k\rho_kE_k$ in M8 | rounding level |

### 11.3 Decision rule

Choose (A) unless it needs more than twice the coefficients of (B) to meet the tolerance table, or (B) wins M8 wall time by more than 20 % at equal accuracy. Ties go to (A) (no inner iteration, R4.4). Region 3 patches may use (B) internally regardless, converted offline.

### 11.4 Preliminary data (prototype, `t3_surrogate_fit.py`)

One patch per phase: liquid 300–600 K, $p_{sat}-4$ MPa … 25 MPa (region 1); vapour 0.5–50 kg/m³, 5 % supersaturation … 700 K (eq. 15). Maximum errors over 2000 random states:

| Patch | Cand. | $N$ | $\lvert\delta T\rvert$ [K] | $\lvert\delta p\rvert/(\rho c^2)$ | $\lvert\delta c^2\rvert/c^2$ | $\lvert\delta c_v\rvert/c_v$ | $\lvert\delta g\rvert$ [J/kg] |
|---|---|---|---|---|---|---|---|
| liquid | A | 12 | 1.7e-3 | 6.1e-6 | 5.5e-4 | 4.8e-4 | 4.9 |
| liquid | A | 16 | 7.8e-5 | 2.8e-7 | 3.9e-5 | 2.4e-5 | 0.28 |
| liquid | A | 20 | 2.5e-6 | 9.0e-9 | 3.0e-6 | 9.6e-7 | 0.011 |
| liquid | B | 12 | 3.7e-2 | 9.6e-5 | 1.5e-2 | 2.9e-2 | 82 |
| liquid | B | 16 | 1.3e-3 | 3.2e-6 | 9.1e-4 | 1.5e-3 | 2.9 |
| liquid | B | 20 | 5.3e-5 | 1.2e-7 | 4.2e-5 | 7.1e-5 | 0.12 |
| vapour | A | 12 | 2.5e-3 | 4.8e-5 | 2.4e-3 | 1.2e-3 | 17 |
| vapour | A | 16 | 9.0e-5 | 1.5e-7 | 1.6e-5 | 1.3e-4 | 0.63 |
| vapour | A | 20 | 3.7e-6 | 5.8e-9 | 1.2e-6 | 8.0e-6 | 0.024 |
| vapour | B | 12 | 2.2e-3 | 2.2e-5 | 1.1e-3 | 2.2e-3 | 13 |
| vapour | B | 16 | 9.7e-5 | 1.6e-7 | 1.8e-5 | 1.3e-4 | 0.68 |
| vapour | B | 20 | 4.7e-6 | 7.5e-9 | 1.0e-6 | 7.3e-6 | 0.033 |

Reading: errors fall by roughly a factor 20–30 per $\Delta N=4$ (effective $\rho\approx2.1$–$2.3$ per direction). A single patch per phase meets the tolerance table at $N=16$–$20$ for (A) and $N=20$ for (B) on the liquid. This is a Python prototype on one patch geometry; it does not measure cost and does not include region 3, eq. 18 or blends.

## 12. Implementation reference

### 12.1 Offline pipeline (tooling, L2)

1. Boundary curves of $\mathcal D_k$ → Chebyshev fits $a$, $w$ (degree ≤ 14 sufficed).
2. For each patch: tensor CGL nodes $(x_i,y_j)$ → $(q,z)$ by the patch map → `if97_eval` at $(\rho,T)$ or $(\rho,e)$ with `validity` checked (region 3 always on $(\rho,T)$ grids, then converted) → $\sigma$ or $\varphi$ → coefficients by 2D DCT-I.
3. Gates per patch: tail of coefficients below tolerance in both directions; M1, M2, M5 on a dense random set; report $\rho_{eff}$.
4. Emit a generated header/binary table with a checksum of the source equation set and tolerances.

### 12.2 Data layout

```
struct Patch {
  kind            : enum {EntropyRhoE, HelmholtzRhoT}
  shear           : enum {InLogRho, InSecond}       // which coordinate is sheared (P8.1)
  u0, hu          : double                          // affine map of the primary coordinate
  na              : int;  a[na+1], w[na+1] : double // Chebyshev coeffs of band centre / half-width
  ideal           : double                          // 1: fit s + R ln(rho) or f - R T ln(rho); 0: plain
  nx, ny          : int
  c[(nx+1)*(ny+1)]: double                          // row-major, c[i*(ny+1)+j] multiplies T_i(x) T_j(y)
  blend[4]        : {neighbour patch id, edge, width}   // partition-of-unity descriptors
}
struct PhaseTable { npatch; Patch[]; locator (monotone search in the primary coordinate); domain flags }
```

Contiguous storage per phase (D11). Units SI. Coefficients for $s$ in J/(kg K), for $f$ in J/kg.

### 12.3 Evaluation kernel and cost model

For a state $(\rho,e)$ (A) or $(\rho,T)$ (B):

1. $q=\ln\rho$; locate patch; reference coordinates by P8.1; clamp to $[-1,1]$ and keep $d$ (D10.1).
2. Chebyshev values and derivatives by the differentiated three-term recurrences (stable on $[-1,1]$):
   $T_{n+1}=2xT_n-T_{n-1}$, $T'_{n+1}=2T_n+2xT'_n-T'_{n-1}$, $T''_{n+1}=4T'_n+2xT''_n-T''_{n-1}$, $T'''_{n+1}=6T''_n+2xT'''_n-T'''_{n-1}$.
3. Contract $c$ with $\{T_j^{(b)}(y)\}_{b\le r}$ (gives $r+1$ vectors of length $n_x+1$), then with $\{T_i^{(a)}(x)\}_{a\le r}$: all $S^{(a,b)}$, $a,b\le r$, in about $(r+1)(n_x+1)(n_y+1)+(r+1)^2(n_x+1)$ multiply-adds ($r=2$, $N=20$: about 1500; $N=10$: about 460). "Exact coefficient derivatives" (D4) means exactly this: derivatives of the stored polynomial, no differencing.
4. Extension polynomial if $d\ne0$; blend with neighbours if in a blend zone (evaluate both patches, Leibniz rule with the weight's derivatives).
5. Chain rule P8.1, add the ideal part, then D3.1/P3.2 (A) or D4.1/P4.2 (B). For (B) steps 1–5 are repeated inside the inner Newton with only $f_T$, $f_{TT}$ needed until convergence (P4.3), iterates may use the extension, final evaluation at the converged $T$.

Outputs (one struct for both candidates): $T,p,s,g,c^2$; $T_\rho,T_e,p_\rho,p_e,g_\rho,g_e$; optionally $(c^2)_\rho,(c^2)_e$; status flag. The mapping to conservative variables ($e=E-u^2/2$, $\partial e/\partial(\rho,\rho u,\rho E)$) belongs to the flux Jacobian of T2/L1.

**Cost model.** Let $K_{jet}(N_{eos},r)$ be the kernel cost above, $n_s$ the number of spatial nodes at which nonlinear terms are evaluated per element, and $M+1$ the number of temporal nodes. By the amended design decision #29, non-polynomial terms including EOS evaluations are computed by padded interpolation $\Pi_N\mathcal I_M$ with $M\ge2N+1$ in time, so an element of temporal degree $N$ needs at least $(2N+2)\,n_s$ EOS evaluations per phase per residual evaluation instead of $(N+1)\,n_s$: a factor $\ge2$ on the EOS share of the residual. Per residual evaluation and water phase,

$$\text{cost}_A\approx(2N+2)\,n_s\,K_{jet},\qquad\text{cost}_B\approx(2N+2)\,n_s\,\big(\bar n_{it}\,K_{jet}^{(T)}+K_{jet}\big),$$

with $\bar n_{it}\approx2$–$3$ (warm start) and $K_{jet}^{(T)}\approx\frac23K_{jet}$ (only $T$-derivatives during the iteration). Hence (B) is expected to cost 2.3–3 times (A) per state, and padding doubles the weight of that difference in the total. Padding also means EOS evaluations happen at *interpolated* states between the solution nodes, which is a further reason for the smooth extension (R5): interpolated states can leave $\mathcal D_k$ even when all nodal states are inside. A JFNK matrix-vector product costs one more residual evaluation; an analytic block preconditioner needs the Jacobian outputs at the same nodes. M7 measures these numbers.

For comparison, a direct region-1 evaluation is 34 terms with integer powers in its *native* $(p,T)$; the surrogate at $N\approx10$–$20$ is of the same order of cost. The gain is not raw speed per call but the absence of iteration from $(\rho,e)$, smoothness and one code path.

### 12.4 What the C++ needs

* `eos::PhaseEos` concept with `eval(rho, e, order) -> State`, batched over `std::span`s; two models (`EntropySurrogate`, `HelmholtzSurrogate`) plus the ideal gas for NCG.
* A table loader with checksum validation; no file I/O in the hot path.
* Unit tests: the identities of `t3_identities.py` at random states (M3); regression of M1 against values generated by PR #25; $C^r$ continuity across patch edges, blend zones and the extension; inner-Newton iteration bound; (A)/(B) cross-agreement within the sum of their tolerances.
* Tooling test: regenerating the tables reproduces the checksum.

### 12.5 Use of PR #25

PR #25 (merged) provides the source values and partials (order ≤ 3) for fitting and for M1/M2, the `validity` flags that define D2.5, the documented convention that stability is concavity of $s$ in $(e,v)$ (same as P3.3), and the inconsistency figures used in D7.4 and R9.4. The Python evaluator in `checks/t3_common.py` is independent of it (coefficient tables from the `iapws` package, formulas reimplemented) and exists only to make this chapter's checks self-contained; the two agree on the quantities quoted from both (11.5 J/kg, $3.6\times10^{-5}$). The C++ CLI was not run for this chapter.

## 13. Check scripts

Run with `python3 -m venv .venv && .venv/bin/pip install sympy mpmath numpy scipy iapws && cd docs/theory/checks && ../../../.venv/bin/python <script>`. Each prints PASS/FAIL lines and exits nonzero on failure.

| Script | Content | Checks |
|---|---|---|
| `t3_if97_evaluator.py` | evaluator vs release verification values and `iapws`; clamping pitfall; inversions | 6 |
| `t3_identities.py` | P2.1, D3.1, P3.2, P3.3, P3.4, R3.5, D4.1, P4.2, P7.1, P8.1 in exact arithmetic | 30 |
| `t3_metastable_limits.py` | §2.3–2.5, D7.4: folds, spinodals, equation mismatches, saturation consistency | 15 |
| `t3_cheb_derivative_error.py` | P6.2, P6.3, P6.4, R6.5, R6.6 | 11 |
| `t3_surrogate_fit.py` | §11.4, P3.4 numerically, P7.3, P4.3 counts, D10.1 | 16 |
| `t3_patch_continuity.py` | R9.1, P9.2 | 8 |
| `t3_common.py`, `t3_surrogate.py` | helpers (evaluator, Chebyshev utilities, prototype patch) | — |

`t3_identities.py` tests each identity on generic cubic jets with the thermodynamic variables symbolic and the jet coefficients drawn as random rationals three times (exact arithmetic; a full symbolic expansion was too slow). Closed-form EOS checks are fully symbolic.

## 14. Decisions requested and open issues

| # | Decision | Recommendation |
|---|---|---|
| D-1 | Fit tolerances | table in §7 |
| D-2 | Subcooled vapour | v1: eq. 15 only, admissible subcooling ≤ 10 K, extension and flag beyond. Eq. 18 later through a wide blend (R9.4) if a transient needs it |
| D-3 | Region 3 | not in the first table set; add Helmholtz patches with a ≥ 30 K blend to region 1 before any transient exceeds 16.5 MPa at saturation or 623.15 K in the liquid |
| D-4 | Smoothness order $m_F$ | T1/T2 to state whether a sound speed enters the residual; sets blend/extension order (P9.3) |
| D-5 | Saturated initial/boundary states | computed from the surrogate pair (D7.4), not from region 4 |
| D-6 | (A) vs (B) | implement both; decide by §11; expected (A) |

Open issues: (1) Bernstein parameters of real patches are measured, not derived (P8.2 only locates candidate singularities). (2) The second-order remainder of P7.3 near the critical point is not bounded. (3) No convexity-preserving fit is proposed: stability of the surrogate inside $\mathcal D_k$ is verified a posteriori (M5), which is sufficient because the margins are large (P7.2), but it is a check, not a theorem. (4) The wording of the release about metastable validity (§2.1), and the references marked *[to verify]*, need checking against the sources. (5) The metastable-vapour comparison rests on equations that disagree with each other (R2.4); no experimental anchor is used. (6) R9.4's blend penalties are estimates; no blended IF97 fit has been built.

## References

* IAPWS R7-97(2012), *Revised Release on the IAPWS Industrial Formulation 1997 for the Thermodynamic Properties of Water and Steam*.
* W. Wagner et al., "The IAPWS Industrial Formulation 1997 for the Thermodynamic Properties of Water and Steam", *J. Eng. Gas Turbines Power* 122 (2000) 150–182.
* W. Wagner, A. Pruß, "The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance for General and Scientific Use", *J. Phys. Chem. Ref. Data* 31 (2002) 387–535.
* L. N. Trefethen, *Approximation Theory and Approximation Practice*, SIAM, 2013.
* H. B. Callen, *Thermodynamics and an Introduction to Thermostatistics*, 2nd ed., Wiley, 1985.
* R. Menikoff, B. J. Plohr, "The Riemann problem for fluid flow of real materials", *Rev. Mod. Phys.* 61 (1989) 75–130.
