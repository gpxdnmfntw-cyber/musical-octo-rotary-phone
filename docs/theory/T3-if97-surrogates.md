# T3 — Chebyshev surrogates of IAPWS-IF97: thermodynamic consistency, metastable extension, error propagation, Jacobians

Status: revised after review (PR #20, review 6376272415, lead rulings 1–8). Needed by L2 (`PLAN.md` D4, §3b). Reference IF97 implementation: PR #25 (issue #12), merged.
Check scripts: `docs/theory/checks/t3_*.py` (§13). All numbers quoted as "measured" are printed by those scripts.

Labels: **Definition**, **Proposition** (proved here), **Proposition (cited)**, **Conjecture**, **Remark**.
A claim tagged *[unverified]* is recalled from the literature and has not been checked against the source; the reference list states for every entry what was and was not verified.

Representation (`PLAN.md` D15): every polynomial that is stored — potential coefficients, band curves, extension pieces, blend weights — is a Chebyshev series on a declared interval and is evaluated only inside that interval. Monomial expressions in this chapter appear only in proofs and derivations.

## 0. Summary of results

1. **Which function must be concave.** Thermodynamic stability is concavity of $s$ in $(v,e)$, equivalently of $\rho s$ in $(\rho,\rho e)$ (the two Hessians are congruent, P3.3). It is *not* concavity of $s(\rho,e)$: the ideal gas has $s_{\rho\rho}=R/\rho^2>0$. Stability implies $c^2>0$; the converse is false (R3.5). Baer–Nunziato hyperbolicity needs only $c_k^2>0$, $T_k>0$.
2. **Gibbs-form equations cannot have a spinodal (P2.1).** Regions 1, 2 and the metastable-vapour equation are $g(p,T)$. Their continuation beyond saturation never reaches $(\partial p/\partial v)_T=0$; it ends at a *fold* $c_v\to0^+$ where $c\to+\infty$. Measured: region 1 keeps $c\ge 477$ m/s and $\kappa_T>0$ down to its fold at $-392$ MPa (300 K) … $+6.2$ MPa (623.15 K), far beyond the liquid spinodal of IAPWS-95. Only region 3 (Helmholtz) has van der Waals loops.
3. **"Metastable extension" therefore means three different things** (§2.6): polynomial continuation with a validated window (region 1), a separate supplementary equation that does not join the basic equation continuously (region 2), and a genuine loop (region 3).
4. **Derivative errors.** For a degree-$N$ Chebyshev interpolant, the $m$-th derivative error is bounded by the coefficient tail weighted with $T_k^{(m)}(1)\sim k^{2m}/(2m-1)!!$ (P6.2, P6.3); nodal noise $\delta$ is amplified by at most $\Lambda_N T_N^{(m)}(1)(2/\Delta)^m$ (P6.4). On thin bands the third-derivative noise floor *grows* with $N$ (R6.6), so degrees should be the smallest that meet the tolerances.
5. **Saturation.** The Gibbs-relaxation equilibrium of two phase surrogates is the Maxwell line of the two potentials. Its shift depends, to first order, only on the *potential* errors (P7.3): $\delta T_{sat}=(\delta g_v-\delta g_l)/(s_v-s_l)$. The same $\delta g$ therefore costs very different $\delta T_{sat}$ along the line ($s_v-s_l$ falls from 8100 J/(kg K) at 300 K to 1430 at 623.15 K), and the tolerance on $g$ is temperature dependent (§7). IF97's own Maxwell line of regions 1/2 differs from region 4 by at most 11.5 J/kg in $g$ (at 369 K, where this is 1.9 mK) and by at most 3.5 mK in $T_{sat}$ (at 623.15 K, where the $g$ defect is 5.05 J/kg); these two maxima are not the same state.
6. **Outside the table.** A patch-local polynomial evaluated outside its interval is not an extension: the first version of this chapter had a pole of the reference map at a finite distance (reproduced in `t3_extension.py`). The extension is now a set of Chebyshev series on declared intervals with a positivity gate for the band width (D10.1–P10.3); beyond the declared intervals the evaluation returns `invalid` and no number. Every evaluation carries a status `in_table / extended / invalid`.
7. **Continuity.** Independent patches make the residual discontinuous and Newton stagnates at the jump (R9.1). Patches are chained along one physical coordinate and blended by a partition of unity of *potentials* with a $C^3$ weight stored as a Chebyshev series (D9.4). The blended table is an exact potential; its full Hessian differs from the convex combination by an explicit term (P9.5). Across the two IF97 transitions (region 1 → 3, eq. 15 → region 3) the blended fluid deviates from the owning equation by up to 1.6 % in $c^2$, 2.7 % in $c_v$ and 5.1 % in $(\partial p/\partial\rho)_T$, and stays stable (measured, R9.6).
8. **Prototype** (six patches per candidate, region 3 included, §11.4): on identical states both candidates meet every row of the tolerance table. The smallest degrees doing so differ by patch: (A) needs fewer coefficients on the hot liquid patch, (B) on region 3 (its native form) and on the vapour patches; totals 2630 (A) and 2142 (B) potential coefficients. No cost has been measured. The choice between (A) and (B) is made by the benchmark of §11, which this chapter does not prejudge.
## 1. What phase-wise Baer–Nunziato thermodynamics requires

In the model of `PLAN.md` §2 each phase $k$ carries its own $(\rho_k,e_k)$ with $e_k=E_k-u_k^2/2$, and its own pressure, temperature and Gibbs energy. Phases are not in equilibrium; relaxation (D5) drives $p_k$, $T_k$, $g_k$ together at finite rates. Consequences for the water and steam EOS:

* (R1) **Complete EOS per phase**: $p,T,s,g,c$ as functions of $(\rho,e)$ from one potential, so that the entropy inequality of T2 holds for the discrete closures (Gibbs relation $de=T\,ds+p\rho^{-2}d\rho$ exact).
* (R2) **Validity off saturation**: superheated liquid and subcooled vapour occur whenever relaxation is not instantaneous. The domain of each phase EOS must contain a neighbourhood of the saturation line on the metastable side, whose required depth is set by the slowest relaxation the closures allow.
* (R3) **Hyperbolicity**: $c_k^2>0$ and $T_k>0$ on the whole admissible domain, with a margin that survives the fit error.
* (R4) **Smoothness**: the slab residual is solved by Newton–Krylov (D2); it must be at least $C^1$ in the unknowns with Lipschitz Jacobian (§9).
* (R5) **Defined behaviour outside the table**: Newton iterates leave the admissible set; the EOS must provide a smooth, bounded continuation on a declared neighbourhood of the table, return a status with every evaluation, and return no number where nothing is defined (§10).
* (R6) **Cost**: evaluation at every collocation node of every nonlinear residual evaluation (§12.3).

IF97 in its native form fails (R4) at region boundaries and at the switch between basic and metastable equations, and needs iterative inversion from $(\rho,e)$. This is the reason for surrogates in $(\rho,e)$ or $(\rho,T)$.

Notation: $v=1/\rho$; $e$ specific internal energy; $s$ specific entropy; $f=e-Ts$; $g=e+pv-Ts$; $c_v=(\partial e/\partial T)_v$; $\kappa_T=-v^{-1}(\partial v/\partial p)_T$; $\alpha_v=v^{-1}(\partial v/\partial T)_p$; $\Gamma=v(\partial p/\partial e)_v$ (Grüneisen); $c^2=(\partial p/\partial\rho)_s$. Subscripts on $s$, $f$, $g$ denote partial derivatives in the stated variables. $R=461.526$ J/(kg K) is the IF97 gas constant.

## 2. IAPWS-IF97: what is valid where, and what happens beyond saturation

### 2.1 Regions (Proposition (cited): IAPWS R7-97(2012))

| Region | Form | Stated range | Role here |
|---|---|---|---|
| 1 | $g(p,T)$, polynomial in $(7.1-\pi)$, $(\tau-1.222)$, 34 terms | $273.15\le T\le623.15$ K, $p_{sat}(T)\le p\le100$ MPa | liquid phase |
| 2 | $g(p,T)=RT(\ln\pi+\gamma^o(\tau)+\gamma^r(\pi,\tau))$, 43 residual terms (eq. 15) | $273.15$–$1073.15$ K, $0<p\le p_{sat}$ or $p\le p_{B23}$, $\le100$ MPa | vapour phase, stable |
| 2-meta | same form, 13 residual terms (eq. 18) | from the saturated-vapour line to the 5 % equilibrium-moisture line, $p\le10$ MPa | not used (D-2); comparison only |
| 3 | $f(\rho,T)$, 40 terms | $623.15$ K $\le T\le T_{B23}(p)$, $p\le100$ MPa | liquid above 623.15 K, dense vapour, near-critical states (D-3) |
| 4 | $p_{sat}(T)$, $T_{sat}(p)$ | $273.15$–$647.096$ K | not used by the solver (§7) |
| 5 | $g(p,T)$ | $1073.15$–$2273.15$ K, $\le50$ MPa | out of scope for v1 |

The release (R7-97(2012), read from the PDF at iapws.org) says the following about metastable states; the quotations are verbatim.

* Introduction to the equations: "The basic equations for regions 1 and 3 also yield reasonable values for the metastable states close to the stable regions. For region 2 there is a special equation for the metastable-vapor region."
* Region 1 (Sec. 5.1): "Eq. (7) also yields reasonable values in the metastable superheated-liquid region close to the saturated liquid line."
* Region 2 (Sec. 6.1): "Eq. (15) also yields reasonable values in the metastable-vapor region for pressures above 10 MPa. Equation (15) is not valid in the metastable-vapor region at pressures p ≤ 10 MPa; for this part of the metastable-vapor region see Section 6.2."
* Eq. 18 (Sec. 6.2): "Equation (18) is valid in the metastable-vapor region from the saturated-vapor line to the 5 % equilibrium moisture line (determined from the equilibrium h′ and h″ values calculated at the given pressure) for pressures from the triple-point pressure, see Eq. (9), up to 10 MPa." The same section states that eq. 18 is based only on input values extrapolated from the stable region 2 (no experimental data), gives the inconsistencies between eq. 18 and eq. 15 on the saturated-vapour line, and notes that along the 10 MPa isobar the transition between the two equations "is not smooth".
* Region 3 (Sec. 7): "Eq. (28) also yields reasonable values in the metastable regions (superheated liquid and subcooled steam) close to the saturated liquid and saturated vapor line."

The release gives no quantitative limit for regions 1 and 3. **Consequence for this chapter:** using eq. 15 for subcooled vapour below 10 MPa, as D2.5 does, is outside the validity stated by the release. It is a deliberate choice (a single smooth equation per phase; eq. 18 does not join eq. 15, §2.4) and its cost is quantified in §2.4 and R2.4, not covered by the release.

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

Regions 1 and 3 do not join at 623.15 K (scan from $p_{sat}=16.529$ MPa to 100 MPa, 400 points): $|\Delta v|/v\le3.6\times10^{-5}$ (as in PR #25), $|\Delta c_p|/c_p\le1.9\times10^{-3}$, $|\Delta c_v|/c_v\le3.9\times10^{-3}$, $|\Delta c^2|/c^2\le6.0\times10^{-3}$, $|\Delta s|\le0.042$ J/(kg K), $|\Delta g|\le4.9$ J/kg, $|\Delta h|\le31$ J/kg. PR #25 reports $1.8\times10^{-4}$ in $v$ across B23 and $8.2\times10^{-5}$ across 2/5.

### 2.6 What "metastable extension" can and cannot mean

**Definition D2.5 (phase domains; decisions D-2, D-3).** For each phase the surrogate is built on a *claimed domain* $\mathcal D_k$ of the $(\rho,e)$ plane. Every state of $\mathcal D_k$ evaluates with status `in_table` (verified on dense samples including edges and corners, `t3_domain.py`).

* **Liquid, region 1.** $273.16\le T\le623.15$ K, $p_{lo}(T)\le p\le25$ MPa with the superheat window
  $$p_{lo}(T)=p_{sat}(T)-4\ \text{MPa}\cdot\tanh\frac{T_c-T}{60\ \text{K}},$$
  i.e. 4.00 MPa below saturation at 300 K, 2.62 MPa at 600 K, 1.52 MPa at 623.15 K; lowest pressure $-4.0$ MPa. Region 1 is stable on this set. The window is a design choice inside the range where §2.3 shows region 1 to be a faithful stand-in for IAPWS-95; it narrows towards 623.15 K because the fold approaches ($+6.2$ MPa at 623.15 K).
* **Liquid side of region 3.** $623.15\le T\le650$ K, $\rho\ge\rho_c$, $(\partial p/\partial\rho)_T>0$, $p_{lo}(T)\le p\le25$ MPa (for $T\ge T_c$: $p\le25$ MPa).
* **Vapour, eq. 15.** $0.004\le\rho\le100$ kg/m³ (saturated vapour at the triple point is 0.00485 kg/m³), $T_{low}(\rho)\le T\le700$ K, where $T_{low}$ lies below saturation by the subcooling $10\ \text{K}\cdot\tanh((T_c-T_{sat})/40\ \text{K})$: 9.99–10.00 K for $T_{sat}<500$ K, 9.85 K at 550 K, 8.29 K at 600 K, 7.39 K at $\rho=100$ kg/m³ ($T_{sat}=609.2$ K). The claim "10 K" is therefore narrowed above 550 K: at 623.15 K the eq. 15 fold is only 9.2 K from saturation (§2.4), so a 10 K window does not exist there. Lowest temperature 259.9 K, pressures 479 Pa … 22.0 MPa.
* **Vapour side of region 3.** $125\le\rho\le\rho_c$, $623.15\le T\le650$ K, with the same stability and pressure limits.
* **Transition bands.** Liquid: $605\le T\le623.15$ K (for (A): the equivalent band in $e$); vapour: $100\le\rho\le125$ kg/m³, where $T\le650$ K. In these bands the table is a blend of two IF97 equations (D9.4) and reproduces neither exactly (R9.6).

Together the tables contain an `in_table` state for every pressure up to 25 MPa at every $T\le650$ K. Eq. 18 is not used (D-2); deeper subcooling is `extended` or `invalid` (§10).

**Why region 3 is in scope (ruling on D-3).** Saturated states above 16.53 MPa and liquid above 623.15 K need region 3. The design requirement adopted here is coverage up to at least 21 MPa including the near-critical band; the tables reach 25 MPa. As supporting evidence, the NRC final safety evaluation report for the APR1400, Chapter 15 (ADAMS accession ML18176A051, read as machine-extracted text of the PDF; page numbers are the report's own) states: a POSRV open setpoint of "17.37 MPa (2,519.4 psia)" used in the CVCS-malfunction analysis, with basis "Set pressure + 2%" and reference to DCD Tier 2 Table 5.4.14-1 (p. 15-174); for that event "a peak RCS pressure of 18.33 MPa (2,659 psia)" (p. 15-172); for the loss of condenser vacuum "a RCS maximum pressure of 193.0 kg/cm2A (2,745 psia)" against "the design limit of 193.34 kg/cm2A (2,750 psia)", described as 110 percent of the RCS design pressure (pp. 15-102, 15-103), i.e. 18.93 and 18.96 MPa; and for the feedwater line break with loss of offsite power a peak RCS pressure "slightly above 110 percent, but remained below 120 percent" (p. 15-113), i.e. below 20.7 MPa if the design pressure is 2,500 psia (inferred from 2,750/1.1, not read). All of these lie above 16.53 MPa and below 21 MPa. **Not verified:** the APR1400 DCD itself (Tier 2 §5.2.2, Table 5.4.14-1, Chapter 15) could not be read (the NRC document server refused the download), so no DCD value is quoted here; the nominal POSRV set pressure in particular is not verified. The 21 MPa requirement stands as a design margin independent of these numbers.

**Remark R2.6 (is the BN requirement met?).** Partly. (i) Hyperbolicity is met on a far larger set than the physically meaningful one, because of P2.1. (ii) Physical fidelity is established only in the windows above. (iii) No IF97 equation below 623.15 K represents the approach to the spinodal. A BN computation in which the liquid crosses $p_{lo}(T)$ is therefore a statement about the relaxation closure being too slow, and it is flagged by the status, not silently computed (§10). (iv) For subcooled vapour the limiting factor is the caloric uncertainty R2.4, and below 10 MPa the use of eq. 15 outside its stated validity (§2.1), not the surrogate. (v) Near the critical point region 3 is analytic while the real fluid is not (§10.4).

## 3. Candidate (A): entropy $s(\rho,e)$ as fundamental relation

**Definition D3.1.** Given $s(\rho,e)\in C^2$ with $s_e>0$, write $\tilde s(v,e)=s(1/v,e)$ and define

$$T=\frac1{s_e},\qquad p=T\,\tilde s_v=-\frac{\rho^2s_\rho}{s_e},\qquad g=e+\frac p\rho-Ts,\qquad c_v=-\frac{s_e^2}{s_{ee}},\qquad \Gamma=vT(\tilde s_{ve}-p\,\tilde s_{ee}).$$

This is the Gibbs relation $ds=T^{-1}de+pT^{-1}dv$ read as a definition (Callen 1985; chapter numbers *[unverified]*).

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

**Remark R3.4 (conservative variables with momentum).** Concavity of $\rho s$ in $(\rho,\rho u,\rho E)$ for $T>0$ is equivalent to concavity in $(\rho,\rho e)$; this is the standard statement that $-\rho s$ is a convex mathematical entropy of the Euler equations (Godlewski & Raviart 1996; Menikoff & Plohr 1989 for the thermodynamic side; *[unverified]*: the place in either source was not looked up). T2 uses it; nothing here depends on it.

**Remark R3.5 (hyperbolic but unstable).** The converse of P3.3(3) fails: between the isothermal spinodal ($\kappa_T^{-1}=0$) and the adiabatic spinodal ($c^2=0$) one has $\det H<0$ and $c^2>0$. Exact example (`t3_identities.py`): van der Waals with $c_v=4$ in reduced units at $\rho=\rho_c$, $T=0.9T_c$: $(\partial p/\partial\rho)_T=-3/5$, $\det H=-50/243$, $c^2=3$. Region 3 of IF97 behaves the same way across its whole loop (§2.5). For BN this means: hyperbolicity is the weaker requirement and is what the surrogate must guarantee; thermodynamic stability of each phase is what the *entropy-production* argument of T2 uses (concavity enters the sign of relaxation terms), and it fails inside a loop.

**Proposition P3.4 (structural consistency).** For any $s\in C^2$ with $s_e>0$, the quantities of D3.1 satisfy $dg=v\,dp-s\,dT$, $de=T\,ds-p\,dv$ and the Maxwell relations identically. In particular a surrogate $s_N$ of any accuracy defines an exactly consistent (different) fluid.

*Proof.* $de=T\,ds-p\,dv$ is D3.1. Then $dg=de+p\,dv+v\,dp-T\,ds-s\,dT=v\,dp-s\,dT$. Maxwell relations are symmetry of the Hessians. $\square$ (Symbolic: `t3_identities.py` P3.4. Numerical on a deliberately coarse fit, $N=8$, with 0.3 % error in $c^2$: analytic $c^2$ equals the finite-difference isentropic $dp/d\rho$ of the same surrogate to $1.0\times10^{-8}$, Gibbs–Duhem holds to $3.4\times10^{-9}$, and the Jacobian and third-derivative outputs equal central differences to $6.1\times10^{-10}$, `t3_surrogate_fit.py`.)

**Jacobian entries for (A).** From D3.1,

$$T_\rho=-\frac{s_{\rho e}}{s_e^2},\quad T_e=-\frac{s_{ee}}{s_e^2},\quad p_\rho=-\frac{2\rho s_\rho}{s_e}-\frac{\rho^2s_{\rho\rho}}{s_e}+\frac{\rho^2s_\rho s_{\rho e}}{s_e^2},\quad p_e=-\frac{\rho^2s_{\rho e}}{s_e}+\frac{\rho^2s_\rho s_{ee}}{s_e^2},$$

$$g_\rho=\frac{p_\rho}\rho-s\,T_\rho,\qquad g_e=\frac{p_e}\rho-s\,T_e,\qquad c^2=p_\rho+\frac{p\,p_e}{\rho^2}.$$

Derivatives of $c^2$ require the 3-jet of $s$. With the default $m_F=2$ (§9, D-4) they are regular outputs: $(c^2)_\rho$, $(c^2)_e$. In the prototype all outputs are obtained by a truncated bivariate Taylor algebra (total order 3) applied to D3.1/P3.2, which replaces hand-written chain rules (checked against sympy to $1.1\times10^{-15}$, `t3_extension.py`).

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

Measured (`t3_surrogate_fit.py`, tolerance $10^{-13}$, degrees of §11.4): mean (max) iterations for start errors 0.1 / 1 / 5 / 15 / 30 K are 2.00 (2) / 2.90 (3) / 3.00 (3) / 3.00 (3) / 3.13 (4) on the hot liquid patch, 2.05 (3) / 2.64 (3) / 3.08 (4) / 3.30 (4) / 3.64 (5) on the dense vapour patch and 2.00 (2) / 3.00 (3) / 3.14 (4) / 3.71 (4) / 4.23 (5) on the liquid side of region 3; no state was returned `invalid`. With $N=8$ some states are rejected: an under-resolved fit can violate $c_v>0$ locally.

**Remark R4.4 (three hazards specific to (B)).**
1. *Inexact inner solve.* Stopping at residual $r$ perturbs $T$ by $r/c_v$ and every output accordingly, as a non-smooth function of the input (the iteration count changes). The inner tolerance must sit at rounding level; derivatives must come from P4.2 at the converged $T$, never from differentiating the iteration.
2. *Thin bands.* On the liquid band the admissible $T$-interval at fixed $\rho$ is only 20–40 K wide (band half-width in $\ln\rho$ divided by $\alpha_v$), so iterates of the inner Newton leave the patch for start errors of a few kelvin and run through the extension of §10 by design. The iteration never clips: an iterate that is `invalid` halves the step (at most 8 times), and a solve that does not converge returns `invalid` (§10.2).
3. *Loop regions.* Where $c_v$ changes sign the implicit function ceases to exist; (A) has the analogous singularity $s_{ee}=0$, so this is not a difference between the candidates.

## 5. (A) and (B) are the same thermodynamics; what differs

Both are Legendre-equivalent complete EOS (P4.2). They differ only numerically:

| | (A) $s(\rho,e)$ | (B) $f(\rho,T)$ |
|---|---|---|
| evaluation from $(\rho,e)$ | direct | inner Newton, 2–3 iterations typical, 5 at most in the tests |
| derivative order for $p,T,g$ / $c^2$ / $\nabla c^2$ | 1 / 2 / 3 | 1 / 2 / 3 (plus IFT algebra) |
| native IF97 form | none (regions 1, 2 need a 2D inversion offline) | region 3; regions 1, 2 need a 1D inversion offline |
| saturation sensitivity (P7.3) | $-T\,\delta s$ | $\delta f$ |
| out-of-patch behaviour | one evaluation of the extension | iterates travel through the extension; non-convergence is `invalid` |
| natural blend coordinate along the liquid chain | $e$ | $T$ (a different blended fluid in the region 1 → 3 band, R9.6) |
| state carried between residual evaluations | none | optional warm-start $T$ per node (§11) |
| energy consistency | $e$ is an input, exact | $e$ reproduced to inner tolerance |

Offline inversions are irrelevant to the comparison (the reference implementation's $T(\rho,e)$ round-trips to $4.4\times10^{-14}$; its inner Newton may take tens of iterations, and region-3 $\rho(p,T)$ costs about 10 ms per call, so region-3 fitting data are generated on $(\rho,T)$ grids). Only (B)'s *online* inversion enters the cost model (§12.3).

## 6. Chebyshev approximation: from the potential to its derivatives

Throughout, $x\in[-1,1]$, $f=\sum_{k\ge0}a_kT_k$, $f_N$ the truncation, $p_N$ the interpolant in the $N+1$ Chebyshev–Gauss–Lobatto points, $E_\rho$ the Bernstein ellipse with foci $\pm1$ and semi-axis sum $\rho>1$.

**Proposition P6.1 (cited: Trefethen, ATAP; theorem numbers 8.1, 8.2, 4.2, 15.2 recalled, *[unverified]* against the text).** If $f$ is analytic in $E_\rho$ with $|f|\le M$ there, then $|a_k|\le2M\rho^{-k}$ ($k\ge1$), $\|f-f_N\|_\infty\le2M\rho^{-N}/(\rho-1)$, $\|f-p_N\|_\infty\le4M\rho^{-N}/(\rho-1)$. The interpolant's coefficients are the aliased sums of the $a_k$: $T_k$ and $T_{k'}$ coincide on the grid for $k'=|((k+N)\bmod 2N)-N|\le N$. The Lebesgue constant satisfies $\Lambda_N\le\frac2\pi\log(N+1)+1$.

**Proposition P6.1b (cited: V. A. Markov's inequality).** For a polynomial $q$ of degree $\le N$, $\|q^{(m)}\|_\infty\le T_N^{(m)}(1)\,\|q\|_\infty$, with
$T_N^{(m)}(1)=\prod_{j=0}^{m-1}\dfrac{N^2-j^2}{2j+1}$, i.e. $N^2$, $N^2(N^2-1)/3$, $N^2(N^2-1)(N^2-4)/15$ for $m=1,2,3$ (Rivlin, *Chebyshev Polynomials*; section *[unverified]*; the formula for $T_N^{(m)}(1)$ is checked in exact arithmetic in `t3_cheb_derivative_error.py`). In particular $\|T_k^{(m)}\|_\infty=T_k^{(m)}(1)$.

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

**Remark R6.5 (edges).** Derivative errors concentrate at the patch edges (measured at $N=16$: edge/interior ratio 4 for $m=1$, 26 for $m=2$ with interior $=[-0.8,0.8]$), in line with Bernstein's inequality $|q'(x)|\le N(1-x^2)^{-1/2}\|q\|_\infty$ (cited from memory, source location *[unverified]*; not used in any proof). Overlapping patches blended by weights that vanish at the edges (§9) remove exactly the worst part.

**Remark R6.6 (optimal patch width).** Shrinking a patch increases $\rho$ (faster truncation decay) but multiplies the noise floor by $(2/\Delta)^m$. Measured for $g=1+\ln t$, $N=12$, relative noise $10^{-13}$: the second-derivative error is $9.9\times10^{-6}$, $9.5\times10^{-9}$, $3.9\times10^{-8}$, $6.5\times10^{-7}$ at $\Delta=0.8$, $0.4$, $0.2$, $0.05$. For the liquid band the relevant width is the band width in $\ln\rho$ (0.012–0.06), so the floor is visible in the fits (§11.4, cold liquid patch): for $N\ge16$ the $c^2$ error stops improving at $10^{-7}$–$7\times10^{-7}$, and the third-derivative error has a minimum and then *grows* with $N$: (A) $2.9\times10^{-4}$ at $N=12$, $3.8\times10^{-2}$ at $N=36$; (B) $1.8\times10^{-4}$ at $N=12$, $1.7\times10^{-2}$ at $N=36$. Raising the degree beyond need damages the Jacobian's smoothness; the build rule is the smallest $N$ meeting the tolerance table.

**Consequence for the source data.** $\delta$ is the accuracy of the *reference values at the nodes*, including the offline inversion to $(\rho,e)$ or $(\rho,T)$. The inversions must be converged to rounding, and the reference evaluator must not lose digits by cancellation (PR #25's $T\,\partial_T=-\tau\partial_\tau$ formulation addresses this).

## 7. From fit errors to physics

Write $\delta(\cdot)$ for surrogate minus exact at the same $(\rho,e)$.

**Proposition P7.1 (first-order error of $c^2$).** With $w=(1,-p)^{\mathsf T}$ and $\delta H$ the error of $\mathrm{Hess}_{(v,e)}\tilde s$,

$$\delta c^2=-v^2T\,w^{\mathsf T}\delta H\,w+c^2\frac{\delta T}T+2v\,\Gamma\,\delta p+O(\delta^2),\qquad\delta T=-T^2\delta s_e,\quad\delta p=T\,\delta\tilde s_v-pT\,\delta s_e .$$

*Proof.* Differentiate $c^2=-v^2T\,w^{\mathsf T}Hw$; $\delta w=(0,-\delta p)$ and $w^{\mathsf T}H(0,1)^{\mathsf T}=\tilde s_{ve}-p\tilde s_{ee}=\Gamma/(vT)$. $\square$ (`t3_identities.py`, P7.1.)

**Proposition P7.2 (hyperbolicity margin).** Let $c^2\ge c_{min}^2>0$ on $\mathcal D_k$ and let the surrogate satisfy $|\delta c^2|\le\theta\,c_{min}^2$ there, $\theta<1$. Then $\tilde c^2\ge(1-\theta)c_{min}^2>0$ on $\mathcal D_k$, the phase characteristic speeds $u_k$, $u_k\pm\tilde c_k$ are real, and $|\tilde c/c-1|\le\theta/(1+\sqrt{1-\theta})$.

*Proof.* Immediate. $\square$ On the domains of D2.5, $c_{min}\approx477$ m/s (region-1 liquid), $\approx400$ m/s (eq. 15 vapour) and 313 m/s (region 3, near-critical; `t3_domain.py`); loss of hyperbolicity through fit error would need $\theta\sim1$, about four orders of magnitude above the targets below. In the transition bands the deviation is the inter-equation mismatch, $\theta\le1.6\times10^{-2}$ (R9.6). Hyperbolicity is threatened by leaving $\mathcal D_k$, not by the fit.

**Proposition P7.3 (saturation line of a surrogate pair).** Let liquid and vapour be described by potentials perturbed by $\delta s_l,\delta s_v$ (A) or $\delta f_l,\delta f_v$ (B). The full relaxation equilibrium $p_l=p_v$, $T_l=T_v$, $g_l=g_v$ is the Maxwell line of the perturbed potentials, and at fixed pressure

$$\delta T_{sat}=\frac{\delta g_v-\delta g_l}{s_v-s_l}+O(\delta^2),\qquad\delta g\big|_{p,T}=-T\,\delta s\big|_{\rho,e}\ \text{(A)},\qquad\delta g\big|_{p,T}=\delta f\big|_{\rho,T}\ \text{(B)},$$

with the errors evaluated at the unperturbed saturation states; at fixed temperature $\delta p_{sat}=-(\delta g_v-\delta g_l)/(v_v-v_l)$. No derivative error enters at first order.

*Proof.* $g(p,T)=\mathrm{ext}_{(v,e)}\,[\,e+pv-T\tilde s(v,e)\,]$: the stationarity conditions are $p=T\tilde s_v$, $1=T\tilde s_e$. By the envelope theorem the derivative of the extremal value with respect to a parameter of $\tilde s$ is the partial derivative at fixed $(v,e)$, i.e. $-T\,\delta s$. Likewise $g(p,T)=\mathrm{ext}_v[f(v,T)+pv]$ gives $\delta f$. Then linearise $g_v-g_l=0$ using $\partial_T(g_v-g_l)=-(s_v-s_l)$, $\partial_p(g_v-g_l)=v_v-v_l$. $\square$

Measured (`t3_surrogate_fit.py`, eight saturation states from 280 to 590 K, both candidates, solving the four equilibrium equations with the surrogate pair): with all degrees set to 12 the actual shift agrees with the prediction within 10 % at every state and to three digits wherever the shift exceeds $10^{-5}$ K (e.g. (A), 280 K: $+5.247\times10^{-5}$ K actual, $+5.262\times10^{-5}$ K predicted). With the degrees of §11.4 the largest shift is $4\times10^{-7}$ K. For region 3 (both phases above 623.15 K) the shift against the region-3 Maxwell line is at most 0.004 mK at 630 and 640 K and 0.009 mK at 645 K; towards the critical point the formula degenerates ($s_v-s_l\to0$), see §10.4.

**Definition D7.4 (what "saturation" means in this code; decision D-5).** The model's saturation line is the Maxwell line of the two phase potentials, not the region-4 equation. Three different lines must be kept apart:

1. *Regions 1/2 Maxwell line vs region 4* (IF97's own inconsistency, 273.16–623.15 K): up to $6.9\times10^{-5}$ in $p_{sat}$; up to 11.5 J/kg in $g$, attained at 369 K where it corresponds to 1.9 mK; up to 3.5 mK in $T_{sat}$, attained at 623.15 K where the $g$ defect is 5.05 J/kg (`t3_metastable_limits.py` prints the two maxima; their locations are from the review's 701-point scan). PR #25 reports the same 11.5 J/kg and a Clausius–Clapeyron defect up to $1.27\times10^{-3}$.
2. *Surrogate pair vs regions 1/2 Maxwell line, single-equation zones*: fit error only, $\le4\times10^{-4}$ mK (above).
3. *Surrogate pair vs regions 1/2 Maxwell line, transition bands* ($T_{sat}\ge605$ K for the liquid, $\rho''\ge100$ kg/m³ for the vapour): the model line follows the blended equations and leaves the regions-1/2 line by $-0.6$ / $-2.9$ / $-3.2$ mK (A) and $-0.3$ / $-2.1$ / $-3.1$ mK (B) at 610 / 616 / 621 K. This is inter-equation mismatch of the same size as item 1 (region 4 differs by $-1.8$ / $-2.8$ / $-3.4$ mK at these states), not fit error, and it differs between the candidates because their liquid blends differ (R9.6).

Consequences: (a) saturated initial and boundary states must be computed from the surrogate pair, otherwise every "saturated" state starts with a spurious Gibbs imbalance of up to 11.5 J/kg; (b) comparisons against steam-table saturation data carry the floor of item 1; (c) fit accuracy far beyond that floor buys nothing physically.

**Tolerances (decision D-1).** These are approximation targets for the tables against IF97, checked offline when a table is built. They are not solver settings: by `PLAN.md` D16 the nonlinear solver runs with KINSOL's default tolerances and no hand-picked gates, and nothing below enters it. Each row states what it guarantees and how its value is derived; no row is a proxy for another.

| Quantity | Tolerance on $\mathcal D_k$ (single-equation zones) | What it guarantees | Derivation of the value | Order |
|---|---|---|---|---|
| $g$ | $\lvert\delta g\rvert\le\tfrac12\,(s_v-s_l)(T)\cdot0.35$ mK: 1.42 / 0.64 / 0.34 / 0.25 J/kg at 300 / 500 / 600 / 623.15 K; evaluated at each state's own $T$ (above $T_c$: the 623.15 K value) | by P7.3 at the same state, $\lvert\delta T_{sat}\rvert\le0.35$ mK even when both phases are at the limit with opposite signs; nothing else | 0.35 mK is one tenth of IF97's own largest $T_{sat}$ inconsistency (3.5 mK, D7.4 item 1) | 0 |
| $T$ | $\lvert\delta T\rvert\le1$ mK | temperature-relaxation driving force | below IF97's own inconsistencies in $T$: 3.5 mK on the saturation line, 0.1 K between regions 1 and 3 in the transition band (R9.6) | 1 |
| $p$ | $\lvert\delta p\rvert\le10^{-6}\rho c^2$ (≈2 kPa liquid, ≈$10^{-6}p$ vapour) | pressure-relaxation driving force | $\delta p=\rho c^2\,\delta\rho/\rho$: equivalent to a density error of $10^{-6}$, a factor 36 below the region 1/3 density mismatch ($3.6\times10^{-5}$, §2.5) | 1 |
| $c^2$ | relative $10^{-4}$ | wave speeds; hyperbolicity margin through P7.2 ($\theta=10^{-4}$) | a factor 60 below the region 1/3 mismatch in $c^2$ ($6.0\times10^{-3}$) and 10 below the eq. 15/eq. 18 mismatch ($1.0\times10^{-3}$, §2.4) | 2 |
| $c_v$ | relative $10^{-4}$ | with the $c^2$ and $p$ rows, both directions of the Hessian (P3.3: $c_v$ and $\kappa_T$); concavity margin | a factor 39 below the region 1/3 mismatch in $c_v$ ($3.9\times10^{-3}$) | 2 |
| $\nabla c^2$ | $\max\big(\lvert\delta(\rho\,\partial_\rho c^2)\rvert,\ \lvert\delta(c_vT\,\partial_ec^2)\rvert\big)\le5\times10^{-2}\,c^2$ | third derivatives of the potential: accuracy of the Jacobian of a residual containing a wave speed (P9.3) | not derived from IF97 (which has no third-derivative accuracy statement): set at the level of the deviation the transition bands impose on second derivatives anyway (5.1 %, R9.6); to be confirmed or tightened by benchmark metric M6 | 3 |
| interface jumps | none (blend, §9) | Newton, §9 | structural | — |

A flat tolerance "1 J/kg" on $g$, as in the first version, would allow $\lvert\delta T_{sat}\rvert=2/(s_v-s_l)$: 0.25 / 0.55 / 1.03 / 1.40 mK at 300 / 500 / 600 / 623.15 K, up to four times the intended 0.35 mK. The $g$ row is therefore tied to the local $s_v-s_l$, and the script asserts the pair ($\lvert\delta g_l\rvert$, $\lvert\delta g_v\rvert$ within tolerance *and* $\lvert\delta T_{sat}\rvert\le0.35$ mK at the same saturation state).

The scaling of the third-derivative row uses the natural increments $\rho$ (density) and $c_vT$ (energy), so that the two components are comparable relative changes of $c^2$.

Which row binds differs by patch (§11.4): $c_v$ on the dilute vapour patch, $g$ on the dense vapour patch, several rows together on the liquid patches. At equal $N$ the relative error of $c^2$ exceeds that of $p/(\rho c^2)$ by a factor 26–575 (hot liquid and both eq. 15 patches, $N=12,16,20$). The tolerances apply to single-equation zones; in the transition bands the deviation from either equation is the mismatch itself (R9.6) and the requirement there is stability and smoothness.

## 8. Patches and transformed variables

### 8.1 Where the potentials are analytic

**Proposition P8.2 (singularities seen by the fit).**
1. If $f(\rho,T)$ is analytic near a real point with $0<|c_v|<\infty$, then $(\rho,T)\mapsto(\rho,e)$ is locally bi-analytic there and $s(\rho,e)$ is analytic. The mechanical spinodal ($\kappa_T^{-1}=0$) is *not* a singularity of $f(\rho,T)$ or $s(\rho,e)$.
2. If the phase is given as $g(p,T)$, then $s(\rho,e)$ and $f(\rho,T)$ are analytic where $g$ is analytic and $v\kappa_Tc_v\ne0$ resp. $v\kappa_T\ne0$; at the fold of P2.1 the map $(p,T)\mapsto(\rho,e)$ is not locally invertible.

*Proof.* Analytic inverse function theorem with the Jacobians $c_v$ (case 1) and $-v\kappa_Tc_v$, $g_{pp}$ (case 2, P2.1). $\square$

So for regions 1 and 2 the nearest candidate singularities are the folds of §2.3–2.4 (and $\rho\to0$ for the vapour), and for region 3 nothing on the real axis inside its loop. The Bernstein parameters of real patches were not determined analytically; the measured errors and coefficient tails in §11.4 are the working numbers.

### 8.2 Coordinates

Four transformations are used, all analytic and explicit, so the surrogate remains a single smooth function of $(\rho,e)$ and P3.4 applies.

* **Logarithmic density** $q=\ln\rho$: moves the $\rho\to0$ singularity to infinity; the eq. 15 vapour table spans $\Delta q=\ln(100/0.004)=10.1$.
* **Linear density with the logarithm carried** (region 3): the region-3 equation is $f=RT\,[\,n_1\ln\delta+\text{polynomial in }\delta,\tau\,]$ with $n_1=1.0658070028513$, so the patches use $\rho$ itself and carry $n_1RT\ln\rho$ (for (A): $-n_1R\ln\rho$) analytically. For (B) the remainder is a polynomial of degree 11 in $\rho$, which is why $N=12$ reproduces region 3 to rounding (§11.4).
* **Ideal part carried analytically** (vapour): fit $\sigma=s+R\ln\rho$ for (A) and $\varphi=f-RT\ln\rho$ for (B). In the dilute limit $\sigma$ depends on $e$ only and $\varphi$ on $T$ only.
* **Sheared bands.** The liquid occupies a thin curved band of the $(\rho,e)$ plane ($\ln\rho$ half-width 0.006–0.03 over an energy range of 1.3 MJ/kg); an axis-parallel rectangle would contain states at GPa pressures or beyond the fold. With $z=e$ or $T$:

$$y=\frac{z-z_0}{h},\qquad x=\frac{q-a(y)}{w(y)}\quad\text{(liquid: sheared in }q),\qquad\text{or}\qquad x=\frac{q-q_0}{h},\quad y=\frac{z-a(x)}{w(x)}\quad\text{(vapour: sheared in }z),$$

with $a$, $w$ Chebyshev series of low degree (centre and half-width of the band, fitted once to the boundary curves of $\mathcal D_k$; the vapour needs shear in $z$ because $e''$ is not monotone along the saturation line).

**Remark R8.3 (band curves).** The degrees of $a$, $w$ are kept low on purpose (10 liquid, 6 vapour, 12 region 3 in the prototype) and the fitted curves are shifted outward by their fit residual, so that the patch contains the claimed domain. Low degree keeps the curves well away from zero and makes the positivity gate of the extension (P10.3) easy to meet. The band curves are stored Chebyshev series on $[-1,1]$ and are never evaluated outside it (§10).

**Proposition P8.1 (chain rule through the patch map).** For $\Psi(q,y)=S(x(q,y),y)$ with $x=(q-a(y))/w(y)$:

$$x_q=\frac1w,\quad x_y=-\frac{a'+xw'}w,\quad x_{qy}=-\frac{w'}{w^2},\quad x_{yy}=-\frac{a''+xw''+2x_yw'}w,$$

$$\Psi_q=S_xx_q,\quad\Psi_y=S_xx_y+S_y,\quad\Psi_{qq}=S_{xx}x_q^2,\quad\Psi_{qy}=S_{xx}x_qx_y+S_{xy}x_q+S_xx_{qy},\quad\Psi_{yy}=S_{xx}x_y^2+2S_{xy}x_y+S_{yy}+S_xx_{yy},$$

and for the density, $\partial_\rho=\rho^{-1}\partial_q$, $\partial_\rho^2=\rho^{-2}(\partial_q^2-\partial_q)$. *Proof:* differentiate $xw=q-a$ twice. $\square$ (`t3_identities.py`, P8.1.)


## 9. Patch continuity and Newton

**Remark R9.1 (independent patches break Newton).** If two patches are switched at an interface, every derived quantity jumps there by its fit error $\eta$. A residual whose root falls into the jump has no root (upward jump) or two (downward jump). Measured on a scalar model (`t3_patch_continuity.py`, $\eta\approx9\times10^{-5}$): Newton cycles with $\min|F|\ge0.3\,\eta$ after 40 iterations in the first case and returns start-dependent answers $6\times10^{-5}$ apart in the second. With KINSOL's default tolerances (D16) the solver cannot be told to stop above such a jump; the jump must not exist.

**Proposition P9.2 (partition-of-unity blend of potentials, one variable).** Let $\psi_1,\psi_2$ approximate $\psi$ on an overlap $\Omega$, let $\omega\in C^r(\Omega)$, $0\le\omega\le1$, and $\psi_b=\omega\psi_1+(1-\omega)\psi_2$. Then

1. $\psi_b$ is a single potential, so P3.4 holds for it; it joins $\psi_1$ (resp. $\psi_2$) with $r$ continuous derivatives where $\omega-1$ (resp. $\omega$) vanishes to order $r$.
2. $\psi_b-\psi=\omega(\psi_1-\psi)+(1-\omega)(\psi_2-\psi)$ and for a derivative $\partial^m$ in one variable $z$

$$|\partial^m(\psi_b-\psi)|\le\max_i|\partial^m(\psi_i-\psi)|+\sum_{k=1}^m\binom mk\|\partial^k\omega\|_\infty\big(|\partial^{m-k}(\psi_1-\psi)|+|\partial^{m-k}(\psi_2-\psi)|\big).$$

*Proof.* Leibniz rule applied to $\psi_b-\psi=(\psi_2-\psi)+\omega(\psi_1-\psi_2)$. $\square$ (Bound checked on the scalar model; Newton on the blend converges quadratically in 4 iterations where the switched version stagnates.)

**Proposition P9.3 (Lipschitz Jacobian; decision D-4).** Let the residual $F$ depend on the EOS through derivatives of the potential up to order $m_F$ ($m_F=1$ if only $p,T,g$ enter; $m_F=2$ if a sound speed enters, e.g. through wave-speed estimates or the low-Mach fluctuation scaling). Then $F\in C^1$ if the potential is $C^{m_F+1}$ in the states visited, and $F'$ is Lipschitz with constant $\gamma\le C\,\sup\|D^{m_F+2}\psi\|$ if the potential is piecewise $C^{m_F+2}$ with $C^{m_F+1}$ joins. With $\beta=\|F'(x_0)^{-1}\|$, $\eta=\|F'(x_0)^{-1}F(x_0)\|$, the Newton–Kantorovich condition $\beta\gamma\eta\le\frac12$ then gives local quadratic convergence (Kantorovich theorem as in Ortega & Rheinboldt or Deuflhard; theorem numbers *[unverified]*).

*Proof.* Chain rule. $\square$

**Default $m_F=2$** (lead ruling). Hence: the potential is $C^3$ everywhere it is defined; blend weights are $C^3$ (septic smoothstep); the extension has order $r=3$; the evaluation returns the 3-jet, so $(c^2)_\rho$, $(c^2)_e$ are outputs and an analytic Jacobian of a residual containing wave speeds is available. Fourth derivatives exist piecewise and are bounded (polynomials), which gives the Lipschitz constant; their size is controlled only indirectly, through the third-derivative row of §7 and R6.6. With a merely $C^{m_F}$ potential, $F$ would be piecewise smooth and only semismooth-Newton theory would apply; not pursued.

**Blend weights as Chebyshev series (D15).** With $t\in[-1,1]$ across a band, the smoothsteps are odd about $1/2$ and have the exact Chebyshev forms

$$W_5(t)=\tfrac12+\tfrac{75}{128}T_1-\tfrac{25}{256}T_3+\tfrac{3}{256}T_5,\qquad W_7(t)=\tfrac12+\tfrac{1225}{2048}T_1-\tfrac{245}{2048}T_3+\tfrac{49}{2048}T_5-\tfrac{5}{2048}T_7,$$

with $W(-1)=0$, $W(1)=1$, $W(t)+W(-t)=1$, and derivatives up to order 2 ($W_5$) resp. 3 ($W_7$) vanishing at $t=\pm1$. These equal $10u^3-15u^4+6u^5$ and $35u^4-84u^5+70u^6-20u^7$ at $u=(t+1)/2$; the monomial forms are not stored or evaluated. Over a band of width $L$ in the blend coordinate: $\|W'\|L,\ \|W''\|L^2,\ \|W'''\|L^3=1.875,\ 5.7735,\ 60$ ($W_5$) and $2.1875,\ 7.5132,\ 52.5$ ($W_7$). (Exact rational identities, end conditions and maxima: `t3_blend.py`; the forms proposed in the review are confirmed.) The tables store the coefficient array of $W_7$; derivatives are derivatives of that series.

**Definition D9.4 (phase table: chain of patches with 2D blend).** A phase table is an ordered chain of patches $P_1,\dots,P_n$ along **one physical blend coordinate** $\zeta$, the same for the whole chain:

* liquid: $\zeta=e$ for (A), $\zeta=T$ for (B) — the independent variable of the potential, so that the weight is a function of the potential's own arguments;
* vapour: $\zeta=\ln\rho$ for both candidates.

Consecutive patches overlap; inside each overlap a band $[\zeta_i^-,\zeta_i^+]$ is declared (table data). With $t=(2\zeta-\zeta_i^--\zeta_i^+)/(\zeta_i^+-\zeta_i^-)$ and $\omega_i=1-W_7(t)$,

$$\psi(\rho,z)=\begin{cases}\psi_i&\zeta_{i-1}^+\le\zeta\le\zeta_i^-\quad\text{(pure zone }i)\\ \omega_i\,\psi_i+(1-\omega_i)\,\psi_{i+1}&\zeta_i^-<\zeta<\zeta_i^+\quad\text{(blend zone }i)\end{cases}$$

where $\psi_i$ is the *physical* potential of patch $i$ (ideal or logarithmic part added, so that the blended objects are the same function). Properties: (i) the support of each weight's variation is exactly its band, a strip $\{\zeta_i^-<\zeta<\zeta_i^+\}$ across the full width of the table in the other coordinate; bands do not intersect, so at most two patches are active and there are no corner weights; (ii) $\omega_i$ depends on $(\rho,z)$ only through $\zeta$, so $\nabla\omega_i=W_7'(t)\,t_\zeta\,\nabla\zeta$ and higher derivatives follow from the chain rule for the series $W_7$ ($\nabla\zeta$ is $(0,1)$ or $(1/\rho,0)$); (iii) in the direction transverse to $\zeta$ both patches cover the band inside $[-1,1]$ on the claimed domain, and beyond it each uses its own extension (§10); (iv) the status of a blended evaluation is the worse of the two patch statuses. Bands in the prototype: liquid $T\in[430,460]$ K (region 1 | region 1) and $[605,623.15]$ K (region 1 → 3); vapour $\rho\in[3,6]$ kg/m³ (eq. 15 | eq. 15) and $[100,125]$ kg/m³ (eq. 15 → region 3). The band positions are table geometry, fixed when the table is built.

Measured (`t3_blend.py`, four bands, both candidates): value and all derivatives up to order 3 are continuous at both ends of every band (largest relative jump over a step of $2\times10^{-7}$ band widths: $1.7\times10^{-5}$, consistent with a bounded fourth derivative); the blended tables satisfy the Maxwell symmetry to $1.0\times10^{-14}$.

**Proposition P9.5 (full Hessian across a blend).** Let $\Delta=\psi_1-\psi_2$ and $\psi_b=\omega\psi_1+(1-\omega)\psi_2$ in any coordinates. Then

$$\mathrm{Hess}\,\psi_b=\omega\,\mathrm{Hess}\,\psi_1+(1-\omega)\,\mathrm{Hess}\,\psi_2+\nabla\omega\otimes\nabla\Delta+\nabla\Delta\otimes\nabla\omega+\Delta\,\mathrm{Hess}\,\omega,$$

$$\big\|\mathrm{Hess}\,\psi_b-\big(\omega\,\mathrm{Hess}\,\psi_1+(1-\omega)\,\mathrm{Hess}\,\psi_2\big)\big\|_F\le2\,|\nabla\omega|\,|\nabla\Delta|+\|\mathrm{Hess}\,\omega\|_F\,|\Delta| .$$

Consequences for stability (P3.3: $\tilde s$ concave in $(v,e)$ iff $\rho s$ concave in $(\rho,\rho e)$ iff $c_v>0$ and $\kappa_T>0$):

1. A convex combination of negative-definite Hessians is negative definite. Concavity of the blend can be lost only through the last three terms, which are of the size of the mismatch $\Delta$ and its gradient, amplified by $2.19/L$ and $7.51/L^2$.
2. If $\omega$ depends on one coordinate only, the correction has no component in the pure second derivative of the *other* coordinate. For (B) with $\omega(T)$: $f_{\rho\rho}$ of the blend is the convex combination, so $(\partial p/\partial\rho)_T$ (hence $\kappa_T$) carries no blend penalty, and $c_v=-Tf_{TT}$ carries all of it. With $\omega(\rho)$ (vapour, both candidates): $f_{TT}$ resp. $s_{ee}$ is the convex combination, so $c_v$ carries no penalty and $\kappa_T$ does.
3. For (A) with $\omega(e)$ the penalty sits in $s_{ee}$ and $s_{\rho e}$ in the variables $(\rho,e)$; mapped to $c_v$ and $\kappa_T$ both are affected, because $\kappa_T$ involves $\det H$ (P3.3(1)).
4. A blend of the entropies in $e$ and a blend of the Helmholtz energies in $T$ of the same two fluids are different functions at first order in the mismatch; with a weight in $\rho$, which is an argument of both potentials, the two blends are Legendre transforms of each other up to second order in the mismatch.

*Proof.* Product rule on $\psi_b=\psi_2+\omega\Delta$; Cauchy–Schwarz for the bound. (2)–(3): the correction terms contain a factor $\nabla\omega$ or $\mathrm{Hess}\,\omega$ in every entry except those with no derivative of $\omega$. (4): at fixed $\rho$ the weight is a constant and the two potentials of each patch are exact Legendre transforms; the Legendre transform of a convex combination differs from the convex combination of transforms at second order in the difference of the functions. With $\omega(e)$ vs $\omega(T)$ the weights themselves differ by $W'\cdot(T_1-T_2)$-type terms at first order. $\square$

Measured (`t3_blend.py`): the identity holds to $2.8\times10^{-16}$ (relative) at every blend-zone state, the bound holds, and in every blend zone of both candidates $\mathrm{Hess}_{(\rho,\rho e)}(\rho s)$, computed from the outputs, is negative definite with $c^2>0$.

**Remark R9.6 (measured cost of the blends; replaces the estimates of the first version).**

*Own-patch blends* (same IF97 equation on both sides; $\Delta$ is fit error): deviation from the equation at most $3.1\times10^{-5}$ K in $T$, $7.5\times10^{-8}\rho c^2$ in $p$, $1.2\times10^{-5}$ in $c^2$, $1.3\times10^{-5}$ in $c_v$ — inside the tolerance table; $\det H$ ratio to the reference 1.0000.

*Transition bands* (two IF97 equations; $\Delta$ is their mismatch), maximum deviation of the blended table from the owning equation, and for comparison the mismatch of the two IF97 equations themselves at the same $(\rho,e)$ in the band:

| Band | | $\lvert\delta T\rvert$ [K] | $\lvert\delta p\rvert$ [kPa] | $\lvert\delta c^2\rvert/c^2$ | $\lvert\delta c_v\rvert/c_v$ | $\lvert\delta(\partial p/\partial\rho)_T\rvert$ rel. | $\det H/\det H_{ref}$ |
|---|---|---|---|---|---|---|---|
| liquid 605–623.15 K | (A), $\omega(e)$ | 0.125 | 24.8 | 1.1e-2 | 2.7e-2 | 5.1e-2 | 0.929–1.079 |
| | (B), $\omega(T)$ | 0.106 | 86.5 | 1.6e-2 | 2.2e-2 | 5.8e-3 | 0.977–1.023 |
| | region 3 − region 1 | 0.118 | 72.3 | 1.3e-2 | 1.5e-2 | 8.3e-3 | — |
| vapour 100–125 kg/m³ | (A), $\omega(\ln\rho)$ | 0.095 | 5.87 | 2.3e-3 | 2.6e-2 | 3.7e-2 | 0.938–1.007 |
| | (B), $\omega(\ln\rho)$ | 0.095 | 5.87 | 2.3e-3 | 2.6e-2 | 3.7e-2 | 0.938–1.007 |
| | region 3 − eq. 15 | 0.107 | 5.88 | 2.9e-3 | 2.6e-2 | 3.7e-2 | — |

Reading. (i) The blended tables stay within 6 % of the owning equation in every second-derivative quantity and $\det H$ stays within $[0.93,1.08]$ of it: no loss of concavity, and the margin is quantified in the full Hessian. (ii) Most of the deviation is the mismatch of the IF97 equations in the band, which any smooth transition must absorb; the blend adds a factor of at most 1.2 ($c^2$), 1.8 ($c_v$) and, for (A) in the liquid band only, 6.2 in $(\partial p/\partial\rho)_T$ (item 3 of P9.5; (B) has none there, item 2). (iii) In the vapour band the two candidates' blended fluids agree to $1.8\times10^{-5}$ in $c^2$ and $1.1\times10^{-5}$ in $c_v$; in the liquid transition band they are *different fluids at first order* ($1.5\times10^{-2}$ in $c^2$, $4.7\times10^{-2}$ in $c_v$, 0.13 K) — item 4. This matters for the benchmark (§11.1). (iv) Band placement is decisive: the present bands sit where the two equations are closest. A region-3 patch extended far below its range, tried first, gave 6 % in $c_v$ and 5 J/(kg K) in $s$. (v) The same reasoning applied to eq. 15 → eq. 18 ($|\Delta s|\le0.082$ J/(kg K), $|\Delta c_p|/c_p\le0.8$ % on the saturation line, growing to factors in $c_v$ at the 5 % moisture line, §2.4) shows that eq. 18 cannot be attached by a narrow band; it is not attempted (D-2).

## 10. Outside the table, status flag, spinodal and critical point

### 10.1 Why the first version failed

The first version clamped the reference coordinates and expanded the potential in a Taylor polynomial, but it computed the reference coordinate $x=(q-a(y))/w(y)$ with the band curves $a$, $w$ evaluated at the *unclamped* $y$. A Chebyshev series outside $[-1,1]$ grows like $T_n$ and has real roots: the fitted half-width $w$ of the liquid band vanished at $y=1.482$. `t3_extension.py` reproduces the review's finding on that patch: at $\rho=600$ kg/m³, $e=1797.06$ kJ/kg the old evaluation gave $x=+8.8$, $T=-333$ K, $p=-108$ MPa, $c^2<0$, and $T$, $p$ changed sign across a pole between 1816.86 and 1817.26 kJ/kg ($w$ root at $e=1817.06$ kJ/kg). The rule that follows is absolute: **no stored series is ever evaluated outside the interval on which it is declared.**

### 10.2 Definition

Notation for one patch: primary coordinate $u\in[-1,1]$ (affine in $z$ or in the density coordinate), band curves $a(u)$, $w(u)$, sheared coordinate $X=(\xi-a(u))/w(u)$ with $\xi$ the sheared physical coordinate, potential $S(X,u)=\sum c_{ij}T_i(X)T_j(u)$. Extension order $r=3$ ($=m_F+1$). For $|u|>1$ let $\sigma_u=\mathrm{sign}(u)$, $d_u=|u|-1$; likewise $\sigma_X$, $d_X$.

**Definition D10.1 (Chebyshev extension on declared intervals).** The table declares extension lengths $d_{max}^u$, $d_{max}^X$ per patch.

1. *Band curves.* For $0<d_u\le d_{max}^u$:
   $$a_{ext}(d_u)=\sum_{i=0}^r a^{(i)}(\sigma_u)\frac{(\sigma_ud_u)^i}{i!},\qquad w_{ext}\ \text{likewise}.$$
   These are polynomials of degree $r$ in $d_u$ on $[0,d_{max}^u]$. They are stored as Chebyshev series in $\tau_u=2d_u/d_{max}^u-1\in[-1,1]$ (four coefficients each, per side), obtained from the Chebyshev coefficients of $a$, $w$ by two exact linear maps: the edge-jet matrix $E_{i k}=T_k^{(i)}(\pm1)$ and the fixed $(r+1)\times(r+1)$ matrix that expresses $d^i/i!$ in $T_m(\tau)$.
2. *Reference coordinate.* $X=(\xi-a_\ast)/w_\ast$ with $(a_\ast,w_\ast)$ the stored curves for $|u|\le1$ and the extension series otherwise. The gate of P10.3 guarantees $w_\ast>0$.
3. *Potential.* With $(X_c,u_c)$ the componentwise clamp to $[-1,1]$,
   $$S_{ext}=\sum_{i=0}^{r}\sum_{j=0}^{r}S^{(i,j)}(X_c,u_c)\frac{(\sigma_Xd_X)^i(\sigma_ud_u)^j}{i!\,j!}$$
   (only $i=0$ or $j=0$ where that coordinate is inside). It is stored as eight tensor Chebyshev pieces per patch: four edge pieces (Chebyshev in the tangential coordinate on $[-1,1]$, of the patch degree, times four coefficients in $\tau$ of the normal extension variable) and four corner pieces ($4\times4$ coefficients in $(\tau_X,\tau_u)$), all obtained from $c_{ij}$ by the same two linear maps applied in each direction.
4. *Limits.* If $d_u>d_{max}^u$ or $d_X>d_{max}^X$, nothing is evaluated: the status is `invalid`.

The Taylor polynomials above are the *derivation* of the pieces; what is stored and evaluated are Chebyshev series with arguments in $[-1,1]$. In the prototype $d_{max}^u=0.25$ (an eighth of the patch length in the primary coordinate) and $d_{max}^X=4$ for the thin liquid bands (two band widths on each side), $1$ for the vapour and region-3 patches. These are table-geometry declarations fixed at build time, like the patch boundaries.

**Proposition P10.2 (regularity and bound).** (i) The map $(\rho,z)\mapsto\psi$ defined by D10.1 on the declared set is $C^r$, coincides with the patch function inside, and is piecewise polynomial in the reference variables. (ii) On the declared set $|S_{ext}|\le\sum|\text{Chebyshev coefficients of the piece}|$, and the same holds for $a_{ext}$, $w_{ext}$: the extension cannot grow beyond its stored data.

*Proof.* (i) Let $\mathcal E_X$ be the operator that replaces a function of $X$ by its order-$r$ Taylor polynomial at the clamped point; $\mathcal E_Xg\in C^r(\mathbb R)$ for $g\in C^r[-1,1]$, since the Taylor polynomial at $\pm1$ matches $g$ and its first $r$ derivatives there. $\mathcal E_X$ and $\mathcal E_u$ act on different variables and commute with differentiation in the other variable, so $S_{ext}=\mathcal E_X\mathcal E_uS$ has continuous mixed derivatives $\partial_X^i\partial_u^j$ for $i,j\le r$ across edges and corners. The curves $a_\ast=\mathcal E_ua$, $w_\ast=\mathcal E_uw$ are $C^r$ and $w_\ast>0$ (P10.3), so $(\xi,u)\mapsto(X,u)$ is $C^r$; composition of $C^r$ maps. (ii) $|T_k|\le1$ on $[-1,1]$ and every argument is in $[-1,1]$ by D10.1(4). $\square$

**Proposition P10.3 (no pole: positivity gate for the band width).** Let $w_{ext}=\sum_{k=0}^rb_kT_k(\tau)$ on a declared interval. If $b_0-\sum_{k\ge1}|b_k|\ge\theta\,w(\pm1)$ with $\theta>0$, then $w_{ext}\ge\theta\,w(\pm1)>0$ on the whole interval, and the reference map has no pole there.

*Proof.* $|T_k(\tau)|\le1$. $\square$ The table builder shortens $d_{max}^u$ until the inequality holds with $\theta=1/2$ ($\theta$ is a build-time choice; any $\theta>0$ excludes the pole, and it bounds the conditioning $1/w_\ast\le2/w(\pm1)$ of the reference map). The check is on stored coefficients, i.e. exact for the table, not a sampled test. In the prototype it holds with the full $d_{max}^u=0.25$ for all 24 curve extensions; sampled minima of $w_{ext}/w(\pm1)$ are 0.60–1.00.

### 10.3 Status flag and the invalidity signal

**Definition D10.4 (status).** Every evaluation returns one of

* `in_table`: the state lies in the patch chain (pure or blend zone) with all reference coordinates in $[-1,1]$, and $T>0$, $c^2>0$ (true on all sampled table states; the claimed domain $\mathcal D_k$ is a subset);
* `extended`: at least one coordinate lies in a declared extension interval, and the result has $T>0$ and $c^2>0$;
* `invalid`: a coordinate lies beyond a declared interval, or the result has $T\le0$ (for (A): $s_e\le0$), $c^2\le0$, or is not finite; for (B) also when the inner solve has no solution on the declared set. **No number is returned** (all outputs NaN).

The status is defined by the table geometry and by exact sign conditions. It contains no tuned threshold or margin (`PLAN.md` D16): `invalid` means that the object asked for does not exist (no declared data, or a non-positive temperature or squared sound speed), not that it is "too close" to something.

For candidate (B) the temperature is found by the inner Newton on the same $C^3$ function ($f$ with extension). There is no clipping of $T$: an iterate whose evaluation is `invalid` halves the step back towards the last valid iterate (at most 8 halvings, i.e. to within $2^{-8}$ of the step), and a solve that does not reach the rounding-level tolerance returns `invalid`. An `extended` result of (B) is therefore a converged solution of $e_B(\rho,T)=e$ on the extension (checked: $|e/e_{in}-1|<10^{-11}$), never a clipped temperature. The inner tolerance ($10^{-13}$ relative) and the halving count are internal to the EOS evaluation, set at rounding level so that they do not act as accuracy parameters (R4.4(1)); they are not nonlinear-solver settings.

Measured (`t3_extension.py`):

* *The reviewer's state.* On the first-version patch with the present definition, $e=1797$–$1817$ kJ/kg at $\rho=600$ kg/m³ lies at $u=1.45$–$1.48>1+d_{max}^u$: `invalid`, no number. A scan at $\rho=600$ kg/m³ from the patch top across the former pole gives 501 `extended` states with $T>0$, $c^2>0$, then 5500 `invalid`; no pole, no sign change, no re-entry. On the present tables that state is physically a region-3 state at 686 K, 65.7 MPa, outside the claimed domain, and is `invalid` for both candidates. The other states of the review's table (285 K and 275 K at 1 MPa; 620 K at 20 MPa), formerly in the extension, are now `in_table` ($c^2$ error $\le6\times10^{-7}$ for the first two; the third lies in the transition band, R9.6).
* *Every exit direction.* For all 12 patches (six per candidate), rays through the four edges and four corners out to the declared lengths, including the band-normal direction: every state inside the declared intervals has a finite 3-jet; $|S_{ext}|/\ell_1\le1$; value and all derivatives up to order 3 in $(\rho,z)$ are continuous across every edge and corner (largest relative jump over $2\times10^{-7}d_{max}$: $1.1\times10^{-4}$); past $1.02\,d_{max}$ every state is `invalid`. Of 6912 sampled extension states 6641 are `extended` and 271 are `invalid` because $T\le0$ or $c^2\le0$ there (mostly region-3 patches, where the extension reaches into the loop).
* *Accuracy of the extension* (single region-1 patch 430–623.15 K, against region 1 continued): 1–7 K above the patch $|\delta T|\le0.38$ K (A), $0.47$ K (B); 1–20 K below, $\le0.06$ K; 30 K and more below: `invalid`. The extension is a smooth, bounded continuation for Newton iterates, not a property table.

**Admissibility policy.** A converged slab solution containing `extended` states is accepted, and the states are counted and reported (`PLAN.md` D19, ADR 0019); `extended` states during Newton iterations are normal; `invalid` states are handled by the mechanism below.

**Backstop mechanism (lead ruling 8).** KINSOL's inequality constraints act on the unknowns only and cannot express $T(\rho,e)>0$ or "inside the declared table". The mechanism is rejection at the residual level, and it exists in this repository:

1. An `invalid` EOS evaluation returns NaN outputs, so the residual vector is non-finite. (The C++ EOS interface should in addition return the status, so that the residual callback can signal the condition without relying on NaN propagation.)
2. The KINSOL wrapper (`src/solver/kinsol_solver.cpp`) scans every residual for NaN/Inf and returns a *recoverable* failure from the system function.
3. KINSOL (SUNDIALS 7.9.0, the version pinned in `cmake/Sundials.cmake`; `KINFullNewton` and `KINLineSearch` in `kinsol.c`, read in the source) responds to a recoverable system-function failure at the trial point by halving the step, up to five times (its internal constant `MAX_RECVR`), and returns `KIN_REPTD_SYSFUNC_ERR` if all fail. This uses no user tolerance and is compatible with KINSOL's default settings (D16).
4. Two cases are *not* recoverable in the wrapper: a non-finite residual at the initial guess, and the fixed-point strategy (KINSOL 7.9.0's fixed-point iteration ignores positive return values, so the wrapper promotes them to an error). An initial guess must therefore be `in_table` or `extended`.
5. `tests/solver/test_kinsol_robustness.cpp` exercises exactly this path (a residual that is Inf outside a domain).

Because the trigger is the exact condition of D10.4, there is no margin to tune. What is *not* covered: a state that is `extended` with $T>0$, $c^2>0$ but physically meaningless is accepted by the solver and must be caught by the admissibility policy on the converged solution. An alternative that removes the need for a backstop — a change of unknowns that keeps $T>0$ by construction — is not pursued here; it belongs to T1/T2.

### 10.4 Spinodal and critical point

**Spinodal.** Below 623.15 K there is none in the equations (P2.1); the domain edge $p_{lo}(T)$ of D2.5 is a validity limit imposed by us. In region 3 the loop is analytic (P8.2) and hyperbolic (§2.5). The region-3 patches are rectangles in $(\rho,T)$ (liquid side 250–700 kg/m³, vapour side 95–400 kg/m³, 596–652 K) that contain the loop. The *claimed* domain of each phase stops at its mechanical spinodal ($(\partial p/\partial\rho)_T>0$, D2.5). The status `in_table` is geometric (D10.4) and is a superset of the claimed domain: inside the loop a patch returns the region-3 values, which are hyperbolic ($c^2>0$) but not thermodynamically stable (R3.5). Whether a phase may enter the loop is a closure question (R2.6), to be reported by the admissibility policy from $\det H$ of the outputs; it is not an `invalid` condition.

**Critical point.** IF97 region 3 is analytic at the critical point, unlike the real fluid, so the fits converge there. The near-critical band is in scope (ruling 5) and is measured (`t3_domain.py`, 1260 states with $|T-T_c|<3$ K, $|\rho-\rho_c|<80$ kg/m³, $c_v$ up to 5161 J/(kg K), $c\ge313$ m/s on the region-3 domain): (A) $|\delta T|\le8.2\times10^{-6}$ K, $|\delta p|\le6.6\times10^{-8}\rho c^2$, $|\delta c^2|/c^2\le3.6\times10^{-6}$, $|\delta c_v|/c_v\le1.9\times10^{-6}$, $\nabla c^2$ row $1.6\times10^{-3}$; (B) $4.4\times10^{-5}$ K, $7.9\times10^{-7}$, $1.9\times10^{-5}$, $1.0\times10^{-5}$, $1.0\times10^{-2}$ — all within the tolerance table (these are measured with the liquid-side and vapour-side tables on their side of $\rho_c$). Limits that remain: (i) the tables reproduce IF97, which has classical (analytic) critical behaviour; (ii) phases lose their identity at $T\ge T_c$; the claimed domains are separated at $\rho_c$, while the region-3 patches of the two phases overlap across it and represent the same equation there, so a phase whose density crosses $\rho_c$ stays `in_table` with unchanged properties; which phase carries supercritical fluid is a modelling question for T2, listed as open; (iii) P7.3 degenerates because $s_v-s_l$, $v_v-v_l\to0$: the sensitivity of $T_{sat}$ to potential errors diverges, and the $g$ tolerance above $T_c$ is frozen at its 623.15 K value.

## 11. Benchmark protocol for (A) versus (B)

The user decision is to build both candidates and choose by benchmark. This section fixes the protocol so that the comparison is neutral; it does not anticipate the outcome.

### 11.1 Fixed conditions

* **Same source and domains.** IF97 from PR #25 (`if97_eval` on Chebyshev grids, `validity` checked); domains and patch layout of D2.5/D9.4; same band curves, extension order ($r=3$), extension lengths and blend weight ($W_7$) for both.
* **Equal achieved accuracy, not equal degree.** Each candidate uses, per patch, the smallest degree for which *every* row of the tolerance table holds (§11.4). A candidate is neither handicapped by nor credited for surplus accuracy.
* **Identical states.** All accuracy and cost metrics are evaluated on one common state set per patch, given in $(\rho,e)$, containing interior, edge, corner and blend-zone states, restricted to states that are `in_table` for both candidates.
* **Same solver settings.** KINSOL with its default tolerances and default strategy parameters for both candidates (`PLAN.md` D16); same forcing term, line search and constraints; same initial guesses. Each solver-level problem is run twice per candidate: with the difference-quotient $Jv$ and with the analytic $Jv$ built from the EOS Jacobian outputs.
* **Same fluid where possible.** In the liquid transition band the two candidates are different fluids at first order (R9.6). Solver-level comparisons are therefore made (a) on problems whose states stay outside that band, and (b) separately on problems inside it, where differences in results are reported as model differences and only cost and robustness are compared. A variant with the same blend coordinate for both candidates ($\ln\rho$) removes the difference to second order and may be benchmarked as well.
* Same compiler flags, same hardware, batched evaluation over the padded node set (§12.3). Candidates sit behind one interface (§12.4).

### 11.2 Metrics

| # | Metric | How | Reported for |
|---|---|---|---|
| M1 | Accuracy of $T,p,g,s,c^2,c_v,\Gamma$ | max and 99.9-percentile over $10^6$ quasi-random states per patch **plus all edges, corners and blend zones**, vs PR #25, at input $(\rho,e)$ | both; degree and coefficient count needed to meet §7 |
| M2 | Third-derivative accuracy | $\nabla c^2$ row of §7, same states, against PR #25 third-order partials | both |
| M3 | Consistency residuals | FD isentropic $dp/d\rho$ vs $c^2$; $dg-v\,dp+s\,dT$; symmetry of the Hessian | both (structural, P3.4) |
| M4 | Saturation line | Maxwell line of the surrogate pair vs that of regions 1/2 and of region 3; $\delta g$ and $\delta T_{sat}$ paired at the same state | both; compare with P7.3 |
| M5 | Stability map | signs of $c_v$, $\kappa_T$, $c^2$, $T$ and $\det\mathrm{Hess}_{(\rho,\rho e)}(\rho s)$ on a dense grid of every patch, **every blend zone** and the declared extension | both; no sign change in $\mathcal D_k$ and in blend zones |
| M6 | Jacobian quality | analytic Jacobian vs FD of outputs; Lipschitz estimate on random pairs; **condition estimate of the Jacobian per element block** | both |
| M7 | Cost per state | ns per call for (value), (value + Jacobian), (value + Jacobian + $\nabla c^2$), batched; for (B) the inner-iteration histogram with cold start and with warm start | both |
| M8 | Solver-level | L1/L3 problems: single-phase acoustic pulse in liquid and in vapour (Mach $10^{-3}$), shock tube, 0D two-phase relaxation to saturation, a pressurizer-range state above 16.53 MPa, and a fast-depressurization (pipe blowdown) problem of the Edwards–O'Brien type: nonlinear iterations, Krylov iterations, line-search backtracks, recoverable residual failures, wall time, final residual; with FD and analytic $Jv$ | both |
| M9 | Robustness | counts of `extended` and `invalid` evaluations, solver failures and stagnations during M8, also from perturbed starts; for (B) additionally inner-solve rejections | both, same pass criteria |
| M10 | Reproducibility and state | is $F(u)$ bitwise reproducible across repeated calls with the same $u$ (for (B) with warm start it depends on the stored $T$)? memory for the warm-start $T$ per padded node and phase; round-trip $e\to T\to e$ for (B); conservation of $\sum\alpha_k\rho_kE_k$ | both |

Notes. (i) *FD $Jv$ and inner-solve noise.* A difference-quotient $Jv$ with relative step $\sim10^{-8}$ sees the inner-solve error of (B) amplified: tolerance $10^{-13}$ divided by $10^{-8}$ is $10^{-5}$ relative noise in $Jv$; (A) has rounding-level noise only. Running both $Jv$ variants separates this effect from the candidates' intrinsic cost. (ii) *Warm start.* If (B) starts the inner solve from the temperature stored at the previous residual evaluation, $F$ depends on history through the stopping point (at the level of the inner tolerance) and needs one double per padded node and phase; a cold start from a table-based guess avoids both at the price of iterations. Both variants are measured; M10 reports which is used in M8. (iii) The blowdown problem is named after the experiment commonly cited as Edwards & O'Brien (1970); the citation could not be verified for this chapter and is not in the reference list.

### 11.3 Decision rule

1. *Requirements (symmetric).* A candidate qualifies if it meets the tolerance table (M1, M2, M4), has no sign change in M5, and completes every M8 problem with both $Jv$ variants without solver failure or stagnation. `extended` and `invalid` counts are reported for both and the same admissibility policy applies to both.
2. *Primary criterion.* Among qualifying candidates: lower total wall time over the M8 set to reach the solver's (default) convergence criteria.
3. *Tie-break.* If the totals differ by less than the run-to-run scatter: lower cost of one residual plus one Jacobian evaluation (M7), then smaller table.
4. If only one candidate qualifies, it is chosen; if neither, the failing requirement is fixed first.

A mixed table (different candidates on different patches) is not part of the decision: (A) and (B) define different blended fluids (R9.6) and a mixed table would need its own analysis.

### 11.4 Preliminary data (Python prototype, `t3_surrogate_fit.py`)

Layout: liquid L1a (region 1, 273.16–460 K), L1b (region 1, 430–623.15 K), R3L (region 3, $\rho$ 250–700 kg/m³, 596–652 K); vapour V2a (eq. 15, 0.004–6 kg/m³), V2b (eq. 15, 3–125 kg/m³), R3V (region 3, 95–400 kg/m³). Square degrees $N\in\{8,12,\dots,36\}$ in both directions. States: 2182–4655 per patch, common to both candidates, interior plus edges plus corners, pure zones (blend zones: R9.6). Smallest $N$ meeting every row of §7 and the errors at that $N$:

| Patch | Cand. | $N_{min}$ | $\lvert\delta T\rvert$ [K] | $\lvert\delta p\rvert/(\rho c^2)$ | $\lvert\delta c^2\rvert/c^2$ | $\lvert\delta c_v\rvert/c_v$ | $\lvert\delta g\rvert/\text{tol}_g$ | $\nabla c^2$ row | row failing at $N_{min}-4$ |
|---|---|---|---|---|---|---|---|---|---|
| L1a | A | 12 | 4.6e-5 | 3.8e-8 | 3.1e-6 | 5.9e-5 | 0.080 | 2.9e-4 | $T$, $c_v$, $g$ |
| L1a | B | 12 | 4.3e-5 | 3.4e-8 | 1.1e-6 | 5.5e-5 | 0.057 | 1.8e-4 | $T$, $c_v$, $g$ |
| L1b | A | 16 | 1.6e-5 | 7.3e-8 | 1.8e-5 | 8.1e-6 | 0.061 | 5.5e-3 | $p$, $c^2$, $c_v$, $\nabla c^2$ |
| L1b | B | 20 | 2.8e-5 | 1.2e-7 | 5.3e-5 | 2.5e-5 | 0.14 | 2.6e-2 | $c^2$, $c_v$, $\nabla c^2$ |
| R3L | A | 16 | 8.7e-5 | 3.2e-7 | 3.1e-5 | 1.2e-5 | 0.93 | 2.8e-3 | $p$, $c^2$, $c_v$, $g$ |
| R3L | B | 12 | 9.6e-10 | 2.7e-12 | 3.5e-10 | 4.6e-10 | 9.5e-6 | 4.7e-7 | all but $\nabla c^2$ |
| V2a | A | 32 | 1.0e-5 | 2.4e-8 | 5.9e-6 | 3.6e-5 | 0.21 | 5.9e-3 | $c_v$ |
| V2a | B | 28 | 1.0e-5 | 2.5e-8 | 5.3e-6 | 3.2e-5 | 0.12 | 1.7e-3 | $c_v$, $g$ |
| V2b | A | 24 | 1.6e-5 | 5.5e-8 | 1.5e-6 | 5.3e-6 | 0.17 | 8.0e-4 | $g$ |
| V2b | B | 20 | 7.1e-5 | 2.7e-7 | 9.3e-6 | 1.7e-5 | 0.94 | 2.6e-3 | $p$, $c_v$, $g$ |
| R3V | A | 12 | 5.0e-5 | 4.3e-7 | 1.5e-5 | 9.3e-6 | 0.88 | 3.1e-3 | all |
| R3V | B | 8 | 5.2e-5 | 8.3e-7 | 1.9e-5 | 1.0e-5 | 0.93 | 1.0e-2 | (not run below 8) |

Potential coefficients $\sum(N_{min}+1)^2$: (A) 2630, (B) 2142. These degrees are `t3_surrogate.DEGREES`; the script asserts that they are the smallest and all other T3 checks use them.

Reading, with its limits:

* Both candidates meet every row on every patch. Neither dominates: (A) needs the lower degree on the hot liquid patch (16 vs 20); (B) on both eq. 15 patches (28 vs 32, 20 vs 24) and on region 3 (12 vs 16, 8 vs 12), where $f(\rho,T)$ is the native form and $N=12$ reproduces the equation to $10^{-5}$ of the tolerances.
* Convergence is spectral where it is not limited by noise: from $N=8$ to 24 the $T$, $p$, $g$ errors fall by more than 500 and the $c^2$ error by more than 100 on L1b and V2b, both candidates. Chebyshev coefficient tails at $N=28$ (largest coefficient in the last four degrees over the largest coefficient, per direction) are at most $1.0\times10^{-9}$ on all patches for both candidates; the slowest is the temperature-like direction of V2a ((A) $1.0\times10^{-9}$, (B) $2.3\times10^{-10}$). The irregular (B) liquid tail reported in the review for the first prototype does not occur with the present patches ((B), L1b: $1.4\times10^{-11}$).
* V2a needs the highest degree because of its temperature-like direction (260–700 K at densities down to 0.004 kg/m³), not because of the density range; anisotropic degrees or a split in temperature would reduce the count and have not been explored. The coefficient totals above are therefore not a cost ranking.
* Noise floor (R6.6): on L1a the third-derivative error grows with $N$ beyond $N=12$; the degrees must not be raised "for safety".
* (B) inner iterations at $N_{min}$: 2.6–3.0 on average from a 1 K start error on the three patches tested (§4).
* Not measured: cost (M7), anything at solver level (M6, M8–M10), states in $10^6$ samples, C++ evaluation. This is a Python prototype; it shows that the tolerance table is achievable on the claimed domains by both candidates and with which degrees.

## 12. Implementation reference

### 12.1 Offline pipeline (tooling, L2)

1. Boundary curves of $\mathcal D_k$ → low-degree Chebyshev fits $a$, $w$, shifted outward by the fit residual (R8.3).
2. For each patch: tensor CGL nodes $(X_i,u_j)$ → physical coordinates by the patch map → `if97_eval` with `validity` checked (regions 1, 2 through an offline inversion converged to rounding; region 3 directly on $(\rho,T)$) → potential minus its analytically carried part → coefficients by 2D DCT-I.
3. Extension data: edge-jet and Taylor→Chebyshev maps applied to the coefficients (D10.1); shorten $d_{max}^u$ until the gate of P10.3 holds.
4. Build-time checks per patch and table (all on the common state set of §11.1): tolerance table; coefficient tails per direction; status `in_table` on the whole claimed domain; M5 in every blend zone; continuity up to order 3 across band ends, edges and corners. The degree is the smallest that passes (R6.6).
5. Emit a generated header/binary table with a checksum of the source equation set, the tolerances and the layout.

### 12.2 Data layout

Everything is a Chebyshev coefficient array on a declared interval (D15).

```
enum Status { in_table = 0, extended = 1, invalid = 2 }

struct Patch {
  kind             : enum {EntropyRhoE, HelmholtzRhoT}
  dens_coord       : enum {LogRho, LinRho}            // density coordinate (region 3: linear)
  shear            : enum {InDensity, InSecond}       // which coordinate is sheared (P8.1)
  u0, hu           : double                           // affine map of the primary coordinate to u in [-1,1]
  na               : int;  a[na+1], w[na+1] : double  // Chebyshev coeffs of band centre / half-width on [-1,1]
  carried          : double                           // coefficient of the analytically carried log term (R, n1 R, or 0)
  nx, ny           : int
  c[(nx+1)*(ny+1)] : double                           // c[i*(ny+1)+j] multiplies T_i(X) T_j(u)
  dmax_X, dmax_u   : double                           // declared extension lengths (D10.1)
  a_ext[2][4], w_ext[2][4] : double                   // Chebyshev coeffs in tau_u, sides u = -1, +1
  edge_X[2][4*(ny+1)], edge_u[2][(nx+1)*4] : double   // edge pieces: T_m(tau) x T_j(u) resp. T_i(X) x T_m(tau)
  corner[4][16]    : double                           // corner pieces: T_m(tau_X) T_n(tau_u)
}
struct PhaseTable {
  npatch; Patch[]
  blend_coord      : enum {Second, LogRho}            // zeta of D9.4, one per table
  band[npatch-1]   : {zeta_lo, zeta_hi}               // declared bands
  weight[8]        : double                           // Chebyshev coeffs of W_7: 1/2, 1225/2048, 0, -245/2048, 0, 49/2048, 0, -5/2048
}
```

Contiguous storage per phase (D11). Units SI. Coefficients for $s$ in J/(kg K), for $f$ in J/kg. Extension pieces are derived data (linear images of `c`, `a`, `w`); they may be stored or rebuilt at load time, and the checksum covers the primary data.

### 12.3 Evaluation kernel and cost model

For a state $(\rho,e)$ (A) or $(\rho,T)$ (B):

1. Density coordinate; locate the zone along $\zeta$ (pure zone: one patch; blend zone: two patches and $t$).
2. Per active patch: $u$; if $|u|\le1$ evaluate $a$, $w$, else the extension series in $\tau_u$ (or return `invalid` beyond $d_{max}^u$); $X$; select the piece (interior, edge, corner) or return `invalid` beyond $d_{max}^X$.
3. Chebyshev values and derivatives up to order 3 by the differentiated three-term recurrences (stable on $[-1,1]$, which is the only place they are used):
   $T_{n+1}=2xT_n-T_{n-1}$, $T'_{n+1}=2T_n+2xT'_n-T'_{n-1}$, $T''_{n+1}=4T'_n+2xT''_n-T''_{n-1}$, $T'''_{n+1}=6T''_n+2xT'''_n-T'''_{n-1}$.
4. Contract the piece's coefficients: all $S^{(a,b)}$ with $a+b\le3$. For the interior piece about $(r+1)(n_x+1)(n_y+1)+(r+1)^2(n_x+1)$ multiply-adds with $r=3$: about 880 at $N=12$, 2100 at $N=20$, 4900 at $N=32$. "Exact coefficient derivatives" (D4) means exactly this: derivatives of the stored series, no differencing.
5. Chain rule through the patch map (P8.1 extended to third order; in the prototype a truncated Taylor algebra), add the carried part, blend with $W_7(t)$ and its derivatives if in a blend zone (product rule on 3-jets).
6. D3.1/P3.2 (A) or D4.1/P4.2 (B) on the 3-jet; status by D10.4. For (B) steps 1–5 run inside the inner Newton with only $f_T$, $f_{TT}$ needed until convergence, and once fully at the converged $T$.

Outputs (one struct for both candidates): status; $T,p,s,g,c^2,c_v$; $T_\rho,T_e,p_\rho,p_e,g_\rho,g_e$; $(c^2)_\rho,(c^2)_e$. These are the EOS entries of an analytic residual Jacobian (and of a block preconditioner built from it); the mapping to conservative variables ($e=E-u^2/2$, $\partial e/\partial(\rho,\rho u,\rho E)$) belongs to the flux Jacobian of T2/L1.

**Cost model (not measured).** Let $K_{jet}(N_{eos})$ be the kernel cost above, $n_s$ the number of spatial nodes at which nonlinear terms are evaluated per element. By the amended design decision #29, non-polynomial terms including EOS evaluations are computed by padded interpolation $\Pi_N\mathcal I_M$ with $M\ge2N+1$ in time, so an element of temporal degree $N$ needs at least $(2N+2)\,n_s$ EOS evaluations per phase per residual evaluation. Per residual evaluation and water phase,

$$\text{cost}_A\approx(2N+2)\,n_s\,K_{jet}(N_A),\qquad\text{cost}_B\approx(2N+2)\,n_s\,\big(\bar n_{it}\,K^{(T)}_{jet}(N_B)+K_{jet}(N_B)\big),$$

with $\bar n_{it}$ the mean inner-iteration count and $K^{(T)}_{jet}<K_{jet}$ the cost of the $T$-derivatives alone. Since $N_A\ne N_B$ at equal accuracy (§11.4: (B) lower on four patches, higher on one) and $K_{jet}\propto N^2$, the ratio is patch dependent and is not predicted here; M7 measures it. In blend zones both candidates pay two patch evaluations. Padding means EOS evaluations happen at *interpolated* states between the solution nodes, which can leave $\mathcal D_k$ even when all nodal states are inside: one more reason for a defined extension and status.

For comparison, a direct region-1 evaluation is 34 terms with integer powers in its *native* $(p,T)$. The gain of the surrogate is not raw speed per call but the absence of iteration from $(\rho,e)$ (for (A)), smoothness across IF97 boundaries and one code path.

### 12.4 What the C++ needs

* `eos::PhaseEos` concept with `eval(rho, e) -> State` including `Status`, batched over `std::span`s; two models (`EntropySurrogate`, `HelmholtzSurrogate`) plus the ideal gas for NCG. The residual callback maps any `invalid` status to the wrapper's recoverable failure (§10.3).
* A table loader with checksum validation; no file I/O in the hot path. All table data Chebyshev (checked by `tools/ci/check_chebyshev_only.py`).
* Unit tests: the identities of `t3_identities.py` at random states (M3); regression of M1 against values generated by PR #25; $C^3$ continuity across band ends, patch edges and corners; the exit sweep of `t3_extension.py` (every direction, status, no evaluation outside declared intervals); the gate of P10.3 on the shipped tables; inner-Newton iteration bound; (A)/(B) cross-agreement within the sum of their tolerances outside the liquid transition band.
* Tooling test: regenerating the tables reproduces the checksum.

No C++ was written or changed for this chapter.

### 12.5 Use of PR #25

PR #25 (merged) provides the source values and partials (order ≤ 3) for fitting and for M1/M2, the `validity` flags, the documented convention that stability is concavity of $s$ in $(e,v)$ (same as P3.3), and inconsistency figures quoted in D7.4. The Python evaluator in `checks/t3_common.py` is independent of it (coefficient tables from the `iapws` package, formulas reimplemented) and exists only to make this chapter's checks self-contained; the two agree on the quantities quoted from both (11.5 J/kg, $3.6\times10^{-5}$). The C++ CLI was not run for this chapter.

## 13. Check scripts

Run with `python3 -m venv .venv && .venv/bin/pip install sympy mpmath numpy scipy iapws && cd docs/theory/checks && ../../../.venv/bin/python <script>`. Each prints PASS/FAIL lines and exits nonzero on failure.

| Script | Content | Checks |
|---|---|---|
| `t3_if97_evaluator.py` | evaluator vs release verification values and `iapws`; clamping pitfall; inversions | 6 |
| `t3_identities.py` | P2.1, D3.1, P3.2, P3.3, P3.4, R3.5, D4.1, P4.2, P7.1, P8.1 in exact arithmetic | 30 |
| `t3_metastable_limits.py` | §2.3–2.5, D7.4: folds, spinodals, equation mismatches, saturation consistency | 15 |
| `t3_cheb_derivative_error.py` | P6.2, P6.3, P6.4, R6.5, R6.6 | 11 |
| `t3_patch_continuity.py` | R9.1, P9.2 on a scalar model; quintic weight as Chebyshev series | 9 |
| `t3_surrogate_fit.py` | §11.4 (identical states, smallest degrees), tails, P3.4 numerically, P7.3 and paired $g$/$T_{sat}$, transition-band and region-3 saturation, (B) inner Newton | 25 |
| `t3_extension.py` | §10: first-version pole reproduced and removed; D10.1, P10.2, P10.3 on every exit direction of every patch; status semantics | 17 |
| `t3_blend.py` | Chebyshev forms of $W_5$, $W_7$; D9.4, P9.5, R9.6 on all four bands, both candidates | 12 |
| `t3_domain.py` | D2.5: claimed domains are stable and `in_table`; subcooling; region 3 to 25 MPa; near-critical band | 13 |
| `t3_common.py`, `t3_surrogate.py` | helpers (evaluator, Chebyshev utilities; patches, extension, tables, status) | — |

`t3_identities.py` tests each identity on generic cubic jets with the thermodynamic variables symbolic and the jet coefficients drawn as random rationals three times (exact arithmetic; a full symbolic expansion was too slow). Closed-form EOS checks are fully symbolic. The surrogate scripts use fixed random seeds. Thresholds inside the check scripts (for instance "within 10 %" for P7.3) are assertions about measured numbers, chosen after the fact to document them; they are not design parameters.

## 14. Decisions and open issues

| # | Decision | State after review |
|---|---|---|
| D-1 | Fit tolerances | table in §7, each value with its derivation; $g$ tolerance tied to $(s_v-s_l)(T)$; third-derivative row defined and measured, its value to be confirmed by M6 |
| D-2 | Subcooled vapour | eq. 15 only; claimed subcooling 10 K below 500 K narrowing to 7.4 K at 100 kg/m³ (D2.5), covered by the tables; outside the release's stated validity below 10 MPa (§2.1), accepted knowingly; no eq. 18 |
| D-3 | Region 3 | in scope, not deferred (lead ruling): both phases to 650 K and 25 MPa, near-critical band included; transitions by blend bands (R9.6) |
| D-4 | Smoothness order | $m_F=2$ by default (lead ruling): $C^3$ potential, septic weight, order-3 extension, 3-jet outputs |
| D-5 | Saturated initial/boundary states | computed from the surrogate pair (D7.4), not from region 4 |
| D-6 | (A) vs (B) | implement both; decide by §11 at equal achieved accuracy; no expected outcome is stated |

Open issues.

1. Bernstein parameters of real patches are measured, not derived (P8.2 only locates candidate singularities).
2. Degrees are square; V2a is limited by one direction. Anisotropic degrees or a temperature split are unexplored (§11.4).
3. Third derivatives: the noise floor on thin bands grows with $N$ (R6.6); the $5\times10^{-2}$ value of that row is not derived from a solver requirement (M6).
4. Transition bands: the blended fluid deviates up to 5.1 % from the owning IF97 equation in second-derivative quantities, the model saturation line moves by up to 3.2 mK there, and (A) and (B) are different fluids in the liquid band (R9.6). Band positions were chosen by hand where the mismatch is small; no optimisation.
5. The vapour claim is narrowed near 623 K; eq. 15 below 10 MPa is used outside the release's stated metastable validity; the metastable-vapour comparison rests on equations that disagree with each other (R2.4); no experimental anchor is used.
6. Stability inside $\mathcal D_k$ and in blend zones is verified a posteriori on samples (M5), with large margins (P7.2, R9.6); it is a check, not a theorem. No convexity-preserving fit is proposed.
7. The second-order remainder of P7.3 near the critical point is not bounded; supercritical phase labelling is a T2 question (§10.4).
8. An `extended` state with $T>0$, $c^2>0$ is accepted by the solver; only `invalid` is rejected (§10.3). Extension accuracy is a few tenths of a kelvin at best.
9. The extension lengths $d_{max}$ and the gate constant $\theta=1/2$ are table-geometry choices; their effect on Newton robustness (how often iterates hit `invalid`) is unmeasured (M9).
10. Sampling: the prototype uses a few thousand states per patch including edges and corners, not the $10^6$ of M1.
11. Nothing has been measured in C++ or at solver level; cost is modelled only.
12. Unverified sources: theorem/section/chapter numbers in Trefethen, Rivlin, Callen, Godlewski & Raviart, Ortega & Rheinboldt and Deuflhard; the Edwards–O'Brien citation; the APR1400 DCD itself (§2.6). The locations of the two maxima in D7.4 item 1 are taken from the review.

## References

Verification status is stated for each entry. "Record confirmed" means that the bibliographic record was found through Crossref/doi.org; it does not mean the text was read.

* IAPWS R7-97(2012), *Revised Release on the IAPWS Industrial Formulation 1997 for the Thermodynamic Properties of Water and Steam*, Lucerne, 2007 (revised 2012). Read (PDF from iapws.org); the quotations in §2.1 are verbatim.
* W. Wagner et al., "The IAPWS Industrial Formulation 1997 for the Thermodynamic Properties of Water and Steam", *J. Eng. Gas Turbines Power* 122(1) (2000), doi:10.1115/1.483186. Record confirmed; pages 150–184 according to the DOI record, 150–182 according to reference [2] of the IAPWS release. Not read.
* W. Wagner, A. Pruß, "The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance for General and Scientific Use", *J. Phys. Chem. Ref. Data* 31(2) (2002) 387–535, doi:10.1063/1.1461829. Record confirmed. Not read; IAPWS-95 values used here come from the `iapws` package.
* R. Menikoff, B. J. Plohr, "The Riemann problem for fluid flow of real materials", *Rev. Mod. Phys.* 61(1) (1989) 75–130, doi:10.1103/RevModPhys.61.75. Record confirmed. Cited from memory.
* E. Godlewski, P.-A. Raviart, *Numerical Approximation of Hyperbolic Systems of Conservation Laws*, Applied Mathematical Sciences, Springer, 1996, doi:10.1007/978-1-4612-0713-9. Record confirmed. Cited from memory, no section given.
* J. M. Ortega, W. C. Rheinboldt, *Iterative Solution of Nonlinear Equations in Several Variables*, Academic Press, 1970; SIAM Classics reprint 2000, doi:10.1137/1.9780898719468. Record of the reprint confirmed. Theorem number for Newton–Kantorovich not verified.
* P. Deuflhard, *Newton Methods for Nonlinear Problems*, Springer, doi:10.1007/978-3-642-23899-4 (2011 printing). Record confirmed. Theorem number not verified.
* L. N. Trefethen, *Approximation Theory and Approximation Practice*, SIAM, 2013. A Crossref record was found only for the Extended Edition (SIAM, 2019, doi:10.1137/1.9781611975949). Theorem numbers quoted in P6.1 are from memory and not verified against the text.
* T. J. Rivlin, *Chebyshev Polynomials: From Approximation Theory to Algebra and Number Theory*, 2nd ed., Wiley, 1990. Existence corroborated only through published book reviews; section for V. A. Markov's inequality not verified.
* H. B. Callen, *Thermodynamics and an Introduction to Thermostatistics*, 2nd ed., Wiley, 1985. Existence corroborated only through published book reviews; chapter numbers not verified.
* U.S. NRC, *APR1400 Final Safety Evaluation Report, Chapter 15, "Transient and Accident Analyses"*, ADAMS accession ML18176A051. Read as machine-extracted text; quotations and page numbers in §2.6 are from that text. The APR1400 DCD itself was not read.
* SUNDIALS 7.9.0, KINSOL (`kinsol.c`), as fetched by `cmake/Sundials.cmake`. Source read for §10.3.
* Not listed because unverified: the Edwards–O'Brien blowdown experiment (§11.2).
