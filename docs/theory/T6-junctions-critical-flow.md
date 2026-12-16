# T6. Junctions and critical flow for the n-phase Baer–Nunziato network model

Status: draft for adversarial review. Spec: issue #11; plan: `PLAN.md` D1, D5–D7, D15, D16, §3b; notation and contract: T1 (#6, PR #15), model: T2 (#7, PR #22), integration policy: #29. Needed by L6 (networks, breaks) and L7 (pumps, valves).
Checks: `docs/theory/checks/t6_*.py` (98 checks; every script prints PASS/FAIL and exits non-zero on failure; `t6_run_all.py` runs them, about 3 minutes).
Labels: **Definition**, **Proposition (proved here)**, **Proposition (derived)** (a formal derivation whose hypotheses are stated but not all verified in generality), **Proposition (cited)**, **Numerical** (measured by a named script, no proof), **Conjecture**, **Remark**. The numerical evidence is for single-phase Euler (junctions) and for a two-phase toy thermodynamics (critical flow); the n-phase junction of §5 is derived, not yet run. References carry the status of their verification (§References).

## 0. Summary of results

| Label | Statement (short) | Status | Check |
|---|---|---|---|
| Prop 2.1 | Momentum is not a junction invariant; the balance defines the wall reaction | proved | `t6_network.py` N4 |
| Prop 2.2 | A rest plenum coupled by a plain Riemann problem costs $\rho c\,u$ instead of $\tfrac12\rho u^2$ (factor $2/M$) | proved (perfect gas) | `t6_junction.py` J7 |
| Prop 2.3 | *Centred jump relation* of the primitive linear path at an area jump: $K=(1-r)^3/(1+r)$, negative for a contraction. A statement about the jump relation, not about a scheme | proved (constant density); compressible jump relation solved numerically | J5 |
| Num 2.4 | *Discrete* steady state at an area-jump face with flow (pipe-kernel fluctuation, first-order FV): loss positive, mesh-independent and set by the dissipation operator ($O(1)$ with low-Mach scaling, $\propto1/M$ with the default $z=1$, different again for Rusanov). Smooth area change: $K\to0$ at first order | numerical | `t6_areajump.py` J9, J10 |
| Def 3.1 | Junction conditions: per pipe one characteristic row and one stagnation-pressure row; thermodynamic state upwinded along the $u$-characteristic; node balances | definition | — |
| Prop 3.2 | Count: $2P$ unknowns and rows per node, for every flow pattern; no switching parameter; fluxes Lipschitz across flow reversal | proved | J8 |
| Prop 3.3 | Junction entropy production $\ge0$ for every EOS with $T,v,c_p>0$, with and without losses $K_i\ge0$; zero for a single inflow with $K=0$. $K_i\ge0$ is sufficient, not necessary (Rem 3.8) | proved | J3, N3, J11 |
| Prop 3.4 | $P=2$: identity for equal areas; nozzle (0-field) invariants for an area change | proved | J1, J2 |
| Prop 3.5 | Linearisation at rest: scattering matrix $S=2\,\mathbf 1a^{\mathsf T}-I$, an $A$-orthogonal reflection (acoustic energy conserved) | proved | J4, `t6_acoustic.py` A2, A3 |
| Rem 3.6 | "Equal total enthalpy in all pipes" excludes subsonic merging of streams with $\lvert h_1-h_2\rvert>\max c^2/2$ | proved (bound) | J8 |
| Prop 3.7 | Direct junction ($V=0$) is singular at zero throughput; the volume node is regular | proved + numerical | J8, `t6_wellbalanced.py` W3 |
| Prop 3.9 | Hydrostatic rest states with different temperatures per pipe are exact solutions of the discrete network | proved | W1–W4 |
| Prop 4.2 | Discrete conservation of mass and energy over the network to round-off; fails if the balanced flux is not the flux used | proved | N1, N2, N5; A1 |
| Prop 4.3 | Linear acoustics: discrete energy non-increasing on the network | proved (semi-discrete argument) + numerical | A2 |
| Def 5.1, Prop 5.2 | n-phase junction: $2nP+3n-1$ unknowns and rows; reduces to the 0-field invariants of T2 for $P=2$ | liquid rows, balances, counts: derived (not run). **Gas-phase rows and Prop 5.2(b), (d): superseded under M5 (Dalton forces), to be re-derived** (§5 Remark 5, §11 items 1, 12) | — |
| Prop 6.1 | Maximum mass flux along an isentrope $\Leftrightarrow u=c$ of the model that defines the isentrope | proved | `t6_critical_flow.py` C1 |
| Prop 6.2 | Low-frequency sound speed of relaxed two-phase BN = $c_f$, $c_{\rm Wood}$, $c_{pT}$, $c_{\rm HEM}$ for the levels U, UP, UPT, UPTG; high-frequency = phasic | numerical ($10^{-5}$) | `t6_sound_speeds.py` S3, S4 |
| Num 6.3 | Overdamped band: between the equilibrium and frozen regimes no propagating mode exists | numerical | S6 |
| Num 6.5 | Resolved relaxing nozzle flow chokes without a critical-flow model; choked flux moves from HEM to frozen with the relaxation time | numerical | C3 |
| Prop 6.6 | Break = half-Riemann problem; flux saturates at the sonic point of the outgoing fan | proved (perfect gas) | C2 |
| Def 6.7, Prop 6.8 | **Critical-flow junction** (D18): component between a volume node and a reservoir with one unknown mass flux $g$ and the row $\operatorname{mid}\big(g+C_DG_c(Y_R),\ \hat vg\lvert g\rvert/(2C_D^2)-(p_J-p_R),\ g-C_DG_c(Y_J)\big)=0$; $G_c$ (Moody, Henry–Fauske, or the model of the reproduced code) evaluated at the node state. Unique root $=\operatorname{clamp}$(orifice flux, $\mp C_DG_c$); pivot 1 when choked | definition; root, pivots, entropy: proved; with pipe and node: numerical (perfect gas). Model equations: Moody derived from its assumptions, Henry–Fauske from a secondary source, primary texts [to verify] | C4, C5, C7–C9 |
| Num 6.9 | Pipe end → volume node → critical-flow junction: the flow is $C_DA_bG_c(Y_J)$ and equals $\min$(pipe delivery, $C_DA_bG_c$); for a correlation flux above the pipe's sonic flux the node pressure falls and the port is sonic | numerical (perfect gas, first-order pipe) | C9 |
| — | A prescribed-flux *equality* at a pipe port has no root above the pipe's sonic flux and a vanishing pivot at it (reason for rejecting it, D18) | numerical (perfect gas) | C6 |
| Prop 7.1 | Jacobian: pipes couple only through node unknowns; coupling ranks; Schur complement on node unknowns | proved (structure) + numerical | A4 |
| Prop 8.2 | Homologous curves as Chebyshev series in $c=a/r$: $W=E(c)+s\,O(c)$; second-law admissibility condition | proved | `t6_components.py` P1–P3 |
| Prop 8.3 | Valve: $K(\phi)=(1/\phi-1)^2$; product form for $\phi>0$; at $\phi=0$ the exact closed row $\dot m=0$ (the product row has zero gradient there); conditioning $\phi^{-1}$ to $\phi^{-2}$, removed by row normalisation; sonic cap by $\max(p_{\rm down},p_{\rm crit})$ | proved; conditioning numerical (toy) | V1–V3 |

**Decisions proposed to the lead.**

1. Every network node is a **volume node** with a physical volume $V>0$; the direct junction $V=0$ is kept only as the formal limit (it is singular at zero throughput, Prop 3.7).
2. The coupling condition is **equal stagnation pressure per phase** (minus explicit, physical form losses), not equal pressure, equal momentum flux or equal total enthalpy (§3, Rem 3.6).
3. Area jumps, tees, valves and pumps are **never** passed to a pipe face with $A_L\ne A_R$ and flow. They are junction components (two-port nodes for an area jump) with their own conditions and a physical loss model. Reason (§2.3): at such a face the loss is not physical in either reading. The centred jump relation alone is entropy-violating at a contraction (Prop 2.3), and the actual discrete loss is whatever the dissipation operator makes it: about 0.3 to 1 dynamic heads with low-Mach scaling, $\propto1/M$ (tens of dynamic heads at $M\sim10^{-2}$) with the default Roe-type dissipation (Num 2.4). The face treatment of an area jump is exact at rest (T2 Prop 9.3(a)) and converges for smooth area changes.
4. **Break flow (D18, ADR 0018): two explicit break elements, chosen in the input; no cap on a half-Riemann flux and no prescribed-flux equality.** (a) *Open end:* a pipe end open to a reservoir is the half-Riemann boundary of §6.4. Choking is not a model there; it results from the resolved equations with the frozen characteristics of the BN system, and equilibrium choking emerges from resolved relaxation (§6.1–6.5). This is the best-estimate element for a full-area pipe break; its only break-specific input is a discharge coefficient on the area. (b) *Critical-flow junction* (§6.6): a junction component between a volume node and a reservoir with its own area, one unknown mass flux and one complementarity row, with a correlation flux $C_DG_c$ evaluated at the node state. It is used for breaks smaller than the pipe, relief valves, tube ruptures and for the reproduction of licensing analyses (D10). $G_c$ and $C_D$ are data of the case (D16). No tuned switching threshold appears anywhere in this chapter.

## 1. Setting and notation

A network is a graph: pipes are edges, nodes are vertices. Pipe $i$ carries the area-averaged n-phase BN system of T2 Definition 1.5 with $A_i(s)$ a Chebyshev series (D7) and the DG discretization of T1. A node $J$ has ports $i\in\mathcal P(J)$, $P=\lvert\mathcal P\rvert$.

**Orientation.** Formulas at a node are written in the *outward* coordinate of each port: $s=0$ at the node, $s$ increasing into the pipe, $u>0$ = flow from the node into the pipe. A pipe whose own parametrisation ends at the node enters with $\sigma_i=-1$: $u\to\sigma_iu$, and the roles of $D^\pm$, $\ell^\pm$ are exchanged (T1 C6). All check scripts use outward-parametrised pipes.

**Port data.** Area $A_i$ (value of the pipe's Chebyshev area series at the port), unit vector $\mathbf n_i$ pointing into the pipe, elevation $z_i$, loss coefficient $K_i\ge0$ (§3, Rem 3.8).

**Trace and star state.** $w_i$ is the trace of pipe $i$ at the port (primitive variables). $w_i^*$ is the *star state*: the state on the pipe side of the port after the waves that enter the pipe have been removed. The junction flux into pipe $i$ is $f(q_i^*)$ (Definition 4.1).

**Node types.**
- *Volume node* ($V>0$): stores per phase mass and energy and the volume fractions; no momentum is stored (stagnation state). State $Y_J=(\alpha_{l},m_k,m_ke_k)_J$, a Chebyshev series in $\tau$ of degree $N_t$ per slab.
- *Direct junction* ($V=0$): no storage; the node variables $(p_{J},H_{J},\alpha_J)$ are algebraic.
- *Boundary node* (reservoir, break): a volume node with $V=\infty$, i.e. prescribed $Y_J(t)$ (§6.4, §6.6).

Single-phase notation in §2–§4: $h$ enthalpy, $H=h+\tfrac12u^2$, $s$ entropy, and the **stagnation pressure** $p_0(w)$ defined by $h(p_0,s)=H$, i.e. $p_0=\mathsf p(H,s)$. Equivalently $s=\mathsf s(H,p_0)$ with $\mathsf s(h,p)$ the entropy as a function of enthalpy and pressure.

## 2. What a junction can and cannot inherit from the pipe scheme

### 2.1 Momentum

**Proposition 2.1 (proved here).** Let the fluid in a rigid node occupy a control volume with openings $A_i\mathbf n_i$. For a steady state the force exerted by the wall on the fluid is
$$\mathbf R=\sum_i A_i\sum_k\alpha_k\big(\rho_ku_k^2+p_k\big)_i\,\mathbf n_i .$$
It is not determined by the one-dimensional states unless the wall pressure distribution is known. Hence no condition on the momentum fluxes can be derived from conservation; the sum $\sum_iA_i f^{\rm mom}_i$ is in general non-zero.

*Proof.* Integral momentum balance over the control volume; the wall contributes $-\oint_{\rm wall}p\,\mathbf n\,dS$, which is the unknown. $\square$ (`t6_network.py` N4: $\int\sum_iA_if^{\rm mom}_i\,dt=0.15$ per slab in the test, while mass and energy balance to $10^{-16}$.)

Two classical cases close the momentum balance by an assumption on the wall pressure: a straight constant-area passage ($\mathbf R=0$) and the sudden expansion with the upstream pressure on the step (Borda–Carnot, Prop 2.3). Everything else (tee angles, bends, contractions with vena contracta) enters through measured loss coefficients (Rem 3.8).

### 2.2 A plenum must not be coupled by a plain Riemann problem

**Proposition 2.2 (proved here for a perfect gas).** Let a node at rest $(\rho_J,0,p_J)$ be coupled to a pipe of the same area by the Riemann problem between the node state and the pipe trace. A steady outflow with velocity $u$ requires that the pipe trace is connected to the node state by the rarefaction of the family $u-c$, so
$$u=\frac{2c_J}{\gamma-1}\Big(1-(p/p_J)^{\frac{\gamma-1}{2\gamma}}\Big),\qquad p_J-p=\rho_Jc_J\,u\,(1+O(M)),$$
whereas steady isentropic acceleration from rest gives $p_J-p=\tfrac12\rho_Ju^2(1+O(M^2))$. The ratio of the two pressure differences is $2/M\,(1+O(M))$.

*Proof.* Riemann invariant $u+2c/(\gamma-1)$ and $s$ across the fan; Bernoulli $h+\tfrac12u^2=h_J$, $s=s_J$. Expand in $M=u/c_J$. $\square$ (J7: ratio$\times M=1.889,\ 1.988,\ 1.999$ for $M=0.1,0.01,0.001$.)

At $M=10^{-2}$ the plain Riemann coupling costs 200 dynamic heads. The reason is that the transition from the node (area "$\infty$", rest) to the port is a *stationary* wave of the 0-field (T2 Prop 5.5(a)), which a solver without area information replaces by an acoustic wave. The junction conditions of §3 put the 0-field relations at the port instead.

### 2.3 An area jump with flow must not sit on a pipe face

For $n=1$ the nonconservative term at an area jump is $-\int p\,dA$. On the primitive linear path (T1 C7, T2 §9.9; the pipe kernel `include/stdg/euler/fluctuation.hpp` uses the path linear in $(\rho,u,p,A,\varphi)$) this is $-\bar p\,\Delta A$ with $\bar p=\tfrac12(p_L+p_R)$. Two different questions must be kept apart: what the *centred jump relation* of that path says, and what a *scheme* with that path and a given dissipation actually computes.

**Proposition 2.3 (centred jump relation; proved here for constant density).** Consider a stationary discontinuity at an area jump $A_1\to A_2$, $r=A_1/A_2$, satisfying the generalised Rankine–Hugoniot relations (mass, total enthalpy, and momentum $\Delta[A(\rho u^2+p)]=p_w\Delta A$). Define $K$ by $p_{0,1}-p_{0,2}=K\,\tfrac12\rho u_1^2$. For constant density:
- wall pressure $p_w=\bar p$ (primitive linear path): $K_{\rm lin}=\dfrac{(1-r)^3}{1+r}$;
- wall pressure $p_w=p_1$ (Borda–Carnot): $K=(1-r)^2$.

*Proof.* With $u_2=ru_1$: $A_2(\rho u_2^2+p_2)-A_1(\rho u_1^2+p_1)=p_w(A_2-A_1)$ gives $p_2-p_1$; subtract from the Bernoulli value $\tfrac12\rho u_1^2(1-r^2)$. $\square$ (J5, J6: symbolic. J5 also solves the *compressible jump relation* for a perfect gas at $M=0.02$ by Newton: $K=0.0834$, $\Delta s>0$ at $r=\tfrac12$; $K=-0.3342$, $\Delta s=-9.4\cdot10^{-5}$ at $r=2$. This is still the jump relation, not a discretisation.)

So the centred relation gives a positive loss smaller than Borda–Carnot for an expansion and a *negative* loss (entropy decrease) for a contraction; $K_{\rm lin}=O(\Delta A^3)$ for small jumps. A path linear in other variables gives another $p_w$ and another $K$: the jump relation of a path-conservative scheme is not unique.

**Numerical 2.4 (what the scheme does; `t6_areajump.py` J9, J10).** First-order finite volumes with the fluctuation of the pipe kernel transcribed for a perfect gas (primitive linear path; Roe-type dissipation in primitive variables at the path midpoint with Harten's fix of width $0.1c$; optional low-Mach scaling $z=\min(1,\max(M_L,M_R))$ of the velocity jump after [Rie11]; or the Rusanov option). One area jump on a face, stagnation inflow, static-pressure outflow, steady state converged by Newton to $10^{-13}$; $K$ from the total pressures away from the jump.

| dissipation | jump | $M_1$ | $K$ ($n=40$) | $K$ ($n=80$) | centred $K_{\rm lin}$ | Borda–Carnot |
|---|---|---|---|---|---|---|
| Roe-type, low-Mach scaled | expansion $r=\tfrac12$ | 0.087 | $+0.314$ | $+0.314$ | $+0.083$ | 0.25 |
| Roe-type, low-Mach scaled | contraction $r=2$ | 0.029 | $+0.951$ | $+0.948$ | $-0.333$ | — |
| Roe-type, $z=1$ (kernel default) | expansion $r=\tfrac12$ | 0.024 | $+7.48$ | $+7.48$ | $+0.083$ | 0.25 |
| Roe-type, $z=1$ (kernel default) | contraction $r=2$ | 0.011 | $+32.8$ | $+32.8$ | $-0.333$ | — |
| Rusanov | expansion $r=\tfrac12$ | 0.185 | $+1.03$ | $+1.03$ | $+0.083$ | 0.25 |
| Rusanov | contraction $r=2$ | 0.066 | $+5.90$ | $+5.90$ | $-0.333$ | — |

1. The discrete steady state has **positive** loss and entropy production in every case, contractions included. The dissipation acts on the $O(u)$ velocity jump at the face and dominates the centred defect. An earlier version of this section claimed that dissipation "changes the discrete profile but not the sign problem"; that was wrong for this dissipation and is withdrawn.
2. The loss is **mesh-independent** (it is produced at one face) and **set by the dissipation operator, not by physics**. With $z=1$, $K\,M_1$ is constant ($0.176$ for $M_1=0.004,0.016,0.06$ at $r=\tfrac12$, i.e. $K=43.8$, $11.1$, $2.9$): the pressure loss scales like $\rho c\,u$, the same $O(1/M)$ defect as Prop 2.2. With the low-Mach scaling $K$ is $O(1)$ and weakly Mach dependent ($0.36$, $0.32$, $0.29$ for $M_1=0.034$, $0.071$, $0.147$) and would depend on any cut-off of $z$; it is neither $K_{\rm lin}$ nor Borda–Carnot, nor the handbook value of a contraction.
3. **Smooth area changes converge.** A linear ramp sampled cell-wise (every face carries a jump $\Delta A=O(h)$, the worst case for a continuous $A$): $K=0.0290$, $0.0147$, $0.0074$ (expansion) and $0.106$, $0.056$, $0.029$ (contraction) for $n=30,60,120$, i.e. first order to the reversible limit $K=0$. The path defect per face is $O(\Delta A^3)$.

The same observations were made independently in the review of this chapter (PR #59) with a separate implementation ($K=0.327$; $0.98$; $12.7$ at $M_1=0.014$; ramp $0.0296\to0.0038$).

*Literature (bibliographic data checked; contents cited by title only, the texts were not read for this chapter).* That the limits of path-conservative schemes depend on the numerical viscosity and not only on the path is the subject of [CLMP08] and [AK10] (also T2 Remark 9.5). The Riemann problem and entropy criteria for ducts with discontinuous cross-section are treated in [LT03], [AW04], [KLT08], [HHW12]; numerical methods for the nonconservative duct system in [KT05], [CR09], [RCB12]. As far as we know the stationary wave at an area jump is defined there by the 0-field invariants ($A\rho u$, $H$, $s$), i.e. $K=0$ [to verify against the texts]; this is the default of the two-port node (Prop 3.4(b)).

**Rule.** Inside a pipe $A$ is continuous at element faces (T2 Remark 6.4) and the face term never sees $\Delta A\neq0$ with flow. A discontinuity of $A$ exists only at a node and is handled by the junction conditions with an explicit, physical loss coefficient (§8.1): $K=0$ (reversible), Borda–Carnot for a sudden expansion, data for a contraction. Consequences for the input layer (L1-C/L6): a discontinuity between area pieces of a pipe must split the pipe into two pipes joined by a two-port node, or be rejected; the face area-jump support of the pipe kernel remains correct and useful at rest (well-balancing) and must not be the mechanism for flowing area changes.

## 3. Junction conditions (single phase)

### 3.1 Definition

**Definition 3.1 (junction conditions).** Node variables: pressure $p_J$ and total enthalpy $H_J$. For a volume node they are functions of the node state, $p_J=p(\rho_J,e_J)$, $H_J=h_J$. For a direct junction they are unknowns. Per port the unknowns are $(u_i^*,p_i^*)$, and the star state is $w_i^*=(\hat\rho_i,u_i^*,p_i^*)$ with the thermodynamic state taken **upwind along the $u$-characteristic**:
$$\hat\rho_i=\begin{cases}\rho\big(p_i^*,\,s_i\big)& u_i^*\le0\ \text{(towards the node: entropy of the pipe trace)},\\[2pt]\rho\big(p_i^*,\,h=H_J-\tfrac12u_i^{*2}\big)&u_i^*>0\ \text{(into the pipe: total enthalpy of the node)}.\end{cases}\tag{3.1}$$
Rows, per port $i$:
$$\text{(C)}\quad p_i^*-p_i=\rho_ic_i\,(u_i^*-u_i),\qquad\qquad\text{(M)}\quad p_0(w_i^*)=p_J-K_i\,\tfrac12\hat\rho_i\,u_i^*\lvert u_i^*\rvert .\tag{3.2}$$
Node balances:
$$V\frac{d\rho_J}{dt}=-\sum_iA_i\hat\rho_iu_i^*,\qquad V\frac{d(\rho e)_J}{dt}=-\sum_iA_i\hat\rho_iu_i^*H_i^*,\tag{3.3}$$
with $V=0$ for the direct junction (two algebraic rows).

(C) is the compatibility relation of the acoustic characteristic that leaves the pipe ($u-c$ in the outward coordinate), linearised with the coefficients of the pipe trace; the exact Riemann-invariant form may replace it (same count, same linearisation). (M) says: a stream entering the pipe is accelerated isentropically from the node state, less a loss $K_i$ referred to the port's dynamic head; a stream entering the node has a stagnation pressure that exceeds $p_J$ by its loss. $K_i=0$ for both directions is the ideal (reversible) junction; $K_i=1$ for a stream entering the node is, at low Mach number, the jet that loses its dynamic head ($p_i^*=p_J$).

**Proposition 3.2 (count and regularity; proved here).** (a) Per port there are two unknowns and two rows, independently of the flow direction; a volume node adds nothing, a direct junction adds two unknowns and two rows. (b) In a subsonic state ($\lvert u_i\rvert<c_i$) the number of rows supplied by the node per port equals the number of characteristics that enter the pipe: for $u_i^*>0$ the families $u$ and $u+c$ (rows (M) and the upwinded $H_J$), for $u_i^*<0$ the family $u+c$ (row (M)); the remaining pipe-side information is (C) and, for $u_i^*<0$, the pipe entropy. (c) The fluxes $f(q_i^*)$ and the rows (3.2), (3.3) are continuous, piecewise smooth functions of the unknowns across $u_i^*=0$, although $\hat\rho_i$ jumps there.

*Proof.* (a), (b): counting. (c): $\hat\rho$ enters the mass flux $\hat\rho u^*$, the momentum flux $\hat\rho u^{*2}+p^*$, the energy flux $\hat\rho u^*H^*$, the loss term and $p_0(w^*)=p^*+O(u^{*2})$ only through products with $u^*$. $\square$ (J8: $\lvert\Delta f\rvert/\lvert\Delta u^*\rvert\le7$ across the reversal for a hot pipe at a cold node.)

Item (c) is the design point for D16: flow reversal is decided by the sign of the characteristic speed $u^*$ only. No band, blending width or threshold is introduced. The residual is semismooth (T1 Remark 5.6(i) applies: the branch is frozen within a linear solve).

### 3.2 Entropy

**Proposition 3.3 (proved here).** Let the EOS satisfy $T>0$, $v>0$, $c_p>0$ and let $K_i\ge0$. Then the entropy production of the node,
$$\dot{\mathcal S}_J:=V\frac{d(\rho s)_J}{dt}+\sum_iA_i\hat\rho_iu_i^*s_i^*,$$
is non-negative. For $K\equiv0$ it vanishes if the node is steady and has a single inflow.

*Proof.* Write $\dot m_i=A_i\hat\rho_iu_i^*$ and $\mathsf s(h,p)$ for the entropy as a function of enthalpy and pressure, so that $s_i^*=\mathsf s(H_i^*,p_{0,i})$; $\partial_h\mathsf s=1/T>0$, $\partial_p\mathsf s=-v/T<0$, $\partial_{hh}\mathsf s=-1/(T^2c_p)<0$.
*Volume node.* By the Gibbs relation $d(\rho s)=T^{-1}d(\rho e)-g\,T^{-1}d\rho$ and (3.3),
$\dot{\mathcal S}_J=\sum_i\dot m_i\big[s_i^*-(H_i^*-g_J)/T_J\big]$. For $\dot m_i>0$: $H_i^*=h_J$ and $p_{0,i}\le p_J$, so $s_i^*\ge\mathsf s(h_J,p_J)=s_J$ and the bracket is $\ge s_J-(h_J-g_J)/T_J=0$. For $\dot m_i<0$: $p_{0,i}\ge p_J$, so $s_i^*\le\mathsf s(H_i^*,p_J)\le s_J+(H_i^*-h_J)/T_J$ by concavity in $h$; the bracket is $\le0$ and is multiplied by $\dot m_i<0$.
*Direct junction.* The energy row gives $H_J=\sum_{\rm in}\lvert\dot m_i\rvert H_i^*/\sum_{\rm in}\lvert\dot m_i\rvert$. Then $\dot{\mathcal S}_J\ge\dot m_{\rm in}\big[\mathsf s(H_J,p_J)-\sum_{\rm in}\omega_i\mathsf s(H_i^*,p_J)\big]\ge0$ by Jensen's inequality. Equality statements follow from the equality cases. $\square$

Checks: J3 (800 random three- and four-pipe states, of which the check's undamped Newton converged on 706; the statistics cover only these 706: minimum production, normalised by the throughput, $-1.1\cdot10^{-12}$ for $K=0$ (solver tolerance $10^{-13}$), $\ge3.5\cdot10^{-4}$ for $K_i\in[0,2]$; one inflow: $0.0$; hot and cold inflow: $1.05\cdot10^{-2}$), N3 (every $\tau$ node of the transient runs, including the node storage term).

### 3.3 Special cases and linearisation

**Proposition 3.4 (proved here).** Direct junction, $P=2$, $K=0$. (a) $A_1=A_2$ and a continuous state: $w_i^*=w_i$ (the junction is transparent). (b) $A_1\ne A_2$: the star states satisfy $A_1\rho_1u_1+A_2\rho_2u_2=0$, $H_1=H_2$, $s_1=s_2$, i.e. the invariants of the stationary 0-field (T2 Prop 5.5(a)).

*Proof.* (b): mass and energy rows give $H_1^*=H_2^*=H_J$; (M) gives $p_{0,1}=p_{0,2}=p_J$; $s=\mathsf s(H,p_0)$. (a) follows since the continuous state satisfies all rows. $\square$ (J1: $0.0$; J2: $2\cdot10^{-14}$.)

**Proposition 3.5 (linearisation at rest; proved here).** Linearise about a rest state with common $\rho,c$ and let $w^\mp_i=\delta p_i\mp\rho c\,\delta u_i$ be the amplitudes leaving and entering pipe $i$. For the direct junction
$$w^{+*}=S\,w^-,\qquad S=2\,\mathbf 1a^{\mathsf T}-I,\qquad a_i=A_i/\textstyle\sum_jA_j .$$
$S$ is a reflection that is orthogonal in the inner product weighted by $A$: $S^{\mathsf T}WS=W$, $W={\rm diag}(A_i)$, $S^2=I$. Hence the acoustic energy flux is conserved by the junction, the reflection coefficient is $2A_i/\sum A-1$ and the transmission coefficient $2A_i/\sum A$. For a volume node the node adds the storage $\tfrac{V}{2\rho c^2}\delta p_J^2$ and the same statement holds for the total energy.

*Proof.* (M) linearises to $\delta p_i^*=\delta p_J$, (C) to $\delta p_i^*-\rho c\,\delta u_i^*=w_i^-$, the mass row to $\sum A_i\delta u_i^*=0$; hence $\delta p_J=a^{\mathsf T}w^-$ and $w_i^{+*}=2\delta p_J-w_i^-$. $\mathbf 1a^{\mathsf T}$ is the $W$-orthogonal projector onto constants. $\square$ (J4: the nonlinear solver reproduces $S$ with relative error $1.3\cdot10^{-3}$, $1.3\cdot10^{-4}$ at $\varepsilon=10^{-3},10^{-4}$. A3: pulse through the DG network, reflected $-0.1664$ (theory $-0.1667$), transmitted $0.8320$ (theory $0.8333$).)

**Remark 3.6 (relation to coupling conditions in the literature).** Mass conservation is common to all proposals. They differ in the remaining $P-1$ "momentum-like" conditions: equal pressure [BHK06a, BHK06b], equal momentum flux [CG06, CM08], equal Bernoulli invariant for isothermal/isentropic flow [R15, RFHY15, MR15], kinetic-based conditions [HHW20]; surveys: [BCGHP14]. For the full Euler system, Lang and Mindt [LM18] require mass conservation, equality of the total enthalpy at the junction, and that the entropy of the outgoing pipes is the convex combination of the incoming entropies. Definition 3.1 differs from [LM18] in the mechanical condition: equal *stagnation pressure* instead of equal total enthalpy for all pipes. The reason is the application. For two streams entering the node, the entropies are those of the pipes (only the acoustic wave separates $w^*$ from $w$), so equal total enthalpy requires $\lvert h_1^*-h_2^*\rvert=\tfrac12\lvert u_2^{*2}-u_1^{*2}\rvert<\tfrac12\max c^2$ for subsonic states. A hot and a cold stream of the same pressure with $\lvert h_1-h_2\rvert>\max c^2/2$ therefore cannot merge subsonically under that condition (J8: $1.50>1.00$ in the example, and Newton finds no solution), whereas Definition 3.1 mixes them isobarically with positive entropy production. For streams of equal total enthalpy and entropy the two sets of conditions coincide. No claim is made that Definition 3.1 is new; the comparison with the cited papers is by their stated conditions only.

**Proposition 3.7 (zero throughput; proved here).** At $u_i^*=0$ for all $i$: (a) the conditions reduce to $p_i^*=p_i=p_J$, i.e. equal pressure, for any temperatures of the pipes; (b) for the direct junction the Jacobian is singular, because $H_J$ appears only multiplied by outflow mass fluxes; (c) for the volume node the star-state system is regular.

*Proof.* (a) $p_0=p^*$ at $u^*=0$. (b) The energy row is $\sum_i\dot m_iH_i^*=0$ and $H_J$ enters $H_i^*$ only for $u_i^*>0$. (c) $H_J=h_J$ is a state. $\square$ (J8: singular values $0$, $0.62$, …, $5.2$ for $V=0$; condition number $2.9$ for the node. W3: Newton started $10^{-3}$ away from the rest state, with velocities of both signs at the node, returns to it in 4 iterations for $V>0$.)

This is a physical degeneracy (the mixing-cup enthalpy of a junction without throughput is undefined), not a numerical one, and it is the reason for decision 1 in §0: nodes carry their physical volume. A tee of pipe diameter $D$ has $V\sim AD$; the resulting node time constant $V/(c\sum A)$ is far below the slab size and is handled by the implicit solve.

**Remark 3.8 (losses, angles; data, not tuning).** $K_i$ are physical form-loss coefficients (tee branch and run losses as functions of angle, area ratio and flow split; bends; orifices), taken from measured data, e.g. [I08], and documented per component in the input. They may depend on the flow split. $K_i\ge0$ for every port is *sufficient* for Prop 3.3, not necessary: handbook data for combining flow contain negative coefficients for the branch carrying the lower-velocity stream, which is accelerated by the other stream (ejector effect) [I08; seen only in search-result excerpts of the handbook text and of a review citing it: to verify in the handbook, no diagram number checked]. Such data are admissible if the node's *total* production is non-negative for the actual flow split; at low Mach number and without mixing production this is $\sum_iK_iA_i\hat\rho_i\lvert u_i^*\rvert^3\ge0$ (J11: the production has the sign of this sum, to 2 %, in a case with $K=-0.4$ on one inflow port). The admissibility test of loss data is therefore on the node (the sum over the tabulated range of flow splits at input, the entropy production of the node as a run-time diagnostic), not on the sign of each $K_i$. Tabulated dependences are stored as Chebyshev series (D15). The angle $\mathbf n_i\cdot\mathbf n_j$ enters *only* through $K$: by Prop 2.1 no angle-dependent condition follows from conservation. Without data, $K=0$ (ideal junction) is the documented default; it is an idealisation, not a prediction for a $90^\circ$ tee.

### 3.4 Gravity

**Proposition 3.9 (well-balancing at a node; proved here).** Let every pipe be at rest with $\partial_sp=\rho g_s$ and let all ports of the node be at the same elevation and pressure $p_J$. Then the complete slab residual (pipes, junction rows, node balances) vanishes, for arbitrary and mutually different density (temperature) profiles in the pipes, provided the pipe profiles are in the DG space.

*Proof.* In the pipes the momentum row is $\partial_\xi p-\tfrac{\Delta s}2\rho g_s=0$ identically for polynomial data and all fluxes with a velocity factor vanish; faces are continuous. At the node $u^*=0$, $p^*=p_i=p_J$ satisfies (C), (M) and the balances (Prop 3.7(a)); the junction flux is $f(q^*)=(0,p_i,0)$, equal to the pipe's own flux, so the port fluctuation vanishes. $\square$

W1: $\max\lvert R\rvert=1.9\cdot10^{-15}$ for three pipes with $g_s=(-0.5,0.4,0)$, $\rho_0=(1,0.7,1.3)$, both node types. W2: the state is unchanged after 3 implicit slabs at acoustic CFL $\approx2.5$. W4: a hydrostatic state that is *not* in the DG space (isothermal, exponential) leaves a pipe residual $2\cdot10^{-4}$, $10^{-6}$, $2\cdot10^{-8}$, $7\cdot10^{-11}$, $10^{-12}$ for $N=2..6$: spectral, not exact, in agreement with T2 Remark 6.4.

*Ports at different elevations.* For a node of finite height the port condition (M) is applied to $p_J-\rho_Jg\,(z_i-z_J)$ and the energy flux carries $H+gz_i$. This preserves rest states with uniform node density. It is stated here as a design rule; its entropy consistency for flows through a stratified node is not analysed (§11).

## 4. The junction in the space-time DG scheme

**Definition 4.1 (discrete junction).** (i) The port is an element face whose outer state is $q_i^*$; the fluctuation into the pipe is the full flux difference,
$$D^+_i=f(q_i)-f(q_i^*)\quad(\text{outward orientation; }D^-\text{ with opposite sign for }\sigma_i=-1),$$
lifted with $\ell^-(\xi)$ and projected in $\tau$ as every other face term (T1 C5, C6). (ii) The star unknowns $(u_i^*,p_i^*)$ are nodal values at the $M_t+1$ padded CGL nodes in $\tau$ at which the face fluxes are evaluated (#29: $M_t\ge2N_t+1$), i.e. a Chebyshev series of degree $M_t$ in $\tau$ (D15). Rows (C), (M) are collocated at these nodes. (iii) The node state $Y_J$ is a Chebyshev series of degree $N_t$ and satisfies the time-DG form of (3.3): $L_\tau\hat Y_J=\ell^-Y_J^{\rm prev}-\tfrac{\Delta t}{2V}\Pi^\tau_N\big[\sum_iA_if^{\rho,E}(q_i^*)\big]$. For $V=0$ the two balances are collocated at the same nodes as (ii).

**Proposition 4.2 (discrete conservation; proved here).** With Definition 4.1, the total mass and energy $\sum_iA_i\sum_e\tfrac{\Delta s}2\int u_e(\xi,+1)\,d\xi+VY_J(+1)$ change over a slab only by fluxes at other boundaries. The identity holds to round-off at Newton convergence.

*Proof.* T1 Prop 3.3 gives for each pipe the balance with the port flux $\tfrac{\Delta t}2\int\mathcal I^\tau_{M_t}[f(q_i^*)]\,d\tau$, the integral being the Clenshaw–Curtis sum over the nodes of (ii). Testing the node equation (iii) with the constant gives $V[Y_J]=-\tfrac{\Delta t}2\int\Pi_N^\tau[\sum_iA_if(q_i^*)]d\tau$ and $\int\Pi_Ng=\int g$. The two port integrals use the same nodal values, so they cancel. For $V=0$ the sum vanishes at every node. $\square$

N1/N2 (three pipes, $N=3$, $N_t=2$, 5 slabs): relative change of mass and energy per slab $\le3\cdot10^{-16}$ for both node types, also with $K=(0.5,1,2)$. **Negative control N5:** if the pipes receive a Rusanov flux between $q_i^*$ and their own trace while the balances are written for $f(q_i^*)$, the defect is $1.1\cdot10^{-5}$ per slab. The rule is: *the flux that is balanced must be the flux that is used*.

**Proposition 4.3 (linear stability; proved here at the semi-discrete level, numerical for the slab scheme).** For linear acoustics with the exact upwind flux, the DG energy $E=\sum_iA_i\int(\tfrac{p^2}{2\rho c^2}+\tfrac12\rho u^2)+\tfrac{V}{2\rho c^2}p_J^2$ satisfies $dE/dt\le0$ on the network.

*Proof.* For a symmetric system with symmetriser $H$ and port flux $\hat f=\mathsf A^+q^*+\mathsf A^-q$, the port contributes $\tfrac12q^{*\mathsf T}H\mathsf A^+q^*-\tfrac12q^{\mathsf T}H\lvert\mathsf A^-\rvert q-\tfrac12(q-q^*)^{\mathsf T}H\mathsf A^+(q-q^*)$ to $dE_i/dt$. The first two terms are the energy carried by $w^{+*}$ and $w^-$; summed with weights $A_i$ they cancel by Prop 3.5 (plus the node storage for $V>0$). With (C), $q^*$ is the upwind state and $f(q^*)=\hat f$. The third term and the interior faces are dissipative (T1 Prop 7.1). $\square$ (A2: energy non-increasing over 18 slabs, $E_{\rm end}/E_0=0.99982$; junction power $\sum A_ip_i^*u_i^*\le2.4\cdot10^{-15}$ at every $\tau$ node; A1: $\sum A_i\int p$ conserved to $3\cdot10^{-16}$.)

No nonlinear stability result is claimed for the network scheme (§11).

## 5. n-phase Baer–Nunziato junction

**Status after decision M5 (pairwise gas–gas Dalton forces, T2 Prop. 3.6, Remark 5.8).** This section was derived for C1 *without* Dalton forces. With M5 the following parts are **superseded for the gas phases and must be re-derived** (§11 items 1, 12): the gas rows (C$_k$), (M$_k$) of Definition 5.1, and Prop 5.2(b) and (d). Unaffected: the liquid rows, the node balances of mass and energy, the $\alpha$ rule, the counts of Prop 5.2(a) (as counts), and Prop 5.2(e). The port term that M5 adds is Remark 5 below.

Closure C1 of T2 ($u_I=u_1$, each gas phase feels its own pressure). Per port and phase the unknowns are $(u_{k,i}^*,p_{k,i}^*)$; node variables are $p_{J,k}$, $H_{J,k}$ ($k\in\mathcal K$) and $\alpha_{J,l}$ ($l\in\mathcal G$).

**Definition 5.1 (n-phase junction conditions).**
- *Thermodynamic state of phase $k$ at port $i$:* upwind by the sign of $u_{k,i}^*$ as in (3.1), with $s_{k,i}$ of the pipe or $H_{J,k}$ of the node.
- *Volume fractions at port $i$:* upwind by the sign of the interface velocity $u_{I,i}^*=u_{1,i}^*$: $\hat\alpha_{l,i}=\alpha_{l,i}$ (pipe trace) if $u_{1,i}^*\le0$, $\hat\alpha_{l,i}=\alpha_{J,l}$ otherwise.
- *Rows per port and phase:* (C$_k$) $p_k^*-p_k=\rho_kc_k(u_k^*-u_k)$; (M$_k$) $p_{0,k}(w_k^*)=p_{J,k}-K_{k,i}\tfrac12\hat\rho_ku_k^*\lvert u_k^*\rvert$.
- *Node balances:* for each $k$, mass and energy as (3.3) with fluxes $A_i\hat\alpha_k\hat\rho_ku_k^*$ and $A_i\hat\alpha_k\hat\rho_ku_k^*H_k^*$; for each $l\in\mathcal G$
$$V\frac{d\alpha_{J,l}}{dt}=\sum_iA_i\,(u_{1,i}^*)^-\big(\alpha_{J,l}-\alpha_{l,i}\big)+V\mathcal R_l(Y_J),\qquad x^-=\min(x,0),$$
plus the relaxation sources of T2 Def. 4.1 evaluated at the node state (they act in the volume, not at the ports).

**Proposition 5.2 (derived for C1 without Dalton forces; (b) and (d) superseded for gas phases under M5).** (a) Count: $2nP$ port unknowns and rows; a direct junction adds $3n-1$ node unknowns and $3n-1$ rows. (b) In a subsonic, non-resonant state (T2 Prop 5.2) the rows supplied by the node per port equal the number of entering characteristics: $u_k+c_k$ always (M$_k$), $u_k$ if $u_k^*>0$ ($H_{J,k}$), and the $n-1$ fields of speed $u_I$ if $u_1^*>0$ ($\alpha_J$). (c) For $P=2$, $K=0$, $V=0$ the star states satisfy exactly the 0-field invariants of T2 Prop 5.5(a): $\alpha_l$, $A\,m_ku_k$, $h_k+\tfrac12u_k^2$, $s_k$. (d) The per-phase entropy argument of Prop 3.3 applies to each phase; the mixing entropy of the gases is addressed in §11, item 3. (e) Rest states with $p_k\equiv P$ and arbitrary $\alpha$, $\rho_k$, $A_i$ satisfy all rows.

*Derivation.* (a), (b) by counting with the eigenvalues $\{0,u_I^{(n-1)},u_k,u_k\pm c_k\}$. (c): with one inflow the $\alpha$ row gives $\alpha_J=\alpha_{\rm in}$; the phase rows are those of Prop 3.4(b). (e): Prop 3.7(a) per phase. $\square$ *Status:* no script exercises Definition 5.1. Under M5: (b) used the eigenvalues $u_k\pm c_k$ of T2 Prop. 5.2, which no longer hold for the gases (the Dalton terms act on $\partial_sm_k$ and couple the gas acoustic fields; T2 Prop. 3.7: gas speeds $598/483\to729/518$ m/s at zero slip; hyperbolic only for gas–gas slip below about $2c_{g,\min}$). The gas rows (C$_k$) must then be the left-eigenvector relations of $\mathsf J$ *including* the Dalton terms (numerical eigen-decomposition, T2 Remark 5.8(1)), and whether a per-gas stagnation-pressure row (M$_k$) is still the right mechanical condition is open. (c) holds for uniform gas composition only: composition jumps are no longer contacts (T2 Remark 5.8). (d) does not hold for the gases without the port term of Remark 5.

**Remarks.**
1. *Nonconservative terms.* $\alpha$ is a Riemann invariant of all fields except $u_I$, and $A$ of all fields except the 0-field (T2 Remark 5.6). At a node both jump. The conditions above take the 0-field relations for the area change and a *mixing rule* for $\alpha$. For several inflows with slip and pressure disequilibrium the mixing rule is a modelling closure: it conserves each phase's mass and energy and the mixture energy, but it is not the exact $u_I$-contact relation of T2 Prop 5.5(b). It is the $V\to0$ limit of the node equation for $\alpha$, which is the reason for choosing it.
2. *Phase split.* All ports with liquid outflow receive the same $\alpha_J$ ("homogeneous split"). Real tees separate phases; a split model replaces $\alpha_J$ by $\alpha_J+\Delta_{l,i}$ with data-based $\Delta$ and $\sum_iA_iu^*_{1,i}{}^+\Delta_{l,i}=0$. Not needed for the count, not specified here.
3. *Vanishing phases.* The rows (C$_k$), (M$_k$) of a trace phase are well defined for $\alpha_k\to\alpha_{\min}$; its fluxes are $O(\alpha_k)$ and its node state is slaved by the $\alpha$-scaled relaxation (T2 Prop 4.5). Under C1 the upwinding of $\alpha$ uses the velocity of a liquid that may itself be a trace phase (gas-filled pipe); this is the trace-liquid issue of T2 and is inherited unchanged.
4. *Wall force per phase.* The node absorbs $\mathbf R_k=\sum_iA_i\hat\alpha_k(\hat\rho_ku_k^{*2}+p_k^*)\mathbf n_i$ per phase; the term $\alpha_kp_k\partial_sA$ of the pipe equations has no counterpart to be integrated at the node.
5. *Dalton port term (M5).* The port is a pipe face whose outer state is $q_i^*$. Under M5 every nonconservative face term of T2 is evaluated between the pipe trace $q_i$ and $q_i^*$, **including the pairwise Dalton face term** of T2 §3.5 for each gas pair $j<i'$: forces $\pm A_if_{ji'}$ in the gas momenta and work $\pm A_iV_{ji'}f_{ji'}$ in the gas energies of the *pipe* residual, with the path of T2 §3.5 (gas-density part linear in the mole fractions $x_j$ and in $N$) and its closed form (polynomial division plus one logarithm; series branch for small $\lvert\Delta x_j\rvert$). It is nonzero exactly when the gas composition of the star state differs from that of the pipe trace: for flow from the node into the pipe ($u^*>0$ for the gases, node composition upwinded) with $x_{J}\ne x_{i}$. For flow into the node the star composition is the pipe's and the term vanishes; the composition jump then lies inside the node volume, whose balance must carry $S_{\rm mix}$ (§11 item 3). T2 §3.5: dropping the face term "loses the entropy balance there". Properties that follow from T2 Prop. 3.6(a) without further derivation: the term is conservative pair by pair, so the node balances of mass and of *total* gas energy and Prop 4.2 are unchanged, and the liquid receives nothing. Rest states are preserved (at $u^*=0$ the pipe composition is taken, Prop 5.2(e)); molecular diffusion between a node and a pipe at rest is thereby not represented at the port. Not derived here: the entropy balance of the node with this term, and its interaction with the re-derived rows (C$_k$), (M$_k$).

## 6. Critical flow

### 6.1 The choking condition

**Proposition 6.1 (proved here).** Let a one-velocity fluid model define an isentrope $\rho(p)$, $h(p)$ from a stagnation state, with $dh=dp/\rho$ along it, and let $c^2:=dp/d\rho$ along the same curve. The mass flux $G(p)=\rho\sqrt{2(h_0-h)}$ has $dG/dp=u/c^2-1/u$. Hence $G$ is maximal exactly where $u=c$, with $c$ the sound speed **of the model that defines the isentrope**.

*Proof.* $u\,du=-dp/\rho$ and $d\rho=dp/c^2$. $\square$

C1 (toy stiffened-gas water/steam, $p_0=1$ MPa saturated): frozen composition ($p,T$ equilibrium, no mass transfer) and full equilibrium (HEM) give $u/c_{pT}=1.00000$ and $u/c_{\rm HEM}=1.00000$ at their maxima, with

| $x_0$ | $G_{\rm frozen}$ [kg/m²s] | $p^*/p_0$ | $G_{\rm HEM}$ | $p^*/p_0$ |
|---|---|---|---|---|
| 0.02 | 8995 | 0.575 | 4933 | 0.795 |
| 0.10 | 4210 | 0.598 | 3498 | 0.679 |
| 0.50 | 1950 | 0.587 | 1946 | 0.588 |

The numbers are properties of the toy EOS and are not water data. The structure is general: the critical flux depends on which exchange processes are assumed complete, most strongly at low quality.

### 6.2 Frozen characteristics and the relaxation hierarchy

By T2 Prop 5.2 the BN system has the eigenvalues $\{0,u_I,u_k,u_k\pm c_k\}$ whatever the relaxation rates. A steady solution $J(q)q_s=S(q)$ is singular only where an eigenvalue vanishes: $u_k=\pm c_k$. The **mathematical** sonic condition of the PDE is therefore phasic. The **observed** choking velocity is lower because stiff relaxation changes the propagation speed of long waves.

**Proposition 6.2 (numerical; `t6_sound_speeds.py` S2–S5).** Two-phase BN (C1), stiffened-gas phases, saturated state at 1 MPa, $\alpha=0.5$, linearised about equilibrium at rest with the processes of T2 Def. 4.1 at rates of order $10^6$ s$^{-1}$. The phase speed of the acoustic mode for $k\to0$ equals the thermodynamically defined equilibrium speed of the relaxed subsystem to $10^{-5}$ relative, and for $k\to\infty$ returns to $c_1,c_2$:

| active processes | low-frequency speed [m/s] | thermodynamic reference |
|---|---|---|
| none | 1625.5, 541.6 | $c_1$, $c_2$ |
| U | 1621.574 | $\rho c_f^2=\sum\alpha_k\rho_kc_k^2$ |
| U, P | 79.913 | Wood |
| U, P, T | 66.891 | $c_{pT}$: $-v^2(\partial p/\partial v)_{s,Y}$ of the $p,T$-equilibrium mixture |
| U, P, T, G | 14.857 | $c_{\rm HEM}$: same derivative along the saturation line |

The chain $c_{\rm HEM}<c_{pT}<c_{\rm Wood}<c_f<\max c_k$ holds at 3 pressures $\times$ 7 void fractions (S5), in line with the subcharacteristic results of [FL11, Lund12] cited in T2 Prop 4.8. At $\alpha=10^{-4}$: $c_{\rm HEM}=7.6$ m/s against $c_{pT}=1463$ m/s.

**Numerical 6.3 (dispersion; S6).** All plane-wave modes are damped or neutral for 161 wavenumbers over 8 decades (minimum decay rate $-1.3\cdot10^{-7}$ s$^{-1}$, i.e. round-off). The phase speed is **not** monotone in frequency: for $k\,c_{\rm liq}/{\rm rate}\in[0.018,0.50]$ no propagating mode exists (all modes are overdamped). Signals in this band diffuse; they travel neither at the equilibrium nor at the frozen speed. This band is where a discretization that resolves neither limit operates, and it is the reason why §6.4 demands resolution statements rather than a blended "effective" sound speed.

**Consequences for the scheme.** (i) The number of boundary conditions at a port is decided by the frozen eigenvalues (they define well-posedness of the PDE, Prop 5.2(b)). (ii) The physical choking state is selected by the relaxation terms inside the pipe. (iii) Upwind dissipation scaled with frozen speeds is too large by $c_f/c_{\rm eq}$ in strongly relaxing regions (T2 §4.3, §8.3); with $c_{\rm liq}/c_{\rm HEM}\sim10^2$ this is not a small effect near a break.

### 6.3 Choking of the resolved equations

**Numerical 6.5 (`t6_critical_flow.py` C3).** One-velocity, $p,T$-equilibrium mixture with finite-rate mass transfer $dY/dt=(Y_{\rm eq}-Y)/\theta$ (the U, P, T-relaxed limit of §6.2 with a finite G rate), converging–diverging nozzle ($A_{\rm in}/A_t=4$, $A_{\rm out}/A_t=2$, length 1 m), stagnation 1 MPa, $x_0=0.1$, first-order finite volumes, 100 cells, time-marched to steady state. The outlet condition is chosen by the sign of $u-c$ only.

| | $p_b/p_0=0.97$ | $0.45$ | $0.30$ | isentropic value (C1) |
|---|---|---|---|---|
| $\theta=10^{-7}$ s | 2107 | 3597 | 3597 | $G_{\rm HEM}=3498$ |
| frozen | 2244 | 4305 | 4305 | $G_{\rm frozen}=4210$ |

Throat mass fluxes in kg/m²s. The flux is independent of the back pressure once choked (relative difference $<2\cdot10^{-3}$). The excess over the isentropic values is discretisation error: $+2.83\%\to+1.53\%$ (HEM) and $+2.24\%\to+1.26\%$ (frozen) for $100\to200$ cells, Richardson-extrapolated $+0.22\%$ and $+0.29\%$. Intermediate relaxation times give $G=3597,\,3717,\,4076,\,4305$ for $\theta=10^{-7},3\cdot10^{-4},3\cdot10^{-3},\infty$ s (transit time through the throat region $\sim10^{-3}$ s).

So the same equations give HEM choking, frozen choking and everything between, depending on the Damköhler number $L/(u\theta)$; no critical-flow correlation is evaluated. The run with $\theta=10^{-7}$ s chokes at the equilibrium speed although the wave-speed bound of the scheme is frozen.

### 6.4 Break and reservoir boundaries

**Proposition 6.6 (break as half-Riemann problem; proved here for a perfect gas).** Let a pipe end be open to a reservoir at pressure $p_{\rm res}$. The outflow star state is the state at $x/t=0$ of the fan of the family that leaves the pipe towards the exit: it ends at $p_{\rm res}$ if $u-c<0$ there, otherwise the exit sits at the sonic point of the fan. For a pipe state at rest the exit mass flux is increasing in $p-p_{\rm res}$ down to $p_{\rm sonic}/p=(2/(\gamma+1))^{2\gamma/(\gamma-1)}$ and constant below.

*Proof.* Self-similar rarefaction; $u-c$ is monotone through the fan. $\square$ (C2: $G=0.0970,0.3420,0.4689,0.4689,0.4689,0.4689$ for $p_{\rm res}=0.9,0.6,p_{\rm sonic},0.2,0.05,0$.)

In the junction language a break is a port of a node with prescribed state: rows (C), (M) with $K=1$ for flow into the reservoir ($p^*=p_{\rm res}$ at low Mach number; in general the static pressure condition $p^*=p_{\rm res}$ is used), and the cap $p^*=\max(p_{\rm res},p_{\rm sonic})$, where $p_{\rm sonic}$ is defined by $u^*=c^*$ on the curve (C). The cap is the statement "the characteristic $u-c$ no longer enters the pipe"; it is a complementarity condition between two characteristic relations, not a tuned switch. For flow from a node into a pipe the analogous cap is the maximum of $\hat\rho u^*$ along (M) (Prop 6.1); it limits what a port can draw from a node.

**n phases (derived).** Each phase has its own acoustic characteristic; phase $k$ receives $p_k^*=p_{\rm res}$ while $u_k^*<c_k^*$ and nothing otherwise. With phasic sound speeds the caps are rarely active for the liquid; the mixture chokes upstream of the exit through relaxation, and the exit plane then sees a thin non-equilibrium layer of thickness $O(u\,\theta)$ in which the flow passes from the equilibrium-sonic to the frozen-sonic state.

**Requirements that follow (to L6).**
1. The last elements before a break must resolve the relaxation and acceleration length (pressure falls by tens of percent over a few diameters; 6.5 shows first-order errors of 2–3% at 100 cells per metre for a smooth nozzle). Geometric refinement towards the break in $h$ or $N$ is a mesh rule, with a convergence test of the break flow as acceptance criterion.
2. The discharge coefficient (vena contracta, two-dimensional entrance effects) is a physical input multiplying the port area. It is the only break-specific coefficient of the physics default.
3. Relaxation-rate closures (L5b) determine the choked flux at low quality and subcooled stagnation, where $G_{\rm frozen}/G_{\rm HEM}$ is large. They take the role that non-equilibrium parameters play in the classical models below, and must be validated on blowdown data (L3 gate: Edwards–O'Brien).
4. Resonance (T2 Prop 5.3, [IT92, GL04]): at a port with an area change the 0-field coincides with a sonic acoustic field. The conditions of §3 are for subsonic star states; the caps of Prop 6.6 keep the star state on the subsonic side including the sonic limit. Uniqueness of the junction Riemann problem at the sonic limit is not proved (§11).

5. **Limits of the open end with respect to D10.** The open end cannot represent an orifice smaller than the pipe, and it does not use the discharge model that the analyses to be reproduced prescribe (§6.6). Those cases use the second break element, the critical-flow junction of §6.6 (decision 4, D18). A pipe-end break that must reproduce a correlation flow is modelled as pipe end → volume node → critical-flow junction.

### 6.5 Comparison with critical-flow models of system codes (by mechanism)

| Model | Assumptions | Counterpart in the present formulation |
|---|---|---|
| Homogeneous equilibrium (HEM) | one velocity; $p$, $T$, $g$ equilibrium; isentropic; $G=\max_p\rho u$ | limit of all relaxation rates $\to\infty$ (Prop 6.2 last row; 6.5 with $\theta\to0$) |
| Moody [M65] | thermal equilibrium; slip ratio a free parameter chosen to maximise the flow | $p,T,g$ relaxed, velocity not relaxed; the slip is computed from the momentum equations with finite drag instead of maximised; Moody's value is an upper bound of that family |
| Henry–Fauske [HF71] | no mass transfer upstream of the throat; partial non-equilibrium of the quality derivative at the throat through an empirical parameter | finite G rate: sound speed between $c_{pT}$ and $c_{\rm HEM}$ depending on $L/(u\theta)$ (6.5); the empirical parameter corresponds to the rate closure |
| Trapp–Ransom [TR82], as used in RELAP5 [R5] | characteristic analysis of a two-fluid model: choking where an eigenvalue of the steady system vanishes; applied as a junction model replacing the local momentum equation; subcooled branch by Bernoulli to a throat pressure with a flashing-inception undershoot [AL81] | same criterion (vanishing eigenvalue), applied to the resolved hyperbolic BN system; frozen characteristics by construction; equilibrium effects by relaxation; no replacement of equations at the junction |
| Homogeneous relaxation model [BK90, DZ96] | one velocity, relaxing vapour fraction | the model used in 6.5 |

Reviews: [EL94], [S06]. The comparison is of mechanisms; no formula or constant of these models is used in the open end. The price is items 1–3 of §6.4: resolution near the break and validated rate closures. The Moody and Henry–Fauske fluxes enter only as *data* of the critical-flow junction of §6.6.

*How the codes apply their models (from the independent assessment on PR #59, which read the cited sources; not re-read for this chapter).* In RELAP5 the choking criterion is tested at every junction and time step; a choked junction gets the critical condition, solved with the upstream momentum equations, in place of the downstream pressure, and an unchoked junction is computed normally [RT80]. In effect the flow is $\min(\dot m_{\rm momentum},\dot m_{\rm crit})$, which works there because coarse momentum cells have no sonic limit of their own. CATHARE has no critical-flow correlation in the account of [VFB19]: the break flow is computed by the six-equation model and the flashing closure carries the empirical content [B90], which is the open end of this chapter. MARS-KS, the audit code of the Korean regulator, uses Henry–Fauske by default with a discharge coefficient and a non-equilibrium constant per junction [LOBK20].

### 6.6 Critical-flow junction (decision 4(b), D18)

**What the reproduced analyses prescribe.**
- 10 CFR 50 Appendix K, I.C.1.b [AppK] (read on eCFR, 2026-12-16): "For all times after the discharging fluid has been calculated to be two-phase in composition, the discharge rate shall be calculated by use of the Moody model", with "at least three values of a discharge coefficient applied to the postulated break area, these values spanning the range from 0.6 to 1.0", extended to lower values if the peak clad temperature is found there.
- NRC final safety evaluation of the APR1400 design, Chapter 15 [FSER15] (read by the independent assessment on PR #59 by text search, passages around each hit; not re-read for this chapter): small-break long-term cooling (CELDA): "Break flow is calculated using the Henry-Fauske model for subcooled flow and the Moody model for saturated flow"; feedwater line break (CESEC-III): "break critical flow calculated by the Henry-Fauske/Moody correlation assuming that only saturated liquid is discharged out the break until no liquid remains"; steam-generator relief valves: Moody; large break: RELAP5/MOD3.3K coupled to CONTEMPT4/MOD5, a best-estimate-plus-uncertainty method; steam line break: "Break flow limited by choking at SG nozzle". The words "discharge coefficient" do not occur in that document.
- According to the same assessment, Appendix K (Moody, $C_D$ 0.6–1.0) applies to the small-break evaluation model, not to the large break. [to verify: the critical-flow model and discharge coefficients of the large-break method are in the topical report APR1400-F-A-TR-12004, which nobody on this project has read; the DCD Tier 2 text itself was not read.]
- All these breaks except the double-ended large break discharge from a volume through an area much smaller than the upstream flow area, and the correlation is evaluated at the state of that upstream volume.

**Definition 6.7 (critical-flow junction).** Data: a critical mass flux $G_c(p_0,h_0)$, a discharge coefficient $C_D$ and an area $A_b$. They are inputs of the case (D16); $C_D$ is not calibrated by us. Items (i), (ii) give the two correlation models named above, (iii) the stored surface, (iv) the component.

*(i) Saturated two-phase stagnation state, $h_f(p_0)\le h_0\le h_g(p_0)$: slip-maximised equilibrium flux (Moody model).* Assumptions: both phases at saturation at the local pressure $p$; isentropic expansion from the stagnation state, $x_E(p)=(s_0-s_f(p))/s_{fg}(p)$; phase velocities $u_g=Ku_f$ with a uniform slip ratio $K$; energy $h_0=h_f+x_Eh_{fg}+\tfrac12\big(x_Eu_g^2+(1-x_E)u_f^2\big)$. Then
$$G(p,K)^2=\frac{2\big(h_0-h_f(p)-x_Eh_{fg}(p)\big)}{\big(x_Ev_g/K+(1-x_E)v_f\big)^2\big(x_EK^2+1-x_E\big)},\qquad G_c=\max_{p}\max_KG=\max_pG\big(p,(v_g/v_f)^{1/3}\big).$$
*Status:* derived here from the stated assumptions; the stationary point $K^3=v_g/v_f$ and that it is a maximum are checked symbolically (C4). $K=1$ gives the HEM flux of Prop 6.1. [to verify against the primary text [M65], which was not read: that these are its working equations, and its definition of the stagnation state.] For the toy EOS at 1 MPa the slip-maximised flux is $2.6$, $2.3$, $1.4$ times the HEM flux at $x_0=0.02,0.1,0.5$ (C4).

*(ii) Subcooled or saturated liquid stagnation state, $h_0\le h_f(p_0)$: non-equilibrium throat model (Henry–Fauske).* Assumptions as listed in [SHHW71] (co-authored by the first author of [HF71]) for "saturated or subcooled liquids in converging nozzles": negligible vapour formation between inlet and throat, so that the momentum balance to the throat is the single-phase Bernoulli relation; incompressible liquid; the vapour formed at the throat is in equilibrium at the local pressure; equal phase velocities; and the mass-transfer rate at the throat is the fraction $N$ of the equilibrium rate, $dx/dp\rvert_t=N\,dx_E/dp\rvert_t$ with $N=x_{E,t}/0.14$. The throat pressure $p_t$ and $G_c$ solve
$$G_c^2=\frac{2\,(p_0-p_t)}{v_{l0}},\qquad G_c^2=\left[\frac{N\,(v_{gE}-v_{l0})}{s_{gE}-s_{lE}}\frac{ds_{lE}}{dp}\right]_{t}^{-1},\qquad N=\frac{x_{E,t}}{0.14},\quad x_{E,t}=\frac{s_0-s_{lE}(p_t)}{s_{gE}(p_t)-s_{lE}(p_t)},$$
with subscript $E$ for saturation properties at $p_t$. *Status:* the second relation and the definition of $N$ are equation (5) and assumption 5 of [SHHW71] (read; its scanned equation (2) is illegible and is taken here to be the Bernoulli relation that its assumption 1 names). The constant 0.14 is an empirical constant of the published model (fitted there to steam–water nozzle data); it is part of the prescribed data, not a parameter of this code. [to verify against the primary text [HF71], which was not read: the bound $N\le1$ for $x_{E,t}\ge0.14$, and the general form for two-phase stagnation states ($x_0>0$, with a polytropic exponent for the vapour), which is *not* reproduced here.] C5 (toy EOS, 20 K subcooling at 1 MPa): the two relations have exactly one root below $p_{\rm sat}(T_0)$, $p_t/p_0=0.617$ against $p_{\rm sat}/p_0=0.647$, and $G_{\rm HEM}=25\,682<G_c=26\,703<43\,148$ kg m$^{-2}$s$^{-1}$ (Bernoulli to vacuum).

*(iii) Stored surface.* $G_c$ is generated offline from the EOS of the reproduced analysis (D4 data) by solving (i), (ii) or the model of the reproduced code, and stored as a bivariate Chebyshev series in mapped stagnation variables with recorded provenance (D15). No critical-flow equation is solved at run time. **The stored surface must be continuous in $(p_0,h_0)$.** The two models do not join at $h_0=h_f(p_0)$: for saturated liquid Henry–Fauske/Moody $=1.22$, $1.20$, $1.17$, $1.12$ at 7, 10, 12.5, 15.5 MPa (IF97, computed in the assessment on PR #59). A table built branch by branch would be a discontinuous residual. The rule that joins the subcooled and the saturated model is taken from the reproduced code or, where that is not known, is a documented assumption of the case (D10). For superheated vapour the surface continues with the single-phase critical flux of Prop 6.1.

*(iv) The component.* A critical-flow junction $B$ with area $A_b$ connects a volume node $J$ to a reservoir or a second node $R$. It has no pipe and no port unknowns.
- *Unknown:* one mass flux $g(\tau)$ on $A_b$ per component, positive from $J$ to $R$, a Chebyshev series in $\tau$ of degree $N_t$ like the node unknowns (the row is collocated at the padded $\tau$ nodes and projected, as for the star unknowns).
- *Node state:* $p_J=\sum_k\alpha_kp_k$, $h_J=\sum_km_kh_k/\sum_km_k$. A node stores no momentum (§1), so $(p_J,h_J)$ is a stagnation state. This is what the correlations assume and what the reproduced codes use. A pipe trace is *not* a stagnation state of the flow that leaves through it; a correlation must not be evaluated there (Remark 6.10).
- *Row:*
$$\operatorname{mid}\Big(g+C_DG_c(Y_R),\ \ \frac{\hat v\,g\lvert g\rvert}{2C_D^2}-(p_J-p_R),\ \ g-C_DG_c(Y_J)\Big)=0,\qquad \operatorname{mid}(a,b,c)=\max\big(c,\min(a,b)\big),$$
with $\hat v$ the mixture specific volume of the donor (node $J$ if $g\ge0$, else $R$). The middle argument is row (M) of Definition 3.1 with $K=1$ on the effective area $C_DA_b$ (all dynamic head is lost in the receiving volume, §6.4).
- *Node balances (Definition 5.1):* the mass of phase $k$ in $J$ receives $-A_b\,y_k\,g$ and its energy $-A_b\,y_k\,g\,h_k$, with the phase mass fractions $y_k$ and enthalpies $h_k$ of the donor; $R$, if it is a node, receives the opposite. For $g<0$ the $\alpha$ rule of Definition 5.1 applies with $\alpha_R$. A prescribed phase split of the discharged flow (for example saturated liquid only, as quoted above for the feedwater line break) replaces $y_k$ and is case data (§5 Remark 2).
- *Nonconservative terms:* the component has no pipe face, so no path term arises; the jump of $\alpha$ lies inside the node, as for every port (§5 Remark 1).

**Proposition 6.8 (proved here; C7, C8).** Let $G_c>0$ at both node states. (a) *Root.* The row is continuous and non-decreasing in $g$, strictly increasing except at $g=0$ in the orifice branch, and its first argument exceeds its third. It has the unique root
$$g=\operatorname{clamp}\big(g_{\rm orf},\,-C_DG_c(Y_R),\,C_DG_c(Y_J)\big),\qquad g_{\rm orf}=C_D\,\mathrm{sign}(p_J-p_R)\sqrt{2\lvert p_J-p_R\rvert/\hat v},$$
which is continuous and monotone in $p_J-p_R$ through flow reversal. Multiplying the three arguments by positive scales does not move the root; the scales are those of the solver scaling decision (D17), not chosen by hand. (b) *Pivots.* Choked branch: $\partial r/\partial g=1$ for every $C_D$. Orifice branch: $\partial r/\partial g=\hat v\lvert g\rvert/C_D^2$ and $\partial r/\partial p_J=-1$ at fixed donor density. At $g=0$, $p_J=p_R$ the $2\times2$ block of the row and the node mass balance in $(g,p_J)$ has determinant $A_b\ne0$ (the row is closed by the node storage, as in Prop 3.7(c)). (c) *Entropy.* The flow is throttled from $p_J$ to $p_R$ at the donor enthalpy; since $\partial_ps\rvert_h=-v/T<0$ the production is non-negative, as in Prop 3.3. (d) The row is piecewise smooth with kinks at the two transitions, the same class as the sonic caps (§11 item 11).

*Proof.* (a) Each argument is non-decreasing in $g$ and so are $\min$ and $\max$; $r\to\pm\infty$ with $g$; the root of the middle argument is $g_{\rm orf}$, and $\operatorname{mid}$ of three functions with roots $g_a<g_c$ and $g_b$ has the root $\operatorname{clamp}(g_b,g_a,g_c)$. (b) Differentiation; the block is $\begin{pmatrix}0&-1\\A_b&V\partial_p\rho/\Delta t\end{pmatrix}$. (c) As stated. $\square$ C7: one root for every $p_R\in[0,2.5\,p_J]$ and $C_D=0.6,1$, equal to the closed form to $4\cdot10^{-16}$, all three branches met. C8: choked pivots $1.000000$ for $C_D=0.3,0.6,1$; zero-flow determinant $=A_b$.

**Pipe-end break that must reproduce a correlation flow:** pipe end → volume node (its physical volume) → critical-flow junction. The pipe port keeps its rows (C$_k$), (M$_k$) and its sonic cap. The flow is $C_DA_bG_c(Y_J)$; if the pipe cannot deliver that flux at the upstream state, the node pressure falls until both agree. Whether the sonic cap of the feeding port is active is reported as a diagnostic; it is not used to reject or to switch anything (D16).

**Numerical 6.9 (C9; perfect gas, implicit first-order FV pipe at rest, node of volume 0.02 pipe lengths × area, junction opened at $t=0$, Newton per step).** Newton converges in at most 8 steps per time step in all cases.

| $C_DA_bG_c/(A\,G_{\rm crit})$ | junction flow $A_bg$ | $=C_DA_bG_c(Y_J)$ | pipe flow | simple wave | $p_J/p$ | port Mach |
|---|---|---|---|---|---|---|
| 0.30 | 0.2007 | choked row active | 0.2008 | 0.2010 | 0.801 | 0.177 |
| 0.80 | 0.4084 | choked row active | 0.4089 | 0.4127 | 0.587 | 0.554 |
| 1.45 (correlation above the pipe's own critical flux) | 0.4597 | choked row active | 0.4603 | 0.4689 (sonic) | 0.361 | 1.0000 |

"Simple wave" is the exit flux of the rarefaction from rest whose exit Mach number satisfies $A^*/A=\min(\text{ratio},1)$; the differences are the first-order error of the pipe scheme. In all three cases the junction flow *is* $C_DA_bG_c(Y_J)$. In the third the correlation asks for more than the pipe delivers: the node pressure falls to $0.36\,p$, the port sits at its sonic cap, and the flow is the pipe's sonic flow. The combination therefore realises $\min(\text{pipe delivery},\,C_DA_bG_c)$ without a $\min$ in any row of the port.

**Remark 6.10 (why not a cap or an equality at the pipe port).** An earlier version of this section applied $C_DG_c$ as a cap on the half-Riemann flux of a pipe port, with $G_c$ at the pipe trace, and left a prescribed-flux equality open. Both are withdrawn (D18).
1. *No boundary condition makes a pipe deliver more than its own choked flow.* Along the outgoing characteristic relation $\rho^*u^*$ is maximal at $u^*=c^*$ (Prop 6.1). C6 (perfect gas, flux prescribed as $\chi$ times the critical flux at the star stagnation state): the pivot of the equality row is $-0.83$, $-0.54$, $-0.24$, $-0.035$ for $\chi=0.6,0.8,0.95,0.999$, and for $\chi=1.2$, $1.45$ the row has no root on the star curve and Newton fails within 4 steps. The assessment on PR #59 found the same for the relaxing one-velocity model of 6.5: with fast relaxation a flux 5–50 % above the natural break flux has a root for 0.7–6 ms and then none, because the exit state drains to the natural choked state.
2. *A pipe trace is not a stagnation state.* The simple wave from rest reaches $0.335\,\rho_0c_0$ ($\gamma=1.4$), the nozzle critical flux from the same state taken as stagnation is $0.579\,\rho_0c_0$: ratio 0.58 (0.77 and 0.66 for the toy two-phase model at $x_0=0.02$, $0.1$, from the assessment). A correlation evaluated at the trace is wrong by that factor.
3. *Which flux is larger is not a property of the equations.* IF97, 7–15.5 MPa (assessment on PR #59): Moody/HEM $=1.10$–$1.56$; Henry–Fauske/HEM $=1.02$–$1.79$ for liquid stagnation; homogeneous frozen/HEM $=1.06$–$3.8$; Moody/homogeneous frozen $=0.38$–$1.19$. A fully relaxed resolved model delivers about the HEM flux, below both correlations; a frozen one more than Moody at low quality. For the BN model with unrelaxed velocities the bound is higher still (the liquid never reaches its sound speed). The ratio is set by the relaxation closures, and a design that works for only one sign of it is not acceptable. The toy-EOS ratios at 1 MPa (C10: $1.11$–$1.88$) are illustrative and do not carry over to PWR pressures.

**Scope and caveats.**
1. *What the junction does not do.* It does not force a double-ended break to carry more than the resolved pipe delivers; nothing can (Remark 6.10). With rate closures validated on the same data as the correlations, the open end and the junction should give close flows; the ratio of the resolved flux to $C_DG_c$ is a result of the validation gates with break flow (Edwards–O'Brien, Marviken), which run both elements.
2. *Reporting.* Runs that use a correlation flux for licensing reproduction are labelled as such in the output, separately from best-estimate runs with the open end.
3. *Open (ADR 0018):* the correlation for a node that contains non-condensable gas; the phase split of the discharged flow where the reproduced code prescribes one; the critical-flow model and discharge coefficients of the large-break method.
4. *Primary sources.* [M65] and [HF71] were not read; the tags in (i), (ii) stand.

## 7. KINSOL residual and the line-solve Schur complement

**Unknowns per slab.** Pipe coefficients (T1 Def. 5.1); per node the series $\hat Y_J$ ($(3n-1)(N_t+1)$ numbers) and per port the star values ($2n(M_t+1)$ numbers). The residual rows are Definition 4.1 / 5.1. KINSOL is run with its default tolerances (D16); the semismooth branches (signs of $u^*$, sonic caps) are frozen within a linear solve (T1 Remark 5.6).

**Proposition 7.1 (Jacobian structure; proved here by inspection of Def. 4.1, numerical in A4).**
(a) There are no pipe–pipe blocks. Each pipe block is block tridiagonal (T1 Prop 5.2).
(b) The star values of port $i$ enter only the port element of pipe $i$, through $f(q_i^*)$ at $M_t+1$ nodes projected to degree $N_t$: rank $\le m(N_t+1)$. The junction rows depend on pipe $i$ only through the port trace in row (C) and the upwinded entropy.
(c) With the pipes eliminated by their line solves, the Schur complement acts on the node unknowns only: $\mathcal S=D-\sum_iC_iT_i^{-1}B_i$. Two nodes are coupled in $\mathcal S$ iff a pipe connects them: $\mathcal S$ has the sparsity of the network graph.

A4 (three pipes, 10 elements each, $N=5$, $N_t=3$, 1468 unknowns): pipe–pipe blocks and non-adjacent element blocks are exactly zero; rank$(B_i)=8=m(N_t+1)$, rank$(C_i)=4=N_t+1$ (one characteristic per port); the Schur solve on 28 junction unknowns reproduces the monolithic solve to $1.6\cdot10^{-14}$; ${\rm cond}(\mathcal S)=7.7\cdot10^2$ ($V=0$), $1.2\cdot10^3$ ($V>0$).

**Algorithm (preconditioner application).** For each pipe one block-Thomas factorisation (T1 Remark 5.5). The columns $T_i^{-1}B_i$ need solves only for right-hand sides supported in the port elements; with the sweep ordered so that a port element is eliminated last, its corner block is the last pivot. A pipe between two nodes contributes two corner blocks and two cross blocks. $\mathcal S$ is assembled once per Jacobian update and factorised with a sparse or dense LU. Size: $\sum_J[(3n-1)(N_t+1)+2nP_J(M_t+1)]$; the star values can be eliminated locally per $\tau$ node ($2nP_J\times2nP_J$ systems), leaving $(3n-1)(N_t+1)$ per node. For $n=3$, $N_t=3$ this is 32 per node; a plant model with $10^2$ nodes gives a Schur system of order $3\cdot10^3$ with graph sparsity.

**Remarks.** (i) The volume node makes $D$ non-singular at zero throughput (Prop 3.7); for $V=0$ the preconditioner inherits the singularity. (ii) Point kinetics and pump shafts are further bordered rows of the same kind (T1 C10). (iii) The structure statement is for the frozen Jacobian; conditioning of $\mathcal S$ for the BN system at low Mach number has not been measured (§11).

## 8. Components as junction conditions

### 8.1 Abrupt area change

A two-port node with $A_1\ne A_2$. Default: $K=0$ (reversible, Prop 3.4(b)), which is the limit of a smooth nozzle. Sudden expansion in the flow direction: $K=(1-r)^2$ on the outflow port referred to the upstream dynamic head (Prop 2.3); J6 confirms $\Delta s>0$ for a perfect gas ($K=0.2501$ at $M=0.02$, $0.2669$ at $M=0.3$ for $r=\tfrac12$). Sudden contraction: data [I08]. Because the reference velocity changes with the flow direction, $K$ is a function of the sign of $u^*$, which is the same characteristic sign that already selects the branch in (3.1).

### 8.2 Valves

**Proposition 8.3 (proved here; (d) numerical for a toy system).** Model a valve of opening $\phi=A_v/A_p\in[0,1]$ as isentropic contraction to the throat followed by a Borda–Carnot expansion. (a) At low Mach number $K(\phi)=(1/\phi-1)^2$. (b) For $\phi>0$ the loss relation in product form,
$$(1-\phi)^2\,\dot m\lvert\dot m\rvert=2\rho\,\phi^2A_p^2\,\Delta p_0,$$
is polynomial in $\phi$ and gives $\Delta p_0=0$ for $\phi=1$. Its solution satisfies $\dot m/\phi\to A_p\sqrt{2\rho\,\Delta p_0}$ for $\phi\to0$, so $\dot m\to0$ continuously. **At $\phi=0$ the product form must not be used as a residual row:** it reduces to $\dot m\lvert\dot m\rvert=0$, whose gradient at the closed state $\dot m=0$ vanishes in every unknown ($\partial_{\dot m}=2\lvert\dot m\rvert=0$, $\partial_{\Delta p_0}=2\rho\phi^2A_p^2=0$). The row for $\phi=0$ is the exact wall condition
$$\dot m=0\qquad(\phi=0),$$
or, if the valve data provide a seat-leakage conductance $C_\ell$ (a measured coefficient with provenance), $\dot m=C_\ell\,\Delta p_0$. (c) Compressible: the throat mass flux is $G(p_t)$ of Prop 6.1 with $p_t=\max(p_{\rm down},p_{\rm crit})$; it is continuous, monotone, constant below $p_{\rm crit}$ and $C^1$ at $p_{\rm crit}$. (d) Conditioning for $\phi\to0^+$ (toy two-port with the two characteristic rows, V3): the Jacobian with the product-form row has condition number $\propto\phi^{-1}$ at the flowing solution and $\propto\phi^{-2}$ at a no-flow state; with the row written as $K(\phi)\dot m\lvert\dot m\rvert=2\rho A_p^2\Delta p_0$ it is $\propto\phi^{-1}$; after normalising each row by its own norm it is bounded (below 3.3 in the toy) and tends to that of the closed row.

*Proof.* (a) Borda–Carnot with $u_t=u/\phi$. (b) Multiply $\Delta p_0=K\tfrac12\rho u^2$, $u=\dot m/(\rho A_p)$, by $\phi^2$; gradient by differentiation. (c) $dG/dp=0$ at the maximum. $\square$ (V1, V2; V3: singular values $(1.73,1,0)$ for the product row and $(1.93,1,0.52)$ for the closed row at $\phi=0$, $\dot m=0$; measured slopes $-1.00$, $-2.00$, $-1.03$.)

**Closure rule (no threshold).** "Closed" is the exact state $\phi=0$, like a characteristic sign: the stem position is a Chebyshev series in $\tau$ per slab, limited by the seat, and at every padded $\tau$ node where $\phi=0$ exactly the row is $\dot m=0$ (or the leakage row); for $\phi>0$, however small, it is the product form. There is no opening below which the valve is "treated as closed". The price is the conditioning of (d) for small $\phi>0$. It is a row-scaling effect, so the row scale must be part of the residual definition (analytic row norm), not a solver tolerance; with D16 (default KINSOL settings) this is a requirement on L7, and the behaviour of the scaled row within the T1 block preconditioner is untested (§11 item 14). An earlier version of this proposition said that the product form "has no singularity at closure"; that was wrong for Newton's method and is withdrawn.

Row (M) of the downstream port is replaced by (b) or (c). Real valve characteristics ($C_v(\phi)$ or $K(\phi)$ tables, contraction coefficient, leakage) are data and are stored as Chebyshev series in $\phi$; the stem position $\phi(t)$ is a Chebyshev series in $\tau$ per slab, or an ODE state for check valves and controlled valves (L7). A loss law with finite $K$ at $\phi=0$ does not close the valve and is not an admissible closed state. Entropy: Prop 3.3 with $K\ge0$.

### 8.3 Critical-flow junction

Breaks smaller than the pipe, relief and safety valves and ruptured tubes are critical-flow junctions (Definition 6.7(iv)) between a volume node and a reservoir or second node: area $A_b$, $C_D$, a stored $G_c$ surface, optionally a prescribed phase split. A relief valve combines it with an opening $\phi(t)$ on $A_b$; at $\phi=0$ the row is $g=0$ exactly, as in §8.2. Like every component of this section it is a law at a node, not a pipe boundary condition.

### 8.4 Pumps

A pump is a **volume node** (the pump volume) with two ports, a shaft speed $\omega(t)$, and
$$\text{(M) at the discharge port: } p_0=p_J+\rho_Jg\,H_p,\qquad\text{energy balance source: } +\tau_{\rm hyd}\,\omega,\qquad I\dot\omega=\tau_{\rm motor}-\tau_{\rm hyd}-\tau_{\rm fr}.$$
A volume is required: at zero flow the dissipated shaft power heats the pump inventory, which a flux-form two-port relation $\dot m(H_{\rm out}-H_{\rm in})=\tau\omega$ cannot represent.

**Definition 8.1 (homologous curves in Chebyshev form).** With $a=\omega/\omega_R$, $v=Q/Q_R$, $r^2=a^2+v^2$, $(c,s)=(a,v)/r$:
$$\frac{H_p}{H_R}=r^2\,W_H,\qquad\frac{\tau_{\rm hyd}}{\tau_R}=r^2\,W_B,\qquad W(c,s)=E(c)+s\,O(c),\quad E=\sum_ne_nT_n(c),\quad O=\sum_no_n\frac{T_n'(c)}n .$$

**Proposition 8.2 (proved here).** (a) $T_n(c)=\cos n\theta$ and $s\,T_n'(c)/n=\sin n\theta$ for $(c,s)=(\cos\theta,\sin\theta)$: Definition 8.1 is the Fourier series of the four-quadrant curve in the angle of the $(a,v)$ plane, written with Chebyshev series in $c$ only; $E$ and $sO$ are obtained from samples at the CGL nodes $c_j=\cos(\pi j/M)$ on the upper and lower half circle. One pair of series replaces the eight octant tables of the classical representation and is continuous through all quadrant boundaries; $r^2W$ is $C^1$ at $a=v=0$. (b) **Second-law admissibility.** The power dissipated in the pump, $\tau_{\rm hyd}\omega-\rho gH_pQ$, is non-negative in all four quadrants iff
$$W_B(\theta)\cos\theta-\eta_R\,W_H(\theta)\sin\theta\ \ge0\quad\forall\theta,\qquad\eta_R=\frac{\rho gH_RQ_R}{\tau_R\omega_R}.$$
Under this condition the pump node has non-negative entropy production.

*Proof.* (a) Chebyshev identities. (b) Divide the dissipated power by $\tau_R\omega_Rr^3$; the node's entropy production is Prop 3.3 plus (dissipated power)$/T_J$. $\square$

P1: identities to $3\cdot10^{-15}$. P2: a model with sign-correct losses ($v\lvert v\rvert$, $a\lvert a\rvert$) is reproduced with maximum error $9.5\cdot10^{-3},2.1\cdot10^{-3},5.0\cdot10^{-4},1.1\cdot10^{-4}$ for $M=8,16,32,64$ (rate 2.1: algebraic, because physical loss terms have kinks at flow and speed reversal); a smooth homogeneous-quadratic curve is exact with degree 2. P3: the sign-correct model satisfies the admissibility condition ($\min=0.077$, $\eta_R=0.68$) and so do its truncated series; a smooth polynomial model without $\lvert\cdot\rvert$ violates it in reverse flow ($\min=-0.238$ at $\theta=-\pi/2$). Admissibility of a supplied pump curve is therefore a check to run on input data, in particular on the truncated series.

Classical homologous representations: [WS93], [R5] (not used beyond the definitions of $a$, $v$, head and torque ratios). Two-phase degradation multipliers are data (Chebyshev series in $\alpha$) and belong to L7.

## 9. Implementation consequences (L6, L7)

1. Data model: node = {volume $V>0$, ports (pipe, end, $A$, $\mathbf n$, $z$, $K$-model), optional component (valve, pump, reservoir)}. A direct junction is not offered as an input option.
2. Port face: outer state $q^*$ from Definition 3.1 / 5.1; fluctuation $f(q)-f(q^*)$; evaluated once per padded $\tau$ node and used by both the pipe and the node balance (Prop 4.2).
3. Star unknowns are nodal values at the padded $\tau$ nodes; node states are Chebyshev series of degree $N_t$; the node equations use `time_dg_operator` and `l2_project` of `stdg::cheb` (D15). No other basis and no quadrature rule appears.
4. Branches: sign of $u_k^*$ (thermodynamic upwinding), sign of $u_1^*$ ($\alpha$ upwinding under C1), sonic caps, the exact closed-valve state $\phi=0$, and the two transitions of the critical-flow junction row (§6.6). All are characteristic signs or exact states; none has a tolerance. They are frozen within a linear solve.
5. Jacobian: analytic derivatives of rows (C), (M) and of $\hat\rho$ per branch; port blocks of rank $\le m(N_t+1)$; Schur complement on node unknowns (§7).
6. Loss, discharge, valve and pump data: Chebyshev series with recorded provenance; admissibility checks at input (Prop 8.2(b) for pumps; for loss data the node-level condition of Remark 3.8, $\sum_iK_iA_i\hat\rho_i\lvert u_i^*\rvert^3\ge0$ over the tabulated flow splits, not $K_i\ge0$ per port, which would reject measured combining-tee data).
7. Tests for the L6 gate (from this chapter): J1–J4, J8, N1–N5, W1–W4 ported to the C++ network; Prop 3.5 pulse test; break flow convergence test (§6.4 item 1); natural-circulation loop started from the hot/cold rest state of W1.
8. *Cost of row (M).* The stagnation pressure $p_0=\mathsf p(H,s)$ is an inverse EOS evaluation per port, phase and padded $\tau$ node. For a cone EOS it is closed form; for the IF97 surrogates (D4), including metastable states, it is an inner Newton iteration or needs a dedicated backward surrogate $\mathsf p(h,s)$ with the consistency error that implies. Its derivatives enter the analytic Jacobian by the implicit-function theorem. The cost has not been measured.
9. Input-layer consequences (to L1-C/L6 as follow-ups, not changed in this work package): a direct junction ($V=0$) is not offered (decision 1); a discontinuity between area pieces of a pipe becomes a two-port node or is rejected (§2.3); a pump is a volume node with the homologous relation (§8.4), not a bare two-port $\Delta p$ relation; a valve loss law must close exactly (§8.2).
10. Break elements (D18): the open end of §6.4 as a pipe boundary; the critical-flow junction of §6.6 as a node component with its own data files ($G_c$ series, $C_D$, $A_b$, optional phase split) and a separate label in the output. There is no per-port flux cap.

## 10. Verification summary

| Script | Checks | Content |
|---|---|---|
| `t6_junction.py` | 25 | junction solver: identity, nozzle invariants, random states (balance, entropy), linearisation, area-jump loss coefficients of the centred jump relation, plenum coupling, comparison with equal total enthalpy, zero throughput, flux continuity at reversal, negative loss coefficient on one port |
| `t6_areajump.py` | 7 | first-order FV with the pipe-kernel fluctuation at an area-jump face: discrete loss for three dissipation operators, mesh independence, Mach scaling; convergence for a smooth area change |
| `t6_acoustic.py` | 12 | linear network: conservation, energy, reflection/transmission, Jacobian structure, Schur complement |
| `t6_network.py` | 12 | Euler network, space-time Chebyshev DG, Newton: conservation at round-off ($V=0$, $V>0$, with losses), entropy, momentum defect, negative control |
| `t6_wellbalanced.py` | 5 | hydrostatic hot/cold rest state with gravity; return to rest across flow reversal; spectral decay for non-polynomial states |
| `t6_sound_speeds.py` | 7 | two-phase BN with relaxation: frozen eigenvalues, hierarchy of equilibrium speeds, subcharacteristic chain, stability, overdamped band |
| `t6_critical_flow.py` | 18 | critical flux and $u=c$; break half-Riemann problem; resolved relaxing nozzle; correlation models (slip-maximised flux, subcooled non-equilibrium relations); rejected equality at a pipe port; critical-flow junction: root, pivots, blowdown through pipe, node and junction |
| `t6_components.py` | 12 | pump curves in Chebyshev form and admissibility; valve, closed-valve rank and conditioning |

Run: `python3 -m venv /tmp/t6venv && /tmp/t6venv/bin/pip install numpy scipy sympy && OMP_NUM_THREADS=1 /tmp/t6venv/bin/python docs/theory/checks/t6_run_all.py`. The scripts are verification tools: their tolerances are verification tolerances, their Newton iteration uses a dense difference Jacobian for toy sizes, and `t6_twophase.py` uses stiffened-gas phases with illustrative parameters (form of [LMS04]), not IF97.

## 11. Open items and risks

1. **n-phase junction not run, and superseded for gas phases.** Definition 5.1 and Prop 5.2 are derived by counting and by reduction to T2's invariants for C1 without Dalton forces; no script implements them. Under M5 the gas rows (C$_k$), (M$_k$) and Prop 5.2(b), (d) must be re-derived with the eigenstructure of $\mathsf J$ including the Dalton terms (T2 Remark 5.8), which is known only numerically and is hyperbolic only for bounded gas–gas slip (T2 Prop. 3.7).
2. **Several inflows with slip.** The $\alpha$ mixing rule is a closure (§5 Remark 1). Its error against the exact $u_I$-contact relations, and the convergence error of path-conservative schemes at such contacts (T2 Remark 9.5), are to be measured in L6.
3. **Mixing entropy of the gas phases at a node.** The ideal mixing entropy is concave and homogeneous of degree one in the gas mole numbers, hence superadditive: merging streams does not decrease it if all outgoing streams have the node's gas composition. With phase-wise different $u_k^*$ per port, outgoing *flows* can have different compositions, which is an unmixing. Whether the total production stays non-negative then is open; it holds if the gas velocities at a port coincide (fast gas–gas velocity relaxation, D5).
4. **Well-posedness.** Only the linearisation at rest (Prop 3.5) and the counts are proved. Existence and uniqueness of the junction Riemann problem for subsonic data away from rest, and at the sonic caps (resonance), are not proved. J3: undamped Newton converged for 706 of 800 random states; the failures are iterates that cross a flow reversal and are attributed to the solver of the check, not shown to be non-existence.
5. **Nonlinear stability of the network scheme** is not addressed; Prop 4.3 is linear and semi-discrete.
6. **Resolution near breaks.** 6.5 is first order and one-velocity. The corresponding study with the DG scheme and the full BN model, including the exit non-equilibrium layer and the excess dissipation of frozen-speed upwinding (factor $c_f/c_{\rm eq}$), is the main risk for the LOCA layers.
7. **Ports at different elevations** (§3.4): rule stated, entropy consistency for flow through a stratified node not analysed.
8. **Phase split at tees, loss data for two-phase flow, pump degradation:** empirical inputs outside this chapter.
9. **Schur complement** conditioning at low Mach number and for BN has not been measured; A4 is linear acoustics. **Volume-node conditioning:** the volume node is regular at zero throughput (Prop 3.7(c)) but not well conditioned for large steps. In the direction of the node enthalpy the only Jacobian entry at zero throughput is the storage term $O(V/\Delta t)$, against flux entries $O(A\rho c)$, so the condition number grows like $\Delta t\,c\sum_iA_i/V=\Delta t/\tau_{\rm node}$ (estimate from the review of PR #59; for a tee $\tau_{\rm node}\sim10^{-4}$ s, i.e. $10^4$ at $\Delta t=1$ s). To be measured: $\mathrm{cond}(\mathcal S)$ against $\Delta t/\tau_{\rm node}$ at zero throughput, with the row scaling defined by the discretisation (D16).
10. **Pump curves:** kinks at reversal limit the convergence of the series to algebraic (rate $\approx2$); a representation with built-in admissibility (Prop 8.2(b) by construction) is not known to us.
11. **Semismoothness.** KINSOL's convergence across characteristic sign changes, the sonic caps, the critical-flow junction row and the valve closure with default settings is untested in the C++ code; W3 is a dense-Newton toy.
12. **Dalton port term (M5).** §5 Remark 5 states where the pairwise Dalton face term of T2 §3.5 enters at a port. Not derived: the entropy balance of a node with gas composition different from an outflow pipe, including this term and $S_{\rm mix}$ of the node; the port relations for gases replacing (C$_k$), (M$_k$); diffusion between node and pipe at rest.
13. **Critical-flow junction (§6.6, D18).** The cap on a port flux and the prescribed-flux equality are withdrawn (Remark 6.10). Open: (i) the correlation surface for a node that contains non-condensable gas; (ii) the phase split of the discharged flow where the reproduced code prescribes one; (iii) the rule joining the subcooled and saturated models, and the critical-flow model and discharge coefficients of the large-break method (topical report not read); (iv) primary texts [M65], [HF71] not read: the equations of Def 6.7(i), (ii) are derived from the stated assumptions (Moody) or taken from [SHHW71] (Henry–Fauske, liquid stagnation only); (v) the junction is checked for a perfect gas with a first-order pipe only (C7–C9), not in the DG network code and not for $n$ phases.
14. **Valve near closure.** Conditioning $\phi^{-1}$ to $\phi^{-2}$ of the unscaled row (Prop 8.3(d)); the analytic row scaling and its behaviour in the T1 block preconditioner are untested. Leakage data, if any, are an input.
15. **Area jumps in existing inputs and kernels.** The face area-jump path of the pipe kernel is exact at rest only (Num 2.4). Input examples with a sudden expansion inside a pipe, and the handling of discontinuous area pieces, need the follow-up of §9 item 9.

## References

Bibliographic data of entries with a DOI and without a mark were checked against Crossref (DOI resolved, title/authors/journal/volume/pages) on 2026-12-16. "[to verify]" = not confirmed by that check. What each paper contains is cited only as far as stated in the text; [LM18]'s coupling conditions were read from its abstract.

- [AK10] R. Abgrall, S. Karni, A comment on the computation of non-conservative products, *J. Comput. Phys.* 229 (2010) 2759–2763. doi:10.1016/j.jcp.2009.12.015
- [AppK] U.S. Code of Federal Regulations, Title 10, Part 50, Appendix K, "ECCS Evaluation Models", section I.C.1.b (Discharge Model). Read at ecfr.gov on 2026-12-16 (text current as of 2026-12-14).
- [AW04] N. Andrianov, G. Warnecke, On the solution to the Riemann problem for the compressible duct flow, *SIAM J. Appl. Math.* 64 (2004) 878–901. doi:10.1137/S0036139903424230
- [AL81] Md. Alamgir, J. H. Lienhard, Correlation of pressure undershoot during hot-water depressurization, *J. Heat Transfer* 103 (1981) 52–55. doi:10.1115/1.3244429
- [ADR18] Decision record `docs/decisions/0018-break-flow-critical-flow-junction.md` (D18) and the independent assessment of the break-flow model on PR #59 (issue comment 7782524235); source of the IF97 flux ratios and of the statements about [FSER15], [RT80], [VFB19], [LOBK20] quoted in §6.5–6.6.
- [B90] D. Bestion, The physical closure laws in the CATHARE code, *Nucl. Eng. Des.* 124 (1990) 229–245. doi:10.1016/0029-5493(90)90294-8 (not read; cited via [ADR18])
- [BCGHP14] A. Bressan, S. Čanić, M. Garavello, M. Herty, B. Piccoli, Flows on networks: recent results and perspectives, *EMS Surv. Math. Sci.* 1 (2014) 47–111. doi:10.4171/emss/2
- [BHK06a] M. K. Banda, M. Herty, A. Klar, Gas flow in pipeline networks, *Netw. Heterog. Media* 1 (2006) 41–56. doi:10.3934/nhm.2006.1.41
- [BHK06b] M. K. Banda, M. Herty, A. Klar, Coupling conditions for gas networks governed by the isothermal Euler equations, *Netw. Heterog. Media* 1 (2006) 295–314. doi:10.3934/nhm.2006.1.295
- [BK90] Z. Bilicki, J. Kestin, Physical aspects of the relaxation model in two-phase flow, *Proc. R. Soc. Lond. A* 428 (1990) 379–397. doi:10.1098/rspa.1990.0040
- [BLV17] A. Bermúdez, X. López, M. E. Vázquez-Cendón, Treating network junctions in finite volume solution of transient gas flow models, *J. Comput. Phys.* 344 (2017) 187–209. doi:10.1016/j.jcp.2017.04.066 (volume-node treatment of junctions in a finite-volume setting; related work, not used)
- [CG06] R. M. Colombo, M. Garavello, A well posed Riemann problem for the p-system at a junction, *Netw. Heterog. Media* 1 (2006) 495–511. doi:10.3934/nhm.2006.1.495
- [CLMP08] M. J. Castro, P. G. LeFloch, M. L. Muñoz-Ruiz, C. Parés, Why many theories of shock waves are necessary: convergence error in formally path-consistent schemes, *J. Comput. Phys.* 227 (2008) 8107–8129. doi:10.1016/j.jcp.2008.05.012
- [CR09] S. Clain, D. Rochette, First- and second-order finite volume methods for the one-dimensional nonconservative Euler system, *J. Comput. Phys.* 228 (2009) 8214–8248. doi:10.1016/j.jcp.2009.07.038
- [CM08] R. M. Colombo, C. Mauri, Euler system for compressible fluids at a junction, *J. Hyperbolic Differ. Equ.* 5 (2008) 547–568. doi:10.1142/S0219891608001593
- [DZ96] P. Downar-Zapolski, Z. Bilicki, L. Bolle, J. Franco, The non-equilibrium relaxation model for one-dimensional flashing liquid flow, *Int. J. Multiphase Flow* 22 (1996) 473–483. doi:10.1016/0301-9322(95)00078-X
- [EL94] E. Elias, G. S. Lellouche, Two-phase critical flow, *Int. J. Multiphase Flow* 20 (1994) 91–168. doi:10.1016/0301-9322(94)90071-X
- [FSER15] U.S. NRC, Final Safety Evaluation Report for the APR1400 standard design, Chapter 15 (Transient and Accident Analyses), ADAMS ML18176A051. (Quotations as read by the assessment [ADR18]; not re-read for this chapter.)
- [FL11] T. Flåtten, H. Lund, Relaxation two-phase flow models and the subcharacteristic condition, *Math. Models Methods Appl. Sci.* 21 (2011) 2379–2407. doi:10.1142/S0218202511005775
- [GL04] P. Goatin, P. G. LeFloch, The Riemann problem for a class of resonant hyperbolic systems of balance laws, *Ann. Inst. H. Poincaré Anal. Non Linéaire* 21 (2004) 881–902. doi:10.1016/j.anihpc.2004.02.002
- [HF71] R. E. Henry, H. K. Fauske, The two-phase critical flow of one-component mixtures in nozzles, orifices, and short tubes, *J. Heat Transfer* 93 (1971) 179–187. doi:10.1115/1.3449782
- [HHW12] E. Han, M. Hantke, G. Warnecke, Exact Riemann solutions to compressible Euler equations in ducts with discontinuous cross-section, *J. Hyperbolic Differ. Equ.* 9 (2012) 403–449. doi:10.1142/S0219891612500130
- [HHW20] Y. Holle, M. Herty, M. Westdickenberg, New coupling conditions for isentropic flow on networks, *Netw. Heterog. Media* 15 (2020) 605–631. doi:10.3934/nhm.2020016
- [I08] I. E. Idelchik, *Handbook of Hydraulic Resistance*, 4th ed., Begell House, 2008. doi:10.1615/978-1-56700-251-5.0 (book; no specific diagram cited)
- [IT92] E. Isaacson, B. Temple, Nonlinear resonance in systems of conservation laws, *SIAM J. Appl. Math.* 52 (1992) 1260–1278. doi:10.1137/0152073
- [KLT08] D. Kröner, P. G. LeFloch, M. D. Thanh, The minimum entropy principle for compressible fluid flows in a nozzle with discontinuous cross-section, *ESAIM: M2AN* 42 (2008) 425–442. doi:10.1051/m2an:2008011
- [KT05] D. Kröner, M. D. Thanh, Numerical solutions to compressible flows in a nozzle with variable cross-section, *SIAM J. Numer. Anal.* 43 (2005) 796–824. doi:10.1137/040607460
- [LOBK20] I. Lee, D. Oh, Y. Bang, Y. Kim, Effect of critical flow model in MARS-KS code on uncertainty quantification of large break loss of coolant accident (LBLOCA), *Nucl. Eng. Technol.* 52 (2020) 755–763. doi:10.1016/j.net.2019.09.014 (abstract read by [ADR18]; not read here)
- [LM18] J. Lang, P. Mindt, Entropy-preserving coupling conditions for one-dimensional Euler systems at junctions, *Netw. Heterog. Media* 13 (2018) 177–190. doi:10.3934/nhm.2018008
- [LMS04] O. Le Métayer, J. Massoni, R. Saurel, Elaborating equations of state of a liquid and its vapor for two-phase flow models, *Int. J. Therm. Sci.* 43 (2004) 265–276. [to verify; source of the stiffened-gas form only, parameter values in the scripts are illustrative]
- [LT03] P. G. LeFloch, M. D. Thanh, The Riemann problem for fluid flows in a nozzle with discontinuous cross-section, *Commun. Math. Sci.* 1 (2003) 763–797. doi:10.4310/CMS.2003.v1.n4.a6
- [Lund12] H. Lund, A hierarchy of relaxation models for two-phase flow, *SIAM J. Appl. Math.* 72 (2012) 1713–1741. doi:10.1137/12086368X
- [M65] F. J. Moody, Maximum flow rate of a single component, two-phase mixture, *J. Heat Transfer* 87 (1965) 134–141. doi:10.1115/1.3689029
- [MHN19] Y. Mantri, M. Herty, S. Noelle, Well-balanced scheme for gas-flow in pipeline networks, *Netw. Heterog. Media* 14 (2019) 659–676. doi:10.3934/nhm.2019026 (related work, not used)
- [MR15] A. Morin, G. A. Reigstad, Pipe networks: coupling constants in a junction for the isentropic Euler equations, *Energy Procedia* 64 (2015) 140–149. doi:10.1016/j.egypro.2015.01.017
- [R15] G. A. Reigstad, Existence and uniqueness of solutions to the generalized Riemann problem for isentropic flow, *SIAM J. Appl. Math.* 75 (2015) 679–702. doi:10.1137/140962759
- [R5] RELAP5/MOD3.3 Code Manual, Volume I: Code Structure, System Models, and Solution Methods, NUREG/CR-5535. [to verify: report, edition and section numbers not checked; cited only for the existence of the Ransom–Trapp choking model and of homologous pump curves in that code]
- [RT80] V. H. Ransom, J. A. Trapp, The RELAP5 choked flow model and application to a large scale flow test, ANS/ASME topical meeting on reactor thermal-hydraulics, Saratoga, NY, 1980, CONF-801002-10, OSTI 5109975. (Record checked at osti.gov; text read by [ADR18], not here.)
- [RCB12] D. Rochette, S. Clain, W. Bussière, Unsteady compressible flow in ducts with varying cross-section: comparison between the nonconservative Euler system and the axisymmetric flow model, *Comput. Fluids* 53 (2012) 53–78. doi:10.1016/j.compfluid.2011.09.004
- [Rie11] F. Rieper, A low-Mach number fix for Roe's approximate Riemann solver, *J. Comput. Phys.* 230 (2011) 5263–5287. doi:10.1016/j.jcp.2011.03.025 (cited as the source named by the pipe kernel for its low-Mach scaling)
- [RFHY15] G. A. Reigstad, T. Flåtten, N. E. Haugen, T. Ytrehus, Coupling constants and the generalized Riemann problem for isothermal junction flow, *J. Hyperbolic Differ. Equ.* 12 (2015) 37–59. doi:10.1142/S0219891615500022
- [S06] H. Städtke, *Gasdynamic Aspects of Two-Phase Flow*, Wiley-VCH, 2006. doi:10.1002/9783527610242 (book; no chapter cited)
- [SHHW71] R. J. Simoneau, R. E. Henry, R. C. Hendricks, R. Watterson, Two-phase critical discharge of high pressure liquid nitrogen, NASA TM X-67863, 1971 (NASA Technical Reports Server 19710019343; read: model section, eqs. (1)–(5), assumptions 1–5).
- [TR82] J. A. Trapp, V. H. Ransom, A choked-flow calculation criterion for nonhomogeneous, nonequilibrium, two-phase flows, *Int. J. Multiphase Flow* 8 (1982) 669–681. doi:10.1016/0301-9322(82)90070-2
- [VFB19] L. Vernassière, P. Fillion, D. Bestion, contribution to ICAPP 2019 on critical flow with CATHARE (HAL cea-04217103). [to verify: title and bibliographic data not checked; cited via [ADR18]]
- [WS93] E. B. Wylie, V. L. Streeter, *Fluid Transients in Systems*, Prentice Hall, 1993. [to verify: book, bibliographic data not checked]
- Companion chapters: T1 (`docs/theory/T1-spacetime-dg.md`) for C1–C10, Prop 3.3, 5.2, 7.1 and Remarks 5.5, 5.6; T2 (`docs/theory/T2-nphase-bn.md`) for Def. 1.5, 4.1, Props 3.6, 3.7, 4.5, 4.6, 4.8, 5.2–5.5, 6.1, 9.2–9.4, Remarks 5.6, 5.8, 6.3, 6.4, 9.5, §3.5 and decision M5. Numbering refers to the merged versions on the integration branch (re-checked 2026-12-16).
