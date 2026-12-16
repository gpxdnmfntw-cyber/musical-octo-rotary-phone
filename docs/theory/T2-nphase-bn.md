# T2 — Area-averaged n-phase Baer–Nunziato model

Needed by: L1 (n = 1 limit, area term), L3 (n = 2), L4 (n ≥ 3). Spec: issue #7. Checks: `docs/theory/checks/t2_*.py`
(run all with `checks/t2_all.py`; §10 maps every checked claim to its script).

**Summary of results.**

1. Within the family $\alpha^w_kp_k\partial_sA$ of wall forces without wall work, $\alpha_kp_k\partial_sA$ is the *unique* entropy-neutral distribution of the wall force among phases (Prop. 1.2).
2. The saturation constraint forces a *single* interface velocity $u_I$ for all $n$ phases (Prop. 1.3).
3. Within the class of Remarks 2.5–2.6 (velocity-independent $\tilde\Pi$ and $\beta$, no extra interfacial work $W_k=0$), the interfacial pressures are *uniquely* determined by $u_I=\sum_k\beta_ku_k$, entropy neutrality and momentum conservation (Prop. 2.3). The only closures in this class that need no EOS evaluation are the fixed-carrier closures $u_I=u_c$ (Prop. 2.7). The baseline **C1** is $u_I=u_1$ (liquid), with each gas phase feeling its own pressure (§2.6).
4. **Trace liquid, $n\ge3$ (§2.7).** Under C1 a trace liquid between two gases at different pressures is singular: the liquid acceleration is $\propto1/\alpha_1$, the frozen-gradient operator has an undamped mode of frequency $\omega_{\rm tl}\propto|\partial_s\alpha|\alpha_1^{-1/2}$, and zero-slip contacts have no admissible liquid state (Prop. 2.8). Every fixed carrier has the same defect in some APR1400-relevant regime. The adopted fix is the **trace-liquid lock** (Def. 2.9): gas–gas pressure and velocity relaxation at rate $\omega(\alpha_1)/\tau_\star\propto1/\alpha_1$ where the liquid is trace. It is a relaxation source: it produces entropy, keeps positivity, leaves the polynomial path integral of #29 untouched, and lets the gases keep their own temperatures and compositions. What D1 represents in dry regions is therefore gases with different $T$ and composition, **not** different pressures.
5. With non-condensables (NCG) as separate BN phases, the relaxed gas–gas limit is a liquid / Amagat-gas-mixture BN model (Prop. 3.2), specified in §3.6 as the **verification reference** for L4. The entropy must include the ideal **mixing entropy** $S_{\rm mix}$ of the gas phases; without it, condensation equilibrates at $T_{\rm sat}$ of the *total* pressure instead of the steam partial pressure (Prop. 3.3). **`PLAN.md` D5 must be amended for this.**
6. **Entropy statement.** The relaxation ODE is entropy-consistent for every elementary process when its rate is proportional to its own affinity (Props. 4.3–4.5). The *PDE system* with $S_{\rm mix}$ has an entropy inequality only (i) in the gas–gas velocity-equilibrium limit, or (ii) with the **pairwise gas–gas Dalton forces** of Prop. 3.6 (no force on the liquid; equal to $T_jm_j\partial_s\sigma_j$ at a common gas temperature), for every $n$ and arbitrary gas temperatures. Without them the production is sign-indefinite (Prop. 3.4). With them, finite gas–gas drag is Maxwell–Stefan diffusion. C1 with Dalton forces is hyperbolic near gas–gas equilibrium and only conditionally hyperbolic far from it (Prop. 3.7). With $\alpha$-scaled rates, positivity holds and trace phases are slaved. Rate closures that vanish more slowly than $O(\alpha_k)$ can annihilate a phase in finite time.
7. Eigenvalues are $\lbrace 0,u_I^{(n-1)},u_k,u_k\pm c_k\rbrace$. Hyperbolicity is lost only at resonance $u_I=u_k\pm c_k$ or $u_k\pm c_k=0$. The $u_I$-field is linearly degenerate (LD) for every centre-of-mass-type $u_I$, independently of the interfacial pressures. Explicit Riemann invariants are given for C1 (Props. 5.2–5.5).
8. In conservative variables the Jacobian and its eigenvector matrix stay bounded as $\alpha_k\to0$. Primitive-variable eigenvectors blow up like $1/\alpha_k$, including the liquid pressure of a trace liquid (Prop. 7.1).
9. Low-Mach structure: an exact identity gives the mixture-volume-flux divergence constraint (Prop. 8.1). §8.3 lists the solver requirements that follow.
10. §9 is the implementation reference. §9.9: with C1 the primitive linear path gives exact, EOS-free (polynomial) face integrals. With a dissipation $\tfrac12\partial_wq(\bar w)\Phi(\mathsf J(\bar w))\Delta w$, $\Phi(0)=0$, a first-order scheme preserves rest states (any EOS), $\alpha$-contacts (any EOS) and zero-slip contacts exactly; density contacts are exact only for cone EOS (stiffened gas, NASG), with an unavoidable error $\propto\nu(1-\nu)(\partial^2(\rho e)/\partial\rho^2)_p(\Delta\rho)^2$ otherwise (Prop. 9.5). §9.10 lists the corrections to `PLAN.md` §2.

---

## 0. Notation and standing assumptions

| Symbol | Meaning |
|---|---|
| $s$, $t$ | arc length along the pipe centreline, time |
| $A(s)>0$, $\mathbf t(s)$, $g_s=\mathbf g\cdot\mathbf t$ | flow area, unit tangent, tangential gravity |
| $k,l\in\mathcal K=\lbrace1,\dots,n\rbrace$ | phases: $1$ liquid water, $2$ steam, $3..n$ NCG; $\mathcal G=\lbrace2,\dots,n\rbrace$ gas phases |
| $\alpha_k,\rho_k,u_k,p_k,e_k,T_k,s_k$ | volume fraction, density, velocity, pressure, specific internal energy, temperature, specific entropy |
| $m_k=\alpha_k\rho_k$, $E_k=e_k+\tfrac12u_k^2$, $h_k=e_k+p_k/\rho_k$, $g_k=h_k-T_ks_k$ | partial density, total energy, enthalpy, Gibbs energy |
| $c_k^2=(\partial p_k/\partial\rho_k)_{s}$, $\Upsilon_k=\rho_k^{-1}(\partial p_k/\partial e_k)_{\rho}$ | sound speed, Grüneisen coefficient |
| $p_{\rho,k}=(\partial p_k/\partial\rho_k)_e$, $p_{e,k}=(\partial p_k/\partial e_k)_\rho$ | EOS derivatives used in §9 ($c_k^2=p_{\rho,k}+p_kp_{e,k}/\rho_k^2$) |
| $D_k=\partial_t+u_k\partial_s$ | phase material derivative |
| $\varepsilon_{kl}=\partial\alpha_k/\partial\alpha_l$ | $=\delta_{kl}$ for $k\ge2$, $=-1$ for $k=1$ ($l\in\mathcal G$) |
| $\Gamma_{kl}$ | mass transfer rate per unit volume into $k$ from $l$ ($\Gamma_{lk}=-\Gamma_{kl}$) |

Each phase has a complete EOS $s_k(\rho_k,e_k)$ with $T_k^{-1}=\partial_es_k>0$, $p_k=-\rho_k^2T_k\,\partial_\rho s_k$. The EOS is concave in $(\rho,\rho e)$ and has $c_k^2>0$ on its domain, which may include metastable states (D4, T3).

**Standing assumptions.**
(A1) Long-wave: $A$ varies on scales much larger than the diameter. Within a cross-section each phase has a single pressure, so the wall pressure acting on phase $k$ is $p_k$.
(A2) Flat profiles: covariance (profile) coefficients of the averaged momentum and energy fluxes are 1.
(A3) The centreline enters only through $s$, $A(s)$ and $g_s$. Curvature affects only the wall-friction closures (L5b), not the principal part.
(A4) No axial viscous stress or axial heat conduction. Exchanges are interfacial (§2, §4) or with the wall ($\tau^w_k$, $q^w_k$; L5b).
(A5) Volume fractions are transported by an interface velocity $u_I$ (Prop. 1.3 shows it must be common to all phases).

---

## 1. Area-averaged equations

### 1.1 Averaging

**Definition 1.1.** Let $\Omega(s)$ be the cross-section and $\chi_k$ the indicator of phase $k$, with $\langle\phi\rangle=A^{-1}\int_{\Omega(s)}\phi\,dS$. Define $\alpha_k=\langle\chi_k\rangle$, $\rho_k=\langle\chi_k\rho\rangle/\alpha_k$, $u_k=\langle\chi_k\rho v_s\rangle/(\alpha_k\rho_k)$ (Favre), $e_k$ and $p_k$ analogously ([IH11], [DP99]).

The Leibniz rule for the moving cross-section gives
$\partial_s\int_{\Omega(s)}\phi\,dS=\int_{\Omega(s)}\partial_s\phi\,dS+\oint_{\partial\Omega(s)}\phi\,w_n\,d\ell$.
Here $w_n$ is the outward normal displacement rate of the wall with respect to $s$, so $\oint w_n\,d\ell=A'(s)$.

Averaging the local balances of phase $k$ with an impermeable wall at rest gives the mass and energy equations of Definition 1.5 below. The averaged momentum equation contains the wall contribution $\oint\chi_kp\,w_n\,d\ell$. Under (A1) this equals $\alpha^w_kp_kA'$, where
$$\alpha^w_k:=\frac{\oint_{\partial\Omega}\chi_k\,w_n\,d\ell}{\oint_{\partial\Omega}w_n\,d\ell},\qquad \sum_k\alpha^w_k=1,$$
is the *wall-weighted* fraction of phase $k$. Since the wall does no work, there is no $A'$ term in the energy equation.

### 1.2 The wall-pressure term

**Proposition 1.2 (proved here).** Take the system of Definition 1.5, but with wall force $\alpha^w_kp_k\partial_sA$ ($\alpha^w_k\ge0$, $\sum_k\alpha^w_k=1$, functions of the state) and entropy-neutral interfacial terms (§2). For smooth solutions without relaxation,
$$\partial_t\Big(A\sum_km_ks_k\Big)+\partial_s\Big(A\sum_km_ks_ku_k\Big)=\partial_sA\sum_k\frac{u_kp_k(\alpha_k-\alpha^w_k)}{T_k}.$$
The right-hand side vanishes for all states and velocities if and only if $\alpha^w_k=\alpha_k$ for every $k$. The alternative $\alpha_kP_w\partial_sA$ with a single wall pressure $P_w$ (e.g. $P_w=\sum_l\alpha_lp_l$) is not entropy-neutral either.

*Proof.* Use Lemma 2.1 with the extra force $(\alpha^w_k-\alpha_k)p_kA'/A$ in phase $k$. That lemma shows the $A'$ terms cancel exactly when $\alpha^w_k=\alpha_k$. A force without matching work in the energy equation changes the internal energy, so the phase-$k$ entropy production is $-u_k(\alpha^w_k-\alpha_k)p_kA'/(AT_k)$ per unit volume. The sum is linear in the independent velocities $u_k$. It vanishes identically iff each coefficient $p_k(\alpha_k-\alpha^w_k)/T_k$ vanishes. For the second statement, the coefficient becomes $\alpha_k(p_k-P_w)/T_k$, which is nonzero at pressure disequilibrium. ∎
*Checked:* `t2_entropy.py`, with wall variants `pI` and `liquid` as negative controls; `t2_wellbalanced.py`.

**Remark.** In reality $\alpha^w_k\neq\alpha_k$; in annular flow the liquid wets the wall. That redistribution is a transverse momentum exchange between phases, so it is an interfacial force. It must be modelled as one, with work at $u_I$ (§2). If it is put into the wall term instead, it creates or destroys entropy in proportion to $u_k\partial_sA$, and it destroys the rest states of Prop. 6.1(b).

### 1.3 One interface velocity for all phases

**Proposition 1.3 (proved here).** Suppose $\partial_t\alpha_k+V_k\partial_s\alpha_k=R_k$ for all $k\in\mathcal K$, with $\sum_kR_k=0$ and $V_k$ functions of the state. The constraint $\sum_k\alpha_k\equiv1$ is preserved by all smooth solutions iff $V_1=\dots=V_n$.

*Proof.* The time derivative of $\sum_k\alpha_k$ is $-\sum_kV_k\partial_s\alpha_k$. It must vanish for every gradient with $\sum_k\partial_s\alpha_k=0$. The choice $\partial_s\alpha=e_k-e_1$ gives $V_k=V_1$. ∎

So there is exactly one $u_I$, whatever the number of gases. Pairwise "interface velocities" can enter only the momentum and energy exchange terms, never the transport of $\alpha$. Only $n-1$ of the $\alpha$-equations are independent. We carry $\alpha_2,\dots,\alpha_n$ and set $\alpha_1=1-\sum_{l\in\mathcal G}\alpha_l$ (§9.1).

**Remark 1.4 ($n=1$).** With $\alpha_1\equiv1$ the state reduces to $q=(A\rho,A\rho u,A\rho E,A)$. The flux becomes $(A\rho u,A(\rho u^2+p),Au(\rho E+p),0)$ and the only nonconservative term is $-p\,\partial_sA$ in the momentum equation. This is quasi-1D Euler, the L1 model. *Checked:* `t2_entropy.py`.

### 1.4 The system

**Definition 1.5 (area-averaged n-phase BN system).** For $l\in\mathcal G$ and $k\in\mathcal K$:
$$
\begin{aligned}
&\partial_t\alpha_l+u_I\,\partial_s\alpha_l=R_l,\\
&\partial_t(Am_k)+\partial_s(Am_ku_k)=A\,\Gamma_k,\\
&\partial_t(Am_ku_k)+\partial_s\big(A(m_ku_k^2+\alpha_kp_k)\big)-A\,M_k-\alpha_kp_k\,\partial_sA=A\big(\mathcal M_k+m_kg_s+\tau^w_k\big),\\
&\partial_t(Am_kE_k)+\partial_s\big(A\alpha_ku_k(\rho_kE_k+p_k)\big)-u_I\,A\,M_k=A\big(\mathcal E_k+m_ku_kg_s+q^w_k\big),\\
&\partial_tA=0.
\end{aligned}
$$
- $M_k=\sum_{l\in\mathcal G}\tilde\Pi_{kl}\,\partial_s\alpha_l$ is the nonconservative interfacial force (§2).
- $(R_l,\Gamma_k,\mathcal M_k,\mathcal E_k)$ are relaxation terms (§4), and $R_1:=-\sum_{l\in\mathcal G}R_l$.
- $\tau^w_k$ and $q^w_k$ are the wall friction and wall heat flux per unit volume (L5b). Entropy admissibility requires $u_k\tau^w_k\le0$. Friction does no work in the energy equation because the wall is at rest.

In quasilinear form, $q_t+J(q)\,q_s=S(q)$ with $J=\partial f/\partial q+B(q)$ (§9). The augmentation $\partial_tA=0$ makes $\alpha_kp_k\partial_sA$ a nonconservative product of the same kind as $M_k$. Path-conservative schemes [P06] then treat both in one framework, and the steady states of Prop. 6.1 become Riemann invariants of the stationary 0-field ([LT03], [KT05]).

---

## 2. Interfacial closures

### 2.1 Phase entropy balance

**Lemma 2.1 (proved here).** Smooth solutions of Definition 1.5 satisfy, for each $k$,
$$
T_k\big[\partial_t(Am_ks_k)+\partial_s(Am_ks_ku_k)\big]=A\Big[(u_k-u_I)\,F_k+\underbrace{\mathcal E_k-u_k\mathcal M_k+\big(\tfrac12u_k^2-g_k\big)\Gamma_k+p_kR_k}_{\text{relaxation}}+\underbrace{(-u_k\tau^w_k+q^w_k)}_{\text{wall}}\Big],
$$
where $F_k:=p_k\partial_s\alpha_k-M_k$. No $\partial_sA$ term remains.

*Proof.* Divide by $A$ and write $a:=A'/A$.

- Mass: $D_km_k+m_k\partial_su_k=\Gamma_k-am_ku_k$.
- Subtracting $u_k\times$(mass) from momentum, the $a$-terms cancel, because $\partial_s(A\alpha_kp_k)/A-\alpha_kp_ka=\partial_s(\alpha_kp_k)$. This gives $m_kD_ku_k=M_k+\mathcal M_k+m_kg_s+\tau^w_k-\partial_s(\alpha_kp_k)-u_k\Gamma_k$.
- Subtracting $u_k\times$(momentum) and $(E_k-u_k^2)\times$(mass) from energy gives $m_kD_ke_k=(u_I-u_k)M_k-\alpha_kp_k(\partial_su_k+au_k)+\mathcal E_k-u_k\mathcal M_k+(\tfrac12u_k^2-e_k)\Gamma_k+q^w_k-u_k\tau^w_k$.
- From mass, $\alpha_kD_k\rho_k=\Gamma_k-\rho_k(\alpha_k\partial_su_k+D_k\alpha_k+a\alpha_ku_k)$, with $D_k\alpha_k=(u_k-u_I)\partial_s\alpha_k+R_k$.
- Gibbs: $m_kT_kD_ks_k=m_kD_ke_k-(p_k/\rho_k)\alpha_kD_k\rho_k$. The terms $\pm\alpha_kp_kau_k$ and $\pm\alpha_kp_k\partial_su_k$ cancel, leaving $m_kT_kD_ks_k=(u_k-u_I)F_k+\mathcal E_k-u_k\mathcal M_k+(\tfrac12u_k^2-h_k)\Gamma_k+p_kR_k+q^w_k-u_k\tau^w_k$.
- Finally $T_k[\partial_t(m_ks_k)+\partial_s(m_ks_ku_k)+am_ks_ku_k]=m_kT_kD_ks_k+T_ks_k\Gamma_k$. ∎

*Checked* in the equivalent form $\eta'(q)J(q)=F_\eta'(q)$, with a generic EOS, by `t2_entropy.py`.

### 2.2 Constraints

**Proposition 2.2 (proved here).** Summed over phases, the nonconservative products of Definition 1.5 conserve mixture mass and energy. They leave in the mixture momentum only the external wall force $\sum_k\alpha_kp_k\partial_sA$. This holds iff
$$\sum_{k\in\mathcal K}\tilde\Pi_{kl}=0\qquad\forall\,l\in\mathcal G .$$
*Proof.* $\sum_kM_k=\sum_l(\sum_k\tilde\Pi_{kl})\partial_s\alpha_l$, and the $\partial_s\alpha_l$ ($l\in\mathcal G$) are independent. The energy terms sum to $u_IA\sum_kM_k$. ∎ *Checked:* `t2_entropy.py`.

**Other conventions.** A redundant all-pairs matrix, $M_k=-\sum_{l\ne k}\Pi_{kl}\partial_s\alpha_l$, is common in the three-phase literature ([H07], [MHR16], [HJ25]). It maps to ours by eliminating $\partial_s\alpha_1$:
- $\tilde\Pi_{kl}=\Pi_{k1}-\Pi_{kl}$ for $k,l\in\mathcal G$, $l\ne k$;
- $\tilde\Pi_{kk}=\Pi_{k1}$;
- $\tilde\Pi_{1l}=-\Pi_{1l}$.

In that convention the condition of Prop. 2.2 reads "$\sum_{k\ne l}\Pi_{kl}$ is independent of $l$".

### 2.3 Entropy-neutral closures

By Lemma 2.1, the nonconservative products are entropy-neutral iff
$$\mathcal P_{\rm nc}:=\sum_k\frac{(u_k-u_I)F_k}{T_k}=0\quad\text{for all states, velocities and gradients}\quad(\star)$$

**Proposition 2.3 (proved here; characterisation and uniqueness).** Let $u_I=\sum_k\beta_ku_k$, with $\beta_k\ge0$, $\sum_k\beta_k=1$ (Galilean invariance), and $\beta$ a function of $(\alpha,\rho,e)$ only. Let $\tilde\Pi$ depend on $(\alpha,\rho,e)$ only, i.e. not on the velocities. Then $(\star)$ together with Prop. 2.2 holds iff
$$
M_k=p_k\,\partial_s\alpha_k-\theta_k\sum_{l\in\mathcal K}p_l\,\partial_s\alpha_l,\qquad \theta_k=\frac{\beta_kT_k}{\sum_m\beta_mT_m},
$$
or, equivalently,
$$\tilde\Pi_{kl}=p_k(\delta_{kl}-\delta_{k1})-\theta_k(p_l-p_1)\quad(k\in\mathcal K,\ l\in\mathcal G).$$

*Proof.*
- The slips $v_k=u_k-u_I$ range over the hyperplane $\lbrace\sum_k\beta_kv_k=0\rbrace$ as $u$ ranges over $\mathbb R^n$, and $F_k$ does not depend on $u$.
- $(\star)$ says $\sum_kv_kF_k/T_k=0$ on that hyperplane. Hence $F_k/T_k=\lambda\beta_k$ for some scalar $\lambda$ (depending on the gradient).
- Summing $F_k=\lambda\beta_kT_k$ and using $\sum_kM_k=0$ gives $\lambda=\sum_lp_l\partial_s\alpha_l/\sum_m\beta_mT_m$.
- Conversely, this $M_k$ satisfies $(\star)$ and $\sum_k\theta_k=1$. Substituting $\partial_s\alpha_1=-\sum_{l\in\mathcal G}\partial_s\alpha_l$ gives $\tilde\Pi$. ∎

*Checked:* `t2_entropy.py`. It solves the linear conditions for unknown $\tilde\Pi$ at random states ($n=2,3,4$) and finds a unique solution equal to the formula. It also checks $(\star)$ symbolically with a generic EOS for C1, C2 and Cg.

**Corollary 2.4.**
- **C1** ($\beta=e_1$): $u_I=u_1$; $M_k=p_k\partial_s\alpha_k$ for $k\in\mathcal G$; $M_1=-\sum_{k\in\mathcal G}p_k\partial_s\alpha_k$. Thus $\tilde\Pi_{kl}=p_k\delta_{kl}$ for $k\in\mathcal G$ and $\tilde\Pi_{1l}=-p_l$.
- **C2** ($\beta_k=m_k/\rho$, $\rho=\sum m$): $u_I$ is the mixture centre-of-mass velocity and $\theta_k=m_kT_k/\sum_lm_lT_l$.
- **Cg** ($\beta_k=m_k/\sum_{\mathcal G}m$ on $\mathcal G$, $\beta_1=0$): $u_I$ is the centre-of-mass velocity of the gases.
- For $n=2$, C2 gives $M_1=p_I\partial_s\alpha_1$ with $p_I=(m_2T_2\,p_1+m_1T_1\,p_2)/(m_1T_1+m_2T_2)$. This is the entropy-neutral two-phase pair of [CGHS02], [GHS04]. C1 gives $(u_I,p_I)=(u_{\rm liq},p_{\rm gas})$, the analogue of the original choice $(u_s,p_g)$ of [BN86].

**Remark 2.5 (interfacial work; `PLAN.md`'s $V_{kl}$).** In Definition 1.5 the interfacial work in phase $k$ is $u_IM_k$. A general Galilean-invariant energy term $u_IM_k+W_k$ with $\sum_kW_k=0$ (PLAN's $P_{kl}V_{kl}$ with $V_{kl}\ne u_I$) changes $(\star)$ to $\sum_k[W_k+(u_k-u_I)F_k]/T_k=0$. That admits further solutions, e.g. $W_k\propto\partial_s\alpha$ weighted by $1/T_k$ differences. But they represent an energy transfer proportional to a gradient, with no dissipative structure. They modify the energy rows of $J$ and hence the eigenstructure, and we know of no physical basis for them. We therefore fix $W_k=0$, i.e. **$V_{kl}\equiv u_I$** (§9.10, item P2).

**Remark 2.6 (velocity-dependent $\tilde\Pi$).** Uniqueness in Prop. 2.3 uses the velocity independence of $\tilde\Pi$. Galilean invariance alone would allow dependence on velocity differences. That would give closures that are nonlinear in the slip, which we do not consider.

### 2.4 Literature

- [BN86]: two-phase granular DDT model, $u_I=u_{\rm solid}$, $p_I=p_{\rm gas}$. [EB92] analysed hyperbolicity. [BMSKS99] critically examined the modelling issues, and [K01] derived the reduced (pressure- and velocity-equilibrium) equations.
- [SA99] introduced the model into compressible multifluid CFD with $u_I=\sum m_ku_k/\sum m_k$ and $p_I=\sum\alpha_kp_k$ (confirmed from the paper's text: "$P_i=\sum\alpha_kP_k$ (7)" and "we prefer the estimate corresponding to the center of mass velocity"). This pair is *not* entropy-neutral by Prop. 2.3; it is the negative control `BAD_SA` in `t2_entropy.py`. doi:10.1006/jcph.1999.6187
- [CGHS02], [GHS04]: for two phases, the $u_I$-field is LD for $u_I=\beta u_1+(1-\beta)u_2$ with $\beta=\chi m_1/(\chi m_1+(1-\chi)m_2)$, $\chi\in\lbrace0,\tfrac12,1\rbrace$, and they give the matching entropy-consistent $p_I$. Prop. 2.3 is the $n$-phase generalisation; Prop. 5.4 generalises the LD statement.
- [AW04], [SWK06], [DP07]: exact Riemann solutions of the two-phase model; [TT10]: HLLC-type solver; [ACR12]: Godunov-type method for the seven-equation model.
- [H07]: three-phase extension with a single interfacial velocity equal to one phase's velocity, and interfacial pressures built from the other phases' pressures. For $n=3$ it is C1: confirmed via [MHR16] (eq. 6.26 of the RWTH IGPM preprint 414 version: for $\beta_1=1$, $V_I=v_1$, $P_{k,l}=p_k$ ($k\ge2$), "for $K=2$ and $K=3$ the interfacial states coincide with" those of Gallouët–Hérard–Seguin and of [H07]) and [HJ25] (eqs. 1.14–1.15: $V_I=U_1$, $\Pi_{12}=\Pi_{21}=\Pi_{23}=P_2$, $\Pi_{13}=\Pi_{31}=\Pi_{32}=P_3$, citing Appendix G of [H07]), which in the all-pairs convention of §2.2 is C1. The primary text of [H07] was not read. [H16] treats a class of *barotropic* multiphase models. [BH19]: relaxation and simulation of a barotropic three-phase model. [HM19] proposes a three-phase flow model with two miscible phases in which vapour and gas share one volume fraction, with Dalton-compliant mechanical relaxation; see §3.4 for the comparison with D1.
- [MHR16]: sufficient conditions on interfacial pressures, interfacial velocity and relaxation terms for non-negative entropy production, Galilean invariance and symmetry in multi-component non-equilibrium models. Their general result (Theorem 6.3) is neutrality for $V_I=\sum_k\beta_kv_k$ with interfacial pressures solving a linear system; for $K=3$ they quote Hérard's solution with weights $\beta_kT_k/\sum_m\beta_mT_m$, i.e. Prop. 2.3. Their own final choice (§8.3) is $\beta_1=\sqrt{T_2}/(\sqrt{T_1}+\sqrt{T_2})$, $\beta_2=\sqrt{T_1}/(\sqrt{T_1}+\sqrt{T_2})$, $\beta_3=0$, not C1. They state that uniqueness for $K\ge4$ and general $\beta$ is open. Prop. 2.3 claims uniqueness for every $n$, but only within its narrower class (velocity-independent $\tilde\Pi$ and $\beta$, $W_k=0$, Remarks 2.5–2.6); that restriction is what makes the uniqueness proof a linear solve, and it is consistent with their open question for the wider class.
- Relaxation hierarchies and subcharacteristic conditions: [FL11], [Lund12], [CLL94].

### 2.5 Physical meaning of C1

- Each gas phase feels only its own pressure at interfaces, exactly as the gas phase of [BN86].
- There is no direct gas–gas interfacial force. That is consistent with miscible gases having no interface between them; the liquid takes all reactions of the *interfacial-pressure* terms. (The Dalton forces of Prop. 3.6 are a different, gas–gas term acting on composition gradients; they put nothing on the liquid.)
- At gas–gas pressure equilibrium ($p_k=p_g$, $k\in\mathcal G$) the liquid feels $p_g\partial_s\alpha_1$ and each gas feels $p_g\partial_s\alpha_k$. C1 then collapses to two-phase BN with $(u_I,p_I)=(u_1,p_g)$ (Prop. 3.2).

### 2.6 Recommendation

**Adopt C1 ($u_I=u_1$, liquid) as the baseline for L3, and for L4 together with the trace-liquid lock of §2.7. Keep C2 as the accuracy benchmark and as the fallback candidate for liquid-poor regions.** This fills in the PLAN §4 open item "N-phase closures". Reasons:
1. Entropy-neutral and unique given $u_I=u_1$ (Prop. 2.3). $\tilde\Pi$ contains no temperatures, so the Jacobian of $B$ needs only pressure derivatives. C2's $\theta_k$ couples $B$ to $T_k$ and its derivatives.
   With the liquid as carrier, C1 is the only entropy-neutral closure whose $P_{kl}$ ($=\tilde\Pi$) and $V_{kl}$ ($=u_I$) are polynomial, indeed at most bilinear, in the primitive variables; $u_I=u_c$ for any other single phase $c$ is equally polynomial (Prop. 2.7). With the primitive linear DLM path this makes the face integral exact and EOS-free (Prop. 9.2). The entropy requirement makes every alternative with $u_I$ not a single-phase velocity non-polynomial.
2. The $u_I$-field is LD with explicit Riemann invariants (Prop. 5.5), which supports Riemann-invariant-consistent fluctuations and exact/approximate Riemann solvers.
3. Resonance $u_I=u_k\pm c_k$ is possible only for gas phases ($|u_k-u_1|=c_k$), never with the liquid acoustics (Prop. 5.3).
4. Physically, the liquid is the least compressible and, in most of the RCS, the continuous phase. Original BN rationale: the interface moves with the less compressible phase.
5. The relaxed gas–gas limit is the classical two-phase BN model (Prop. 3.2).

*Drawback.* When the liquid vanishes, $u_I$ is the velocity of a trace phase. For $n=2$ this is harmless if the trace liquid is slaved to the gas by $\alpha$-scaled velocity and pressure relaxation (Prop. 4.5, Remark 7.3). **For $n\ge3$ it is not**: a trace liquid between two gases at different pressures is singular (Prop. 2.8). C1 is therefore adopted for $n\ge3$ only together with the trace-liquid lock of §2.7 (Def. 2.9), which is part of the model. C2 has no such asymmetry, but it is not polynomial, carries $T$-dependent weights and is resonant with every phase; it is the fallback candidate for liquid-poor regions and the accuracy benchmark, not the baseline (§2.7, option (iii)).

**Which phase is $u_I$:** the liquid, independently of the number of gas phases (Prop. 1.3).

### 2.7 Trace liquid with $n\ge3$: the singularity and the lock

**Proposition 2.7 (proved here; EOS-free closures are fixed-carrier).** In the class of Prop. 2.3, suppose $\beta$ and $\theta$ are functions of the primitive state $w$ alone, so that $B$ needs no EOS evaluation, and that the closure is entropy-neutral for every EOS. Then $\beta=e_c$ for a single phase $c$: $u_I=u_c$, $\theta=e_c$ and $\tilde\Pi_{kl}=p_k(\delta_{kl}-\delta_{k1})-\delta_{kc}(p_l-p_1)$. A state-dependent choice of $c$ is necessarily discontinuous.

*Proof.* At fixed $w$ the temperatures $T_1,\dots,T_n>0$ can be changed independently by changing the EOS. So $\theta_k\sum_m\beta_mT_m=\beta_kT_k$ must hold identically in $T$, i.e. $\theta_k\beta_m=\delta_{km}\beta_k$ for all $k,m$. If $\beta_m\ne0$ this gives $\theta_k=\delta_{km}$ for every $k$, which is impossible for two different $m$. With $\sum\beta=1$, $\beta=e_c$. A continuous map into the finite set $\lbrace e_1,\dots,e_n\rbrace$ is constant on connected sets. ∎
*Checked:* `t2_traceliquid.py` §4 (symbolic, $n=3$: the only solutions are $e_1,e_2,e_3$).

So C1 is the only polynomial choice *with the liquid as carrier*; $u_I=u_c$ for any single phase $c$ is equally polynomial. For stiffened gas $m_kT_k$ is polynomial in $w$ and C2 is rational; for IF97 it is not rational.

Two remarks on the scope of Prop. 2.7. (i) It is a statement about closures that must be neutral *for every EOS*. For a fixed EOS family with rational $T(\rho,p)$ (stiffened gas, NASG) other neutral closures such as C2 exist; they are rational, not polynomial, in $w$. So the precise statement is "not polynomial and not EOS-free", not "impossible". (ii) The class of Prop. 2.3 has $W_k=0$ (no velocity-dependent interfacial work beyond $u_I$). Leaving it through $W_k\ne0$ gives regular, EOS-free, entropy-neutral gas–gas terms: the pairwise Dalton forces of Prop. 3.6 are of this kind. That is why Prop. 2.7 does not forbid them.

**Proposition 2.8 (proved here, with numerical confirmation; trace-carrier singularity).** Take the fixed-carrier closure with carrier $c$. Then the non-carrier phases have $F_k=0$, $m_kD_ku_k=-\alpha_k\partial_sp_k$, and the carrier has
$$m_cD_cu_c=-\alpha_c\partial_sp_c-F_c,\qquad F_c=\sum_{l\ne c}(p_l-p_c)\,\partial_s\alpha_l .$$
(a) *Forces.* For any $\bar p$, $F_c=-(\bar p-p_c)\partial_s\alpha_c+\sum_{l\ne c}(p_l-\bar p)\partial_s\alpha_l$. For $n=2$ the sum vanishes, and $F_c/(\alpha_c\rho_c)=-(p_l-p_c)\partial_s\ln\alpha_c/\rho_c$ stays bounded once the trace carrier is pressure-slaved. For $n\ge3$, if $c$ is trace and two non-carriers $l,l'$ with $\partial_s\alpha_l\ne0$ have $p_l\ne p_{l'}$, then $F_c=O(1)$ and the carrier acceleration is $\propto1/\alpha_c$. Relaxation of $p_c$ cannot remove this: one pressure cannot be slaved to two.
(b) *Trace-liquid mode.* Under C1 at a composition front with a trace liquid ($\partial_s\alpha_2=-\partial_s\alpha_3=g$, zero slip, equal pressures), the zero-order (frozen-gradient) part of the linearised system couples $\delta u_1$ and $\delta(p_2-p_3)$:
$$\tfrac{d}{dt}\delta u_1=-\frac{g}{\alpha_1\rho_1}\,\delta(p_2-p_3),\qquad \tfrac{d}{dt}\delta(p_2-p_3)=g\Big(\frac{\rho_2c_2^2}{\alpha_2}+\frac{\rho_3c_3^2}{\alpha_3}\Big)\delta u_1 .$$
This is an undamped oscillation of frequency
$$\omega_{\rm tl}=|g|\Big(\frac{1}{\alpha_1\rho_1}\sum_{k\in\mathcal G}\frac{\rho_kc_k^2}{\alpha_k}\Big)^{1/2}\propto\alpha_1^{-1/2},$$
which is not bounded by any acoustic CFL condition. $\alpha$-scaled relaxation (Prop. 4.5) damps at rates bounded in $\alpha_1$ and cannot remove it.
(c) *Contacts.* Across a zero-slip $u_I$-contact, $\alpha_1\Delta p_1=-\sum_{\mathcal G}(p_k-p_1)\Delta\alpha_k$ (Prop. 5.5(b)). With $\Delta\alpha_1=0$ and $p_2\ne p_3$ this is $\Delta p_1=-(p_2-p_3)\Delta\alpha_2/\alpha_1$; one orientation has $p_1+p_{\infty,1}<0$, so no admissible contact exists unless $|p_2-p_3|\lesssim\alpha_1(p_1+p_{\infty,1})/|\Delta\alpha_2|$ (about 10 Pa at $\alpha_1=10^{-8}$).

*Proof.* (a) Lemma 5.1 with $\tilde\Pi$ of Prop. 2.7 and $\sum_l\partial_s\alpha_l=0$. (b) Linearise Lemma 5.1 about the front with $\partial_sW$ frozen: the $u_1$-row contributes $-F_1/(\alpha_1\rho_1)$ with $F_1=(p_2-p_3)g$, and the gas pressure rows contribute $-\rho_kc_k^2d_k\partial_s\alpha_k/\alpha_k$ with $d_k=-\delta u_1$. (c) Prop. 5.5(b) with $\Delta u=0$ and the gas pressures invariant. ∎

*Checked* (`t2_traceliquid.py`; $n=3$, stiffened gas):
- §1 reproduces the review probe ($p_2-p_3=10^5$ Pa, $g=1$/m): C1 liquid acceleration $-1.43\times10^{4},\dots,-1.43\times10^{10}$ m/s² for $\alpha_1=10^{-2},\dots,10^{-8}$ (slope $-1$), gases unaccelerated. C2: $-3.0\times10^3$ (liquid) and $-2.0\times10^3$ m/s² (gases), independent of $\alpha_1$.
- §5: for each fixed carrier $c\in\lbrace1,2,3\rbrace$ the forces are singular exactly when $c$ is trace. The three regimes are all relevant to APR1400 transients: dry steam + N₂ (carrier liquid), SIT water + N₂ without steam (carrier steam), water + steam without N₂ (carrier N₂). C2 is bounded in all three.
- §8: $\omega_{\rm tl}$ matches the formula to $1\%$ and scales as $\alpha_1^{-1/2}$ ($5.3\times10^5$ s⁻¹ at $\alpha_1=10^{-6}$, $g=1/0.15$ m⁻¹, 1 MPa).
- §3: the contact of (c) with $\Delta\alpha_2=0.8$ at $\alpha_1=10^{-8}$ has $\Delta p_1=\mp8\times10^{12}$ Pa, inadmissible.
- §10: an N₂ slug front at $\alpha_1=10^{-6}$ with a 1 Pa gas–gas imbalance destroys the trace liquid of an explicit first-order scheme within 10 steps ($\Delta t\,\omega_{\rm tl}\approx6$).

**Options.**

| Option | Removes (a) | Removes (b) | Removes (c) | Entropy | Polynomial path (#29) | Smooth for Newton |
|---|---|---|---|---|---|---|
| (i) gas–gas $p,u$ equilibrium where $\alpha_1$ is trace (lock, Def. 2.9) | yes | yes | yes | production $\ge0$ | unchanged (source term) | yes |
| (ii) non-$\alpha_1$-scaled liquid drag $K^U_{1l}=\kappa\alpha_l$ | bounds slip only | yes if $\kappa$ large | **no** | production $\ge0$ | unchanged | yes, stiff $\propto1/\alpha_1$ |
| (iii) C2 where the liquid is poor (switch or blend) | yes | yes | yes | neutral | **no** | switch: no; blend: yes |
| (iv) EOS-free entropy-neutral closure regular as $\alpha_1\to0$ | — | — | — | — | — | does not exist (Props. 2.7, 2.8) |

Notes on the table:
- (ii) The contact relation (c) belongs to the homogeneous system, so no source term can repair it unless it removes the gas–gas imbalance itself. The steady slip becomes $F_1/(\kappa\alpha_g)$, bounded, but the per-mass drag rate $\kappa\alpha_g/(\alpha_1\rho_1)$ is stiff. If the drag dissipation is assigned to the gas ($V_{1l}=u_1$), the trace-liquid energy stays bounded. Useful as a complement, not sufficient.
- (iii) Cost against #29, measured in `t2_traceliquid.py` §7: the C2 face integral needs 7 Gauss–Legendre points for $10^{-12}$ on a bulk face and 15 on a liquid-poor face ($\alpha_1:10^{-6}\to0.3$), each with $n$ EOS temperatures (an inner Newton solve per point for IF97 surrogates). C1 is exact in closed form with no EOS call (Prop. 9.2). The Gauss–Legendre counts are measurements of the check script, not a proposed discretisation (D15). A switch C1↔C2 is discontinuous. A smooth blend $\beta=(1-\chi)e_1+\chi\,m/\sum m$ is not of centre-of-mass type: its $u_I$-field is **not** linearly degenerate (§6), so nonconservative products act inside genuinely nonlinear waves, the worst case of [CLMP08], and the Riemann invariants of Prop. 5.5 are lost.
- (iv) Outside the class of Prop. 2.3 there are regular closures, e.g. $u_I=u_1$ with gas forces $\bar p_g\partial_s\alpha_k$, $\bar p_g=\sum_{\mathcal G}\alpha_kp_k/\alpha_g$. They are not entropy-neutral: the production $-\sum_{\mathcal G}d_k(p_k-\bar p_g)\partial_s\alpha_k/T_k$ has no sign. Rejected. (Gas–gas terms with $W_k\ne0$, such as the Dalton forces of Prop. 3.6, are regular and neutral, but they act on composition gradients, not on $p_k-p_{k'}$, so they do not remove (a)–(c).)

**Recommendation: (i).** Within one cross-section the gases equalise their pressures on the transverse acoustic time $D_h/c_g\sim10^{-3}$ s, and their velocities through gas–gas drag, which for molecularly mixed gases is the Maxwell–Stefan friction (§3.5) and is extremely strong. (M1) already makes gas–gas $p,u$ relaxation fast for every $\alpha_1$. The lock is **the part of (M1) whose rate must grow like $1/\alpha_1$**, because the trace-liquid mode does. It costs only gas–gas pressure and velocity disequilibrium where the liquid is poor; temperatures and compositions stay free.

**Definition 2.9 (trace-liquid lock; part of the model for $n\ge3$).** For every gas pair $j\ne j'\in\mathcal G$, add to the rate coefficients of the $\mathsf P$ and $\mathsf U$ processes of Definition 4.1
$$K^P_{jj'}\mathrel{+}=\frac{\alpha_j\alpha_{j'}\,\omega(\alpha_1)}{\tau_\star Z_{jj'}},\quad Z_{jj'}=\alpha_{j'}\rho_jc_j^2+\alpha_j\rho_{j'}c_{j'}^2,\qquad K^U_{jj'}\mathrel{+}=\frac{\omega(\alpha_1)\,m_jm_{j'}}{\tau_\star(m_j+m_{j'})},$$
$$\omega(\alpha_1)=\frac{\alpha_\star}{\bar\alpha_1}\,e^{-\bar\alpha_1/\alpha_\star},\qquad \bar\alpha_1=\alpha_{\min}+\tfrac12\Big(\alpha_1-\alpha_{\min}+\sqrt{(\alpha_1-\alpha_{\min})^2+\alpha_{\min}^2}\Big).$$
$\bar\alpha_1$ is a smooth floor: $\bar\alpha_1>\alpha_{\min}/2$ for every real $\alpha_1$, and $\bar\alpha_1=\alpha_1+O(\alpha_{\min}^2/\alpha_1)$ for $\alpha_1\gg\alpha_{\min}$. So $\omega>0$ and bounded by $2\alpha_\star/\alpha_{\min}$ even when $\alpha_1=1-\sum_{l\ge2}\alpha_l$ undershoots at CGL nodes or during Newton iterations; a negative $\omega$ would turn the lock into anti-relaxation (negative production, item 2 below).
The interface values are the T-weighted $\pi_{jj'}$, $V_{jj'}$ of §4.1. There is no temperature lock and no gas–gas mass transfer. Parameters: $\alpha_\star$, the liquid fraction below which the liquid no longer separates the gases (default $10^{-2}$), and $\tau_\star$ (design rule (M4) below).

**Proposition 2.10 (proved here, with numerical confirmation; properties of the lock).**
1. *Rates.* Linearised about gas–gas equilibrium, $p_j-p_{j'}$ and $u_j-u_{j'}$ relax at the rate $\omega(\alpha_1)/\tau_\star$.
2. *Entropy.* The added production is $K^P(p_j-p_{j'})^2\,2/(T_j+T_{j'})+K^U(u_j-u_{j'})^2\,2/(T_j+T_{j'})\ge0$ (Prop. 4.3). Conservation (Prop. 4.2) is unchanged.
3. *Positivity.* Gas–gas processes do not change $\alpha_1$, and $|\dot\alpha_j|=K^P|p_j-p_{j'}|\le C\alpha_j$ with $C$ bounded by $\omega(\alpha_{\min})/\tau_\star$ times a bounded function of the intensive state. So Prop. 4.5(2) holds, with a stiff but finite constant.
4. *Smoothness and range.* $\omega\in C^\infty(\mathbb R)$ and $\omega>0$ (smooth floor). For $\alpha_1\gg\alpha_{\min}$, $|\partial\ln\omega/\partial\alpha_1|=1/\alpha_1+1/\alpha_\star$, i.e. $10^8$ at $\alpha_1=10^{-8}$: the lock is smooth for Newton only with an $\alpha$-scaled or log-type Newton variable for $\alpha_1$ (D6 benchmark; `t2_fv.py` uses $\ln\alpha_1$). The lock is pointwise, so its Jacobian is node-block-diagonal and enters the preconditioner exactly (R5). Its time constant $\tau_\star/\omega$ for $\tau_\star=10^{-5}$ s is $2.7\times10^{-5}$ s at $\alpha_1=1\%$, $1.5\times10^{-4}$ s at 2 %, $7.4\times10^{-3}$ s at 5 % and 2.2 s at 10 %. So it is active in annular and mist flow with a few per cent liquid, not only in dry regions, and inactive in bubbly flow and for SIT water + N₂ ($\alpha_1\ge0.2$: rate $<10^{-5}$ s⁻¹). Gas–gas pressure and velocity equilibrium where the liquid is poor is a property of (M1) anyway; the model does not claim separate gas pressures anywhere once (M1) is on.
5. *Path.* It is a source term. $B$, the C1 face integral of Prop. 9.2 and the exactness statements of §9.9 are unchanged.
6. *Trace-liquid mode.* With lock rate $\lambda=\omega/\tau_\star$ and liquid velocity-slaving rate $\mu$, the system of Prop. 2.8(b) becomes $\dot x=\begin{pmatrix}-\mu&-H\\ G&-\lambda\end{pmatrix}x$ with $GH=\omega_{\rm tl}^2$. Its trace is negative and its determinant $\lambda\mu+\omega_{\rm tl}^2$ positive, so it is damped. It is non-oscillatory once $(\lambda-\mu)^2\ge4\omega_{\rm tl}^2$, which holds as $\alpha_1\to0$ because $\lambda\propto\alpha_1^{-1}$ while $\omega_{\rm tl}\propto\alpha_1^{-1/2}$. The slow eigenvalue is $\approx-(\mu+\omega_{\rm tl}^2/\lambda)$, and $\omega_{\rm tl}^2/\lambda=g^2\tau_\star e^{\alpha_1/\alpha_\star}\sum_{\mathcal G}(\rho_kc_k^2/\alpha_k)/(\alpha_\star\rho_1)$ is bounded independently of $\alpha_1$. The largest remaining frequency occurs near $\alpha_1\sim\alpha_\star$ and is $O(\omega_{\rm tl}(\alpha_\star))$, **independent of $\alpha_{\min}$**. *What the lock does not damp:* the mode is non-oscillatory only for $\alpha_1\lesssim0.2\,\alpha_\star$. For $\alpha_1\ge2\alpha_\star$ the lock adds almost no damping (damping ratio about 0.05 at $2\alpha_\star$, below $10^{-2}$ beyond $5\alpha_\star$), and the mode oscillates at $\omega_{\rm tl}(\alpha_1)$, damped only by the liquid–gas drag $\mu$. There it is a bounded, CFL-resolvable oscillation ($\omega_{\rm tl}\le\omega_{\rm tl}(2\alpha_\star)$), which the implicit time discretisation must damp (requirement in (M4)).
7. *Quasi-steady imbalance.* If the hyperbolic part generates gas–gas pressure differences at rate $S_p$ (e.g. $|\rho_jc_j^2-\rho_{j'}c_{j'}^2||\partial_su|$ plus slip terms), the locked imbalance is $|p_j-p_{j'}|\approx S_p\tau_\star\alpha_1e^{\alpha_1/\alpha_\star}/\alpha_\star=O(\alpha_1)$. The liquid force $F_1/(\alpha_1\rho_1)\approx S_p\tau_\star|\partial_s\alpha|/(\alpha_\star\rho_1)$ and the contact jump $|\Delta p_1|\approx S_p\tau_\star|\Delta\alpha|/\alpha_\star$ are then independent of $\alpha_1$, which removes (a) and (c).

*Proof.* 1. For the $\mathsf P$ process, $\dot p_k=-(\xi_k/\alpha_k)\big(\rho_kc_k^2-\Upsilon_k(p_k-\pi)\big)$, because $\dot\rho_k=-\rho_k\dot\alpha_k/\alpha_k$ and $\dot e_k=-\pi\dot\alpha_k/m_k$. So $\tfrac{d}{dt}(p_j-p_{j'})=-K^P(\rho_jc_j^2/\alpha_j+\rho_{j'}c_{j'}^2/\alpha_{j'})(p_j-p_{j'})+O(\Delta p^2)$, and $Z_{jj'}$ normalises the bracket. For $\mathsf U$, $\tfrac{d}{dt}(u_j-u_{j'})=-K^U(1/m_j+1/m_{j'})(u_j-u_{j'})$. 2.–5. As stated. 6. Elementary $2\times2$ algebra. 7. Balance $S_p=\lambda|p_j-p_{j'}|$ and Prop. 2.8. ∎

*Checked* (`t2_traceliquid.py`):
- §9: rates equal $\omega/\tau_\star$ to $10^{-4}$ at $\alpha_1=10^{-3},10^{-6}$. One implicit step reduces a $10^4$ Pa imbalance to 10 Pa, while steam and N₂ keep 500 K and 303 K.
- §8 ($\alpha_\star=10^{-2}$, $\tau_\star=10^{-4}$ s, 1 MPa, $\tau_\star\omega_{\rm tl}(\alpha_\star)=0.53$): for $\alpha_1\le10^{-6}$ the mode is non-oscillatory and damped. With the lock as the only relaxation, the largest frequency over $\alpha_1\in[3\times10^{-4},0.5]$ is $5.25\times10^3$ s⁻¹ $=0.99\,\omega_{\rm tl}(\alpha_\star)$ (independent review: $0.97$ at $\tau_\star\omega_{\rm tl}(\alpha_\star)=0.5$, and $1.35$, $0.63$ at 1, 0.1). The mode is non-oscillatory for $\alpha_1\le0.2\alpha_\star$; its damping ratio is 0.056 at $2.4\alpha_\star$ and $\le2.5\times10^{-3}$ beyond $5\alpha_\star$, where it oscillates at $\omega_{\rm tl}(\alpha_1)$. The value $1.1\times10^4$ s⁻¹ quoted in an earlier revision included the base liquid–gas relaxation of Prop. 4.5: it belongs to a relaxation mode with damping ratio 0.99 (with that drag the trace-liquid mode is overdamped). $\omega_{\rm tl}(\alpha_\star)$ is $5.3\times10^3$, $1.4\times10^4$ and $2.1\times10^4$ s⁻¹ at 1, 7 and 15 MPa (steam 500 K, N₂ 300 K).
- Floor: $\omega>0$ for $\alpha_1\le0$, unchanged for $\alpha_1\gg\alpha_{\min}$.
- §10 (N₂ slug into steam at $\alpha_1=10^{-6}$, 1 Pa seed, 30 steps): admissible throughout, liquid slip $10^{-5}$ m/s, $|p_2-p_3|\le10^{-2}$ Pa, bulk temperatures 500/300 K preserved.
- §11 (the same slug with the pairwise Dalton forces of Prop. 3.6, residual gas fraction $10^{-2}$, lock plus Maxwell–Stefan drag with $\mathcal D=4\times10^{-6}$ m²/s, 20 steps): admissible, gas–gas slip $<10^{-6}c_{g,\min}$, liquid slip below 1 m/s (splitting error of the liquid–gas drag). With the Dalton reaction on the liquid (the earlier form) the first step is inadmissible.

**(M4) Lock design rule.** Choose $\alpha_\star\approx10^{-2}$, and
$$\tau_\star\le\min\Big(\frac{D_h}{c_g},\ \frac{1}{\omega_{\rm tl}(\alpha_\star)}\Big),\qquad \omega_{\rm tl}(\alpha_\star)=g_{\max}\Big(\frac{1}{\alpha_\star\rho_1}\sum_{\mathcal G}\frac{\rho_kc_k^2}{\alpha_k}\Big)^{1/2},$$
where $g_{\max}$ is the steepest composition gradient the discretisation can carry ($\sim1/h_{\rm eff}$). Example: $g_{\max}=1/0.15$ m⁻¹ at 1 MPa gives $\tau_\star\lesssim2\times10^{-4}$ s; a DG resolution of 1 cm gives $\tau_\star\lesssim10^{-5}$ s. $\omega_{\rm tl}(\alpha_\star)$ grows with pressure (about $\times4$ from 1 to 15 MPa), so evaluate it **at the highest system pressure**; alternatively scale $\alpha_\star$ like $\rho_g/\rho_1$ (the value at which $\omega_{\rm tl}$ equals the gas acoustic frequency $c_gg$: about 0.6 % at 1 MPa, above 10 % at 15 MPa). The lock is stiff ($\lambda\le2\alpha_\star/(\alpha_{\min}\tau_\star)$) and must be implicit, in the same residual as the other relaxation terms. The admissibility condition $|\Delta p_1|\ll p_1+p_{\infty,1}$ of item 7 is then satisfied with a large margin. *Requirement on the time discretisation:* for $\alpha_1\ge2\alpha_\star$ the trace-liquid mode is a lightly damped oscillation at $\omega_{\rm tl}(\alpha_1)$ (item 6); the implicit scheme must damp it (L-stable or with numerical damping at $\Delta t\,\omega_{\rm tl}=O(1)$), a T1/L1 test. *Side effect:* the velocity part of the lock adds to the gas–gas drag. With Dalton forces the effective diffusivity $\alpha_gpx_jx_{j'}/K^U$ is therefore numerical, not physical, where $\omega$ is large.

---

## 3. Non-condensables as separate BN phases: assessment of D1

### 3.1 What $\alpha_j$ means for a miscible gas

Molecularly mixed gases occupy the same volume, so a geometric volume fraction does not exist.

**Definition 3.1.** The *Amagat partial volume fraction* of gas $j$ in a gas mixture at $(p,T)$ is $\alpha_j=m_j\,v_j(p,T)$, where $v_j=1/\rho_j(p,T)$ is the pure-component specific volume. Amagat's law of additive volumes asserts $\sum_{j\in\mathcal G}\alpha_j=\alpha_g$. For ideal gases $\alpha_j/\alpha_g=x_j$ (mole fraction) and Amagat's law coincides with Dalton's law, $p_j^{\rm Dalton}=x_jp$ [Cal85].

D1 represents each gas by a BN phase with its own $(\alpha_j,\rho_j,u_j,p_j,E_j)$. Its relaxed state is therefore an Amagat mixture.

**Proposition 3.2 (formal limit; proof sketch).** Take C1 and let gas–gas pressure, velocity and temperature relaxation become instantaneous ($\kappa_{jj'}\to\infty$ for $j,j'\in\mathcal G$, no gas–gas mass transfer). At leading order, D1 reduces to the two-phase BN model for liquid plus a gas mixture with:
- $\alpha_g=\sum_{\mathcal G}\alpha_j$; partial masses $m_j$ transported with $u_g$;
- the Amagat mixture EOS $(\rho_g,e_g,Y)\mapsto(p_g,T_g)$ defined by $\sum_jY_jv_j(p_g,T_g)=1/\rho_g$, $\sum_jY_je_j(p_g,T_g)=e_g$;
- interfacial pair $(u_I,p_I)=(u_1,p_g)$;
- the Amagat split $\alpha_j=m_jv_j(p_g,T_g)$.

*Sketch.* Sum the gas equations. The gas–gas exchanges cancel by Prop. 4.2. On the equilibrium manifold $p_j=p_g$, $u_j=u_g$, $T_j=T_g$, the C1 forces sum to $p_g\partial_s\alpha_g$ (§2.5), and the $\alpha_j$ are slaved to Definition 3.1. This is the leading order of a Chapman–Enskog expansion. A rigorous stiff-limit theorem for this nonconservative system is not available; it would be a Conjecture. ∎

The relaxed limit is consistent with the equilibrium of the relaxation ODE (`t2_relaxation.py`, Amagat split error $5\times10^{-15}$).

### 3.2 The missing mixing entropy

The BN entropy $\sum_km_ks_k(\rho_k,e_k)$ evaluates every gas at the total pressure. It does not contain the entropy of mixing. Define, for the gas phases,
$$S_{\rm mix}=-\sum_{j\in\mathcal G}m_jR_j\ln x_j,\qquad x_j=\frac{m_jR_j}{\sum_{i\in\mathcal G}m_iR_i},\qquad \sigma_j:=\frac{\partial S_{\rm mix}}{\partial m_j}=-R_j\ln x_j,\qquad(3.1)$$
with $R_j=\mathcal R/W_j$ (for a stiffened-gas ideal gas, $R_j=(\gamma_j-1)c_{v,j}$). $S_{\rm mix}$ is concave and positively 1-homogeneous in $(m_j)$, so the Gibbs–Duhem identity $\sum_jm_j\,d\sigma_j=0$ holds. For $n=2$, $S_{\rm mix}\equiv0$.

**Proposition 3.3 (proved here; saturation condition).**
(a) Without $S_{\rm mix}$, the equilibria of the entropy-consistent relaxation of §4 satisfy $g_1(p,T)=g_2(p,T)$, i.e. $T=T_{\rm sat}(p)$ at the *total* pressure. In the presence of NCG this is physically wrong.
(b) With $S_{\rm mix}$ added to the entropy and the mass-transfer affinity built from it (§4), the equilibrium is
$$g_1(p,T)=g_2(p,T)+R_2T\ln x_2 .$$
For ideal-gas steam this is $g_1(p,T)=g_2(x_2p,T)$: saturation at the steam partial pressure (Dalton). For real steam it is the Lewis–Randall ideal-solution approximation [PLA99].

*Proof.* By Prop. 4.4 the equilibria are the zeros of all affinities. At equal $T$ and $u$, the mass affinity (4.4) is $X^G_{12}=(g_2-g_1)/T+\sigma_1-\sigma_2$, with $\sigma_1=0$ and $\sigma_2=-R_2\ln x_2$. For an ideal gas $(\partial g/\partial p)_T=RT/p$, hence $g_2(x_2p,T)=g_2(p,T)+R_2T\ln x_2$. ∎

*Checked:* `t2_relaxation.py`. With stiffened-gas water, steam and N₂, the ODE equilibrium satisfies $|g_1(p,T)-g_2(x_2p,T)|/(R_2T)=2\times10^{-14}$, while $|g_1(p,T)-g_2(p,T)|/(R_2T)=1.64$.

**Proposition 3.4 (proved here, with numerical confirmation; transport of $S_{\rm mix}$ and the missing entropy inequality).**
(a) For smooth solutions without relaxation,
$\partial_t(AS_{\rm mix})+\partial_s(A\sum_j\sigma_jm_ju_j)=A\sum_jm_j(u_j-u_{\rm ref})\partial_s\sigma_j$ for *any* $u_{\rm ref}$ (Gibbs–Duhem). The right-hand side vanishes at gas–gas velocity equilibrium and is not sign-definite otherwise.
(b) For mass transfer, with the affinity (4.4) containing $\sigma_k-\sigma_l$, the production of $\eta+AS_{\rm mix}$ by $\mathsf G$ is $A\nu X^2\ge0$. Measured with $\eta$ alone it would be $\nu X(X+R_2\ln x_2)$, which has no sign.
(c) **Without Dalton forces the PDE system has no entropy inequality.** With finite gas–gas drag $K$, the quasi-steady slip is driven by $\partial_sp$ alone, and the total production of $\eta+AS_{\rm mix}$ is $K^{-1}\big[a(\partial_sp)^2+b\,\partial_sp\,\partial_s\ln x_2\big]$ with $a>0$, $b\ne0$ and no $(\partial_s\ln x_2)^2$ term. It is negative whenever $\partial_sp\,\partial_sx_2$ has the unfavourable sign and $|\partial_s\ln x_2|$ is large enough. Dropping $S_{\rm mix}$ does not help, by (b). So the system of (M1)–(M3) alone has neither $\eta$ nor $\eta+AS_{\rm mix}$ as an entropy. "Entropy-consistent" in this chapter therefore refers to the relaxation ODE (§4), and to the PDE only with the Dalton forces of §3.5 or in the gas–gas velocity-equilibrium limit.

*Proof.* (a) $\partial_tS=\sum\sigma_j\partial_tm_j$; insert the mass equations. Then $\sum_jm_ju_j\partial_s\sigma_j=\sum_jm_j(u_j-u_{\rm ref})\partial_s\sigma_j$ because $\sum m_j\partial_s\sigma_j=0$. (b) Prop. 4.3, and $\partial(AS_{\rm mix})/\partial(Am_2)=\sigma_2=-R_2\ln x_2$. (c) Two ideal gases at common $p,T$ in a dry region ($\alpha_j=x_j$), common acceleration $-\partial_sp/\rho_g$: $K(u_2-u_3)=\partial_sp\,(m_2/\rho_g-\alpha_2)$. The production is $K(u_2-u_3)^2/T+m_2(u_2-u_3)\partial_s\sigma_2$, linear in $\partial_s\ln x_2$ at fixed $\partial_sp$. ∎
*Checked:* `t2_relaxation.py` (symbolic, (a), (b)); `t2_dalton.py` §1, (c): at $(\partial_sp,\partial_s\ln x_2)=(100\ {\rm Pa/m},\pm1\ {\rm m^{-1}})$ the production is $\pm1.26\times10^{-2}$ W/(K m³).

### 3.3 Gas-mixture acoustics

**Proposition 3.5 (proved here).** Consider a mixture of ideal gases at a common velocity, with mole fractions $x_j$ and ratios of specific heats $\gamma_j$. Write $\rho c^2=\gamma_\star p$ for the three levels of relaxation:
- frozen: $\gamma_f=\sum x_j\gamma_j$;
- pressure-relaxed (Wood): $\gamma_W=(\sum x_j/\gamma_j)^{-1}$;
- pressure- and temperature-relaxed (the true molecular mixture): $\gamma_{pT}=1+(\sum_jx_j/(\gamma_j-1))^{-1}$.

Then $\gamma_{pT}\le\gamma_W\le\gamma_f$.

*Proof.* $\gamma_W\le\gamma_f$ is the harmonic–arithmetic mean inequality. For the other inequality, let $H$ denote the weighted harmonic mean. It is concave and 1-homogeneous, hence superadditive. Therefore $\gamma_W=H(1+(\gamma-1))\ge H(1)+H(\gamma-1)=\gamma_{pT}$. ∎ *Checked:* `t2_subchar.py`.

*Consequence.* To reproduce the acoustics of a molecular mixture, gas–gas relaxation must be near-instantaneous in **temperature as well as pressure and velocity**. Pressure-only gas–gas relaxation overestimates the gas-mixture sound speed. D5 must say "p, u and T".

### 3.4 What D1 can and cannot represent

*Can:*
1. In the relaxed limit, liquid plus an ideal gas mixture with the correct mixture density, energy and acoustics, provided the gas–gas $p,u,T$ rates are fast and $S_{\rm mix}$ is included.
2. With finite gas–gas rates, gases that are *not* molecularly mixed within a cross-section, each with its own **temperature and composition**. An example is an N₂ slug from a safety injection tank (SIT) entering a steam-filled region. A single multicomponent gas phase cannot represent this. Own gas *pressures and velocities* are not retained: (M1) relaxes them fast everywhere, and the trace-liquid lock (Def. 2.9) is the part of that relaxation that must grow like $1/\alpha_1$ (Prop. 2.8).

*Closest published alternative.* [HM19] treat a three-phase model with two miscible phases (vapour and gas) that **share one volume fraction**, with mechanical relaxation compliant with Dalton's law. That is the structural alternative to separate Amagat fractions + $S_{\rm mix}$ + Dalton forces chosen here (D1); it removes the gas–gas modes by construction, like the reduced model of §3.6.

*Cannot:*
1. Molecular diffusion of NCG relative to steam, *unless* the Dalton forces are included: with them, finite gas–gas drag is Maxwell–Stefan diffusion (Prop. 3.6). The NCG layer at a condensing interface, which controls condensation degradation, is subgrid and must enter through the condensation rate closure, as D5 already states.
2. Partial-pressure saturation *without* the $S_{\rm mix}$ correction (Prop. 3.3).
3. Non-ideal mixing. For real steam, Amagat ≠ Dalton, with deviations $O(1-Z)$ in the compressibility factor.
4. Dissolved gas: D5 excludes NCG–water mass transfer, so N₂ dissolution or release from SIT water is absent.
5. Distinguishing mixed from unmixed gas sharing a cell. $S_{\rm mix}$ assumes molecular mixing.

*Spurious structure at finite gas–gas rates.* There are $2(n-1)$ gas acoustic eigenvalues instead of two, and one resonance condition per gas (Prop. 5.3). There are also $3(n-2)$ additional stiff PDEs compared with a "liquid + multicomponent gas" two-phase BN model with species masses.

**Decision (user, via the lead, on issue #7).** D1 is the **only production model** for L4: NCG are separate BN phases, with the trace-liquid fix of §2.7. The reduced liquid / gas-mixture model is used only as a verification reference (§3.6). Mandatory:
- **(M1)** Gas–gas pressure, velocity *and* temperature relaxation fast by default ($\mathrm{Da}\gg1$), with $\alpha$-scaled rates (Prop. 4.5). *Velocity part (rule, not a tuned rate):* the default gas–gas drag is the Maxwell–Stefan form $K^U_{jj'}=\alpha_g\,p\,x_jx_{j'}/\mathcal D^{\rm cap}_{jj'}$ with $\mathcal D^{\rm cap}_{jj'}=\min\big(\mathcal D_{jj'}(p,T),\ \epsilon\,c_{g,\min}/g^{\ln x}_{\max}\big)$, $\epsilon=0.1$. Here $\mathcal D_{jj'}(p,T)$ is the physical binary diffusivity (kinetic-theory correlation, D4 data), and the cap follows from the hyperbolicity margin of Prop. 3.7: the quasi-steady slip is $\mathcal D\,|\partial_s\ln x_j|$, so the cap keeps it below $\epsilon c_{g,\min}$ for the steepest log-composition gradient $g^{\ln x}_{\max}$ the discretisation carries (equivalently, gas–gas velocity rate $\ge R_jT_jg^{\ln x}_{\max}/(\epsilon c_{g,\min})$, independent of $\alpha_1$). With physical $\mathcal D\sim10^{-6}$–$10^{-5}$ m²/s the cap is inactive for any resolvable front (slip $10^{-2}$–$10^{-1}$ m/s at 1 mm–1 cm fronts). The lock alone is not enough near $\alpha_1\sim\alpha_\star$: rate $0.37/\tau_\star$ against a Dalton driver $R_jT_j|\partial_s\ln x_j|\sim10^7$–$10^8$ m/s² at a 1 cm front gives slips of hundreds of m/s, and in wet regions the lock is off. Pressure and temperature parts: fast default rates of Prop. 4.5.
- **(M2)** $S_{\rm mix}$ in the entropy, and the mixing-corrected Gibbs affinity (4.4) for water–steam mass transfer. With (M2) alone, only the relaxation ODE has an entropy inequality (Prop. 3.4(c)).
- **(M3)** The L4 comparison tests of §3.6 against the reduced model.
- **(M4)** The trace-liquid lock (Def. 2.9) with the design rule of §2.7. It is a well-posedness condition, not a rate default.
- **(M5)** (decided: included.) The pairwise gas–gas Dalton forces of Prop. 3.6, so that the PDE system has an entropy inequality, with the hyperbolicity monitoring of Prop. 3.7 and the closed-form face term of §3.5. Eigenstructure and exactness statements with Dalton forces on: Remark 5.8.

What D1 buys over the reference model after (M1)–(M5): unmixed gases with different **temperatures and compositions**, not different pressures in dry regions.

### 3.5 Dalton forces: entropy, Maxwell–Stefan form, hyperbolicity

**Proposition 3.6 (proved here, with numerical confirmation; pairwise gas–gas Dalton forces).** Under C1, let $N=\sum_{\mathcal G}m_kR_k$ and $x_j=m_jR_j/N$. For every gas pair $j<i$ in $\mathcal G$ choose $b_{ji}\in[0,1]$ and set
$$f_{ji}=-\bar T_{ji}\,N\,\big(x_i\,\partial_sx_j-x_j\,\partial_sx_i\big),\qquad \bar T_{ji}=\Big(\frac{1-b_{ji}}{T_j}+\frac{b_{ji}}{T_i}\Big)^{-1},\qquad V_{ji}=b_{ji}u_j+(1-b_{ji})u_i .$$
Add the force $Af_{ji}$ to the momentum of gas $j$ and $-Af_{ji}$ to gas $i$, with work $AV_{ji}f_{ji}$ and $-AV_{ji}f_{ji}$ in their energies. **The liquid receives no force.** Defaults: $b_{ji}=T_i/(T_j+T_i)$ ($\bar T_{ji}=(T_j+T_i)/2$, symmetric); for IF97 steam the oriented variant $b=1$ with $j$ = steam (below).
(a) Momentum and energy are conserved pair by pair.
(b) Smooth solutions satisfy
$$\partial_t(\eta+AS_{\rm mix})+\partial_s\Big(F_\eta+A\sum_{\mathcal G}\sigma_jm_ju_j\Big)=A\,\Pi_{\rm relax}\ge0,$$
for every $n$, every choice of $b_{ji}$ and arbitrary gas temperatures, where $\Pi_{\rm relax}$ is the production of §4. This is the PDE entropy inequality that (M2) alone lacks.
(c) At a common gas temperature $T$, the total force on gas $j$ is $\sum_{i\ne j}f_{ji}=-TN\partial_sx_j=T_jm_j\partial_s\sigma_j$, the classical Dalton force. For ideal gases $TN=p$, so $F_j=-p\,\partial_sx_j$. In a dry region at common $p,T$, the quasi-steady force balance with gas–gas drag $K_{jj'}$ is the Maxwell–Stefan relation
$$\sum_{j'}K_{jj'}(u_j-u_{j'})=-p\,d_j,\qquad d_j=\partial_sx_j+(x_j-w_j)\,\partial_s\ln p,\qquad K_{jj'}=\frac{p\,x_jx_{j'}}{\mathcal D_{jj'}},$$
with $w_j$ the mass fraction and $\mathcal D_{jj'}$ the binary diffusivity (per unit volume of the cell, $K$ carries a factor $\alpha_g$). Physical gas–gas drag in a molecular mixture is therefore $K\sim px_jx_{j'}/\mathcal D$. For steam–N₂ at 1 MPa ($\mathcal D$ of order $10^{-6}$–$10^{-5}$ m²/s) the velocity relaxation rate $K/m_j$ exceeds $10^9$ s⁻¹: the velocity part of (M1) is physics, and the residual slip is diffusion.
(d) *Trace liquid.* The liquid acceleration contains no Dalton term, for any $\alpha_1$ and any gas temperatures. Per unit mass, the force on gas $j$ is bounded by $\max_iR_j\bar T_{ji}|\partial_s\ln x_j|+\dots$, i.e. $O(R_jT\,|\partial_s\ln x|)$, also for a trace gas (no $1/x_j$ factor beyond the log-gradient).
(e) *Not in the class of Prop. 2.3.* The work is done at a gas-pair velocity $V_{ji}\ne u_I$, so $W_k\ne0$. This is why Prop. 2.7 does not forbid an EOS-free, regular, neutral term.

*Proof.* (a) Equal and opposite forces with equal work velocity. (b) By Lemma 2.1, a force $f$ on phase $k$ with work at $V$ produces entropy $f(V-u_k)/T_k$. For the pair, $V-u_j=(1-b)(u_i-u_j)$ and $V-u_i=b(u_j-u_i)$, so the pair produces
$$f_{ji}\Big[\frac{V-u_j}{T_j}-\frac{V-u_i}{T_i}\Big]=-\frac{f_{ji}(u_j-u_i)}{\bar T_{ji}}=N\,a_{ji}(u_j-u_i),\qquad a_{ji}=x_i\partial_sx_j-x_j\partial_sx_i=-a_{ij}.$$
Summing over pairs, $\sum_{j<i}a_{ji}(u_j-u_i)=\sum_j u_j\sum_{i\ne j}a_{ji}=\sum_ju_j\big((1-x_j)\partial_sx_j+x_j\partial_sx_j\big)=\sum_ju_j\partial_sx_j$, using $\sum_ix_i=1$. So the Dalton terms produce $AN\sum_ju_j\partial_sx_j$. The defect of Prop. 3.4(a) is $A\sum_jm_ju_j\partial_s\sigma_j=-AN\sum_ju_j\partial_sx_j$ (because $m_j\partial_s\sigma_j=-m_jR_j\partial_s\ln x_j=-N\partial_sx_j$). They cancel. (c) $\sum_{i\ne j}a_{ji}=\partial_sx_j$ as above; Maxwell–Stefan as in the dry-region balance $-x_j\partial_sp-p\partial_sx_j+w_j\partial_sp=\sum_{j'}K_{jj'}(u_j-u_{j'})$ with $\alpha_j=x_j$ and common acceleration $-\partial_sp/\rho_g$. (d) No term in the liquid rows; $f_{ji}/m_j=-\bar T_{ji}R_j(x_i\partial_s\ln x_j-x_i\partial_s\ln x_i)$. (e) By construction. ∎

*Why not the single-reaction forms.* The earlier form $F_j=T_jm_j\partial_s\sigma_j$ on each gas with reaction $F_1=-\sum_{\mathcal G}F_j$ on the liquid (work at $u_I$) is also neutral, and equals the pairwise form at a common gas temperature. But by Gibbs–Duhem $F_1=-\sum_{\mathcal G}(T_j-\bar T)m_j\partial_s\sigma_j$, which is $O(1)$ when the gas temperatures differ, so the liquid acceleration is $\propto1/\alpha_1$: the trace-liquid singularity of Prop. 2.8 returns, and the lock does not act on it (it locks $p$ and $u$, not $T$). Likewise, for $n\ge4$, a single *gas* carrier (all NCG react on steam) is singular when the carrier gas is trace and two other gases have different temperatures. The pairwise form avoids both.

*IF97 steam (oriented variant).* With $b=1$ and $j$ = steam, $\bar T_{ji}=T_i$ (NCG) and $T_iNx_i=T_im_iR_i=\alpha_ip_i$ for an ideal-gas NCG, so
$$f_{ji}=-\alpha_ip_i\big(\partial_sx_j-x_j\,\partial_s\ln x_i\big),\qquad\text{work at }u_j .$$
No steam EOS quantity enters; only ideal-gas NCG data (D4). The symmetric forms need $T_{\rm steam}$ along the path.

*Checked* (`t2_dalton.py`):
- §2, entropy identity at 150 random states and gradients (complex-step derivatives of $\eta+AS_{\rm mix}$ and its flux), $n=3$ and $n=4$: residual $\le1.4\times10^{-5}$ W/(K m) for every pairwise variant ($b=T_i/(T_j+T_i)$, $\tfrac12$, $1$), against $1.1\times10^6$ ($n=3$) and $1.75\times10^6$ ($n=4$) without Dalton forces, with both signs.
- §3, the review probe (1 MPa, $p_2=p_3$, $\partial_s\alpha_2=-\partial_s\alpha_3=1$ m⁻¹, steam 500 K, N₂ 300 K): liquid reaction form $\dot u_1=5.6\times10^4,\dots,5.6\times10^{10}$ m/s² for $\alpha_1=10^{-2},\dots,10^{-8}$ ($\propto1/\alpha_1$; the review found $6.1\times10^{4},\dots$ with its gas constants); pairwise forms $\dot u_1=0$. Both give 0 at $T_2=T_3$, and at a common temperature the momentum rows of the two forms coincide. Steam acceleration $-4.5\times10^5$ m/s², independent of $\alpha_1$.
- §4, $n=4$, trace steam between N₂ (500 K) and a third gas (300 K): single-carrier variant $8.9\times10^{7}\to8.9\times10^{11}$ m/s² as $\alpha_{\rm steam}=10^{-3}\to10^{-7}$; pairwise form $-6.4\times10^4$ m/s² throughout.
- §4, $b=1$: the Dalton rows contain no steam internal energy (EOS-free in the steam).
- `t2_traceliquid.py` §11: N₂ slug with pairwise Dalton forces in the first-order FV scheme stays admissible; with the liquid reaction it does not (§2.7).

*Cost and face term (#29, D15).* $f_{ji}$ contains $\partial_sm_k$, so it changes the principal part and carries a $\delta$-contribution at composition jumps; it is **not a source term**, and dropping its face term loses the entropy balance there. For ideal gases its coefficient needs no EOS call ($T_im_iR_i=\alpha_ip_i$). Along the face path, take the gas-density part linear in the mole fractions $x_j$ and in $N$ (a bijection with the $\rho_j$ at given $\alpha$ that preserves $\sum x_j=1$; the C1 integrals never involve $\rho_k$, so Props. 9.2–9.3 are unaffected). The integrand is then a polynomial in $\tau$ of degree $\le3$ (momentum) or $\le4$ (energy, with the work velocity) divided by the linear function $x_{jL}+\tau\Delta x_j$, and integrates in closed form: polynomial division plus one term $P(\tau_0)\ln(x_{jR}/x_{jL})$, with a series branch for $|\Delta x_j|\ll x_j$ (as for a logarithmic mean). It cannot be made polynomial: $\sum x_j=1$ forces either $x_j$ (rational) or $\ln x_j$. Padded CGL in $\tau$ is not acceptable at faces: trace-gas fronts are the normal case with residual $\alpha$, and Clenshaw–Curtis with 33 nodes still has a relative error of $0.3$ at $x_R/x_L=10^4$. Inside elements the term is one more collocated product at padded CGL nodes with $\Pi_N$, as for every other non-polynomial volume term. *Checked:* `t2_dalton.py` §6, closed form against 40-digit quadrature $\le7\times10^{-15}$ for $x_R/x_L=1+10^{-6}$ (series branch), $1.0001$, 2, 10, $10^4$, $10^{-4}$; Clenshaw–Curtis errors (measurements) $1.5\times10^{-6}$/$9.5\times10^{-11}$ (5/9 nodes) at ratio 2, $43/9.8/2.1/0.36$ (5/9/17/33 nodes) at $10^4$.

**Proposition 3.7 (numerical; hyperbolicity of C1 with Dalton forces).** $n=3$ (stiffened-gas water, ideal steam, ideal N₂), `t2_dalton.py` §5:
(a) At gas–gas $p,T$ equilibrium ($p=7$ MPa, $T=560$ K, $\alpha_1=0.3$ and $10^{-6}$) all eigenvalues are real for gas–gas slips up to $2.28\,c_{g,\min}$ (first complex pair at about 1100 m/s). At zero slip the Dalton forces raise the gas acoustic speeds from $c_2,c_3=598,483$ m/s to $729,518$ m/s (all forms coincide at a common temperature).
(b) In 4000 random far-from-equilibrium states (velocities in $[-400,400]$ m/s, pressures $7\,{\rm MPa}\times[0.3,3]$, gas temperatures 300–700 K, one third with $\alpha_1=10^{-6}$): the pairwise forms ($b=T_i/(T_j+T_i)$ and $b=1$) have **no** complex eigenvalue; the liquid-reaction form has complex pairs in 66 states, from a gas–gas slip of $1.02\,c_{g,\min}$, $|{\rm Im}\,\lambda|\le39$ m/s. An independent review with 20 000 states found the same split (271–290 complex states for the liquid-reaction form from slip $1.00\,c_{g,\min}$; none for the gas–gas forms; with temperatures 100–1500 K the gas–gas form fails only from $2.1\,c_{g,\min}$).
So C1 with pairwise Dalton forces is hyperbolic for gas–gas slip below about $2c_{g,\min}$, which the velocity rule of (M1) keeps with a wide margin. *Requirement:* monitor gas–gas slip relative to $c_{g,\min}$ together with the resonance monitor of Remark 5.7 (with $\mathsf J$ including the Dalton terms, Remark 5.8), and use the same fallback (D6). A proof of hyperbolicity near equilibrium, and the subcharacteristic ordering with Dalton forces (the frozen gas speeds rise), are open (§11).

### 3.6 Reduced liquid / gas-mixture model (verification reference for L4)

The reference model is the relaxed limit of Prop. 3.2, with species masses. It is a two-phase BN model (phases $1$ and $g$) with:
- state $q^{\rm ref}=(\alpha_g\,|\,U_1\,|\,A m_j\ (j\in\mathcal G),\ A\alpha_g\rho_gu_g,\ A\alpha_g\rho_gE_g\,|\,A)$, where $m_j=\alpha_g\rho_gY_j$;
- equations: Def. 1.5 with $n=2$ for $(\alpha_g,U_1,U_g,A)$, closure C1 ($u_I=u_1$, $p_I=p_g$), plus $\partial_t(Am_j)+\partial_s(Am_ju_g)=A\Gamma_j$ with $\Gamma_2=\Gamma_{12}$ and $\Gamma_j=0$ for NCG;
- gas EOS (Amagat): $(\rho_g,e_g,Y)\mapsto(p_g,T_g)$ from $\sum_jY_jv_j(p_g,T_g)=1/\rho_g$ and $\sum_jY_je_j(p_g,T_g)=e_g$. For ideal gases this equals Dalton;
- entropy $A\big(m_1s_1+\sum_jm_js_j(p_g,T_g)\big)+AS_{\rm mix}$, and water–steam affinity (4.4) with $\sigma_2=-R_2\ln x_2$;
- liquid–gas relaxation as in §4 with the T-weighted interface values.

It has no gas–gas modes, no trace-liquid singularity ($n=2$), and its gas acoustic speed is the $p,T$-relaxed one ($\gamma_{pT}$, Prop. 3.5).

**Comparison tests L4 must pass** (D1 with gas–gas rates $\kappa_{gg}$ for $p$, $u$, $T$; lock and Dalton forces on):
- **T-R1 relaxed limit.** Riemann problems and a pipe transient. The differences in $\alpha_g$, $p_g$, $u_g$, $T_g$ and $Y_j$ decrease monotonically as $\mathrm{Da}_{gg}=10^2\to10^6$; the expected first-order rate $O(\mathrm{Da}_{gg}^{-1})$ is to be measured. At small $\mathrm{Da}_{gg}$ the velocity rate is below the (M1) rule and the hyperbolicity of Prop. 3.7 is not guaranteed: run the small-$\mathrm{Da}$ cases with Dalton forces off or with small composition gradients only.
- **T-R2 partial-pressure saturation.** 0-D condensation with N₂ reaches $g_1(p,T)=g_2(x_2p,T)$ in both models (Prop. 3.3).
- **T-R3 acoustics.** A small pulse in a well-mixed steam–N₂ region travels at the $\gamma_{pT}$ speed in both models at large $\mathrm{Da}_{gg}$, and at the frozen speed in D1 at small $\mathrm{Da}_{gg}$ (Prop. 3.5; small-$\mathrm{Da}$ case with Dalton forces off or in a uniform-composition region, as in T-R1).
- **T-R4 N₂ slug.** An N₂ slug into steam at $\alpha_1=\alpha_{\min}$. D1 with finite gas–gas $T$-rate keeps the separate temperatures and must stay admissible (Prop. 2.10). With large $T$-rate it converges to the reference.
- **T-R5 invariants.** Species masses, total water mass, mixture momentum and energy conserved to round-off; positivity of $\alpha$ and $m$; a non-increasing discrete entropy.

---

## 4. Finite-rate relaxation (entropy-consistent ODE)

### 4.1 Elementary processes

Total entropy per unit length: $\mathcal S(q)=\eta(q)+AS_{\rm mix}$, with $\eta=A\sum_km_ks_k$. Its gradient is given in Lemma 9.1, with the $S_{\rm mix}$ term added on the gas mass components.

**Definition 4.1.** For a pair $(k,l)$, the processes below are given per unit volume (multiply by $A$ in the $q$-equations; the $\alpha$-rows are not multiplied). Each lists its stoichiometry $N$ and affinity $X=\nabla_q\mathcal S\cdot N/A$.

| Process | Rate | Stoichiometry (phase $k$; phase $l$ opposite) | Affinity $X$ |
|---|---|---|---|
| $\mathsf P_{kl}$ pressure | $\xi$ | $\alpha_k\mathrel{+}=\xi$, $(mE)_k\mathrel{-}=\pi_{kl}\xi$ | $\dfrac{p_k-\pi_{kl}}{T_k}-\dfrac{p_l-\pi_{kl}}{T_l}$ |
| $\mathsf U_{kl}$ velocity | $f$ | $(mu)_k\mathrel{+}=f$, $(mE)_k\mathrel{+}=V_{kl}f$ | $\dfrac{V_{kl}-u_k}{T_k}-\dfrac{V_{kl}-u_l}{T_l}$ |
| $\mathsf T_{kl}$ heat | $Q$ | $(mE)_k\mathrel{+}=Q$ | $\dfrac1{T_k}-\dfrac1{T_l}$ |
| $\mathsf G_{kl}$ mass (into $k$ from $l$) | $\Gamma_{kl}$ | $m_k\mathrel{+}=\Gamma$, $(mu)_k\mathrel{+}=U_{kl}\Gamma$, $(mE)_k\mathrel{+}=(e^I_{kl}+\tfrac12U_{kl}^2)\Gamma$ | (4.4) |

$$X^G_{kl}=\frac{e^I_{kl}+\tfrac12(U_{kl}-u_k)^2-g_k}{T_k}-\frac{e^I_{kl}+\tfrac12(U_{kl}-u_l)^2-g_l}{T_l}+\sigma_k-\sigma_l,\qquad\sigma_1:=0.\qquad(4.4)$$

The affinities follow from Lemma 9.1: $\partial\mathcal S/\partial\alpha_k=Ap_k/T_k$, $\partial/\partial(Am_k)=(\tfrac12u_k^2-g_k)/T_k+\sigma_k$, $\partial/\partial(Am_ku_k)=-u_k/T_k$, $\partial/\partial(Am_kE_k)=1/T_k$.

Mass transfer is taken at fixed $\alpha$ (no volume term). This is entropy-consistent for any choice, because $X$ is computed from the actual stoichiometry. With $\alpha$-scaled rates, the relative density change of a trace receiver stays bounded (Prop. 4.5), and pressure relaxation then readjusts the volumes. Pairs: $\mathsf P,\mathsf U,\mathsf T$ for all pairs; $\mathsf G$ only for $(1,2)$ (D5: no NCG mass transfer).

**Proposition 4.2 (proved here).** Every process conserves the total water mass ($m_1+m_2$), each NCG mass, the mixture momentum, the mixture energy and $\sum\alpha_k=1$. *Checked:* `t2_relaxation.py`.

**Proposition 4.3 (proved here; entropy production).** A process with rate $J$ and affinity $X$ produces entropy $JX$ (per unit volume). In particular:
- $\pi_{kl}=a\,p_k+(1-a)p_l$ and $\xi=K^P_{kl}(p_k-p_l)$ give $K^P(p_k-p_l)^2[(1-a)/T_k+a/T_l]$.
- $V_{kl}=b\,u_k+(1-b)u_l$ and $f=K^U_{kl}(u_l-u_k)$ give $K^U(u_l-u_k)^2[(1-b)/T_k+b/T_l]$.
- $Q=K^T_{kl}(T_l-T_k)$ gives $K^T(T_l-T_k)^2/(T_kT_l)$.
- $\Gamma_{kl}=\nu_{kl}X^G_{kl}$ gives $\nu(X^G)^2$.

All of these are $\ge0$ for $K,\nu\ge0$ and $a,b\in[0,1]$. More generally, coupled fluxes $J=L(q)X$ with $L+L^{\mathsf T}\succeq0$ (Onsager form) give a non-negative total production.

*Proof.* Direct computation of $\nabla\mathcal S\cdot N$. ∎ *Checked* symbolically with a generic EOS, including the $S_{\rm mix}$ term (`t2_relaxation.py`).

**Recommended interface values.** Use "temperature-weighted" values $\phi_{kl}=(T_l\phi_k+T_k\phi_l)/(T_k+T_l)$ for $\pi$ ($\phi=p$), $V$ and $U$ ($\phi=u$), and $e^I$ ($\phi=h$). Each $\mathsf P$ and $\mathsf U$ production weight then equals $2/(T_k+T_l)$, and
$X^G_{kl}=2(h_l-h_k)/(T_k+T_l)+s_k-s_l+\tfrac12(u_k-u_l)^2(T_k-T_l)/(T_k+T_l)^2+\sigma_k-\sigma_l$,
which is symmetric and reduces to $(g_l-g_k)/T+\sigma_k-\sigma_l$ at thermal equilibrium. The choice affects only the finite-rate partition of dissipation, not the equilibria (Prop. 4.4) or the stiff limits.

**Proposition 4.4 (proved here; equilibria).** Assume all rate coefficients are positive and the pair graph of each process is connected. Then zero entropy production holds iff:
- $p_k$, $u_k$, $T_k$ are all equal, and
- $X^G_{12}=0$, i.e. $g_1(p,T)=g_2(p,T)+R_2T\ln x_2$.

*Proof.* Each production term is a non-negative quadratic form that vanishes exactly at zero driving difference. At equal $T,u$ the $e^I$ and kinetic parts of (4.4) cancel. ∎ Uniqueness of the equilibrium is not claimed: metastable branches and the EOS domain may admit several.

### 4.2 $\alpha$-scaled rates and vanishing phases

**Proposition 4.5 (proved here; the logarithmic exception in item 1 is treated only as a sketch).** Take
$K^P_{kl}=\kappa^P_{kl}\alpha_k\alpha_l$, $K^U_{kl}=\kappa^U_{kl}\alpha_k\alpha_l$, $K^T_{kl}=\kappa^T_{kl}\alpha_k\alpha_l$ and $\nu_{kl}=\kappa^G_{kl}\alpha_k\alpha_l$, with $\kappa\ge0$ bounded and continuous in the intensive state. Consider the relaxation ODE in intensive variables:
$\dot\rho_k=(\Gamma_k-\rho_kR_k)/\alpha_k$, $\dot u_k=(\mathcal M_k-u_k\Gamma_k)/m_k$, $\dot e_k=(\mathcal E_k-u_k\mathcal M_k+(\tfrac12u_k^2-e_k)\Gamma_k)/m_k$, together with $\dot\alpha_k=R_k$. Then:
1. The right-hand sides are bounded uniformly as $\alpha_k\to0$. Every exchange of phase $k$ is $O(\alpha_k)$, and dividing by $m_k=\alpha_k\rho_k$ leaves a bounded per-mass rate. The only exception is the $\ln x_j$ term of $\mathsf G$, which grows logarithmically and only in the direction of increasing $m_j$ (evaporation into dry gas).
2. $|\dot\alpha_k|\le C\alpha_k$ and $\dot m_k\ge-Cm_k$. Hence, by Grönwall, $\alpha_k(t)\ge\alpha_k(0)e^{-Ct}>0$ and $m_k>0$. The faces $\lbrace\alpha_k=0\rbrace$ are invariant.
3. The entropy production stays $\ge0$, because Prop. 4.3 is multiplied by non-negative factors.
4. A trace phase's intensive state relaxes to the carrier's at rates that do not depend on $\alpha_k$: velocity at $\kappa^U\alpha_l/\rho_k$, pressure at $\rho_kc_k^2\kappa^P\alpha_l$ (Prop. 2.10, proof of item 1), temperature at $\kappa^T\alpha_l/(\rho_kc_{v,k})$. The trace phase is *slaved*. For $n\ge3$ this does not make a trace *liquid* regular between two gases at different pressures (Prop. 2.8); that needs the lock of Def. 2.9.

*Proof.* Direct from Definition 4.1 and the conservation form, $\dot m=\Gamma$, $(mu)^\cdot=\mathcal M$, $(mE)^\cdot=\mathcal E$. ∎

*Checked:* `t2_relaxation.py` integrates the ODE with trace N₂ and with trace steam ($\alpha=10^{-10}$). Masses and volume fractions stay positive, entropy is monotone, conservation holds to $10^{-13}$, and the trace phase $p,u,T$ match the carrier to $<10^{-6}$.

**Remark (closures that vanish too slowly).** Physical correlations often scale with the interfacial area $a_i\propto\alpha_d^{2/3}$ (fixed bubble number). If a rate behaves like $\alpha_k^{\gamma}$ with $\gamma<1$, then $\dot\alpha_k\sim-\alpha_k^\gamma$ reaches $0$ in finite time, so positivity fails. Per-mass rates also blow up. Rate closures (L5b) must therefore be regularised to $O(\alpha_k)$, e.g. multiplied by $\alpha_k/(\alpha_k+\alpha_{\rm reg})$.

### 4.3 Subcharacteristic ordering

**Proposition 4.6 (proved here).** For any $n$ and any state,
$$\rho c_W^2\le\sum_k\alpha_k\rho_kc_k^2=\rho c_f^2,$$
where $\rho=\sum m_k$, $c_W$ is the Wood speed of the pressure-relaxed one-velocity model, $1/(\rho c_W^2)=\sum_k\alpha_k/(\rho_kc_k^2)$, and $c_f$ is the frozen speed of the one-velocity pressure-non-equilibrium model.

*Proof.* Cauchy–Schwarz: $(\sum\alpha_k/(\rho_kc_k^2))(\sum\alpha_k\rho_kc_k^2)\ge(\sum\alpha_k)^2=1$. ∎ *Checked:* `t2_subchar.py`.

**Remark 4.7.** $c_W$ can be far below every phase sound speed. For $\alpha=0.5$, $\rho=(740,40)$ kg/m³ and $c=(1000,470)$ m/s, $c_W\approx212$ m/s (`t2_subchar.py`). It is smaller still at intermediate $\alpha$ and lower pressure.

**Proposition 4.8 (cited).** For two-phase BN-type models, each step in the hierarchy of velocity, pressure, temperature and chemical-potential relaxation satisfies the subcharacteristic condition: the relaxed sound speed does not exceed the less relaxed one ([FL11], [Lund12]).

**Conjecture 4.9.** The $n$-phase relaxation hierarchy of §4.1 satisfies the subcharacteristic condition at every level. Supporting evidence: Prop. 4.6, Prop. 3.5, and the general principle that dissipative stiff relaxation with a convex entropy implies the subcharacteristic condition for conservation laws [CLL94]. That principle is not directly applicable to nonconservative systems.

*Numerical implication.* In strongly relaxing regions the effective signal speed is $c_{\rm eq}\ll c_f$. Upwind dissipation computed from frozen speeds is too large there by a factor of order $c_f/c_{\rm eq}$ (§8.3, R3).

---

## 5. Eigenstructure

**Lemma 5.1 (proved here; primitive form).** In the variables $W=(\alpha_2..\alpha_n,(\rho_k,u_k,p_k)_{k},A)$ the homogeneous system reads $W_t+\mathsf J\,W_s=0$, with $\alpha$-rows $\partial_t\alpha_l+u_I\partial_s\alpha_l=0$, $A$-row $0$, and for each $k$ (writing $d_k=u_k-u_I$ and $F_k=\sum_l(p_k\varepsilon_{kl}-\tilde\Pi_{kl})\partial_s\alpha_l$):
$$
\begin{aligned}
D_k\rho_k+\rho_k\partial_su_k+\frac{\rho_kd_k}{\alpha_k}\partial_s\alpha_k+\frac{\rho_ku_k}{A}\partial_sA&=0,\\
D_ku_k+\frac1{\rho_k}\partial_sp_k+\frac{F_k}{\alpha_k\rho_k}&=0,\\
D_kp_k+\rho_kc_k^2\partial_su_k+\frac{\rho_kc_k^2d_k}{\alpha_k}\partial_s\alpha_k-\frac{\Upsilon_kd_kF_k}{\alpha_k}+\frac{\rho_kc_k^2u_k}{A}\partial_sA&=0 .
\end{aligned}
$$
*Proof.* From the proof of Lemma 2.1: $D_kp_k=c_k^2D_k\rho_k+(\partial p/\partial s)_\rho D_ks_k$, with $(\partial p/\partial s)_\rho=\rho\Upsilon T$ and $m_kT_kD_ks_k=d_kF_k$. ∎ *Checked* entry-wise against $Q^{-1}JQ$ at 50 digits (`t2_eigen.py`).

The matrix $\mathsf J$ is block lower-triangular. Order the unknowns as $(A,\alpha,\text{phase }1,\dots,\text{phase }n)$. The diagonal blocks are then $0$, $u_I I_{n-1}$ and the Euler blocks $\mathsf E_k$; the phases couple only through $\partial_s\alpha$ and $\partial_sA$.

**Proposition 5.2 (proved here; eigenvalues, hyperbolicity).** The eigenvalues of $J(q)$ are
$$\lbrace0\rbrace\cup\lbrace u_I\ (\text{mult. }n-1)\rbrace\cup\lbrace u_k-c_k,\ u_k,\ u_k+c_k\rbrace_{k\in\mathcal K}.$$
$J$ is diagonalisable whenever none of the following holds:
- (R1) $u_I=u_k\pm c_k$ for a phase $k$ with $\rho_k c_k^2\,\delta\alpha_k\ne(1+\Upsilon_k)F_k(\delta\alpha)$ for some $\delta\alpha$. Under C1 this means $k\in\mathcal G$; generically it means any $k$.
- (R2) $u_k\pm c_k=0$ for some $k$.

Coincidences between the eigenvalues of different phases do not destroy diagonalisability. Neither do $u_I=u_k$ ($k\in\mathcal G$, C1) or $u_I=0$.

*Proof.* The eigenvalues follow from the triangular structure. For an eigenvalue $\lambda$ of the $\alpha$-block or $A$-block, an eigenvector exists iff each $(\mathsf E_k-\lambda)\delta W_k=-c_k(\lambda)$ is solvable. Here $c_k$ is the coupling column, i.e. the $\delta\alpha$ or $\delta A$ terms of Lemma 5.1. This is automatic if $\lambda\notin{\rm spec}\,\mathsf E_k$.

If $\lambda=u_I=u_k-c_k$, the left eigenvector of $\mathsf E_k$ for $u_k-c_k$ is $\ell=(0,-\rho_kc_k,1)$. Solvability requires $\ell\cdot c_k=0$, i.e. $(c_k/\alpha_k)[\rho_kc_k^2\delta\alpha_k-(1+\Upsilon_k)F_k]=0$. Under C1, $F_k\equiv0$ for $k\in\mathcal G$, so this fails for $\delta\alpha_k\ne0$. The case $u_I=u_k+c_k$ is symmetric. For $\lambda=0=u_k\mp c_k$, the $\delta A$ column gives $\ell\cdot c_k=\pm\rho_kc_k^2u_k/A\ne0$.

If $\lambda=u_I=u_k$, the $\delta\alpha$ entries of rows 1 and 3 carry the factor $d_k=0$, and row 2 is solvable for $\delta p_k$. If $\lambda=u_I=0$, the $\delta A$ entries of rows 1 and 3 carry $u_k$, which is zero whenever $0\in{\rm spec}\,\mathsf E_k$ through the entropy wave. ∎

*Checked* (`t2_eigen.py`, $n=2,3$, C1/C2/Cg, stiffened gas): the eigenvalues match to $10^{-48}$ relative, geometric multiplicity equals algebraic multiplicity at random states, and the case $u_2=u_1$ under C1 is non-resonant.

**Proposition 5.3 (proved here; resonance).** At (R1) or (R2), $J$ is not diagonalisable. Approaching (R1) for a gas $k$ under C1, the $u_I$-eigenvector satisfies
$$\frac{\delta\rho_k}{\delta\alpha_k}=\frac{\rho_kd_k^2}{\alpha_k(c_k^2-d_k^2)},\qquad \frac{\delta u_k}{\delta\alpha_k}=-\frac{d_kc_k^2}{\alpha_k(c_k^2-d_k^2)},\qquad \frac{\delta p_k}{\delta\alpha_k}=\frac{\rho_kd_k^2c_k^2}{\alpha_k(c_k^2-d_k^2)},$$
which blow up like $|c_k^2-d_k^2|^{-1}$. *Checked* (`t2_eigen.py`): at exact resonance the algebraic multiplicity is 3 and the geometric multiplicity is 2; the measured growth slope is $1.00$.

*Where it occurs.* Under C1, resonance requires a gas–liquid slip equal to the gas sound speed (several hundred m/s). This can occur only in choked two-phase break flow and steam-line breaks with entrained liquid. (R2) is the sonic point of nozzle flow. Both belong to T6 (critical flow). The Riemann problem at resonance can be non-unique [IT92], [GL04].

**Proposition 5.4 (proved here; linear degeneracy).** Let $u_I=\sum_{k\in S}m_ku_k/\sum_{k\in S}m_k$ for a non-empty subset $S\subseteq\mathcal K$. This covers C1 ($S=\lbrace1\rbrace$), C2 ($S=\mathcal K$) and Cg ($S=\mathcal G$). Then $\nabla_qu_I\cdot r=0$ for every $r$ in the $u_I$-eigenspace, whatever $\tilde\Pi$ is.

*Proof.* Restrict to $u_I\ne0$, so $\delta A=0$. Multiply the $\rho_k$-row of $(\mathsf J-u_I)\delta W=0$ by $\alpha_k$: $\alpha_kd_k\delta\rho_k+m_k\delta u_k+\rho_kd_k\delta\alpha_k=0$. This is $\delta(m_kd_k)=-m_k\delta u_I$. Since $\sum_{S}m_kd_k\equiv0$, summing over $S$ gives $\delta u_I\sum_Sm_k=0$. ∎

This is the $n$-phase form of the two-phase LD result of [CGHS02]. *Checked:* `t2_eigen.py`, with $|\nabla u_I\cdot r|<10^{-44}$.

**Proposition 5.5 (proved here; Riemann invariants).**
(a) *0-field, any closure.* The $4n-1$ functions $\alpha_l$ ($l\in\mathcal G$), $Am_ku_k$, $h_k+\tfrac12u_k^2$ and $s_k$ ($k\in\mathcal K$) are Riemann invariants. These are the nozzle relations.
(b) *$u_I$-field, C1, $u_I\ne0$, $d_k\ne0$.* The $3n$ functions below are Riemann invariants:
- $A$ and $u_1$;
- the mixture momentum flux relative to the interface, $\sum_k\alpha_kp_k+\sum_{k\in\mathcal G}m_k(u_k-u_1)^2$;
- for each $k\in\mathcal G$: $s_k$, $j_k:=m_k(u_k-u_1)$, and $h_k+\tfrac12(u_k-u_1)^2$.

*Proof of (b).* Rows of $(\mathsf E_k-u_I)\delta W_k=-c_k$ for $k\in\mathcal G$, where $F_k=0$:
- (i) $d\delta\rho+\rho\delta u+\rho d\delta\alpha/\alpha=0$;
- (ii) $d\delta u+\delta p/\rho=0$;
- (iii) $\rho c^2\delta u+d\delta p+\rho c^2d\delta\alpha/\alpha=0$.

Then (iii)$-c^2$(i) gives $d(\delta p-c^2\delta\rho)=0$, so $\delta s=0$. Prop. 5.4 gives $\delta j_k=0$, and (ii) gives $\delta(h+\tfrac12d^2)=\delta p/\rho+d\delta u=0$. For the liquid, $\delta u_1=0$ and $\alpha_1\delta p_1+p_1\delta\alpha_1+\sum_{\mathcal G}p_k\delta\alpha_k=0$. With $\delta(j_kd_k)=j_k\delta u_k$,
$$\delta\Big[\sum\alpha_kp_k+\sum_{\mathcal G}j_kd_k\Big]=\sum_{\mathcal G}\alpha_k(\delta p_k+\rho_kd_k\delta u_k)=0.$$
The multiplicity of $u_I$ is $n$ (the $n-1$ $\alpha$-waves plus the liquid contact). So $4n-n=3n$ invariants are expected; their independence is checked numerically. ∎

*Checked:* `t2_eigen.py`. Gradients are orthogonal to the eigenspace to $10^{-30}$, and the ranks are $3n$ and $4n-1$.

**Remark 5.6 (meaning of the nonconservative products).** $\alpha$ is a Riemann invariant of every field except the $u_I$-field, and $A$ of every field except the 0-field. So in a Riemann problem the products $M_k$ and $\alpha_kp_k\partial_sA$ act only across LD or stationary waves, where the jumps are fixed by the invariants of Prop. 5.5. Away from resonance, exact Riemann solutions are therefore path-independent ([AW04], [SWK06], [LT03]). Numerical paths (linear in $q$) violate these jump relations at $\alpha$- or $A$-discontinuities. Path-conservative schemes then converge to solutions with path-dependent, generally wrong, contact states [AK10]. The primitive linear path is analysed in §9.9.

**Remark 5.7 (implications for numerics).**
1. *Spectral radius.* Under C1 a trace liquid (gas-filled pipe) still contributes $u_1\pm c_1$ with $c_1\gg c_g$. Rusanov-type dissipation scaled by the spectral radius is then too large by $c_1/c_g$ in pure-gas regions. Use wave-wise (Roe/HLLEM-type) or $\alpha$-weighted speed estimates in the fluctuations $D^\pm$ (T1).
2. *Resonance.* Monitor $\min_k||u_k-u_I|-c_k|/c_k$ and $\min_k|u_k\pm c_k|/c_k$. Near resonance, switch to the low-order positivity-preserving fallback (D6) and flag the cell; the critical-flow treatment belongs to T6.
3. *Characteristic decompositions* must not be done in primitive variables for trace phases (Prop. 7.1).
4. *Fluctuations at $\alpha$-jumps* should be consistent with the invariants of Prop. 5.5(b), at least preserving the rest states of Prop. 6.1(b) exactly.

**Remark 5.8 (with the Dalton forces of (M5)).** Props. 5.2–5.5, 6.1 and 9.3–9.5 are proved for C1 **without** Dalton forces. With the pairwise Dalton forces of Prop. 3.6 (decision M5):
1. *Eigenvalues change.* The Dalton terms act on $\partial_sm_k$ and change the gas blocks of $\mathsf J$: at zero slip, 7 MPa, 560 K the gas speeds move from 598/483 to 729/518 m/s (Prop. 3.7; the review found 482/586 → 514/724 m/s with its parameters). Prop. 5.2 (eigenvalues), the resonance conditions (R1)–(R2), the gas invariants of Prop. 5.5(b), the monitor of Remark 5.7(2) and $\Phi(\mathsf J)$ in Prop. 9.5 must all use $\mathsf J$ *including* the Dalton terms. Hyperbolicity holds for gas–gas slip below about $2c_{g,\min}$ (Prop. 3.7), not unconditionally.
2. *Linear degeneracy of the $u_I$-field survives:* the proof of Prop. 5.4 uses only the mass rows, which the Dalton forces do not touch.
3. *Composition jumps are no longer contacts or rest states.* A gas–gas composition gradient at rest with uniform $p$ and $T$ accelerates the gases (steam $-4.5\times10^5$, N₂ $+3\times10^5$ m/s² per m⁻¹; `t2_dalton.py` §3). Props. 6.1(b), 9.3(a,b) and 9.5(a,c) therefore hold only for jumps with **uniform gas composition** $x_j$: liquid–gas $\alpha$-jumps at fixed gas composition, density jumps at fixed $x$, and area jumps.
4. *Trace gases.* The per-mass Dalton force is $O(R_jT_j|\partial_s\ln x_j|)$: bounded in $\alpha_1$ (Prop. 3.6(d)), but unbounded for steep log-gradients of a residual gas, the same caveat as Remark 7.3 for $\partial_s\ln\alpha$ (seen in `t2_traceliquid.py` §11: with residual gas $10^{-6}$ instead of $10^{-2}$ the first-order splitting test needs smaller steps).

---

## 6. The area term: steady states and well-balancing

**Proposition 6.1 (proved here).** Consider smooth steady solutions of the homogeneous system, i.e. no relaxation, gravity or wall terms.
(a) If $u_I\ne0$, then $\alpha_k$ is constant and each phase satisfies the isentropic nozzle relations: $Am_ku_k$, $h_k+\tfrac12u_k^2$ and $s_k$ are constant. Conversely, every such profile satisfies $J(q)q_s=0$.
(b) Rest states: $u_k\equiv0$ and $p_k\equiv P$, with arbitrary $\alpha_l(s)$, $\rho_k(s)$ and $A(s)$, satisfy $J(q)q_s=0$ for every entropy-neutral closure (Prop. 2.3).
(c) Under C1 with $u_1\equiv0$ and moving gases, each gas satisfies the nozzle relations with effective area $A\alpha_k$: $A\alpha_k\rho_ku_k$, $h_k+\tfrac12u_k^2$ and $s_k$ are constant. The liquid satisfies $\partial_s(\alpha_1p_1)+\sum_{\mathcal G}p_k\partial_s\alpha_k=0$.

*Proof.*
- (a) The $\alpha$-rows give $u_I\partial_s\alpha=0$. With $\partial_s\alpha=0$ the phases decouple into single-phase quasi-1D Euler.
- (b) The momentum row of phase $k$ is $A[\partial_s(\alpha_kP)-M_k]=A[P\partial_s\alpha_k-P\partial_s\alpha_k+\theta_kP\sum_l\partial_s\alpha_l]=0$, because $\sum_l\partial_s\alpha_l=0$. All other rows carry a velocity factor.
- (c) Use $M_k=p_k\partial_s\alpha_k$ in the gas momentum equation. ∎

*Checked* (`t2_wellbalanced.py`, $n=1,2,3$, C1/C2/Cg): residual $<10^{-59}$ relative.

**Remark 6.2.** Prop. 6.1(b) is Abgrall's principle that uniform pressure and velocity are preserved. A wall force that is not distributed as $\alpha_kp_k$ violates it; the negative control in `t2_wellbalanced.py` puts the whole force on the liquid. The discrete scheme must preserve (b) *exactly*, including across $\alpha$-discontinuities. Otherwise spurious pressure oscillations appear at every material interface.

**Remark 6.3 (gravity).** At rest with gravity, C1 gives $\partial_sp_k=\rho_kg_s$ for each gas, and the liquid gives $\alpha_1\partial_sp_1=m_1g_s+\sum_{\mathcal G}(p_1-p_k)\partial_s\alpha_k$. With pressure equilibrium this forces $\rho_k=\rho_1$. So there is no multiphase hydrostatic rest state: bubbles rise. The steady states with drag are drift states.

With $\alpha$-scaled drag, a trace gas in a liquid column drifts at the bounded terminal velocity $(\rho_1-\rho_k)g_s/(\kappa^U\alpha_1)$, carrying an $O(\alpha_{\min})$ mass flux. The relevant well-balancing target is therefore the single-phase-dominated hydrostatic state $\partial_sp_1=\rho_1g_s$ with slaved traces. Hydrostatic $\rho g\Delta z\sim10^5$ Pa exceeds dynamic pressure differences at low Mach (§8), so this matters.

*Option (benchmark).* Augment the state with $\partial_t\Phi=0$, $\Phi=gz(s)$, and treat $m_k\partial_s\Phi$ as a nonconservative product like $\partial_sA$. The 0-field invariants then become $h_k+\tfrac12u_k^2+\Phi$, and hydrostatic and Bernoulli states become Riemann invariants of the stationary field.

**Remark 6.4 (DG).** Within a pipe, $A(s)$ is a smooth Chebyshev function (D7), so $A$ is continuous across element faces and the 0-field enters the fluctuations only through $\alpha$ and $q$ jumps. At junctions $A$ jumps (T6). In the volume terms, $B(q)\partial_sq$ is collocated. Exact preservation of (a) is possible only with a Bernoulli-type reconstruction. Without it, the well-balancing error decays at the spectral rate of the smooth steady state. Required verification (L1): steady subsonic nozzle, error vs $N$; rest state with discontinuous $\alpha$ preserved to round-off.

---

## 7. Vanishing phases

**Proposition 7.1 (proved here, with numerical confirmation).** Fix the intensive state $(\rho_k,u_k,p_k)$ and let $\alpha_k\to0$.
(a) The eigenvalues of Prop. 5.2 do not depend on $\alpha$.
(b) In conservative variables $q$, the entries of $\partial f/\partial q$ (§9.6) and $B$ (§9.4) are bounded functions of the intensive state, the $\alpha$'s and $A$. Hence $J(q)$ stays bounded and has a limit.
(c) In conservative variables the $u_I$-eigenvector of a trace gas phase is bounded:
$\delta(Am_k)=A\rho_kc_k^2\delta\alpha_k/(c_k^2-d_k^2)$, $\delta(Am_ku_k)=A\rho_kc_k^2u_I\delta\alpha_k/(c_k^2-d_k^2)$.
In primitive variables, $\delta\rho_k$, $\delta u_k$ and $\delta p_k$ scale like $1/\alpha_k$ (Prop. 5.3).
Under C1 the $u_I$-eigenvector of a trace **liquid** has $\delta u_1=0$ and
$$\delta p_1=-\frac1{\alpha_1}\sum_{k\in\mathcal G}(p_k-p_1)\,\delta\alpha_k ,$$
bounded in conservative variables ($\alpha_1\delta p_1$ enters $\delta(A\alpha_1\rho_1e_1)$) but unbounded in $p_1$ unless the gas pressures are equal (Prop. 2.8(c)).

*Proof.* (a), (b) by inspection of §9. (c) from Prop. 5.3 and $\delta(Am)=A(\rho\delta\alpha+\alpha\delta\rho)$; the liquid part from the liquid row in the proof of Prop. 5.5(b). ∎ The trace-liquid eigenvector is checked in `t2_traceliquid.py` §2 (residual $<10^{-12}$; $|Q_wr|$ constant between $\alpha_1=10^{-4}$ and $10^{-8}$).

*Checked* (`t2_eigen.py`, $\alpha_3\in[10^{-12},10^{-2}]$): the eigenvalues are invariant, $\|J\|$ is constant, and the condition number of the conservative eigenvector matrix is constant (slope $\approx0$ in $\log$–$\log$). That conditioning, about $10^{9.4}$, comes from unscaled units; nondimensionalising (§8) removes it.

**Proposition 7.2 (proved here; admissible set).** Let
$$\mathcal A=\Big\lbrace q:\ A>0,\ \alpha_l\ge\alpha_{\min}\ (l\in\mathcal G),\ 1-\sum_{\mathcal G}\alpha_l\ge\alpha_{\min},\ U_{k0}>0,\ \varepsilon_k(q)>\alpha_k\,\phi_k\big(U_{k0}/(A\alpha_k)\big)\ \forall k\Big\rbrace,$$
with $\varepsilon_k=(U_{k2}-U_{k1}^2/(2U_{k0}))/A=\alpha_k\rho_ke_k$ the internal energy of phase $k$ per unit mixture volume. For each fixed $A$ (recall $\partial_tA=0$), this set is convex if each lower boundary $\rho e>\phi_k(\rho)$ of the EOS domain has $\phi_k$ convex. For stiffened gas, $\phi_k(\rho)=p_{\infty,k}+\rho q_k$ (affine), which is equivalent to $p_k+p_{\infty,k}>0$.

*Proof.*
- $q\mapsto\varepsilon_k-\alpha_k\phi_k(U_{k0}/(A\alpha_k))$ is concave on $\lbrace U_{k0}>0,\alpha_k>0\rbrace$ for fixed $A$.
- $-U_{k1}^2/(2U_{k0})$ is concave.
- $\alpha\phi(m/\alpha)$ is the perspective of a convex function, hence convex.
- So the superlevel set is convex; the other constraints are linear. ∎

Positivity-preserving limiting of Zhang–Shu type [ZS10] is therefore applicable to the DG nodal values (D6) for the constraints on $A$, $\alpha$ and $U_{k0}$, and for the energy constraint of every phase whose $\phi_k$ is convex.

**Remark 7.2a (IF97: the hypothesis fails; `PLAN.md` D19).** For the IF97 surrogates the boundary of the phase domain is the edge of the declared table set (T3 D10.4), and it is **not** convex in $(\rho,\rho e)$. On the claimed domains of T3 D2.5 the lower boundary of the liquid (the superheat limit $p_{lo}(T)$) is concave, with $\partial^2(\rho e)/\partial\rho^2\in[-1.7\times10^7,-5.5\times10^3]$ J m³/kg² on 285–623 K; the lower boundary of the vapour (the subcooling limit) is convex for $\rho<7.3$ kg/m³ and concave above. The liquid saturation line is concave too, so neither it nor a spinodal (none exists below 623.15 K, T3 P2.1) gives a convex $\phi_1$. The set of admissible liquid states is therefore not convex: the mean of the liquid states at 320 K and 600 K, both at 15.5 MPa, is a state at $-111$ MPa; for 560 K and 600 K it is 10.7 MPa. This is the constant-volume mixing effect of Prop. 9.5. No convex substitute boundary is used (D19). Consequences: for IF97 phases Prop. 7.2 covers $A$, $\alpha$ and $U_{k0}$ only; the energy side is checked pointwise through the EOS status at the nodes where the residual evaluates the EOS; a limiter or a low-order scheme guarantees $\rho_k>0$ and $\alpha_k>0$, not that the state stays inside the table. Where the boundary is concave, the half-plane above its tangent is a convex subset of the domain and gives a sufficient, affine certificate.
*Checked:* `t2_admissible.py`.

**Remark 7.3 (singular primitive terms; slaving requirements; corrected).** The primitive equations contain $(u_k-u_I)\partial_s\ln\alpha_k$ and $F_k/(\alpha_k\rho_k)$. For a trace phase these stay bounded only if:
- (i) $u_k-u_I\to0$: velocity slaving of trace gases to the liquid. Under C1 with liquid trace, $u_1=u_I$ holds by definition.
- (ii) $F_k/\alpha_k$ bounded. Under C1, $F_1=\sum_{\mathcal G}(p_k-p_1)\partial_s\alpha_k$. For $n=2$, $F_1=-(p_2-p_1)\partial_s\alpha_1$ and pressure slaving of the trace liquid keeps $F_1/\alpha_1=O(\partial_s\ln\alpha_1)$. **For $n\ge3$ this is false**: where $\alpha_1$ is trace and $\partial_s\alpha_2\approx-\partial_s\alpha_3=O(1)$, $F_1\approx(p_2-p_3)\partial_s\alpha_2$ and no slaving of $p_1$ removes it. Bounded forces require $|p_2-p_3|=O(\alpha_1)$, which is what the lock of Def. 2.9 enforces (Props. 2.8, 2.10).

With $\alpha$-scaled rates the slaving rates are $\alpha$-independent (Prop. 4.5 (4)), so with (ii) satisfied these products remain $O(\text{relative gradient of }\alpha)$. Steep relative gradients of residual fractions (e.g. $10^{-8}\to10^{-2}$ in one element) still produce large intensive-state sources for trace phases. With Dalton forces the same holds for residual *gases*: the per-mass force $R_jT_j\partial_s\ln x_j$ is unbounded for steep log-gradients of $x_j$ (Remark 5.8(4)). This argues for $\alpha$-transformed Newton variables (D6 benchmark) and for limiting $\partial_s\ln\alpha$ in the trace regime.

**Remark 7.4 ($\alpha_{\min}$ is a model parameter).** Residual phases carry mass $\alpha_{\min}\rho_k$ and energy, which are conserved exactly; with $\alpha$-scaled rates their intensive state is slaved. But $\alpha_{\min}$ is not only a floor for limiting:
- With $\nu=\kappa^G\alpha_1\alpha_2$, a phase can only grow exponentially from its seed, so the appearance time of a phase (flashing inception, evaporation into dry N₂) is $\propto\ln(1/\alpha_{\min})/(\kappa^G\,\cdot)$; results depend logarithmically on $\alpha_{\min}$.
- Without the lock, trace-liquid forces scale like $1/\alpha_{\min}$ and $\omega_{\rm tl}$ like $\alpha_{\min}^{-1/2}$ (Prop. 2.8). With the lock they are independent of $\alpha_{\min}$ (Prop. 2.10), and the lock stiffness scales like $1/\alpha_{\min}$.
$\alpha_{\min}$ must therefore be fixed as part of the model and reported with results, and sensitivity to it is an L4 verification item.

**Decision (`PLAN.md` D19, ADR 0019).** $\alpha_{\min}$ is a declared model input with the default $\alpha_{\min}=u^{1/3}\approx6.06\times10^{-6}$ ($u=2^{-52}$). This is the resolution floor of the fraction obtained by cancellation: $\alpha_1=1-\sum_{l\ge2}\alpha_l$ is known to the Newton step tolerance $u^{2/3}$ absolutely (D16, with the scaling of D17), hence to the residual tolerance $u^{1/3}$ relatively exactly when $\alpha_1=u^{1/3}$. Cases in which a phase appears or disappears are run at $u^{1/3}$ and at $u^{1/4}\approx1.22\times10^{-4}$ and report the change per unit $\ln\alpha_{\min}$. In $\mathcal A$ the inequalities $\alpha_k\ge\alpha_{\min}$ are the target of the limiter and a condition on initial and boundary data. The condition that makes a state inadmissible for the solver is $\alpha_k\le0$; a state with $0<\alpha_k<\alpha_{\min}$ is admissible and reported, because Prop. 4.5 makes only $\lbrace\alpha_k>0\rbrace$ invariant. Whether the rate closures must make $\lbrace\alpha_k\ge\alpha_{\min}\rbrace$ invariant is open (§11).

---

## 8. Nondimensionalisation and low-Mach scaling

### 8.1 Scales

References: length $L_r$, velocity $u_r$, density $\rho_r$, sound speed $c_r$ (liquid), $p_r=\rho_rc_r^2$, $e_r=c_r^2$, $t_r=L_r/u_r$. Parameters: $M=u_r/c_r$, $\mathrm{Fr}=u_r/\sqrt{gL_r}$, and $\mathrm{Da}_X=t_r/\tau_X$ for each relaxation process $X$. In these variables (hats dropped) the momentum and energy equations of Definition 1.5 become
$$
\begin{aligned}
&\partial_t(Amu)+\partial_s(Amu^2)+M^{-2}\big[\partial_s(A\alpha p)-AM_k-\alpha p\,\partial_sA\big]=A\big(\mathrm{Da}_U\hat{\mathcal M}+\mathrm{Fr}^{-2}m\hat g_s+\dots\big),\\
&\partial_t\big(Am(e+\tfrac12M^2u^2)\big)+\partial_s\big(A\alpha u(\rho e+\tfrac12M^2\rho u^2+p)\big)-u_IAM_k=A(\dots).
\end{aligned}
$$
Representative orders of magnitude for a large PWR are below. They are estimates for scaling only, **not** DCD data.

| Quantity | Order of magnitude |
|---|---|
| RCS pressure $p_0$ | $1.5\times10^7$ Pa |
| liquid $\rho$, $c$ | $7\times10^2$ kg/m³, $\sim10^3$ m/s |
| velocities: natural circulation / core / hot leg | $0.1$–$1$ / $\sim5$ / $\sim10$–$15$ m/s |
| liquid Mach $M_\ell$ | $10^{-4}$–$10^{-2}$ (typ. $10^{-3}$) |
| dynamic pressure $\rho u^2$ | $10^{3}$–$10^{5}$ Pa |
| hydrostatic $\rho g\Delta z$ ($\Delta z\sim10$ m) | $10^5$ Pa |
| two-phase Wood speed (Remark 4.7) | $10^1$–$10^2$ m/s, so the *mixture* Mach can be $O(10^{-1}$–$1)$ |
| gas–gas relaxation $\mathrm{Da}$ | $\gg10^3$ (near-instantaneous by design) |

### 8.2 Low-Mach structure

**Proposition 8.1 (proved here; exact identity).** For smooth solutions,
$$
\frac1A\partial_s\Big(A\sum_k\alpha_ku_k\Big)+\sum_k\frac{\alpha_kD_kp_k}{\rho_kc_k^2}=\sum_k\Big[\frac{\Gamma_k}{\rho_k}+\frac{\Upsilon_k\big(\mathcal E^{\rm tot}_k-u_k\mathcal M^{\rm tot}_k+(\tfrac12u_k^2-h_k)\Gamma_k+p_kR_k\big)}{\rho_kc_k^2}\Big]+\sum_k\frac{\Upsilon_kd_kF_k}{\rho_kc_k^2}.
$$
Here $\mathcal E^{\rm tot},\mathcal M^{\rm tot}$ include relaxation and wall terms; gravity cancels. The last sum vanishes identically under C1, and at pressure equilibrium under C2.

*Proof.* Multiply the pressure equation of Lemma 5.1, with its source terms $c^2(\Gamma-\rho R)/\alpha+\rho\Upsilon\,T\,\dot s|_{\rm src}$, where $m T\dot s|_{\rm src}=\mathcal E-u\mathcal M+(\tfrac12u^2-h)\Gamma+pR$ (Lemma 2.1), by $\alpha_k/(\rho_kc_k^2)$ and sum. Use $\sum R_k=0$ and $\sum\partial_s\alpha_k=0$. Under C1, $F_k=0$ for $k\in\mathcal G$ and $d_1=0$. Under C2, $F_k=\theta_k\sum p_l\partial_s\alpha_l=0$ when all $p_l$ are equal. ∎ *Checked* (homogeneous part and source part) by `t2_subchar.py`.

**Proposition 8.2 (formal asymptotics; sketch).** Let $M\to0$ with well-prepared data and leading-order pressure equilibrium. The §8.1 table has hydrostatic $\gg$ dynamic pressure, i.e. $\mathrm{Fr}\sim10^{-2}$–$10^{-1}$, so the relevant distinguished limit puts the hydrostatic pressure at $O(M^2\mathrm{Fr}^{-2})$ (about $10^{-3}$ of $p_r$ at $M=10^{-3}$, $\mathrm{Fr}=0.03$), above the dynamic $O(M^2)$ level. Assume $M^2\mathrm{Fr}^{-2}\ll1$ and expand $p_k=P^{(0)}+MP^{(1)}+M^2\mathrm{Fr}^{-2}P_h+M^2p^{(2)}_k$. Then:
- The $M^{-2}$ and $M^{-1}$ momentum balances give $\alpha_k\partial_sP^{(0,1)}=0$. So $P^{(0)}=P^{(1)}=P_0(t)$ is uniform on each connected component that has no open pressure boundary.
- The leading-order velocities satisfy the divergence constraint of Prop. 8.1 with $D_kp_k\to P_0'(t)$:
$$\frac1A\partial_s\Big(A\sum_k\alpha_ku_k\Big)=-\Big(\sum_k\frac{\alpha_k}{\rho_kc_k^2}\Big)P_0'(t)+(\text{phase-change and heating volume sources}).$$
- $P_0(t)$ is fixed by the global volume budget. In the RCS it is set by the pressuriser, the system's compressibility reservoir; a liquid-solid system makes $P_0$ stiff.
- The hydrostatic pressure $P_h(s,t)$ appears at $O(M^2\mathrm{Fr}^{-2})$ and satisfies the leading-order hydrostatic balance (with the drift caveat of Remark 6.3). It adds $\sum_k\alpha_ku_k\partial_sP_h/(\rho_kc_k^2)$, a relative $O(M^2\mathrm{Fr}^{-2})$ correction, to the divergence constraint; this term must be kept when $M^2\mathrm{Fr}^{-2}$ is not small (tall columns, low pressure).
- Dynamic pressures appear at $O(M^2)$, below the hydrostatic level; well-balancing (R7) must therefore be accurate to better than $\mathrm{Fr}^2$ relative to $P_h$.

This is the $n$-phase analogue of the Klainerman–Majda limit [KM82]. A rigorous proof is not attempted.

### 8.3 Requirements on the implicit solver (to T1/L1/L3)

- **R1 Scaling.** Use the nondimensional variables of §8.1. KINSOL unknown and residual scaling vectors should make Jacobian entries $O(1)$ at the $O(M^{-2})$ acoustic level. To resolve the $O(M^2)$ pressure field to relative accuracy $\epsilon$, the mass and energy residuals must be converged to $\ll\epsilon M^2$ (relative), i.e. about $10^{-8}$–$10^{-10}$ at $M=10^{-3}$. Double precision suffices: the kinetic energy is $O(M^2)$ of $E$, but the error in $e$ is relative to $E$, which gives $\delta p\sim10^{-7}$ Pa.
- **R2 Conditioning.** Acoustic CFL $=\mathrm{CFL}_u/M$. Element-block preconditioning captures intra-element acoustics. Inter-element acoustic coupling degrades Krylov convergence roughly in proportion to the acoustic CFL. Expect to need a physics-based (pressure Schur-complement) preconditioner, or limited $\Delta t$, for $M\lesssim10^{-3}$.
- **R3 Low-Mach-corrected fluctuations.** Upwind dissipation must preserve discrete states of the form $P_0(t)+O(M^2)$. Plain upwinding produces $O(M)$ pressure fluctuations ([GV99], [GM04], [D10]); preconditioned dissipation in the sense of [Tur87] scales the acoustic dissipation to the flow speed. In multiphase cells the reference Mach number should be based on the equilibrium speed $c_{\rm eq}$ (e.g. $c_W$), not the frozen liquid speed. Otherwise dissipation is excessive by $c_f/c_{\rm eq}$ (Prop. 4.6). This is a benchmark item.
- **R4 Time resolution.** Large acoustic CFL is stable in implicit space-time DG but damps acoustics. Fast transients (blowdown, acoustic times $L/c\sim10^{-2}$ s) require $\Delta t$ that resolves $L/c$.
- **R5 Stiff relaxation.** $\mathrm{Da}$ ranges over $10^0$–$10^{8}$. Relaxation lives in the same residual. Its Jacobian is pointwise (node-block-diagonal) and must be in the preconditioner exactly. The relaxation manifolds are curved, so Newton needs line search and positivity constraints (D6).
- **R6 Well-prepared initialisation.** Start with equal phase pressures and velocities consistent with Prop. 8.2. Otherwise $O(1/M)$ acoustic transients are excited.
- **R7 Hydrostatics.** Well-balanced gravity (Remark 6.3). The hydrostatic pressure is larger than the dynamic pressure differences.

---

## 9. Implementation reference

### 9.1 State vector

For $n\ge1$, $N_q=4n$ and
$$q=\big(\alpha_2,\dots,\alpha_n\ \big|\ U_1\ \big|\ \cdots\ \big|\ U_n\ \big|\ A\big),\qquad U_k=(U_{k0},U_{k1},U_{k2})=(A\alpha_k\rho_k,\ A\alpha_k\rho_ku_k,\ A\alpha_k\rho_kE_k).$$
Zero-based indices:
- $\alpha_l\mapsto l-2$ ($l=2..n$);
- $U_{kj}\mapsto(n-1)+3(k-1)+j$ ($k=1..n$, $j=0,1,2$);
- $A\mapsto4n-1$.

So $n=1$ is $(U_1,A)$ (L1, Remark 1.4), $n=2$ is $(\alpha_2,U_1,U_2,A)$ (L3), and $n=3$ is $(\alpha_2,\alpha_3,U_1,U_2,U_3,A)$.

$\alpha_1=1-\sum_{l\ge2}\alpha_l$ is derived (Prop. 1.3). *Remark:* in voided regions $\alpha_1$ is obtained by cancellation. At $\alpha_1\sim10^{-8}$ the relative error is $\sim10^{-8}$, and the induced error in the trace-liquid pressure, $\rho c^2\cdot10^{-8}$, is irrelevant because the trace state is slaved.

### 9.2 Maps

- Conservative → primitive: $\alpha_1=1-\sum\alpha_l$; $m_k=U_{k0}/A$; $\rho_k=m_k/\alpha_k$; $u_k=U_{k1}/U_{k0}$; $e_k=U_{k2}/U_{k0}-\tfrac12u_k^2$; $(p_k,T_k,c_k,p_{\rho,k},p_{e,k})=\mathrm{EOS}_k(\rho_k,e_k)$, i.e. $s(\rho,e)$ in variant A, or variant B with an inner Newton solve for $T$ (T3).
- Primitive → conservative: the reverse, with $e_k=e_k(\rho_k,p_k)$ or $e_k(\rho_k,T_k)$ from the EOS.

### 9.3 Flux

$$f(q)=\Big(0,\dots,0\ \Big|\ \big(U_{k1},\ \tfrac{U_{k1}^2}{U_{k0}}+A\alpha_kp_k,\ \tfrac{U_{k1}}{U_{k0}}(U_{k2}+A\alpha_kp_k)\big)_{k=1..n}\ \Big|\ 0\Big).$$

### 9.4 Nonconservative matrix

$B(q)\,\partial_sq$ has components:
$$\big(u_I\partial_s\alpha_l\big)_{l\in\mathcal G};\quad \Big(0,\ -A\sum_{l\in\mathcal G}\tilde\Pi_{kl}\partial_s\alpha_l-\alpha_kp_k\partial_sA,\ -u_IA\sum_{l\in\mathcal G}\tilde\Pi_{kl}\partial_s\alpha_l\Big)_{k};\quad 0.$$
Non-zero entries of $B$:
- $B[\alpha_l,\alpha_l]=u_I$;
- $B[U_{k1},\alpha_l]=-A\tilde\Pi_{kl}$;
- $B[U_{k2},\alpha_l]=-u_IA\tilde\Pi_{kl}$;
- $B[U_{k1},A]=-\alpha_kp_k$.

Here $\tilde\Pi_{kl}=p_k(\delta_{kl}-\delta_{k1})-\theta_k(p_l-p_1)$.
- **C1 (baseline):** $u_I=u_1$; $\tilde\Pi_{kl}=p_k\delta_{kl}$ ($k\in\mathcal G$); $\tilde\Pi_{1l}=-p_l$.
- **C2:** $u_I=\sum m_ku_k/\sum m_k$; $\theta_k=m_kT_k/\sum m_lT_l$.

### 9.5 Sources

$S(q)$ is built from the processes of Definition 4.1 for every pair. The rates are $\xi_{kl}=\kappa^P_{kl}\alpha_k\alpha_l(p_k-p_l)$, $f_{kl}=\kappa^U_{kl}\alpha_k\alpha_l(u_l-u_k)$, $Q_{kl}=\kappa^T_{kl}\alpha_k\alpha_l(T_l-T_k)$, $\Gamma_{12}=\kappa^G\alpha_1\alpha_2X^G_{12}$. Interface values are the T-weighted ones of §4.1. Then:
- $\alpha_l$-row: $\sum_{k\ne l}\xi_{lk}$;
- $U_{k0}$: $A\,\Gamma_k$;
- $U_{k1}$: $A\big(\sum_lf_{kl}+\sum_l\Gamma_{kl}U_{kl}+m_kg_s+\tau^w_k\big)$;
- $U_{k2}$: $A\big(-\sum_l\pi_{kl}\xi_{kl}+\sum_lf_{kl}V_{kl}+\sum_lQ_{kl}+\sum_l\Gamma_{kl}(e^I_{kl}+\tfrac12U_{kl}^2)+m_ku_kg_s+q^w_k\big)$;
- $A$-row: $0$.

All sums run over $l\ne k$, with antisymmetric $\xi,f,Q,\Gamma$. $X^G_{12}$ is (4.4) including $\sigma_2=-R_2\ln x_2$. Constant $\kappa$ serves for verification; correlations (L5b) must be $O(\alpha_k)$ as $\alpha_k\to0$ (§4.2). Gas–gas $\kappa$ must be large, and no $\mathsf G$ process acts on NCG.

### 9.6 Flux Jacobian (phase block)

With $\Upsilon=p_e/\rho$, $H=E+p/\rho$ and $\varepsilon_{kl}$ as in §0 (phase index dropped inside the matrix):
$$
\frac{\partial f_{U_k}}{\partial U_k}=\begin{pmatrix}0&1&0\\ p_\rho+\Upsilon(\tfrac12u^2-e)-u^2&(2-\Upsilon)u&\Upsilon\\ u\big(p_\rho+\Upsilon(\tfrac12u^2-e)-H\big)&H-\Upsilon u^2&(1+\Upsilon)u\end{pmatrix},
$$
$$
\frac{\partial f_{U_k}}{\partial\alpha_l}=A(p_k-\rho_kp_{\rho,k})\,\varepsilon_{kl}\,(0,1,u_k)^{\mathsf T},\qquad
\frac{\partial f_{U_k}}{\partial A}=\alpha_k(p_k-\rho_kp_{\rho,k})(0,1,u_k)^{\mathsf T}.
$$
For the Newton Jacobian of the collocated $B(q)\partial_sq$ (T1) one also needs
- $\partial p_k/\partial U_k=\big(p_\rho+\Upsilon(\tfrac12u^2-e),\ -\Upsilon u,\ \Upsilon\big)/(A\alpha_k)$;
- $\partial p_k/\partial\alpha_k=-\rho_kp_{\rho,k}/\alpha_k$;
- $\partial p_k/\partial A=-\rho_kp_{\rho,k}/A$;
- for C2, the derivatives of $T_k$.

Note the $1/\alpha_k$ factors: in the Newton Jacobian, terms like $\partial(\tilde\Pi\partial_s\alpha)/\partial U_k$ scale as $\partial_s\alpha/\alpha_k$ for trace phases (Remark 7.3). *Checked:* the full $J=\partial f/\partial q+B$ is verified through Lemma 5.1 and Prop. 5.2 (`t2_eigen.py`).

### 9.7 Entropy gradient

**Lemma 9.1 (proved here).** For $\eta=A\sum_km_ks_k$:
- $\partial\eta/\partial\alpha_l=A(p_l/T_l-p_1/T_1)$;
- $\partial\eta/\partial U_{k0}=(\tfrac12u_k^2-g_k)/T_k$;
- $\partial\eta/\partial U_{k1}=-u_k/T_k$;
- $\partial\eta/\partial U_{k2}=1/T_k$;
- $\partial\eta/\partial A=\sum_k\alpha_kp_k/T_k$.

$S_{\rm mix}$ adds $\sigma_j$ to $\partial/\partial U_{j0}$ for $j\in\mathcal G$. *Proof.* $ds=de/T-p\,d\rho/(\rho^2T)$ and the chain rule. ∎ *Checked* (generic EOS) by `t2_entropy.py`.

The entropy flux is $F_\eta=A\sum_km_ks_ku_k$, and $\eta'(q)J(q)=F_\eta'(q)$ (Lemma 2.1).

*Remark.* $-\eta$ is convex but not strictly convex, because of the perspective scaling in $(\alpha_k,U_k)$. Its role is admissibility and discrete entropy checks, not symmetrisation.

### 9.8 Admissible set

Two levels (`PLAN.md` D19, ADR 0019).

- **Inadmissible** (the residual returns `CallbackStatus::inadmissible`), exactly when: $A\le0$; some $\alpha_k\le0$ or $U_{k0}\le0$; a value is not finite; the EOS of some phase returns `invalid` (outside its declared set, $T_k\le0$, or $c_k^2\le0$; stiffened gas: $p_k+p_{\infty,k}\le0$); or $c_k^2\le0$. There is no condition on the sign of $p_k$ or $e_k$.
- **Reported, not rejected:** EOS status `extended`; $0<\alpha_k<\alpha_{\min}$; loss of thermodynamic stability at an `in_table` state (T3 §10.4).

$\mathcal A$ of Prop. 7.2 is the set used by the limiter and for initial and boundary data. Its energy constraint is available only for phases with convex $\phi_k$ (ideal gas $\phi=0$, stiffened gas $\phi=p_\infty+\rho q$); for IF97 phases see Remark 7.2a.

### 9.9 Path for the fluctuations (primitive linear path)

*Design under consideration (lead).* The DLM path [DLM95] for the fluctuations $D^\pm$ is linear in the primitive variables $w=(\alpha_l,\rho_k,u_k,p_k,A)$:
$$\Psi(\tau)=q\big(w_L+\tau(w_R-w_L)\big),\qquad D^-+D^+=f(q_R)-f(q_L)+\int_0^1B(\Psi)\,\Psi'\,d\tau .$$
The flux difference does not depend on the path. Because $B$ has non-zero columns only for $\alpha_l$ and $A$ (§9.4), the nonconservative part is
$$\int_0^1B(\Psi)\Psi'\,d\tau=\sum_{l\in\mathcal G}\Delta\alpha_l\int_0^1B_{\cdot,\alpha_l}(w(\tau))\,d\tau+\Delta A\int_0^1B_{\cdot,A}(w(\tau))\,d\tau,$$
and only the entries of $B$ appear: $u_I$, $A\tilde\Pi_{kl}$, $u_IA\tilde\Pi_{kl}$ and $\alpha_kp_k$.

**Proposition 9.2 (proved here; polynomial structure).**
(a) Under **C1**, the entries of $B$ are $u_1$, $Ap_l$, $u_1Ap_l$ and $\alpha_kp_k$. These are polynomials in $w$ that contain **no EOS evaluation**. Along the primitive linear path, the integrand is therefore a polynomial in $\tau$ of degree $\le3$; the cubic term $u_1Ap_l$ appears only in the energy rows. If $A_L=A_R$ the degree is $\le2$. Within a pipe, $A$ is continuous at element faces (Remark 6.4), so faces have degree $\le2$. At junctions, degree 3 occurs. The integral is evaluated **in closed form**: its coefficients are known from the end states, so $\int_0^1$ is a fixed linear combination of them; equivalently, 3-point Clenshaw–Curtis (Chebyshev–Gauss–Lobatto nodes $\tau=0,\tfrac12,1$, i.e. Simpson) is exact for cubics. No other node set is needed (D15). Because the EOS is never evaluated along the path, non-admissible intermediate states (e.g. in metastable or spinodal regions of the IF97 surrogates) cannot be produced by the path integral.
(b) Under **C2**, or any closure of Prop. 2.3 with $\beta$ not a unit vector, the entries contain $\theta_k=\beta_kT_k/\sum\beta_mT_m$. These need $T_k(\rho_k,p_k)$ from the EOS and are not polynomial in $w$: rational already for stiffened gas, non-rational for IF97. The mass-weighted $u_I$ of C2 is rational as well. **So the entropy requirement forces a non-polynomial closure whenever $u_I$ is not the velocity of a single phase.** With $u_I=u_c$, the unique entropy-neutral closure ($\theta=e_c$) is polynomial. The interfacial work velocity is $V_{kl}\equiv u_I$ (Remark 2.5), which is linear under C1.
(c) The relaxation interface values of §4 ($\pi_{kl}$, $V_{kl}$, $e^I_{kl}$) are source terms evaluated pointwise. They do not enter the path integral, so their non-polynomial temperature weights are irrelevant here.

*Checked:* `t2_paths.py` (symbolic, random end states, $n=2,3$). C1 gives degree $\le3$, or $\le2$ for $A_L=A_R$; C2 is not polynomial.

*Scope for #29.* Only the **face** integral is exactly polynomial. The degree is 3 at area jumps (junctions), so "$\le2$" holds only for $A_L=A_R$. The collocated **volume** term $B(q)\partial_sq$ is polynomial in the DG unknowns only if the unknowns are the primitive variables $w$; with conservative unknowns, $B(q)$ contains $p_k(q)$ from the EOS and $\partial_sq$ is not a primitive gradient, so it is not polynomial. T1 must state which unknowns are used. The Dalton forces (§3.5) add a face term that is not polynomial but has a closed form (polynomial division plus one logarithm, with the gas-density part of the path linear in $x_j$ and $N$); inside elements they are one more collocated product at padded CGL nodes with $\Pi_N$.

**Proposition 9.3 (proved here; exact jump relations).** Take C1 and the primitive linear path. The generalised Rankine–Hugoniot relation $\sigma\Delta q=\Delta f+\int B(\Psi)\Psi'$ is satisfied *exactly* by the true discontinuities in the following cases:
(a) rest states, Prop. 6.1(b): $u\equiv0$, uniform $p$, arbitrary jumps of $\alpha$, $\rho_k$ and **$A$**;
(b) moving contacts with uniform $u$ and $p$, $\sigma=u$;
(b′) $u_I$-contacts without gas–liquid slip ($u_k=u_1$), including gas–liquid **pressure disequilibrium**. The gas pressures are invariant across such a contact, and the liquid pressure jumps according to the mixture-momentum invariant of Prop. 5.5. For $n\ge3$ with a trace liquid such a contact is admissible only at gas–gas pressure equilibrium (Prop. 2.8(c)); with the lock (Def. 2.9) the imbalance is $O(\alpha_1)$ and the liquid jump is bounded (Prop. 2.10(7)).

*Proof.* The mass rows reduce to $\sigma\Delta m_k=\Delta(m_ku_k)$, which holds for $u_k\equiv\sigma$. In the momentum and energy rows, the integrand involves only $u_1$, $A$ and the gas pressures $p_l$. These are constant across the discontinuity in each case; $A$ is constant in (b) and (b′), and $u=0$ in (a). Hence
$\int Ap_l\,d\alpha_l=p_l\int A\,d\alpha_l$, $\int\alpha_kp\,dA=p\int\alpha_k\,dA$, and $\int(A\,d\alpha_k+\alpha_k\,dA)=\Delta(A\alpha_k)$ along *any* path that is linear in $(\alpha,A)$. Each row then reduces to the exact jump relation: Prop. 6.1(b) for (a), and Prop. 5.5 (uniform $u$, $\Sigma\alpha_kp_k$ invariant, $p_l$ invariant for $l\in\mathcal G$) for (b) and (b′). ∎

*Comparison with the conservative linear path*, $\Psi=q_L+\tau\Delta q$. Along it the phase pressures are not constant unless (i) $A_L=A_R$ and (ii) the EOS has isobars that are linear cones in $(\alpha_k,m_k,\alpha_k\rho_ke_k)$. Stiffened gas and Noble–Abel stiffened gas have this property; IF97 and general Mie–Grüneisen forms do not. The conservative path therefore violates (a) whenever $A$ jumps, and violates (b) and (b′) for general EOS. This is the classical mechanism of spurious pressure oscillations at material interfaces.

*Scope with Dalton forces (M5).* (a) and (b) require uniform gas composition (Remark 5.8(3)); (b′) likewise.

*Checked:* `t2_paths.py`, with residuals $<10^{-49}$ for the primitive path. For the conservative path the relative defect is $0.87$ at an $A$-jump and about $3\times10^{-5}$ at contacts with a non-cone test EOS.

**Proposition 9.4 (proved here, with numerical confirmation; contacts with slip).** At a $u_I$-contact with gas–liquid slip ($d_k\ne0$), the true jump is fixed by the Riemann invariants of Prop. 5.5(b). In the momentum and energy rows of gas $k$, the exact relation contains $\int p_k\,d\alpha_k$ taken along the integral curve, where $p_k$ is a non-linear function of $\alpha_k$ (isentropic, with $j_k$ and $h_k+\tfrac12d_k^2$ fixed). The primitive path replaces this by the trapezoidal value $\tfrac12(p_{kL}+p_{kR})\Delta\alpha_k$. The jump-relation defect is therefore $-\tfrac1{12}\,\frac{d^2p_k}{d\alpha_k^2}\Big|_{\rm curve}(\Delta\alpha_k)^3+O(\Delta^4)$, and it vanishes as $d_k\to0$ (Prop. 9.3(b′)).

*Checked:* `t2_paths.py`, $n=2$, exact contact states. The absolute defect is $O(\Delta\alpha^3)$ (relative slope $1.98$). The conservative path has the same order with a constant about 5 times smaller for this stiffened-gas example, so it is **not** better on slip contacts.

**Comparison with Riemann-invariant paths.** A path through the integral curve of the $u_I$-field (and of the 0-field for $A$) satisfies the jump relations exactly for every contact and every area jump. That is the choice of exact or approximate Riemann solvers built on Prop. 5.5 ([AW04], [SWK06], [LT03], [KT05]). Its costs:
- it is defined only between states connected by that wave, so for general face states a composite path is needed;
- it requires solving the nonlinear invariant relations with EOS evaluations;
- it is not quadrature-free.
The primitive linear path is exact on the physically most important contacts (Prop. 9.3) and $O(\Delta^3)$ elsewhere. It is a reasonable default.

**Remark 9.5 (general caveat).** Even with a well-chosen path, path-conservative schemes converge to weak solutions whose jump relations also depend on the scheme's numerical viscosity, not only on the path. The resulting *convergence error* is $O(1)$ for discontinuities on which the nonconservative products act ([CLMP08], [AK10]).

In the BN system the products act only across the LD $u_I$-field and the stationary 0-field (Remark 5.6). For a GNL field, $\alpha$ and $A$ are constant. The worst case analysed in [CLMP08], a nonconservative product inside a shock, therefore does not occur in isolation. It does occur transiently when a shock crosses an $\alpha$-discontinuity or an area jump, and at resonance (Prop. 5.3), where waves coincide. Whether the convergence error is negligible for numerically smeared contacts with slip has not been proved here. It must be **measured** in L3:
- contact Riemann problems with slip and large $\Delta\alpha$, with mesh refinement of the intermediate states compared with the exact Riemann-invariant solution;
- shock–contact interaction tests.

**Proposition 9.5 (proved here, with numerical confirmation; the dissipative part).** Write
$$D^\pm=\tfrac12\Big[\Delta f+\int_0^1B(\Psi)\Psi'\,d\tau\Big]\pm\tfrac12\,\partial_wq(\bar w)\,\Phi\big(\mathsf J(\bar w)\big)\,\Delta w,\qquad \bar w=\tfrac12(w_L+w_R),$$
with $\mathsf J$ the primitive matrix of Lemma 5.1 and $\Phi$ a matrix function with $\Phi(0)=0$: $|\mathsf J|$ (Roe-type), an HLLEM-type form, or an even polynomial without constant term, e.g. $\Phi(\mathsf J)=\mathsf J^2/s$ (no eigen-decomposition and no EOS call beyond $\bar w$). Without Dalton forces $|\mathsf J|$ can use the analytic spectrum of Prop. 5.2; once the Dalton terms are in $\mathsf J$ (Remark 5.8) the gas eigenvalues are no longer explicit and $|\mathsf J|$ needs a numerical eigen-decomposition, while $\mathsf J^2/s$ still does not (only a bound $s$ on the spectral radius). Statements (a), (c), (d) below assume uniform gas composition when Dalton forces are on (Remark 5.8(3)). Then, with C1 and the primitive linear path:
(a) *Rest states* (Prop. 6.1(b)) with arbitrary jumps of $\alpha$, $\rho_k$ and $A$ are preserved exactly, **for any EOS**: $\mathsf J(\bar w)\Delta w=0$ (every entry acting on these jumps carries $u$, $d_k$ or $F_k=0$), so the dissipation vanishes, and the centred part vanishes by Prop. 9.3(a).
(b) The $A$-row of $\Phi(\mathsf J)$ is zero, because that of $\mathsf J$ is: **$A$ is never diffused.**
(c) *Moving contacts with uniform $u,p$:* $\Delta w$ is an eigenvector, $\mathsf J(\bar w)\Delta w=u\Delta w$, so the dissipation is $\tfrac12\Phi(u)\partial_wq(\bar w)\Delta w$. Mass and momentum rows are exact. $\alpha$-only contacts are preserved for any EOS. Density (or temperature) contacts are preserved only if $\rho e$ is affine in $\rho$ along isobars (cone EOS: stiffened gas, NASG). Otherwise **no** conservative update can preserve them, even exact upwinding: the first downstream cell receives the convex combination $(1-\nu)q_R+\nu q_L$, and
$$\delta p=\tfrac12\,\nu(1-\nu)\Big(\frac{\partial^2(\rho e)}{\partial\rho^2}\Big)_p\Big(\frac{\partial p}{\partial(\rho e)}\Big)_\rho(\Delta\rho)^2+O(\Delta\rho^3),$$
which for $p=(\gamma-1)\rho e+K\rho^2-b$ is $-K\nu(1-\nu)(\Delta\rho)^2$.
(d) *Zero-slip $u_I$-contacts with gas–liquid pressure disequilibrium* (Prop. 9.3(b′)): with stiffened gas, $u$, the gas pressures and $\sum_k\alpha_kp_k$ are preserved exactly.
(e) *Rusanov* ($\Phi\equiv s_{\max}$ acting on $\Delta q$) fails (a) for every EOS: it smears the stationary contact and, with an $A$-jump, changes $p$ even for stiffened gas. It also diffuses $A$ unless masked, and its density-contact error is orders of magnitude larger than (c).

*Proof.* (a), (b) from Lemma 5.1 and $\Phi(\mathsf J)=p(\mathsf J)$ with an interpolating polynomial $p(0)=0$ on the spectrum (diagonalisable, Prop. 5.2). (c) The centred part equals $u\Delta q$ (Prop. 9.3(b)); with $\Phi=|\cdot|$ the update is exact upwinding, and for $g(\rho)=\rho e(\rho,p)$, $(1-\nu)g_R+\nu g_L-g((1-\nu)\rho_R+\nu\rho_L)=\tfrac12\nu(1-\nu)g''\Delta\rho^2+O(\Delta\rho^3)$. (d) For stiffened gas, $\alpha_1\rho_1e_1$ is affine in $(\alpha_1,\alpha_1p_1)$ and the invariants are affine in $q$. ∎

*Checked* (`t2_scheme.py`; one explicit step on $[L,L,R,R]$, $n=2,3$, stiffened gas, NASG and the non-cone test EOS `mgp`):
- (a) $|\mathsf J|$ and $\mathsf J^2/s$ leave $q$ unchanged to $10^{-13}$; Rusanov changes $p$ by a factor of order 1–10.
- (b) zero $A$-row; Rusanov's $A$-row is $10^3$.
- (c) the `mgp` density-contact error equals $-K\nu(1-\nu)\Delta\rho^2$ to $10^{-12}$: $-2\times10^7$ Pa for water with $\Delta\rho=200$ kg/m³, $\nu=0.5$. Rusanov gives $1.9\times10^{11}$ Pa.
- (d) invariants to $10^{-12}$.

*Low-Mach scaling and stability.* $\Phi$ acts on the acoustic eigenvalues $u_k\pm c_k$, so the low-Mach correction of R3 is applied inside $\Phi$: scale the acoustic part, e.g. replace $|u\pm c|$ by a Mach-weighted value in the velocity-jump dissipation ([Tur87], [D10], [R11]; the specific form is a T1 benchmark). $\Phi(x)=x^2/s$ satisfies $\Phi\ge x^2\Delta t/\Delta x$ for $s\Delta t/\Delta x\le1$, the Lax–Wendroff bound, so it is $L^2$-stable for linear advection, but not monotone at slow waves.

**Recommendation.** Adopt the primitive linear path with closure C1 and the dissipation of Prop. 9.5 with $\Phi(0)=0$ ($|\mathsf J|$ or HLLEM-type; $\mathsf J^2/s$ as the cheap variant), low-Mach-scaled, with no diffusion of $A$. Then the face integral is exact and EOS-free (Prop. 9.2), and rest states (any EOS), $\alpha$-contacts (any EOS) and zero-slip contacts are preserved exactly; density contacts are exact only for cone EOS, and with IF97 surrogates the error of Prop. 9.5(c) must be measured in L3 (or a non-conservative energy treatment accepted, a D2-level decision). Its size, from an independent IF97 check (region 1, exact conservative mixing solved for $p$): at 15.5 MPa, a 290 → 325 °C front ($\Delta\rho=79.7$ kg/m³) with $\nu=0.5$ gives $-3.66$ MPa exactly against $-3.74$ MPa from the formula; 290 → 295 °C gives $-62.5$ kPa for both. So the hot/cold-leg front error is MPa-sized for an under-resolved front and scales as $\Delta\rho^2$. The jump-relation defect at slip contacts is $O(\Delta\alpha^3)$ only in the sense of local consistency: at a genuine contact $\Delta\alpha=O(1)$ and the defect is $O(1)$ (Prop. 9.4, Remark 9.5). Quantify the convergence error of Remark 9.5 in L3.

### 9.10 Corrections to `PLAN.md` §2 (and D5)

| # | PLAN.md says | Correction | Reason |
|---|---|---|---|
| P1 | $\partial_t\alpha_k+u_I\partial_s\alpha_k=\mathcal R^\alpha_k$ for all $k$ | Only $n-1$ independent equations; carry $\alpha_2..\alpha_n$, $\alpha_1=1-\sum$ | Prop. 1.3, §9.1 |
| P2 | Energy term $-A\sum_lP_{kl}V_{kl}\partial_s\alpha_l$ | $V_{kl}\equiv u_I$: energy term $=-u_IA\sum_{l\in\mathcal G}\tilde\Pi_{kl}\partial_s\alpha_l$ | Remark 2.5 |
| P3 | $\sum_lP_{kl}\partial_s\alpha_l$ over all $l$ | Write over $l\in\mathcal G$ with $\tilde\Pi$; $\tilde\Pi$ is not free: fixed by $u_I$ (Prop. 2.3) | Prop. 2.2, 2.3 |
| P4 | "Closures $P_{kl},V_{kl}$ benchmarked against the entropy inequality" | The choice is only $u_I$ (C1 baseline, C2 alternative); both entropy-neutral by construction; benchmark C1 vs C2 on accuracy and robustness | §2.6 |
| P5 | $\alpha_kp_k\partial_sA$ | **Confirmed**: unique entropy-neutral wall term within the family $\alpha^w_kp_k\partial_sA$ without wall work; a real $\alpha^w_k\ne\alpha_k$ must be modelled as an interfacial force | Prop. 1.2 |
| P6 | Sources $\mathcal R^\alpha_k,\Gamma_k,\mathcal M_k,\mathcal E_k$ unspecified | Onsager form of Definition 4.1 with interface values $\pi,V,U,e^I$ and $\alpha$-scaled rates; mass transfer carries momentum and energy | §4, §9.5 |
| P7 | D5 Gibbs relaxation | With NCG: entropy includes $S_{\rm mix}$; water–steam affinity includes $R_2\ln x_2$ (partial-pressure saturation) | Prop. 3.3 |
| P8 | D5 "gas–gas pairs near-instantaneous" | Must include $p$, $u$ **and** $T$ | Prop. 3.5 |
| P9 | $\tau^w_k$, $q^w_k$ | Constraint $u_k\tau^w_k\le0$; no friction work in energy (PLAN is consistent) | Lemma 2.1 |
| P10 | "Low-Mach-corrected fluctuations" | Reference Mach from equilibrium speed in multiphase cells | §8.3 R3 |
| P11 | $D^-+D^+=\int_0^1A(\psi)\psi'ds$, path unspecified | Path linear in primitive $w=(\alpha_l,\rho_k,u_k,p_k,A)$. With C1 the face integral is an exact, EOS-free polynomial of degree $\le3$ ($\le2$ only without area jump), evaluated in closed form (equivalently 3-point Clenshaw–Curtis); the Dalton face term in closed form with one logarithm (§3.5). Dissipation $\tfrac12\partial_wq(\bar w)\Phi(\mathsf J(\bar w))\Delta w$, $\Phi(0)=0$, low-Mach-scaled, no $A$ diffusion: exact for rest states and $\alpha$-contacts (any EOS) and zero-slip contacts; density contacts exact only for cone EOS | §9.9, Prop. 9.5 |
| P12 | L4 with NCG as BN phases | Mandatory trace-liquid lock (gas–gas $p,u$ relaxation at rate $\omega(\alpha_1)/\tau_\star$) with design rule (M4); $\alpha_{\min}$ is a reported model parameter | §2.7, Remark 7.4 |
| P13 | D5 entropy with NCG | $S_{\rm mix}$ **and** pairwise gas–gas Dalton forces (M5, no liquid reaction) for a PDE entropy inequality; Maxwell–Stefan gas–gas drag with capped $\mathcal D$ as the velocity part of (M1); monitor gas–gas slip for hyperbolicity | §3.4, §3.5 |
| P14 | L4 verification | Comparison tests T-R1–T-R5 against the reduced liquid / gas-mixture model (reference only, not a production layer) | §3.6 |

---

## 10. Verification scripts

Setup: `python3 -m venv /tmp/t2venv && /tmp/t2venv/bin/pip install sympy mpmath numpy`. Run: `cd docs/theory/checks && /tmp/t2venv/bin/python t2_all.py`. Each script prints PASS/FAIL per claim and exits nonzero on failure. Negative controls are deliberately wrong variants that must fail the property.

| Script | Claims | Method | Result |
|---|---|---|---|
| `t2_model.py` | — | shared symbolic model (§9 conventions) | — |
| `t2_entropy.py` | Prop. 1.2, Remark 1.4, Lemma 2.1, Prop. 2.2, Prop. 2.3, Lemma 9.1 | SymPy, generic EOS $S_k(\rho,e)$, $n=1,2,3$; uniqueness by linear solve, $n\le4$; negative controls `BAD_pliq`, `BAD_SA`, wall `pI`/`liquid` | 26/26 |
| `t2_eigen.py` | Lemma 5.1, Props. 5.2–5.5, 7.1 | mpmath (50 digits), stiffened gas, $n=2,3$, C1/C2/Cg | 91/91 |
| `t2_wellbalanced.py` | Prop. 6.1, Remark 6.2 | mpmath, $n=1,2,3$ | 25/25 |
| `t2_relaxation.py` | Props. 3.3, 3.4, 4.2, 4.3, 4.5 | SymPy generic EOS ($n=3$); NumPy RK4 relaxation ODE (water/steam/N₂, trace phases) | 36/36 |
| `t2_subchar.py` | Props. 3.5, 4.6, 8.1, Remark 4.7 | random sampling; SymPy | 8/8 |
| `t2_paths.py` | Props. 9.2–9.4 | SymPy (polynomial degree); mpmath jump relations for primitive vs conservative paths, stiffened gas, NASG and a non-cone test EOS | 27/27 |
| `t2_traceliquid.py` | Props. 2.7, 2.8, 2.10, 7.1(c); §2.7 options | review probe; symbolic fixed-carrier theorem; fixed-carrier regime table; LD loss of a C1/C2 blend (mpmath); C2 path-quadrature cost (measured Gauss–Legendre counts); frozen-gradient spectrum with and without lock, lock-only scan, damping ratios, pressure dependence, floor of $\omega$; N₂-slug front with explicit step + implicit relaxation, without and with pairwise Dalton forces (NumPy) | 50/50 |
| `t2_scheme.py` | Prop. 9.5 | first-order path-conservative step, $\Phi=|\mathsf J|$, $\mathsf J^2/s$, Rusanov; stiffened gas, NASG, non-cone EOS | 35/35 |
| `t2_dalton.py` | Props. 3.4(c), 3.6, 3.7; Remark 5.8; §3.5 face term | two-gradient counterexample; Maxwell–Stefan relation; entropy identity for the pairwise Dalton forces, $n=3,4$ (complex step); trace-liquid probe with $T_2\ne T_3$; $n=4$ single-carrier control; EOS-freeness of $b=1$; eigenvalues (equilibrium scans, 4000 random states, three forms); closed-form face integral vs 40-digit quadrature | 37/37 |
| `t2_admissible.py` | Remark 7.2a; D19 | IF97 source equations on the claimed domains of T3 D2.5 (helpers of `t3_common.py`, needs `iapws`; not in `t2_all.py`): $p<0$ and $e<0$ states, curvature of the domain boundaries from Chebyshev interpolants, means of liquid states, $\alpha_{\min}$ numbers | 11/11 |
| `t2_fv.py` | — | shared first-order scheme (C1 face integral; Dalton face term by reference quadrature when present) and implicit relaxation (linearly implicit velocity step, Newton in $\ln\alpha_1$), lock with smooth floor, Maxwell–Stefan gas–gas drag | — |

Not checked by script: Remark 9.5, Prop. 1.3, Prop. 3.2 (formal), Prop. 7.2, Prop. 8.2 (formal), Remarks 6.3 and 7.4.

---

## 11. Open questions and risks

1. **Decided** (user, via the lead): D1 is the only production model for L4, with the trace-liquid lock; the reduced model is the verification reference (§3.4, §3.6).
2. **Decision: closure** C1 baseline / C2 benchmark and fallback candidate (§2.6, §2.7).
3. **Decided** (user): Dalton forces included (M5), in the pairwise gas–gas form of Prop. 3.6 (no liquid reaction). Costs: a closed-form face term with one logarithm (§3.5), a numerical eigen-decomposition for $|\mathsf J|$, composition jumps that are no longer contacts (Remark 5.8), and hyperbolicity only for gas–gas slip below about $2c_{g,\min}$ (Prop. 3.7), kept by the velocity rule of (M1). A proof of hyperbolicity near equilibrium and the subcharacteristic ordering with Dalton forces are open.
4. Lock parameters $(\alpha_\star,\tau_\star)$ and $\alpha_{\min}$: sensitivity study in L4 (Remark 7.4, (M4)).
5. Rigorous stiff limits (Prop. 3.2, Conjecture 4.9) are open.
6. Path and dissipation: the convergence error at contacts with slip and in shock–contact interaction (Remark 9.5) and the density-contact error with IF97 surrogates (Prop. 9.5(c)) are L3 benchmarks.
7. Resonance and critical flow (Prop. 5.3) are deferred to T6. A detection and fallback strategy is needed at L3 for break flows.
8. Low-Mach preconditioning at large acoustic CFL (R2) is the main solver-performance risk.
9. Interfacial-area-based rate correlations must be regularised to $O(\alpha)$ (§4.2); this needs coordination with L5b.
10. Gravity: decide between source form (PLAN) and the $\Phi$-augmentation of Remark 6.3, by benchmark.
11. Admissibility (`PLAN.md` D19): (a) decide whether rate closures must make $\lbrace\alpha_k\ge\alpha_{\min}\rbrace$ invariant, e.g. sinks that vanish at $\alpha_{\min}$; Prop. 4.5 gives only $\alpha_k>0$. (b) The IF97 liquid domain is not convex (Remark 7.2a): conservative averaging across a liquid thermal front lowers the pressure and can leave the table. A liquid thermal contact with the IF97 surrogate is a required gate case for L1/L3, through the DG scheme and through the subcell fallback.

---

## References

Bibliographic data of all journal articles were checked against Crossref/DOI metadata (and, for [DLM95] and [AK10], publisher or repository records) in December 2026. Books ([Cal85], [DP99], [IH11], [PLA99]) were not checked. Content attributions for [H07] (via [MHR16], [HJ25]), [MHR16] and [SA99] were checked against the papers' text or secondary sources as stated in §2.4.

- [ACR12] A. Ambroso, C. Chalons, P.-A. Raviart, A Godunov-type method for the seven-equation model of compressible two-phase flow, *Computers & Fluids* 54 (2012) 67–91. doi:10.1016/j.compfluid.2011.10.004
- [AK10] R. Abgrall, S. Karni, A comment on the computation of non-conservative products, *J. Comput. Phys.* 229 (2010) 2759–2763. doi:10.1016/j.jcp.2009.12.015
- [AW04] N. Andrianov, G. Warnecke, The Riemann problem for the Baer–Nunziato two-phase flow model, *J. Comput. Phys.* 195 (2004) 434–464. doi:10.1016/j.jcp.2003.10.006
- [BH19] H. Boukili, J.-M. Hérard, Relaxation and simulation of a barotropic three-phase flow model, *ESAIM: M2AN* 53 (2019) 1031–1059. doi:10.1051/m2an/2019001
- [BMSKS99] J.B. Bdzil, R. Menikoff, S.F. Son, A.K. Kapila, D.S. Stewart, Two-phase modeling of deflagration-to-detonation transition in granular materials: a critical examination of modeling issues, *Phys. Fluids* 11 (1999) 378–402. doi:10.1063/1.869887
- [BN86] M.R. Baer, J.W. Nunziato, A two-phase mixture theory for the deflagration-to-detonation transition (DDT) in reactive granular materials, *Int. J. Multiphase Flow* 12 (1986) 861–889. doi:10.1016/0301-9322(86)90033-9
- [Cal85] H.B. Callen, *Thermodynamics and an Introduction to Thermostatistics*, 2nd ed., Wiley, 1985.
- [CGHS02] F. Coquel, T. Gallouët, J.-M. Hérard, N. Seguin, Closure laws for a two-fluid two-pressure model, *C. R. Acad. Sci. Paris, Sér. I* 334 (2002) 927–932. doi:10.1016/S1631-073X(02)02366-X
- [CLMP08] M.J. Castro, P.G. LeFloch, M.L. Muñoz-Ruiz, C. Parés, Why many theories of shock waves are necessary: convergence error in formally path-consistent schemes, *J. Comput. Phys.* 227 (2008) 8107–8129. doi:10.1016/j.jcp.2008.05.012
- [CLL94] G.-Q. Chen, C.D. Levermore, T.-P. Liu, Hyperbolic conservation laws with stiff relaxation terms and entropy, *Comm. Pure Appl. Math.* 47 (1994) 787–830. doi:10.1002/cpa.3160470602
- [D10] S. Dellacherie, Analysis of Godunov type schemes applied to the compressible Euler system at low Mach number, *J. Comput. Phys.* 229 (2010) 978–1016. doi:10.1016/j.jcp.2009.09.044
- [DLM95] G. Dal Maso, P.G. LeFloch, F. Murat, Definition and weak stability of nonconservative products, *J. Math. Pures Appl.* 74 (1995) 483–548. (No DOI; confirmed against the SISSA repository record.)
- [DP07] V. Deledicque, M.V. Papalexandris, An exact Riemann solver for compressible two-phase flow models containing non-conservative products, *J. Comput. Phys.* 222 (2007) 217–245. doi:10.1016/j.jcp.2006.07.025
- [DP99] D.A. Drew, S.L. Passman, *Theory of Multicomponent Fluids*, Springer, 1999.
- [DT11] M. Dumbser, E.F. Toro, A simple extension of the Osher Riemann solver to non-conservative hyperbolic systems, *J. Sci. Comput.* 48 (2011; online 2010) 70–88. doi:10.1007/s10915-010-9400-3
- [EB92] P. Embid, M. Baer, Mathematical analysis of a two-phase continuum mixture theory, *Contin. Mech. Thermodyn.* 4 (1992) 279–312. doi:10.1007/BF01129333
- [FL11] T. Flåtten, H. Lund, Relaxation two-phase flow models and the subcharacteristic condition, *Math. Models Methods Appl. Sci.* 21 (2011) 2379–2407. doi:10.1142/S0218202511005775
- [GHS04] T. Gallouët, J.-M. Hérard, N. Seguin, Numerical modeling of two-phase flows using the two-fluid two-pressure approach, *Math. Models Methods Appl. Sci.* 14 (2004) 663–700. doi:10.1142/S0218202504003404
- [GL04] P. Goatin, P.G. LeFloch, The Riemann problem for a class of resonant hyperbolic systems of balance laws, *Ann. Inst. H. Poincaré Anal. Non Linéaire* 21 (2004) 881–902. doi:10.1016/j.anihpc.2004.02.002
- [GM04] H. Guillard, A. Murrone, On the behavior of upwind schemes in the low Mach number limit: II. Godunov type schemes, *Computers & Fluids* 33 (2004) 655–675. doi:10.1016/j.compfluid.2003.07.001
- [GV99] H. Guillard, C. Viozat, On the behaviour of upwind schemes in the low Mach number limit, *Computers & Fluids* 28 (1999) 63–86. doi:10.1016/S0045-7930(98)00017-6
- [H07] J.-M. Hérard, A three-phase flow model, *Math. Comput. Modelling* 45 (2007) 732–755. Correspondence of its closure with C1 confirmed via [MHR16] and [HJ25]. doi:10.1016/j.mcm.2006.07.018
- [HM19] J.-M. Hérard, H. Mathis, A three-phase flow model with two miscible phases, *ESAIM: M2AN* 53 (2019) 1373–1389. doi:10.1051/m2an/2019028
- [HJ25] J.-M. Hérard, G. Jomée, A coupled approach to compute approximate solutions of a compressible immiscible three-phase flow model with fast transient and stiff source terms, *SMAI J. Comput. Math.* 11 (2025) 405–434. doi:10.5802/smai-jcm.129
- [H16] J.-M. Hérard, A class of compressible multiphase flow models, *C. R. Math. Acad. Sci. Paris* 354 (2016) 954–959. (Barotropic models.) doi:10.1016/j.crma.2016.07.004
- [IH11] M. Ishii, T. Hibiki, *Thermo-Fluid Dynamics of Two-Phase Flow*, 2nd ed., Springer, 2011.
- [IT92] E. Isaacson, B. Temple, Nonlinear resonance in systems of conservation laws, *SIAM J. Appl. Math.* 52 (1992) 1260–1278. doi:10.1137/0152073
- [K01] A.K. Kapila, R. Menikoff, J.B. Bdzil, S.F. Son, D.S. Stewart, Two-phase modeling of deflagration-to-detonation transition in granular materials: reduced equations, *Phys. Fluids* 13 (2001) 3002–3024. doi:10.1063/1.1398042
- [KM82] S. Klainerman, A. Majda, Compressible and incompressible fluids, *Comm. Pure Appl. Math.* 35 (1982) 629–651. doi:10.1002/cpa.3160350503
- [KT05] D. Kröner, M.D. Thanh, Numerical solutions to compressible flows in a nozzle with variable cross-section, *SIAM J. Numer. Anal.* 43 (2005) 796–824. doi:10.1137/040607460
- [LMS04] O. Le Métayer, J. Massoni, R. Saurel, Elaborating equations of state of a liquid and its vapor for two-phase flow models, *Int. J. Therm. Sci.* 43 (2004) 265–276. In French (journal translation of the title); source of the stiffened-gas form only, the parameter values in the scripts are illustrative. doi:10.1016/j.ijthermalsci.2003.09.002
- [LT03] P.G. LeFloch, M.D. Thanh, The Riemann problem for fluid flows in a nozzle with discontinuous cross-section, *Commun. Math. Sci.* 1 (2003) 763–797. doi:10.4310/CMS.2003.v1.n4.a6
- [Lund12] H. Lund, A hierarchy of relaxation models for two-phase flow, *SIAM J. Appl. Math.* 72 (2012) 1713–1741. doi:10.1137/12086368X
- [MHR16] S. Müller, M. Hantke, P. Richter, Closure conditions for non-equilibrium multi-component models, *Continuum Mech. Thermodyn.* 28 (2016; online 2015) 1157–1189. doi:10.1007/s00161-015-0468-8
- [P06] C. Parés, Numerical methods for nonconservative hyperbolic systems: a theoretical framework, *SIAM J. Numer. Anal.* 44 (2006) 300–321. doi:10.1137/050628052
- [PLA99] J.M. Prausnitz, R.N. Lichtenthaler, E.G. de Azevedo, *Molecular Thermodynamics of Fluid-Phase Equilibria*, 3rd ed., Prentice Hall, 1999.
- [R11] F. Rieper, A low-Mach number fix for Roe's approximate Riemann solver, *J. Comput. Phys.* 230 (2011) 5263–5287. doi:10.1016/j.jcp.2011.03.025
- [SA99] R. Saurel, R. Abgrall, A multiphase Godunov method for compressible multifluid and multiphase flows, *J. Comput. Phys.* 150 (1999) 425–467. doi:10.1006/jcph.1999.6187
- [SPA08] R. Saurel, F. Petitpas, R. Abgrall, Modelling phase transition in metastable liquids: application to cavitating and flashing flows, *J. Fluid Mech.* 607 (2008) 313–350. doi:10.1017/S0022112008002061
- [SWK06] D.W. Schwendeman, C.W. Wahle, A.K. Kapila, The Riemann problem and a high-resolution Godunov method for a model of compressible two-phase flow, *J. Comput. Phys.* 212 (2006) 490–526. doi:10.1016/j.jcp.2005.07.012
- [TT10] S.A. Tokareva, E.F. Toro, HLLC-type Riemann solver for the Baer–Nunziato equations of compressible two-phase flow, *J. Comput. Phys.* 229 (2010) 3573–3604. doi:10.1016/j.jcp.2010.01.016
- [Tur87] E. Turkel, Preconditioned methods for solving the incompressible and low speed compressible equations, *J. Comput. Phys.* 72 (1987) 277–298. doi:10.1016/0021-9991(87)90084-2
- [ZS10] X. Zhang, C.-W. Shu, On positivity-preserving high order discontinuous Galerkin schemes for compressible Euler equations on rectangular meshes, *J. Comput. Phys.* 229 (2010) 8918–8934. doi:10.1016/j.jcp.2010.08.016
