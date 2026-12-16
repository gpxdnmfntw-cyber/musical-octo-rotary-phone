# T2 — Area-averaged n-phase Baer–Nunziato model

Needed by: L1 (n = 1 limit, area term), L3 (n = 2), L4 (n ≥ 3). Spec: issue #7. Checks: `docs/theory/checks/t2_*.py`
(run all with `checks/t2_all.py`; §10 maps every checked claim to its script).

**Summary of results.**

1. The wall-pressure term $\alpha_kp_k\partial_sA$ is the *unique* entropy-neutral distribution of the wall force among phases (Prop. 1.2).
2. The saturation constraint forces a *single* interface velocity $u_I$ for all $n$ phases (Prop. 1.3).
3. Given $u_I=\sum_k\beta_ku_k$, the interfacial pressures are *uniquely* determined by entropy neutrality and momentum conservation (Prop. 2.3). The recommended closure **C1** is $u_I=u_1$ (liquid), with each gas phase feeling its own pressure, $M_k=p_k\partial_s\alpha_k$ for $k\ge2$ (§2.6).
4. With non-condensables (NCG) as separate BN phases, the relaxed gas–gas limit is a liquid / Amagat-gas-mixture BN model (Prop. 3.2). The entropy must include the ideal **mixing entropy** of the gas phases. Without it, condensation equilibrates at $T_{\rm sat}$ of the *total* pressure instead of the steam partial pressure (Prop. 3.3). **`PLAN.md` D5 must be amended for this.**
5. Relaxation is entropy-consistent for every elementary process when its rate is proportional to its own affinity. With $\alpha$-scaled rates, positivity holds and trace phases are slaved (Props. 4.3–4.5). Rate closures that vanish more slowly than $O(\alpha_k)$ can annihilate a phase in finite time.
6. Eigenvalues are $\lbrace 0,u_I^{(n-1)},u_k,u_k\pm c_k\rbrace$. Hyperbolicity is lost only at resonance $u_I=u_k\pm c_k$ or $u_k\pm c_k=0$. The $u_I$-field is linearly degenerate (LD) for every centre-of-mass-type $u_I$, independently of the interfacial pressures. Explicit Riemann invariants are given for C1 (Props. 5.2–5.5).
7. In conservative variables the Jacobian and its eigenvector matrix stay bounded as $\alpha_k\to0$. Primitive-variable eigenvectors blow up like $1/\alpha_k$ (Prop. 7.1).
8. Low-Mach structure: an exact identity gives the mixture-volume-flux divergence constraint (Prop. 8.1). §8.3 lists the solver requirements that follow.
9. §9 is the implementation reference. §9.9 analyses the primitive linear path for the fluctuations: with C1 it gives exact, EOS-free (polynomial) integrals and exactly preserves rest states and contacts without slip. §9.10 lists the corrections to `PLAN.md` §2.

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

**Other conventions.** A redundant all-pairs matrix, $M_k=-\sum_{l\ne k}\Pi_{kl}\partial_s\alpha_l$, is common in the three-phase literature ([H07]; notation [to verify]). It maps to ours by eliminating $\partial_s\alpha_1$:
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
- For $n=2$, C2 gives $M_1=p_I\partial_s\alpha_1$ with $p_I=(m_2T_2\,p_1+m_1T_1\,p_2)/(m_1T_1+m_2T_2)$. This is the entropy-consistent two-phase pair of [CGHS02], [GHS04]. C1 gives $(u_I,p_I)=(u_{\rm liq},p_{\rm gas})$, the analogue of the original choice $(u_s,p_g)$ of [BN86].

**Remark 2.5 (interfacial work; `PLAN.md`'s $V_{kl}$).** In Definition 1.5 the interfacial work in phase $k$ is $u_IM_k$. A general Galilean-invariant energy term $u_IM_k+W_k$ with $\sum_kW_k=0$ (PLAN's $P_{kl}V_{kl}$ with $V_{kl}\ne u_I$) changes $(\star)$ to $\sum_k[W_k+(u_k-u_I)F_k]/T_k=0$. That admits further solutions, e.g. $W_k\propto\partial_s\alpha$ weighted by $1/T_k$ differences. But they represent an energy transfer proportional to a gradient, with no dissipative structure. They modify the energy rows of $J$ and hence the eigenstructure, and we know of no physical basis for them. We therefore fix $W_k=0$, i.e. **$V_{kl}\equiv u_I$** (§9.10, item P2).

**Remark 2.6 (velocity-dependent $\tilde\Pi$).** Uniqueness in Prop. 2.3 uses the velocity independence of $\tilde\Pi$. Galilean invariance alone would allow dependence on velocity differences. That would give closures that are nonlinear in the slip, which we do not consider.

### 2.4 Literature

- [BN86]: two-phase granular DDT model, $u_I=u_{\rm solid}$, $p_I=p_{\rm gas}$. [EB92] analysed hyperbolicity. [BMSKS99] critically examined the modelling issues, and [K01] derived the reduced (pressure- and velocity-equilibrium) equations.
- [SA99] introduced the model into compressible multifluid CFD with $u_I=\sum m_ku_k/\sum m_k$ and $p_I=\sum\alpha_kp_k$ [closure attribution to verify]. This pair is *not* entropy-neutral by Prop. 2.3; it is the negative control `BAD_SA` in `t2_entropy.py`.
- [CGHS02], [GHS04]: for two phases, the $u_I$-field is LD for $u_I=\beta u_1+(1-\beta)u_2$ with $\beta=\chi m_1/(\chi m_1+(1-\chi)m_2)$, $\chi\in\lbrace0,\tfrac12,1\rbrace$, and they give the matching entropy-consistent $p_I$. Prop. 2.3 is the $n$-phase generalisation; Prop. 5.4 generalises the LD statement.
- [AW04], [SWK06], [DP07]: exact Riemann solutions of the two-phase model; [TT10]: HLLC-type solver; [ACR12]: Godunov-type method for the seven-equation model.
- [H07]: three-phase extension with a single interfacial velocity equal to one phase's velocity, and interfacial pressures built from the other phases' pressures. As far as we can reconstruct it, this agrees with C1 for $n=3$ [to verify exact correspondence]. [H16] treats a class of $n$-phase models [to verify]. [BH19]: relaxation and simulation of a barotropic three-phase model [to verify].
- [MHR16]: sufficient conditions on interfacial pressures, interfacial velocity and relaxation terms for non-negative entropy production, Galilean invariance and symmetry in multi-component non-equilibrium models [details of their final closure to verify]. Prop. 2.3 is consistent with, but derived independently of, that work.
- Relaxation hierarchies and subcharacteristic conditions: [FL11], [Lund12], [CLL94].

### 2.5 Physical meaning of C1

- Each gas phase feels only its own pressure at interfaces, exactly as the gas phase of [BN86].
- There is no direct gas–gas interfacial force. That is consistent with miscible gases having no interface between them; the liquid takes all reactions.
- At gas–gas pressure equilibrium ($p_k=p_g$, $k\in\mathcal G$) the liquid feels $p_g\partial_s\alpha_1$ and each gas feels $p_g\partial_s\alpha_k$. C1 then collapses to two-phase BN with $(u_I,p_I)=(u_1,p_g)$ (Prop. 3.2).

### 2.6 Recommendation

**Adopt C1 ($u_I=u_1$, liquid) as the baseline for L3/L4 and keep C2 as the benchmark alternative.** This fills in the PLAN §4 open item "N-phase closures". Reasons:
1. Entropy-neutral and unique given $u_I=u_1$ (Prop. 2.3). $\tilde\Pi$ contains no temperatures, so the Jacobian of $B$ needs only pressure derivatives. C2's $\theta_k$ couples $B$ to $T_k$ and its derivatives.
   C1 is the only kind of entropy-neutral closure whose $P_{kl}$ ($=\tilde\Pi$) and $V_{kl}$ ($=u_I$) are polynomial, indeed at most bilinear, in the primitive variables. With the primitive linear DLM path this makes the fluctuation integral exact and EOS-free (Prop. 9.2). The entropy requirement makes every alternative with $u_I$ not a single-phase velocity non-polynomial.
2. The $u_I$-field is LD with explicit Riemann invariants (Prop. 5.5), which supports Riemann-invariant-consistent fluctuations and exact/approximate Riemann solvers.
3. Resonance $u_I=u_k\pm c_k$ is possible only for gas phases ($|u_k-u_1|=c_k$), never with the liquid acoustics (Prop. 5.3).
4. Physically, the liquid is the least compressible and, in most of the RCS, the continuous phase. Original BN rationale: the interface moves with the less compressible phase.
5. The relaxed gas–gas limit is the classical two-phase BN model (Prop. 3.2).

*Drawback.* When the liquid vanishes, $u_I$ is the velocity of a trace phase. This is harmless only if the trace liquid is slaved to the gas by $\alpha$-scaled velocity and pressure relaxation (Prop. 4.5, Remark 7.3). C2 has no such asymmetry, but carries $T$-dependent weights and resonance with every phase.

**Which phase is $u_I$:** the liquid, independently of the number of gas phases (Prop. 1.3).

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

**Proposition 3.4 (proved here; transport and dissipation of $S_{\rm mix}$).**
(a) For smooth solutions without relaxation,
$\partial_t(AS_{\rm mix})+\partial_s(A\sum_j\sigma_jm_ju_j)=A\sum_jm_j(u_j-u_{\rm ref})\partial_s\sigma_j$ for *any* $u_{\rm ref}$ (Gibbs–Duhem). The right-hand side is not sign-definite. It vanishes at gas–gas velocity equilibrium and is $O(1/\kappa^u_{gg})$ when gas–gas drag is strong.
(b) For mass transfer, with the affinity (4.4) containing $\sigma_k-\sigma_l$, the production of $\eta+AS_{\rm mix}$ is $A\nu X^2\ge0$.
(c) Under C1, add *Dalton forces* $F_j=T_jm_j\partial_s\sigma_j$ to gas $j$ (work $u_IF_j$) and $F_1=-\sum_{\mathcal G}F_j$ to the liquid. Then mixture momentum and energy are conserved and the defect of (a) is cancelled exactly. For ideal gases at common $T$, $F_j=-p\,\partial_sx_j$: the difference between the Dalton partial-pressure force $\partial_s(x_jp)$ and the Amagat force $\alpha_j\partial_sp$ in pure-gas regions.

*Proof.*
- (a) $\partial_tS=\sum\sigma_j\partial_tm_j$; insert the mass equations. Then $\sum_jm_ju_j\partial_s\sigma_j=\sum_jm_j(u_j-u_{\rm ref})\partial_s\sigma_j$ because $\sum m_j\partial_s\sigma_j=0$.
- (b) Prop. 4.3.
- (c) Momentum is conserved because $F_1=-\sum_{\mathcal G}F_j$. Energy is conserved because all the work is done at the common velocity $u_I$. By Lemma 2.1, gas $j$ gains entropy $-(u_j-u_I)F_j/T_j$, and the liquid gains none ($u_1=u_I$). With $u_{\rm ref}=u_I$ the sum with (a) vanishes. For ideal gases, $Tm_jR_j\partial_s\ln x_j=p\,\partial_sx_j$ because $p=T\sum m_iR_i$. ∎

*Checked:* `t2_relaxation.py`, symbolic. The Dalton force changes the principal part (it contains $\partial_sm_j$). Its effect on hyperbolicity is **not analysed**; it is an open item, §11.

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
2. With finite gas–gas rates, gases that are *not* molecularly mixed within a cross-section, each with its own $p,T$ for a short time. An example is an N₂ slug from a safety injection tank (SIT) entering a steam-filled region. A single multicomponent gas phase cannot represent this.

*Cannot:*
1. Molecular diffusion of NCG relative to steam. There is no Fick/Maxwell–Stefan flux. The NCG layer at a condensing interface, which controls condensation degradation, is subgrid and must enter through the condensation rate closure, as D5 already states.
2. Partial-pressure saturation *without* the $S_{\rm mix}$ correction (Prop. 3.3).
3. Non-ideal mixing. For real steam, Amagat ≠ Dalton, with deviations $O(1-Z)$ in the compressibility factor.
4. Dissolved gas: D5 excludes NCG–water mass transfer, so N₂ dissolution or release from SIT water is absent.
5. Distinguishing mixed from unmixed gas sharing a cell. $S_{\rm mix}$ assumes molecular mixing.

*Spurious structure at finite gas–gas rates.* There are $2(n-1)$ gas acoustic eigenvalues instead of two, and one resonance condition per gas (Prop. 5.3). There are also $3(n-2)$ additional stiff PDEs compared with a "liquid + multicomponent gas" two-phase BN model with species masses.

**Recommendation (decision requested on issue #7).** Keep D1, because it contains the reduced model as its relaxed limit and allows unmixed-gas transients. Make the following mandatory:
- **(M1)** Gas–gas pressure, velocity *and* temperature relaxation near-instantaneous by default ($\mathrm{Da}\gg1$).
- **(M2)** $S_{\rm mix}$ in the entropy, and the mixing-corrected Gibbs affinity (4.4) for water–steam mass transfer.
- **(M3)** An L4 verification test comparing D1 at large gas–gas rates with the reduced liquid / Amagat-gas model (Prop. 3.2).
- The Dalton force (Prop. 3.4(c)) stays a research item.

---

## 4. Entropy-consistent finite-rate relaxation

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
4. A trace phase's intensive state relaxes to the carrier's at rates $\kappa\alpha_l/\rho_k$ that do not depend on $\alpha_k$. The trace phase is *slaved*.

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

*Proof.* (a), (b) by inspection of §9. (c) from Prop. 5.3 and $\delta(Am)=A(\rho\delta\alpha+\alpha\delta\rho)$. ∎

*Checked* (`t2_eigen.py`, $\alpha_3\in[10^{-12},10^{-2}]$): the eigenvalues are invariant, $\|J\|$ is constant, and the condition number of the conservative eigenvector matrix is constant (slope $\approx0$ in $\log$–$\log$). That conditioning, about $10^{9.4}$, comes from unscaled units; nondimensionalising (§8) removes it.

**Proposition 7.2 (proved here; admissible set).** Let
$$\mathcal A=\Big\lbrace q:\ A>0,\ \alpha_l\ge\alpha_{\min}\ (l\in\mathcal G),\ 1-\sum_{\mathcal G}\alpha_l\ge\alpha_{\min},\ U_{k0}>0,\ \varepsilon_k(q)>\alpha_k\,\phi_k\big(U_{k0}/(A\alpha_k)\big)\ \forall k\Big\rbrace,$$
with $\varepsilon_k=(U_{k2}-U_{k1}^2/(2U_{k0}))/A=\alpha_k\rho_ke_k$ the internal energy of phase $k$ per unit mixture volume. For each fixed $A$ (recall $\partial_tA=0$), this set is convex if each lower boundary $\rho e>\phi_k(\rho)$ of the EOS domain has $\phi_k$ convex. For stiffened gas, $\phi_k(\rho)=p_{\infty,k}+\rho q_k$ (affine), which is equivalent to $p_k+p_{\infty,k}>0$.

*Proof.*
- $q\mapsto\varepsilon_k-\alpha_k\phi_k(U_{k0}/(A\alpha_k))$ is concave on $\lbrace U_{k0}>0,\alpha_k>0\rbrace$ for fixed $A$.
- $-U_{k1}^2/(2U_{k0})$ is concave.
- $\alpha\phi(m/\alpha)$ is the perspective of a convex function, hence convex.
- So the superlevel set is convex; the other constraints are linear. ∎

Positivity-preserving limiting of Zhang–Shu type [ZS10] is therefore applicable to the DG nodal values (D6). For IF97 surrogates the lower boundary, which may be the metastable spinodal, must be represented convexly in $(\rho,\rho e)$ (T3).

**Remark 7.3 (singular primitive terms; slaving requirements).** The primitive equations contain $(u_k-u_I)\partial_s\ln\alpha_k$ and $F_k/(\alpha_k\rho_k)$. For a trace phase these stay bounded only if:
- (i) $u_k-u_I\to0$: velocity slaving of trace gases to the liquid. Under C1 with liquid trace, $u_1=u_I$ holds by definition.
- (ii) $F_k\to0$: under C1, $F_1=\sum_{\mathcal G}(p_k-p_1)\partial_s\alpha_k$, so a trace liquid needs pressure slaving.

With $\alpha$-scaled rates the slaving rates are $\alpha$-independent (Prop. 4.5 (4)), so these products remain $O(\text{relative gradient of }\alpha)$. Steep relative gradients of residual fractions (e.g. $10^{-8}\to10^{-2}$ in one element) still produce large intensive-state sources for trace phases. This argues for $\alpha$-transformed Newton variables (D6 benchmark) and for limiting $\partial_s\ln\alpha$ in the trace regime.

**Remark 7.4 ($\alpha_{\min}$).** Residual phases carry mass $\alpha_{\min}\rho_k$ and energy. With $\alpha$-scaled rates their intensive state is slaved, so $\alpha_{\min}$ affects conservation only through the actual residual masses, which are conserved exactly. The admissible set uses $\alpha_{\min}$ as the hard lower bound for limiting.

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

**Proposition 8.2 (formal asymptotics; sketch).** Let $M\to0$ with $\mathrm{Fr}=O(1)$, well-prepared data, and leading-order pressure equilibrium. Expand $p_k=P^{(0)}+MP^{(1)}+M^2p^{(2)}_k$. Then:
- The $M^{-2}$ and $M^{-1}$ momentum balances give $\alpha_k\partial_sP^{(0,1)}=0$. So $P^{(0)}=P^{(1)}=P_0(t)$ is uniform on each connected component that has no open pressure boundary.
- The leading-order velocities satisfy the divergence constraint of Prop. 8.1 with $D_kp_k\to P_0'(t)$:
$$\frac1A\partial_s\Big(A\sum_k\alpha_ku_k\Big)=-\Big(\sum_k\frac{\alpha_k}{\rho_kc_k^2}\Big)P_0'(t)+(\text{phase-change and heating volume sources}).$$
- $P_0(t)$ is fixed by the global volume budget. In the RCS it is set by the pressuriser, the system's compressibility reservoir; a liquid-solid system makes $P_0$ stiff.
- Dynamic and hydrostatic pressures appear at $O(M^2)$.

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

$\mathcal A$ of Prop. 7.2, plus the EOS upper domain limits (T3). Check $c_k^2>0$ wherever metastable states are admitted.

### 9.9 Path for the fluctuations (primitive linear path)

*Design under consideration (lead).* The DLM path [DLM95] for the fluctuations $D^\pm$ is linear in the primitive variables $w=(\alpha_l,\rho_k,u_k,p_k,A)$:
$$\Psi(\tau)=q\big(w_L+\tau(w_R-w_L)\big),\qquad D^-+D^+=f(q_R)-f(q_L)+\int_0^1B(\Psi)\,\Psi'\,d\tau .$$
The flux difference does not depend on the path. Because $B$ has non-zero columns only for $\alpha_l$ and $A$ (§9.4), the nonconservative part is
$$\int_0^1B(\Psi)\Psi'\,d\tau=\sum_{l\in\mathcal G}\Delta\alpha_l\int_0^1B_{\cdot,\alpha_l}(w(\tau))\,d\tau+\Delta A\int_0^1B_{\cdot,A}(w(\tau))\,d\tau,$$
and only the entries of $B$ appear: $u_I$, $A\tilde\Pi_{kl}$, $u_IA\tilde\Pi_{kl}$ and $\alpha_kp_k$.

**Proposition 9.2 (proved here; polynomial structure).**
(a) Under **C1**, the entries of $B$ are $u_1$, $Ap_l$, $u_1Ap_l$ and $\alpha_kp_k$. These are polynomials in $w$ that contain **no EOS evaluation**. Along the primitive linear path, the integrand is therefore a polynomial in $\tau$ of degree $\le3$; the cubic term $u_1Ap_l$ appears only in the energy rows. If $A_L=A_R$ the degree is $\le2$. Within a pipe, $A$ is continuous at element faces (Remark 6.4), so faces have degree $\le2$. At junctions, degree 3 occurs. The integral is exact with 3-point Clenshaw–Curtis (Chebyshev–Gauss–Lobatto, i.e. Simpson), which is exact for cubics, or with 2-point Gauss–Legendre. Because the EOS is never evaluated along the path, non-admissible intermediate states (e.g. in metastable or spinodal regions of the IF97 surrogates) cannot be produced by the path integral.
(b) Under **C2**, or any closure of Prop. 2.3 with $\beta$ not a unit vector, the entries contain $\theta_k=\beta_kT_k/\sum\beta_mT_m$. These need $T_k(\rho_k,p_k)$ from the EOS and are not polynomial in $w$: rational already for stiffened gas, non-rational for IF97. The mass-weighted $u_I$ of C2 is rational as well. **So the entropy requirement forces a non-polynomial closure whenever $u_I$ is not the velocity of a single phase.** With $u_I=u_c$, the unique entropy-neutral closure ($\theta=e_c$) is polynomial. The interfacial work velocity is $V_{kl}\equiv u_I$ (Remark 2.5), which is linear under C1.
(c) The relaxation interface values of §4 ($\pi_{kl}$, $V_{kl}$, $e^I_{kl}$) are source terms evaluated pointwise. They do not enter the path integral, so their non-polynomial temperature weights are irrelevant here.

*Checked:* `t2_paths.py` (symbolic, random end states, $n=2,3$). C1 gives degree $\le3$, or $\le2$ for $A_L=A_R$; C2 is not polynomial.

**Proposition 9.3 (proved here; exact jump relations).** Take C1 and the primitive linear path. The generalised Rankine–Hugoniot relation $\sigma\Delta q=\Delta f+\int B(\Psi)\Psi'$ is satisfied *exactly* by the true discontinuities in the following cases:
(a) rest states, Prop. 6.1(b): $u\equiv0$, uniform $p$, arbitrary jumps of $\alpha$, $\rho_k$ and **$A$**;
(b) moving contacts with uniform $u$ and $p$, $\sigma=u$;
(b′) $u_I$-contacts without gas–liquid slip ($u_k=u_1$), including gas–liquid **pressure disequilibrium**. The gas pressures are invariant across such a contact, and the liquid pressure jumps according to the mixture-momentum invariant of Prop. 5.5.

*Proof.* The mass rows reduce to $\sigma\Delta m_k=\Delta(m_ku_k)$, which holds for $u_k\equiv\sigma$. In the momentum and energy rows, the integrand involves only $u_1$, $A$ and the gas pressures $p_l$. These are constant across the discontinuity in each case; $A$ is constant in (b) and (b′), and $u=0$ in (a). Hence
$\int Ap_l\,d\alpha_l=p_l\int A\,d\alpha_l$, $\int\alpha_kp\,dA=p\int\alpha_k\,dA$, and $\int(A\,d\alpha_k+\alpha_k\,dA)=\Delta(A\alpha_k)$ along *any* path that is linear in $(\alpha,A)$. Each row then reduces to the exact jump relation: Prop. 6.1(b) for (a), and Prop. 5.5 (uniform $u$, $\Sigma\alpha_kp_k$ invariant, $p_l$ invariant for $l\in\mathcal G$) for (b) and (b′). ∎

*Comparison with the conservative linear path*, $\Psi=q_L+\tau\Delta q$. Along it the phase pressures are not constant unless (i) $A_L=A_R$ and (ii) the EOS has isobars that are linear cones in $(\alpha_k,m_k,\alpha_k\rho_ke_k)$. Stiffened gas and Noble–Abel stiffened gas have this property; IF97 and general Mie–Grüneisen forms do not. The conservative path therefore violates (a) whenever $A$ jumps, and violates (b) and (b′) for general EOS. This is the classical mechanism of spurious pressure oscillations at material interfaces.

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

**Remark 9.6 (the dissipative part).** Prop. 9.3 concerns the centred part $\Delta f+\int B\Psi'$. The full fluctuation $D^\pm$ also contains a dissipation term. Rusanov-type dissipation $\tfrac12s_{\max}(q_R-q_L)$ is path-free but acts on conservative jumps. With a non-cone EOS it destroys the exact preservation of (a), (b) and (b′) at rest and moving contacts: averaging conservative states does not keep $p$ uniform. To keep these states exact, the dissipation should act on primitive jumps through a matrix evaluated at an averaged primitive state, for example $\tfrac12\,\partial_wq(\bar w)\,\mathcal D(\bar w)\,\Delta w$. Here $\mathcal D$ must vanish on the contact directions or give zero momentum and energy contributions for uniform $u,p$; the low-Mach scaling of §8.3 R3 also applies. Osher/DOT-type dissipation $\int|J(\Psi)|\Psi'$ [DT11] needs EOS evaluations along the path and is not quadrature-free. Design and verification of the dissipative part belong to T1/L3.

**Recommendation.** Adopt the primitive linear path with closure C1. The resulting fluctuation integral is exact and EOS-free (Prop. 9.2). It preserves rest states with area jumps and contacts without slip exactly, including at pressure disequilibrium (Prop. 9.3). Its defect at slip contacts is $O(\Delta\alpha^3)$, of the same order as the conservative path (Prop. 9.4). Pair it with a contact-preserving dissipation (Remark 9.6), and quantify the convergence error of Remark 9.5 in L3.

### 9.10 Corrections to `PLAN.md` §2 (and D5)

| # | PLAN.md says | Correction | Reason |
|---|---|---|---|
| P1 | $\partial_t\alpha_k+u_I\partial_s\alpha_k=\mathcal R^\alpha_k$ for all $k$ | Only $n-1$ independent equations; carry $\alpha_2..\alpha_n$, $\alpha_1=1-\sum$ | Prop. 1.3, §9.1 |
| P2 | Energy term $-A\sum_lP_{kl}V_{kl}\partial_s\alpha_l$ | $V_{kl}\equiv u_I$: energy term $=-u_IA\sum_{l\in\mathcal G}\tilde\Pi_{kl}\partial_s\alpha_l$ | Remark 2.5 |
| P3 | $\sum_lP_{kl}\partial_s\alpha_l$ over all $l$ | Write over $l\in\mathcal G$ with $\tilde\Pi$; $\tilde\Pi$ is not free: fixed by $u_I$ (Prop. 2.3) | Prop. 2.2, 2.3 |
| P4 | "Closures $P_{kl},V_{kl}$ benchmarked against the entropy inequality" | The choice is only $u_I$ (C1 baseline, C2 alternative); both entropy-neutral by construction; benchmark C1 vs C2 on accuracy and robustness | §2.6 |
| P5 | $\alpha_kp_k\partial_sA$ | **Confirmed**: unique entropy-neutral wall term | Prop. 1.2 |
| P6 | Sources $\mathcal R^\alpha_k,\Gamma_k,\mathcal M_k,\mathcal E_k$ unspecified | Onsager form of Definition 4.1 with interface values $\pi,V,U,e^I$ and $\alpha$-scaled rates; mass transfer carries momentum and energy | §4, §9.5 |
| P7 | D5 Gibbs relaxation | With NCG: entropy includes $S_{\rm mix}$; water–steam affinity includes $R_2\ln x_2$ (partial-pressure saturation) | Prop. 3.3 |
| P8 | D5 "gas–gas pairs near-instantaneous" | Must include $p$, $u$ **and** $T$ | Prop. 3.5 |
| P9 | $\tau^w_k$, $q^w_k$ | Constraint $u_k\tau^w_k\le0$; no friction work in energy (PLAN is consistent) | Lemma 2.1 |
| P10 | "Low-Mach-corrected fluctuations" | Reference Mach from equilibrium speed in multiphase cells | §8.3 R3 |
| P11 | $D^-+D^+=\int_0^1A(\psi)\psi'ds$, path unspecified | Path linear in primitive $w=(\alpha_l,\rho_k,u_k,p_k,A)$. With C1 the nonconservative integral is an exact, EOS-free polynomial of degree $\le3$ (Simpson / 3-point Clenshaw–Curtis). Dissipation must be contact-preserving | §9.9 |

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

Not checked by script: Remarks 9.5 and 9.6, Prop. 1.3, Prop. 3.2 (formal), Prop. 7.2, Prop. 8.2 (formal), Remarks 6.3 and 7.3.

---

## 11. Open questions and risks

1. **Decision: NCG representation** (§3.4). Keep D1 with (M1)–(M3), or switch L4 to the reduced liquid / multicomponent-gas model. Recommendation: keep D1 plus the mandatory corrections; use the reduced model as the relaxed-limit test.
2. **Decision: closure** C1 baseline / C2 benchmark (§2.6).
3. Hyperbolicity with the Dalton force (Prop. 3.4(c)) is not analysed.
4. Rigorous stiff limits (Prop. 3.2, Conjecture 4.9) are open.
5. Path: primitive linear path recommended (§9.9). Open items are the convergence error at contacts with slip and in shock–contact interaction (Remark 9.5), and a contact-preserving dissipative part (Remark 9.6). Both are L3 benchmarks.
6. Resonance and critical flow (Prop. 5.3) are deferred to T6. A detection and fallback strategy is needed at L3 for break flows.
7. Low-Mach preconditioning at large acoustic CFL (R2) is the main solver-performance risk.
8. Interfacial-area-based rate correlations must be regularised to $O(\alpha)$ (§4.2); this needs coordination with L5b.
9. Gravity: decide between source form (PLAN) and the $\Phi$-augmentation of Remark 6.3, by benchmark.

---

## References

Entries marked [to verify] have uncertain bibliographic details or content attribution. All others are given as known to the author.

- [ACR12] A. Ambroso, C. Chalons, P.-A. Raviart, A Godunov-type method for the seven-equation model of compressible two-phase flow, *Computers & Fluids* 54 (2012) 67–91.
- [AK10] R. Abgrall, S. Karni, A comment on the computation of non-conservative products, *J. Comput. Phys.* 229 (2010) 2759–2763.
- [AW04] N. Andrianov, G. Warnecke, The Riemann problem for the Baer–Nunziato two-phase flow model, *J. Comput. Phys.* 195 (2004) 434–464.
- [BH19] H. Boukili, J.-M. Hérard, Relaxation and simulation of a barotropic three-phase flow model, *ESAIM: M2AN* 53 (2019) 1031–1059. [to verify]
- [BMSKS99] J.B. Bdzil, R. Menikoff, S.F. Son, A.K. Kapila, D.S. Stewart, Two-phase modeling of deflagration-to-detonation transition in granular materials: a critical examination of modeling issues, *Phys. Fluids* 11 (1999) 378–402.
- [BN86] M.R. Baer, J.W. Nunziato, A two-phase mixture theory for the deflagration-to-detonation transition (DDT) in reactive granular materials, *Int. J. Multiphase Flow* 12 (1986) 861–889.
- [Cal85] H.B. Callen, *Thermodynamics and an Introduction to Thermostatistics*, 2nd ed., Wiley, 1985.
- [CGHS02] F. Coquel, T. Gallouët, J.-M. Hérard, N. Seguin, Closure laws for a two-fluid two-pressure model, *C. R. Acad. Sci. Paris, Sér. I* 334 (2002) 927–932.
- [CLMP08] M.J. Castro, P.G. LeFloch, M.L. Muñoz-Ruiz, C. Parés, Why many theories of shock waves are necessary: convergence error in formally path-consistent schemes, *J. Comput. Phys.* 227 (2008) 8107–8129.
- [CLL94] G.-Q. Chen, C.D. Levermore, T.-P. Liu, Hyperbolic conservation laws with stiff relaxation terms and entropy, *Comm. Pure Appl. Math.* 47 (1994) 787–830.
- [D10] S. Dellacherie, Analysis of Godunov type schemes applied to the compressible Euler system at low Mach number, *J. Comput. Phys.* 229 (2010) 978–1016.
- [DLM95] G. Dal Maso, P.G. LeFloch, F. Murat, Definition and weak stability of nonconservative products, *J. Math. Pures Appl.* 74 (1995) 483–548.
- [DP07] V. Deledicque, M.V. Papalexandris, An exact Riemann solver for compressible two-phase flow models containing non-conservative products, *J. Comput. Phys.* 222 (2007) 217–245.
- [DP99] D.A. Drew, S.L. Passman, *Theory of Multicomponent Fluids*, Springer, 1999.
- [DT11] M. Dumbser, E.F. Toro, A simple extension of the Osher Riemann solver to non-conservative hyperbolic systems, *J. Sci. Comput.* 48 (2011) 70–88. [to verify]
- [EB92] P. Embid, M. Baer, Mathematical analysis of a two-phase continuum mixture theory, *Contin. Mech. Thermodyn.* 4 (1992) 279–312.
- [FL11] T. Flåtten, H. Lund, Relaxation two-phase flow models and the subcharacteristic condition, *Math. Models Methods Appl. Sci.* 21 (2011) 2379–2407.
- [GHS04] T. Gallouët, J.-M. Hérard, N. Seguin, Numerical modeling of two-phase flows using the two-fluid two-pressure approach, *Math. Models Methods Appl. Sci.* 14 (2004) 663–700.
- [GL04] P. Goatin, P.G. LeFloch, The Riemann problem for a class of resonant hyperbolic systems of balance laws, *Ann. Inst. H. Poincaré Anal. Non Linéaire* 21 (2004) 881–902.
- [GM04] H. Guillard, A. Murrone, On the behavior of upwind schemes in the low Mach number limit: II. Godunov type schemes, *Computers & Fluids* 33 (2004) 655–675.
- [GV99] H. Guillard, C. Viozat, On the behaviour of upwind schemes in the low Mach number limit, *Computers & Fluids* 28 (1999) 63–86.
- [H07] J.-M. Hérard, A three-phase flow model, *Math. Comput. Modelling* 45 (2007) 732–755. [pages and exact closure notation to verify]
- [H16] J.-M. Hérard, A class of compressible multiphase flow models, *C. R. Math. Acad. Sci. Paris* 354 (2016) 954–959. [to verify]
- [IH11] M. Ishii, T. Hibiki, *Thermo-Fluid Dynamics of Two-Phase Flow*, 2nd ed., Springer, 2011.
- [IT92] E. Isaacson, B. Temple, Nonlinear resonance in systems of conservation laws, *SIAM J. Appl. Math.* 52 (1992) 1260–1278.
- [K01] A.K. Kapila, R. Menikoff, J.B. Bdzil, S.F. Son, D.S. Stewart, Two-phase modeling of deflagration-to-detonation transition in granular materials: reduced equations, *Phys. Fluids* 13 (2001) 3002–3024.
- [KM82] S. Klainerman, A. Majda, Compressible and incompressible fluids, *Comm. Pure Appl. Math.* 35 (1982) 629–651.
- [KT05] D. Kröner, M.D. Thanh, Numerical solutions to compressible flows in a nozzle with variable cross-section, *SIAM J. Numer. Anal.* 43 (2005) 796–824.
- [LMS04] O. Le Métayer, J. Massoni, R. Saurel, Elaborating equations of state of a liquid and its vapor for two-phase flow models, *Int. J. Therm. Sci.* 43 (2004) 265–276. [to verify; source of the stiffened-gas form only, the parameter values in the scripts are illustrative]
- [LT03] P.G. LeFloch, M.D. Thanh, The Riemann problem for fluid flows in a nozzle with discontinuous cross-section, *Commun. Math. Sci.* 1 (2003) 763–797.
- [Lund12] H. Lund, A hierarchy of relaxation models for two-phase flow, *SIAM J. Appl. Math.* 72 (2012) 1713–1741.
- [MHR16] S. Müller, M. Hantke, P. Richter, Closure conditions for non-equilibrium multi-component models, *Continuum Mech. Thermodyn.* 28 (2016) 1157–1189. [pages and content details to verify]
- [P06] C. Parés, Numerical methods for nonconservative hyperbolic systems: a theoretical framework, *SIAM J. Numer. Anal.* 44 (2006) 300–321.
- [PLA99] J.M. Prausnitz, R.N. Lichtenthaler, E.G. de Azevedo, *Molecular Thermodynamics of Fluid-Phase Equilibria*, 3rd ed., Prentice Hall, 1999.
- [SA99] R. Saurel, R. Abgrall, A multiphase Godunov method for compressible multifluid and multiphase flows, *J. Comput. Phys.* 150 (1999) 425–467.
- [SPA08] R. Saurel, F. Petitpas, R. Abgrall, Modelling phase transition in metastable liquids: application to cavitating and flashing flows, *J. Fluid Mech.* 607 (2008) 313–350.
- [SWK06] D.W. Schwendeman, C.W. Wahle, A.K. Kapila, The Riemann problem and a high-resolution Godunov method for a model of compressible two-phase flow, *J. Comput. Phys.* 212 (2006) 490–526.
- [TT10] S.A. Tokareva, E.F. Toro, HLLC-type Riemann solver for the Baer–Nunziato equations of compressible two-phase flow, *J. Comput. Phys.* 229 (2010) 3573–3604.
- [Tur87] E. Turkel, Preconditioned methods for solving the incompressible and low speed compressible equations, *J. Comput. Phys.* 72 (1987) 277–298.
- [ZS10] X. Zhang, C.-W. Shu, On positivity-preserving high order discontinuous Galerkin schemes for compressible Euler equations on rectangular meshes, *J. Comput. Phys.* 229 (2010) 8918–8934.
