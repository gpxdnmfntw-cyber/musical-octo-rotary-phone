# T9. Wall boiling, two-phase wall friction and interphase closures for the Baer–Nunziato model

Status: draft, revised after the adversarial review of PR #120 (review of 2026-12-16) and the rulings D30, D32, D33, D36 and D73–D76 (ADRs 0030, 0032, 0033, 0036, 0073–0076). Spec: issue #90; plan: `PLAN.md` D5, D6, D15–D17, L4; decisions D20–D22 and the M2 target of PR #97 (`app/apr1400/validation/steady-state.md`); notation and the entropy framework: T2. Consumers: WP-CLOS (issue #92), WP-HS (issue #96), WP-VOL2.
Checks: `docs/theory/checks/t9_*.py` (each prints PASS/FAIL and exits non-zero on failure; `t9_all.py` runs them).
Labels: **Definition**, **Proposition** (proved here), **Proposition (cited)**, **Conjecture**, **Remark**, **Decision** (T9-D*n*; this chapter is the decision authority for the closure set, and each decision names the alternative and the evidence). In the reference list every source is marked *read* (the formula or statement used here was read in that document) or *not read* (bibliographic data verified, content taken from the named secondary source).

Scope: two phases, liquid water $k=1$ and steam $k=2$, pre-CHF upflow in a heated channel or tube bundle, with the conditions of a recirculating U-tube steam generator secondary (6.9 MPa) as the design point. Non-condensable gases exchange no mass (D5) and take the vapour-side closures unchanged. Out of scope and listed in §10: critical heat flux, post-CHF heat transfer, wall condensation, horizontal stratification.

## 0. Summary of decisions

| ID | Decision | Main alternative, and why it was not chosen |
|---|---|---|
| T9-D1 | Wall heat has three channels: liquid sensible, vapour sensible, and a wall evaporation process $\mathsf W$ that creates vapour at the saturation enthalpy $h_2(p_2,T_s)$ with the two-pressure saturation temperature $T_s(p_1,p_2)$ (Def. 2.2, 2.3). Wall contact weights $w_1=\alpha_1/(\alpha_1+\alpha_{\rm dry})$, $w_2=\alpha_2(1-w_1)$. | Vapour created at its bulk enthalpy, or $T_s(p_1)$: both violate the entropy inequality (negative controls, §2). |
| T9-D2 | Convection: the single-phase Nusselt function of WP-HS evaluated with the phase velocity $u_1$ (resp. $u_2$). No Martinelli parameter, no quality. | Chen's $F(X_{tt})$: needs flow quality, is not a function of the local BN state alone, and its usual fit is discontinuous (§3.2). |
| T9-D3 | Nucleate boiling flux $q''_{nb}=B(p)\,(T_w-T_s)_+^{m(p)}$ added to convection without suppression factor. Baseline law: Gorenflo, as printed in [NUREG/IA-0522] for TRACE (read); the law of the M2 gate (D36). Thom and Jens–Lottes behind the same interface; Jens–Lottes is not admissible as the law of the M2 gate (D36); Thom is `not read`, may not be chosen as the law of M1 or M2 while so, and does not hold M2 (D76). | Chen with suppression factor: database $\le35$ bar, under-predicts SG bundle boiling, and would require a negative fouling resistance to meet the DCD coefficient (§3.3, §7.2). |
| T9-D4 | Saturation cap: the part $h_c\psi_\delta(T_w-T_s)$ of the convective flux evaporates liquid at the wall; no onset-of-boiling offset and no net-vapour-generation switch. | All convective heat as liquid sensible heat: 3 K bulk liquid superheat at the channel exit and 1.5 % duty sensitivity to the interphase rate (§6). |
| T9-D5 | Interfacial drag $F=C_i\lvert u_2-u_1\rvert(u_2-u_1)$ with $C_i=\alpha_1\alpha_2g\Delta\rho\,[\alpha_1^2/V_{gj}^2+\alpha_2^2/V_{dj}^2]$: sum of a bubbly/churn and a droplet/annular topology, no regime switch. Bundles: Bestion drift velocity. | Regime map with transition criteria: needs switches; drag on the profile-slip velocity $C_1u_2-C_0u_1$: not entropy-consistent (Prop. 5.2). |
| T9-D6 | Interphase heat and mass transfer in the T2 form $(\mathsf T,\mathsf G)$ with $K^T=H_1H_2/(H_1+H_2)$, $\nu^G=(H_1+H_2)T_s^2/h_{fg}^2$, $e^I=\omega h_{1s}+(1-\omega)h_{2s}$, $\omega=H_2/(H_1+H_2)$; conductances $H_k$ from one length scale $d=c_d\,\ell_{\rm La}$, $c_d=2$. | Two-resistance interface model written directly as sources: equivalent to first order (Prop. 5.4) but its entropy sign is not guaranteed far from equilibrium. |
| T9-D7 | Wall friction $\tau^w_k=-\Phi\,f(Re_k)\,\alpha_k\rho_k\lvert u_k\rvert u_k/(2D_h)$, $f$ the WP-FRIC default `churchill_colebrook` (D33), $\Phi=1$ at M2 as assumption U33 with range 1 to 2 (D36); $\Phi$ is a pluggable smooth multiplier. | Mixture gradient (Lockhart–Martinelli, Friedel, Müller-Steinhagen–Heck) split by $\alpha_k$: violates the per-phase sign in countercurrent flow (Prop. 4.1). They remain available through $\Phi$. |
| T9-D8 | Separator and dryer: a rule on the phase fluxes of the outlets of a volume node (carry-over $y_{co}$, carry-under $y_{cu}$, form loss), not a source term (§8). | A source term that moves mass between phases: not needed and not entropy-neutral. |
| T9-D9 | Validity: pre-CHF, wall hotter than or equal to the saturation temperature for the boiling terms; outside this range the boiling terms vanish smoothly and only convection remains. CHF, post-CHF and wall condensation are not in this chapter. | — |

What the M2 gate needs (§7): no class-P target depends on a T9 closure to first order. The steam flow follows from the energy balance (reproduced to +0.05 %); the cold-leg temperature and the inventory are calibrated (D21 class C) by fouling resistance and downcomer level. The closures decide whether those calibrations are admissible: the fouling resistance left by the DCD evaporator coefficient is $+10.95$ (Gorenflo), $+11.10$ (Thom), $+1.90$ (Jens–Lottes) and $-7.68$ (Chen) in $10^{-6}$ m²K/W (full R15-11 conductivity, rounded once; ADR 0075), and a factor 2 in the drag law moves the inventory by about 1 % of F7. The tube-wall conductivity (49 % of the resistance) matters as much as any closure. Consequences ruled in D36 (ADR 0036): Gorenflo is the law of the M2 gate; Jens–Lottes is not admissible for it (its residual is $+1.90$, $-0.07$, $-3.51$ in the budget and the two sensitivity cases of §7.2; ADR 0036 is read with these figures, ADR 0075) and stays selectable; the gate report gives the fouling resistance with Gorenflo and with Thom, for both single-phase correlations of U31 (extended to the secondary side by D73, ADR 0073) and across the tube-conductivity range of U30; $\Phi=1$ (U33). Every item on the M2 path is listed with its source in §7.5 (D30); Thom is not on the path of a gate and is printed as `not read` (D76, ADR 0076).

## 1. Setting and notation

T2 Definition 1.5 leaves the wall force $\tau^w_k$ [N/m³] and the wall heat $q^w_k$ [W/m³] of each phase open, and T2 Definition 4.1 leaves the rates of the relaxation processes $\mathsf P,\mathsf U,\mathsf T,\mathsf G$ open. This chapter closes $\tau^w_k$, $q^w_k$, adds one wall process $\mathsf W$, and gives the rates of $\mathsf U_{12},\mathsf T_{12},\mathsf G_{12}$. The pressure relaxation rate is not a T9 closure (T2 §4, Prop. 4.5).

Symbols: $a_w=P_h/A$ heated wall area per unit fluid volume, $D_h$ hydraulic diameter, $T_w$ wall surface temperature (the trace of the wall solution, T5 §9), $u_r=u_2-u_1$, $\Delta\rho=\rho_1-\rho_2$, $\theta_k=T_k-T_s$, subscript $s$ for a phase state at $T_s$ and its own pressure, $h_{fg}=h_{2s}-h_{1s}$, $\ell_{\rm La}=\sqrt{\sigma/(g\Delta\rho)}$, $x_+=\max(x,0)$. Fluxes per unit wall area carry a double prime. Entropy production is per unit volume, in W/(m³K).

**Requirements on every closure** (from T2, D6, and from D15 and D16: closures are evaluated at collocation nodes inside a Newton iteration that runs with KINSOL's default tolerances):
- (R-E) each source, or each named group of sources, has non-negative entropy production for every admissible state, not only near equilibrium;
- (R-S) $C^1$ with locally Lipschitz derivative in the BN state and $T_w$; no branch on a regime variable;
- (R-V) every sink of phase $k$ is $O(\alpha_k)$ (T2 Prop. 4.5 and the remark after it), so that $\alpha_{\min}$ is not a result;
- (R-L) local: a function of the node state, $T_w$ and geometry, evaluated once per node (T5 Prop. 9.1). No flow quality, no inlet or history quantities.

## 2. Wall heat: channels and entropy

**Proposition 2.1 (proved here).** A sensible wall heat $q^w_k=a_wq''_k$ into phase $k$ from a wall at $T_w$ produces $a_wq''_k(1/T_k-1/T_w)$ in fluid plus wall. It is non-negative iff $q''_k(T_w-T_k)\ge0$. In particular a convective law written with $T_w-T_s$ instead of $T_w-T_k$ is not admissible for a superheated liquid.

*Proof.* T2 Lemma 2.1 gives $q^w_k/T_k$ in the phase; the wall surface loses $q^w_k/T_w$. ∎ *Checked* (`t9_entropy.py`, with the negative control: $-5.7\times10^{-2}$ W/m²K).

**Definition 2.2 (two-pressure saturation temperature).** $T_s(p_1,p_2)$ is the root of $g_1(p_1,T)=g_2(p_2,T)$. It is smooth, with
$$\frac{\partial T_s}{\partial p_1}=-\frac{v_{1s}}{s_{2s}-s_{1s}},\qquad \frac{\partial T_s}{\partial p_2}=\frac{v_{2s}}{s_{2s}-s_{1s}},$$
and reduces to the saturation temperature for $p_1=p_2$. *Checked* (`t9_smoothness.py`): $-4.9986\times10^{-7}$ and $1.0227\times10^{-5}$ K/Pa at 6.895 MPa against finite differences.

**Definition 2.3 (wall evaporation process $\mathsf W$).** With rate $\Gamma_w\ge0$ [kg/m³s]: liquid leaves at its bulk state $(h_1,u_1)$; vapour is created at $h_{2s}=h_2(p_2,T_s)$ with velocity $u_1$; the wall supplies $\Gamma_w(h_{2s}-h_1)$. At fixed $\alpha$:

| Row | Liquid | Vapour |
|---|---|---|
| mass | $-\Gamma_w$ | $+\Gamma_w$ |
| momentum | $-\Gamma_wu_1$ | $+\Gamma_wu_1$ |
| total energy | $-\Gamma_w(h_1+\tfrac12u_1^2)$ | $+\Gamma_w(h_{2s}+\tfrac12u_1^2)$ |

The rate follows from the evaporation heat flux $q''_e$ of Def. 3.3: $\Gamma_w=a_wq''_e/(h_{2s}-h_1)$. Mixture mass and momentum are conserved; the mixture energy gains exactly the wall heat $a_wq''_e$.

**Proposition 2.4 (proved here; entropy of $\mathsf W$).** Assume each phase is thermodynamically stable ($c_p>0$ along the isobar between its bulk state and its state at $T_s$) and $h_{2s}>h_1$. Then the production of $\mathsf W$ in fluid plus wall satisfies
$$\sigma_W\ \ge\ \Gamma_w(h_{2s}-h_1)\Big(\frac1{T_s}-\frac1{T_w}\Big)+\Gamma_w\frac{(u_1-u_2)^2}{2T_2},$$
which is non-negative for $T_w\ge T_s$, for any liquid subcooling or superheat, vapour superheat, slip and pressure difference. With a surrogate EOS the stability assumption holds for `in_table` states; the bound is claimed for those only (`extended` states can have $c_v\le0$ or $(\partial p/\partial\rho)_T\le0$; §9, WP-CLOS item 2).

*Proof.* By the derivatives of the entropy listed after T2 Def. 4.1, the liquid entropy changes by $-\Gamma_ws_1$, the vapour entropy by $\Gamma_w[h_{2s}-g_2+\tfrac12(u_1-u_2)^2]/T_2$, the wall by $-\Gamma_w(h_{2s}-h_1)/T_w$. Since $s_k(h)$ at fixed $p_k$ is concave with slope $1/T_k$: $(h_{2s}-g_2)/T_2=s_2+(h_{2s}-h_2)/T_2\ge s_{2s}$ and $s_1\le s_{1s}+(h_1-h_{1s})/T_s$. By Def. 2.2, $s_{2s}-s_{1s}=(h_{2s}-h_{1s})/T_s$. Adding gives the bound. ∎

*Checked* (`t9_entropy.py`, IAPWS-IF97 including metastable states, 4000 random states with $p_2-p_1$ up to $\pm2$ bar): minimum production $1.8\times10^{-7}\ge0$ and never below the bound. Negative controls: vapour created at its bulk enthalpy with $T_2=T_s+30$ K and $T_w=T_s+0.02$ K gives $-5.55$ (per unit $\Gamma_w$); $T_s$ evaluated at $p_1$ alone with $p_2-p_1=2$ bar (the two temperatures differ by 2.04 K) gives $-4.87$.

**Remark 2.5.** The created vapour enters at $(h_{2s},u_1)$, not at the bulk vapour state. The difference is mixed into the vapour irreversibly; this is where the two positive remainders of the proof come from. For a trace vapour phase the created vapour sets the intensive state, which is bounded.

## 3. Wall heat partition

### 3.1 Wall contact weights

**Definition 3.1.** $\alpha_{\rm dry}=4\delta_c/D_h$ with the film thickness $\delta_c=25$ µm, and
$$w_1=\frac{\alpha_1}{\alpha_1+\alpha_{\rm dry}},\qquad w_2=\alpha_2\,(1-w_1).$$
$w_1$ is the wetted fraction of the wall: the wall is wetted as long as the liquid would cover it with a film thicker than $\delta_c$. $w_1=O(\alpha_1)$, $w_2=O(\alpha_2)$, both rational in $\alpha$, $w_1+w_2\le1$. For $D_h=18.3$ mm, $\alpha_{\rm dry}=5.5\times10^{-3}$. The value 25 µm is the TRACE film-breakdown thickness of the annular-film model [NUREG/IA-0522, §5, p. 62: below it the film is considered to break into rivulets], used here for wall heat. In TRACE it sets the wetted fraction of an annular film for interfacial drag and wall friction, not for heat transfer; this chapter borrows the number as the regularisation scale of $w_1$ for (R-V). It is a chosen constant (reported, §10), not a dry-out model.

### 3.2 Convection (T9-D2)

$q''_{c,k}=w_kh_{c,k}(T_w-T_k)$ with $h_{c,k}=Nu(Re_k,Pr_k)\,k_k/D_h$, $Re_k=\rho_k\lvert u_k\rvert D_h/\mu_k$. $Nu$ is the single-phase function owned by WP-HS (`stdg::heat::nusselt`, PR #118, D32). T9 requires that it be $C^1$ on $Re\ge0$ with $dNu/dRe(0)=0$ and $Nu(0)=Nu_{\rm lam}>0$. The slope condition is needed for (R-S): $Re_k=\rho_k\lvert u_k\rvert D_h/\mu_k$, so $h_{c,k}$ is $C^1$ at $u_k=0$ only if $Nu'(0)=0$; otherwise $\partial h_{c,k}/\partial u_k$ jumps by $2Nu'(0)\rho_kk_k/\mu_k$ across $u_k=0$, and the convective flux does not vanish there because $Nu(0)>0$. The function of #118 meets it (constant $Nu_{\rm lam}$ below `re_laminar`), as does the stand-in of the checks ($d/dRe\propto Re^{1.4}$). On the secondary side at M2 both phase channels use Dittus–Boelter with $n=0.4$, multiplier 1, $Nu_{\rm lam}=48/11$ and the bounds 2300 and $10^4$: assumption U31 as extended by D73 (ADR 0073), with Gnielinski as the sensitivity case on all surfaces together; details in §9. Because the liquid velocity rises as vapour is produced, the liquid coefficient rises with void without any two-phase factor. At $G=630$ kg/m²s and 6.895 MPa the resulting enhancement over the liquid-only value, against Chen's $(1-x)^{0.8}F$, is 1.21/1.02, 1.51/1.33, 2.02/1.75, 3.10/2.42, 4.20/2.97 at $x=0.02,0.05,0.1,0.2,0.3$ (`t9_correlations.py`): the same trend, up to 41 % higher. The convective part carries 1.2 % of the channel duty per 30 % change (§6), so this difference is not resolved at the 1 % level by the M2 targets. The Butterworth fit of Chen's $F$ printed in [NUREG/IA-0522] has a value jump ($4.9\times10^{-4}$) and a slope jump ($0\to2.35$) at $1/X_{tt}=0.1$ (negative control in `t9_smoothness.py`).

### 3.3 Nucleate boiling (T9-D3)

**Definition 3.2.** $q''_{nb}=B(p_2)\,(T_w-T_s)_+^{m(p_2)}$ per unit wetted wall area, with one of

| Law | $B$, $m$ | Source and range |
|---|---|---|
| Gorenflo (baseline) | $h=h_0F_P(q''/q_0)^n$, $h_0=5600$ W/m²K, $q_0=20$ kW/m², $F_P=1.73p_r^{0.27}+(6.1+0.68/(1-p_r))p_r^2$, $n=0.9-0.3p_r^{0.15}$; hence $m=1/(1-n)$, $B=(h_0F_P/q_0^n)^m$ | pool boiling of water; *read* as printed in [NUREG/IA-0522], eqs. (3.18)–(3.23), for TRACE (sufficient under D30, ADR 0030 §3); the original (VDI Heat Atlas) not read. No pressure range of validity is given there, and none is claimed here |
| Thom | $\Delta T=22.65\,(q''/{\rm MW\,m^{-2}})^{1/2}e^{-p/87\,{\rm bar}}$, $m=2$ | SI form from secondary sources; *not read* (D30): a comparison law, reported at M2 next to Gorenflo (D36), not the law of the gate |
| Jens–Lottes | $\Delta T[{}^\circ{\rm F}]=60\,(q''/10^6\,{\rm Btu\,h^{-1}ft^{-2}})^{1/4}e^{-p/900\,{\rm psia}}$, $m=4$ | [JL51] read; data 85–2500 psia, scatter about $\pm5$ °F |

$m\ge2.61$, $2$, $4$ respectively over 1–15 MPa (`t9_smoothness.py`), so $q''_{nb}$ is $C^1$ with Lipschitz derivative at the onset. The exact SI conversion of Jens–Lottes gives 9.209 K at 1 MW/m², 62 bar; the textbook constants (25, 62) give 9.197 K.

Evidence for the choice, at 6.895 MPa (`t9_correlations.py`), boiling coefficient $q''/\Delta T$ in kW/m²K:

| $q''$ [kW/m²] | Gorenflo | Thom (`not read`) | Jens–Lottes | Forster–Zuber (Chen, $S=1$) |
|---|---|---|---|---|
| 50 | 19.8 | 21.8 | 12.8 | 20.6 |
| 131.6 (SG mean, F1/area) | 37.1 | 35.4 | 26.5 | 33.4 |
| 300 | 63.3 | 53.4 | 49.2 | 50.6 |

The law of the gate (Gorenflo, read) and two comparison laws (Thom, not read; Forster–Zuber with $S=1$, as printed in [Chen62]) agree within 11 % at the SG mean flux. Jens–Lottes is 29 % lower; the SG flux is at the low end of its data. With Chen's suppression factor ($S=0.14$ at $x=0.15$) the coefficient falls from 43.1 to 23.7 kW/m²K (convection included). [NUREG/IA-0106] (read) reports for RELAP5/MOD2, which uses Chen in the SG bundle, that the boiling coefficient is under-predicted, that the plant models needed more heat transfer area or a lower secondary pressure to match plant data, and cites an analysis in which Thom, Jens–Lottes and Rohsenow–Bergles fall within the plant uncertainty and Chen with $S=1$ agrees well. Chen's own water data cover 8–505 psia [Chen62] (read). §7.2 adds a test that is independent of these reports: only the laws without suppression leave a non-negative fouling resistance under the DCD coefficient.

**Decision T9-D3.** Total wetted-wall flux $=h_c(T_w-T_1)+q''_{nb}$, plain superposition, Gorenflo as baseline. The law is a run-time choice among the three; results at M2 are reported with the law named. Under D36 the M2 gate uses Gorenflo; the fouling resistance is also reported with Thom, printed as a comparison column labelled `not read` (D76: Thom is not on the path of a gate and does not hold M2); Jens–Lottes is not admissible for the gate.

### 3.4 Partition with saturation cap (T9-D4)

**Definition 3.3.** With $\psi_\delta(x)=x_+^2/(x_++\delta)$ and $\delta=8\sigma T_sh_{c,1}/(k_1h_{fg}\rho_2)$:
$$q''_1=w_1h_{c,1}\big[(T_w-T_1)-\psi_\delta(T_w-T_s)\big],\qquad q''_e=w_1\big[B\,(T_w-T_s)_+^m+h_{c,1}\,\psi_\delta(T_w-T_s)\big],\qquad q''_2=w_2h_{c,2}(T_w-T_2).$$
$q''_1$, $q''_2$ are sensible heat (Prop. 2.1) and $q''_e$ drives $\mathsf W$ (Def. 2.3). The total flux to the wetted wall is $w_1[h_{c,1}(T_w-T_1)+q''_{nb}]$, independent of $\psi$.

$\psi_\delta$ is $C^1$, $0\le\psi_\delta(x)\le x_+$, and $\psi_\delta(x)\to x-\delta$. Its meaning: the liquid at the wall cannot be heated beyond saturation by a wall above saturation; the convective heat that would do so evaporates liquid at the wall. $\delta$ is the Davis–Anderson onset superheat for a saturated liquid under convective flux $h_c\Delta T$. Source, *read*: [Forrest16], eq. (17), prints the Davis–Anderson onset as $q''_{ONB}=k_lh_{fg}\rho_v(T_w-T_{sat})^2/(8\sigma T_{sat}[1+\cos\theta])$ (high pressure or low surface tension; optimum cavity present); the original [Davis–Anderson 1966] was not read. With the contact angle $\theta=90°$ (hemispherical bubble, the case Davis and Anderson consider the most stable, as reported in [Forrest16]) and $q''_{ONB}=h_c\Delta T$ the onset superheat is $\Delta T=8\sigma T_sh_c/(k_1h_{fg}\rho_2)=\delta$. The contact angle is an assumption of this chapter: the general form is $\delta(1+\cos\theta)$, so a wetting surface ($\theta<90°$) raises $\delta$ by up to a factor 2. It does not change the total wall flux (Def. 3.3 is independent of $\psi$); it moves at most $w_1h_{c,1}\delta$ between the liquid channel and $\mathsf W$. $\delta$ is 0.03–0.04 K in the SG bundle, and the derivative of $\psi_\delta$ changes from 0 to 1 over a few $\delta$ (Lipschitz constant $2/\delta$).

**Proposition 3.4 (proved here).** For any $\psi\in[0,(T_w-T_s)_+]$ the group (liquid sensible heat, $\mathsf W$) of Def. 3.3 has non-negative production. The liquid term alone can be negative.

*Proof.* Per unit $a_ww_1$, by Prop. 2.1 and 2.4 the production is at least $P=h_c[(T_w-T_1)-\psi](T_w-T_1)/(T_1T_w)+(B\Delta T_+^m+h_c\psi)(T_w-T_s)/(T_sT_w)$. If $\psi=0$ or $T_w\le T_1$ or $\psi\le T_w-T_1$, each term is non-negative. Otherwise $0<a:=T_w-T_1<\psi\le b:=T_w-T_s$, so $T_1>T_s$ and $(\psi-a)a/T_1\le\psi b/T_s$. ∎ *Checked* (`t9_entropy.py`): 4000 states, bound $\ge0$ throughout while the liquid term alone is negative in 455.

**Remark 3.5 (onset and net vapour generation).** There is no onset offset: at the Davis–Anderson onset superheat for the full flux (0.358, 0.580, 0.876 K at 50, 132, 300 kW/m²) the Gorenflo flux is 0.39, 0.58, 0.83 % of the wall flux, so starting the law at zero superheat changes the wall flux by less than 1 %. This is a deviation from the source form: TRACE subtracts the Gorenflo flux at the onset temperature, $q''_{nb}=q''_{\rm Gorenflo}(T_w)-q''_{\rm Gorenflo}(T_{ONB})$ with a Basu onset [NUREG/IA-0522, eq. (3.25)]; T9 does not, because the subtraction needs $T_{ONB}$ as a switch point and the difference is below 1 % of the wall flux at SG conditions. There is no net-vapour-generation criterion: in subcooled liquid the vapour created by $\mathsf W$ condenses through the interphase process of §5, and the void that survives is the balance of the two. **Conjecture 3.6.** This balance reproduces the measured point of net vapour generation (Saha–Zuber) within the scatter of that correlation. Not tested here; it matters for subcooled-boiling void in a core (L5b), not for the SG at M2, where the bundle inlet subcooling is a few kelvin.

**Decision T9-D4**, with its evidence in §6: without the cap the liquid carries 3.03 K of bulk superheat at the channel exit and the duty changes by 1.5 % for a factor 10 in the interphase rate; with the cap, 0.075 K and 0.2 %.

## 4. Wall friction (T9-D7)

**Definition 4.1.** $\tau^w_k=-\Phi\,f(Re_k)\,\dfrac{\alpha_k\rho_k\lvert u_k\rvert u_k}{2D_h}$, $Re_k=\rho_k\lvert u_k\rvert D_h/\mu_k$, $f$ the Darcy friction factor `churchill_colebrook` of WP-FRIC, the default of D33 and the same function for T9-D7: Churchill's interpolation with the exact Colebrook solution as turbulent asymptote, $f\to64/Re$ with $\varphi'(0)=0$, and within $5\times10^{-10}$ of Colebrook for $Re\ge10^4$ and $9\times10^{-4}$ for $Re\ge4000$ (PR #119, ADR 0033 E1). Its deviation from Colebrook is therefore not a modelling error at the 1 % level. The checks of this chapter use the same function (`t9_common.churchill_colebrook`, the scheme of `stdg::euler::friction_phi`; $5.1\times10^{-10}$ from Colebrook with $c=3.71$ for $Re\ge10^4$, smooth wall, in `t9_correlations.py`), and the table below is computed with it (ADR 0074 §4, ADR 0075). Churchill 1977 as published (`churchill_1977`, selectable; `churchill_darcy` in the checks, as printed in [NUREG/IA-0522]) deviates from Colebrook by up to 0.64 % for smooth pipe, 0.70 % at $\varepsilon/D=10^{-5}$ and 0.95 % at $\varepsilon/D=10^{-3}$ ($Re=10^4$) on $10^4\le Re\le10^7$. $\Phi\ge0$ is a smooth function of the state, $\Phi=1$ at M2 (D36).

**Proposition 4.2 (proved here).** (a) $-u_k\tau^w_k\ge0$ for each phase separately, which is the constraint of T2 (P9, Lemma 2.1), for any $\Phi\ge0$ and any flow direction of each phase. (b) $\tau^w_k=O(\alpha_k)$. (c) $\tau^w_k$ is $C^1$ at $u_k=0$ with slope $-32\Phi\alpha_k\mu_k/D_h^2$. (d) A mixture friction force $F_w$ that opposes the mixture mass flux, distributed as $\tau^w_k=\alpha_kF_w$, violates (a) for the phase that flows against the mixture.

*Proof.* (a)–(c) by inspection; $f\to64/Re$. (d) $-u_k\alpha_kF_w<0$ when $u_k$ and the mixture flux have opposite signs. ∎ *Checked* (`t9_entropy.py`, `t9_smoothness.py`): countercurrent example $(9.72,-51.84)$ W/m³; slope $-6.13112$ N s/m⁴ on both sides.

With equal velocities the law is the homogeneous model. With slip it gives the following two-phase multiplier $\phi_{lo}^2$ (6.895 MPa, $G=630$ kg/m²s, $D_h=18.3$ mm, void from the drift-flux relation of §5; friction factor `churchill_colebrook` in every column; `t9_correlations.py`). The last three columns are written from textbook forms; their originals were not read.

| $x$ | $\alpha_2$ | T9-D7, $\Phi=1$ | homogeneous | Lockhart–Martinelli–Chisholm, $C=20$ | Müller-Steinhagen–Heck | Friedel |
|---|---|---|---|---|---|---|
| 0.02 | 0.229 | 1.23 | 1.37 | 3.31 | 1.56 | 2.06 |
| 0.05 | 0.435 | 1.57 | 1.91 | 6.05 | 2.39 | 3.06 |
| 0.10 | 0.626 | 2.17 | 2.78 | 9.99 | 3.74 | 4.39 |
| 0.20 | 0.806 | 3.50 | 4.40 | 16.42 | 6.35 | 6.62 |
| 0.30 | 0.883 | 4.90 | 5.92 | 21.32 | 8.90 | 8.72 |

The baseline is 55–79 % of Müller-Steinhagen–Heck: a documented low bias. A wetted-wall variant that charges all friction to the liquid at its phase velocity gives 1.54 to 25.7 over the same range and was rejected. **Decision T9-D7:** baseline $\Phi=1$; $\Phi$ is the place where a mixture correlation enters, as $\Phi=\phi^2_{\rm corr}/\phi^2_{\Phi=1}$ evaluated from the local state, which keeps Prop. 4.2. For the SG bundle at M2 the choice is ruled in D36 (ADR 0036): $\Phi=1$, not calibrated, assumption U33 of `steady-state.md` §5 with the range 1 to 2 as a constant multiplier (the upper end covers the low bias above, $1/0.55=1.8$); the gate report gives the recirculation ratio, the bundle mass and the calibrated level at both ends. A mixture correlation enters through $\Phi$ only after its source has been read (D30) and by a recorded decision.

## 5. Interphase closures

### 5.1 Drag and flow regime (T9-D5)

**Definition 5.1.** Force on the liquid $F=C_i\lvert u_r\rvert u_r$ (on the vapour $-F$), work velocity the temperature-weighted $V_{12}$ of T2 §4.1, i.e. the $\mathsf U_{12}$ process with $K^U=C_i\lvert u_r\rvert$, and
$$C_i=\alpha_1\alpha_2\,g\Delta\rho\left[\frac{\alpha_1^2}{V_{gj}^2}+\frac{\alpha_2^2}{V_{dj}^2}\right],$$
$$V_{gj}=0.188\sqrt{gD_h\Delta\rho/\rho_2}\ \ \text{(bundles, Bestion)},\qquad V_{gj}=\sqrt2\,(\sigma g\Delta\rho/\rho_1^2)^{1/4}\ \ \text{(pipes)},\qquad V_{dj}=\sqrt2\,(\sigma g\Delta\rho/\rho_2^2)^{1/4}.$$

The two terms are the two topologies: vapour dispersed in liquid (bubbly, churn) and liquid dispersed in or pushed by vapour (annular, droplet). Each is the unique quadratic drag that reproduces its drift-flux relation in fully developed flow without wall shear, where the drag equals $\alpha_1\alpha_2g\Delta\rho$: $u_r=V_{gj}/\alpha_1$ for the first and $u_r=V_{dj}/\alpha_2$ for the second. Adding the resistances gives the drift velocity
$$\alpha_1u_r=\frac{\alpha_1}{\sqrt{\alpha_1^2/V_{gj}^2+\alpha_2^2/V_{dj}^2}},$$
which tends to $V_{gj}$ as $\alpha_2\to0$ and to $\alpha_1V_{dj}$ as $\alpha_1\to0$. The form is symmetric under exchange of the phases, rational in $\alpha$, and the crossover ($\alpha_1/V_{gj}=\alpha_2/V_{dj}$) is at $\alpha_2\approx0.69$ for the bundle at 6.9 MPa. No transition criterion appears. The Bestion value was read in [RELAP7] (original not read); the Ishii drift velocities in [Ishii77] (read), where the droplet form is the churn-turbulent expression with the gas as the continuous phase. Using it as the annular-end resistance is a modelling choice of this chapter, not a result of [Ishii77], and it is not validated against annular-flow void data (§10).

**Proposition 5.2 (proved here).** (a) The drag of Def. 5.1 produces $C_i\lvert u_r\rvert^3\,2/(T_1+T_2)\ge0$ (T2 Prop. 4.3) and is $C^1$ at $u_r=0$. (b) A drag proportional to the profile-slip velocity $C_1u_2-C_0u_1$ with $C_0\ne1$ (the two-fluid form of a drift-flux relation with distribution parameter) has negative production whenever that velocity and $u_r$ have opposite signs.

*Proof.* (a) T2 Prop. 4.3 with $b=T_2/(T_1+T_2)$. (b) The production is $F\,u_r$ times a positive factor, and $F$ has the sign of $C_1u_2-C_0u_1$. ∎ *Checked* (`t9_entropy.py`): with $C_0=1.2$, $u_1=2.0$, $u_2=2.2$ m/s the profile-slip velocity is $-0.49$ m/s and the production $-0.46$.

Consequence: $C_0=1$ in the closure. A distribution effect cannot be put into a local, entropy-consistent drag of a one-dimensional two-fluid model; for bundles the Bestion relation has $C_0=1$ by construction, which is one reason for choosing it.

**Drift-flux consistency (separate check).** The steady channel of §6 gives void fractions within 0.009 of $\alpha=j_g/(j+V_{gj}^{\rm eff}(\alpha))$ at four stations (0.533/0.539, 0.698/0.706, 0.790/0.799, 0.847/0.855); the remaining difference is wall friction and acceleration, which the drift-flux relation omits.

### 5.2 Heat and mass transfer (T9-D6)

**Definition 5.3 (conductances).** One length scale $d=c_d\,\ell_{\rm La}$ with $c_d=2$, interfacial area density $a_i=6\alpha_1\alpha_2/d$, and for each phase
$$H_k=a_i\,Nu_k\,k_k/d,\qquad Nu_k=\alpha_k\,Nu_{\rm ext}(Re_k,Pr_k)+(1-\alpha_k)\,Nu_{\rm int},$$
$$Nu_{\rm ext}=\big(16+(0.36\,Pr^{2/3}Re)^2\big)^{1/4},\quad Re_k=\rho_k\lvert u_r\rvert d/\mu_k,\qquad Nu_{\rm int}=2\pi^2/3 .$$
$Nu_{\rm ext}$ is the power-4 mean of the conduction limit 2 and $0.6Re^{1/2}Pr^{1/3}$. Source, *read*: [RELAP7] prints $Nu=2.0+0.6Re^{1/2}Pr^{1/3}$ for liquid–bubble interfacial heat transfer (eq. 144, the Ranz–Marshall form, after the TRACE manual) and the bubble diameter $d=2\ell_{\rm La}$ (eq. 141), which is the $c_d=2$ used here; TRACE bounds that diameter by $10^{-4}$ m and $0.9D_h$ (eq. 142), and T9 does not apply the bounds. The Ranz–Marshall original was not read. The two limits are those of the source; the power-4 mean is this chapter's choice, because the sum $2+0.6Re^{1/2}Pr^{1/3}$ has an unbounded derivative in $u_r$ at $u_r=0$ (R-S), while the mean is analytic in $u_r$ (it depends on $u_r^2$) and approaches the sum at both limits; in between it lies below the sum by up to 41 % (where both terms equal 2, $1-2^{1/4}/2$). The duty sensitivity to the interphase conductances is 0.2 % per decade (§6), so this deviation from the source form does not reach the 1 % level; it is listed in §7.5. $Nu_{\rm int}=2\pi^2/3$ is derived below (Remark 5.3a). The weights $\alpha_k$, $1-\alpha_k$ are the probabilities that phase $k$ is the continuous or the dispersed one, consistent with §5.1. $H_k=O(\alpha_1\alpha_2)$. $c_d=2$ is the value of the source that was read and is reported (§7).

**Remark 5.3a (derivation of $Nu_{\rm int}$).** In a sphere of radius $R$ whose surface is held at the interface temperature, the temperature excess $\theta$ obeys $\partial_t\theta=\kappa\Delta\theta$, $\theta(R)=0$. Its slowest mode is $\theta=A\,\sin(\pi r/R)/(r/R)\,e^{-\pi^2\kappa t/R^2}$, which every initial profile approaches. For it the energy balance $\rho cV\,d\bar\theta/dt=-hA_s\bar\theta$ with $V/A_s=R/3$ gives $h=\rho c\,(R/3)\,\pi^2\kappa/R^2=\pi^2k/(3R)$, i.e. $Nu=h\,(2R)/k=2\pi^2/3\approx6.58$, based on the diameter and the mean temperature (equivalently: surface flux $-k\theta'(R)=\pi kA/R$, mean $\bar\theta=3A/\pi$). This is the conduction limit for the dispersed phase; it neglects internal circulation, which only raises the value. *Checked* (`t9_correlations.py`, quadrature of the mode: $2\pi^2/3$ to $10^{-8}$).

**Proposition 5.4 (proved here; mapping to T2).** Use the T2 processes $\mathsf T_{12}$ with $Q=K^T(T_2-T_1)$ and $\mathsf G_{12}$ with $\Gamma_{12}=\nu X^G$ (mass into the liquid), and
$$K^T=\frac{H_1H_2}{H_1+H_2},\qquad\nu=\frac{(H_1+H_2)\,T_s^2}{h_{fg}^2},\qquad e^I=\omega h_{1s}+(1-\omega)h_{2s},\quad\omega=\frac{H_2}{H_1+H_2}.$$
Then: (a) the production is $K^T(T_2-T_1)^2/(T_1T_2)+\nu(X^G)^2\ge0$ for every state. (b) At zero slip the evaporation rate is exactly
$$-\Gamma_{12}=\frac{T_s}{h_{fg}}\Big(\frac{H_1\theta_1}{T_1}+\frac{H_2\theta_2}{T_2}\Big)-\nu\,(d_1-d_2),\qquad d_k=(s_k-s_{ks})-\frac{h_k-h_{ks}}{T_k}\ \ge0,$$
with $d_k=O(\theta_k^2)$. (c) To first order in $\theta_1,\theta_2$ the sensible heat drawn from phase $k$ is $H_k\theta_k$ and $-\Gamma_{12}h_{fg}=H_1\theta_1+H_2\theta_2$: the two-resistance interface model with the interface at $T_s$.

*Proof.* (a) T2 Prop. 4.3. (b) In (4.4) of T2 write $g_k=h_k-T_ks_k$ and $s_k=s_{ks}+(h_k-h_{ks})/T_k+d_k$; then $X^G=(e^I-h_{1s})/T_1-(e^I-h_{2s})/T_2-(s_{2s}-s_{1s})+d_1-d_2=-(h_{fg}/T_s)[(1-\omega)\theta_1/T_1+\omega\theta_2/T_2]+d_1-d_2$, using Def. 2.2. $d_k\ge0$ by concavity of $s_k(h)$. (c) Linearise (b); the liquid loses $Q$-heat $K^T(\theta_1-\theta_2)$ and $-\Gamma_{12}(e^I-h_1)\approx(1-\omega)(H_1\theta_1+H_2\theta_2)$, which sum to $H_1\theta_1$; likewise for the vapour. ∎

*Checked* (`t9_entropy.py`): first-order agreement $1.1\times10^{-4}$ at 0.01 K; identity (b) to $2\times10^{-11}$; $0\le d_k\le1.05\,c_p\theta^2/(2T_s^2)$; production $\ge0$ in 3000 states.

**Remark 5.5 (why saturation enthalpies in $e^I$, and the limit of the mapping).** With bulk enthalpies in $e^I$ the linear response deviates by 23 % and a superheated vapour gives mass transfer in the wrong direction; this was the first form tried. The mapping is first-order accurate. Far from equilibrium the remainder $\nu(d_1-d_2)$ grows quadratically, and for a strongly superheated vapour with $H_1\gg H_2$ it is not small against the leading term. This regime (post-CHF, blowdown) is outside T9-D9 and is an open item for L5b/L8.

**Limits.** $H_k\to\infty$: $T_1=T_2=T_s$ and $\Gamma$ follows from the energy balance (thermal equilibrium). Additionally $C_i\to\infty$: $u_1=u_2$ (homogeneous equilibrium model). Both limits are approached monotonically in the channel problem (§6). The closures are finite, so these limits are stiff sources in the implicit slab.

## 6. Heated-channel problem

`t9_channel.py` integrates the steady BN equations in the limit of instantaneous pressure relaxation, $y(z)=(\alpha_2,p,u_1,u_2,T_1,T_2)$, with all closures of §2–5 and IAPWS-IF97, upward from a subcooled inlet carrying $\alpha_{\min}$ of vapour. Geometry: a triangular subchannel of 19.05 mm tubes at 25.4 mm pitch (the pitch is assumed, not a DCD value read), $D_h=18.29$ mm, $a_w=218.7$ m⁻¹, 9.7 m, $G=630$ kg/m²s (assumed), 6.95 MPa, 5 K subcooling. It is a representative bundle channel, not the APR1400 model.

Reference solutions and results:
- Exact balances: total mass flux, total energy flux (inlet + wall heat − potential energy), mixture momentum: relative errors $1.5\times10^{-11}$, $7.0\times10^{-11}$, $1.6\times10^{-13}$.
- Equilibrium quality of the energy balance at imposed flux: exit quality 0.2767 against 0.2770; the difference is $2.1\times10^{-4}$, $1.0\times10^{-4}$, $1.8\times10^{-5}$ for interphase conductances $\times1,10,100$, and the exit liquid superheat 0.075, 0.038, 0.007 K. Exit void 0.862, slip ratio 1.26, wall superheat 3.1 to 2.7 K.
- Drift-flux relation: §5.1.
- $\alpha_{\min}=10^{-4},10^{-6},10^{-8}$: fluid mass changes by $3.4\times10^{-5}$, exit quality by $4.8\times10^{-6}$.
- Alternative of T9-D4 (no cap): exit liquid superheat 3.03 K, quality deficit $8.0\times10^{-3}$.

Sensitivities with the primary temperature imposed ($T_p-T_s=17$ K through the primary film and tube wall). Reference: mean flux 143.4 kW/m², exit quality 0.303, mean void 0.6245, fluid mass 2923.8 kg per m² of flow area, pressure drop 38.03 kPa.

| Change | Duty | Exit quality | Mean void | Fluid mass | Pressure drop |
|---|---|---|---|---|---|
| boiling law Thom (`not read`) | +0.21 % | +0.0007 | +0.0002 | −0.05 % | −0.0 % |
| boiling law Jens–Lottes | −6.98 % | −0.0223 | −0.0205 | +4.79 % | +2.1 % |
| convective coefficient ×0.7 | −1.19 % | −0.0037 | −0.0012 | +0.29 % | −0.0 % |
| convective coefficient ×1.3 | +1.13 % | +0.0035 | +0.0012 | −0.30 % | −0.0 % |
| interphase conductances ×0.1 | +0.18 % | +0.0005 | +0.0061 | −1.33 % | −0.9 % |
| interphase conductances ×10 | −0.09 % | −0.0002 | −0.0081 | +1.79 % | +1.3 % |
| interfacial drag ×0.5 | −0.17 % | −0.0005 | −0.0213 | +4.97 % | +2.7 % |
| interfacial drag ×2 | +0.14 % | +0.0004 | +0.0159 | −3.72 % | −1.9 % |
| wall friction ×2 | +0.10 % | +0.0005 | −0.0036 | +0.83 % | +17.5 % |
| mass flux ×0.9 | −0.23 % | +0.0346 | +0.0211 | −4.96 % | −6.4 % |
| no cap (alternative of T9-D4) | −2.55 % | −0.0161 | −0.0174 | +3.68 % | +1.7 % |
| no cap, conductances ×10 | −1.03 % | −0.0069 | −0.0128 | +2.78 % | +1.6 % |

Reading: the duty depends on the boiling law (7 % between the laws) and weakly on everything else; the fluid mass depends on drag, on the boiling law through the quality, and on the circulation flow; the pressure drop depends on wall friction. With the cap the interphase rate is not a duty parameter (0.2 % per decade); without it, it is (1.5 % per decade).

## 7. What the M2 targets need

`t9_sg_budget.py`: zero-dimensional estimates with the DCD values F1–F13 of `steady-state.md`. Values that are not DCD values are marked there as assumed: tube conductivity, tube pitch, bundle mass flux. The tube conductivity of the model is the alloy 690 series of `stdg::heat` (assumption U30, ± 5 %, D32 §4); 17.3 W/mK is the value of this estimate only (Alloy 690 near 300 °C, from a search-result snippet of the manufacturer's bulletin, not read) and is not an input; ADR 0023 §7 uses 17.5 W/mK.

### 7.1 Steam flow (class P)

The SG energy and mass balance with F1, F4, F6, moisture 0.25 % and blowdown 0.2 % gives 1131.3 kg/s against F5 = 1130.8 kg/s (+0.05 %). No T9 closure enters. Sensitivities: $-0.295$ %/K of exit steam superheat (1 % corresponds to 3.4 K), $+0.214$ % for moisture 0.25 → 0.5 %, $+0.073$ %/bar of dome pressure. Requirement: the steam leaving the SG must be within about 0.3 K of saturation (0.1 % of steam flow), which the separator node must deliver (§8).

### 7.2 Cold-leg temperature (class C, calibrated by fouling resistance)

Single-stream effectiveness: NTU = 1.916, $dT_{\rm cold}/d\ln U=11.0$ K, so the 0.33 K tolerance corresponds to 3.0 % of the overall coefficient. Resistance budget of the evaporator, referred to the outer surface, in $10^{-6}$ m²K/W: DCD total (F12, 7.541 kW/m²K) 132.6; primary film 32.74 ($Re=7.04\times10^5$); tube wall 65.40 (49 %); boiling side and the residual left for fouling. Conductivities are the full IAPWS R15-11 values with the critical enhancement $\lambda_2$ (ADR 0075); every figure is rounded once from the unrounded result, and sums are formed before rounding:

| Boiling law | Boiling side | Residual for fouling | $U$ without fouling [kW/m²K] |
|---|---|---|---|
| Gorenflo | 23.52 | +10.95 | 8.22 |
| Thom (`not read`) | 23.36 | +11.10 | 8.23 |
| Jens–Lottes | 32.57 | +1.90 | 7.65 |
| Chen with suppression ($G=630$, $x=0.15$) | 42.14 | −7.68 | — |

The fouling resistance is the calibration parameter of D21 and must be non-negative. Chen with suppression is inadmissible under this budget; Jens–Lottes leaves almost nothing. Thom against Gorenflo changes $U$ by 0.1 %; Jens–Lottes by 6.8 %, more than the 3.0 % tolerance, so the calibrated fouling depends on the law and must be reported with it. A 5 % error in tube conductivity changes $U$ by 2.5 %: the wall conductivity and thickness are as important as the boiling law. The budget uses mean values and one assumed conductivity; the residual (8 % of the total) is of the size of these uncertainties, so the sign of the Jens–Lottes residual is not established.

Sensitivity rows (D36, ADR 0036 E4), residual for fouling in $10^{-6}$ m²K/W:

| Case | Gorenflo | Thom (`not read`) | Jens–Lottes |
|---|---|---|---|
| budget above (Dittus–Boelter primary film 32.74) | +10.95 | +11.10 | +1.90 |
| Gnielinski primary film (5.67 % lower, +1.97 on the primary resistance; U31) | +8.98 | +9.14 | −0.07 |
| and tube conductivity 5 % lower (+3.44 on the wall resistance; U30) | +5.54 | +5.70 | −3.51 |

With Gorenflo the residual stays positive in every case, so the calibration is admissible; Jens–Lottes is within the uncertainty of zero and negative under the sensitivity cases, and is not admissible as the law of the M2 gate (D36). These are the figures of `t9_sg_budget.py` with $\lambda_2$; they agree with those of WP-CLOS (`test_closures_sg`, ADR 0075) to the printed digit, and no sign differs from the figures D36 was ruled on ($+10.7$, $+8.9$, $+5.5$; $+1.6$, $-0.2$, $-3.6$, printed before ADR 0075 without $\lambda_2$ and as sums of rounded terms). ADR 0036 is read with the figures above; its erratum is listed on issue #141. If the model's own calibrated fouling resistance is negative with Gorenflo, ADR 0023 §7 applies (the economizer is resolved by a recorded decision).

### 7.3 Inventory (class C, calibrated by downcomer level)

With the assumed pitch the bundle holds about 21,000 kg, 21 % of F7. Drag ×0.5 / ×2 changes it by $+1042$ / $-780$ kg ($+1.05$ / $-0.79$ % of F7), i.e. 1.4 / $-1.05$ m³ of water to be absorbed by the calibrated level. The interphase rate (×0.1 / ×10) moves the bundle mass by $-1.3$ / $+1.8$ % (0.3–0.4 % of F7). The circulation flow enters with $-5$ % of bundle mass for $-10$ % of mass flux; it is set by the balance of downcomer head against bundle and separator losses, hence by $\Phi$ (17.5 % of bundle friction pressure drop per factor 2) and by the separator loss coefficient. [NUREG/IA-0106] reports under-predicted SG inventory in RELAP5/MOD2 from over-predicted interphase drag in the bundle, which is the same sensitivity.

### 7.4 Classification

| Closure | Enters at M2 through | Size against the 1 % / 0.33 K tolerances | Status |
|---|---|---|---|
| Nucleate boiling law (T9-D3) | $U$, hence calibrated fouling | 0.1 % of $U$ (Thom) to 6.8 % (Jens–Lottes) | Gorenflo is the law of the gate (D36); fouling also reported with Thom, labelled `not read` (D76) |
| Convection (T9-D2) | $U$ | about 1.2 % of duty per 30 % | absorbed by fouling |
| Saturation cap (T9-D4) | duty, void | 2.55 % of duty if dropped | fixed by decision |
| Interphase conductances, $c_d$ (T9-D6) | void, inventory | 0.2 % duty, 0.3–0.4 % of F7 per decade | reported constant, not calibrated |
| Interfacial drag (T9-D5) | void, inventory | about 1 % of F7 per factor 2 | absorbed by level; a level outside its DCD band would falsify the law |
| Wall friction $\Phi$ (T9-D7) | circulation flow | 17.5 % of bundle friction per factor 2 | $\Phi=1$, assumption U33, range 1 to 2 (D36) |
| Separator (T9-D8) | steam flow, circulation | 0.21 % per 0.25 % moisture; 0.3 %/K | input ($y_{co}$) and loss coefficient |

No T9 closure is a calibration parameter of D21. The calibrated quantities stay the fouling resistance and the level; the closure choices are reported inputs.

### 7.5 Sources of the items on the M2 path (D30)

D30 (ADR 0030 §2): an item on the path of a gate must have been checked in a source that was read (primary, or a secondary that prints it, cited as such); otherwise it is `not read`, is listed in the gate report, and the gate does not close.

| Item | Where | Status | Source actually read |
|---|---|---|---|
| Gorenflo law, $h_0$, $q_0$, $F_P$, $n$ | Def. 3.2, T9-D3 | read (secondary) | [NUREG/IA-0522] eqs. (3.18)–(3.23) |
| Davis–Anderson onset superheat $\delta$ ($\theta=90°$ assumed) | Def. 3.3, T9-D4 | read (secondary) | [Forrest16] eq. (17) |
| Wall-film thickness $\delta_c=25$ µm | Def. 3.1 | read (secondary), used for another purpose than in the source; chosen constant | [NUREG/IA-0522] §5, p. 62 |
| Single-phase $Nu$, Dittus–Boelter ($n=0.4$ on the secondary side, U31 as extended by D73), $Nu_{\rm lam}$ and the bounds 2300, $10^4$ | §3.2, §9 | `not read`; on the path of M1 and M2, an open gate item owned by WP-HS (D30 §3, D73 §6, D76 §2): both gate reports list it until it is read, and neither gate closes before | — |
| Friction factor `churchill_colebrook`, Colebrook constant 3.71 | Def. 4.1 | read (secondary) | Benavides-Muñoz, Water 16 (2024) 2328, as ruled in D30/D33 |
| $\Phi=1$ | T9-D7 | no correlation; assumption U33 (D36) | — |
| Bestion drift velocity $0.188\sqrt{gD_h\Delta\rho/\rho_2}$ | Def. 5.1 | read (secondary) | [RELAP7] eq. (77) |
| Ishii drift velocities $V_{gj}$ (pipes), $V_{dj}$ | Def. 5.1 | read (primary) | [Ishii77]; their use at the annular end is a choice of this chapter (§10) |
| $Nu_{\rm ext}$ limits $2$ and $0.6Re^{1/2}Pr^{1/3}$; $d=2\ell_{\rm La}$ ($c_d=2$) | Def. 5.3, T9-D6 | read (secondary) | [RELAP7] eqs. (141), (144) |
| Power-4 mean of the two limits | Def. 5.3 | construction of this chapter | — |
| $Nu_{\rm int}=2\pi^2/3$ | Def. 5.3 | derived here | Remark 5.3a |
| Thom law | §3.3, gate report (D36) | `not read`; not on the path of a gate (D76 §1): no verdict, calibration or admissibility decision uses it; selectable, but may not be chosen as the boiling law of M1 or M2 while `not read`; the M2 gate report prints its column next to Gorenflo with `not read` in the column head. It does not hold M2. Reading a source that prints it is a task for #142 and changes only the label | — |
| Jens–Lottes law | §3.3 | read (primary); not admissible for the gate (D36) | [JL51] |
| Müller-Steinhagen–Heck, Friedel, Lockhart–Martinelli–Chisholm | §4 | `not read`; comparison only, not on the path | — |
| Water properties ($\sigma$, $\mu$, $k$) | throughout | the `stdg::eos` surrogates and `stdg::eos::transport` (D33), $k$ with the critical enhancement $\lambda_2$ (D32 §7; the checks likewise, ADR 0075); their sources are ruled there | — |

The only `not read` item on the M2 path that this chapter uses is the single-phase Nusselt correlation with its bounds, which D30 §3 and D73 §6 assign to WP-HS; it is on the path of M1 and M2 and holds both gates until read. Thom is `not read` but not on the path of a gate (D76). A `not read` item closes a gate, not this chapter (D76 §3, §5).

## 8. Separator and dryer: interface for WP-VOL2 (T9-D8)

The separator and dryer are a rule on the outlet fluxes of a volume node. The node holds the BN state of the riser exit; it has a steam outlet (to the dome and steam line) and a liquid return (to the downcomer).

**Definition 8.1.** Parameters: carry-over $y_{co}$ (liquid mass fraction of the steam outlet flow; DCD moisture 0.25 %), carry-under $y_{cu}$ (vapour mass fraction of the return flow; default 0), form loss coefficient $K_{sep}\ge0$. For total outlet mass flows $\dot m_s$, $\dot m_r$ determined by the junction momentum equations (T6), the phase flows are
$$\dot m_{s,1}=y_{co}\,\chi_1\dot m_s,\quad \dot m_{s,2}=\dot m_s-\dot m_{s,1},\qquad \dot m_{r,2}=y_{cu}\,\chi_2\dot m_r,\quad \dot m_{r,1}=\dot m_r-\dot m_{r,2},$$
each phase leaving with its own node state $(h_k,s_k)$, and $\chi_k=\alpha_k/(\alpha_k+\alpha_\chi)$ a smooth availability factor ($\alpha_\chi$ of the order of $\alpha_{\rm dry}$) so that no phase is withdrawn where it is absent. The pressure loss $K_{sep}$ is applied to the steam outlet as a form loss (T6).

**Proposition 8.2 (proved here).** The rule of Def. 8.1 is conservative and entropy-neutral: the BN mixture entropy is $\sum_km_ks_k$ with no mixing term (T2 §9), so any partition of the phase fluxes among outlets, each phase carrying its own state, changes no phase entropy. The only production is that of the form loss, which is non-negative for $K_{sep}\ge0$.

Requirements passed to WP-VOL2: (1) $y_{co}$, $y_{cu}$, $K_{sep}$ are inputs with units and source; (2) the rule is smooth in the node state through $\chi_k$ only; no level switch; (3) the steam leaving must be within about 0.3 K of saturation (§7.1): the node's interphase process (§5.2) provides this, and the node must report $T_2-T_s$ at the outlet; (4) flow reversal at an outlet reverts to plain donor fluxes (T6); (5) degradation of separation with load or level is out of scope at M2 and, if needed later, enters as smooth functions $y_{co}(\cdot)$, $y_{cu}(\cdot)$.

## 9. Smoothness, vanishing phases, interface to the code

**Smoothness (R-S).** Every closure is a composition of smooth property functions with: $\lvert u\rvert u$ ($C^1$, derivative Lipschitz), $x_+^m$ with $m\ge2$, $\psi_\delta$ ($C^1$, derivative Lipschitz with constant $2/\delta$), rational functions of $\alpha$ with positive denominators, and $Nu$ functions that are $C^1$ in $Re\ge0$ with $dNu/dRe(0)=0$ (§3.2). There is no branch on regime, quality or flow direction. The closures are not $C^2$ at $u_k=0$, $u_r=0$ and $T_w=T_s$; Newton convergence is superlinear, not quadratic, across those surfaces. The scale $\delta\approx0.03$ K of $\psi_\delta$ is the sharpest feature and the first candidate if KINSOL stalls at boiling onset (§10).

**Vanishing phases (R-V).** Liquid sinks carry $w_1$ or $\alpha_1\alpha_2$; vapour sinks carry $w_2$ or $\alpha_1\alpha_2$; friction carries $\alpha_k$. *Checked* (`t9_smoothness.py`): every source of phase $k$ divided by $\alpha_k$ stays bounded from $\alpha_k=10^{-2}$ to $10^{-10}$; the largest growth is $2.83=1+0.01/\alpha_{\rm dry}$ (the exact limit of $w_1/\alpha_1$) and the change over the last decade is $1.6\times10^{-7}$. Negative control: the weight $\min(1,\alpha_1/\alpha_{\rm dry})$ has a slope jump of 183.

**Entropy (R-E), all sources together.** 1500 random states with two pressures, two velocities, two temperatures, $T_w$ on both sides of $T_s$ and $\alpha_2$ from $10^{-8}$ to $1-10^{-8}$: minimum total production $0.26>0$ (`t9_entropy.py`).

**Reconciliation with WP-HS (PR #118, issue #96) and D32 (ADR 0032).**
- *Nusselt function.* #118 exports `template<class S> S nusselt(const S& Re, const S& Pr, const NusseltOptions&)`: Nu_lam below `re_laminar`, the named turbulent correlation above `re_turbulent`, and a $C^3$ septic smoothstep in between (D32 §2). It is constant below `re_laminar`, so $dNu/dRe(0)=0$ and $Nu(0)=Nu_{\rm lam}>0$: the condition of §3.2 holds. `NusseltOptions` has no default correlation (`validate()` rejects `unset`, and Dittus–Boelter needs `prandtl_exponent`; D32: no silent default), so T9 names the options for its two channels.
- *Secondary side at M2* (the liquid channel $h_{c,1}$ and the vapour channel $h_{c,2}$ of Def. 3.3), ruled in D73 (ADR 0073): Dittus–Boelter, `prandtl_exponent` 0.4 (fluid heated by the wall), multiplier 1, Nu_lam $=48/11$, bounds 2300 and $10^4$, evaluated with $D_h$ of the bundle channel and the velocity and properties of the phase (T9-D2); the vapour channel uses the same function. The closures require the name and have no default (D32 §1, D73 §2). No pitch-to-diameter factor: none has been read, and what it would change is inside the calibrated fouling resistance; $Nu_{\rm lam}=48/11$ is the circular-tube value and matters only near zero flow. Gnielinski, with the D33 friction factor for a smooth wall, is the sensitivity case on all surfaces together. This is assumption U31 of `steady-state.md` §5 as extended by D73 (Dittus–Boelter, exponent 0.4 on the fuel rods and on the secondary side of the steam generator tubes, 0.3 on their primary side), and it is the form the budget of §7.2 and the checks use. Its source item is the one of D30 §3, owned by WP-HS; it covers every surface (D73 §6).
- *Prandtl ranges.* The vapour channel uses the same function with the vapour Prandtl number: 1.0 to 2.5 over 1 to 15 MPa from saturation to 30 K superheat (1.25 to 1.59 at 6.9 MPa); the liquid 0.84 to 1.24 at saturation over the same pressures. WP-CLOS runs the monotonicity check of D32 §2 at construction over the Prandtl range of each phase, the vapour range computed from IF97 and `stdg::eos::transport`, not taken from the liquid default 0.7 to 14 of #118, and reports the result (D73 §5). (With $\lambda_2$ the ranges above are 1.04–2.47, 1.25–1.59 and 0.84–1.24.)
- *Stand-in of the checks.* `t9_common.nu_wall` (cubic power mean of 4.36 and Dittus–Boelter, $n=0.4$) differs from `nusselt` of #118 only in the laminar and transition range; at the Reynolds numbers of §6 and §7 ($Re\sim10^5$) both are Dittus–Boelter to rounding, so the numbers of §6 and §7 stand.
- *Names.* #118's `SurfaceClosure::eval(Ts, y, t)` uses `Ts` for the **wall surface** temperature, which is $T_w$ here; $T_s$ in this chapter is the **saturation** temperature $T_s(p_1,p_2)$ of Def. 2.2. Mapping: `Ts` $\leftrightarrow T_w$. WP-CLOS names the saturation temperature `T_sat` in code.
- *Interface.* `WallFlux{to_liquid, to_vapour, to_evaporation}` with dual numbers in `Ts` gives the three channels of T9-D1 with their $T_w$ derivatives (D32 §11: `to_interface` renamed `to_evaporation`). The weight $w_1$, the cap $\psi_\delta$ and the conversion of `to_evaporation` into mass and energy sources (Def. 2.2, 2.3) stay with WP-CLOS, as #118's header also says. The fluxes are evaluated once per node at the padded time nodes and used in both the wall and the fluid residual (T5 Prop. 9.1, D32 §8).

**Requirements for WP-CLOS (issue #92).**
1. Implement the functions of `t9_common.py` as the reference: `wall_weights`, `h_conv`, `NB_LAWS`/`q_nb`, `onset_superheat`, `soft_plus`, `wall_heat`, `wall_friction`, `drag_coeff`, `interphase_conductances`, `t2_rates_from_conductances`, `xg_affinity`, `ts2`; each with exact derivatives with respect to the BN state and $T_w$ (T7), verified against finite differences.
2. $T_s(p_1,p_2)$ by Newton on $g_1=g_2$ with the implicit derivatives of Def. 2.2; with the runtime EOS surrogate the saturation pair must be the one of that surrogate, so that Prop. 2.4 holds exactly. Prop. 2.4 assumes $c_p>0$ along the isobar, which holds for `in_table` states; `extended` surrogate states can have $c_v\le0$ or $(\partial p/\partial\rho)_T\le0$ (#72 build report), so the bound is claimed for `in_table` states only. At the M2 secondary state (6.9 MPa) the pair lies outside the transition bands; at the pressurizer (15.513 MPa) the surrogate pair is within 0.5 mK of IF97 region 4 (D35 measurement, PR #122).
3. The process $\mathsf W$ with the stoichiometry of Def. 2.3 (vapour at $h_{2s}$ and $u_1$), and $e^I$ of Prop. 5.4 with saturation enthalpies.
4. Run-time choices, each recorded in the output: boiling law (Gorenflo, Thom, Jens–Lottes; Thom may not be the law of M1 or M2 while `not read`, D76), $\Phi$, $c_d$, bundle or pipe drift velocity, $\delta_c$.
5. Tests: the published values of `t9_correlations.py`; the entropy sign of each source and of the groups of Prop. 3.4 on random states including metastable ones; the negative controls; sources per $\alpha_k$ bounded down to $\alpha_{\min}$; the channel problem of §6 with its balances and the exit quality against the energy balance.
6. For M2: report the calibrated fouling resistance with each boiling law, and the level with the drag law named.

## 10. Open items and risks

1. The adversarial review of PR #120 has been done; this revision answers it, and the figures are regenerated with the full R15-11 conductivity and rounded once (ADR 0075). Its non-blocking item on $\delta_c$ (one more row in §6) is item 5. Open D30 items, which do not hold the merge of this chapter (D76 §3): the single-phase Nusselt correlation (on the path of M1 and M2, WP-HS; §7.5) and Thom (`not read`, not on the path of a gate, task for #142).
2. $\Phi$: closed by D36 (ADR 0036): $\Phi=1$ at M2, assumption U33 with range 1 to 2, reopened if a circulation ratio or bundle pressure drop is found in a source that was read.
3. The annular-end resistance of the drag law (Def. 5.1) is not validated against void data above $\alpha_2\approx0.7$; the bundle exit void here is 0.86.
4. Conj. 3.6 (net vapour generation without a criterion) is untested; needed for core subcooled boiling (L5b).
5. $c_d=2$ (the value of [RELAP7]) and $\delta_c=25$ µm (chosen, §3.1) are reported constants. The sensitivity to $c_d$ is bounded by the factor-10 runs of §6; $\delta_c$ was not varied (a row for §6 is still to be added).
6. The mapping of Prop. 5.4 is first order; large vapour superheat with $H_1\gg H_2$ needs a different treatment (Remark 5.5).
7. Not covered: CHF, post-CHF, wall condensation ($T_w<T_s$ with vapour present), horizontal and countercurrent regimes, bundle cross-flow. For $T_w<T_s$ the closure set gives convection only.
8. Fouling admissibility (§7.2) rests on the tube conductivity (U30) and an assumed pitch; WP-DATA owns the pitch. With Gorenflo the residual stays positive across U30 and U31; Jens–Lottes is not admissible for the gate (D36).
9. The single-phase $Nu$ used in the checks is a stand-in (power mean of 4.36 and Dittus–Boelter with tube-flow constants); at the Reynolds numbers of §6–§7 it equals `nusselt` of #118 with the options of §9 to rounding. A bundle-specific factor for the secondary side would shift the convective part (§3.2) and needs a source that was read.
10. The channel check uses the pressure-equilibrium limit. The two-pressure terms are covered by the entropy check only.
11. $\psi_\delta$ has curvature $2/\delta$ with $\delta\approx0.03$ K; behaviour of the Newton iteration across boiling onset is untested in the code.
12. `PLAN.md` §3b: the row for T9 is added with this revision.

## 11. Verification scripts

| Script | Covers | Result |
|---|---|---|
| `t9_common.py` | reference implementation of every closure (imported by the others) | — |
| `t9_correlations.py` | published values (Gorenflo reference point, Butterworth fits, Jens–Lottes in original units against the ranges printed in ANL-4627 and its SI conversion, Churchill 1977 against Colebrook for three roughnesses, `churchill_colebrook` against Colebrook); $Nu_{\rm int}$ of Remark 5.3a; boiling laws, convective enhancement, friction multipliers (`churchill_colebrook`) and onset superheat at SG conditions | 20/20 |
| `t9_entropy.py` | Prop. 2.1, 2.4, 3.4, 4.2, 5.2, 5.4, all sources together; six negative controls | 15/15 |
| `t9_smoothness.py` | onset exponents and slopes, quadratic laws at zero velocity, $Nu$ analytic in slip, Def. 2.2 derivatives, bounded sources per $\alpha_k$; two negative controls | 13/13 |
| `t9_channel.py` | §6: exact balances, equilibrium quality, drift-flux void, $\alpha_{\min}$ independence, sensitivities | 13/13 |
| `t9_sg_budget.py` | §7: steam flow, effectiveness, resistance budget with the D36 sensitivity rows, inventory | 11/11 |

Run: `python3 -m venv /tmp/t9venv && /tmp/t9venv/bin/pip install numpy scipy sympy mpmath iapws && /tmp/t9venv/bin/python docs/theory/checks/t9_all.py` (about four minutes; `t9_channel.py` dominates and is run again by `t9_sg_budget.py`). Thermodynamic properties come from `t3_common.py` (IAPWS-IF97); viscosity, conductivity and surface tension from the `iapws` package; the conductivity includes the critical enhancement $\lambda_2$ of R15-11 with the industrial reference of its eq. (25) and the IF97 phase data, as `stdg::eos::transport` (ADR 0075).

## References

Bibliographic data were checked against Crossref or the OSTI record unless noted. *Read* means the content used here was read in that document.

- [NUREG/IA-0522] S. Shin, J. Lee, A. Shin, M. Cho, RELAP5 and TRACE Constitutive Relations Comparison, NUREG/IA-0522, U.S. NRC, January 2021. *Read*; source of the TRACE forms of Gorenflo (eqs. 3.18–3.23) and of its onset subtraction (eq. 3.25), Churchill, the Butterworth fits of Chen, and the 25 µm film thickness (§5, p. 62).
- [Forrest16] E. C. Forrest, S. M. Don, L.-W. Hu, J. Buongiorno, T. J. McKrell, Effect of surface oxidation on the onset of nucleate boiling in a materials test reactor coolant channel, journal article, 2016 (manuscript NERS-15-1159, SAND2015-6704J); OSTI 1259849, read in the manuscript at osti.gov/servlets/purl/1259849; journal bibliographic data not verified here. *Read*; prints the Davis–Anderson onset relation, eq. (17), with eqs. (15)–(16) for the bubble geometry.
- [NUREG/IA-0106] J. M. Putney, R. J. Preece, Assessment of PWR Steam Generator Modelling in RELAP5/MOD2, NUREG/IA-0106 (TEC/L/0471/R91), U.S. NRC, June 1993; OSTI 10168879. *Read*.
- K. S. Chung, P. B. Abramson, M. F. Kennedy, J. S. Kim, Performance of large LWR system codes in calculating the steam-generator heat-transfer behavior, CONF-820810, Argonne National Laboratory, 1982; OSTI 6487927. *Read*.
- [Chen62] J. C. Chen, A correlation for boiling heat transfer to saturated fluids in convective flow, Brookhaven National Laboratory report, December 1962, doi:10.2172/4636495. *Read*. Journal version: Ind. Eng. Chem. Process Des. Dev. 5 (1966) 322–329, doi:10.1021/i260019a023 (not read).
- [JL51] W. H. Jens, P. A. Lottes, Analysis of heat transfer, burnout, pressure drop and density data for high-pressure water, ANL-4627, Argonne National Laboratory, 1951, doi:10.2172/4421630. *Read*.
- [Ishii77] M. Ishii, One-dimensional drift-flux model and constitutive equations for relative motion between phases in various two-phase flow regimes, ANL-77-47, Argonne National Laboratory, 1977, doi:10.2172/6871478. *Read*.
- [RELAP7] L. Zou, R. A. Berry, R. C. Martineau, D. Andrs, H. Zhang, J. E. Hansel, J. P. Sharpe, R. C. Johns, RELAP-7 Closure Correlations, INL/EXT-17-41653, Idaho National Laboratory, April 2017. *Read*; source of the Bestion drift velocity (eq. 77) and of the dispersed-bubble interfacial heat transfer: $d=2\ell_{\rm La}$ (eq. 141), its TRACE bounds (eq. 142), $Nu=2.0+0.6Re^{1/2}Pr^{1/3}$ (eq. 144).
- D. Bestion, The physical closure laws in the CATHARE code, Nucl. Eng. Des. 124 (1990) 229–245, doi:10.1016/0029-5493(90)90294-8. Not read.
- J. R. S. Thom, W. M. Walker, T. A. Fallon, G. F. S. Reising, Boiling in sub-cooled water during flow up heated tubes or annuli, Proc. Inst. Mech. Eng. 180 (3C) (1965) 226–246, doi:10.1243/PIME_CONF_1965_180_117_02. Not read.
- D. Gorenflo, pool boiling chapter of the VDI Heat Atlas. Not read and edition not verified; the formula is used as printed in [NUREG/IA-0522] (read, eqs. 3.18–3.23), which is sufficient under D30 (ADR 0030 §3).
- H. K. Forster, N. Zuber, Dynamics of vapor bubbles and boiling heat transfer, AIChE J. 1 (1955) 531–535, doi:10.1002/aic.690010425. Not read; formula as printed in [Chen62].
- E. J. Davis, G. H. Anderson, The incipience of nucleate boiling in forced convection flow, AIChE J. 12 (1966) 774–780, doi:10.1002/aic.690120426. Not read; the onset relation is used as printed in [Forrest16] (read).
- W. E. Ranz, W. R. Marshall (1952), evaporation from drops. Not read, and no bibliographic data are asserted here; the form is used as printed in [RELAP7] (read).
- P. Saha, N. Zuber, Point of net vapor generation and vapor void fraction in subcooled boiling, Proc. 5th Int. Heat Transfer Conf., 1974, doi:10.1615/IHTC5.430. Not read.
- D. Chisholm, A theoretical basis for the Lockhart–Martinelli correlation for two-phase flow, Int. J. Heat Mass Transfer 10 (1967) 1767–1778, doi:10.1016/0017-9310(67)90047-6. Not read.
- H. Müller-Steinhagen, K. Heck, A simple friction pressure drop correlation for two-phase flow in pipes, Chem. Eng. Process. 20 (1986) 297–308, doi:10.1016/0255-2701(86)80008-3. Not read.
- R. W. Lockhart, R. C. Martinelli (1949) and L. Friedel (1979): two-phase friction correlations, used in their textbook forms for the comparison of §4 only. Not found in Crossref; not read; no bibliographic data are asserted here.
- N. Zuber, J. A. Findlay, Average volumetric concentration in two-phase flow systems, J. Heat Transfer 87 (1965) 453–468, doi:10.1115/1.3689137. Not read.
- K. E. Gungor, R. H. S. Winterton, A general correlation for flow boiling in tubes and annuli, Int. J. Heat Mass Transfer 29 (1986) 351–358, doi:10.1016/0017-9310(86)90205-X. Not read; considered per issue #90 and not adopted because it needs the flow quality and a boiling number (R-L), as does Chen.
- Companion chapters: T2 (n-phase Baer–Nunziato model: Def. 1.5, Lemma 2.1, Def. 4.1, Prop. 4.3, 4.5), T3 (IF97), T5 (§9 conjugate coupling); T6 (junctions) and T7 (analytic Jacobians) are under review in open pull requests.
