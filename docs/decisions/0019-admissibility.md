# 0019. Admissibility: hard conditions, reported indicators, $\alpha_{\min}$

Status: Accepted

Source: PLAN.md D19, issue #65

## Context

Four questions were open after L1-A (#41), T2 (#22), T3 (#20), L2-A (PR #72) and L1-D (PR #75):

1. `docs/euler.md` (L1-A) declared $p\le0$ invalid. Issue #65 item 2 proposed to drop that test.
2. T2 Prop. 7.2 puts $\alpha_l\ge\alpha_{\min}$ in the admissible set, and Remark 7.4 calls $\alpha_{\min}$ a model parameter, without a value. D16 forbids hand-picked constants in library defaults.
3. T2 Prop. 7.2 is conditional: the admissible set is convex if each EOS domain has a lower boundary $\rho e>\phi_k(\rho)$ with $\phi_k$ convex. For the IF97 surrogates T2 only says that the boundary "must be represented convexly".
4. The EOS status `in_table` / `extended` / `invalid` exists in three places (`stdg::euler::eos_status`, `stdg::eos::surrogate_a::eval_status`, the table format of PR #72) and the modules did not agree on what `extended` means for the solver. The L1-D note treats `extended` at a node of an accepted candidate as troubled; T3 §10.3 says it is accepted and reported.

Evidence used (all reproduced by `docs/theory/checks/t2_admissible.py`, IF97 source equations on the claimed domains of T3 D2.5):

- The claimed liquid domain reaches $p=-4.00$ MPa (negative pressures for $T<521.7$ K). Region 1 is stable there, with $c\ge1133$ m/s. These states are `in_table`.
- The claimed liquid domain contains $e<0$: $e(273.16\ \text{K},p_{lo})=-78.6$ J/kg. The zero of $e$ is the IF97 convention, so $\rho e>0$ is not an EOS condition. The L1-D certificate $\rho E-m^2/2>0$ is the ideal-gas condition only.
- The lower boundary of the liquid domain in $(\rho,\rho e)$, the superheat limit $p_{lo}(T)$, is **concave**: $\partial^2(\rho e)/\partial\rho^2\in[-1.7\times10^7,-5.5\times10^3]$ J m³/kg² on 285–623 K. The liquid saturation line and the 25 MPa isobar are concave as well.
- The lower boundary of the vapour domain, the subcooling limit $T_{low}(\rho)$, is convex for $\rho<7.3$ kg/m³ ($T_{sat}<469$ K) and concave above.
- Consequence of the concavity: the mean of two admissible liquid states in $(\rho,\rho e)$, which is what conservative averaging at fixed volume produces, has a lower pressure. At 15.5 MPa: 590 K and 600 K give 15.13 MPa; 560 K and 600 K give 10.73 MPa (inside the domain); 320 K and 600 K give $-111$ MPa at 421 K, far outside every declared table set. This is the same quantity as in T2 Prop. 9.5, $(\partial^2(\rho e)/\partial\rho^2)_p$.
- Below 623.15 K no IF97 equation has a spinodal (T3 P2.1). In region 3 the loop is hyperbolic but unstable (T3 R3.5).

## Decision

### 1. Two levels

**Hard admissibility.** A state is inadmissible if and only if one of these exact conditions holds:

- $A\le0$;
- for some phase, $\alpha_k\le0$ or $A\alpha_k\rho_k\le0$ (single phase: $A\rho\le0$);
- an input or a result is not finite;
- the EOS of some phase returns `invalid`. This includes $T_k\le0$ and $c_k^2\le0$ (T3 D10.4), $e\le0$ for the ideal gas, and $p+p_\infty\le0$ for the stiffened gas;
- $c_k^2\le0$ computed by the kernel.

There is no condition on the sign of $p$ or of $e$. **Negative pressure is admissible wherever the EOS is valid** (liquid under tension, the metastable IF97 window). This replaces the L1-A rule "$p\le0$ is invalid" and confirms issue #65 item 2.

An inadmissible state makes the residual callback return `CallbackStatus::inadmissible`. Its values are not used.

**Reported indicators.** These are counted per slab and phase, and reported with the result. They never reject a step and never flag a troubled cell on their own (D16):

- EOS status `extended`;
- $\alpha_k<\alpha_{\min}$ with $\alpha_k>0$;
- loss of thermodynamic stability at an `in_table` state ($c_v\le0$ or $(\partial p/\partial\rho)_T\le0$; region-3 loop, T3 §10.4).

### 2. Status semantics, the same in every module

| Status | Meaning | Solver | Accepted slab | Initial and boundary data |
|---|---|---|---|---|
| `in_table` | inside the fitted table (analytic EOS: inside its domain) | admissible | accepted | accepted |
| `extended` | on a declared extension interval, with $T>0$ and $c^2>0$ | admissible | accepted, counted and reported | accepted, reported |
| `invalid` | no declared data, or an exact sign condition fails | inadmissible: recoverable failure of the residual (KINSOL halves the step, T3 §10.3) | cannot occur at an evaluated node; a candidate with one is troubled (L1-D) | input error |

- An analytic EOS (ideal gas, stiffened gas) never returns `extended`.
- `in_table` is geometric. It does not assert thermodynamic stability; that is the third indicator above.
- There is one status type. Its integer values are those of the table format (0, 1, 2), and "worst of" is the maximum.

### 3. Boundary of the IF97 phase domains

- The boundary of the admissible set of a table phase is the **edge of the declared table set**, i.e. where the status becomes `invalid`. It is not the saturation line (D4 requires metastable states) and not a spinodal (none exists below 623.15 K).
- **Its convexity is not assumed and not enforced.** The hypothesis of T2 Prop. 7.2 is false for IF97: the liquid boundary is concave and the vapour boundary changes sign. No convex substitute is stored. The convex hull of the liquid domain contains the state at $-111$ MPa of the Context, more than 100 MPa below the boundary, and a convex function above a concave boundary cuts off part of the claimed domain.
- T2 Prop. 7.2 therefore holds for the constraints on $A$, $\alpha_k$ and $A\alpha_k\rho_k$ (linear), and for the energy constraint of phases whose EOS declares an affine $\phi_k$: $\phi=0$ (ideal gas) and $\phi=p_\infty+\rho q$ (stiffened gas). For these the element-wide polynomial certificate of L1-D is exact, in the form $\pi_k-\rho_k\phi_k(\rho_k)>0$ with $\pi_k=\rho_k\cdot\rho_kE_k-m_k^2/2$.
- For a table phase the energy side is checked **pointwise by the status at the nodes where the residual evaluates the EOS**. Positivity certificates over the whole space-time element cover $A\rho$ (and $\alpha_k$) only.
- Where the boundary is concave, the half-plane above its tangent at a density $\bar\rho$ lies inside the domain. This gives a sufficient certificate that is linear in $(\rho,\rho e)$, like the stiffened-gas one. It may be used by the limiter; it is not required, and its failure is not a trouble flag.

### 4. $\alpha_{\min}$

- $\alpha_{\min}$ is a **declared model input**: the residual (seed) volume fraction of an absent phase. It is given in the case input and written to every result. It is one number for all phases.
- **Default: $\alpha_{\min}=u^{1/3}\approx6.06\times10^{-6}$**, with $u=2^{-52}$ the unit round-off that KINSOL uses. Derivation: in the state vector of T2 §9.1 one volume fraction is obtained by cancellation, $\alpha_1=1-\sum_{l\ge2}\alpha_l$. With D17 the unknowns $\alpha_l$ are scaled by their own magnitude, which is $O(1)$ where the liquid is a trace. Newton cannot separate iterates closer than the step tolerance $u^{2/3}\approx3.67\times10^{-11}$ (D16), so $\alpha_1$ is known to $u^{2/3}$ absolutely. Its relative resolution equals the residual tolerance $u^{1/3}$ exactly when $\alpha_1=u^{2/3}/u^{1/3}=u^{1/3}$. Below that, the trace-liquid density $U_{10}/(A\alpha_1)$ and its pressure are resolved worse than every other unknown.
- The default is the smallest value the arithmetic supports, so the regularization is as weak as possible. It is not a physical nucleation statement. A smaller input value is allowed and reported as below the resolution floor.
- Rate closures (L5b) are calibrated together with the $\alpha_{\min}$ they were run with, because appearance times depend on $\ln(1/\alpha_{\min})/\kappa^G$ (T2 Remark 7.4). A closure set documents that value.
- **Sensitivity requirement.** Every L3/L4 gate case and every DCD comparison in which a phase appears or disappears is run at $\alpha_{\min}=u^{1/3}$ and at $u^{1/4}\approx1.22\times10^{-4}$, and reports the change of its figures of merit per unit $\ln\alpha_{\min}$. No pass threshold is set here.
- The hard condition is $\alpha_k>0$. $\alpha_k\ge\alpha_{\min}$ is the target set of the limiter and the condition on initial and boundary data. A state with $0<\alpha_k<\alpha_{\min}$ is admissible and reported: T2 Prop. 4.5 proves only that $\{\alpha_k>0\}$ is invariant under $\alpha$-scaled relaxation, and the smooth floor of T2 Def. 2.9 already expects undershoots.

## Alternatives considered

- **Keep $p\le0$ invalid.** Rejected: it rejects `in_table` states of the liquid table and has no basis for the stiffened gas, whose domain is $p+p_\infty>0$.
- **Saturation line as the boundary.** Rejected: contradicts D4 and T3 R2. It is concave for the liquid as well.
- **Convexified boundary stored in the table** (convex hull, or a convex inner function). Rejected: see Decision 3. Both change the set of states far more than the fit tolerances allow.
- **`extended` flags a troubled cell.** Rejected: an `extended` state caused by slow relaxation (T3 R2.6) is the same state in the low-order scheme, so the fallback cannot remove it. Oscillations are found by the other L1-D indicators.
- **$\alpha_{\min}$ from a nucleation-seed argument.** Not adopted as the default: no number with a verified source is available in the repository. It remains what a calibrated closure set may supply as input.
- **$\alpha_{\min}$ from the lock stiffness.** Rejected: the lock is implicit and its Jacobian is in the preconditioner exactly (T2 R5); the stiffness $2\alpha_\star/(\alpha_{\min}\tau_\star)$ gives no bound. (Amended by ADR 0027 §9: this holds for the linear solve; under D17 the stiffness does bound what the residual test resolves in the lock rows. The default is unchanged.)

## Consequences

- `stdg::euler::to_primitive` drops the test $p>0$ (issue #65 item 2). `docs/euler.md` states the rule; until the code change lands it is marked as pending there.
- L1-D (PR #75): the general-EOS certificate is $\pi-\rho\phi(\rho)>0$ with $\phi$ declared by the EOS, not $\rho e>0$; the rule "`extended` at a node of an accepted candidate is troubled" is removed; Props. 5.5–5.6 remain proved for the $\gamma$-law gas, and for IF97 phases the fallback guarantees $\rho>0$ only.
- L2-A (PR #72): no change of the table format. No convex boundary object is added.
- L2 integration (#51): one status type shared by `stdg::eos` and `stdg::euler`.
- WP-BN (#80), L3, L4: $\alpha_{\min}$ is a field of the model configuration with the default above, used by the lock floor, the limiter and the data checks; the slab result carries the three indicator counts.
- Conservative averaging of liquid states with a large temperature difference can leave the liquid table (Context). The L1/L3 gates need a liquid thermal contact with the IF97 surrogate, through the DG scheme and through the subcell fallback.
- Open, not decided here: whether rate closures must make $\{\alpha_k\ge\alpha_{\min}\}$ invariant (T2, L3); a lower $\alpha_{\min}$ default if the D6 benchmark adopts a transformed volume-fraction unknown, by the same formula with that unknown's resolution; the Roe-type kernel of L1-A divides by $p_e$, which changes sign inside the claimed liquid domain at the density maximum ($(\partial p/\partial T)_\rho<0$ at 275 K, 0.1 MPa).
