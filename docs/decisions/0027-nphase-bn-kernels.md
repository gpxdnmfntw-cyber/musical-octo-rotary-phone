# 0027. n-phase Baer–Nunziato kernels: dissipation, Dalton face term, lock and drag parameters, status channel, scaling declarations, and $\alpha_{\min}$ as a conditioning parameter

Status: Accepted

Source: PLAN.md D27, PR #121

## Context

PR #121 (WP-BN, `stdg::bn`, `docs/bn.md`, issue #80) implements the pointwise kernels of the n-phase model of T2 and asks for ten decisions. It also reports that the trace-liquid lock makes the relaxation Jacobian stiff and that $\alpha_{\min}$ is therefore a conditioning parameter.

Evidence used:

- PR #121 at its head: 8 test programs (label `bn`), with the measured values of its description. In particular: for $n=1$ the kernels equal `stdg::euler` bitwise; rest states with jumps of $\alpha$, $\rho_k$, $A$ and hydrostatic states are preserved to $7.6\times10^{-15}$ with the Roe kinds; moving contacts to $8.0\times10^{-15}$; the path identity to $3.3\times10^{-15}$; the PDE entropy identity holds at order 2 with the Dalton forces and has an $O(1)$ residual without them for $n\ge3$; four two-phase Riemann problems converge at the first-order rate (0.34 for RP5 with the Roe kind between 400 and 1600 cells); the three-phase shock tube stays admissible with growing entropy.
- T2 (merged): Def. 2.9 and Prop. 2.10 (lock), rule (M4), rule (M1) with the diffusivity cap and its margin $\epsilon=0.1$, Prop. 3.6 and §3.5 (pairwise Dalton forces, oriented variant, closed-form face term), Prop. 3.7 (numerical: at zero slip the Dalton forces raise the gas acoustic speeds from 598 and 483 m/s to 729 and 518 m/s at 7 MPa and 560 K; real eigenvalues up to a gas–gas slip of about $2c_{g,\min}$), Remark 5.8, Prop. 9.5, item P12 of its consequence table (the lock is mandatory for L4).
- D4, D5, D16, D17, D19 (ADR 0019), D24. Issue #63 (derive the remaining chosen constants).
- `include/stdg/bn/state.hpp` of the PR: `max_speed` is $\max_k(\lvert u_k\rvert+c_k)$ and is documented as the bound without Dalton forces. `source.hpp`: defaults `alpha_star = 1e-2`, `tau_star = 0`, `alpha_min = 0`.
- PR #99 (D17 implementation): `stdg::euler::pointwise_operation_count`, `element_kernel::operation_count`, magnitudes per element and field.

One figure of the PR could not be used. The description gives a scaled norm of the relaxation Jacobian of "about $\omega\Delta t/\tau_\star$, $5\times10^{11}$ at $\alpha_0=10^{-8}$ with $\alpha_{\min}=10^{-12}$" for $\Delta t=\tau_\star$. With $\alpha_\star=10^{-2}$, Def. 2.9 gives $\omega\approx\alpha_\star/\alpha_0=10^{6}$ there, and no test of the PR prints the norm. The qualitative finding (Newton converges for $\alpha_0\ge10^{-6}$ with $\alpha_{\min}=10^{-8}$ and fails for $\alpha_0\le10^{-8}$ with $\alpha_{\min}=10^{-12}$, in the dense undamped iteration of the tests) is used; the figure is not.

## Decision

### 1. Dissipation form (requests 1 and 7)

- **Option (a) is the dissipation of the kernels:** phase-wise Roe-type upwinding with the analytic C1 spectrum and the balanced pressure jump, with $A$ and $\varphi$ never diffused.
- For $n\le2$ there is no gas pair and no Dalton force, and T2 Remark 5.8 does not apply.
- For $n\ge3$ this is a **recorded deviation from T2 Remark 5.8(1)**, which asks for $\Phi(\mathsf J)$ with $\mathsf J$ including the Dalton terms. Remark 5.8 is read as a statement about what T2 proves: the properties of Prop. 9.5 are proved for a matrix function of the full $\mathsf J$. The kernels establish the same properties by test (rest states, hydrostatic balance, contacts at uniform gas composition, path identity, entropy growth). A property that is not tested is not claimed.
- **The L4 gate carries the comparison.** L4 adds option (c), $\mathsf J^2/s$ with $\mathsf J$ including the Dalton terms, which needs no eigen-decomposition, and measures (a) against (c) on gas-composition fronts with gas–gas slip: error against the reference, entropy production, Newton and Krylov iterations. Option (b) is implemented only if (a) and (c) disagree. The decision authority then confirms or replaces (a) for $n\ge3$.
- The couplings of gas slip and $\Delta A$ into other phases' fields (request 7) follow the same ruling: not in the dissipation now, part of the L4 comparison.
- **`max_speed` must say what it bounds.** It is the C1 bound without Dalton forces. With Dalton forces and $n\ge3$ it is below the gas acoustic speed (729 against 598 m/s at the state of T2 Prop. 3.7). Until L4 provides a bound that includes the Dalton terms, the `rusanov` kind and every other consumer of `max_speed` as an upper bound (the wave speed of the L1-D fallback rows) are documented as not covered for $n\ge3$ with Dalton forces. Deriving that bound is added to issue #63.

### 2. Dalton variant and face path (request 2)

Kept: the oriented variant $b=1$ with the coefficient $\alpha_ip_i$, composition linear in the mole fractions, the other factors on the primitive path, closed-form integration with the series branch. This is the form of T2 §3.5, it needs no steam EOS quantity, and the measured error is $3.2\times10^{-14}$. It requires every non-condensable phase to be an ideal gas, which D4 prescribes; the compile-time check on `GasEos` stays.

### 3. Non-condensable EOS (request 3)

D4 stands: ideal gas with per-species $c_v(T)$. The calorically perfect N₂ with $\gamma=7/5$ is a verification EOS. A Chebyshev $c_v(T)$ fit from public data, with the source read and the provenance recorded, is a deliverable of L4 and precedes every L4 gate case that is compared with data. No non-condensable phase is on the path to the DCD steady state.

### 4. Negative pressure (request 4)

**Decided by D19: there is no condition on the sign of $p_k$.** The kernels remove the test $p_k\le0$. A state is inadmissible exactly under the conditions of ADR 0019 §1; for the stiffened gas that is $p+p_\infty\le0$ through its EOS status, for the ideal gas $e\le0$. The status type is the one shared type of ADR 0019 §2.

### 5. Lock parameters (request 5)

- **$\alpha_{\min}$ is a field of the model configuration with the default $u^{1/3}$** (D19). The value 0 is not a default; a configuration with $\alpha_{\min}\le0$ is an input error.
- **The lock is mandatory for $n\ge3$** (T2 Def. 2.9, P12). A law with $n\ge3$ and no $\tau_\star$ is an input error. Switching the lock off is an explicit option for verification cases and is written to the result.
- **$\tau_\star$ is a declared model input, one value per case, fixed for the run.** The kernels have no default, because the rule needs data they do not have. The case setup (L4) computes the default by rule (M4) with equality, which is the weakest lock the rule allows:
  $\tau_\star=\min\big(D_h/c_g,\ 1/\omega_{\rm tl}(\alpha_\star)\big)$, evaluated with the smallest $D_h$ of the model, at the highest system pressure declared for the case, with $g_{\max}=1/h_{\rm eff}$ and $h_{\rm eff}=\min_e\Delta s_e/(N+1)$. This reading of "the steepest gradient the discretisation can carry" is a convention and is part of the sensitivity study below.
- It is not recomputed per slab: a model parameter must not depend on the march, and (M4) asks for the highest system pressure, which is a property of the case.
- $\alpha_\star=10^{-2}$ stays the default of T2 and is a declared model input.
- **Reported per slab:** $\tau_\star\,\omega_{\rm tl}(\alpha_\star)$ at the current state (above one means that the rule is violated by the state), and the lock stiffness $\kappa$ of Decision 9.
- The sensitivity study of $(\alpha_\star,\tau_\star,\alpha_{\min})$ that T2 §11 asks for is an L4 gate item. For $\alpha_{\min}$ it is the one of ADR 0019 §4.

### 6. Maxwell–Stefan diffusivity (request 6)

- **No cap in the library default.** The margin $\epsilon=0.1$ of T2 (M1) is a chosen number (issue #63) and a cap changes the physics without notice.
- The gas–gas drag uses the physical binary diffusivity $\mathcal D_{jj'}(p,T)$ as data under D4, from a source that was read. For verification a constant is allowed (D5).
- **Reported per slab:** the largest gas–gas slip relative to $c_{g,\min}$ (the monitor exists). T2 Prop. 3.7 puts the loss of real eigenvalues at a slip of about $2c_{g,\min}$; that statement is numerical and is quoted with the report, not used as a rejection.
- The cap of (M1) is available as an opt-in declared model input $\epsilon$. Where it is active it is counted per slab and reported.
- Issue #63 keeps the task of deriving a cap from the hyperbolicity bound; a derived cap can become the default by a recorded decision.

### 7. Status channel (request 8)

- **The `SystemLaw` concept gets `status(q, a)`, returning the shared status type of ADR 0019 §2** (values 0, 1, 2; worst of = maximum). `admissible(q, a)` stays and is the hard test of ADR 0019 §1; it is false exactly when `status` is `invalid` or an exact condition fails.
- Faces keep the `valid` flag of the fluctuation result. `face_status` is not part of the concept: a state on the face path is not a state of the solution, so an `extended` status there is not counted.
- The slab counts the three reported indicators of ADR 0019 §1 from `status` per slab and phase.
- The concept change is made in the first pull request that consumes it (WP-L3), not in PR #67.

### 8. D17 magnitude of the volume fractions (request 9)

**Their own magnitude, $\alpha_l$ at the slab-start state**, evaluated per element and field in the same way as the phase magnitudes. This is D17 as written, and it is the premise of the derivation of $\alpha_{\min}$ in ADR 0019 §4: the stored fractions are scaled by their own magnitude, so the fraction obtained by cancellation is resolved to $u^{2/3}$ absolutely. A trace gas keeps its relative resolution.

### 9. $\alpha_{\min}$ as a conditioning parameter

- The finding is confirmed in this form: with the lock, the gas–gas pressure and velocity rows contain terms of size $\kappa$ times the other terms of the row, with $\kappa=\omega\,\Delta t/\tau_\star$ and $\omega\le2\alpha_\star/\alpha_{\min}$ (T2 Def. 2.9).
- **Relation to D17 (derived here, not measured).** $T=\lvert J\rvert U$ of such a row is $\kappa$ times the size $X$ of its non-lock terms. Near gas–gas equilibrium the predictor residual is small and the D17 floor decides: the row is accepted at $\lvert F\rvert\le100\,\gamma_n\,\kappa X$. The non-lock physics of that row is then resolved to $100\,\gamma_n\,\kappa$ relative to its own size. It reaches the residual tolerance $u^{1/3}$ at
  $\kappa^*=u^{1/3}/(100\,\gamma_n)$, and nothing is resolved beyond $\kappa=1/(100\,\gamma_n)$. For the declared pointwise count of $n=3$ phases, 344 (the element pipeline adds to it), $\gamma_n=3.8\times10^{-14}$, so $\kappa^*\approx1.6\times10^{6}$.
- **With the D19 default the lock weight is bounded by $2\alpha_\star/u^{1/3}\approx3.3\times10^{3}$** for $\alpha_\star=10^{-2}$. The D19 default is therefore also the value that keeps $\kappa$ below $\kappa^*$ for slabs up to about $480\,\tau_\star$. A smaller $\alpha_{\min}$ buys nothing in resolution (ADR 0019 §4) and costs conditioning in proportion to $1/\alpha_{\min}$. The default does not change.
- **$\kappa$ is a reported indicator** (largest value per slab, next to $\kappa^*$). It does not reject a slab and does not limit the slab length (D16).
- **Correction of ADR 0019.** Its alternative "$\alpha_{\min}$ from the lock stiffness: rejected, the stiffness gives no bound" is right for the linear solve, where the lock Jacobian is in the preconditioner exactly. It is not right for what the residual test resolves under D17, which the stiffness does bound, as derived above. The decision of ADR 0019 is unchanged.
- L4 measures this with KINSOL and the D17 scaling: the trace-liquid case at $\alpha_{\min}=u^{1/3}$ and at $u^{1/4}$, with $\kappa$, the status of every solve and the step-tolerance stops (D24 §1). If the measurement contradicts the derivation, the question returns to the decision authority.

### 10. Operation count (request 10)

- **The declared operation count of a kernel is an upper bound, by inspection, of the number of floating-point operations on which one residual entry depends**, with a library function counted as one operation. The count of a law is composed as in `stdg::euler`: the pointwise count of the law plus the count of the element pipeline.
- The formula of the PR, $32+48n+24\binom n2+96\binom{n-1}2$, is accepted as the declaration of `bn::law`.
- **Every law that declares a count has a test that measures the rounding error of its residual entries against $\gamma_n T$** and prints the ratio (the margin). The assertion that the ratio is at most one is a round-off identity in the sense of D16. `stdg::euler` reports a margin of about 100 (issue #76).
- A count that is too small shows as `step_tolerance` stops (D24 §1).

## Alternatives considered

- **Dissipation (b) now.** Rejected: an eigen-decomposition of size $4n-1$ and its derivative at every face node, with no measured defect of (a) to justify it.
- **Dissipation (c) as the default now.** Not adopted without the comparison; it is the first thing L4 measures.
- **Symmetric Dalton variant, or real-gas non-condensables.** Rejected: both put a steam EOS quantity or a real-gas $T_im_iR_i$ on the face path and lose the closed form; D4 prescribes ideal non-condensables.
- **Keep $p_k\le0$ invalid until issue #65 is closed.** Rejected: D19 decided it.
- **$\tau_\star$ recomputed per slab from the state** (the PR's recommendation). Rejected, see Decision 5.
- **A library default for $\tau_\star$.** Rejected: it would be a number without the data of the rule.
- **The diffusivity cap with $\epsilon=0.1$ as the default.** Rejected, see Decision 6.
- **`face_status` in the concept.** Rejected, see Decision 7.
- **Magnitude 1 for the volume fractions.** Rejected: it gives a trace gas an absolute resolution only, and it is not D17.
- **A smaller default $\alpha_{\min}$,** or a limit on the slab length from $\kappa^*$. Rejected, see Decision 9.
- **An operation count measured instead of declared.** Rejected: the bound must hold a priori (D17); the measurement checks the declaration.

## Consequences

- **PR #121** changes: remove the test $p_k\le0$ from `to_primitive`, `eos.hpp` and the documentation, and add a test with a stiffened liquid at negative pressure; default `alpha_min` $=u^{1/3}$ and reject $\alpha_{\min}\le0$; for $n\ge3$ require $\tau_\star>0$ or the explicit lock-off option; document `max_speed` and the `rusanov` kind as in Decision 1; add the rounding test of Decision 10; `docs/bn.md` records these decisions in place of "Decisions requested", marks (a) as a recorded deviation from T2 Remark 5.8 for $n\ge3$, and either adds a test that prints the scaled norm of the relaxation Jacobian or withdraws the figure $5\times10^{11}$.
- **L4** (and WP-L3 for the parts with $n=2$): option (c) and the comparison; the $c_v(T)$ fit; $\tau_\star$ from (M4) in the case setup; the reported indicators $\kappa$, $\tau_\star\omega_{\rm tl}$ and slip; the sensitivity study; a bound of the spectral radius with Dalton forces.
- **WP-L3** extends the `SystemLaw` concept by `status`.
- **Issue #63** gets two items: the cap derived from the hyperbolicity bound, and the spectral bound with Dalton forces.
- T2 Remark 5.8 and ADR 0019 are read with this record; their texts are amended at the next revision of each.
