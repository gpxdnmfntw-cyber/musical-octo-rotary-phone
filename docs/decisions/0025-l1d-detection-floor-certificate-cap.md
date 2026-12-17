# 0025. L1-D robustness: trouble triggers, density floor of the extension, certificate cap, and the D15 exception for the subcell fallback

Status: Accepted

Source: PLAN.md D25, PR #75

## Context

PR #75 (L1-D, `docs/theory/L1D-robustness.md`) implements a-posteriori troubled-cell detection and a first-order implicit finite-volume fallback on the CGL(N+1) subcells. After its review it asks the decision authority for four decisions (PR body and comment 7784712130):

1. the oscillation indicator, options (a) PAD only, (b) the discrete maximum principle (DMP) as a trigger with round-off widening only, (c) the DMP on Riemann invariants or entropy for systems, (d) a discrete entropy-inequality indicator, (e) a labelled heuristic as an opt-in study option;
2. the density floor $\rho_0$ of the Euler extension (note §5.4), for which the prototype uses the hand-set value $10^{-8}$;
3. the cost cap `max_boxes = 4096` of the range certificate;
4. an exception to D15 for the finite-volume rows and mixed faces, which evaluate the flux at subcell averages.

Evidence used, all from PR #75 at head `10d0730`:

- Burgers, $u_0=0.5+\sin2\pi x$, $K=30$, $T=0.4$, six runs ($N=3..6$, CFL 1 and 4), C++ with KINSOL defaults and the scaling hook. Certificates refuted (PAD): 16 to 25 per run. DMP violations reported: 12 to 42 per run, largest accepted excess $5.8\times10^{-2}$ on a data range of 2. Every run ends inside the invariant region; $L^1$ errors $5.8\times10^{-3}$ to $1.6\times10^{-2}$.
- The review's measurements, quoted in note §4.3: the removed roughness trigger marks C⁰ kinks and every smooth extremum at $N=3$; the DMP flags smooth extrema.
- `test_cheb_bounds`: a curve minimum with margin $10^{-6}$ is undecided at 4096 boxes and certified at $2^{22}$. The review's near-vacuum case needs $4.19\times10^6$ boxes. A curve minimum at margin $m$ needs $O(\sqrt{\text{variation}/m})$ boxes with any enclosure of second order.
- Note §5.4: the extension replaces $\rho$ by $\rho_\varepsilon(\rho)\ge\rho_0/2$ in the velocity for $\rho<\rho_0$ and equals Euler for $\rho\ge\rho_0$. Prop. 5.6 and Cor. 5.7 need $\rho\ge\rho_0$. Euler exists only in the Python prototype, with minimum finite-volume densities $1.9\times10^{-2}$, $2.1\times10^{-3}$ and $2.8\times10^{-4}$ in the near-vacuum runs.
- D16, D19 (ADR 0019 §4, the derivation of $\alpha_{\min}$), D17 (magnitudes per element and field) and D24 §2 (tolerances and path parameters).

## Decision

### 1. Trouble triggers

- **The triggers of record are the exact admissibility conditions of D19 only** (option (a), as implemented): a refuted or undecided certificate on a DG element, an inadmissible subcell value on a finite-volume element, a non-finite value.
- **The DMP stays a reported indicator** (count, undecided count, largest excess). Options (b) and (c) are rejected as triggers: an exact DMP flags every smooth extremum, so the fallback would reduce smooth extrema to first order, and every relaxation of the DMP that avoids this needs a constant that D16 excludes from library defaults.
- **Option (d) is the candidate for a second trigger and is not adopted yet.** A wrong sign of the discrete entropy production is an exact condition of the kind D16 allows, and it does not fire at smooth extrema by construction. It becomes a trigger only by a recorded decision, after: (i) a derivation in the theory track of an element-wise entropy inequality for the space-time DG scheme with the numerical entropy flux it uses, with the statement of what is proved; (ii) the measurement that it flags no element in the smooth order tests of L1; (iii) the measured change of the DMP excess and of the error on the Burgers and shock-tube cases.
- **Option (e) is allowed** as an opt-in study option that is never a default. A result computed with it says so and is not gate evidence.
- Until (d) is decided, oscillations inside the admissible set are accepted and reported. Every gate case with a discontinuity reports the DMP count and the largest excess relative to the data range next to its error. The question is put again before the L3 gate (BN Riemann problems, blowdown).

### 2. Density floor of the extension

- **$\rho_0=u^{1/3}\,U_\rho$**, with $u=2^{-52}$ and $U_\rho$ the D17 magnitude of the density of that element and field in that slab: the magnitude of the unknown $A\rho$ divided by $A$ (for a BN phase, of $A\alpha_k\rho_k$ divided by $A\alpha_k$). It is recomputed with the D17 scaling for every slab and frozen within a solve (T1 C10).
- Derivation, the argument of ADR 0019 §4 applied to the density: with D17 the density unknown of an element is scaled by $U_\rho$, and Newton cannot separate iterates closer than the step tolerance $u^{2/3}$ in scaled units (D16). A subcell density is therefore known to $u^{2/3}U_\rho$ absolutely, and to the residual tolerance $u^{1/3}$ relatively exactly when it equals $u^{1/3}U_\rho$. Below that value the solver does not resolve the density, so the extension acts only where the result is not resolved anyway.
- $\rho_0$ may be given as a declared model input instead. A declared value is written to the result; a value below $u^{1/3}U_\rho$ is reported as below the resolution floor.
- **The hard condition is unchanged: $A\rho>0$ (D19).** An accepted subcell value with $0<\rho<\rho_0$ is admissible. It was computed with the extended flux, so it is counted per slab and reported (a fourth reported indicator in the sense of ADR 0019 §1). It never rejects a slab and never flags an element.
- **Sensitivity.** A gate case in which that count is not zero in an accepted slab is run a second time with $\rho_0=u^{1/4}U_\rho$ and reports the change of its figures of merit. No pass threshold is set here.
- The assumption $\rho\ge\rho_0$ of Cor. 5.7 is thereby checked for every accepted slab: it holds exactly when the count is zero.

### 3. Certificate cap

- **`max_boxes = 4096` and `max_depth` stay, as listed resource limits** (option (a)).
- **Classification.** The cap is not a tolerance: it cannot make an inadmissible state accepted, because an undecided element goes to the finite-volume rows, where every subcell value is checked exactly. It is also not a path parameter in the strict sense of D24 §2, because it can change the flag pattern and with it the discrete problem. It is a *resource limit with a safe resolution*. The three conditions of D24 §2 apply (listed with its value in the documentation, every use reported, no test asserts a tuned value), and two more:
  - a gate that measures an order or an identity reports the number of undecided certificates, and its evidence is valid only if that number is zero;
  - a test that exercises the cap sets the cap explicitly and does not rely on the default value.
- Option (b), raising or removing the cap, is rejected: the cost of a certificate at a margin near the rounding level is not bounded. Option (c), interval arithmetic, is not adopted: it makes the round-off statement rigorous but does not reduce the number of boxes, and rigour over the whole element is not required, because D19 asks for admissibility at the nodes where the residual evaluates the state and the fallback checks those exactly. "Certified" keeps the meaning the note gives it: certified up to the round-off estimate.

### 4. D15 exception

D15 gets one exception, recorded in PLAN.md D15 and ADR 0015:

> In elements switched to the subcell fallback of D6, the finite-volume rows and the faces between a finite-volume and a DG element evaluate the flux at subcell averages. The averages are obtained from the stored Chebyshev series by the exact subcell-average operator of `stdg::cheb` (`stdg/cheb/subcell.hpp`) and are internal to the residual. Stored and exchanged data remain Chebyshev series.

Reason: a positivity-preserving first-order scheme needs cell averages as states. The M-matrix argument of note Prop. 5.5 and the superadditivity argument of Prop. 5.6 are statements about subcell averages and do not hold for point values at CGL nodes. D6 already prescribes this fallback. The exception does not extend to DG elements, to data exchanged between modules or to any other module, and it needs no allowlist entry in `tools/ci/check_chebyshev_only.py`.

## Alternatives considered

- **DMP as a trigger (b), also on Riemann invariants or entropy (c).** Rejected, see Decision 1. The counts show the size of the effect: 39 to 42 DMP violations per run at CFL 1 against 20 to 25 refuted certificates.
- **Keep a roughness indicator with a constant.** Rejected in the review of PR #75 and by D16.
- **$\rho_0$ from the EOS table floor.** Rejected: the $\gamma$-law gas and the stiffened gas have no table floor, and below the floor of an IF97 table the EOS status is already `invalid` (D19).
- **$\rho_0$ only as a declared input, without a default.** Rejected: a default without a derivation would be a hand-picked constant, and a derivation exists.
- **A fixed number such as $10^{-8}$.** Rejected by D16; it also has a unit.
- **Remove the cap, or interval arithmetic.** See Decision 3.
- **Reject the D15 exception** and evaluate the fallback flux at CGL nodes. Rejected: the scheme would no longer be the finite-volume scheme whose positivity is proved.

## Consequences

- **PR #75** changes: the note records these decisions in place of "Decisions requested"; note §5.4 and the interface sketch of §8 use $\rho_0=u^{1/3}U_\rho$ and the count of accepted values below $\rho_0$; note §3 and the header of `bounds.hpp` use the classification of Decision 3; `test_cheb_bounds` sets the cap explicitly where it tests it; note §1.4 and `subcell_slab.hpp` cite this record for the D15 exception. The Python prototype keeps its hand-set constants and stays labelled as such; it is not gate evidence.
- The Euler fallback in C++ (L1 after L1-B) implements Decision 2 from its first version.
- `SubcellMarchStats` and the Euler/BN slab results carry: refuted, undecided, DMP count and excess, and the count below $\rho_0$.
- A theory task for option (d) is opened by the lead; it is not on the path to the DCD steady state, which has no discontinuity.
- PLAN.md D15 and ADR 0015 carry the exception.
