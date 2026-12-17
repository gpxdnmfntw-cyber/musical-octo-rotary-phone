# 0057. Entropy in the slab: what a gate may assert, the reports of D25 for systems, and the second trigger

Status: Accepted

Source: issue #91 (decision request 3 of PR #148), review 6384807451 item B2 and verified item 3, ADR 0025 §1

Summary: **No sign of the entropy is asserted for a slab with transport: the scheme has no discrete entropy inequality, and the measured decrease is far beyond round-off.** The total entropy change per slab is a reported indicator next to its rounding bound. The entropy assertion of the relaxation tests stays as the acceptance criterion of #91 and is labelled as measured, not proved. The D25 reports for discontinuity cases (DMP count and largest excess) are owed by the L3 gate, per field. The entropy indicator of D25 option (d) is not adopted as a trigger: none of its three conditions exists. The L3 gate may close without it, with each shock case also run on all-FV rows. ADR 0057.

## Context

- PR #148: relaxation tests (uniform states) assert that the total entropy of the slab-start data does not decrease beyond the rounding bound of its evaluation; smallest step −0.0078 of the bound. Water / steam / N₂ double shock tube: accepted, admissible, conservation identity ≤ 4.2e-4 of its bound, 0 FV element-slabs, and the total entropy decreases by 26.6 J/K/m, smallest step −1.9e7 of its rounding bound.
- T1 §6.3: SBP and split-form entropy stability do not transfer to CGL collocation (Prop. 6.3); nonlinear stability is not guaranteed. T2: the entropy statements are for the relaxation ODE (Props. 4.3 to 4.5) and for the PDE with Dalton forces (Prop. 3.6); none is a statement about the discrete slab.
- ADR 0025 §1: only exact admissibility flags; the DMP is reported; option (d) becomes a trigger only by a recorded decision after (i) a derivation of an element-wise entropy inequality for the scheme with its numerical entropy flux, (ii) the measurement that it flags nothing in the smooth order tests, (iii) the measured change of DMP excess and error on Burgers and shock-tube cases; "every gate case with a discontinuity reports the DMP count and the largest excess relative to the data range next to its error"; "the question is put again before the L3 gate".
- Issue #129 (the theory task for option (d)) was closed into the checklist of #141; nothing was delivered. Review B2: `SystemSubcellStats` has no DMP fields and no L3 case reports them.
- The entropy is concave in the conserved variables, so at fixed totals an oscillating profile has less entropy than a monotone one. A decrease of the total entropy at a conserved state is therefore a measure of oscillation of the unlimited DG data.

## Decision

1. **Asserted.** Only the relaxation tests without transport, as criterion 2 of issue #91, in their present form (no decrease beyond the rounding bound of the evaluation). The test and the report say that this is a measured property of the time-DG, not a theorem. The theory track is asked to prove or refute it for the upwind time-DG of T1 §4.1 with a concave entropy (checklist of #141). If it is refuted the assertion becomes a report.
2. **Not asserted.** For a slab with transport no sign of the total or element entropy is a gate, in any encoding. G6 of `docs/gates/L3.md` reads "accepted, admissible, conservative; entropy decreases; not entropy-stable at discontinuities".
3. **Reported for every gate case with a discontinuity:**
   - the total entropy change per slab relative to its rounding bound, the smallest value and the sum (closed or periodic cases; with open ends also the entropy flux through the ends);
   - the DMP report of D25, per field: the test of L1-D note §4.2 applied to each volume fraction and each phase density, with the count of violating element-candidates and the largest excess relative to the data range. For systems this is an indicator and not a principle (L1-D note §9.2), and it is labelled so;
   - `SystemSubcellStats` carries the counts.
4. **Second trigger: not adopted.** Conditions (i) to (iii) of ADR 0025 §1 are unchanged and unmet. The measured entropy decrease is the evidence that the task is needed, not a substitute for it. Issue #129 is reopened by the lead as a task of its own.
5. **L3 gate.** It may close without a second trigger. Each shock case of the gate (RP1, the near-pure interface, the three-phase tube, the blowdown) is also run with every element on the subcell rows and reports the same quantities; the pair is the first data for condition (iii). Until a trigger exists, results at discontinuities are described as admissible and conservative, and not as entropy-consistent.

## Alternatives considered

- **Assert a non-decreasing total entropy for shock cases.** Rejected: false for the scheme as measured, and no theorem.
- **Adopt the entropy sign as a trigger now, with the total entropy as the indicator.** Rejected: the total is not element-wise, has no numerical entropy flux, and its behaviour on the smooth order tests is unknown (ADR 0025 §1).
- **Drop the entropy assertion of the relaxation tests.** Not adopted: it is the criterion of #91 and holds in every run; its status is stated instead.

## Consequences

- **PR #148:** the reports of Decision 3 and the wording of Decision 2 (review B2). The all-FV runs of Decision 5 belong to the gate report that closes L3.
- Issue #141: two items, the time-DG entropy statement for relaxation and option (d).
