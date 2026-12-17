# 0084. Stagnant branches: which rank evidence PR #173 carries, and what is measured with the heat terms

Status: Accepted

Source: issue #168 (open item 3 of PR #173), ADR 0070 §5, ADR 0068 §1 and §2, ADR 0069, ADR 0026 §5, T8 Prop. 3.4 and Remark 3.5

Summary: **PR #173 carries the measured rank of its test shape, named as a test shape and not as M1, and measures the kernel that it says prevents the M1 shape: the same ring closed, with the surge line as the only pressure boundary and both branches replaced.** The reduced M1 shape with a heat source and a temperature-dependent sink is measured in the follow-up of WP-NSS once P1 is merged. The rank of the M1 model itself is measured in PR #153 (P4) before any gate evidence is taken. A deficient result at either stage returns to the decision authority with its singular vector (ADR 0070 §5). ADR 0084.

## Context

- ADR 0070 §5: the rank check on the solved system must be regular; that the replacement achieves it "is argued, not measured".
- PR #173 measures it on a ring with a pump and port losses, a feed and a bleed, a vertical dead-end stub UHP–UH and a surge line to a reservoir (N = 2, ideal gas, gravity). Rerun for this record at `28f69be`: σ_min/σ_max 1.342e-4 with both branches replaced, 5.354e-21 as drawn, 6.539e-16 with only UHP/UH replaced, 1.141e-20 with only SURGE replaced, γ_n 1.599e-14.
- That shape is not M1. PR #173 states: without the heat terms of P1 a ring whose only pressure boundary is the surge line has an undetermined temperature of its own, and an energy border cannot fix it because ρe depends on p only for these gases. The test sets the ring temperature by a throughflow and takes the reservoir pressure from the network without the surge line. The statement about the closed ring is argued in the pull request, not measured.
- At M1 the ring temperature is set by the core heat and by a sink that depends on the fluid temperature (ADR 0069). Network pipes get sources with P1 (ADR 0068 §2); the wall-heat slot is filled by PR #153.

## Decision

1. **PR #173, now.**
   - The table of the test shape stays, under the heading it has in `docs/steady.md` §10 ("Test shape: not M1 as such"). The description and the document do not call it the M1 shape without that qualification.
   - One more measurement: the rank check of the solved system (both branches replaced) on the closed shape, that is, the ring without feed and bleed, with the surge line to the reservoir as the only pressure boundary, at a state that is a root to rounding (for example the certified ring of test (a) with the stagnant branches attached at p_J). Reported: σ_min/σ_max, γ_n and the largest components of the singular vector.
   - If it is deficient, as the pull request argues, the test asserts it and the document names the mode; this is the kernel that the heat terms must remove. If it is regular, the argument is wrong and test (b) is run on the closed shape in PR #173.
2. **Follow-up of WP-NSS, after P1** (the pull request of ADR 0083 §4): the closed shape with the source law of P1, a prescribed heat rate in one pipe and a sink that depends on the fluid temperature in another, the surge line the only pressure boundary. Required: rank check of the solved system regular; each branch alone and the system as drawn reported; the four tests of ADR 0082; null transient at the initial guess.
3. **PR #153 (P4).** The rank check of the solved system on the M1 model (`primary.net`, the heat terms of ADR 0069, the EOS of the trial solve) is run at the stage 1 state and reported in the gate report with σ_min/σ_max, γ_n and the stagnation report of ADR 0082 §7. No M1 gate evidence and no snapshot is taken before it is regular.
4. **Deficient at item 2 or 3:** the singular vector and its largest components return to the decision authority; the next option is T8 Q4 (ADR 0070 §5). Nothing is tuned to make it regular.
5. PR #173 is not held for items 2 and 3.

## Alternatives considered

- **Hold PR #173 until P1.** Rejected: its kernel is reviewed now, and P4 waits for it.
- **Accept the test shape as the evidence of ADR 0070 §5 for M1.** Rejected: the pressure boundary and the mechanism that sets the ring temperature differ from M1.
- **An energy border on the closed ring to make it testable now.** Rejected as stated in PR #173 (ρe depends on p only), subject to the measurement of item 1.
- **Only PR #153 measures.** Rejected: a deficiency found at the gate costs a cycle that a test of six pipes finds earlier.

## Consequences

- PR #173: item 1. Follow-up issue of WP-NSS: item 2. PR #153: item 3 in its driver and gate report.
