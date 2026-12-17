# 0016. Solver tolerances: KINSOL defaults only

Status: Accepted

Source: PLAN.md D16

## Context

Every implicit slab is solved by KINSOL (ADR 0002). Hand-picked stopping tolerances and rejection thresholds in library code and tests depend on the problem and hide what "converged" means (PLAN.md D16).

## Decision

- Nonlinear stopping uses KINSOL's default tolerances: `fnormtol` = uround^(1/3) and `scsteptol` = uround^(2/3).
- The residual and unknown scaling are defined by the discretization (ADR 0017). With fixed tolerances, the scaling decides what converged means.
- Library defaults contain no hand-picked tolerance gates.
- Conditioning and positivity indicators are reported, not used to reject, unless the quantity is exactly invalid: a zero or non-finite pivot, a non-finite residual or P⁻¹v, or an inadmissible state.
- Tests may assert convergence orders and round-off identities, not tuned solver thresholds.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- The scaling must be chosen so that the default tolerances are meaningful for every slab. This is ADR 0017 (D17).
- KINSOL's initial-guess test (`‖f_scale·F(u0)‖∞ ≤ 0.01·fnormtol`) and step test (`scsteptol`) act with the same defaults, so the scaling also decides when a slab is accepted without iterating.
- Gate tests report solver statistics instead of asserting iteration-count thresholds.
