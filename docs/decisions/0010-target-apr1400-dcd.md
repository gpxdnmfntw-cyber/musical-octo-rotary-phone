# 0010. Target: reproduction of APR1400 DCD analyses

Status: Accepted

Source: PLAN.md D10

## Context

The code's target application is the set of APR1400 Design Control Document (DCD) analyses. The DCD inputs are partly redacted (PLAN.md D10).

## Decision

- Reproduce APR1400 DCD analyses layer by layer, in the order given in PLAN.md §3: Chapter 15 non-LOCA (15.1–15.3), SGTR (15.6.3), SBLOCA, LBLOCA (15.6.5), and Chapter 6 containment.
- The DCD comparison is code-to-code.
- Internal verification and separate-effect validation gates remain mandatory.
- Redacted DCD inputs are documented as assumptions.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Layer L8 compares trends and timings against the DCD, with documented discrepancies (PLAN.md §3).
- Each layer must pass its own gate before dependent layers start (CONTRIBUTING.md, ADR 0013).
