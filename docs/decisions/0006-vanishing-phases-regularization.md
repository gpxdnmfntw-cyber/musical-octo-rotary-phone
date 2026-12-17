# 0006. Vanishing phases: residual volume fraction and positivity

Status: Accepted

Source: PLAN.md D6

## Context

A phase can nearly disappear (its volume fraction $\alpha_k\to 0$). The scheme must stay positivity-preserving and entropy-satisfying in that regime, and the Newton solve (ADR 0002) must keep positivity.

## Decision

- Impose a residual minimum volume fraction $\alpha_{\min}$, with $\alpha$-scaled relaxation, so that a trace phase is slaved to the others.
- Use a positivity-preserving, entropy-satisfying low-order path-conservative scheme as the subcell fallback and as the basis of the preconditioner.
- Enforce positivity in Newton by KINSOL constraints or by a variable transform. The choice is made by benchmark.
- A complementarity or semismooth formulation for phase disappearance is a later research branch.

## Alternatives considered

- KINSOL constraints versus a variable transform for positivity in Newton (PLAN.md D6, §4, benchmark item).
- Complementarity/semismooth formulation for phase disappearance. This is deferred to a later research branch (PLAN.md D6, §5).

## Consequences

- Layer L1 includes a positivity-preserving FV fallback. Layer L3 includes residual $\alpha$ and positivity (PLAN.md §3).
- Theory chapter T2 covers vanishing-phase regularization.
- The complementarity formulation is out of scope for the current layers.
