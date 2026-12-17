# 0005. Interphase exchange: entropy-consistent finite-rate relaxation

Status: Accepted

Source: PLAN.md D5

## Context

Phases exchange pressure, velocity, temperature and Gibbs energy at finite rates (PLAN.md D5). Non-condensable gases do not transfer mass with water. Degradation of condensation by non-condensables is represented through the rate closure.

## Decision

- Use entropy-consistent finite-rate relaxation of pressure, velocity, temperature and Gibbs energy for all phase pairs.
- Rate coefficients come from a pluggable closure: constants for verification, correlations for applications.
- Gas–gas pairs relax near-instantaneously.
- There is no mass transfer between non-condensable gases and water.
- Non-condensable degradation of condensation is represented via the rate closure.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Constant rate coefficients are used for verification. Correlation-based closures are used for applications.
- Layer L3 covers two-phase water/steam relaxation. Layer L4 covers gas–gas relaxation (PLAN.md §3).
- Theory chapter T2 covers entropy-consistent relaxation.
