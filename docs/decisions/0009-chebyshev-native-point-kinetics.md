# 0009. Reactor kinetics: Chebyshev-native point kinetics

Status: Accepted

Source: PLAN.md D9

## Context

Reactor power and decay heat must be solved in the same time slabs and residual as the fluid and heat structures (ADR 0002). Decay heat and fission-product poisoning are included (PLAN.md D9).

## Decision

- Solve point kinetics with Chebyshev polynomials, in the same slabs and residual as the rest of the system.
- Use 6 delayed neutron groups.
- Decay heat follows ANS-5.1-2014 as the best estimate, with uncertainty multipliers. A DCD-matching decay-heat option is also provided.
- Include I/Xe and Pm/Sm poisoning.
- Include feedback from Doppler, moderator density and temperature, and boron, with exact Jacobians.

## Alternatives considered

- The DCD-matching decay-heat option is listed alongside the ANS-5.1-2014 best estimate (PLAN.md D9).
- Other alternatives: not recorded in PLAN.md.

## Consequences

- Layer L2b gate: analytic or reference point-kinetics solutions for step and ramp reactivity, ANS-5.1 tables, and Xe transients. Accuracy of order $2N+1$ at slab ends (PLAN.md §3).
- Theory chapter T4 covers stability, positivity, accuracy and feedback Jacobians.
- Coupled kinetics–rod testing is part of layer L5a (ADR 0008).
