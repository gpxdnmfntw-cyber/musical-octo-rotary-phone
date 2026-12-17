# 0008. Heat structures: 1D axisymmetric radial conduction

Status: Accepted

Source: PLAN.md D8

## Context

Heat structures (rods and pipe walls) exchange heat with the fluid. The solver uses the same space-time slabs as the fluid (ADR 0002). Axial conduction in walls is not part of version 1 (PLAN.md D8).

## Decision

- Model conduction as 1D axisymmetric radial conduction at each centerline station.
- If the inner radius $r_i=0$, the structure is a solid cylinder (rod). If $r_i>0$, it is a pipe wall.
- The fluid can be inside a pipe, around a rod, or in an annulus.
- Use Chebyshev polynomials in $r$, with parity regularity at $r=0$.
- Use the same space-time slabs as the fluid, and couple monolithically through KINSOL.
- No axial wall conduction in version 1.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Axial wall conduction is deferred (PLAN.md §5).
- Theory chapter T5 covers $r$-weighted forms, regularity at $r=0$, wall coupling and conjugate interface conditions.
- Layer L5a gate: analytic conduction, heated pipe, and a coupled kinetics–rod test (PLAN.md §3).
