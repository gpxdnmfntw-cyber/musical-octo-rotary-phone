# 0002. Time coupling: implicit space-time DG slabs with KINSOL

Status: Accepted

Source: PLAN.md D2

## Context

The solver must handle both fast and slow transients (PLAN.md D2). Space-time DG is used as the discretisation (ADR 0003).

## Decision

- Use implicit space-time DG slabs for fast and slow transients.
- Use SUNDIALS KINSOL as the nonlinear backend: Jacobian-free Newton–Krylov (JFNK) with SPGMR/SPFGMR, and an element-block preconditioner set through `KINSetPreconditioner`.
- Use Anderson fixed-point iteration as a fallback.
- Use low-Mach-corrected fluctuations.
- All slabs, heat structures and kinetics are assembled into one KINSOL residual (PLAN.md §2).

## Alternatives considered

- Anderson fixed-point iteration, kept as the fallback to KINSOL (PLAN.md D2).
- Preconditioner variants are an open benchmark item (PLAN.md §4). Other alternatives: not recorded in PLAN.md.

## Consequences

- The exact Jacobian structure of the slab residual matters for the preconditioner. Jacobian entries are computed from exact coefficient derivatives (ADR 0004) and exact feedback Jacobians (ADR 0009).
- SUNDIALS is a required third-party dependency (ADR 0012).
- Layer L0 gate: JFNK convergence with the block preconditioner (PLAN.md §3).
