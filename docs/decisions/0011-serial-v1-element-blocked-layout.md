# 0011. Parallelism: serial v1 with element-blocked layout

Status: Accepted

Source: PLAN.md D11

## Context

The solver uses a block preconditioner over elements (ADR 0002). PLAN.md D11 sets the parallelism for the first version.

## Decision

- Version 1 is serial.
- Data uses a contiguous, element-blocked layout.

## Alternatives considered

- MPI and GPU parallelism are deferred (PLAN.md §5). No other alternatives are recorded in PLAN.md.

## Consequences

- MPI and GPU support are out of scope for version 1 (PLAN.md §5).
- The element-blocked layout is the input to the element-block preconditioner (ADR 0002).
