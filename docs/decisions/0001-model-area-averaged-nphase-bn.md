# 0001. Model: area-averaged n-phase Baer–Nunziato

Status: Accepted

Source: PLAN.md D1

## Context

The code must reproduce APR1400 DCD analyses (ADR 0010). PLAN.md §2 gives the reference governing equations for $k=1..n$ phases with flow area $A(s)$ along arc length $s$ and $\sum_k\alpha_k=1$.

## Decision

Use an area-averaged (quasi-1D along a centerline) n-phase Baer–Nunziato model. Phase 1 is liquid water, phase 2 is steam, and phases 3..n are non-condensable gases. Each is a separate BN phase with its own $\alpha_k,\rho_k,u_k,p_k,E_k$.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- The N-phase interface closures $P_{kl},V_{kl}$ are required for all phase pairs. Candidates are benchmarked in layer L4 against the entropy inequality (PLAN.md §2, theory chapter T2).
- Geometry enters through $A(s)$ and gravity, which are defined per pipe (ADR 0007).
- Interphase exchange between all phase pairs is handled by the relaxation closure (ADR 0005).
