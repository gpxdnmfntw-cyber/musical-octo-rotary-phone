# 0003. Basis: Chebyshev, CGL nodes, Legendre-test lifting

Status: Accepted

Source: PLAN.md D3

## Context

The space-time DG discretisation (ADR 0002) needs a basis in space and time, a treatment of nonlinear terms, and a way to lift fluxes without a mass matrix.

## Decision

- Use Chebyshev polynomials $T_n$ in space and time, with Chebyshev–Gauss–Lobatto (CGL) nodes.
- Use Legendre-test lifting, giving a mass-matrix-free strong form.
- Evaluate nonlinear terms by CGL collocation and the discrete cosine transform (DCT).

## Alternatives considered

- Dealiasing by padding is a benchmark item. The choice between no dealiasing and padded dealiasing is decided by benchmark (PLAN.md D3, §4).
- Other alternatives: not recorded in PLAN.md.

## Consequences

- Dealiasing is not yet decided.
- Expected polynomial degree range is $N=2$–$6$ (PLAN.md §4, to be confirmed by benchmark).
- The theory chapter T1 covers the strong form, lifting, time upwinding, conservation, collocation and aliasing, and the slab residual and Jacobian structure.
- Layer L0 gate: spectral accuracy and order $N+1$ (PLAN.md §3).
