# 0007. Geometry: pipes as Chebyshev centerline curves

Status: Accepted

Source: PLAN.md D7

## Context

Pipes have arbitrary 3D shape, and the area-averaged model (ADR 0001) needs flow area, hydraulic diameter, gravity direction and curvature along the pipe (PLAN.md D7).

## Decision

- Define each pipe by a set of 3D points, which are fitted to a Chebyshev centerline curve.
- Compute arc length, tangent (for gravity) and curvature from exact derivatives.
- Compute $A(s)$ and $D_h(s)$ for each pipe.
- Networks of pipes, with junctions and 0D volumes, are introduced from the start of layer L6.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Layer L1 implements $A(s)$, gravity and the path-conservative $\partial_sA$ term (PLAN.md §3).
- Well-balancing of the $\partial_sA$ term is covered in theory chapter T2.
- Junction and network behaviour is deferred to L6 (theory chapter T6).
