# 0058. Subcell rows at an open end: boundary data at the upper edge of the time subcell

Status: Accepted

Source: issue #91 (decision request 4 of PR #148)

Summary: **Confirmed: a subcell row at an open end evaluates the boundary condition at the time level of the row, the upper edge of its time subcell.** That is backward Euler, as for every other term of the row. A boundary condition depends on the point through `side` and `t` only; the index in `BoundaryPoint` means nothing it may use. A node with unknowns of its own is not covered and follows the rule of DG|FV faces. ADR 0058.

## Context

- The subcell rows are backward Euler on the time subcells: the unknown W_b is the state at τ = e_{b+1}, and every flux of the row is evaluated there (L1-D note §5.2).
- PR #148: `boundary_fv` calls `ghost(BoundaryPoint{side, b, tau = e_{b+1}, t}, W_b, a)`. The DG rows call it at the padded τ-nodes. `BoundaryPoint::node` is documented as "tau-node index on the padded CGL grid (0..Mt)". The boundary conditions in the tree use `p.t` only.
- At a DG|FV face the DG side contributes the exact τ-subcell average of its trace; that is a state of the solution, linear in the unknowns.

## Decision

1. The boundary condition of a subcell row is evaluated at t = tⁿ + (Δt/2)(1 + e_{b+1}) with the interior state W_b of that level. The end flux of the slab is Σ_b h_b Φ_b, which is what the conservation identity of an FV end element uses.
2. For data that vary in time this is the right-endpoint rule: first order in Δt, the order of the rows. Data with a jump inside a slab are seen by the subcell that contains the jump.
3. `BoundaryPoint`: `side`, `tau` and `t` identify the point. `node` is an ordinal of the caller (padded node or subcell) and a boundary condition must not index data with it. The comment in `system_law.hpp` says so.
4. Averaging the data over the time subcell is not adopted: the ghost state is a nonlinear function of data and interior state, the interior state is the level value, and the average of admissible data need not be admissible for a non-convex domain (ADR 0019 §3).
5. Node conditions with unknowns (junctions, volumes; `net::NodeCondition`, issue #117) are not boundary data. Where such a node meets a flagged end element the node's τ-series is read through its τ-subcell averages, as at a DG|FV face, so that both sides see the same Σ_b h_b G_b. This is decided in the design brief of that work.

## Alternatives considered

- **Subcell midpoint or subcell average of the data.** See Decision 4; the midpoint is not the level of the implicit row.

## Consequences

- **PR #148:** the comment of `BoundaryPoint`; a conservation test with an open FV end (`end_flux_integrals` refuses FV end elements today; non-blocking item of the review).
