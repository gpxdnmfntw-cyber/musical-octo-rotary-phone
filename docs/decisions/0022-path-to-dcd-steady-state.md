# 0022. Path to the DCD steady state: two gates, steady solve with calibration equations

Status: Accepted

Source: PLAN.md D22

## Context

The layer roadmap (PLAN.md §3) reaches the plant model only in L8, after all physics layers. The steady-state goal (ADR 0021) needs a subset of those layers. At the time of this decision L0 is complete, the single-phase kernels, network format and preconditioner are merged, the system slab (#67), the limiter (#75), the surrogate pipeline (#72), junction theory (#59) and Jacobian theory (#66) are in review, and work packages for heat structures, Baer–Nunziato kernels, plant data and the pump are running.

The questions were: which model is the minimum, what may be simplified and what that does to the 1 % claim, and how the steady state is computed.

## Decision

- Two gates. M1: single-phase primary loop with the steam generator secondary side and the pressurizer imposed as boundary conditions. M2: the boiling secondary side with the two-phase model, a separator node and a two-phase pressurizer volume node. The goal of ADR 0021 is met at M2.
- M1 claims the primary side only and is always described that way.
- The steady state is computed as a root of the steady residual by pseudo-transient continuation with the D17 scaling, followed by a null transient with the transient solver.
- Calibrated quantities add one unknown and one equation each to the same nonlinear system.
- One average core channel and one bypass channel; loops modelled individually; tube bundles and rod bundles by multiplicity; the pressurizer as a volume node.
- Work packages, dependencies and gates are in `docs/roadmap-dcd-steady.md`.

## Alternatives considered

- Wait for the full layer sequence L3–L7 before any plant model. Rejected: the single-phase loop exercises the topology, the pump, the heat structures, the scaling and the steady solver early, and none of that work is discarded at M2.
- Declare the goal met at M1. Rejected: with the secondary side imposed, the steam generator inventory and the feedwater and steam flows are not computed, and the cold leg temperature is set by an imposed coefficient. The claim would cover only part of the DCD state.
- A homogeneous-equilibrium secondary side as a shortcut to M2. Rejected: it would be a second flow model beside the n-phase Baer–Nunziato model, which PLAN.md L4 names as the sole production model, and the inventory depends on the slip between the phases.
- Reach the steady state by running the transient solver with proportional-integral controllers on flow, level and temperature. Rejected: the controller gains are hand-picked numbers (against D16), convergence is slow on the slowest time constant, and the result depends on the controller.
- Direct Newton solve of the steady residual without continuation. Rejected as the only method: a pumped loop started from rest is far from the root. It remains the limit of the chosen method.
- One-dimensional stratified pressurizer. Deferred to L7: it adds spray, heaters and level tracking, none of which the steady state uses.

## Consequences

- L1-B (#67) is on every path and is the most urgent open pull request.
- WP-L3 is the longest chain to M2 and starts before M1 is reached.
- New theory chapters are needed for the steady solve (T8) and for the wall and interphase closures of the secondary side (T9); PLAN.md §3b is extended when they are merged.
- If the two-phase steady state cannot be obtained, the project can state the M1 result only, in the M1 wording.
- The same input and solver serve the transients of L8.
