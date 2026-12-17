# Roadmap to the APR1400 DCD steady state

This is the critical path from the current state of the integration branch to the goal set by the user: stdg reproduces the APR1400 DCD full-power steady state to better than 1 %. The target values, the classes of quantities and the meaning of "1 %" are defined in [app/apr1400/validation/steady-state.md](../app/apr1400/validation/steady-state.md) (decision D21). The choices below are decision D22 (PLAN.md §1, ADR 0022). The layer roadmap in PLAN.md §3 stays valid; this document orders the subset of it that the steady state needs.

## 1. Decisions

1. **Two gates.** M1: primary loop in single-phase liquid, steam generator secondary and pressurizer as boundary conditions. M2: the same model with the boiling secondary side and a two-phase pressurizer. The user's goal is met at M2. M1 is an intermediate result and is always described as "primary side, with the secondary side imposed and the walls in their steady limit" (D69).
2. **What M1 can and cannot claim.** With the secondary side imposed, the cold leg temperature is calibrated with the secondary-side heat transfer coefficient, and the steam flow is an energy balance on the boundary, not a model result. M1 does test the loop energy balance, the equation of state, the pump, the flow split, the pressure distribution and the solver on the real topology. M1 does not test the secondary inventory, the feedwater and steam flows, or the pressurizer state. These need M2.
3. **Why M2 needs the two-phase model.** The steam generator inventory (98,895 kg per SG) and the recirculating boiling flow cannot be represented by a boundary condition. They need the two-phase water/steam Baer–Nunziato model (layer L3), wall boiling heat transfer and interphase closures (part of L5b), and a separator.
4. **Steady-state method.** The steady state is the root of the steady residual of the whole coupled model, solved by KINSOL with the D17 scaling and default tolerances (D16). Globalization is pseudo-transient continuation: implicit pseudo-time steps with the D17 pseudo-mass matrix diag(T/U), the step growing as the residual falls, so that the iteration becomes Newton's method on the steady residual. A direct Newton solve from a cold start is not relied on. The result is then checked by a null transient with the transient space-time solver (steady-state.md §4.4).
5. **Calibration as equations.** Each calibrated quantity adds one unknown (a loss coefficient, a heat transfer coefficient, a fouling resistance, a level) and one equation (model value = target) to the same nonlinear system. No controller with an integrator is used to reach the steady state, and no parameter is adjusted by hand between runs.
6. **Pressurizer.** M1: pressure boundary at the surge line connection. M2: one two-phase volume node (liquid and steam regions at the common pressure, T6 volume node) with the water volume as input. A one-dimensional stratified pressurizer with spray and heaters stays in L7 and is not needed for the steady state.
7. **Core.** One average channel and one bypass channel. The fuel rod is a radial heat structure (T5) with a prescribed axial power shape. At steady state the power is an input; point kinetics is initialized at equilibrium (precursors in equilibrium, total reactivity biased to zero) and is exercised only in the null transient. No hot channel: the DCD hot-rod values are reported, not gated.
8. **Loops.** Two hot legs, two steam generators, four pump suction legs, four pumps and four cold legs are modelled individually, not lumped, so that the same input serves the transients of L8. The 13,102 tubes of a steam generator and the 56,876 fuel rods are each represented by one flow path and one heat structure with a multiplicity.
9. **Hydraulic resistances.** Wall friction from a single-phase friction factor correlation and the geometry. Form losses that the DCD does not publish are the calibration unknowns of steady-state.md §4.3; all other form losses are taken from the public geometry (WP-DATA) with a cited handbook value, and are listed as assumptions. D23 (ADR 0023) fixes the assumptions and their ranges; they are listed in steady-state.md §5.
10. **Public data.** Geometry, volumes, pump rated point and steam generator data come from the DCD tables cited in steady-state.md. Not published in the DCD text searched: loss coefficients, pump homologous curves, steam generator secondary internals, elevations other than in figures. WP-DATA records the source of each value used and marks every substitute (for example a generic homologous curve set) as an assumption (PLAN.md D10).

## 2. Work packages

Running packages are listed with the name they already have. New packages have an issue.

| WP | Content | Depends on | Gate |
|---|---|---|---|
| L1-B (#67) | Space-time slab for systems with non-conservative products | — | L1 gates in `docs/verification/L1.md` |
| L1-D (#75) | Troubled-cell detection, subcell fallback | L1-B | L1 gates |
| D17 implementation (#76, #77) | Per-slab solver scaling | L1-B | Mach 1e-3 gate with default tolerances |
| L2-A (#72), L2-C (#54, #83), L2-V | Surrogate fitting, candidate (B), EOS choice | — | L2 gate, candidate chosen |
| L2b-PK (#57) | Point kinetics, decay heat, poisoning | — | L2b gate |
| T6 (#59), `stdg::net` update (#68) | Junction and volume-node theory; network components | — | Theory review |
| T7 (#66) | Analytic Jacobians, preconditioners | — | Theory review |
| WP-HS | Radial heat structures and single-phase wall heat transfer in C++ | T5 (merged) | Analytic conduction; heated pipe |
| WP-BN (#80) | n-phase Baer–Nunziato kernels in C++ | T2 (merged) | Kernel identities of T2 |
| WP-DATA (#79) | APR1400 public geometry and component data in `app/apr1400/` | — | Volumes G1–G8 of steady-state.md within 1 % |
| WP-PUMP (#82) | Homologous pump component with Chebyshev curves | T6 | Rated point D1–D3 reproduced; second-law check |
| WP-ACC (#84) | Acceptance checker: machine-readable targets and the D21 metric | — | Reproduces §3 and §4 of steady-state.md on synthetic results |
| WP-FRIC (#85) | Single-phase wall friction and form-loss terms with exact Jacobians | L1-A (merged) | Pressure drop against the closed-form solution; rest state preserved |
| WP-T8 (#86) | Theory: steady states, pseudo-transient continuation, calibration equations | T1, T7 | Theory review; check scripts |
| WP-JCT (#87) | Single-phase junctions and volume nodes in the network slab, multiplicity | T6, #68, L1-B | Junction conservation; branch split; loop at rest |
| WP-SS (#88) | Steady-state solver: pseudo-transient continuation, calibration unknowns, null-transient driver | WP-T8, L1-B, D17 implementation, WP-JCT | Closed pumped loop with heat source and sink converges from rest; calibration test |
| WP-S1 (#89) | APR1400 primary-loop model and gate M1 | WP-DATA, WP-PUMP, WP-HS, WP-FRIC, WP-JCT, WP-SS, WP-ACC, L2 gate, L1-D | M1 column of steady-state.md §4.3 |
| WP-T9 (#90) | Theory: wall boiling heat transfer, two-phase wall friction and interphase rate closures for the SG secondary | T2, T5 | Theory review; every correlation cited from a source that was read |
| WP-L3 (#91) | Two-phase water/steam BN in the system slab with finite-rate relaxation and residual volume fraction | WP-BN, L1-B, L1-D, L2 gate | L3 gates of PLAN.md §3 |
| WP-CLOS (#92) | Closures of WP-T9 in C++ and their coupling to heat structures | WP-T9, WP-L3, WP-HS | Correlation reproduction; boiling heated channel |
| WP-VOL2 (#93) | Two-phase volume nodes: pressurizer node and separator node | T6, WP-L3, WP-JCT | Mass and energy conservation; saturated node at rest; ideal separation |
| WP-KSS (#94) | Kinetics at steady state: equilibrium initialization, reactivity bias, coupling to the fuel heat structure | L2b-PK, WP-HS, WP-SS | Null transient holds the power; feedback Jacobian test |
| WP-S2 (#95) | APR1400 full steady-state model and gate M2 | WP-S1, WP-CLOS, WP-VOL2, WP-KSS | M2 column of steady-state.md §4.3; this is the user's goal |

Dependency order:

```
L1-B ──┬─ D17 impl ──────────────┐
       ├─ L1-D                   │
T6 ────┼─ WP-JCT ────────────────┼─ WP-SS ──┐
WP-T8 ─┘─────────────────────────┘          │
WP-FRIC, WP-HS, WP-PUMP, WP-DATA, WP-ACC ───┼─ WP-S1 (M1) ──┐
L2 gate ────────────────────────────────────┘               │
WP-BN ── WP-L3 ──┬─ WP-CLOS (with WP-T9, WP-HS) ────────────┼─ WP-S2 (M2)
                 └─ WP-VOL2 (with T6, WP-JCT) ──────────────┤
L2b-PK ── WP-KSS (with WP-HS, WP-SS) ───────────────────────┘
```

## 3. What starts now

These have no unmet dependency and do not touch files of a running package:

- WP-ACC, WP-FRIC, WP-T8, WP-T9: new, start immediately.
- WP-HS, WP-BN, WP-DATA, WP-PUMP: already running.

These start as soon as the named item is merged:

- WP-JCT: after T6 (#59) passes review for its single-phase junction and volume-node sections and L1-B (#67) is merged. It does not wait for the break-flow decision (#81), which the steady state does not use.
- WP-SS: after L1-B (#67) and the D17 implementation; its design is fixed by WP-T8, which runs in parallel.
- WP-L3: after L1-B (#67) and WP-BN. It is the longest chain to M2, so it starts before M1 is reached.
- WP-CLOS, WP-VOL2, WP-KSS, WP-S1, WP-S2: in the order of the table.

The longest chain is L1-B → WP-L3 → WP-CLOS → WP-S2. L1-B (#67) is therefore the most urgent open pull request.

## 4. Risks recorded with the decision

- **L3 is research.** A steady boiling flow with finite-rate relaxation and a residual volume fraction has not been run in this code. If WP-L3 fails its gates, M2 is blocked and M1 remains the best available result; the claim is then limited to the M1 wording.
- **Pump curves.** Decided in D23 (ADR 0023): no public homologous data for this pump exist in the sources read, a generic set chosen by specific speed is used, and the pump pressure rise is reported, not predicted. The gate report must say which set was used. WP-PUMP still has to find a tabulated set in a source it reads.
- **Stiff pseudo-time start.** Starting a pumped loop from rest is a large transient. If continuation from rest fails, the start is a uniform state at the target pressure and average temperature with the target flow imposed, which is still free of hand tuning.
- **Rounding of the reference.** Several DCD values are rounded more coarsely than 1 % of their scale (loop pressures, temperatures). The metric accepts agreement within the rounding; it cannot show more than the DCD prints.
