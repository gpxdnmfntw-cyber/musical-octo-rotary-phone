# 0068. Gate M1: who supplies each missing piece of the model, and in which order

Status: Accepted

Source: issue #89 (design-brief items A1 to A5 and the addendum of PR #153), issue #87 (ruling requests 7 and 14 of PR #150), issue #159 item 1, ADR 0031, ADR 0048, ADR 0052, ADR 0053, ADR 0063

Summary: **M1 cannot be assembled yet; five pull requests on top of PR #150 make it assemblable, and none of them waits for the heat-structure integration.** (1) `EulerNetwork` becomes generic over a pipe law with pointwise sources and over a port-thermodynamics concept: one R2 pull request, which also wires the WP-FRIC kernels. (2) The homologous pump becomes a volume-node model of the network, written by WP-PUMP, with the head in row (M) of the condensed discharge port. (3) `steady::NetworkSteady` is a new leaf header in a pull request of its own. (4) The M1 heat terms, the pressurizer boundary and the data stay in PR #153. (5) The checker accepts `null` in PR #111, already pushed. The EOS of the gate comes from WP-EOS1 and the L2 gate; assembly and trial solves do not wait for it. Everything added to a residual is an explicit function or a counted loop, so the same pieces serve the production profile. ADR 0068.

## Context

- PR #153 (WP-S1) built the M1 network from `primary.net` and found that no steady state can be run. Missing: a steady residual of a network (WP-SS has one pipe); sources in network pipes (`dg::EulerLaw::has_source` is false, so no friction, form loss, core heat or steam generator sink); the pump in the network; an IF97-class EOS in the junction thermodynamics (`jct/thermo.hpp` has closed forms for the stiffened gas only); the pressurizer boundary; a checker that accepts the D48 file.
- Read for this record: `dg::SystemSlab` already evaluates `law.source(q, a)` when `Law::has_source` (the BN law uses it); `steady::SlabSteady` obtains the steady residual from the T₀ rows of the slab of a constant predictor and the parameter columns from the derivative of the source; `steady::SteadySystem` is the interface of the driver and uses `precond::NetworkMatrix`; the WP-FRIC kernels of PR #119 are in `stdg::euler` and are not connected to `dg::EulerLaw`; PR #111 at `3227ac6` accepts `null` for `max_scaled_residual` (ADR 0048).
- `pump::PumpNode` (PR #114, merged) is a `net::NodeCondition` with star unknowns; `jct::EulerNetwork` condenses the star states and does not use `net::NodeCondition` (issue #159 item 1). ADR 0063 makes the condensed layout the layout of record.
- WP-HSI (#130), the source hook at the padded nodes with wall unknowns, has not started and depends on PR #118, which has changes requested and the D51 work outstanding.
- ADR 0053: the steady state is solved offline. ADR 0052 §8: no real-time item is a precondition of M1; RT1 is the M1 model in the production profile.

## Decision

### 1. Order and owners

| # | Piece | Owner and pull request | Risk | Depends on |
|---|---|---|---|---|
| P0 | Junctions and volume nodes | WP-JCT, PR #150 with ADRs 0063 to 0067 applied | R2 | none |
| P1 | Network over a pipe law with sources, and over a port-thermodynamics concept; friction and form losses wired | WP-JCT follow-up, new pull request (§2, §4) | R2 | #150, #119 |
| P2 | Homologous pump as a node of the network | WP-PUMP follow-up, new pull request (§3) | R2 | #150 |
| P3 | Steady residual of a network | new work package WP-NSS, new pull request (§5) | R1 | #150; parameters with P1 |
| P4 | M1 heat terms, pressurizer boundary, data, driver, gate report | WP-S1, PR #153 (ADRs 0069 to 0072) | R1 | P1, P2, P3, #118 for the correlation and material functions |
| P5 | Checker accepts `null` (D48) | WP-ACC, PR #111 at `3227ac6` | as labelled | none |
| P6 | EOS of the gate: runtimes on table format v1, the choice between (A) and (B) | WP-EOS1 (#125) and the L2 gate, chain EOS | as labelled | as stated on #125 |
| P7 | The pump table | user-supplied path (ADR 0031 §1) | none | none |

All of P1 to P4 belong to the M1 chain. P1, P2 and P3 start now, in parallel, on the head of PR #150; the lead opens the issues and labels them. WP-HSI (#130) is not on this path (ADR 0069); it is on the path of RT1 and M2.

### 2. P1: sources in network pipes

1. `jct::EulerNetwork` takes the pipe law as a template parameter that satisfies `dg::SystemLaw` and exposes the Euler port interface. The slab is not changed: it already supports `has_source`.
2. A pipe law with sources is added next to `dg::EulerLaw`: the same flux, plus a pointwise source S(q, a; θ) with exact derivatives in q and in each parameter. Its parts:
   - wall friction and distributed form loss from the WP-FRIC kernels (D33), with hydraulic diameter, roughness and loss density as stationary fields of the pipe;
   - a prescribed linear heat rate q′(s) as a stationary field;
   - one slot for a wall heat term q′_w(q, s; θ) with its derivatives, filled by the case.
   No source reads a wall unknown. The hook of ADR 0032 §11, with wall unknowns, stays WP-HSI.
3. Every source is an explicit function with a fixed operation count (ADR 0053 §2). The D17 declarations (operation count, magnitudes unchanged) are stated in the pull request.
4. Tests: the Fanno and Darcy–Weisbach cases of PR #119 on a two-pipe network through a node; the exact Jacobian with sources against differences; the parameter column against a complex step; conservation with a heat source (energy change equals the integrated source to rounding).

### 3. P2: the pump in the network (request 7 of PR #150)

1. **WP-PUMP owns the coupling.** `stdg::pump` keeps the physics (homologous curves, head, torque, shaft); `stdg::jct` gets no pump formula and `stdg::net` stays free of physics (ADR 0031 §3).
2. The pump is a volume node of `EulerNetwork` (ADR 0065) with a node model supplied by `stdg::pump` through a small scalar-templated interface: the head H(Q, ρ_J, ω) and the hydraulic torque with their derivatives.
   - The head enters row (M) of the discharge port as ρ_J g H with Q = ṁ_d/ρ_J from that port's own star state (ADR 0031 §5), inside the local solve of ADR 0063.
   - The hydraulic power τ_hyd ω enters the energy balance of the node (ADR 0031 §6, §7; T6 §8.4).
   - The speed is a prescribed series (M1, M2), or one more node unknown series with the shaft equation as its row, a field of its own (ADR 0064 §4). The interface is designed for both; the pull request may deliver the prescribed speed first, and the shaft row before RT1 (pump trip with coast-down).
3. The net format gets the pump statement of issue #68 item 3 in the same pull request: volume, the path key of the curve file, rated point, speed. The `dp=` placeholder stays as a test device with a volume.
4. `pump::PumpNode` with star unknowns is retired once the new node reproduces the cases of `test_pump_loop` and the node Jacobian test; until then it stays for those tests only.
5. Design-brief addendum B11 is ruled in ADR 0071.

### 4. P1: thermodynamics of a port for an EOS without closed forms

1. `jct/thermo.hpp` becomes a concept: pressure, enthalpy, the density from (p, h), the density on an isentrope, c², the stagnation pressure and the D19 status, for real, dual and complex scalars. The stiffened-gas struct is its first model.
2. A generic model is written over a forward EOS of the `euler::Eos` family with a temperature and an entropy: the inverse maps by Newton iterations on the forward EOS with a counted bound, the result at the bound `invalid` (recoverable, D19), limits listed as path parameters, iteration counts reported. It is written once, in `stdg::jct`, by the owner of P1; it contains no table code.
3. Whether the inverse maps are replaced by Chebyshev surrogates built offline (ADR 0053 §2: they depend on the EOS only) is decided with the (A)/(B) choice and the cost figures of WP-PERF. Nothing waits for that.
4. Trial solves of M1 use the EOS adapter that is on the integration branch. The gate is evaluated only with the EOS of P6; the gate report names the table by identifier and SHA-256.

### 5. P3: `steady::NetworkSteady`

1. A new header in `include/stdg/steady/`, a `SteadySystem` of a `jct::EulerNetwork`: the T₀ rows of the pipes and the nodes for the constant predictor, exactly as `SlabSteady` does for one pipe (T8 Prop. 2.1(a)); no second physics path. It changes no header of `stdg::jct`; what it needs from the network it asks of PR #150 or P1 as accessors.
2. Parameters: the class C parameters of the pipe law (P1) and of port loss coefficients, with exact columns.
3. Stagnant branches by ADR 0070 §3.
4. Tests: the closed loop of `test_steady_loop` as a network of two pipes and two nodes, same root as the one-pipe case; a branching network against the closed form of `test_jct_split`; the rank check of D26 §5 regular on both; the null transient returns at the initial guess.
5. It is not written inside PR #153: WP-OFFLINE (#155) and WP-RT (#157) use it as well, and it is a kernel of the steady solver, reviewed on its own.

### 6. What "assemblable" means, and what still closes the gate

M1 is assemblable when P0 to P5 are merged or stacked in PR #153 and the driver's component inventory is complete with the user's pump table. The gate then still needs: P6; the read sources of ADR 0030 §3 (Dittus–Boelter and the transition bounds, WP-HS); the removal of the markers of ADR 0072.

## Alternatives considered

- **Wait for WP-HSI and couple real heat structures at M1.** Rejected for the gate: three unfinished stages (#118, D51, #130) for a result that the steady equations do not need (ADR 0069). It stays required for RT1.
- **Put P1 into PR #150.** Rejected: PR #150 is in its fix round, and its re-review is of the fix diff only (ADR 0041 §4).
- **`NetworkSteady` inside PR #153, as proposed.** Rejected (§5.5).
- **Couple `PumpNode` as it is through `net::NodeCondition`.** Rejected by ADR 0063.
- **Wait for the surrogate choice before writing port thermodynamics.** Rejected: the concept and the generic model do not depend on it.

## Consequences

- The lead opens issues for P1, P2, P3 and the pull request of ADR 0067 §6 and labels them `chain:m1` (the last one for the chain of the slab).
- PR #153 stays a draft and lists P1 to P3 in its `Depends on` lines when they exist.
- Each of P1 to P3 reports the cost of what it adds per residual and per Jacobian (ADR 0052 §7, row D41).
