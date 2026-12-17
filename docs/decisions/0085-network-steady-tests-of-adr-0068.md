# 0085. `NetworkSteady`: the two tests of ADR 0068 §5.4, one now and one with P1

Status: Accepted

Source: issue #168 (open item 4 of PR #173), review 6386094314 of PR #173 (B2), ADR 0068 §2 and §5.4, ADR 0065 §3

Summary: **The branching network against the closed form of `test_jct_split` is required in PR #173. The closed loop of `test_steady_loop` as a network of two pipes and two nodes is deferred to the follow-up of WP-NSS after P1, because that loop has sources and network pipes have none before P1.** No M1 gate evidence is taken before the deferred test passes. ADR 0085.

## Context

- ADR 0068 §5.4 requires of P3: "the closed loop of `test_steady_loop` as a network of two pipes and two nodes, same root as the one-pipe case; a branching network against the closed form of `test_jct_split`; the rank check of D26 §5 regular on both; the null transient returns at the initial guess." PR #173 has neither; review 6386094314 (B2) blocks on them unless a ruling defers them.
- `tests/steady/loop_case.hpp`: the loop of `test_steady_loop` is one periodic pipe of `LoopLaw`, with friction, a calibrated form loss and a pump force in the momentum source and a heater, pump work and a cooler in the energy source. `jct::EulerNetwork` of PR #150 runs `dg::EulerLaw`, whose `has_source` is false (ADR 0068, Context); sources in network pipes are P1.
- `test_jct_split` (PR #150): a T-junction and a manifold, frictionless, from a reservoir to outlets; the closed form is solved independently of the junction code. It needs no source. It sets `direct_junctions = true`: "The closed forms are those of direct junctions (V = 0, T6 §3) at flow". `NetworkSteady` rejects direct junctions and supports volume nodes.
- PR #173 has a closed ring of two pipes, a pump node and a junction node, certified by Algorithm 4.8 and checked against the junction relations (rerun: pump rise 499.999999944 Pa, losses 499.999999889 Pa, bound 1.983e-4 Pa).

## Decision

1. **Required in PR #173: the branching test.** The T-junction network of `test_jct_split` with volume nodes, solved by the continuation of `NetworkSteady` and certified. Checked: the state against the closed form within the first-order bound √n γ_n (1 + s)/σ_min times the magnitudes (ADR 0082 §4); rank check regular; null transient at the initial guess. The manifold is optional.
2. **If the root with volume nodes differs from the closed form of direct junctions by more than that bound,** the difference is reported per quantity and returns to the decision authority as a finding on T6. The test is not loosened and no constant is introduced.
3. **Source of the closed form.** PR #173 does not edit files of PR #150. It writes the relations of the T-junction in its own test; a copy is accepted until both are merged, and the follow-up issue moves them into one header.
4. **Deferred to the follow-up of WP-NSS after P1: the loop test.** The loop of `test_steady_loop` as a network of two pipes and two volume nodes with the source law of P1 and the same source fields; the same root as the one-pipe `SlabSteady` case within the bound of item 1; the calibrated K recovered through the parameter column; rank check regular; null transient at the initial guess. This is the direct comparison with `SlabSteady`.
5. **Until then** the ring test of PR #173 is the evidence for a closed loop of two pipes and two nodes, and the description says that the comparison with `SlabSteady` is open.
6. **Gate.** PR #153 takes no M1 gate evidence before the test of item 4 is merged.
7. Review item B2 is answered by this record: with item 1 done, the missing loop test does not block PR #173.

## Alternatives considered

- **Both tests in PR #173.** Not possible for the loop without P1, or without a second source path written for the test, which ADR 0068 §5.1 excludes.
- **Defer both.** Rejected: the branching test needs nothing that is missing, the M1 network branches, and it is the only comparison of a steady network solve with relations solved independently of the code.
- **A source-free substitute for the loop test now** (one open pipe against two pipes through a node). Rejected: the boundary conditions of the two paths differ, so it would not be the same root by construction.

## Consequences

- PR #173: items 1, 3 and 5. Follow-up issue of WP-NSS: item 4 and the merge of the closed-form copies. PR #153: item 6.
