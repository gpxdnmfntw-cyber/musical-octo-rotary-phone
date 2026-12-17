# 0065. Every node of a network has a volume: `junction` and `pump` take V, and no default is supplied

Status: Accepted

Source: issue #87 (ruling request 5 of PR #150), review 6384988516 item B2, issue #68 items 1 and 3, T6 decision 1, Prop. 3.7 and §8.4, ADR 0052 §3

Summary: **T6 decision 1 stands for WP-JCT: a `junction` and a `pump` are volume nodes with their physical volume as an input, and a statement without a volume is an input error.** The direct junction (V = 0) stays in the library as the formal limit, reachable only through an explicit test option. Measured by the reviewer on the APR1400 network from rest: 6 Newton and 902 Krylov iterations in the first slab with the four pumps and the surge junction at V = 0, against 3 and 3 with volumes. Zero throughput is every start-up, pump trip and coast-down of a simulator. The volume of a node is taken from the pipes it joins, so no total volume changes. ADR 0065.

## Context

- T6 Prop. 3.7: at zero throughput the direct junction is singular and the volume node is regular. T6 decision 1: every node carries its physical volume. T6 §8.4: a pump is a volume node, "a volume is required". Issue #68 items 1 and 3 say the same for the input format.
- PR #150 keeps V = 0 for `junction` and for the pump placeholder and asks whether to require a volume.
- Review 6384988516 B2, on `app/apr1400/primary.net` at hydrostatic rest, pressurizer 1 bar high, Δt = 0.05 s, N = 4: first slab 6 Newton, 902 Krylov, 4.5 to 8.5 s of CPU time; with the four pumps and JSURGE as 1 m³ volume nodes 3 Newton, 3 Krylov, 0.42 s. Later slabs: 2 and 2 in both cases. The factorization does not fail; it factors a nearly singular block.
- ADR 0052 §3: a loop at rest, a tripped pump and a closed valve are RT1 scenarios with a counted Krylov budget of the order of 10 per Newton iteration.
- WP-S1 (PR #153): G3 (pump volume) is 0 against 3.256 m³ and G8 is 13.04 m³ short, because the placeholder has no volume.
- T6 §11 item 9: the condition number of a volume node at zero throughput grows like Δt/τ_node; not measured.

## Decision

1. `junction` and `pump` statements take `V=` (m³) and optionally `z=`, as `volume` does. A `junction` or `pump` without `V=` is rejected by the builder with a message that names the statement. No default volume exists (D16).
2. The pump placeholder `dp=` is a volume node with the pressure rise in row (M) of its discharge port. It remains a test device (ADR 0068 §3).
3. The direct junction of T6 Def. 4.1 with V = 0 is available only through an explicit option of `NetworkOptions`, named so that it cannot be set by accident, and is used by tests of the formal limit. No plant input uses it.
4. **The volume is physical and volume-neutral.** A node that stands for a piece of pipe (a tee, a nozzle) takes its volume from the pipes it joins: their lengths are shortened by the same volume, so the class G totals do not change. T6 gives V ≈ A D for a tee. The value and its derivation are data of the case with the provenance rules of the other geometry (WP-DATA conventions).
5. For `app/apr1400/primary.net`: the four pumps get the DCD pump volume of `plant.kv` (the G3 value), and JSURGE gets the tee volume of item 4. These edits are made in PR #150 for the pumps and the junction syntax, and the data values are confirmed in PR #153, which owns the class G checks.
6. Reported, not judged: the pipe and Schur pivot ratios at rest (the D26 §4 report already has them) and the Krylov iterations of the first slab from rest. The dependence on Δt/τ_node of T6 §11 item 9 is measured by WP-PERF (#154) on the smooth-data scenario at the frame step.

## Alternatives considered

- **Keep V = 0 and accept the Krylov count.** Rejected: it contradicts the theory of record, and 902 Krylov iterations cannot fit any counted budget.
- **A default volume** (for example the reviewer's 1 m³). Rejected: a number without a derivation, and it would change the class G totals silently.
- **A regularised direct junction.** Rejected: it would need a chosen parameter, and the physical volume is known.

## Consequences

- PR #150: review item B2. `docs/jct.md` §1 and `docs/net-format.md` are updated; issue #68 item 1 is closed by this change and item 3 is reduced to the homologous pump (ADR 0068).
- PR #153: G3 is met by the node volume; design-brief item B7 needs no reported failure (ADR 0071).
- The sentence of `docs/jct.md` that the preconditioner factorization "fails" at rest is corrected to what the reviewer measured.
