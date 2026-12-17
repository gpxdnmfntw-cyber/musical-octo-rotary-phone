# 0077. WP-PERF: where the preconditioner is held, when T may be held, and the matrix-free network J v

Status: Accepted

Source: issue #154 (ruling requests R1 and R2 of PR #162 and the request of PR #164), review 6385362724 on PR #162, ADR 0052 §4 and §5, ADR 0054 §5, ADR 0024 §2

Summary: **The held preconditioner is off wherever a gate, a certificate or an offline solve runs and is part of the production profile; a held T is allowed in the production profile only, as ADR 0054 §5 says, and becomes its default by one count that WP-PERF still owes; the matrix-free product is the J v of every network solve in both profiles.** Holding the preconditioner changes the path and not what is accepted. A held T changes the scale of the acceptance test, so it is not a path parameter and is reported with its age. The matrix-free product is the same Jacobian to rounding (1.6e-2 of the D17 bound against the assembled one) and takes the assemblies per slab on the primary network from about six to one; the assembled product stays as an option and as the oracle of a permanent test. ADR 0077.

## Context

- PR #162 adds `KinsolOptions::reuse` (hold, a Krylov budget on held factors, one retry with a fresh set-up after a failure on held factors) and `scaling_source` (`recompute` or `held`), all off by default. J v is never lagged. Its review found no defect in the held preconditioner and three blocking items; item B2: `scaling_source = held` is labelled a path parameter but changes `f_scale`, the scaling of KINSOL's stopping test.
- PR #164 makes the network J v matrix-free (`JvMode::tangent`) and asks whether that is the default. Its test compares it with the assembled Jacobian on a loop with a critical-flow vessel: worst ratio 1.6e-2 of the bound γ_n |J| |V|. Assemblies per slab: 2.90 with the assembled J v, 1.00 with the tangent, 0.05 with held P and held T.
- Measured by PR #164 on `app/apr1400/primary.net`, wall time per slab in ms, shared container, start state with a jump at every node (about 6 Newton iterations per slab, about 3 Krylov iterations per Newton iteration, 0.3 to 0.5 budget refreshes per slab):

  | N | Δt | PR #150 | Reference (tangent J v, no reuse) | Held P | Held P and T |
  |---|---|---|---|---|---|
  | 1 | 50 ms | 18.1 | 14.3 | 12.2 | 11.0 |
  | 1 | 100 ms | 21.1 | 15.7 | 15.8 | 15.8 |
  | 2 | 50 ms | 62.5 | 35.7 | 34.8 | 28.3 |
  | 2 | 100 ms | 74.4 | 41.1 | 41.3 | 37.0 |
  | 3 | 50 ms | 181 | 94.8 | 76.7 | 63.0 |
  | 3 | 100 ms | 224 | 105 | 102 | 90.1 |

- Measured by PR #162 on one pipe with smooth data: held P gives 0.05 to 0.10 set-ups per slab and raises the Newton count from about 1.1 to 2 to 3 per slab; for water at N = 1 holding P is slower than not holding it (1.69 against 1.35 ms); held T on top is worth 1.7 times at N = 3 and 2.9 times at N = 4. Converged states differ from the reference by 2e-9 to 7e-8 in the D17 magnitudes.
- ADR 0054 §5: in the production profile T may be the |J| U stored with the linearization that the preconditioner holds; B and U are always current; every refresh recomputes T; a frame reports the age of its T; "WP-PERF measures … the number of frames accepted with the held T whose iterate fails the test with the current T, and the largest ‖f_scale(current T) F‖∞ / `fnormtol` among them. The permission is confirmed or withdrawn with that number." That count has not been reported.
- ADR 0052 §5: level 0 of the frame chain is Newton "with the preconditioner held from earlier frames".
- No computation was run for this record.

## Decision

### 1. Held preconditioner (R1)

1. The library defaults stay off, and the verification profile, every gate, the certificate, the `roundoff` level and every offline solve of ADR 0053 run without reuse.
2. In the production profile the held preconditioner is on by default, with the Krylov budget and the single retry as PR #162 defines them. It is level 0 and level 1 of ADR 0052 §5. A profile is a named set of inputs, so "default" means: the production profile sets it, and a run can override it.
3. The harness reports every case with and without holding, per degree. Where holding is slower (N = 1 on smooth data in PR #162) the profile still holds until the smooth-data scenario on the network (ADR 0078) has been measured; a per-degree exception is then proposed with those numbers.
4. Reuse is a path parameter (D24 §2): listed in `docs/solver.md` with its values, reported when used, never asserted by a test as a tuned value.
5. The contract of the review's item B1 is part of this decision: whoever changes the system between solves (step, flags, topology, boundary type) invalidates the held factors and the held linearization.

### 2. Held T (R2)

1. Confirmed as ADR 0054 §5 states it: production profile only; never in a gate, a certificate, the `roundoff` level or an offline solve.
2. It is not a path parameter. The header and the documents say that it changes the D17 scale of the acceptance test (review item B2), and every frame reports the age of its T in frames.
3. T is held only together with the preconditioner it was computed with, and is recomputed at every refresh and after every invalidation.
4. **The measurement still owed** is the one of ADR 0054 §5, on the network, for the jump-start case of PR #164 and for the smooth-data scenario of ADR 0078: the number of slabs accepted with the held T whose returned iterate fails KINSOL's test with the current T, and the largest ‖f_scale(current T) F‖∞ / `fnormtol` among them. It is computed outside the timed path.
5. **Rule.** If the count is zero in both scenarios, `held` becomes the default of the production profile. If it is not zero, the table returns to the decision authority with the ratios; until then the production default is `recompute` and `held` is an option that the harness measures. The differences to the reference state that PR #162 reports are consistent with a zero count but are not that count.

### 3. Matrix-free J v on the network

1. `JvMode::tangent` is the default of `jct::NetworkStepper` in both profiles. It is the exact product with the same Jacobian, so it is not a profile matter and no acceptance changes. ADR 0052 §8 item 2 asked for it.
2. `JvMode::assembled` stays as an option.
3. A permanent test compares the two on random vectors against the bound γ_n |J| |V|, on networks that contain: flow at every port; a port at exactly u\* = 0 (the tie rule of ADR 0067 §5 must be the same in the residual, the assembled Jacobian and the product); a critical-flow junction on each branch of its row; a pump node once ADR 0068 §3 exists.
4. The steady driver keeps the product with its assembled bordered matrix (ADR 0047); nothing changes there.

## Alternatives considered

- **Hold the preconditioner in the verification profile too.** Rejected: gates would then depend on a refresh policy, and the order tests are run to compare with design orders, not for speed.
- **Hold T everywhere, or never.** ADR 0054 §5 already weighed both.
- **Make `held` the production default now.** Rejected: the condition ADR 0054 attached to the permission is one number, and it is cheap to produce.
- **Keep the assembled J v as the network default.** Rejected: it costs one assembly per Newton iterate for the same numbers.

## Consequences

- PR #162: review items B1 to B3; the wording of §2.2. PR #164: the test of §3.3 as far as the node types exist; the count of §2.4 in `bench_perf_network`.
- `docs/solver.md` lists reuse under the path parameters and the source of T under the D17 scaling, not under the path parameters.
- WP-RT (#157) takes the production defaults from this record.
