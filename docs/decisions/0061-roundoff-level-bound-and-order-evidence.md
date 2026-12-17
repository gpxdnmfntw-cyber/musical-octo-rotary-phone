# 0061. The round-off solve level in the system loop: the bound on repeats, a missed bound, and when order evidence is valid

Status: Accepted

Source: review 6384807451 item B1 on PR #148, ADR 0029 §3 and §4, ADR 0025 §3

Summary: **The repeats of the `roundoff` level are bounded by T8 Prop. 5.2, not by a fixed number, and a slab that misses the bound is not converged at that level.** A cap of 20 is the fixed count that ADR 0029 rejected. Order and identity evidence is valid only if no slab missed the level, no certificate was undecided and no element-slab was on subcell rows; the gate asserts the three counts. ADR 0061.

## Context

- ADR 0029 §3: repeat until `KIN_INITIAL_GUESS_OK`; "if the repeats exceed the bound of T8 Prop. 5.2, or a repeat is not converged, the slab is not converged at this level", status and max |F_i|/(γ_n T_i) reported, recovery of D24 §3. Alternatives: "a fixed number of repeated solves. Rejected."
- T8 Prop. 5.2 (merged): r + 2 calls with r = ⌈3 ln(B⁽⁰⁾/(100 γ_n T)) / ln(1/u)⌉; five for B⁽⁰⁾ ≤ T. With ADR 0054 the argument is B_f/T_f.
- PR #148: `max_roundoff_repeats = 20`, called a path parameter; a slab that reaches it is accepted at the default level and `roundoff_unreached` is incremented; `test_l3_convergence` does not check `roundoff_unreached`, `undecided` or the FV element-slabs.
- ADR 0025 §3: order and identity evidence is valid only with zero undecided certificates.

## Decision

1. The number of KINSOL calls of the level is at most the bound of T8 Prop. 5.2, computed for the slab from its first solve (largest value over the fields). `max_roundoff_repeats` is removed.
2. A slab for which the bound is exhausted, or a repeat is not converged, is **not converged at the level**. It is not accepted as a `roundoff` slab. The loop reports the status and max |F_i|/(γ_n T_i) and applies the recovery of D24 §3; if that fails the march stops. A result never mixes levels without saying so.
3. The level is not a path parameter (ADR 0029 §3); the documents do not call any part of it one.
4. **Validity of order and identity evidence in the system loop:** zero slabs not converged at the level, zero undecided certificates, zero FV element-slabs, zero failed solves. A gate test asserts these counts (exact facts) next to the verdict, and prints them.
5. The relaxation gate prints the undecided count.
6. ADR 0029 §3 also asks the first implementation of the level for Newton, Krylov and residual counts per slab at both levels on the L1-B order tests; `march()` still has no level. That stays owed by the solver follow-up, not by PR #148.

## Alternatives considered

- **Keep a cap as a resource limit with a safe resolution** (as `max_boxes`, ADR 0025 §3). Rejected: there is a derived bound, and a slab accepted at the lower level is not a safe resolution for an order gate.

## Consequences

- **PR #148:** review item B1 as written there, with Decision 2 for the missed slab.
- The production profile does not use the level (ADR 0052 §5).
